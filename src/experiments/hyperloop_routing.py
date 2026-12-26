"""Spur D Architectural Ablations: Strictly Separated Iso-Byte Experiments.

Implements TWO 100% SEPARATED architectural ablations for the Knowledge-Density Lab
(never merged in Round 1):

1. ``d1_bottleneck_routing`` (Low-Rank Bottleneck Micro-Routing — ISOLATED):
   Adds an ultra-lightweight input-conditioned bottleneck modulator inside every
   ``LowRankBitLinear`` right after ``mid_norm`` and before ``weight_b``:
       ``gate(mid_norm) = 1.0 + alpha * tanh(W_up(silu(W_down(mid_norm))))``
   with micro-bottleneck dim ``d_g = 16`` and zero-initialized ``alpha = 0.0`` so step 0
   matches the baseline forward pass bit-identically while enabling dynamic per-token
   re-weighting and sign-flipping of the ``r`` ternary basis directions (continuous
   Micro-MoE in superposition) at < 0.7% total packed MB overhead.

2. ``d2_recurrent_mhc`` (Hyperloop-BitNet: Recurrent Depth + 2-Stream Sinkhorn mHC — ISOLATED):
   Replaces the 12 unique Transformer blocks with an exact iso-byte Sandwich Recurrent
   architecture (``packed_total_mb <= baseline_packed_total_mb``):
     - 1 unshared Prelude block (Edge 1.58-Bit, layer 0),
     - 4 higher-capacity Core blocks (iso-byte solved ``core_target_bits``, ~2.55x higher
       rank than baseline 0.45-Bit inner blocks) looped 3 times (1 + 4*3 + 1 = 14 effective
       layers of computation in <= baseline bytes!),
     - 1 unshared Coda block (Edge 1.58-Bit, last layer),
     - Stabilized by 2-Stream Manifold-Constrained Hyper-Connections (mHC) with 3-step
       Sinkhorn-Knopp doubly-stochastic 2x2 stream mixing matrices (using exact 2x2
       cross-ratio gauge-invariant centrosymmetrization so 3 iterations achieve FP32
       machine-precision ``row_sum == 1`` and ``col_sum == 1``), per-loop step FiLM
       modulation (``loop_emb[t]``, ``loop_gate[t]``), and iso-byte Engram tables with
       loop-aware gating.

Design invariants:
- Strictly zero modifications to existing base repository files.
- Strictly causal per-token operations (verified by unit tests).
- Compatible with FP32 and BF16 master weights, BF16 autocast, BF16MasterAdamW (int8+SR),
  and cached/uncached MLA forward passes.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.model.bitlinear import (
    BitLinear,
    FastTernaryLinearFn,
    FusedRMSNormFP8LinearFn,
    FusedRMSNormTernaryLinearFn,
    FusedSwiGLURMSNormFP8LinearFn,
    FusedSwiGLURMSNormTernaryLinearFn,
    Int8TernaryLinearFn,
    RMSNorm,
)
from src.model.dummy_model import DummyQwenHybridModel, HybridTransformerBlock
from src.model.engram import EngramTable
from src.model.mla import MLAKVCache
from src.model.sub1bit import (
    TERNARY_BITS,
    LowRankBitLinear,
    _ste_activations_8bit,
    _ste_ternary_weights,
)

# Import @harness's shared ExperimentSpec when merged into exp/knowledge-density-lab;
# fall back to a schema-compatible local dataclass for standalone CPU testing.
try:
    from src.experiments import ExperimentSpec  # type: ignore[attr-defined]
except ImportError:

    @dataclass
    class ExperimentSpec:  # type: ignore[no-redef]
        name: str
        track: str
        description: str
        patch_model: Callable[[nn.Module, Any], dict[str, Any]]
        build_optimizer: Callable[[nn.Module, Any], torch.optim.Optimizer] | None = None
        compute_loss: Callable[[nn.Module, Any, dict[str, Any], int], torch.Tensor] | None = None
        collect_diagnostics: Callable[[nn.Module], dict[str, float]] | None = None
        needs_logits: bool | None = None


_LN2 = math.log(2.0)
_BYTES_PER_MB = 1024.0 * 1024.0


# =============================================================================
# Transparent Packed Inference Byte Accounting (Shared Utility)
# =============================================================================


def compute_packed_bytes_breakdown(model: nn.Module) -> dict[str, float]:
    """Compute exact packed inference bytes & MB across every parameter in ``model``.

    Accounting rules (strict, zero hidden bytes):
    - ``BitLinear.weight``: 2 bits/ternary weight + 4 B FP32 absmean scale.
    - ``LowRankBitLinear.weight_a`` & ``weight_b`` (including ``RoutedLowRankBitLinear``):
      2 bits/ternary weight + 4 B FP32 absmean scale per factor (8 B/layer).
    - ``EngramTable`` parameters: 2 B/param (BF16).
    - Embeddings / LM head (deduplicated by ``id(param)`` for tied weights): 2 B/param (BF16).
    - All remaining parameters (RMSNorms, ``w_kr``, biases, D1 bottleneck router weights
      ``gate_down``/``gate_up``/``gate_alpha``, D2 mHC / ``loop_emb`` / ``loop_gate`` /
      ``stream_merge_logits``): 2 B/param (BF16).

    Also tracks ``total_bytes_row_padded`` (ceil(in_features / 4) bytes per ternary row,
    matching ``pack_ternary_2bit``) and ``total_bytes_theoretical_ternary`` (log2(3) bits/weight)
    so iso-byte guarantees can be verified under every packing convention.
    """
    seen: set[int] = set()
    linear_bytes = 0.0
    linear_bytes_row_padded = 0.0
    linear_bytes_theoretical = 0.0
    engram_bytes = 0.0
    embedding_bytes = 0.0
    other_bytes = 0.0
    routing_bytes = 0.0
    mhc_bytes = 0.0

    for module in model.modules():
        if isinstance(module, BitLinear):
            w = module.weight
            if id(w) not in seen:
                seen.add(id(w))
                n = w.numel()
                is_bin = module.mode == "1bit"
                bits = 1.0 if is_bin else 2.0
                th_bits = 1.0 if is_bin else TERNARY_BITS
                pack_div = 8 if is_bin else 4
                linear_bytes += (n * bits) / 8.0 + 4.0
                linear_bytes_row_padded += w.shape[0] * math.ceil(w.shape[1] / pack_div) + 4.0
                linear_bytes_theoretical += (n * th_bits) / 8.0 + 4.0
        elif isinstance(module, LowRankBitLinear):
            for w in (module.weight_a, module.weight_b):
                if id(w) not in seen:
                    seen.add(id(w))
                    n = w.numel()
                    linear_bytes += (n * 2.0) / 8.0 + 4.0
                    linear_bytes_row_padded += w.shape[0] * math.ceil(w.shape[1] / 4) + 4.0
                    linear_bytes_theoretical += (n * TERNARY_BITS) / 8.0 + 4.0

    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        n_bytes = float(param.numel()) * 2.0
        if "engram" in name and "loop_engram" not in name:
            engram_bytes += n_bytes
        elif name.startswith(("embed_tokens", "lm_head", "embed_in_proj", "embed_out_proj")):
            embedding_bytes += n_bytes
        else:
            other_bytes += n_bytes
            if any(k in name for k in ("gate_down", "gate_up", "gate_alpha")):
                routing_bytes += n_bytes
            elif any(
                k in name
                for k in (
                    "_mhc",
                    "core_mhcs",
                    "loop_emb",
                    "loop_gate",
                    "loop_engram_logits",
                    "stream_merge_logits",
                )
            ):
                mhc_bytes += n_bytes

    total_bytes = linear_bytes + engram_bytes + embedding_bytes + other_bytes
    total_row_padded = linear_bytes_row_padded + engram_bytes + embedding_bytes + other_bytes
    total_theoretical = linear_bytes_theoretical + engram_bytes + embedding_bytes + other_bytes

    return {
        "total_bytes": total_row_padded,
        "total_bytes_unpadded": total_bytes,
        "total_bytes_row_padded": total_row_padded,
        "total_bytes_theoretical_ternary": total_theoretical,
        "linear_bytes": linear_bytes_row_padded,
        "linear_bytes_unpadded": linear_bytes,
        "engram_bytes": engram_bytes,
        "embedding_bytes": embedding_bytes,
        "other_bytes": other_bytes,
        "routing_bytes": routing_bytes,
        "mhc_bytes": mhc_bytes,
        "packed_total_mb": total_row_padded / _BYTES_PER_MB,
        "packed_linear_mb": linear_bytes_row_padded / _BYTES_PER_MB,
        "packed_engram_mb": engram_bytes / _BYTES_PER_MB,
        "packed_embedding_mb": embedding_bytes / _BYTES_PER_MB,
        "packed_other_mb": other_bytes / _BYTES_PER_MB,
        "packed_routing_mb": routing_bytes / _BYTES_PER_MB,
        "packed_mhc_mb": mhc_bytes / _BYTES_PER_MB,
    }


def _resolve_model_cfg(model: nn.Module, cfg: Any) -> ModelConfig:
    if hasattr(cfg, "model") and isinstance(cfg.model, ModelConfig):
        return cfg.model
    if isinstance(cfg, ModelConfig):
        return cfg
    model_cfg = getattr(model, "cfg", None)
    if isinstance(model_cfg, ModelConfig):
        return model_cfg
    raise TypeError("Could not resolve ModelConfig from cfg or model.cfg.")


# =============================================================================
# ABLATION D1: Low-Rank Bottleneck Micro-Routing (ISOLATED)
# =============================================================================


class RoutedLowRankBitLinear(LowRankBitLinear):
    """LowRankBitLinear with input-conditioned bottleneck micro-routing in R^r.

    Computes:
        mid = A(in_norm(x))
        mid_norm = RMSNorm(mid)
        gate = 1.0 + alpha * tanh(W_up(silu(W_down(mid_norm))))
        y = B(mid_norm * gate)

    where W_down: R^r -> R^{d_g}, W_up: R^{d_g} -> R^r (d_g = min(gate_dim, r)),
    and ``alpha`` (shape ``(r,)``) is initialized to exact 0.0 so step 0 reproduces
    the baseline LowRankBitLinear output bit-identically while receiving non-zero
    gradients immediately at step 0.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        target_bits: float = 0.5,
        gate_dim: int = 16,
        bias: bool = False,
        eps: float = 1e-5,
        rank_align: int | None = None,
        skip_input_norm: bool = False,
        use_int8_mm: bool = False,
        fast_ternary_autograd: bool = False,
        cache_quantized_weights: bool = False,
        matmul_backend: str = "auto",
        use_triton_kernels: bool = False,
        cutlass_int8_epilogue_fwd: bool = False,
        cutlass_int8_backward_dx: bool = False,
        fp8_backward: bool = False,
        fp8_grad_dtype: str = "e5m2",
        fp8_fast_accum: bool = False,
    ) -> None:
        if gate_dim < 1:
            raise ValueError(f"RoutedLowRankBitLinear gate_dim must be >= 1, got {gate_dim}.")
        self.requested_gate_dim = int(gate_dim)
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            target_bits=target_bits,
            bias=bias,
            eps=eps,
            rank_align=rank_align,
            skip_input_norm=skip_input_norm,
            use_int8_mm=use_int8_mm,
            fast_ternary_autograd=fast_ternary_autograd,
            cache_quantized_weights=cache_quantized_weights,
            matmul_backend=matmul_backend,
            use_triton_kernels=use_triton_kernels,
            cutlass_int8_epilogue_fwd=cutlass_int8_epilogue_fwd,
            cutlass_int8_backward_dx=cutlass_int8_backward_dx,
            fp8_backward=fp8_backward,
            fp8_grad_dtype=fp8_grad_dtype,
            fp8_fast_accum=fp8_fast_accum,
        )
        self.gate_dim = max(1, min(self.requested_gate_dim, self.rank))
        self.gate_down = nn.Linear(self.rank, self.gate_dim, bias=False)
        self.gate_up = nn.Linear(self.gate_dim, self.rank, bias=False)
        self.gate_alpha = nn.Parameter(torch.zeros(self.rank, dtype=torch.float32))
        self.reset_routing_parameters()

        # Async detached GPU/CPU scalar caches (updated without CPU sync in forward)
        self._last_gate_mean: torch.Tensor | None = None
        self._last_gate_std: torch.Tensor | None = None
        self._last_gate_tok_std: torch.Tensor | None = None
        self._last_gate_neg_frac: torch.Tensor | None = None

    def reset_routing_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.gate_down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.gate_up.weight, a=math.sqrt(5))
        nn.init.zeros_(self.gate_alpha)

    @classmethod
    def from_lowrank(cls, mod: LowRankBitLinear, gate_dim: int = 16) -> RoutedLowRankBitLinear:
        """Convert an existing LowRankBitLinear in-place preserving exact weights, device & dtype."""
        routed = cls(
            in_features=mod.in_features,
            out_features=mod.out_features,
            target_bits=mod.target_bits,
            gate_dim=gate_dim,
            bias=mod.bias is not None,
            eps=mod.eps,
            rank_align=mod.rank_align,
            skip_input_norm=mod.skip_input_norm,
            use_int8_mm=mod.use_int8_mm_a or mod.use_int8_mm_b,
            fast_ternary_autograd=mod.fast_ternary_autograd,
            cache_quantized_weights=mod.cache_quantized_weights,
            matmul_backend=mod.matmul_backend,
            use_triton_kernels=mod.use_triton_kernels,
            cutlass_int8_epilogue_fwd=mod.use_fused_int8_fwd_a or mod.use_fused_int8_fwd_b,
            cutlass_int8_backward_dx=mod.use_int8_bwd_dx_a or mod.use_int8_bwd_dx_b,
            fp8_backward=mod.use_fp8_bwd_a or mod.use_fp8_bwd_b,
            fp8_grad_dtype=mod.fp8_grad_dtype,
            fp8_fast_accum=mod.fp8_fast_accum_a or mod.fp8_fast_accum_b,
        )
        # Preserve exact weight tensors, norms, and kernel flags from baseline module
        routed.in_norm = mod.in_norm
        routed.mid_norm = mod.mid_norm
        routed.weight_a = mod.weight_a
        routed.weight_b = mod.weight_b
        routed.bias = mod.bias
        routed.use_int8_mm_a = mod.use_int8_mm_a
        routed.use_int8_mm_b = mod.use_int8_mm_b
        routed.use_fp8_mm_a = mod.use_fp8_mm_a
        routed.use_fp8_mm_b = mod.use_fp8_mm_b
        routed.use_fused_int8_fwd_a = mod.use_fused_int8_fwd_a
        routed.use_fused_int8_fwd_b = mod.use_fused_int8_fwd_b
        routed.use_int8_bwd_dx_a = mod.use_int8_bwd_dx_a
        routed.use_int8_bwd_dx_b = mod.use_int8_bwd_dx_b
        routed.use_fp8_bwd_a = mod.use_fp8_bwd_a
        routed.use_fp8_bwd_b = mod.use_fp8_bwd_b
        routed.fp8_fast_accum_a = mod.fp8_fast_accum_a
        routed.fp8_fast_accum_b = mod.fp8_fast_accum_b

        dev = mod.weight_a.device
        dt = mod.weight_a.dtype
        routed.gate_down = routed.gate_down.to(device=dev, dtype=dt)
        routed.gate_up = routed.gate_up.to(device=dev, dtype=dt)
        routed.gate_alpha = nn.Parameter(
            routed.gate_alpha.detach().to(device=dev, dtype=dt)
        )
        return routed

    def _compute_bottleneck_gate(self, mid_norm: torch.Tensor) -> torch.Tensor:
        w_down = self.gate_down.weight
        w_up = self.gate_up.weight
        alpha = self.gate_alpha
        if not torch.is_autocast_enabled():
            if w_down.dtype != mid_norm.dtype:
                w_down = w_down.to(mid_norm.dtype)
            if w_up.dtype != mid_norm.dtype:
                w_up = w_up.to(mid_norm.dtype)
            if alpha.dtype != mid_norm.dtype:
                alpha = alpha.to(mid_norm.dtype)
            h = F.silu(F.linear(mid_norm, w_down))
            delta = torch.tanh(F.linear(h, w_up))
        else:
            h = F.silu(F.linear(mid_norm, w_down))
            delta = torch.tanh(F.linear(h, w_up))
            if alpha.dtype != delta.dtype:
                alpha = alpha.to(delta.dtype)

        gate = 1.0 + alpha * delta
        if gate.dtype != mid_norm.dtype and not torch.is_autocast_enabled():
            gate = gate.to(mid_norm.dtype)

        if not torch.compiler.is_compiling():
            g_det = gate.detach()
            self._last_gate_mean = g_det.mean()
            self._last_gate_std = g_det.std(unbiased=False)
            self._last_gate_neg_frac = (g_det < 0).to(torch.float32).mean()
            if g_det.ndim >= 2:
                flat_g = g_det.reshape(-1, g_det.shape[-1])
                self._last_gate_tok_std = flat_g.std(dim=0, unbiased=False).mean()
            else:
                self._last_gate_tok_std = g_det.new_zeros(())
        return gate

    def _project_b_routed(self, mid: torch.Tensor) -> torch.Tensor:
        mid_norm = self.mid_norm(mid)
        gate = self._compute_bottleneck_gate(mid_norm)
        mid_routed = mid_norm * gate

        if self.fast_ternary_autograd or self.use_fp8_mm_b:
            out_dtype_b = (
                torch.get_autocast_dtype(mid_routed.device.type)
                if torch.is_autocast_enabled()
                else mid_routed.dtype
            )
            cwb, csb, cwbs, cwbt, cwb_fp8, cwb_fp8_t = self._get_cached_b(out_dtype_b)
            return FastTernaryLinearFn.apply(
                mid_routed,
                self.weight_b,
                self.bias,
                self.eps,
                False,
                self.use_int8_mm_b,
                self.use_fp8_mm_b,
                self.use_triton_kernels,
                cwb,
                csb,
                cwbs,
                None,
                None,
                self.use_fused_int8_fwd_b,
                self.use_int8_bwd_dx_b,
                cwbt,
                self.use_fp8_bwd_b,
                self.fp8_grad_dtype,
                cwb_fp8,
                cwb_fp8_t,
                None,
                None,
                self.fp8_fast_accum_b,
            )

        if self.use_int8_mm_b:
            return Int8TernaryLinearFn.apply(
                mid_routed, self.weight_b, self.bias, self.eps, False
            )

        mid_q = _ste_activations_8bit(mid_routed, self.eps)
        w_b = _ste_ternary_weights(self.weight_b, self.eps)
        if not torch.is_autocast_enabled() and w_b.dtype != mid_q.dtype:
            w_b = w_b.to(mid_q.dtype)
            bias = self.bias.to(mid_q.dtype) if self.bias is not None else None
        else:
            bias = self.bias
        return F.linear(mid_q, w_b, bias)

    def forward_from_swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Execute fused SwiGLU Stage A followed by bottleneck micro-routing and Stage B."""
        assert self.in_norm is not None
        out_dtype_a = (
            torch.get_autocast_dtype(gate.device.type)
            if torch.is_autocast_enabled()
            else gate.dtype
        )
        cwa, csa, cwas, cwat, cwa_fp8, cwa_fp8_t = self._get_cached_a(out_dtype_a)
        if self._can_run_fp8_shape(gate, self.in_features, self.rank, self.use_fp8_mm_a):
            mid = FusedSwiGLURMSNormFP8LinearFn.apply(
                gate,
                up,
                self.in_norm.weight,
                self.weight_a,
                None,
                self.in_norm.eps,
                self.eps,
                False,
                self.use_triton_kernels,
                cwa,
                csa,
                cwas,
                cwa_fp8,
                cwa_fp8_t,
                self.use_fp8_bwd_a,
                self.fp8_grad_dtype,
                self.fp8_fast_accum_a,
            )
        else:
            mid = FusedSwiGLURMSNormTernaryLinearFn.apply(
                gate,
                up,
                self.in_norm.weight,
                self.weight_a,
                None,
                self.in_norm.eps,
                self.eps,
                False,
                self.use_int8_mm_a,
                self.use_triton_kernels,
                cwa,
                csa,
                cwas,
                self.use_fused_int8_fwd_a,
                self.use_int8_bwd_dx_a,
                cwat,
            )
        return self._project_b_routed(mid)

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_act: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        eff_in_norm = self.in_norm if self.in_norm is not None else fused_in_norm
        if self.fast_ternary_autograd or self.use_fp8_mm_a:
            out_dtype_a = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled()
                else x.dtype
            )
            cwa, csa, cwas, cwat, cwa_fp8, cwa_fp8_t = self._get_cached_a(out_dtype_a)
            if eff_in_norm is not None and x.is_cuda and self._can_run_fp8_shape(
                x, self.in_features, self.rank, self.use_fp8_mm_a
            ):
                mid = FusedRMSNormFP8LinearFn.apply(
                    x,
                    eff_in_norm.weight,
                    self.weight_a,
                    None,
                    eff_in_norm.eps,
                    self.eps,
                    False,
                    self.use_triton_kernels,
                    cwa,
                    csa,
                    cwas,
                    cwa_fp8,
                    cwa_fp8_t,
                    self.use_fp8_bwd_a,
                    self.fp8_grad_dtype,
                    self.fp8_fast_accum_a,
                )
            elif eff_in_norm is not None and not self.use_fp8_mm_a and x.is_cuda:
                mid = FusedRMSNormTernaryLinearFn.apply(
                    x,
                    eff_in_norm.weight,
                    self.weight_a,
                    None,
                    eff_in_norm.eps,
                    self.eps,
                    False,
                    self.use_int8_mm_a,
                    self.use_triton_kernels,
                    cwa,
                    csa,
                    cwas,
                    self.use_fused_int8_fwd_a,
                    self.use_int8_bwd_dx_a,
                    cwat,
                )
            else:
                x_norm = x if eff_in_norm is None else eff_in_norm(x)
                pq_i8, pq_sx = (
                    prequant_act
                    if (prequant_act is not None and eff_in_norm is None)
                    else (None, None)
                )
                pq_fp8, pq_sx_fp8 = (
                    prequant_fp8
                    if (prequant_fp8 is not None and eff_in_norm is None)
                    else (None, None)
                )
                mid = FastTernaryLinearFn.apply(
                    x_norm,
                    self.weight_a,
                    None,
                    self.eps,
                    False,
                    self.use_int8_mm_a,
                    self.use_fp8_mm_a,
                    self.use_triton_kernels,
                    cwa,
                    csa,
                    cwas,
                    pq_i8,
                    pq_sx,
                    self.use_fused_int8_fwd_a,
                    self.use_int8_bwd_dx_a,
                    cwat,
                    self.use_fp8_bwd_a,
                    self.fp8_grad_dtype,
                    cwa_fp8,
                    cwa_fp8_t,
                    pq_fp8,
                    pq_sx_fp8,
                    self.fp8_fast_accum_a,
                )
        elif self.use_int8_mm_a:
            x_norm = x if eff_in_norm is None else eff_in_norm(x)
            mid = Int8TernaryLinearFn.apply(x_norm, self.weight_a, None, self.eps, False)
        else:
            x_norm = x if eff_in_norm is None else eff_in_norm(x)
            x_q = _ste_activations_8bit(x_norm, self.eps)
            w_a = _ste_ternary_weights(self.weight_a, self.eps)
            if not torch.is_autocast_enabled() and w_a.dtype != x_q.dtype:
                w_a = w_a.to(x_q.dtype)
            mid = F.linear(x_q, w_a)

        return self._project_b_routed(mid)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, gate_dim={self.gate_dim}"


def _replace_lowrank_modules_with_routed(module: nn.Module, gate_dim: int) -> int:
    replaced = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, RoutedLowRankBitLinear):
            continue
        if isinstance(child, LowRankBitLinear):
            setattr(module, child_name, RoutedLowRankBitLinear.from_lowrank(child, gate_dim=gate_dim))
            replaced += 1
        else:
            replaced += _replace_lowrank_modules_with_routed(child, gate_dim=gate_dim)
    return replaced


def patch_d1_bottleneck_routing(
    model: nn.Module,
    cfg: Any = None,
    *,
    gate_dim: int = 16,
) -> dict[str, Any]:
    """Patch all LowRankBitLinear modules in-place with RoutedLowRankBitLinear (D1 ISOLATED)."""
    if any(isinstance(m, (HyperloopSandwichCore, SinkhornMHCConnection)) for m in model.modules()):
        raise RuntimeError(
            "STRICT ISOLATION VIOLATION: d1_bottleneck_routing cannot be applied to a d2_recurrent_mhc model."
        )

    baseline_stats = compute_packed_bytes_breakdown(model)
    num_routed = _replace_lowrank_modules_with_routed(model, gate_dim=gate_dim)
    if num_routed == 0:
        raise RuntimeError(
            "d1_bottleneck_routing found 0 LowRankBitLinear layers to patch. "
            "Check model.bitlinear.mode == 'lowrank_bitlinear'."
        )

    if hasattr(model, "_cached_quant_modules"):
        model._cached_quant_modules = None  # type: ignore[assignment]

    patched_stats = compute_packed_bytes_breakdown(model)
    overhead_bytes = patched_stats["total_bytes"] - baseline_stats["total_bytes"]
    overhead_pct = 100.0 * overhead_bytes / max(1.0, baseline_stats["total_bytes"])

    meta = {
        "ablation": "d1_bottleneck_routing",
        "gate_dim": int(gate_dim),
        "num_routed_layers": int(num_routed),
        "baseline_packed_total_mb": baseline_stats["packed_total_mb"],
        "patched_packed_total_mb": patched_stats["packed_total_mb"],
        "packed_routing_mb": patched_stats["packed_routing_mb"],
        "overhead_bytes": overhead_bytes,
        "overhead_pct": overhead_pct,
    }
    model._d1_routing_meta = meta  # type: ignore[attr-defined]
    return meta


@torch.no_grad()
def collect_d1_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect packed-MB breakdown and per-layer gate std / alpha magnitude diagnostics for D1."""
    pb = compute_packed_bytes_breakdown(model)
    meta = getattr(model, "_d1_routing_meta", None) or {}
    base_mb = float(meta.get("baseline_packed_total_mb", pb["packed_total_mb"]))
    overhead_pct = 100.0 * (pb["packed_total_mb"] - base_mb) / max(1e-9, base_mb)

    diag: dict[str, float] = {
        "packed_total_mb": pb["packed_total_mb"],
        "packed_linear_mb": pb["packed_linear_mb"],
        "packed_engram_mb": pb["packed_engram_mb"],
        "packed_routing_mb": pb["packed_routing_mb"],
        "packed_other_mb": pb["packed_other_mb"],
        "packed_overhead_pct": overhead_pct,
    }

    routed_mods: list[tuple[str, RoutedLowRankBitLinear]] = [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, RoutedLowRankBitLinear)
    ]
    diag["d1_num_routed_layers"] = float(len(routed_mods))
    if not routed_mods:
        return diag

    alpha_abs_means: list[float] = []
    alpha_abs_maxs: list[float] = []
    alpha_sq_means: list[float] = []
    gate_means: list[float] = []
    gate_stds: list[float] = []
    gate_tok_stds: list[float] = []
    gate_neg_fracs: list[float] = []

    attn_alphas: list[float] = []
    mlp_alphas: list[float] = []
    attn_gate_stds: list[float] = []
    mlp_gate_stds: list[float] = []

    per_layer_alpha: dict[int, list[float]] = {}
    per_layer_gstd: dict[int, list[float]] = {}

    for name, mod in routed_mods:
        a = mod.gate_alpha.detach().float()
        a_abs_mean = float(a.abs().mean().item())
        a_abs_max = float(a.abs().max().item())
        a_sq_mean = float((a * a).mean().item())
        alpha_abs_means.append(a_abs_mean)
        alpha_abs_maxs.append(a_abs_max)
        alpha_sq_means.append(a_sq_mean)

        is_attn = ".attn." in name
        is_mlp = ".mlp." in name
        if is_attn:
            attn_alphas.append(a_abs_mean)
        elif is_mlp:
            mlp_alphas.append(a_abs_mean)

        layer_idx: int | None = None
        parts = name.split(".")
        if len(parts) >= 2 and parts[0] == "layers" and parts[1].isdigit():
            layer_idx = int(parts[1])
            per_layer_alpha.setdefault(layer_idx, []).append(a_abs_mean)

        if mod._last_gate_mean is not None:
            g_mean = float(mod._last_gate_mean.float().item())
            g_std = float(mod._last_gate_std.float().item()) if mod._last_gate_std is not None else 0.0
            g_tstd = (
                float(mod._last_gate_tok_std.float().item())
                if mod._last_gate_tok_std is not None
                else 0.0
            )
            g_neg = (
                float(mod._last_gate_neg_frac.float().item())
                if mod._last_gate_neg_frac is not None
                else 0.0
            )
            gate_means.append(g_mean)
            gate_stds.append(g_std)
            gate_tok_stds.append(g_tstd)
            gate_neg_fracs.append(g_neg)
            if is_attn:
                attn_gate_stds.append(g_std)
            elif is_mlp:
                mlp_gate_stds.append(g_std)
            if layer_idx is not None:
                per_layer_gstd.setdefault(layer_idx, []).append(g_std)

    diag["d1_alpha_abs_mean"] = sum(alpha_abs_means) / len(alpha_abs_means)
    diag["d1_alpha_abs_max"] = max(alpha_abs_maxs)
    diag["d1_alpha_rms"] = math.sqrt(sum(alpha_sq_means) / len(alpha_sq_means))
    if attn_alphas:
        diag["d1_attn_alpha_abs_mean"] = sum(attn_alphas) / len(attn_alphas)
    if mlp_alphas:
        diag["d1_mlp_alpha_abs_mean"] = sum(mlp_alphas) / len(mlp_alphas)

    if gate_means:
        diag["d1_gate_mean"] = sum(gate_means) / len(gate_means)
        diag["d1_gate_std_mean"] = sum(gate_stds) / len(gate_stds)
        diag["d1_gate_std_max"] = max(gate_stds)
        diag["d1_gate_tok_std_mean"] = sum(gate_tok_stds) / len(gate_tok_stds)
        diag["d1_gate_neg_frac_mean"] = sum(gate_neg_fracs) / len(gate_neg_fracs)
        diag["d1_gate_neg_frac_max"] = max(gate_neg_fracs)
    if attn_gate_stds:
        diag["d1_attn_gate_std"] = sum(attn_gate_stds) / len(attn_gate_stds)
    if mlp_gate_stds:
        diag["d1_mlp_gate_std"] = sum(mlp_gate_stds) / len(mlp_gate_stds)

    for idx in sorted(per_layer_alpha):
        vals_a = per_layer_alpha[idx]
        diag[f"d1_layer_{idx}_alpha_abs_mean"] = sum(vals_a) / len(vals_a)
        vals_g = per_layer_gstd.get(idx)
        if vals_g:
            diag[f"d1_layer_{idx}_gate_std"] = sum(vals_g) / len(vals_g)

    return diag


# =============================================================================
# ABLATION D2: Hyperloop-BitNet (Recurrent Depth + 2-Stream Sinkhorn mHC — ISOLATED)
# =============================================================================


def sinkhorn_knopp(
    logits: torch.Tensor,
    num_iters: int = 3,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Project square logit matrices ``(..., n, n)`` onto the Birkhoff doubly-stochastic manifold.

    For ``n == 2``, exploits the exact 2x2 Sinkhorn cross-ratio gauge invariance
    ``(L_00 + L_11) - (L_01 + L_10)`` via centrosymmetrization ``0.5 * (L + flip(L))``
    before executing ``num_iters`` Sinkhorn-Knopp alternating row/column normalizations.
    This guarantees FP32 machine-precision doubly stochasticity (``row_sum == 1``,
    ``col_sum == 1``) AND matches infinite-step Sinkhorn in both forward and backward
    passes in just 3 iterations.
    """
    if logits.ndim < 2 or logits.shape[-1] != logits.shape[-2]:
        raise ValueError(
            f"sinkhorn_knopp expects square matrices (..., n, n), got {tuple(logits.shape)}."
        )
    if num_iters < 1:
        raise ValueError(f"sinkhorn_knopp num_iters must be >= 1, got {num_iters}.")

    x = logits.float()
    if x.shape[-1] == 2:
        x = 0.5 * (x + x.flip(-2, -1))
    x = x - x.amax(dim=(-2, -1), keepdim=True)
    p = torch.exp(x)
    for _ in range(num_iters):
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=eps)
        p = p / p.sum(dim=-2, keepdim=True).clamp(min=eps)
    return p


class SinkhornMHCConnection(nn.Module):
    """2-Stream Manifold-Constrained Hyper-Connection (mHC) with 3-step Sinkhorn-Knopp mixing.

    Maintains ``num_steps`` distinct per-loop bias/scale slots (e.g., 3 slots for a Core
    block looped 3 times; 1 slot for unshared Prelude/Coda blocks) plus a lightweight
    per-token dynamic router ``R^{2D} -> R^8`` (strictly causal).
    """

    def __init__(
        self,
        hidden_size: int,
        num_steps: int = 1,
        *,
        sinkhorn_iters: int = 3,
        rms_norm_eps: float = 1e-6,
        stream_parity: int = 0,
    ) -> None:
        super().__init__()
        if num_steps < 1:
            raise ValueError(f"SinkhornMHCConnection num_steps must be >= 1, got {num_steps}.")
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}.")

        self.hidden_size = int(hidden_size)
        self.num_steps = int(num_steps)
        self.sinkhorn_iters = int(sinkhorn_iters)

        self.stream_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.dynamic_proj = nn.Linear(2 * self.hidden_size, 8, bias=False)
        nn.init.normal_(self.dynamic_proj.weight, mean=0.0, std=0.02)

        # Gentle dynamic amplitudes per step (DeepSeek mHC style)
        self.alpha_res = nn.Parameter(torch.full((self.num_steps,), 0.05, dtype=torch.float32))
        self.alpha_pre = nn.Parameter(torch.full((self.num_steps,), 0.05, dtype=torch.float32))
        self.alpha_post = nn.Parameter(torch.full((self.num_steps,), 0.05, dtype=torch.float32))

        # Near-identity doubly-stochastic init (~95.3% preserve, ~4.7% mix) with smooth gradients
        init_res = torch.tensor([[1.5, -1.5], [-1.5, 1.5]], dtype=torch.float32)
        self.bias_res = nn.Parameter(init_res.unsqueeze(0).repeat(self.num_steps, 1, 1).clone())

        # Gentle alternating symmetry-breaking on pre/post biases preserving exact unit mean gain
        sign = 1.0 if (stream_parity % 2 == 0) else -1.0
        init_pre = torch.tensor([0.25 * sign, -0.25 * sign], dtype=torch.float32)
        init_post = torch.tensor([0.25 * sign, -0.25 * sign], dtype=torch.float32)
        self.bias_pre = nn.Parameter(init_pre.unsqueeze(0).repeat(self.num_steps, 1).clone())
        self.bias_post = nn.Parameter(init_post.unsqueeze(0).repeat(self.num_steps, 1).clone())

        # Detached per-step diagnostic scalar caches (zero CPU sync during forward)
        self._last_entropy: list[torch.Tensor | None] = [None] * self.num_steps
        self._last_diag_mean: list[torch.Tensor | None] = [None] * self.num_steps
        self._last_row_err: list[torch.Tensor | None] = [None] * self.num_steps
        self._last_col_err: list[torch.Tensor | None] = [None] * self.num_steps
        self._last_h_pre_s0: list[torch.Tensor | None] = [None] * self.num_steps
        self._last_h_post_mean: list[torch.Tensor | None] = [None] * self.num_steps

    def prepare(
        self,
        streams: torch.Tensor,
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(x_in, h_res, h_post)`` from 2-stream state ``(B, T, 2, D)``."""
        bsz, seq_len, num_streams, dim = streams.shape
        if num_streams != 2:
            raise ValueError(f"Expected 2 streams, got shape {tuple(streams.shape)}.")

        h_norm = self.stream_norm(streams)
        h_flat = h_norm.reshape(bsz, seq_len, 2 * dim)
        w_dyn = self.dynamic_proj.weight
        if not torch.is_autocast_enabled() and w_dyn.dtype != h_flat.dtype:
            w_dyn = w_dyn.to(h_flat.dtype)
        dyn = F.linear(h_flat, w_dyn).float()

        dyn_res = (2.0 * torch.tanh(dyn[..., :4])).view(bsz, seq_len, 2, 2)
        dyn_pre = 2.0 * torch.tanh(dyn[..., 4:6])
        dyn_post = 2.0 * torch.tanh(dyn[..., 6:8])

        logits_res = (
            self.bias_res[step_idx].float() + self.alpha_res[step_idx].float() * dyn_res
        )
        logits_pre = (
            self.bias_pre[step_idx].float() + self.alpha_pre[step_idx].float() * dyn_pre
        )
        logits_post = (
            self.bias_post[step_idx].float() + self.alpha_post[step_idx].float() * dyn_post
        )

        h_res = sinkhorn_knopp(logits_res, num_iters=self.sinkhorn_iters)  # (B, T, 2, 2) FP32
        h_pre = F.softmax(logits_pre, dim=-1)                              # (B, T, 2) FP32
        h_post = 2.0 * torch.sigmoid(logits_post)                          # (B, T, 2) FP32

        if not torch.compiler.is_compiling():
            p_det = h_res.detach()
            row_ent = -(p_det * p_det.clamp(min=1e-12).log()).sum(dim=-1).mean()
            self._last_entropy[step_idx] = row_ent
            self._last_diag_mean[step_idx] = 0.5 * (p_det[..., 0, 0] + p_det[..., 1, 1]).mean()
            self._last_row_err[step_idx] = (p_det.sum(dim=-1) - 1.0).abs().max()
            self._last_col_err[step_idx] = (p_det.sum(dim=-2) - 1.0).abs().max()
            self._last_h_pre_s0[step_idx] = h_pre.detach()[..., 0].mean()
            self._last_h_post_mean[step_idx] = h_post.detach().mean()

        h_pre_cast = h_pre.to(streams.dtype)
        x_in = h_pre_cast[..., 0:1] * streams[:, :, 0, :] + h_pre_cast[..., 1:2] * streams[:, :, 1, :]
        return x_in, h_res.to(streams.dtype), h_post.to(streams.dtype)

    @staticmethod
    def combine(
        streams: torch.Tensor,
        h_res: torch.Tensor,
        h_post: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        """Mix 2 streams via doubly-stochastic ``h_res`` and inject ``h_post * delta``."""
        s0 = streams[:, :, 0, :]
        s1 = streams[:, :, 1, :]
        m0 = h_res[..., 0, 0:1] * s0 + h_res[..., 0, 1:2] * s1 + h_post[..., 0:1] * delta
        m1 = h_res[..., 1, 0:1] * s0 + h_res[..., 1, 1:2] * s1 + h_post[..., 1:2] * delta
        return torch.stack([m0, m1], dim=-2)


class HyperloopSandwichCore(nn.Module):
    """Sandwich Recurrent Transformer core (1 Prelude + K Core x L Loops + 1 Coda) with 2-Stream mHC.

    Drop-in replacement for ``model.layers`` (stored as ``nn.ModuleList([core])``) so
    ``DummyQwenHybridModel`` executes 14 effective layers (1 + 4*3 + 1) at <= baseline
    packed inference bytes without touching any base repository files.
    """

    def __init__(
        self,
        prelude: HybridTransformerBlock,
        core_blocks: list[HybridTransformerBlock],
        coda: HybridTransformerBlock,
        *,
        hidden_size: int,
        num_loops: int = 3,
        sinkhorn_iters: int = 3,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if len(core_blocks) < 1:
            raise ValueError("HyperloopSandwichCore requires at least 1 core block.")
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}.")

        self.hidden_size = int(hidden_size)
        self.num_core_blocks = len(core_blocks)
        self.num_loops = int(num_loops)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.effective_layers = 1 + self.num_core_blocks * self.num_loops + 1

        self.prelude = prelude
        self.core_blocks = nn.ModuleList(core_blocks)
        self.coda = coda

        # 2-Stream Sinkhorn mHC connections for Prelude, each Core block (num_loops slots), and Coda
        self.prelude_mhc = SinkhornMHCConnection(
            self.hidden_size,
            num_steps=1,
            sinkhorn_iters=self.sinkhorn_iters,
            rms_norm_eps=rms_norm_eps,
            stream_parity=0,
        )
        self.core_mhcs = nn.ModuleList(
            [
                SinkhornMHCConnection(
                    self.hidden_size,
                    num_steps=self.num_loops,
                    sinkhorn_iters=self.sinkhorn_iters,
                    rms_norm_eps=rms_norm_eps,
                    stream_parity=c_idx + 1,
                )
                for c_idx in range(self.num_core_blocks)
            ]
        )
        self.coda_mhc = SinkhornMHCConnection(
            self.hidden_size,
            num_steps=1,
            sinkhorn_iters=self.sinkhorn_iters,
            rms_norm_eps=rms_norm_eps,
            stream_parity=self.num_core_blocks + 1,
        )

        # Tiny per-loop step embedding & FiLM gate so shared Core blocks distinguish loops 0..L-1
        self.loop_emb = nn.Parameter(torch.randn(self.num_loops, self.hidden_size) * 0.02)
        self.loop_gate = nn.Parameter(torch.zeros(self.num_loops, self.hidden_size))

        # Loop-aware Engram gating logits (2 * sigmoid(0) == 1.0 at init)
        self.loop_engram_logits = nn.Parameter(
            torch.zeros(self.num_loops, self.num_core_blocks, dtype=torch.float32)
        )

        # Learned convex combination collapsing 2 streams back to 1 residual vector after Coda
        self.stream_merge_logits = nn.Parameter(torch.zeros(2, dtype=torch.float32))

        # Per-loop detached diagnostic caches (zero CPU sync during forward)
        self._last_loop_cos: list[torch.Tensor | None] = [None] * self.num_loops
        self._last_loop_delta_ratio: list[torch.Tensor | None] = [None] * self.num_loops
        self._last_loop_norm_ratio: list[torch.Tensor | None] = [None] * self.num_loops
        self._last_loop_stream_cos: list[torch.Tensor | None] = [None] * self.num_loops

    @property
    def engram(self) -> EngramTable | None:
        """Return first EngramTable (read-only property, invisible to state_dict/parameters)."""
        for blk in (self.prelude, *self.core_blocks, self.coda):
            if blk.engram is not None:
                return blk.engram
        return None

    def _run_block_delta(
        self,
        block: HybridTransformerBlock,
        x_mod: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_ids: torch.Tensor,
        mem_len: int,
        engram_indices: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        loop_engram_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if block.is_mla:
            attn_out, _ = block.attn(
                block.input_norm(x_mod),
                cos,
                sin,
                past_kv=None,
                use_cache=False,
                attn_mask=attn_mask,
            )
        else:
            attn_out = block.attn(block.input_norm(x_mod), cos, sin)
        h = x_mod + attn_out

        if block.engram is not None:
            if mem_len > 0:
                mem_slice = h[:, :mem_len, :]
                tok_slice = h[:, mem_len:, :]
                eng_delta = block.engram(tok_slice, input_ids, precomputed_indices=engram_indices)
                if loop_engram_scale is not None:
                    eng_delta = eng_delta * loop_engram_scale.to(eng_delta.dtype)
                h = torch.cat([mem_slice, tok_slice + eng_delta], dim=1)
            else:
                eng_delta = block.engram(h, input_ids, precomputed_indices=engram_indices)
                if loop_engram_scale is not None:
                    eng_delta = eng_delta * loop_engram_scale.to(eng_delta.dtype)
                h = h + eng_delta

        mlp_out = block.mlp(block.post_attn_norm(h))
        return (h + mlp_out) - x_mod

    def _apply_loop_modulation(self, x_in: torch.Tensor, loop_idx: int) -> torch.Tensor:
        l_emb = self.loop_emb[loop_idx]
        l_gate = self.loop_gate[loop_idx]
        if l_emb.dtype != x_in.dtype:
            l_emb = l_emb.to(x_in.dtype)
        if l_gate.dtype != x_in.dtype:
            l_gate = l_gate.to(x_in.dtype)
        scale = 1.0 + 0.1 * torch.tanh(l_gate)
        return x_in * scale + l_emb

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_ids: torch.Tensor,
        mem_len: int,
        engram_indices: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Hoist deterministic N-gram hashing once across Prelude, all Core loops, and Coda
        if engram_indices is None:
            first_eng = self.engram
            if first_eng is not None:
                engram_indices = first_eng.compute_hash_indices(input_ids)

        # Expand single residual vector into 2 parallel streams: (B, T, 2, D)
        streams = torch.stack([x, x], dim=-2)

        # 1. Unshared Prelude (Edge 1.58-Bit)
        x_in, h_res, h_post = self.prelude_mhc.prepare(streams, step_idx=0)
        delta = self._run_block_delta(
            self.prelude, x_in, cos, sin, input_ids, mem_len, engram_indices, attn_mask
        )
        streams = self.prelude_mhc.combine(streams, h_res, h_post, delta)

        # 2. Recurrent Core (4 higher-capacity blocks x 3 loops = 12 core layers)
        engram_scales = 2.0 * torch.sigmoid(self.loop_engram_logits.float())
        for loop_idx in range(self.num_loops):
            h_before = streams.detach().float().mean(dim=-2) if not torch.compiler.is_compiling() else None

            for c_idx in range(self.num_core_blocks):
                core_block = self.core_blocks[c_idx]
                mhc = self.core_mhcs[c_idx]
                x_in, h_res, h_post = mhc.prepare(streams, step_idx=loop_idx)
                x_mod = self._apply_loop_modulation(x_in, loop_idx)
                e_scale = engram_scales[loop_idx, c_idx] if core_block.engram is not None else None
                delta = self._run_block_delta(
                    core_block,
                    x_mod,
                    cos,
                    sin,
                    input_ids,
                    mem_len,
                    engram_indices,
                    attn_mask,
                    loop_engram_scale=e_scale,
                )
                streams = mhc.combine(streams, h_res, h_post, delta)

            if not torch.compiler.is_compiling() and h_before is not None:
                s_det = streams.detach().float()
                h_after = s_det.mean(dim=-2)
                self._last_loop_cos[loop_idx] = F.cosine_similarity(
                    h_before, h_after, dim=-1, eps=1e-6
                ).mean()
                in_norm = h_before.norm(dim=-1).clamp(min=1e-6)
                out_norm = h_after.norm(dim=-1)
                diff_norm = (h_after - h_before).norm(dim=-1)
                self._last_loop_delta_ratio[loop_idx] = (diff_norm / in_norm).mean()
                self._last_loop_norm_ratio[loop_idx] = (out_norm / in_norm).mean()
                self._last_loop_stream_cos[loop_idx] = F.cosine_similarity(
                    s_det[:, :, 0, :], s_det[:, :, 1, :], dim=-1, eps=1e-6
                ).mean()

        # 3. Unshared Coda (Edge 1.58-Bit)
        x_in, h_res, h_post = self.coda_mhc.prepare(streams, step_idx=0)
        delta = self._run_block_delta(
            self.coda, x_in, cos, sin, input_ids, mem_len, engram_indices, attn_mask
        )
        streams = self.coda_mhc.combine(streams, h_res, h_post, delta)

        # 4. Collapse 2 streams back to (B, T, D)
        merge_w = F.softmax(self.stream_merge_logits.float(), dim=-1).to(streams.dtype)
        return merge_w[0] * streams[:, :, 0, :] + merge_w[1] * streams[:, :, 1, :]

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        full_input_ids: torch.Tensor,
        past_kv: Any | None,
        past_engram_conv: Any | None,
    ) -> tuple[torch.Tensor, Any, Any]:
        """Incremental MLA cached forward storing compressed KV + Engram conv per effective layer."""
        total_steps = self.effective_layers
        if past_kv is None:
            step_past_kvs: list[MLAKVCache | None] = [None] * total_steps
        else:
            # past_kv = (prelude_c_kv_tensor, list_of_step_kvs)
            step_past_kvs = list(past_kv[1])
        if past_engram_conv is None:
            step_past_convs: list[torch.Tensor | None] = [None] * total_steps
        else:
            step_past_convs = list(past_engram_conv)

        new_kvs: list[MLAKVCache] = []
        new_convs: list[torch.Tensor | None] = []
        streams = torch.stack([x, x], dim=-2)
        step_cursor = 0

        def _run_cached_step(
            block: HybridTransformerBlock,
            mhc: SinkhornMHCConnection,
            mhc_step_idx: int,
            loop_idx: int | None,
            e_scale: torch.Tensor | None,
        ) -> None:
            nonlocal streams, step_cursor
            if not block.is_mla:
                raise RuntimeError("forward_cached requires backend='mla' blocks.")
            x_in, h_res, h_post = mhc.prepare(streams, step_idx=mhc_step_idx)
            x_mod = self._apply_loop_modulation(x_in, loop_idx) if loop_idx is not None else x_in
            attn_out, present_kv = block.attn(
                block.input_norm(x_mod),
                cos,
                sin,
                past_kv=step_past_kvs[step_cursor],
                use_cache=True,
            )
            assert present_kv is not None
            h = x_mod + attn_out
            new_conv: torch.Tensor | None = None
            if block.engram is not None:
                eng_delta, new_conv = block.engram.forward_with_cache(
                    h,
                    full_input_ids=full_input_ids,
                    past_conv_state=step_past_convs[step_cursor],
                )
                if e_scale is not None:
                    eng_delta = eng_delta * e_scale.to(eng_delta.dtype)
                h = h + eng_delta
            mlp_out = block.mlp(block.post_attn_norm(h))
            delta = (h + mlp_out) - x_mod
            streams = mhc.combine(streams, h_res, h_post, delta)
            new_kvs.append(present_kv)
            new_convs.append(new_conv)
            step_cursor += 1

        _run_cached_step(self.prelude, self.prelude_mhc, 0, None, None)

        engram_scales = 2.0 * torch.sigmoid(self.loop_engram_logits.float())
        for loop_idx in range(self.num_loops):
            for c_idx in range(self.num_core_blocks):
                blk = self.core_blocks[c_idx]
                es = engram_scales[loop_idx, c_idx] if blk.engram is not None else None
                _run_cached_step(blk, self.core_mhcs[c_idx], loop_idx, loop_idx, es)

        _run_cached_step(self.coda, self.coda_mhc, 0, None, None)

        merge_w = F.softmax(self.stream_merge_logits.float(), dim=-1).to(streams.dtype)
        out = merge_w[0] * streams[:, :, 0, :] + merge_w[1] * streams[:, :, 1, :]
        # Expose new_kvs[0][0] (shape B x L x kv_lora_rank) at index 0 for DummyQwenHybridModel
        return out, (new_kvs[0][0], new_kvs), new_convs


def _select_core_engram_indices(num_core: int, core_engram_budget: int) -> tuple[int, ...]:
    """Select <= core_engram_budget distinct Core block indices matching baseline depth profile."""
    k = max(0, min(int(core_engram_budget), int(num_core)))
    if k == 0:
        return ()
    if k == num_core:
        return tuple(range(num_core))
    if num_core == 4 and k == 3:
        # Leaves Core 0 as pure attention entry (matching baseline layers 0 & 1 without Engram)
        return (1, 2, 3)
    if num_core == 4 and k == 2:
        return (1, 3)
    # Evenly spaced toward deeper core positions
    start = num_core - k
    return tuple(range(start, num_core))


def _estimate_core_block_bytes(
    cfg: ModelConfig,
    *,
    target_bits: float | None,
    intermediate_size: int,
    has_engram: bool,
) -> tuple[float, float, float]:
    """Analytically compute (unpadded_bytes, row_padded_bytes, theoretical_bytes) for 1 Core block."""
    h = cfg.hidden_size
    inter = int(intermediate_size)
    skip_in = bool(cfg.bitlinear.skip_redundant_double_norm)

    if cfg.backend == "mla":
        assert cfg.mla is not None
        mla = cfg.mla
        qk_hd = mla.qk_nope_head_dim + mla.qk_rope_head_dim
        shapes = [
            (h, mla.q_lora_rank, skip_in),
            (mla.q_lora_rank, mla.num_heads * qk_hd, skip_in),
            (h, mla.kv_lora_rank, skip_in),
            (mla.kv_lora_rank, mla.num_heads * (mla.qk_nope_head_dim + mla.v_head_dim), skip_in),
            (mla.num_heads * mla.v_head_dim, h, False),
            (h, inter, skip_in),
            (h, inter, skip_in),
            (inter, h, False),
        ]
        # input_norm + post_attn_norm + q_norm + kv_norm + w_kr
        non_lin_params = h + h + mla.q_lora_rank + mla.kv_lora_rank + (h * mla.qk_rope_head_dim)
    else:
        hd = h // cfg.num_heads
        shapes = [
            (h, cfg.num_heads * hd, False),
            (h, cfg.num_kv_heads * hd, False),
            (h, cfg.num_kv_heads * hd, False),
            (cfg.num_heads * hd, h, False),
            (h, inter, skip_in),
            (h, inter, skip_in),
            (inter, h, False),
        ]
        non_lin_params = h + h

    lin_unp = 0.0
    lin_pad = 0.0
    lin_th = 0.0
    mode = cfg.bitlinear.mode
    if cfg.bitlinear.enabled and mode == "lowrank_bitlinear":
        assert target_bits is not None
        rank_align = cfg.bitlinear.rank_align
        for in_f, out_f, skip_norm in shapes:
            exact_rank = (target_bits * in_f * out_f) / (TERNARY_BITS * (in_f + out_f))
            if rank_align is None:
                r = max(1, int(math.floor(exact_rank)))
            else:
                r = max(rank_align, int(round(exact_rank / float(rank_align))) * rank_align)
            n_a = r * in_f
            n_b = out_f * r
            lin_unp += ((n_a + n_b) * 2.0) / 8.0 + 8.0
            lin_pad += (
                r * math.ceil(in_f / 4) + out_f * math.ceil(r / 4) + 8.0
            )
            lin_th += ((n_a + n_b) * TERNARY_BITS) / 8.0 + 8.0
            if not skip_norm:
                non_lin_params += in_f
            non_lin_params += r  # mid_norm
    elif cfg.bitlinear.enabled and mode in ("1.58bit", "1bit", "bitlinear"):
        for in_f, out_f, skip_norm in shapes:
            n = in_f * out_f
            lin_unp += (n * 2.0) / 8.0 + 4.0
            lin_pad += out_f * math.ceil(in_f / 4) + 4.0
            lin_th += (n * TERNARY_BITS) / 8.0 + 4.0
            if not skip_norm:
                non_lin_params += in_f
    else:
        # Unquantized FP/BF16 linear layers
        for in_f, out_f, _ in shapes:
            non_lin_params += in_f * out_f

    engram_params = 0
    if has_engram and cfg.engram.enabled:
        num_tables = len(cfg.engram.ngram_orders) * cfg.engram.num_heads
        engram_dim = num_tables * cfg.engram.head_dim
        engram_params = (
            num_tables * cfg.engram.table_size * cfg.engram.head_dim
            + 2 * engram_dim * h
            + 3 * h
            + h * cfg.engram.conv_kernel_size
        )

    extra_bytes = float(non_lin_params + engram_params) * 2.0
    return (lin_unp + extra_bytes, lin_pad + extra_bytes, lin_th + extra_bytes)


def _estimate_mhc_and_loop_bytes(hidden_size: int, num_core: int, num_loops: int) -> float:
    """Exact BF16 byte count for all 2-stream mHC, loop embeddings, gates & merge logits."""
    # Per SinkhornMHCConnection(hidden_size, num_steps=S):
    #   stream_norm (H) + dynamic_proj (2*H*8) + alpha_{res,pre,post} (3*S) + bias_{res(4),pre(2),post(2)} (8*S)
    per_block_fixed = hidden_size + (2 * hidden_size * 8)
    total_blocks = 1 + num_core + 1
    total_steps = 1 + (num_core * num_loops) + 1
    mhc_params = total_blocks * per_block_fixed + 11 * total_steps
    # loop_emb (L*H) + loop_gate (L*H) + loop_engram_logits (L*K) + stream_merge_logits (2)
    loop_params = 2 * num_loops * hidden_size + (num_loops * num_core) + 2
    return float(mhc_params + loop_params) * 2.0


def _solve_iso_byte_core_config(
    base_cfg: ModelConfig,
    *,
    num_core: int,
    num_loops: int,
    core_engram_indices: tuple[int, ...],
    fixed_bytes_unp: float,
    fixed_bytes_pad: float,
    fixed_bytes_th: float,
    budget_unp: float,
    budget_pad: float,
    budget_th: float,
) -> tuple[float | None, int]:
    """Solve highest Core capacity (target_bits or intermediate_size) strictly <= baseline bytes."""
    mhc_bytes = _estimate_mhc_and_loop_bytes(base_cfg.hidden_size, num_core, num_loops)
    engram_set = set(core_engram_indices)

    def _fits(tb: float | None, inter: int) -> bool:
        tot_u = fixed_bytes_unp + mhc_bytes
        tot_p = fixed_bytes_pad + mhc_bytes
        tot_t = fixed_bytes_th + mhc_bytes
        for c_idx in range(num_core):
            cu, cp, ct = _estimate_core_block_bytes(
                base_cfg, target_bits=tb, intermediate_size=inter, has_engram=(c_idx in engram_set)
            )
            tot_u += cu
            tot_p += cp
            tot_t += ct
        return (tot_u <= budget_unp) and (tot_p <= budget_pad) and (tot_t <= budget_th)

    if base_cfg.bitlinear.enabled and base_cfg.bitlinear.mode == "lowrank_bitlinear":
        lo = 0.02
        hi = TERNARY_BITS - 1e-4
        best_tb = lo
        if not _fits(lo, base_cfg.intermediate_size):
            # Fallback for extremely tiny synthetic models: also shrink intermediate_size slightly
            inter = max(64, (base_cfg.intermediate_size // 2) & ~7)
            return lo, inter
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            if _fits(mid, base_cfg.intermediate_size):
                best_tb = mid
                lo = mid
            else:
                hi = mid
        return best_tb, base_cfg.intermediate_size

    # Non-lowrank mode (1.58bit / 1bit / fp_linear): solve highest intermediate_size multiple of 16
    lo_i = max(16, (base_cfg.hidden_size // 2) & ~15)
    hi_i = base_cfg.intermediate_size * 4
    best_i = lo_i
    while lo_i <= hi_i:
        mid_i = ((lo_i + hi_i) // 2) & ~15
        if mid_i < 16:
            break
        if _fits(None, mid_i):
            best_i = mid_i
            lo_i = mid_i + 16
        else:
            hi_i = mid_i - 16
    return base_cfg.bitlinear.target_bits, best_i


def patch_d2_recurrent_mhc(
    model: nn.Module,
    cfg: Any = None,
    *,
    num_core_blocks: int = 4,
    num_loops: int = 3,
    sinkhorn_iters: int = 3,
) -> dict[str, Any]:
    """Patch DummyQwenHybridModel into an iso-byte Hyperloop-BitNet with 2-Stream mHC (D2 ISOLATED)."""
    if not isinstance(model, DummyQwenHybridModel):
        raise TypeError(
            f"d2_recurrent_mhc expects DummyQwenHybridModel, got {type(model).__name__}."
        )
    if any(isinstance(m, RoutedLowRankBitLinear) for m in model.modules()):
        raise RuntimeError(
            "STRICT ISOLATION VIOLATION: d2_recurrent_mhc cannot be applied to a d1_bottleneck_routing model."
        )
    if len(model.layers) < 3:
        raise ValueError(
            f"d2_recurrent_mhc requires at least 3 baseline layers (prelude + core + coda), got {len(model.layers)}."
        )

    model_cfg = _resolve_model_cfg(model, cfg)
    baseline_stats = compute_packed_bytes_breakdown(model)
    first_param = next(model.parameters())
    target_device = first_param.device
    target_dtype = first_param.dtype

    # Reuse unshared Prelude (layer 0, Edge 1.58-Bit) and Coda (last layer, Edge 1.58-Bit)
    prelude = model.layers[0]
    coda = model.layers[-1]
    assert isinstance(prelude, HybridTransformerBlock)
    assert isinstance(coda, HybridTransformerBlock)

    eff_num_core = min(int(num_core_blocks), max(1, len(model.layers) - 2))
    baseline_engram_count = sum(1 for lyr in model.layers if getattr(lyr, "engram", None) is not None)
    edge_engram_count = int(prelude.engram is not None) + int(coda.engram is not None)
    core_engram_budget = max(0, baseline_engram_count - edge_engram_count)
    core_engram_indices = _select_core_engram_indices(eff_num_core, core_engram_budget)

    # Measure exact fixed bytes outside the replaced inner layers (Prelude + Coda + Embeddings + final norm)
    inner_layers_wrapper = nn.ModuleList(list(model.layers[1:-1]))
    inner_stats = compute_packed_bytes_breakdown(inner_layers_wrapper)
    fixed_unp = baseline_stats["total_bytes_unpadded"] - inner_stats["total_bytes_unpadded"]
    fixed_pad = baseline_stats["total_bytes_row_padded"] - inner_stats["total_bytes_row_padded"]
    fixed_th = (
        baseline_stats["total_bytes_theoretical_ternary"]
        - inner_stats["total_bytes_theoretical_ternary"]
    )

    core_target_bits, core_inter_size = _solve_iso_byte_core_config(
        model_cfg,
        num_core=eff_num_core,
        num_loops=int(num_loops),
        core_engram_indices=core_engram_indices,
        fixed_bytes_unp=fixed_unp,
        fixed_bytes_pad=fixed_pad,
        fixed_bytes_th=fixed_th,
        budget_unp=baseline_stats["total_bytes_unpadded"],
        budget_pad=baseline_stats["total_bytes_row_padded"],
        budget_th=baseline_stats["total_bytes_theoretical_ternary"],
    )

    def _build_core_blocks(tb: float | None, inter: int) -> list[HybridTransformerBlock]:
        core_bl_cfg = dataclasses.replace(
            model_cfg.bitlinear,
            target_bits=tb,
            edge_blocks_quant_mode=None,
        )
        core_eng_cfg = dataclasses.replace(
            model_cfg.engram,
            layer_indices=core_engram_indices,
        )
        core_model_cfg = dataclasses.replace(
            model_cfg,
            num_layers=eff_num_core,
            intermediate_size=inter,
            bitlinear=core_bl_cfg,
            engram=core_eng_cfg,
        )
        return [
            HybridTransformerBlock(core_model_cfg, layer_idx=c_idx)
            for c_idx in range(eff_num_core)
        ]

    core_blocks = _build_core_blocks(core_target_bits, core_inter_size)
    hyperloop = HyperloopSandwichCore(
        prelude=prelude,
        core_blocks=core_blocks,
        coda=coda,
        hidden_size=model_cfg.hidden_size,
        num_loops=int(num_loops),
        sinkhorn_iters=int(sinkhorn_iters),
        rms_norm_eps=model_cfg.rms_norm_eps,
    )
    hyperloop = hyperloop.to(device=target_device, dtype=target_dtype)

    model.layers = nn.ModuleList([hyperloop])
    # HyperloopSandwichCore hoists Engram hash indices once per forward internally
    model._first_engram_layer_idx = None
    model._cached_quant_modules = None

    # Exact post-construction iso-byte verification (shrink by tiny step if rounding ever exceeds)
    patched_stats = compute_packed_bytes_breakdown(model)
    if (
        patched_stats["total_bytes_unpadded"] > baseline_stats["total_bytes_unpadded"]
        or patched_stats["total_bytes_row_padded"] > baseline_stats["total_bytes_row_padded"]
    ):
        if core_target_bits is not None and model_cfg.bitlinear.mode == "lowrank_bitlinear":
            step_tb = core_target_bits
            while (
                step_tb > 0.02
                and (
                    patched_stats["total_bytes_unpadded"] > baseline_stats["total_bytes_unpadded"]
                    or patched_stats["total_bytes_row_padded"]
                    > baseline_stats["total_bytes_row_padded"]
                )
            ):
                step_tb = max(0.02, step_tb - 0.01)
                core_target_bits = step_tb
                new_core = _build_core_blocks(core_target_bits, core_inter_size)
                hyperloop.core_blocks = nn.ModuleList(
                    [blk.to(device=target_device, dtype=target_dtype) for blk in new_core]
                )
                patched_stats = compute_packed_bytes_breakdown(model)

    if (
        patched_stats["total_bytes"] > baseline_stats["total_bytes"]
        or patched_stats["total_bytes_unpadded"] > baseline_stats["total_bytes_unpadded"]
    ):
        raise RuntimeError(
            f"d2_recurrent_mhc iso-byte budget exceeded: patched={patched_stats['total_bytes']:.1f} B "
            f"> baseline={baseline_stats['total_bytes']:.1f} B."
        )
    if patched_stats["engram_bytes"] > baseline_stats["engram_bytes"]:
        raise RuntimeError(
            f"d2_recurrent_mhc Engram iso-byte budget exceeded: patched={patched_stats['engram_bytes']:.1f} B "
            f"> baseline={baseline_stats['engram_bytes']:.1f} B."
        )

    meta = {
        "ablation": "d2_recurrent_mhc",
        "num_core_blocks": eff_num_core,
        "num_loops": int(num_loops),
        "effective_layers": hyperloop.effective_layers,
        "sinkhorn_iters": int(sinkhorn_iters),
        "core_target_bits": float(core_target_bits) if core_target_bits is not None else 1.585,
        "core_intermediate_size": int(core_inter_size),
        "core_engram_indices": list(core_engram_indices),
        "baseline_packed_total_mb": baseline_stats["packed_total_mb"],
        "patched_packed_total_mb": patched_stats["packed_total_mb"],
        "baseline_packed_engram_mb": baseline_stats["packed_engram_mb"],
        "patched_packed_engram_mb": patched_stats["packed_engram_mb"],
        "packed_mhc_mb": patched_stats["packed_mhc_mb"],
        "iso_byte_delta_bytes": patched_stats["total_bytes"] - baseline_stats["total_bytes"],
        "iso_byte_delta_kb": (patched_stats["total_bytes"] - baseline_stats["total_bytes"]) / 1024.0,
    }
    model._d2_hyperloop_meta = meta  # type: ignore[attr-defined]
    return meta


@torch.no_grad()
def collect_d2_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect packed-MB breakdown, Sinkhorn entropy, and inter-loop refinement stats for D2."""
    pb = compute_packed_bytes_breakdown(model)
    meta = getattr(model, "_d2_hyperloop_meta", None) or {}
    base_mb = float(meta.get("baseline_packed_total_mb", pb["packed_total_mb"]))

    diag: dict[str, float] = {
        "packed_total_mb": pb["packed_total_mb"],
        "packed_linear_mb": pb["packed_linear_mb"],
        "packed_engram_mb": pb["packed_engram_mb"],
        "packed_mhc_mb": pb["packed_mhc_mb"],
        "packed_other_mb": pb["packed_other_mb"],
        "baseline_packed_total_mb": base_mb,
        "iso_byte_delta_kb": (pb["packed_total_mb"] - base_mb) * 1024.0,
    }

    cores = [m for m in model.modules() if isinstance(m, HyperloopSandwichCore)]
    if not cores:
        return diag
    core = cores[0]

    diag["d2_num_core_blocks"] = float(core.num_core_blocks)
    diag["d2_num_loops"] = float(core.num_loops)
    diag["d2_effective_layers"] = float(core.effective_layers)
    if "core_target_bits" in meta:
        diag["d2_core_target_bits"] = float(meta["core_target_bits"])

    # Sinkhorn mixing entropy & doubly-stochastic constraint across all mHC connections
    all_ent: list[float] = []
    all_diag: list[float] = []
    all_row_err: list[float] = []
    all_col_err: list[float] = []

    all_mhcs: list[SinkhornMHCConnection] = [
        core.prelude_mhc,
        *list(core.core_mhcs),
        core.coda_mhc,
    ]
    for mhc in all_mhcs:
        for s_idx in range(mhc.num_steps):
            ent_t = mhc._last_entropy[s_idx]
            if ent_t is not None:
                all_ent.append(float(ent_t.float().item()))
            dg_t = mhc._last_diag_mean[s_idx]
            if dg_t is not None:
                all_diag.append(float(dg_t.float().item()))
            re_t = mhc._last_row_err[s_idx]
            if re_t is not None:
                all_row_err.append(float(re_t.float().item()))
            ce_t = mhc._last_col_err[s_idx]
            if ce_t is not None:
                all_col_err.append(float(ce_t.float().item()))

    if all_ent:
        ent_mean = sum(all_ent) / len(all_ent)
        diag["d2_sinkhorn_entropy_mean"] = ent_mean
        diag["d2_sinkhorn_entropy_norm_mean"] = ent_mean / _LN2
    if all_diag:
        diag["d2_sinkhorn_diag_mean"] = sum(all_diag) / len(all_diag)
    if all_row_err:
        diag["d2_sinkhorn_max_row_err"] = max(all_row_err)
    if all_col_err:
        diag["d2_sinkhorn_max_col_err"] = max(all_col_err)

    # Per-loop hidden-state refinement, norm stability, stream diversity & Engram scale
    engram_scales = (2.0 * torch.sigmoid(core.loop_engram_logits.detach().float())).cpu()
    loop_cos_vals: list[float] = []
    loop_norm_vals: list[float] = []
    for t in range(core.num_loops):
        cos_t = core._last_loop_cos[t]
        if cos_t is not None:
            v = float(cos_t.float().item())
            diag[f"d2_loop_{t}_cos_sim"] = v
            loop_cos_vals.append(v)
        dr_t = core._last_loop_delta_ratio[t]
        if dr_t is not None:
            diag[f"d2_loop_{t}_delta_ratio"] = float(dr_t.float().item())
        nr_t = core._last_loop_norm_ratio[t]
        if nr_t is not None:
            v = float(nr_t.float().item())
            diag[f"d2_loop_{t}_norm_ratio"] = v
            loop_norm_vals.append(v)
        sc_t = core._last_loop_stream_cos[t]
        if sc_t is not None:
            diag[f"d2_loop_{t}_stream_cos"] = float(sc_t.float().item())

        loop_ents = [
            float(mhc._last_entropy[t].float().item())
            for mhc in core.core_mhcs
            if mhc._last_entropy[t] is not None
        ]
        if loop_ents:
            diag[f"d2_loop_{t}_sinkhorn_entropy"] = sum(loop_ents) / len(loop_ents)

        active_eng_scales = [
            float(engram_scales[t, c_idx].item())
            for c_idx in range(core.num_core_blocks)
            if core.core_blocks[c_idx].engram is not None
        ]
        if active_eng_scales:
            diag[f"d2_loop_{t}_engram_scale_mean"] = sum(active_eng_scales) / len(active_eng_scales)

    if loop_cos_vals:
        diag["d2_inter_loop_cos_mean"] = sum(loop_cos_vals) / len(loop_cos_vals)
    if loop_norm_vals:
        diag["d2_inter_loop_norm_ratio_mean"] = sum(loop_norm_vals) / len(loop_norm_vals)

    merge_w = F.softmax(core.stream_merge_logits.detach().float(), dim=-1).cpu()
    diag["d2_stream_merge_w0"] = float(merge_w[0].item())
    diag["d2_stream_merge_w1"] = float(merge_w[1].item())
    return diag


# =============================================================================
# Experiment Registry (STRICTLY SEPARATED D1 & D2)
# =============================================================================


def get_experiments() -> list[ExperimentSpec]:
    """Return the 2 strictly separated Spur D iso-byte architectural ablations."""
    return [
        ExperimentSpec(
            name="d1_bottleneck_routing",
            track="spur_d",
            description=(
                "ISOLATED Low-Rank Bottleneck Micro-Routing inside LowRankBitLinear: "
                "gate(mid_norm) = 1 + alpha * tanh(W_up(silu(W_down(mid_norm)))) with d_g=16, "
                "alpha=0 init (bit-exact step-0 baseline parity, <0.7% packed MB overhead)."
            ),
            patch_model=patch_d1_bottleneck_routing,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_d1_diagnostics,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="d2_recurrent_mhc",
            track="spur_d",
            description=(
                "ISOLATED Hyperloop-BitNet: exact iso-byte Sandwich Recurrent Depth "
                "(1 Prelude + 4 high-capacity Core x 3 Loops + 1 Coda = 14 effective layers, "
                "packed_total_mb <= baseline) stabilized by 2-Stream 3-step Sinkhorn-Knopp mHC, "
                "per-loop FiLM modulation, and iso-byte loop-gated Engram re-querying."
            ),
            patch_model=patch_d2_recurrent_mhc,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_d2_diagnostics,
            needs_logits=False,
        ),
    ]


EXPERIMENTS: dict[str, ExperimentSpec] = {spec.name: spec for spec in get_experiments()}
