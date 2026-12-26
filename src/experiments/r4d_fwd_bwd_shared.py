"""Track 4D: Algebraic Shared-Factor & Sibling Projection Fusion for Raw Training Speed.

Implements ``r4d_shared_factor_fused`` (+ fast quantized 8-bit NorMuon-QAT ``b2_normuon_int8_sr``)
at strictly iso-byte inference footprint (``<= 51.2634 MiB`` on the 40M proxy, zero base-file edits):

- **SwiGLUMLP sibling fusion (all 12 layers):**
  Replaces separate ``gate_proj(x)`` + ``up_proj(x)`` with ONE fused projection ``gate_proj_fused(x)``:
  - Inner ``LowRankBitLinear`` blocks (layers 1..10): 1 input RMSNorm + 1 8-bit activation quant +
    1 shared ``weight_a`` ternary quant & GEMM + 1 ``mid_norm`` + 1 fused ``2 * intermediate_size``
    ``weight_b`` ternary quant & GEMM (``r = 128`` on 40M vs separate ``r = 109`` each -> Tensor-Core
    aligned multiple of 64, +17.4% richer shared orthogonal bottleneck, ``-444 B`` smaller/layer).
  - Edge ``BitLinear`` blocks (layers 0, 11): 1 fused ``BitLinear(H -> 2*I)`` (``-1,028 B``/layer).

- **MLA sibling down-projection fusion (all 12 layers):**
  Replaces separate ``w_dq(x)`` + ``w_dkv(x)`` inside ``MultiHeadLatentAttention`` with ONE fused
  projection ``w_dq_dkv(x)`` split cleanly into ``(dq_out, dkv_out)`` before independent ``q_norm``
  and ``kv_norm`` (keeping ``w_kr`` unquantized FP/BF16 and preserving exact ``use_cache=True``
  compressed KV-cache compatibility):
  - Inner ``LowRankBitLinear`` blocks (layers 1..10): ``r = 64`` on 40M vs separate ``r = 48 / 29``
    (exact power-of-2 Tensor-Core aligned, +33%/+121% wider shared bottleneck, ``-674 B``/layer).
  - Edge ``BitLinear`` blocks (layers 0, 11): 1 fused ``BitLinear(H -> q_rank + kv_rank)``
    (``-1,028 B``/layer).

- **System-level impact on 40M proxy:**
  Eliminates **24 / 96 (-25.0%)** quantized linear modules across the 12-layer Transformer, cuts
  2D Muon parameter tensors from ``176 -> 132 (-25.0%)`` with zero Tensor-Core padding on fused
  shapes, saves ``-15,292 B`` (``51.2488 MiB <= 51.2634 MiB``), and instruments exact zero-stall
  CUDA-event ``fwd_bwd_ms_mean`` & ``opt_step_ms_mean`` for apples-to-apples speed auditing vs
  ``b2_normuon_int8_sr``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments import ExperimentSpec, compute_packed_inference_bytes
from src.experiments.dense_signal import (
    DEFAULT_MTP_LAMBDA,
    LightweightMTPHead,
    _C1MTPState,
    _compute_dtype_for,
    _embed_tokens_to_hidden,
    _extract_batch_tensors,
    _resolve_chunk_size,
    collect_diagnostics_c1_mtp_t2,
    patch_model_c1_mtp_t2,
)
from src.experiments.muon_qat import (
    build_b2_normuon_optimizer,
    collect_diagnostics as collect_muon_diagnostics,
    estimate_hybrid_muon_bytes_per_param,
    partition_muon_parameters,
)
from src.experiments.round3_sprint import (
    R3_E4A_LAMBDA_NCE,
    _compute_e4a_aux_zero_sync,
)
from src.experiments.token_multiplier_wild import (
    _after_step_e4a,
    _collect_e4a_diagnostics,
    _patch_e4a_model,
)
from src.model.bitlinear import BitLinear
from src.model.chunked_ce import chunked_linear_cross_entropy
from src.model.mla import MLAKVCache, MultiHeadLatentAttention, apply_rope_1tensor
from src.model.sub1bit import LowRankBitLinear, TERNARY_BITS
from src.model.triton_kernels import (
    fused_mla_kv_assemble,
    fused_mla_q_rope_transpose,
    fused_swiglu,
)

TRACK_NAME = "track_4d_fwd_bwd_shared"
DEFAULT_SPARSE_MTP_KEEP_FRAC = 0.50
DEFAULT_SPARSE_MTP_STRIDE = 4


# ---------------------------------------------------------------------------
# Exact Iso-Byte Rank Solver & Packed-Byte Helpers
# ---------------------------------------------------------------------------


def packed_lowrank_total_bytes(
    in_features: int,
    out_features: int,
    rank: int,
    *,
    has_in_norm: bool = True,
) -> int:
    """Exact packed inference bytes (2-bit ternary + 4B scales + BF16 norms) for 1 LowRankBitLinear."""
    wa_bytes = int(rank) * math.ceil(int(in_features) / 4) + 4
    wb_bytes = int(out_features) * math.ceil(int(rank) / 4) + 4
    norm_bytes = (int(in_features) * 2 if has_in_norm else 0) + int(rank) * 2
    return wa_bytes + wb_bytes + norm_bytes


def target_bits_for_exact_rank(in_features: int, out_features: int, rank: int) -> float:
    """Compute ``target_bits`` in ``(0, TERNARY_BITS)`` such that ``LowRankBitLinear`` selects ``rank``."""
    virt = float(in_features * out_features)
    denom = float(in_features + out_features)
    if virt <= 0.0 or denom <= 0.0:
        raise ValueError(f"Invalid dimensions ({in_features}, {out_features}).")
    # Center between floor(r) and floor(r + 1) so float rounding always lands strictly on `rank`
    bits = ((float(rank) + 0.5) * TERNARY_BITS * denom) / virt
    if bits >= TERNARY_BITS:
        bits = ((float(rank) + 1e-4) * TERNARY_BITS * denom) / virt
    if not (0.0 < bits < TERNARY_BITS):
        raise ValueError(
            f"Rank {rank} exceeds LowRankBitLinear maximum for ({in_features}, {out_features}) "
            f"(computed target_bits={bits:.6f} >= {TERNARY_BITS:.6f})."
        )
    return bits


def solve_iso_byte_fused_rank(
    in_features: int,
    out_a: int,
    out_b: int,
    rank_a: int,
    rank_b: int,
    *,
    has_in_norm: bool = True,
) -> tuple[int, int, int]:
    """Solve largest Tensor-Core-aligned fused rank ``r`` strictly within the sibling byte budget.

    Prefers multiples of 64 -> 16 -> 8 -> 4 -> 1 (keeping >= 90% of the maximum iso-byte rank
    so alignment never starves capacity). Returns ``(fused_rank, baseline_bytes, fused_bytes)``.
    """
    baseline_bytes = packed_lowrank_total_bytes(
        in_features, out_a, rank_a, has_in_norm=has_in_norm
    ) + packed_lowrank_total_bytes(in_features, out_b, rank_b, has_in_norm=has_in_norm)

    total_out = int(out_a + out_b)
    # Upper bound so target_bits stays strictly below TERNARY_BITS
    max_lowrank_valid = max(
        1, int(math.floor((in_features * total_out) / float(in_features + total_out) - 1e-4))
    )
    if (
        (float(max_lowrank_valid) + 1e-4) * TERNARY_BITS * float(in_features + total_out)
        / float(in_features * total_out)
        >= TERNARY_BITS
    ):
        max_lowrank_valid = max(1, max_lowrank_valid - 1)

    max_iso_rank = 1
    for cand in range(1, max_lowrank_valid + 1):
        if (
            packed_lowrank_total_bytes(in_features, total_out, cand, has_in_norm=has_in_norm)
            <= baseline_bytes
        ):
            max_iso_rank = cand
        else:
            break

    chosen = max_iso_rank
    for align in (64, 16, 8, 4):
        aligned = (max_iso_rank // align) * align
        if aligned >= 1 and aligned >= int(math.ceil(0.90 * max_iso_rank)):
            chosen = aligned
            break

    fused_bytes = packed_lowrank_total_bytes(
        in_features, total_out, chosen, has_in_norm=has_in_norm
    )
    if fused_bytes > baseline_bytes:
        raise AssertionError(
            f"Iso-byte violation: fused_bytes={fused_bytes} > baseline_bytes={baseline_bytes}."
        )
    return chosen, baseline_bytes, fused_bytes


# ---------------------------------------------------------------------------
# Fused Sibling Projection Modules (Native LowRankBitLinear / BitLinear Subclasses)
# ---------------------------------------------------------------------------


class FusedSharedLowRankBitLinear(LowRankBitLinear):
    """Native ``LowRankBitLinear`` subclass sharing ``in_norm``, ``weight_a``, and ``mid_norm``
    across two sibling projections ``(out_a, out_b)`` with a single fused ``weight_b [out_a+out_b, r]``.

    Inheriting directly from ``LowRankBitLinear`` guarantees 100% automatic recognition by:
    - ``compute_packed_inference_bytes()`` (exact 2-bit ternary + 4B scales + BF16 norms),
    - ``partition_muon_parameters()`` & ``b2_normuon_int8_sr`` (both ``weight_a`` and ``weight_b``),
    - ``muon_qat.collect_diagnostics()`` (exact Shannon effective rank & ternary sparsity),
    - ``DummyQwenHybridModel.quantization_stats()`` & ``refresh_quantized_weight_cache()``.
    """

    def __init__(
        self,
        in_features: int,
        out_a: int,
        out_b: int,
        fused_rank: int,
        *,
        template: LowRankBitLinear,
    ) -> None:
        total_out = int(out_a + out_b)
        t_bits = target_bits_for_exact_rank(in_features, total_out, fused_rank)
        super().__init__(
            in_features=in_features,
            out_features=total_out,
            target_bits=t_bits,
            bias=template.bias is not None,
            eps=template.eps,
            rank_align=None,
            skip_input_norm=template.skip_input_norm,
            use_int8_mm=bool(template.use_int8_mm_a or template.use_int8_mm_b),
            fast_ternary_autograd=template.fast_ternary_autograd,
            cache_quantized_weights=template.cache_quantized_weights,
            matmul_backend=template.matmul_backend,
            use_triton_kernels=template.use_triton_kernels,
            cutlass_int8_epilogue_fwd=bool(
                template.use_fused_int8_fwd_a or template.use_fused_int8_fwd_b
            ),
            cutlass_int8_backward_dx=bool(
                template.use_int8_bwd_dx_a or template.use_int8_bwd_dx_b
            ),
            fp8_backward=bool(template.use_fp8_bwd_a or template.use_fp8_bwd_b),
            fp8_grad_dtype=template.fp8_grad_dtype,
            fp8_fast_accum=bool(template.fp8_fast_accum_a or template.fp8_fast_accum_b),
        )
        if self.rank != fused_rank:
            raise AssertionError(
                f"FusedSharedLowRankBitLinear expected rank={fused_rank}, got {self.rank}."
            )
        self.out_split: tuple[int, int] = (int(out_a), int(out_b))


def _build_fused_bitlinear(
    proj_a: BitLinear,
    proj_b: BitLinear,
) -> BitLinear:
    """Fuse two sibling edge ``BitLinear`` projections into one wider ``BitLinear``."""
    if proj_a.in_features != proj_b.in_features:
        raise ValueError(
            f"Cannot fuse BitLinear with mismatched in_features: "
            f"{proj_a.in_features} != {proj_b.in_features}."
        )
    if proj_a.mode != proj_b.mode:
        raise ValueError(f"Cannot fuse BitLinear with mismatched modes: {proj_a.mode} != {proj_b.mode}.")
    fused = BitLinear(
        in_features=proj_a.in_features,
        out_features=proj_a.out_features + proj_b.out_features,
        bias=(proj_a.bias is not None) or (proj_b.bias is not None),
        mode=proj_a.mode,
        eps=proj_a.eps,
        skip_input_norm=proj_a.skip_input_norm,
        use_int8_mm=proj_a.use_int8_mm,
        fast_ternary_autograd=proj_a.fast_ternary_autograd,
        cache_quantized_weights=proj_a.cache_quantized_weights,
        matmul_backend=proj_a.matmul_backend,
        use_triton_kernels=proj_a.use_triton_kernels,
        cutlass_int8_epilogue_fwd=proj_a.use_fused_int8_fwd,
        cutlass_int8_backward_dx=proj_a.use_int8_bwd_dx,
        fp8_backward=proj_a.use_fp8_bwd,
        fp8_grad_dtype=proj_a.fp8_grad_dtype,
        fp8_fast_accum=proj_a.fp8_fast_accum,
    )
    # Match device/dtype of template weights cleanly
    fused = fused.to(device=proj_a.weight.device, dtype=proj_a.weight.dtype)
    # Preserve exact initial subspace distribution from original sibling weights
    with torch.no_grad():
        fused.weight[: proj_a.out_features].copy_(proj_a.weight)
        fused.weight[proj_a.out_features :].copy_(proj_b.weight)
        if fused.bias is not None:
            fused.bias.zero_()
            if proj_a.bias is not None:
                fused.bias[: proj_a.out_features].copy_(proj_a.bias)
            if proj_b.bias is not None:
                fused.bias[proj_a.out_features :].copy_(proj_b.bias)
    return fused


def _build_fused_linear_pair(
    proj_a: nn.Module,
    proj_b: nn.Module,
) -> tuple[nn.Module, dict[str, int]]:
    """Fuse sibling projections (``LowRankBitLinear``, ``BitLinear``, or ``nn.Linear``) iso-byte."""
    if isinstance(proj_a, LowRankBitLinear) and isinstance(proj_b, LowRankBitLinear):
        if proj_a.in_features != proj_b.in_features:
            raise ValueError(
                f"Mismatched in_features: {proj_a.in_features} != {proj_b.in_features}."
            )
        has_in_norm = proj_a.in_norm is not None
        fused_rank, base_b, fused_b = solve_iso_byte_fused_rank(
            proj_a.in_features,
            proj_a.out_features,
            proj_b.out_features,
            proj_a.rank,
            proj_b.rank,
            has_in_norm=has_in_norm,
        )
        fused_mod = FusedSharedLowRankBitLinear(
            proj_a.in_features,
            proj_a.out_features,
            proj_b.out_features,
            fused_rank,
            template=proj_a,
        ).to(device=proj_a.weight_a.device, dtype=proj_a.weight_a.dtype)
        return fused_mod, {
            "is_lowrank": 1,
            "rank_a": int(proj_a.rank),
            "rank_b": int(proj_b.rank),
            "fused_rank": int(fused_rank),
            "baseline_bytes": int(base_b),
            "fused_bytes": int(fused_b),
        }

    if isinstance(proj_a, BitLinear) and isinstance(proj_b, BitLinear):
        fused_mod = _build_fused_bitlinear(proj_a, proj_b)
        is_bin = proj_a.mode == "1bit"
        row_b = math.ceil(proj_a.in_features / (8 if is_bin else 4))
        norm_b = proj_a.in_features * 2 if proj_a.norm is not None else 0
        base_b = (
            (proj_a.out_features * row_b + 4 + norm_b)
            + (proj_b.out_features * row_b + 4 + norm_b)
        )
        fused_b = (proj_a.out_features + proj_b.out_features) * row_b + 4 + norm_b
        return fused_mod, {
            "is_lowrank": 0,
            "rank_a": 0,
            "rank_b": 0,
            "fused_rank": 0,
            "baseline_bytes": int(base_b),
            "fused_bytes": int(fused_b),
        }

    if isinstance(proj_a, nn.Linear) and isinstance(proj_b, nn.Linear):
        fused_lin = nn.Linear(
            proj_a.in_features,
            proj_a.out_features + proj_b.out_features,
            bias=(proj_a.bias is not None) or (proj_b.bias is not None),
            device=proj_a.weight.device,
            dtype=proj_a.weight.dtype,
        )
        with torch.no_grad():
            fused_lin.weight[: proj_a.out_features].copy_(proj_a.weight)
            fused_lin.weight[proj_a.out_features :].copy_(proj_b.weight)
            if fused_lin.bias is not None:
                fused_lin.bias.zero_()
                if proj_a.bias is not None:
                    fused_lin.bias[: proj_a.out_features].copy_(proj_a.bias)
                if proj_b.bias is not None:
                    fused_lin.bias[proj_a.out_features :].copy_(proj_b.bias)
        base_b = (proj_a.weight.numel() + proj_b.weight.numel()) * 2
        return fused_lin, {
            "is_lowrank": 0,
            "rank_a": 0,
            "rank_b": 0,
            "fused_rank": 0,
            "baseline_bytes": int(base_b),
            "fused_bytes": int(base_b),
        }

    raise TypeError(
        f"Unsupported sibling pair types for fusion: {type(proj_a).__name__}, {type(proj_b).__name__}."
    )


class FusedSwiGLUMLP(nn.Module):
    """Drop-in SwiGLU MLP replacing separate ``gate_proj`` + ``up_proj`` with ``gate_proj_fused``.

    Attribute name ``gate_proj_fused`` intentionally contains ``gate_proj`` so
    ``DummyQwenHybridModel.parameter_breakdown()`` and ``trainer._classify_param()`` continue
    accounting it accurately as a quantized linear projection.
    """

    def __init__(
        self,
        gate_proj_fused: nn.Module,
        down_proj: nn.Module,
        *,
        intermediate_size: int,
        use_triton_swiglu: bool = False,
    ) -> None:
        super().__init__()
        self.gate_proj_fused = gate_proj_fused
        self.down_proj = down_proj
        self.intermediate_size = int(intermediate_size)
        self.use_triton_swiglu = bool(use_triton_swiglu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_proj_fused(x)
        gate, up = gate_up.chunk(2, dim=-1)
        if (
            gate.shape == up.shape
            and gate.is_cuda
            and getattr(self.down_proj, "accepts_fused_swiglu", False)
            and (
                self.use_triton_swiglu
                or getattr(self.down_proj, "use_fp8_mm", False)
                or getattr(self.down_proj, "use_fp8_mm_a", False)
            )
        ):
            return self.down_proj.forward_from_swiglu(gate.contiguous(), up.contiguous())
        if self.use_triton_swiglu and gate.is_cuda:
            return self.down_proj(fused_swiglu(gate.contiguous(), up.contiguous(), use_triton=True))
        return self.down_proj(F.silu(gate) * up)


class FusedSharedMLA(MultiHeadLatentAttention):
    """Drop-in ``MultiHeadLatentAttention`` subclass fusing ``w_dq`` + ``w_dkv`` -> ``w_dq_dkv``.

    Preserves ``isinstance(attn, MultiHeadLatentAttention) == True``, unquantized FP/BF16
    ``w_kr``, independent ``q_norm`` / ``kv_norm``, and bit-exact compressed KV-cache decoding
    (``use_cache=True`` / ``forward_with_kv_cache`` / ``generate``).
    """

    def __init__(
        self,
        orig_attn: MultiHeadLatentAttention,
        w_dq_dkv: nn.Module,
    ) -> None:
        nn.Module.__init__(self)
        self.hidden_size = orig_attn.hidden_size
        self.num_heads = orig_attn.num_heads
        self.kv_lora_rank = orig_attn.kv_lora_rank
        self.q_lora_rank = orig_attn.q_lora_rank
        self.qk_nope_head_dim = orig_attn.qk_nope_head_dim
        self.qk_rope_head_dim = orig_attn.qk_rope_head_dim
        self.qk_head_dim = orig_attn.qk_head_dim
        self.v_head_dim = orig_attn.v_head_dim
        self.skip_redundant_double_norm = orig_attn.skip_redundant_double_norm

        # Fused Q + KV latent down-projection (name contains "w_dq" for parameter_breakdown)
        self.w_dq_dkv = w_dq_dkv
        # Reuse all remaining projections & norms intact
        self.q_norm = orig_attn.q_norm
        self.w_uq = orig_attn.w_uq
        self.kv_norm = orig_attn.kv_norm
        self.w_ukv = orig_attn.w_ukv
        self.w_kr = orig_attn.w_kr
        self.w_o = orig_attn.w_o

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: MLAKVCache | None = None,
        use_cache: bool = False,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, MLAKVCache | None]:
        bsz, seq_len, _ = x.shape
        past_len = past_kv[0].shape[1] if past_kv is not None else 0

        if past_len == 0 and cos.shape[0] == seq_len:
            cos_step = cos
            sin_step = sin
        else:
            cos_step = cos[past_len : past_len + seq_len]
            sin_step = sin[past_len : past_len + seq_len]

        # 1. Single fused shared-factor down-projection for BOTH Q and KV latents
        dq_dkv = self.w_dq_dkv(x)
        dq_out_raw, dkv_out_raw = dq_dkv.split((self.q_lora_rank, self.kv_lora_rank), dim=-1)
        dq_out = dq_out_raw.contiguous()
        dkv_out = dkv_out_raw.contiguous()

        # 2. Compressed Query -> fused (B, H, T, d_nope + d_rope)
        if getattr(self.w_uq, "accepts_fused_in_norm", False) and dq_out.is_cuda:
            q_proj_out = self.w_uq(dq_out, fused_in_norm=self.q_norm)
        else:
            c_q = self.q_norm(dq_out)
            q_proj_out = self.w_uq(c_q)
        q_raw = q_proj_out.view(bsz, seq_len, self.num_heads, self.qk_head_dim)
        q = fused_mla_q_rope_transpose(
            q_raw, cos_step, sin_step, self.qk_nope_head_dim, self.qk_rope_head_dim
        )

        # 3. Decoupled shared single-head RoPE key (kept unquantized FP/BF16)
        if not torch.is_autocast_enabled() and self.w_kr.weight.dtype != x.dtype:
            k_rope_proj = F.linear(x, self.w_kr.weight.to(x.dtype))
        else:
            k_rope_proj = self.w_kr(x)
        k_rope_raw = k_rope_proj.unsqueeze(1)
        k_rope_new = apply_rope_1tensor(k_rope_raw, cos_step, sin_step)

        # 4. Up-project latent c_kv -> fused contiguous (k, v) with full KV-cache parity
        if past_kv is None and not use_cache:
            k_rope = k_rope_new
            present_kv: MLAKVCache | None = None
            kv_len = seq_len
            if getattr(self.w_ukv, "accepts_fused_in_norm", False) and dkv_out.is_cuda:
                kv_proj_out = self.w_ukv(dkv_out, fused_in_norm=self.kv_norm)
            else:
                c_kv = self.kv_norm(dkv_out)
                kv_proj_out = self.w_ukv(c_kv)
        else:
            c_kv_new = self.kv_norm(dkv_out)
            if past_kv is not None:
                c_kv = torch.cat([past_kv[0], c_kv_new], dim=1)
                k_rope = torch.cat([past_kv[1], k_rope_new], dim=2)
            else:
                c_kv = c_kv_new
                k_rope = k_rope_new
            present_kv = (c_kv, k_rope) if use_cache else None
            kv_len = c_kv.shape[1]
            kv_proj_out = self.w_ukv(c_kv)

        kv_raw = kv_proj_out.view(
            bsz, kv_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k, v = fused_mla_kv_assemble(
            kv_raw, k_rope, self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        )

        if k.dtype != q.dtype:
            k = k.to(q.dtype)
        if v.dtype != q.dtype:
            v = v.to(q.dtype)

        # 5. Scaled Dot-Product Attention
        if past_kv is None:
            if attn_mask is not None:
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif seq_len == 1:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            causal_mask = torch.ones(
                (seq_len, kv_len), dtype=torch.bool, device=q.device
            ).tril(diagonal=past_len)
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)

        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(bsz, seq_len, self.num_heads * self.v_head_dim)
        )
        return self.w_o(attn_out), present_kv


# ---------------------------------------------------------------------------
# Zero-Stall CUDA-Event / CPU Step Timing Tracker (0 B Inference Overhead)
# ---------------------------------------------------------------------------


class _R4DStepTimingTracker:
    """Zero-stall CUDA-event / CPU timing tracker for ``fwd_bwd_ms_mean`` & ``opt_step_ms_mean``."""

    def __init__(self, *, warmup_steps: int = 10, max_pending: int = 64) -> None:
        self.warmup_steps = int(warmup_steps)
        self.max_pending = int(max_pending)
        self.step_count: int = 0
        self._hook_handle: Any = None
        self._is_cuda: bool = False
        self._cur_fwd_start_evt: Any = None
        self._cur_fwd_start_cpu: float | None = None
        self._pending_cuda: deque[tuple[Any, Any, Any]] = deque()
        self.fwd_bwd_ms_sum: float = 0.0
        self.opt_step_ms_sum: float = 0.0
        self.samples: int = 0

    def attach_forward_pre_hook(self, model: nn.Module) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()

        def _pre_fwd(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
            if not model.training or not torch.is_grad_enabled():
                return
            if self._cur_fwd_start_evt is not None or self._cur_fwd_start_cpu is not None:
                return
            try:
                ref_dev = next(model.parameters()).device
            except StopIteration:
                ref_dev = torch.device("cpu")
            if ref_dev.type == "cuda" and torch.cuda.is_available():
                self._is_cuda = True
                evt = torch.cuda.Event(enable_timing=True)
                evt.record()
                self._cur_fwd_start_evt = evt
            else:
                self._is_cuda = False
                self._cur_fwd_start_cpu = time.perf_counter()

        self._hook_handle = model.register_forward_pre_hook(_pre_fwd)

    def _drain_ready_cuda(self, *, force_sync: bool = False) -> None:
        if not self._pending_cuda:
            return
        if force_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        while self._pending_cuda:
            fwd_evt, opt_s_evt, opt_e_evt = self._pending_cuda[0]
            if not force_sync and not opt_e_evt.query():
                break
            self._pending_cuda.popleft()
            if fwd_evt is not None:
                self.fwd_bwd_ms_sum += float(fwd_evt.elapsed_time(opt_s_evt))
            self.opt_step_ms_sum += float(opt_s_evt.elapsed_time(opt_e_evt))
            self.samples += 1

    def wrap_optimizer_step(self, optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
        """Instrument ``optimizer.step`` as a bound method (LambdaLR ``__func__`` compatible)."""
        orig_step = optimizer.step
        tracker = self

        def _timed_step(_self_opt: torch.optim.Optimizer, *args: Any, **kwargs: Any) -> Any:
            tracker.step_count += 1
            record_this = tracker.step_count > tracker.warmup_steps

            if tracker._is_cuda and torch.cuda.is_available():
                fwd_evt = tracker._cur_fwd_start_evt
                tracker._cur_fwd_start_evt = None
                tracker._cur_fwd_start_cpu = None
                if not record_this:
                    return orig_step(*args, **kwargs)
                opt_s = torch.cuda.Event(enable_timing=True)
                opt_e = torch.cuda.Event(enable_timing=True)
                opt_s.record()
                out = orig_step(*args, **kwargs)
                opt_e.record()
                tracker._pending_cuda.append((fwd_evt, opt_s, opt_e))
                if len(tracker._pending_cuda) >= tracker.max_pending:
                    tracker._drain_ready_cuda(force_sync=False)
                return out

            fwd_t0 = tracker._cur_fwd_start_cpu
            tracker._cur_fwd_start_evt = None
            tracker._cur_fwd_start_cpu = None
            t_opt_s = time.perf_counter()
            out = orig_step(*args, **kwargs)
            t_opt_e = time.perf_counter()
            if record_this:
                if fwd_t0 is not None:
                    tracker.fwd_bwd_ms_sum += (t_opt_s - fwd_t0) * 1000.0
                tracker.opt_step_ms_sum += (t_opt_e - t_opt_s) * 1000.0
                tracker.samples += 1
            return out

        optimizer.step = types.MethodType(_timed_step, optimizer)  # type: ignore[method-assign]
        return optimizer

    def clear_turn(self) -> None:
        self._cur_fwd_start_evt = None
        self._cur_fwd_start_cpu = None

    def diagnostics(self) -> dict[str, float]:
        self._drain_ready_cuda(force_sync=True)
        if self.samples <= 0:
            return {
                "fwd_bwd_ms_mean": 0.0,
                "opt_step_ms_mean": 0.0,
                "total_tracked_step_ms_mean": 0.0,
                "opt_step_share_pct": 0.0,
                "timing_samples_recorded": 0.0,
            }
        fb_ms = self.fwd_bwd_ms_sum / float(self.samples)
        opt_ms = self.opt_step_ms_sum / float(self.samples)
        tot_ms = fb_ms + opt_ms
        share = (100.0 * opt_ms / tot_ms) if tot_ms > 1e-9 else 0.0
        return {
            "fwd_bwd_ms_mean": round(fb_ms, 4),
            "opt_step_ms_mean": round(opt_ms, 4),
            "total_tracked_step_ms_mean": round(tot_ms, 4),
            "opt_step_share_pct": round(share, 2),
            "timing_samples_recorded": float(self.samples),
        }


# ---------------------------------------------------------------------------
# Patch, Optimizer Builder, and Mechanistic Diagnostics
# ---------------------------------------------------------------------------


@dataclass
class _R4DSharedFactorState:
    fused_mlp_layers: int
    fused_mlp_lowrank_layers: int
    fused_mla_layers: int
    fused_mla_lowrank_layers: int
    eliminated_modules: int
    mlp_ranks: list[int]
    mla_ranks: list[int]
    baseline_pair_bytes: int
    fused_pair_bytes: int
    packed_bytes_before: int
    packed_bytes_after: int


def patch_model_r4d_shared_factor_fused(
    model: nn.Module,
    cfg: Any = None,
) -> dict[str, Any]:
    """Patch all Transformer blocks in-place with iso-byte fused sibling projections.

    Replaces:
      1. ``block.mlp`` (``gate_proj`` + ``up_proj``) -> ``FusedSwiGLUMLP(gate_proj_fused, down_proj)``
      2. ``block.attn`` (``w_dq`` + ``w_dkv``) -> ``FusedSharedMLA(..., w_dq_dkv)``
    """
    del cfg
    if hasattr(model, "_r4d_shared_factor_state"):
        raise RuntimeError("r4d_shared_factor_fused is already attached to this model.")
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError("Model must expose a non-empty `.layers` ModuleList.")

    # Measure exact packed inference bytes before patching (skip on meta tensors where data_ptr==0)
    first_p = next(model.parameters(), None)
    is_meta = first_p is not None and first_p.device.type == "meta"
    packed_before = (
        int(compute_packed_inference_bytes(model)["packed_total_bytes"]) if not is_meta else 0
    )

    fused_mlp_layers = 0
    fused_mlp_lr = 0
    fused_mla_layers = 0
    fused_mla_lr = 0
    mlp_ranks: list[int] = []
    mla_ranks: list[int] = []
    baseline_pair_bytes = 0
    fused_pair_bytes = 0

    for block in layers:
        # 1. Fuse SwiGLUMLP: gate_proj + up_proj -> gate_proj_fused
        mlp = getattr(block, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
            fused_gate_up, info = _build_fused_linear_pair(mlp.gate_proj, mlp.up_proj)
            block.mlp = FusedSwiGLUMLP(
                gate_proj_fused=fused_gate_up,
                down_proj=mlp.down_proj,
                intermediate_size=int(mlp.gate_proj.out_features),
                use_triton_swiglu=bool(getattr(mlp, "use_triton_swiglu", False)),
            )
            fused_mlp_layers += 1
            if info["is_lowrank"]:
                fused_mlp_lr += 1
                mlp_ranks.append(info["fused_rank"])
            baseline_pair_bytes += info["baseline_bytes"]
            fused_pair_bytes += info["fused_bytes"]

        # 2. Fuse MultiHeadLatentAttention: w_dq + w_dkv -> w_dq_dkv
        attn = getattr(block, "attn", None)
        if isinstance(attn, MultiHeadLatentAttention) and hasattr(attn, "w_dq") and hasattr(
            attn, "w_dkv"
        ):
            fused_dq_dkv, info = _build_fused_linear_pair(attn.w_dq, attn.w_dkv)
            block.attn = FusedSharedMLA(attn, fused_dq_dkv)
            fused_mla_layers += 1
            if info["is_lowrank"]:
                fused_mla_lr += 1
                mla_ranks.append(info["fused_rank"])
            baseline_pair_bytes += info["baseline_bytes"]
            fused_pair_bytes += info["fused_bytes"]

    if fused_mlp_layers == 0 and fused_mla_layers == 0:
        raise RuntimeError("r4d_shared_factor_fused found no eligible MLP or MLA blocks to fuse.")

    # Clear any cached quantized module list on DummyQwenHybridModel so cache refresh rescans cleanly
    if hasattr(model, "_cached_quant_modules"):
        model._cached_quant_modules = None  # type: ignore[attr-defined]

    packed_after = (
        int(compute_packed_inference_bytes(model)["packed_total_bytes"]) if not is_meta else 0
    )
    if not is_meta and packed_after > packed_before:
        raise AssertionError(
            f"r4d_shared_factor_fused violated iso-byte budget: {packed_after} > {packed_before} B."
        )

    state = _R4DSharedFactorState(
        fused_mlp_layers=fused_mlp_layers,
        fused_mlp_lowrank_layers=fused_mlp_lr,
        fused_mla_layers=fused_mla_layers,
        fused_mla_lowrank_layers=fused_mla_lr,
        eliminated_modules=fused_mlp_layers + fused_mla_layers,
        mlp_ranks=mlp_ranks,
        mla_ranks=mla_ranks,
        baseline_pair_bytes=baseline_pair_bytes,
        fused_pair_bytes=fused_pair_bytes,
        packed_bytes_before=packed_before,
        packed_bytes_after=packed_after,
    )
    setattr(model, "_r4d_shared_factor_state", state)

    tracker = _R4DStepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r4d_timing_tracker", tracker)

    delta_bytes = (
        (packed_after - packed_before) if not is_meta else (fused_pair_bytes - baseline_pair_bytes)
    )
    return {
        "experiment": "r4d_shared_factor_fused",
        "fused_mlp_layers": fused_mlp_layers,
        "fused_mlp_lowrank_layers": fused_mlp_lr,
        "fused_mla_layers": fused_mla_layers,
        "fused_mla_lowrank_layers": fused_mla_lr,
        "eliminated_quant_modules": state.eliminated_modules,
        "fused_mlp_rank": mlp_ranks[0] if mlp_ranks else 0,
        "fused_mla_rank": mla_ranks[0] if mla_ranks else 0,
        "packed_bytes_delta": int(delta_bytes),
        "packed_total_mb": round(packed_after / (1024.0 * 1024.0), 4) if not is_meta else 0.0,
    }


def build_r4d_shared_factor_optimizer(
    model: nn.Module,
    cfg: Any,
    *,
    fast_muon_step: bool = True,
    compile_muon_step: bool = True,
) -> torch.optim.Optimizer:
    """Build fast quantized 8-bit NorMuon-QAT (``b2_normuon_int8_sr``) with zero-stall timing."""
    opt = build_b2_normuon_optimizer(
        model,
        cfg,
        fast_muon_step=bool(fast_muon_step),
        compile_muon_step=bool(compile_muon_step),
        sr_seed=None,
    )
    setattr(model, "_r4d_optimizer_ref", opt)

    tracker: _R4DStepTimingTracker | None = getattr(model, "_r4d_timing_tracker", None)
    if tracker is not None:
        tracker.wrap_optimizer_step(opt)
    return opt


@torch.no_grad()
def _shared_subspace_overlap_cosine(mod: FusedSharedLowRankBitLinear) -> float:
    """Measure cosine similarity of per-rank column L2 energy between the two sibling outputs.

    High values (~0.9–1.0) prove both sibling outputs actively share all ``r`` orthogonal
    bottleneck basis directions in superposition rather than partitioning into disjoint halves.
    """
    out_a, out_b = mod.out_split
    w_b = mod.weight_b.detach().float()
    sc = w_b.abs().mean().clamp(min=mod.eps)
    q_b = torch.clamp(torch.round(w_b / sc), -1.0, 1.0)
    e_a = q_b[:out_a, :].norm(dim=0)
    e_b = q_b[out_a : out_a + out_b, :].norm(dim=0)
    denom = (e_a.norm() * e_b.norm()).clamp(min=1e-12)
    return float((e_a * e_b).sum().div(denom).item())


def collect_diagnostics_r4d_shared_factor_fused(model: nn.Module) -> dict[str, float]:
    """Collect timing, fusion topology, iso-byte delta, Muon spectral rank, & subspace sharing."""
    diag: dict[str, float] = {}

    # 1. Exact step timing (fwd_bwd_ms_mean, opt_step_ms_mean, opt_step_share_pct)
    tracker: _R4DStepTimingTracker | None = getattr(model, "_r4d_timing_tracker", None)
    if tracker is not None:
        diag.update(tracker.diagnostics())

    # 2. Fusion topology & iso-byte audit
    state: _R4DSharedFactorState | None = getattr(model, "_r4d_shared_factor_state", None)
    if state is not None:
        diag["r4d_fused_mlp_layers"] = float(state.fused_mlp_layers)
        diag["r4d_fused_mla_layers"] = float(state.fused_mla_layers)
        diag["r4d_eliminated_quant_modules"] = float(state.eliminated_modules)
        if state.mlp_ranks:
            diag["r4d_fused_mlp_rank"] = float(sum(state.mlp_ranks) / len(state.mlp_ranks))
        if state.mla_ranks:
            diag["r4d_fused_mla_rank"] = float(sum(state.mla_ranks) / len(state.mla_ranks))
        delta_b = (
            (state.packed_bytes_after - state.packed_bytes_before)
            if state.packed_bytes_before > 0
            else (state.fused_pair_bytes - state.baseline_pair_bytes)
        )
        diag["r4d_packed_bytes_delta"] = float(delta_b)

    # 3. Shared-subspace superposition overlap on fused LowRankBitLinear modules
    mlp_cos: list[float] = []
    mla_cos: list[float] = []
    for name, mod in model.named_modules():
        if isinstance(mod, FusedSharedLowRankBitLinear):
            c = _shared_subspace_overlap_cosine(mod)
            if "mlp" in name or "gate_proj" in name:
                mlp_cos.append(c)
            elif "attn" in name or "w_dq" in name:
                mla_cos.append(c)
    if mlp_cos:
        diag["r4d_mlp_gate_up_subspace_cos"] = round(sum(mlp_cos) / len(mlp_cos), 4)
    if mla_cos:
        diag["r4d_mla_q_kv_subspace_cos"] = round(sum(mla_cos) / len(mla_cos), 4)

    # 4. Fast NorMuon runtime & static memory accounting
    muon_params, _, _ = partition_muon_parameters(model)
    diag["r4d_muon_param_tensors"] = float(len(muon_params))
    mem = estimate_hybrid_muon_bytes_per_param(
        model, momentum_dtype="int8", normuon=True, adamw_state_dtype="int8"
    )
    diag["r4d_static_bytes_per_param"] = round(float(mem["overall_bytes_per_param"]), 4)
    diag["r4d_muon_bytes_per_param"] = round(float(mem["muon_bytes_per_param"]), 4)

    opt = getattr(model, "_r4d_optimizer_ref", None)
    if opt is not None:
        if hasattr(opt, "fast_muon_step"):
            diag["r4d_fast_muon_step"] = 1.0 if getattr(opt, "fast_muon_step") else 0.0
        if hasattr(opt, "fast_plan_summary") and callable(opt.fast_plan_summary):
            summary = opt.fast_plan_summary()
            if isinstance(summary, dict):
                if "compile_muon_step_active" in summary:
                    diag["r4d_compile_muon_step_active"] = (
                        1.0 if summary["compile_muon_step_active"] else 0.0
                    )
                if "num_super_buckets" in summary:
                    diag["r4d_num_super_buckets"] = float(summary["num_super_buckets"])

    # 5. Full Muon-QAT spectral rank & ternary health diagnostics
    diag.update(collect_muon_diagnostics(model))
    return diag


# ---------------------------------------------------------------------------
# Experiment 2: r4d_sparse_mtp_50pct (50% Hard+Strided Sparse MTP-2 + b2 + e4a)
# ---------------------------------------------------------------------------


@dataclass
class _R4DSparseMTPState:
    keep_frac: float = DEFAULT_SPARSE_MTP_KEEP_FRAC
    stride: int = DEFAULT_SPARSE_MTP_STRIDE
    lambda_mtp: float = DEFAULT_MTP_LAMBDA
    lambda_nce: float = R3_E4A_LAMBDA_NCE
    diag_every_steps: int = 25
    selected_frac_last: float = 0.50
    rarity_enrichment_last: float = 1.0
    surprise_enrichment_last: float = 1.0
    valid_selected_frac_last: float = 1.0
    last_mtp_loss: float = 0.0
    last_e4a_aux_loss: float = 0.0
    steps_computed: int = 0


@torch.no_grad()
def select_sparse_mtp_indices(
    z_emb_flat: torch.Tensor,
    mtp_labels_flat: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    step: int,
    keep_frac: float = DEFAULT_SPARSE_MTP_KEEP_FRAC,
    stride: int = DEFAULT_SPARSE_MTP_STRIDE,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Select exact static ``K = max(1, int(N * keep_frac))`` MTP-2 positions with ZERO GPU syncs.

    Combines:
    - Phase-rotating strided uniform backbone (``1 / stride = 25%`` of all positions, rotating
      every step so 100% of positions receive periodic planning supervision without starving
      syntax or low-loss factual templates), PLUS
    - Top-K hardest / rarest tokens from the remaining positions scored strictly in compact
      ``embed_dim`` space via ``rarity(y_{t+2}) * (0.25 + (1 - cos(u_t, e_{y_{t+2}})))``
      (1,187x smaller than full ``V=151,936`` logits; zero extra ``lm_head`` GEMMs, 100% static
      tensor shapes, zero CPU-GPU syncs, CUDAGraph & ``torch.compile`` safe).
    """
    n_total = int(mtp_labels_flat.shape[0])
    k_keep = max(1, min(n_total, int(n_total * float(keep_frac))))
    vocab_size = int(lm_head_weight.shape[0])
    device = mtp_labels_flat.device

    lbl_long = mtp_labels_flat.to(torch.long)
    valid = (lbl_long != ignore_index) & (lbl_long >= 0) & (lbl_long < vocab_size)
    safe_lbl = torch.where(valid, lbl_long, lbl_long.new_zeros(()))

    # 1. Zero-sync static-shape in-batch rarity via scatter_add_ into fixed [vocab_size] buffer
    counts_vocab = torch.zeros((vocab_size,), device=device, dtype=torch.int32)
    counts_vocab.scatter_add_(0, safe_lbl, valid.to(torch.int32))
    tok_count = counts_vocab.index_select(0, safe_lbl).clamp(min=1)
    rarity = torch.rsqrt(tok_count.float())

    # 2. Zero-lm_head-GEMM target alignment surprise strictly in compact embed_dim space
    u_h = F.normalize(z_emb_flat.detach().float(), p=2, dim=-1, eps=1e-6)
    e_y = F.normalize(
        lm_head_weight.detach().index_select(0, safe_lbl).float(), p=2, dim=-1, eps=1e-6
    )
    surprise = (1.0 - (u_h * e_y).sum(dim=-1)).clamp(min=0.0)
    hard_score = rarity * (0.25 + surprise)

    # 3. Phase-rotating strided uniform backbone + hard/rare complement -> exact static K
    pos_idx = torch.arange(n_total, device=device, dtype=torch.long)
    stride_eff = max(2, int(stride))
    strided_mask = ((pos_idx + int(step)) % stride_eff == 0) & valid

    # Strided valid tokens receive +100 bonus so they always fill the first ~25% of all tokens;
    # remaining slots up to K=50% go to the hardest/rarest valid tokens; ignored get -1e9.
    priority = torch.where(
        valid,
        hard_score + strided_mask.float() * 100.0,
        hard_score.new_full((), -1.0e9),
    )
    _, sel_idx = torch.topk(priority, k=k_keep, largest=True, sorted=False)

    stats = {
        "rarity_all": rarity,
        "surprise_all": surprise,
        "valid_all": valid,
        "sel_idx": sel_idx,
    }
    return sel_idx, stats


def patch_model_r4d_sparse_mtp_50pct(
    model: nn.Module,
    cfg: Any = None,
    *,
    keep_frac: float = DEFAULT_SPARSE_MTP_KEEP_FRAC,
    stride: int = DEFAULT_SPARSE_MTP_STRIDE,
    lambda_mtp: float = DEFAULT_MTP_LAMBDA,
    lambda_nce: float = R3_E4A_LAMBDA_NCE,
) -> dict[str, Any]:
    """Attach training-only Sparse 50% MTP-2 head + zero-sync e4a (0 extra inference bytes)."""
    if not (0.0 < keep_frac <= 1.0):
        raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}.")
    if hasattr(model, "_r4d_sparse_mtp_state"):
        raise RuntimeError("r4d_sparse_mtp_50pct is already attached to this model.")

    c1_meta = patch_model_c1_mtp_t2(model, cfg, lambda_mtp=lambda_mtp)
    e4a_meta = _patch_e4a_model(model, cfg, lambda_nce=lambda_nce)

    setattr(model, "_muon_qat_mode", "b2_normuon_int8_sr")
    setattr(model, "_muon_qat_momentum_dtype", "int8")
    setattr(model, "_muon_qat_normuon", True)
    setattr(
        model,
        "_r4d_sparse_mtp_state",
        _R4DSparseMTPState(
            keep_frac=float(keep_frac),
            stride=int(stride),
            lambda_mtp=float(lambda_mtp),
            lambda_nce=float(lambda_nce),
        ),
    )

    tracker = _R4DStepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r4d_timing_tracker", tracker)

    return {
        "experiment": "r4d_sparse_mtp_50pct",
        "keep_frac": float(keep_frac),
        "stride": int(stride),
        "lambda_mtp": float(lambda_mtp),
        "lambda_nce": float(lambda_nce),
        "training_only_params": int(c1_meta.get("training_only_params", 0)),
        "e4a_extra_params": int(e4a_meta.get("e4a_extra_params", 0)),
        "extra_inference_bytes": 0,
    }


def compute_loss_r4d_sparse_mtp_50pct(
    model: nn.Module,
    batch: Any,
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Compute ``base_loss + lambda_mtp * sparse_mtp50_loss + e4a_aux`` with 50% MTP FLOP cut."""
    base_loss = base_out["loss"]
    sp_state: _R4DSparseMTPState | None = getattr(model, "_r4d_sparse_mtp_state", None)
    c1_state: _C1MTPState | None = getattr(model, "_dense_signal_c1_state", None)
    mtp_head: LightweightMTPHead | None = getattr(model, "_training_only_mtp_head", None)
    if sp_state is None or c1_state is None or mtp_head is None:
        raise RuntimeError(
            "compute_loss_r4d_sparse_mtp_50pct called on a model not patched with r4d_sparse_mtp_50pct."
        )

    norm_hidden = c1_state.last_norm_hidden
    c1_state.last_norm_hidden = None  # Always clear immediately

    if not model.training or not torch.is_grad_enabled() or norm_hidden is None:
        e4a_state = getattr(model, "_e4a_state", None)
        if e4a_state is not None:
            e4a_state.last_hidden = None
        return base_loss

    # 1. Grab detached embed_out_proj hidden BEFORE _compute_e4a_aux_zero_sync pops it
    e4a_state = getattr(model, "_e4a_state", None)
    z_emb_captured = (
        e4a_state.last_hidden.detach()
        if (e4a_state is not None and e4a_state.last_hidden is not None)
        else None
    )

    # 2. Pure zero-sync e4a auxiliary loss (must run before MTP reuses embed_out_proj!)
    e4a_aux = _compute_e4a_aux_zero_sync(
        model, batch, base_loss, step, diag_every_steps=sp_state.diag_every_steps
    )

    # 3. Sparse 50% MTP-2: select K = N_mtp // 2 positions BEFORE mtp_head / embed_out / lm_head!
    input_ids, _context_ids, labels, ignore_index = _extract_batch_tensors(batch)
    target_len = int(input_ids.shape[1])
    if target_len < 3:
        return base_loss.float() + e4a_aux.float()

    target_hidden = norm_hidden[:, -target_len:, :]
    h_t = target_hidden[:, :-2, :]  # [B, T-2, hidden_size]
    next_token_ids = input_ids[:, 1:-1]  # [B, T-2]

    # Mask cross-document / ignored mid-token transitions cleanly without sync
    mid_ignored = labels[:, 1:-1] == ignore_index
    mtp_labels = torch.where(
        mid_ignored,
        labels.new_full((), ignore_index),
        labels[:, 2:],
    )  # [B, T-2]

    n_mtp = int(h_t.shape[0] * h_t.shape[1])
    h_flat = h_t.reshape(n_mtp, h_t.shape[-1])
    next_ids_flat = next_token_ids.reshape(n_mtp)
    mtp_lbl_flat = mtp_labels.reshape(n_mtp)

    # Build detached scoring tensor in embed_dim space (zero extra GEMM when e4a captured it!)
    if z_emb_captured is not None:
        z_score = z_emb_captured[:, -target_len:, :][:, :-2, :].reshape(
            n_mtp, z_emb_captured.shape[-1]
        )
    else:
        with torch.no_grad():
            embed_out_proj = getattr(model, "embed_out_proj", None)
            if embed_out_proj is not None:
                h_det = h_flat.detach()
                if not torch.is_autocast_enabled() and h_det.dtype != embed_out_proj.weight.dtype:
                    h_det = h_det.to(embed_out_proj.weight.dtype)
                z_score = embed_out_proj(h_det)
            else:
                z_score = h_flat.detach()

    lm_head = model.lm_head
    sel_idx, sel_stats = select_sparse_mtp_indices(
        z_score,
        mtp_lbl_flat,
        lm_head.weight,
        step=step,
        keep_frac=sp_state.keep_frac,
        stride=sp_state.stride,
        ignore_index=ignore_index,
    )

    # Gather ONLY the K = 50% selected positions BEFORE mtp_head, _embed_ids, embed_out_proj, & CE!
    h_sel = h_flat.index_select(0, sel_idx)  # [K, hidden_size]
    next_ids_sel = next_ids_flat.index_select(0, sel_idx)  # [K]
    lbl_sel = mtp_lbl_flat.index_select(0, sel_idx)  # [K]

    e_next_sel = _embed_tokens_to_hidden(model, next_ids_sel)  # [K, hidden_size]
    h_mtp_sel = mtp_head(h_sel, e_next_sel)  # [K, hidden_size]

    embed_out_proj = getattr(model, "embed_out_proj", None)
    if embed_out_proj is not None:
        if not torch.is_autocast_enabled() and h_mtp_sel.dtype != embed_out_proj.weight.dtype:
            h_mtp_sel = h_mtp_sel.to(embed_out_proj.weight.dtype)
        mtp_emb_sel = embed_out_proj(h_mtp_sel)
    else:
        mtp_emb_sel = h_mtp_sel

    # Clear e4a hook immediately since embed_out_proj just fired on the 2D [K, D] MTP slice
    if e4a_state is not None:
        e4a_state.last_hidden = None

    compute_dtype = _compute_dtype_for(mtp_emb_sel)
    chunk_size = _resolve_chunk_size(
        model,
        n_tokens=int(mtp_emb_sel.shape[0]),
        vocab_size=int(lm_head.weight.shape[0]),
        device=mtp_emb_sel.device,
        dtype=compute_dtype,
    )
    mtp_loss = chunked_linear_cross_entropy(
        mtp_emb_sel,
        lm_head.weight,
        lbl_sel,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        bias=lm_head.bias,
    )

    # Update detached tensor diagnostics (zero per-step syncs; scalar snapshot every 25 steps)
    with torch.no_grad():
        mtp_det = mtp_loss.detach().float()
        base_det = base_loss.detach().float()
        c1_state.last_mtp_loss = mtp_det
        c1_state.last_base_loss = base_det
        c1_state.ema_steps += 1
        d = c1_state.ema_decay
        if c1_state.ema_mtp_loss is None:
            c1_state.ema_mtp_loss = mtp_det.clone()
            c1_state.ema_base_loss = base_det.clone()
        else:
            c1_state.ema_mtp_loss = c1_state.ema_mtp_loss * d + mtp_det * (1.0 - d)
            assert c1_state.ema_base_loss is not None
            c1_state.ema_base_loss = c1_state.ema_base_loss * d + base_det * (1.0 - d)

        sp_state.steps_computed += 1
        if step <= 2 or (sp_state.diag_every_steps > 0 and step % sp_state.diag_every_steps == 0):
            valid_all = sel_stats["valid_all"]
            rarity_all = sel_stats["rarity_all"]
            surprise_all = sel_stats["surprise_all"]
            sel_valid = valid_all.index_select(0, sel_idx)
            sp_state.selected_frac_last = float(sel_idx.numel()) / float(max(1, n_mtp))
            sp_state.valid_selected_frac_last = float(sel_valid.float().mean().item())
            if valid_all.any() and sel_valid.any():
                r_base = float(rarity_all[valid_all].mean().item())
                r_sel = float(rarity_all.index_select(0, sel_idx)[sel_valid].mean().item())
                s_base = float(surprise_all[valid_all].mean().item())
                s_sel = float(surprise_all.index_select(0, sel_idx)[sel_valid].mean().item())
                sp_state.rarity_enrichment_last = r_sel / max(r_base, 1e-8)
                sp_state.surprise_enrichment_last = s_sel / max(s_base, 1e-8)
            sp_state.last_mtp_loss = float(mtp_det.item())
            sp_state.last_e4a_aux_loss = float(e4a_aux.detach().float().item())

    return base_loss.float() + sp_state.lambda_mtp * mtp_loss.float() + e4a_aux.float()


def after_step_r4d_shared_factor_fused(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    del batch, base_out, step
    tracker: _R4DStepTimingTracker | None = getattr(model, "_r4d_timing_tracker", None)
    if tracker is not None:
        tracker.clear_turn()


def after_step_r4d_sparse_mtp_50pct(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    c1_state = getattr(model, "_dense_signal_c1_state", None)
    if c1_state is not None:
        c1_state.last_norm_hidden = None
    _after_step_e4a(model, batch, base_out, step)
    tracker: _R4DStepTimingTracker | None = getattr(model, "_r4d_timing_tracker", None)
    if tracker is not None:
        tracker.clear_turn()


def collect_diagnostics_r4d_sparse_mtp_50pct(model: nn.Module) -> dict[str, float]:
    """Collect timing, 50% sparse MTP selection stats, c1, e4a, and Muon diagnostics."""
    diag: dict[str, float] = {}
    tracker: _R4DStepTimingTracker | None = getattr(model, "_r4d_timing_tracker", None)
    if tracker is not None:
        diag.update(tracker.diagnostics())

    sp_state: _R4DSparseMTPState | None = getattr(model, "_r4d_sparse_mtp_state", None)
    if sp_state is not None:
        diag["r4d_mtp_keep_frac_target"] = float(sp_state.keep_frac)
        diag["r4d_mtp_selected_frac"] = round(sp_state.selected_frac_last, 4)
        diag["r4d_mtp_flop_savings_pct"] = round((1.0 - sp_state.selected_frac_last) * 100.0, 2)
        diag["r4d_mtp_rarity_enrichment"] = round(sp_state.rarity_enrichment_last, 4)
        diag["r4d_mtp_surprise_enrichment"] = round(sp_state.surprise_enrichment_last, 4)
        diag["r4d_mtp_valid_selected_frac"] = round(sp_state.valid_selected_frac_last, 4)
        diag["r4d_sparse_mtp_loss_last"] = round(sp_state.last_mtp_loss, 5)
        diag["r4d_sparse_e4a_aux_last"] = round(sp_state.last_e4a_aux_loss, 5)
        diag["r4d_sparse_mtp_steps"] = float(sp_state.steps_computed)

    opt = getattr(model, "_r4d_optimizer_ref", None)
    if opt is not None and hasattr(opt, "fast_plan_summary") and callable(opt.fast_plan_summary):
        summary = opt.fast_plan_summary()
        if isinstance(summary, dict) and "num_super_buckets" in summary:
            diag["r4d_num_super_buckets"] = float(summary["num_super_buckets"])

    diag.update(collect_diagnostics_c1_mtp_t2(model))
    diag.update(_collect_e4a_diagnostics(model))
    diag.update(collect_muon_diagnostics(model))
    return diag


# ---------------------------------------------------------------------------
# Multi-GPU Datasheet Roofline Calibration (Directive #111: 40M & 1B x 8 GPUs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUDatasheetSpec:
    """Official NVIDIA hardware datasheet specs for analytical roofline calibration."""

    name: str
    arch: str
    hbm_bw_gbs: float
    bf16_tflops: float
    fp8_or_int8_tflops: float

    @property
    def bf16_ridge_flop_per_byte(self) -> float:
        return (self.bf16_tflops * 1e12) / (self.hbm_bw_gbs * 1e9)

    @property
    def lowprec_ridge_flop_per_byte(self) -> float:
        return (self.fp8_or_int8_tflops * 1e12) / (self.hbm_bw_gbs * 1e9)


GPU_DATASHEET_SPECS: tuple[GPUDatasheetSpec, ...] = (
    GPUDatasheetSpec("RTX 3060 12GB", "sm_86", hbm_bw_gbs=360.0, bf16_tflops=51.0, fp8_or_int8_tflops=102.0),
    GPUDatasheetSpec("L4 24GB", "sm_89", hbm_bw_gbs=300.0, bf16_tflops=121.0, fp8_or_int8_tflops=242.0),
    GPUDatasheetSpec("RTX 5090 32GB", "sm_120", hbm_bw_gbs=1792.0, bf16_tflops=209.5, fp8_or_int8_tflops=419.0),
    GPUDatasheetSpec("A100-SXM4-80G", "sm_80", hbm_bw_gbs=2039.0, bf16_tflops=312.0, fp8_or_int8_tflops=624.0),
    GPUDatasheetSpec("H100-SXM5-80G", "sm_90", hbm_bw_gbs=3350.0, bf16_tflops=989.0, fp8_or_int8_tflops=1979.0),
    GPUDatasheetSpec("H200-SXM-141G", "sm_90", hbm_bw_gbs=4800.0, bf16_tflops=989.0, fp8_or_int8_tflops=1979.0),
    GPUDatasheetSpec("RTX PRO 6000 Blackwell 96GB", "sm_120", hbm_bw_gbs=1792.0, bf16_tflops=504.0, fp8_or_int8_tflops=1008.0),
    GPUDatasheetSpec("B200-SXM-192G", "sm_100", hbm_bw_gbs=8000.0, bf16_tflops=2250.0, fp8_or_int8_tflops=4500.0),
)


def _gemm_fwd_bwd_flops(m: int, k: int, n: int) -> float:
    """Exact Fwd+Bwd GEMM FLOPs: 2*M*K*N (fwd) + 2*M*K*N (dX) + 2*M*K*N (dW) = 6*M*K*N."""
    return 6.0 * float(m) * float(k) * float(n)


def _lowrank_op_hbm_bytes_fwd_bwd(
    m: int,
    in_f: int,
    out_f: int,
    rank: int,
    *,
    fused_paket_c: bool,
    has_in_norm: bool,
) -> tuple[float, int]:
    """Estimate Fwd+Bwd HBM bytes moved and CUDA kernel launches for 1 LowRankBitLinear."""
    if fused_paket_c:
        # Paket-C FastTernaryLinearFn: fused RMSNorm+INT8 act quant, 1-byte saved acts, cached W
        # Fwd: read X (2B), write mid (2B), save x_i8 (1B); read mid (2B), write Y (2B), save mid_i8 (1B)
        # Bwd: read dY/Y/mid_i8/x_i8/W_cached + write dX/dW (~2.5x fwd activation + 3x weight reads)
        act_b = float(m) * (
            (5.0 * in_f) + (7.0 * rank) + (4.0 * out_f)
        )
        w_b = float(rank * in_f + out_f * rank) * 6.0  # cached ternary + BF16 dW write
        launches = 8 if not has_in_norm else 10  # Fwd+Bwd fused kernels
        return act_b + w_b, launches

    # Eager PyTorch STE (40M proxy default): unfused FP32 copies in _ste_activations_8bit & _ste_ternary_weights
    # Each STE pass reads BF16 (2B), writes FP32 intermediates (~16B), writes BF16 out (2B) -> ~20B/elem
    act_b = float(m) * (
        ((24.0 if has_in_norm else 20.0) * in_f)
        + (26.0 * rank)
        + (6.0 * out_f)
    )
    w_b = float(rank * in_f + out_f * rank) * 24.0
    launches = 92 if has_in_norm else 88  # ~46 fwd + ~46 bwd eager CUDA launches
    return act_b + w_b, launches


def _bitlinear_op_hbm_bytes_fwd_bwd(
    m: int,
    in_f: int,
    out_f: int,
    *,
    fused_paket_c: bool,
    has_in_norm: bool,
) -> tuple[float, int]:
    if fused_paket_c:
        act_b = float(m) * (5.0 * in_f + 4.0 * out_f)
        w_b = float(in_f * out_f) * 6.0
        launches = 4 if not has_in_norm else 5
        return act_b + w_b, launches
    act_b = float(m) * (((24.0 if has_in_norm else 20.0) * in_f) + 6.0 * out_f)
    w_b = float(in_f * out_f) * 24.0
    launches = 46 if has_in_norm else 44
    return act_b + w_b, launches


def _project_roofline_time_ms(
    flops: float,
    hbm_bytes: float,
    gpu: GPUDatasheetSpec,
    *,
    use_lowprec_tc: bool = False,
) -> tuple[float, str]:
    """Return analytical roofline time (ms) and bottleneck regime ('compute' vs 'bandwidth')."""
    peak_flops = (gpu.fp8_or_int8_tflops if use_lowprec_tc else gpu.bf16_tflops) * 1e12
    t_compute_ms = (flops / peak_flops) * 1e3
    t_bw_ms = (hbm_bytes / (gpu.hbm_bw_gbs * 1e9)) * 1e3
    if t_bw_ms >= t_compute_ms:
        return t_bw_ms, "bandwidth"
    return t_compute_ms, "compute"


def compute_track4d_roofline_report() -> dict[str, Any]:
    """Compute exact analytical FLOPs, HBM-bytes, kernel-launch, and Arithmetic Intensity deltas
    for BOTH ``r4d_shared_factor_fused`` and ``r4d_sparse_mtp_50pct`` on 40M (``BS=8, T=256``)
    and 1B (``p4_1b_v2_maxspeed.yaml``, ``BS=32, T=768``), calibrated across all 8 NVIDIA GPUs.

    All GPU speedups returned here are explicitly labeled as *datasheet-calibrated analytical
    roofline estimates* (distinct from measured RTX 3060 hardware runs).
    """
    profiles = [
        {
            "label": "40M_p2b_eager_bs8_t256",
            "m": 8 * 256,
            "num_inner": 10,
            "num_edge": 2,
            "hidden": 512,
            "intermediate": 1536,
            "embed_dim": 128,
            "vocab_size": 151936,
            "q_lora": 256,
            "kv_lora": 128,
            "base_r_mlp": 109,
            "base_r_dq": 48,
            "base_r_dkv": 29,
            "has_in_norm": True,
            "fused_paket_c": False,
        },
        {
            "label": "1B_p4_v2_bs32_t768",
            "m": 32 * 768,
            "num_inner": 26,
            "num_edge": 2,
            "hidden": 2048,
            "intermediate": 6656,
            "embed_dim": 768,
            "vocab_size": 151936,
            "q_lora": 1280,
            "kv_lora": 512,
            "base_r_mlp": 576,
            "base_r_dq": 256,
            "base_r_dkv": 128,
            "has_in_norm": False,
            "fused_paket_c": True,
        },
    ]

    report: dict[str, Any] = {
        "disclaimer": "Datasheet-calibrated analytical roofline estimates (distinct from measured RTX 3060 runs).",
        "profiles": {},
    }

    for p in profiles:
        m = int(p["m"])
        n_in = int(p["num_inner"])
        n_ed = int(p["num_edge"])
        h = int(p["hidden"])
        inter = int(p["intermediate"])
        emb = int(p["embed_dim"])
        vocab = int(p["vocab_size"])
        q_r = int(p["q_lora"])
        kv_r = int(p["kv_lora"])
        has_norm = bool(p["has_in_norm"])
        paket_c = bool(p["fused_paket_c"])

        # --- 1) r4d_shared_factor_fused (sibling MLP gate+up & MLA w_dq+w_dkv ops) ---
        r_mlp_f, _, _ = solve_iso_byte_fused_rank(
            h, inter, inter, int(p["base_r_mlp"]), int(p["base_r_mlp"]), has_in_norm=has_norm
        )
        r_mla_f, _, _ = solve_iso_byte_fused_rank(
            h, q_r, kv_r, int(p["base_r_dq"]), int(p["base_r_dkv"]), has_in_norm=has_norm
        )

        # Baseline sibling FLOPs / HBM / launches
        base_sib_flops = (
            n_in
            * (
                2.0 * (_gemm_fwd_bwd_flops(m, h, int(p["base_r_mlp"])) + _gemm_fwd_bwd_flops(m, int(p["base_r_mlp"]), inter))
                + (_gemm_fwd_bwd_flops(m, h, int(p["base_r_dq"])) + _gemm_fwd_bwd_flops(m, int(p["base_r_dq"]), q_r))
                + (_gemm_fwd_bwd_flops(m, h, int(p["base_r_dkv"])) + _gemm_fwd_bwd_flops(m, int(p["base_r_dkv"]), kv_r))
            )
            + n_ed
            * (
                2.0 * _gemm_fwd_bwd_flops(m, h, inter)
                + _gemm_fwd_bwd_flops(m, h, q_r)
                + _gemm_fwd_bwd_flops(m, h, kv_r)
            )
        )
        fused_sib_flops = (
            n_in
            * (
                (_gemm_fwd_bwd_flops(m, h, r_mlp_f) + _gemm_fwd_bwd_flops(m, r_mlp_f, 2 * inter))
                + (_gemm_fwd_bwd_flops(m, h, r_mla_f) + _gemm_fwd_bwd_flops(m, r_mla_f, q_r + kv_r))
            )
            + n_ed * (_gemm_fwd_bwd_flops(m, h, 2 * inter) + _gemm_fwd_bwd_flops(m, h, q_r + kv_r))
        )

        b_mlp_h, b_mlp_l = _lowrank_op_hbm_bytes_fwd_bwd(m, h, inter, int(p["base_r_mlp"]), fused_paket_c=paket_c, has_in_norm=has_norm)
        b_dq_h, b_dq_l = _lowrank_op_hbm_bytes_fwd_bwd(m, h, q_r, int(p["base_r_dq"]), fused_paket_c=paket_c, has_in_norm=has_norm)
        b_dkv_h, b_dkv_l = _lowrank_op_hbm_bytes_fwd_bwd(m, h, kv_r, int(p["base_r_dkv"]), fused_paket_c=paket_c, has_in_norm=has_norm)
        be_mlp_h, be_mlp_l = _bitlinear_op_hbm_bytes_fwd_bwd(m, h, inter, fused_paket_c=paket_c, has_in_norm=has_norm)
        be_dq_h, be_dq_l = _bitlinear_op_hbm_bytes_fwd_bwd(m, h, q_r, fused_paket_c=paket_c, has_in_norm=has_norm)
        be_dkv_h, be_dkv_l = _bitlinear_op_hbm_bytes_fwd_bwd(m, h, kv_r, fused_paket_c=paket_c, has_in_norm=has_norm)

        f_mlp_h, f_mlp_l = _lowrank_op_hbm_bytes_fwd_bwd(m, h, 2 * inter, r_mlp_f, fused_paket_c=paket_c, has_in_norm=has_norm)
        f_mla_h, f_mla_l = _lowrank_op_hbm_bytes_fwd_bwd(m, h, q_r + kv_r, r_mla_f, fused_paket_c=paket_c, has_in_norm=has_norm)
        fe_mlp_h, fe_mlp_l = _bitlinear_op_hbm_bytes_fwd_bwd(m, h, 2 * inter, fused_paket_c=paket_c, has_in_norm=has_norm)
        fe_mla_h, fe_mla_l = _bitlinear_op_hbm_bytes_fwd_bwd(m, h, q_r + kv_r, fused_paket_c=paket_c, has_in_norm=has_norm)

        base_sib_hbm = n_in * (2.0 * b_mlp_h + b_dq_h + b_dkv_h) + n_ed * (2.0 * be_mlp_h + be_dq_h + be_dkv_h)
        fused_sib_hbm = n_in * (f_mlp_h + f_mla_h) + n_ed * (fe_mlp_h + fe_mla_h)
        base_sib_launches = n_in * (2 * b_mlp_l + b_dq_l + b_dkv_l) + n_ed * (2 * be_mlp_l + be_dq_l + be_dkv_l)
        fused_sib_launches = n_in * (f_mlp_l + f_mla_l) + n_ed * (fe_mlp_l + fe_mla_l)

        base_sib_ai = base_sib_flops / max(base_sib_hbm, 1.0)
        fused_sib_ai = fused_sib_flops / max(fused_sib_hbm, 1.0)

        shared_gpu_table: dict[str, dict[str, Any]] = {}
        for gpu in GPU_DATASHEET_SPECS:
            t_b, reg_b = _project_roofline_time_ms(base_sib_flops, base_sib_hbm, gpu, use_lowprec_tc=False)
            t_f, reg_f = _project_roofline_time_ms(fused_sib_flops, fused_sib_hbm, gpu, use_lowprec_tc=False)
            t_b_lp, reg_b_lp = _project_roofline_time_ms(base_sib_flops, base_sib_hbm, gpu, use_lowprec_tc=True)
            t_f_lp, reg_f_lp = _project_roofline_time_ms(fused_sib_flops, fused_sib_hbm, gpu, use_lowprec_tc=True)
            shared_gpu_table[gpu.name] = {
                "arch": gpu.arch,
                "bf16_ridge": round(gpu.bf16_ridge_flop_per_byte, 1),
                "fp8_int8_ridge": round(gpu.lowprec_ridge_flop_per_byte, 1),
                "bf16_base_regime": reg_b,
                "bf16_fused_regime": reg_f,
                "bf16_sibling_speedup_x": round(t_b / max(t_f, 1e-9), 3),
                "fp8_base_regime": reg_b_lp,
                "fp8_fused_regime": reg_f_lp,
                "fp8_sibling_speedup_x": round(t_b_lp / max(t_f_lp, 1e-9), 3),
            }

        # --- 2) r4d_sparse_mtp_50pct vs full 100% c1_mtp_t2 ---
        m_mtp_full = m
        m_mtp_sparse = m // 2
        # MTP-2 ops per token: _embed_ids(emb->h) + MTPHead(2h->h x2 + h->h) + embed_out(h->emb) + lm_head(emb->V)
        mtp_flops_per_tok = (
            _gemm_fwd_bwd_flops(1, emb, h)
            + 2.0 * _gemm_fwd_bwd_flops(1, 2 * h, h)
            + _gemm_fwd_bwd_flops(1, h, h)
            + _gemm_fwd_bwd_flops(1, h, emb)
            + _gemm_fwd_bwd_flops(1, emb, vocab)
        )
        # Fused in-place BF16 chunked CE (2B fwd logits + 2B in-place dlogits) + head activations + chunk weight reads
        ce_chunks_full = max(1, math.ceil(m_mtp_full / 512.0))
        ce_chunks_sparse = max(1, math.ceil(m_mtp_sparse / 512.0))
        mtp_hbm_full = (
            float(m_mtp_full) * (4.0 * vocab + 20.0 * h + 8.0 * emb)
            + float(ce_chunks_full) * float(emb * vocab * 4)
        )
        mtp_hbm_sparse = (
            float(m_mtp_sparse) * (4.0 * vocab + 20.0 * h + 8.0 * emb)
            + float(ce_chunks_sparse) * float(emb * vocab * 4)
            # Tiny selector overhead in embed_dim space (negligible vs 152k vocab!)
            + float(m_mtp_full) * float(emb * 6)
        )
        mtp_flops_full = mtp_flops_per_tok * float(m_mtp_full)
        mtp_flops_sparse = mtp_flops_per_tok * float(m_mtp_sparse)

        mtp_gpu_table: dict[str, dict[str, Any]] = {}
        for gpu in GPU_DATASHEET_SPECS:
            t_full, reg_full = _project_roofline_time_ms(mtp_flops_full, mtp_hbm_full, gpu, use_lowprec_tc=False)
            t_sp, reg_sp = _project_roofline_time_ms(mtp_flops_sparse, mtp_hbm_sparse, gpu, use_lowprec_tc=False)
            t_full_lp, reg_full_lp = _project_roofline_time_ms(mtp_flops_full, mtp_hbm_full, gpu, use_lowprec_tc=True)
            t_sp_lp, reg_sp_lp = _project_roofline_time_ms(mtp_flops_sparse, mtp_hbm_sparse, gpu, use_lowprec_tc=True)
            mtp_gpu_table[gpu.name] = {
                "arch": gpu.arch,
                "bf16_ridge": round(gpu.bf16_ridge_flop_per_byte, 1),
                "fp8_int8_ridge": round(gpu.lowprec_ridge_flop_per_byte, 1),
                "bf16_regime": reg_full,
                "bf16_mtp_speedup_x": round(t_full / max(t_sp, 1e-9), 3),
                "fp8_regime": reg_full_lp,
                "fp8_mtp_speedup_x": round(t_full_lp / max(t_sp_lp, 1e-9), 3),
                "mtp_speedup_x": round(t_full / max(t_sp, 1e-9), 3),
            }

        report["profiles"][p["label"]] = {
            "r4d_shared_factor_fused": {
                "fused_mlp_rank": r_mlp_f,
                "fused_mla_rank": r_mla_f,
                "flops_delta_pct": round((fused_sib_flops / base_sib_flops - 1.0) * 100.0, 2),
                "hbm_bytes_delta_pct": round((fused_sib_hbm / base_sib_hbm - 1.0) * 100.0, 2),
                "kernel_launches_delta_pct": round((fused_sib_launches / base_sib_launches - 1.0) * 100.0, 2),
                "base_arithmetic_intensity_flop_per_b": round(base_sib_ai, 2),
                "fused_arithmetic_intensity_flop_per_b": round(fused_sib_ai, 2),
                "ai_gain_pct": round((fused_sib_ai / max(base_sib_ai, 1e-9) - 1.0) * 100.0, 2),
                "classification": (
                    "compute_saving + bandwidth_and_launch_saving"
                    if fused_sib_flops < base_sib_flops
                    else "bandwidth_and_launch_saving (raises AI on high-ridge L4/H100/Blackwell/B200)"
                ),
                "gpu_projections": shared_gpu_table,
            },
            "r4d_sparse_mtp_50pct": {
                "flops_delta_pct": round((mtp_flops_sparse / mtp_flops_full - 1.0) * 100.0, 2),
                "hbm_bytes_delta_pct": round((mtp_hbm_sparse / mtp_hbm_full - 1.0) * 100.0, 2),
                "kernel_launches_delta_pct": round((ce_chunks_sparse / ce_chunks_full - 1.0) * 100.0, 2),
                "full_mtp_ai_flop_per_b": round(mtp_flops_full / max(mtp_hbm_full, 1.0), 2),
                "sparse_mtp_ai_flop_per_b": round(mtp_flops_sparse / max(mtp_hbm_sparse, 1.0), 2),
                "classification": "both_compute_saving_and_bandwidth_saving (-50% FLOPs & ~-50% 152k-vocab HBM across all 8 GPUs)",
                "gpu_projections": mtp_gpu_table,
            },
        }
    return report


# ---------------------------------------------------------------------------
# Experiment Registry
# ---------------------------------------------------------------------------


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return Track 4D experiments keyed by experiment name."""
    specs = [
        ExperimentSpec(
            name="r4d_shared_factor_fused",
            track=TRACK_NAME,
            description=(
                "Iso-byte algebraic sibling fusion (SwiGLU gate+up r=128 & MLA w_dq+w_dkv r=64 on "
                "inner LowRankBitLinear + edge BitLinear; -25% quantized linear modules, -15 KB) "
                "paired with fast 8-bit NorMuon-QAT (b2_normuon_int8_sr)."
            ),
            patch_model=patch_model_r4d_shared_factor_fused,
            build_optimizer=build_r4d_shared_factor_optimizer,
            compute_loss=None,
            collect_diagnostics=collect_diagnostics_r4d_shared_factor_fused,
            after_step=after_step_r4d_shared_factor_fused,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="r4d_sparse_mtp_50pct",
            track=TRACK_NAME,
            description=(
                "50% Hard+Strided Sparse MTP-2 (selects K=N//2 positions in compact embed_dim space "
                "BEFORE mtp_head, embed_out_proj & 152k ChunkedCE -> -50% MTP FLOPs/HBM, 0 B inf) "
                "paired with fast b2_normuon_int8_sr + zero-sync e4a(0.025)."
            ),
            patch_model=patch_model_r4d_sparse_mtp_50pct,
            build_optimizer=build_r4d_shared_factor_optimizer,
            compute_loss=compute_loss_r4d_sparse_mtp_50pct,
            collect_diagnostics=collect_diagnostics_r4d_sparse_mtp_50pct,
            after_step=after_step_r4d_sparse_mtp_50pct,
            needs_logits=False,
        ),
    ]
    return {spec.name: spec for spec in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "FusedSharedLowRankBitLinear",
    "FusedSharedMLA",
    "FusedSwiGLUMLP",
    "GPUDatasheetSpec",
    "GPU_DATASHEET_SPECS",
    "build_r4d_shared_factor_optimizer",
    "collect_diagnostics_r4d_shared_factor_fused",
    "collect_diagnostics_r4d_sparse_mtp_50pct",
    "compute_loss_r4d_sparse_mtp_50pct",
    "compute_track4d_roofline_report",
    "get_experiments",
    "packed_lowrank_total_bytes",
    "patch_model_r4d_shared_factor_fused",
    "patch_model_r4d_sparse_mtp_50pct",
    "select_sparse_mtp_indices",
    "solve_iso_byte_fused_rank",
    "target_bits_for_exact_rank",
]
