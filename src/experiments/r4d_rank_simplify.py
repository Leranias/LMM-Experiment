"""Round-4 Track 4D (`@tok-multiview`): Adaptive Recurrent Depth (MoD) & Bottleneck Simplification.

Implements two primary architecture-level training/inference speedups (plus one clean isolated
control) paired with fast batched/compiled 8-bit NorMuon-QAT (``b2_normuon_int8_sr``), zero-stall
CUDA-event timing (``fwd_bwd_ms_mean``, ``opt_step_ms_mean``), and a programmatic Multi-GPU
Datasheet Roofline Calibration across 8 NVIDIA GPUs (RTX 3060, L4, RTX 5090, A100, H100, H200,
RTX PRO 6000 Blackwell, B200) for both 40M (``BS=8, T=256``) and 1B (``BS=32, T=768``):

1. ``r4d_adaptive_mod_recurrent`` (**PRIORITY SPEC**, strictly iso-byte ``<= 51.243 MiB``):
   - **Token-Level Adaptive Recurrent Depth (Mixture-of-Depths / Fixed-Capacity Top-K Halting)**
     built directly on top of ``d2_recurrent_mhc`` (1 Prelude + 4 × 1.1557-Bit Core × 3 Loops +
     1 Coda, `-23.3 KB` under baseline) + ``fast b2_normuon_int8_sr``:
       - Prelude (1 block): 100% of tokens (``1.0`` eff. layer)
       - Loop 0 (4 Core blocks): 100% of tokens (``4.0`` eff. layers — Retrieval-First Engram!)
       - Loop 1 (4 Core blocks): Top-50% hardest tokens (``2.0`` eff. layers, static ``(B, T//2, H)``!)
       - Loop 2 (4 Core blocks): Top-25% hardest factual/reasoning tokens (nested inside Loop 1,
         ``1.0`` eff. layer, static ``(B, T//4, H)``!)
       - Coda (1 block): 100% of tokens (``1.0`` eff. layer)
     - **Total effective depth: ``9.0`` layers** vs ``14.0`` full ``d2`` (**-35.7% total / -41.7% Core FLOPs**)
       and vs ``12.0`` baseline (**-25.0% fewer layers than baseline**), while preserving full
       14-layer multi-hop recurrent depth for the Top-25% hardest tokens!
     - Preserves **exact original-position RoPE** (per-batch gathered ``cos[pos_idx], sin[pos_idx]``),
       **exact original Engram N-gram hashes**, native ``is_causal=True`` FlashAttention, and
       **100% strictly causal ``eval()``** via EMA-calibrated pointwise thresholding (``r >= tau``)
       with right-padded causal compaction (0 future leakage, 0 extra KV-cache bloat, `+2.00 KB`
       for 2 scalar routers -> net ``-21.3 KB`` SMALLER than baseline!).

2. ``r4d_no_midnorm_rankdrop`` (**SECONDARY SPEC**, strictly iso-byte ``51.2530 MiB <= 51.2634 MiB``):
   - Replaces all 80 inner ``LowRankBitLinear`` layers with ``SimplifiedLowRankBitLinear``:
     - **Removes ``mid_norm``** (`-5,550` BF16 params = `-11,100 B`), replacing the `(B*T, r)`
       RMSNorm Fwd+Bwd pass with a **zero-activation-kernel centered scalar gain**
       (`eff_gain = 1.0 + mid_gain_delta`, `+160 B` total -> net `-10,940 B` smaller) using exact
       odd-homogeneity folding ``Quant_8(c * mid) @ W_b^T == Quant_8(mid) @ (c * W_b)^T`` directly
       onto ``W_b`` (folds losslessly into FP32 ``scale_b`` at inference -> 0 extra inference ops!).
     - **Coprime-Cyclic Structured ~25% Bottleneck Rank-Drop** during training: drops a cyclic
       block of ``r - r_keep`` channels per step with constant TensorCore multiple-of-8 ``r_keep``
       (`80/56/40/24/24` on 40M -> `-24.1%` LowRank FLOPs; exact `432/288/192/96` on 1B ->
       exact `-25.00%` LowRank FLOPs), mathematically uniform per-channel exposure via cyclic
       subgroup coverage (0 ``randperm``, 0 GPU RNG, 0 atomic ``index_add_``, idempotent under
       gradient checkpointing recomputation, full 100% rank active at ``eval()``).

3. ``r4d_no_midnorm_only`` (Clean isolated control: ``rank_drop_prob = 0.0``):
   - Isolates removing ``mid_norm`` alone from 25% structured rank-drop on the exact same module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments import ExperimentSpec, compute_packed_inference_bytes
from src.experiments.hyperloop_routing import (
    HyperloopSandwichCore,
    collect_d2_diagnostics,
    patch_d2_recurrent_mhc,
)
from src.experiments.muon_qat import (
    collect_diagnostics as collect_muon_diagnostics,
    partition_muon_parameters,
)
from src.experiments.round3_sprint import (
    _StepTimingTracker,
    _build_fast_b2_muon_optimizer,
    _optimizer_runtime_diagnostics,
)
from src.model.bitlinear import (
    FastTernaryLinearFn,
    FusedRMSNormFP8LinearFn,
    FusedRMSNormTernaryLinearFn,
    FusedSwiGLURMSNormFP8LinearFn,
    FusedSwiGLURMSNormTernaryLinearFn,
    Int8TernaryLinearFn,
    RMSNorm,
)
from src.model.mla import MultiHeadLatentAttention
from src.model.sub1bit import (
    LowRankBitLinear,
    _ste_activations_8bit,
    _ste_ternary_weights,
)
from src.model.triton_kernels import fused_mla_kv_assemble

TRACK_NAME = "round4_track_4d"

# Expected fraction of non-zero ternary weights {-1, +1} in LowRankBitLinear (init=0.75, Muon~0.73)
EXPECTED_TERNARY_NONZERO_FRAC: float = 0.73


# =============================================================================
# PART 1: Priority Spec — Token-Level Adaptive Recurrent Depth (MoD on d2)
# =============================================================================


def _rotate_half_last(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_per_batch_rope(
    x: torch.Tensor,
    cos_b: torch.Tensor,
    sin_b: torch.Tensor,
) -> torch.Tensor:
    """Apply per-batch gathered RoPE ``cos_b, sin_b`` of shape ``(B, 1, K, d_rope)`` to ``(B, H, K, d_rope)``."""
    xf = x.float()
    cf = cos_b.float()
    sf = sin_b.float()
    out = xf * cf + _rotate_half_last(xf) * sf
    return out.to(x.dtype)


def _run_mla_with_per_batch_rope(
    attn: MultiHeadLatentAttention,
    x_norm: torch.Tensor,
    cos_b: torch.Tensor,
    sin_b: torch.Tensor,
) -> torch.Tensor:
    """Execute an existing ``MultiHeadLatentAttention`` module with per-batch original-position RoPE.

    Uses the exact weights & projections of ``attn`` (zero extra params, 100% compatible with
    NorMuon & packed inference) while keeping native ``is_causal=True`` FlashAttention over
    strictly ascending routed token subsequences.
    """
    bsz, seq_len, _ = x_norm.shape

    # 1. Compressed Query -> (B, H, K, d_nope + d_rope)
    dq_out = attn.w_dq(x_norm)
    c_q = attn.q_norm(dq_out)
    q_raw = attn.w_uq(c_q).view(bsz, seq_len, attn.num_heads, attn.qk_head_dim).transpose(1, 2)
    q_nope, q_rope_raw = torch.split(q_raw, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    q_rope = _apply_per_batch_rope(q_rope_raw, cos_b, sin_b)
    q = torch.cat([q_nope, q_rope], dim=-1)

    # 2. Compressed Latent KV + Decoupled Shared k_rope
    dkv_out = attn.w_dkv(x_norm)
    if not torch.is_autocast_enabled() and attn.w_kr.weight.dtype != x_norm.dtype:
        k_rope_proj = F.linear(x_norm, attn.w_kr.weight.to(x_norm.dtype))
    else:
        k_rope_proj = attn.w_kr(x_norm)
    k_rope = _apply_per_batch_rope(k_rope_proj.unsqueeze(1), cos_b, sin_b)  # (B, 1, K, d_rope)

    c_kv = attn.kv_norm(dkv_out)
    kv_raw = attn.w_ukv(c_kv).view(
        bsz, seq_len, attn.num_heads, attn.qk_nope_head_dim + attn.v_head_dim
    )
    k, v = fused_mla_kv_assemble(
        kv_raw, k_rope, attn.qk_nope_head_dim, attn.qk_rope_head_dim, attn.v_head_dim
    )

    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)

    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    attn_out = attn_out.transpose(1, 2).contiguous().view(
        bsz, seq_len, attn.num_heads * attn.v_head_dim
    )
    return attn.w_o(attn_out)


def _run_mla_cached_with_per_batch_rope(
    attn: MultiHeadLatentAttention,
    x_norm: torch.Tensor,
    cos_b: torch.Tensor,
    sin_b: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Incremental MLA attention with exact original-position RoPE for adaptive routed caches."""
    bsz, step_len, _ = x_norm.shape

    dq_out = attn.w_dq(x_norm)
    c_q = attn.q_norm(dq_out)
    q_raw = attn.w_uq(c_q).view(bsz, step_len, attn.num_heads, attn.qk_head_dim).transpose(1, 2)
    q_nope, q_rope_raw = torch.split(q_raw, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    q_rope = _apply_per_batch_rope(q_rope_raw, cos_b, sin_b)
    q = torch.cat([q_nope, q_rope], dim=-1)

    dkv_out = attn.w_dkv(x_norm)
    if not torch.is_autocast_enabled() and attn.w_kr.weight.dtype != x_norm.dtype:
        k_rope_proj = F.linear(x_norm, attn.w_kr.weight.to(x_norm.dtype))
    else:
        k_rope_proj = attn.w_kr(x_norm)
    k_rope_new = _apply_per_batch_rope(k_rope_proj.unsqueeze(1), cos_b, sin_b)

    c_kv_new = attn.kv_norm(dkv_out)
    if past_kv is not None:
        c_kv = torch.cat([past_kv[0], c_kv_new], dim=1)
        k_rope = torch.cat([past_kv[1], k_rope_new], dim=2)
    else:
        c_kv = c_kv_new
        k_rope = k_rope_new
    present_kv = (c_kv, k_rope)

    kv_len = c_kv.shape[1]
    kv_raw = attn.w_ukv(c_kv).view(
        bsz, kv_len, attn.num_heads, attn.qk_nope_head_dim + attn.v_head_dim
    )
    k, v = fused_mla_kv_assemble(
        kv_raw, k_rope, attn.qk_nope_head_dim, attn.qk_rope_head_dim, attn.v_head_dim
    )
    if k.dtype != q.dtype:
        k = k.to(q.dtype)
    if v.dtype != q.dtype:
        v = v.to(q.dtype)

    if past_kv is None:
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    elif step_len == 1:
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
    else:
        past_n = past_kv[0].shape[1]
        q_pos = torch.arange(past_n, past_n + step_len, device=q.device).unsqueeze(1)
        k_pos = torch.arange(0, kv_len, device=q.device).unsqueeze(0)
        causal_mask = k_pos <= q_pos
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)

    attn_out = attn_out.transpose(1, 2).contiguous().view(
        bsz, step_len, attn.num_heads * attn.v_head_dim
    )
    return attn.w_o(attn_out), present_kv


class AdaptiveMoDHyperloopCore(HyperloopSandwichCore):
    """Token-Level Adaptive Recurrent Depth (Mixture-of-Depths) on ``HyperloopSandwichCore``.

    Hierarchical fixed-capacity routing during training (100% static tensor shapes, compile &
    CUDAGraph safe) paired with 100% strictly causal EMA-threshold routing during ``eval()``:
      - Prelude: 100% of tokens (1.0 eff. layer)
      - Loop 0 (4 Core blocks): 100% of tokens (4.0 eff. layers, Retrieval-First Engram)
      - Loop 1 (4 Core blocks): Top-50% tokens (2.0 eff. layers, static ``(B, K1, H)``)
      - Loop 2 (4 Core blocks): Top-25% tokens nested inside Loop 1 (1.0 eff. layer, static ``(B, K2, H)``)
      - Coda: 100% of tokens (1.0 eff. layer)
    Total: ``9.0`` effective layers (vs ``14.0`` full ``d2`` and ``12.0`` baseline) at
    ``+2,052 B`` router params (``51.2426 MiB`` total = ``-21.3 KB`` SMALLER than baseline!).
    """

    def __init__(
        self,
        base_core: HyperloopSandwichCore,
        *,
        cap_loop1: float = 0.50,
        cap_loop2: float = 0.25,
        router_aux_weight: float = 0.01,
        tau_ema_decay: float = 0.95,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        nn.Module.__init__(self)
        if not (0.0 < cap_loop2 <= cap_loop1 <= 1.0):
            raise ValueError(
                f"Require 0 < cap_loop2 ({cap_loop2}) <= cap_loop1 ({cap_loop1}) <= 1.0."
            )
        if base_core.num_loops < 3:
            raise ValueError(
                f"AdaptiveMoDHyperloopCore requires num_loops >= 3, got {base_core.num_loops}."
            )

        # Reuse exact base HyperloopSandwichCore submodules & parameters (zero extra copies!)
        self.hidden_size = int(base_core.hidden_size)
        self.num_core_blocks = int(base_core.num_core_blocks)
        self.num_loops = int(base_core.num_loops)
        self.sinkhorn_iters = int(base_core.sinkhorn_iters)
        self.effective_layers = int(base_core.effective_layers)
        self.rms_norm_eps = float(rms_norm_eps)

        self.prelude = base_core.prelude
        self.core_blocks = base_core.core_blocks
        self.coda = base_core.coda
        self.prelude_mhc = base_core.prelude_mhc
        self.core_mhcs = base_core.core_mhcs
        self.coda_mhc = base_core.coda_mhc
        self.loop_emb = base_core.loop_emb
        self.loop_gate = base_core.loop_gate
        self.loop_engram_logits = base_core.loop_engram_logits
        self.stream_merge_logits = base_core.stream_merge_logits

        self._last_loop_cos = list(base_core._last_loop_cos)
        self._last_loop_delta_ratio = list(base_core._last_loop_delta_ratio)
        self._last_loop_norm_ratio = list(base_core._last_loop_norm_ratio)
        self._last_loop_stream_cos = list(base_core._last_loop_stream_cos)

        self.cap_loop1 = float(cap_loop1)
        self.cap_loop2 = float(cap_loop2)
        self.router_aux_weight = float(router_aux_weight)
        self.tau_ema_decay = float(tau_ema_decay)
        self.expected_effective_layers = (
            1.0
            + float(self.num_core_blocks) * (1.0 + self.cap_loop1 + self.cap_loop2)
            + 1.0
        )

        # Two ultra-lightweight scalar routers (2 * (H + 1) = 1,026 params = +2,052 B BF16!)
        self.loop1_router = nn.Linear(self.hidden_size, 1, bias=True)
        self.loop2_router = nn.Linear(self.hidden_size, 1, bias=True)
        nn.init.normal_(self.loop1_router.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop1_router.bias)
        nn.init.normal_(self.loop2_router.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.loop2_router.bias)

        # Pointwise causal inference thresholds calibrated via training-only EMA (0 params)
        self.register_buffer("tau_loop1", torch.zeros((), dtype=torch.float32))
        self.register_buffer("tau_loop2", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_tau_initialized", torch.zeros((), dtype=torch.bool))
        # Plain Python mirror avoids any per-step CUDA `.item()` stream sync during training
        self._tau_ready_py: bool = False

        # Pending training-only causal calibration aux loss (cleared every step)
        self._pending_router_aux_loss: torch.Tensor | None = None

        # Detached zero-sync diagnostic caches
        self._last_train_k1_frac: float = self.cap_loop1
        self._last_train_k2_frac: float = self.cap_loop2
        self._last_eval_k1_frac: torch.Tensor | None = None
        self._last_eval_k2_frac: torch.Tensor | None = None
        self._last_r1_gate_mean: torch.Tensor | None = None
        self._last_r1_gate_std: torch.Tensor | None = None
        self._last_r2_gate_mean: torch.Tensor | None = None
        self._last_r2_gate_std: torch.Tensor | None = None
        self._last_r1_bce: torch.Tensor | None = None
        self._last_r2_bce: torch.Tensor | None = None
        self._last_r1_thresh_acc: torch.Tensor | None = None
        self._last_r2_thresh_acc: torch.Tensor | None = None

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        if not self._tau_initialized.is_meta:
            self._tau_ready_py = bool(self._tau_initialized.item())

    def pop_router_aux_loss(self) -> torch.Tensor | None:
        aux = self._pending_router_aux_loss
        self._pending_router_aux_loss = None
        return aux

    def _score_router(self, router: nn.Linear, streams: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal pointwise scalar logits ``(B, L)`` in FP32 from 2-stream state."""
        h_mean = 0.5 * (streams[:, :, 0, :] + streams[:, :, 1, :])
        h_norm = F.rms_norm(h_mean, (self.hidden_size,), None, self.rms_norm_eps)
        w = router.weight
        b = router.bias
        if not torch.is_autocast_enabled() and w.dtype != h_norm.dtype:
            w = w.to(h_norm.dtype)
            b = b.to(h_norm.dtype) if b is not None else None
        return F.linear(h_norm, w, b).squeeze(-1).float()

    def _run_block_delta_routed(
        self,
        block: Any,
        x_mod: torch.Tensor,
        cos_b: torch.Tensor,
        sin_b: torch.Tensor,
        input_ids_sub: torch.Tensor,
        engram_indices_sub: torch.Tensor | None,
        loop_engram_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        """Execute one Core block on compacted routed tokens with exact original-position RoPE."""
        x_in_norm = block.input_norm(x_mod)
        if block.is_mla:
            attn_out = _run_mla_with_per_batch_rope(block.attn, x_in_norm, cos_b, sin_b)
        else:
            # Fallback for non-MLA GQA blocks in small tests
            bsz, seq_len, _ = x_in_norm.shape
            attn = block.attn
            q = attn.q_proj(x_in_norm).view(bsz, seq_len, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(x_in_norm).view(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(x_in_norm).view(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)
            q = _apply_per_batch_rope(q, cos_b, sin_b)
            k = _apply_per_batch_rope(k, cos_b, sin_b)
            if attn.kv_repeat > 1:
                k = k.repeat_interleave(attn.kv_repeat, dim=1)
                v = v.repeat_interleave(attn.kv_repeat, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = attn.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, attn.hidden_size))

        h = x_mod + attn_out
        if block.engram is not None:
            eng_delta = block.engram(h, input_ids_sub, precomputed_indices=engram_indices_sub)
            if loop_engram_scale is not None:
                eng_delta = eng_delta * loop_engram_scale.to(eng_delta.dtype)
            h = h + eng_delta
        mlp_out = block.mlp(block.post_attn_norm(h))
        return (h + mlp_out) - x_mod

    def _run_core_loop_full(
        self,
        streams: torch.Tensor,
        loop_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_ids: torch.Tensor,
        mem_len: int,
        engram_indices: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        engram_scales: torch.Tensor,
    ) -> torch.Tensor:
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
            self._record_loop_stats(loop_idx, h_before, streams)
        return streams

    def _run_core_loop_routed(
        self,
        streams_sub: torch.Tensor,
        loop_idx: int,
        pos_idx: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_ids_sub: torch.Tensor,
        engram_indices_sub: torch.Tensor | None,
        engram_scales: torch.Tensor,
    ) -> torch.Tensor:
        # Gather exact original-position RoPE: (B, 1, K, d_rope)
        cos_b = cos[pos_idx].unsqueeze(1)
        sin_b = sin[pos_idx].unsqueeze(1)
        h_before = streams_sub.detach().float().mean(dim=-2) if not torch.compiler.is_compiling() else None

        cur = streams_sub
        for c_idx in range(self.num_core_blocks):
            core_block = self.core_blocks[c_idx]
            mhc = self.core_mhcs[c_idx]
            x_in, h_res, h_post = mhc.prepare(cur, step_idx=loop_idx)
            x_mod = self._apply_loop_modulation(x_in, loop_idx)
            e_scale = engram_scales[loop_idx, c_idx] if core_block.engram is not None else None
            delta = self._run_block_delta_routed(
                core_block,
                x_mod,
                cos_b,
                sin_b,
                input_ids_sub,
                engram_indices_sub,
                e_scale,
            )
            cur = mhc.combine(cur, h_res, h_post, delta)

        if not torch.compiler.is_compiling() and h_before is not None:
            self._record_loop_stats(loop_idx, h_before, cur)
        return cur

    def _record_loop_stats(
        self,
        loop_idx: int,
        h_before: torch.Tensor,
        streams_after: torch.Tensor,
    ) -> None:
        s_det = streams_after.detach().float()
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

    @staticmethod
    def _compact_causal_mask(
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Right-pad variable-length per-row boolean selections ``(B, L)`` to ``(B, K_max)``.

        Valid positions appear strictly sorted ascending in ``[0 .. k_b - 1]``; right-padded
        slots ``[k_b .. K_max - 1]`` carry index ``0`` and ``valid=False``. Under strictly causal
        attention + left-padded causal Engram Conv1d, valid positions ``< k_b`` NEVER read any
        right-padded slot ``>= k_b`` -> exact bit-for-bit causal isolation!
        """
        bsz, seq_len = mask.shape
        device = mask.device
        counts = mask.sum(dim=1)  # (B,)
        k_max = int(counts.max().item())
        if k_max <= 0:
            return (
                torch.zeros((bsz, 0), dtype=torch.long, device=device),
                torch.zeros((bsz, 0), dtype=torch.bool, device=device),
                0,
            )

        # Vectorized stable compaction (no per-token Python loop)
        pos_grid = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        # Sort key puts True positions first in exact ascending original order
        sort_key = torch.where(mask, pos_grid, pos_grid + seq_len)
        order = torch.argsort(sort_key, dim=1, stable=True)[:, :k_max]
        valid = torch.arange(k_max, device=device).unsqueeze(0) < counts.unsqueeze(1)
        pos_idx = torch.where(valid, order, torch.zeros_like(order))
        return pos_idx, valid, k_max

    def _gather_tokens(
        self,
        streams: torch.Tensor,
        input_ids: torch.Tensor,
        engram_indices: torch.Tensor | None,
        pos_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        bsz, k_len = pos_idx.shape
        s_idx = pos_idx.unsqueeze(-1).unsqueeze(-1).expand(bsz, k_len, 2, self.hidden_size)
        streams_sub = torch.gather(streams, 1, s_idx)
        ids_sub = torch.gather(input_ids, 1, pos_idx)
        if engram_indices is not None:
            e_idx = pos_idx.unsqueeze(-1).expand(bsz, k_len, engram_indices.shape[-1])
            eng_sub: torch.Tensor | None = torch.gather(engram_indices, 1, e_idx)
        else:
            eng_sub = None
        return streams_sub, ids_sub, eng_sub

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
        self._pending_router_aux_loss = None
        if engram_indices is None:
            first_eng = self.engram
            if first_eng is not None:
                engram_indices = first_eng.compute_hash_indices(input_ids)

        bsz, seq_len, _ = x.shape
        streams = torch.stack([x, x], dim=-2)  # (B, T, 2, D)

        # 1. Unshared Prelude (Edge 1.58-Bit, 100% tokens)
        x_in, h_res, h_post = self.prelude_mhc.prepare(streams, step_idx=0)
        delta = self._run_block_delta(
            self.prelude, x_in, cos, sin, input_ids, mem_len, engram_indices, attn_mask
        )
        streams = self.prelude_mhc.combine(streams, h_res, h_post, delta)

        engram_scales = 2.0 * torch.sigmoid(self.loop_engram_logits.float())

        # 2. Loop 0 (4 Core blocks, 100% tokens — Retrieval-First Engram Lookup!)
        streams = self._run_core_loop_full(
            streams, 0, cos, sin, input_ids, mem_len, engram_indices, attn_mask, engram_scales
        )

        # 3. Loops 1 & 2: Adaptive Mixture-of-Depths Routing (if mem_len == 0 and T >= 4)
        can_route = (mem_len == 0) and (attn_mask is None) and (seq_len >= 4)
        if not can_route:
            for loop_idx in range(1, self.num_loops):
                streams = self._run_core_loop_full(
                    streams,
                    loop_idx,
                    cos,
                    sin,
                    input_ids,
                    mem_len,
                    engram_indices,
                    attn_mask,
                    engram_scales,
                )
        elif self.training:
            # --- TRAINING: Fixed-Capacity Static-Shape Top-K (compile & CUDAGraph safe!) ---
            k1 = max(1, min(seq_len, int(round(seq_len * self.cap_loop1))))
            k2 = max(1, min(k1, int(round(seq_len * self.cap_loop2))))
            self._last_train_k1_frac = float(k1) / float(seq_len)
            self._last_train_k2_frac = float(k2) / float(seq_len)

            # Loop 1 Router -> Top-K1 (static shape B x K1 x 2 x D)
            r1 = self._score_router(self.loop1_router, streams)  # (B, T) FP32
            top1_vals, top1_raw_idx = torch.topk(r1, k=k1, dim=1, largest=True, sorted=False)
            pos_idx1, _ = torch.sort(top1_raw_idx, dim=1)  # strictly ascending (B, K1)
            scores1_sub = torch.gather(r1, 1, pos_idx1)

            # Update causal eval threshold EMA & compute causal calibration BCE (zero GPU sync!)
            first_tau_init = not self._tau_ready_py
            with torch.no_grad():
                target_mask1 = torch.zeros_like(r1)
                target_mask1.scatter_(1, pos_idx1, 1.0)
                cutoff1 = top1_vals.detach().float().amin(dim=-1).mean()
                if first_tau_init:
                    self.tau_loop1.copy_(cutoff1)
                else:
                    self.tau_loop1.mul_(self.tau_ema_decay).add_(cutoff1, alpha=1.0 - self.tau_ema_decay)
                if not torch.compiler.is_compiling():
                    self._last_r1_thresh_acc = ((r1.detach() >= self.tau_loop1) == (target_mask1 > 0.5)).float().mean()

            bce1 = F.binary_cross_entropy_with_logits(r1, target_mask1)

            streams_in1, ids_sub1, eng_sub1 = self._gather_tokens(
                streams, input_ids, engram_indices, pos_idx1
            )
            streams_core1 = self._run_core_loop_routed(
                streams_in1, 1, pos_idx1, cos, sin, ids_sub1, eng_sub1, engram_scales
            )
            # Bounded Raposo et al. MoD gate in (0, 1] (never overshoots 1.0 under BCE calibration!)
            gate1_fp = torch.sigmoid(scores1_sub)
            gate1 = gate1_fp.to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
            streams_out1 = streams_in1 + gate1 * (streams_core1 - streams_in1)

            if not torch.compiler.is_compiling():
                self._last_r1_gate_mean = gate1_fp.detach().mean()
                self._last_r1_gate_std = gate1_fp.detach().std(unbiased=False)
                self._last_r1_bce = bce1.detach()

            # Loop 2 Router -> Hierarchical Nested Top-K2 from Loop-1 survivors (static B x K2 x 2 x D)
            r2 = self._score_router(self.loop2_router, streams_out1)  # (B, K1) FP32
            top2_vals, rel2_raw_idx = torch.topk(r2, k=k2, dim=1, largest=True, sorted=False)
            rel_idx2, _ = torch.sort(rel2_raw_idx, dim=1)  # strictly ascending in [0, K1)
            pos_idx2 = torch.gather(pos_idx1, 1, rel_idx2)  # strictly ascending in [0, T)
            scores2_sub = torch.gather(r2, 1, rel_idx2)

            with torch.no_grad():
                target_mask2 = torch.zeros_like(r2)
                target_mask2.scatter_(1, rel_idx2, 1.0)
                cutoff2 = top2_vals.detach().float().amin(dim=-1).mean()
                if first_tau_init:
                    self.tau_loop2.copy_(cutoff2)
                    self._tau_initialized.fill_(True)
                    self._tau_ready_py = True
                else:
                    self.tau_loop2.mul_(self.tau_ema_decay).add_(cutoff2, alpha=1.0 - self.tau_ema_decay)
                if not torch.compiler.is_compiling():
                    self._last_r2_thresh_acc = ((r2.detach() >= self.tau_loop2) == (target_mask2 > 0.5)).float().mean()

            bce2 = F.binary_cross_entropy_with_logits(r2, target_mask2)

            s2_rel_exp = rel_idx2.unsqueeze(-1).unsqueeze(-1).expand(bsz, k2, 2, self.hidden_size)
            streams_in2 = torch.gather(streams_out1, 1, s2_rel_exp)
            ids_sub2 = torch.gather(ids_sub1, 1, rel_idx2)
            if eng_sub1 is not None:
                e2_rel_exp = rel_idx2.unsqueeze(-1).expand(bsz, k2, eng_sub1.shape[-1])
                eng_sub2: torch.Tensor | None = torch.gather(eng_sub1, 1, e2_rel_exp)
            else:
                eng_sub2 = None

            streams_core2 = self._run_core_loop_routed(
                streams_in2, 2, pos_idx2, cos, sin, ids_sub2, eng_sub2, engram_scales
            )
            gate2_fp = torch.sigmoid(scores2_sub)
            gate2 = gate2_fp.to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
            delta2 = gate2 * (streams_core2 - streams_in2)

            if not torch.compiler.is_compiling():
                self._last_r2_gate_mean = gate2_fp.detach().mean()
                self._last_r2_gate_std = gate2_fp.detach().std(unbiased=False)
                self._last_r2_bce = bce2.detach()

            # Write Loop-1 updated tokens, then add Loop-2 residual refinement (0 double-counting!)
            idx1_exp = pos_idx1.unsqueeze(-1).unsqueeze(-1).expand(bsz, k1, 2, self.hidden_size)
            idx2_exp = pos_idx2.unsqueeze(-1).unsqueeze(-1).expand(bsz, k2, 2, self.hidden_size)
            streams = streams.scatter(1, idx1_exp, streams_out1)
            streams = streams.scatter_add(1, idx2_exp, delta2)

            if self.router_aux_weight > 0.0:
                self._pending_router_aux_loss = 0.5 * (bce1 + bce2)
        else:
            # --- EVAL: 100% Strictly Causal Pointwise Thresholding (r >= tau) ---
            r1 = self._score_router(self.loop1_router, streams)  # (B, T)
            mask1 = r1 >= self.tau_loop1
            if not torch.compiler.is_compiling():
                self._last_eval_k1_frac = mask1.float().mean()
            pos_idx1, valid1, k1_max = self._compact_causal_mask(mask1)

            if k1_max > 0:
                streams_in1, ids_sub1, eng_sub1 = self._gather_tokens(
                    streams, input_ids, engram_indices, pos_idx1
                )
                streams_core1 = self._run_core_loop_routed(
                    streams_in1, 1, pos_idx1, cos, sin, ids_sub1, eng_sub1, engram_scales
                )
                scores1_sub = torch.gather(r1, 1, pos_idx1)
                gate1 = torch.sigmoid(scores1_sub).to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
                valid1_f = valid1.to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
                delta1 = valid1_f * gate1 * (streams_core1 - streams_in1)
                streams_out1 = streams_in1 + delta1

                # Scatter-add Loop-1 delta (padded slots have delta1 == 0.0 -> index 0 untouched!)
                idx1_exp = pos_idx1.unsqueeze(-1).unsqueeze(-1).expand(bsz, k1_max, 2, self.hidden_size)
                streams = streams.scatter_add(1, idx1_exp, delta1)

                # Hierarchical Loop 2: strictly causal pointwise threshold on valid Loop-1 survivors
                r2 = self._score_router(self.loop2_router, streams_out1)  # (B, k1_max)
                mask2_rel = valid1 & (r2 >= self.tau_loop2)
                if not torch.compiler.is_compiling():
                    self._last_eval_k2_frac = mask2_rel.float().sum() / float(max(1, bsz * seq_len))
                rel_idx2, valid2, k2_max = self._compact_causal_mask(mask2_rel)

                if k2_max > 0:
                    pos_idx2 = torch.gather(pos_idx1, 1, rel_idx2)
                    s2_rel_exp = rel_idx2.unsqueeze(-1).unsqueeze(-1).expand(
                        bsz, k2_max, 2, self.hidden_size
                    )
                    streams_in2 = torch.gather(streams_out1, 1, s2_rel_exp)
                    ids_sub2 = torch.gather(ids_sub1, 1, rel_idx2)
                    if eng_sub1 is not None:
                        e2_rel_exp = rel_idx2.unsqueeze(-1).expand(bsz, k2_max, eng_sub1.shape[-1])
                        eng_sub2 = torch.gather(eng_sub1, 1, e2_rel_exp)
                    else:
                        eng_sub2 = None

                    streams_core2 = self._run_core_loop_routed(
                        streams_in2, 2, pos_idx2, cos, sin, ids_sub2, eng_sub2, engram_scales
                    )
                    scores2_sub = torch.gather(r2, 1, rel_idx2)
                    gate2 = torch.sigmoid(scores2_sub).to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
                    valid2_f = valid2.to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
                    delta2 = valid2_f * gate2 * (streams_core2 - streams_in2)

                    idx2_exp = pos_idx2.unsqueeze(-1).unsqueeze(-1).expand(
                        bsz, k2_max, 2, self.hidden_size
                    )
                    streams = streams.scatter_add(1, idx2_exp, delta2)
            else:
                if not torch.compiler.is_compiling():
                    self._last_eval_k2_frac = r1.new_zeros(())

        # 4. Unshared Coda (Edge 1.58-Bit, 100% tokens)
        x_in, h_res, h_post = self.coda_mhc.prepare(streams, step_idx=0)
        delta = self._run_block_delta(
            self.coda, x_in, cos, sin, input_ids, mem_len, engram_indices, attn_mask
        )
        streams = self.coda_mhc.combine(streams, h_res, h_post, delta)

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
        """Incremental MLA cached decode matching causal ``eval()`` MoD routing 1:1 (B=1).

        Automatically shrinks Loop-1 KV cache by ~50% and Loop-2 KV cache by ~75% because
        exited tokens neither run deeper Core blocks nor append to deeper KV caches.
        """
        bsz, step_len, _ = x.shape
        if bsz != 1:
            raise ValueError(f"AdaptiveMoDHyperloopCore.forward_cached expects B=1, got B={bsz}.")
        total_slots = self.effective_layers
        if past_kv is None:
            step_past_kvs: list[Any] = [None] * total_slots
            past_len = 0
        else:
            step_past_kvs = list(past_kv[1])
            past_len = int(past_kv[0].shape[1])
        step_past_convs: list[torch.Tensor | None] = (
            [None] * total_slots if past_engram_conv is None else list(past_engram_conv)
        )

        new_kvs: list[Any] = list(step_past_kvs)
        new_convs: list[torch.Tensor | None] = list(step_past_convs)
        streams = torch.stack([x, x], dim=-2)
        engram_scales = 2.0 * torch.sigmoid(self.loop_engram_logits.float())
        first_eng = self.engram
        full_eng_indices = (
            first_eng.compute_hash_indices(full_input_ids) if first_eng is not None else None
        )
        step_eng_indices = (
            full_eng_indices[:, -step_len:, :] if full_eng_indices is not None else None
        )

        def _engram_cached_with_indices(
            eng: Any,
            h_sub: torch.Tensor,
            idx_sub: torch.Tensor,
            past_conv: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            gated_v = eng._compute_gated_values(h_sub, idx_sub)
            conv_raw = eng.conv_norm(gated_v).transpose(1, 2)
            pad_len = eng.conv_kernel_size - 1
            if past_conv is None:
                conv_in = F.pad(conv_raw, (pad_len, 0))
            elif pad_len > 0:
                conv_in = torch.cat([past_conv.to(conv_raw.dtype), conv_raw], dim=2)
            else:
                conv_in = conv_raw
            new_st = (
                conv_in[:, :, -pad_len:].detach()
                if pad_len > 0
                else conv_in[:, :, :0].detach()
            )
            conv_out = F.silu(eng.conv(conv_in)).transpose(1, 2)
            return gated_v + conv_out, new_st

        def _run_full_slot(
            slot: int,
            block: Any,
            mhc: Any,
            mhc_step: int,
            loop_idx: int | None,
            e_scale: torch.Tensor | None,
        ) -> None:
            nonlocal streams
            x_in, h_res, h_post = mhc.prepare(streams, step_idx=mhc_step)
            x_mod = self._apply_loop_modulation(x_in, loop_idx) if loop_idx is not None else x_in
            attn_out, present_kv = block.attn(
                block.input_norm(x_mod),
                cos,
                sin,
                past_kv=step_past_kvs[slot],
                use_cache=True,
            )
            h = x_mod + attn_out
            new_conv: torch.Tensor | None = None
            if block.engram is not None and step_eng_indices is not None:
                eng_delta, new_conv = _engram_cached_with_indices(
                    block.engram, h, step_eng_indices, step_past_convs[slot]
                )
                if e_scale is not None:
                    eng_delta = eng_delta * e_scale.to(eng_delta.dtype)
                h = h + eng_delta
            mlp_out = block.mlp(block.post_attn_norm(h))
            streams = mhc.combine(streams, h_res, h_post, (h + mlp_out) - x_mod)
            new_kvs[slot] = present_kv
            new_convs[slot] = new_conv

        def _run_routed_cached_loop(
            streams_sub: torch.Tensor,
            loop_idx: int,
            slot_base: int,
            true_pos: torch.Tensor,
            eng_sub: torch.Tensor | None,
        ) -> torch.Tensor:
            cos_b = cos[true_pos].unsqueeze(1)
            sin_b = sin[true_pos].unsqueeze(1)
            cur = streams_sub
            for c_idx in range(self.num_core_blocks):
                slot = slot_base + c_idx
                blk = self.core_blocks[c_idx]
                mhc = self.core_mhcs[c_idx]
                x_in, h_res, h_post = mhc.prepare(cur, step_idx=loop_idx)
                x_mod = self._apply_loop_modulation(x_in, loop_idx)
                attn_out, present_kv = _run_mla_cached_with_per_batch_rope(
                    blk.attn, blk.input_norm(x_mod), cos_b, sin_b, step_past_kvs[slot]
                )
                h = x_mod + attn_out
                new_conv: torch.Tensor | None = None
                if blk.engram is not None and eng_sub is not None:
                    eng_delta, new_conv = _engram_cached_with_indices(
                        blk.engram, h, eng_sub, step_past_convs[slot]
                    )
                    e_scale = engram_scales[loop_idx, c_idx]
                    eng_delta = eng_delta * e_scale.to(eng_delta.dtype)
                    h = h + eng_delta
                mlp_out = blk.mlp(blk.post_attn_norm(h))
                cur = mhc.combine(cur, h_res, h_post, (h + mlp_out) - x_mod)
                new_kvs[slot] = present_kv
                new_convs[slot] = new_conv
            return cur

        # Prelude (slot 0) + Loop 0 (slots 1..K)
        _run_full_slot(0, self.prelude, self.prelude_mhc, 0, None, None)
        for c_idx in range(self.num_core_blocks):
            blk = self.core_blocks[c_idx]
            es = engram_scales[0, c_idx] if blk.engram is not None else None
            _run_full_slot(1 + c_idx, blk, self.core_mhcs[c_idx], 0, 0, es)

        # Loop 1 (causal pointwise r1 >= tau_loop1)
        r1 = self._score_router(self.loop1_router, streams)  # (1, step_len)
        idx1 = (r1[0] >= self.tau_loop1).nonzero(as_tuple=False).squeeze(-1)
        if idx1.numel() > 0:
            idx1_2d = idx1.unsqueeze(0)
            true_pos1 = idx1_2d + past_len
            s_in1 = streams[:, idx1]
            e_sub1 = step_eng_indices[:, idx1] if step_eng_indices is not None else None
            s_core1 = _run_routed_cached_loop(
                s_in1, 1, 1 + self.num_core_blocks, true_pos1, e_sub1
            )
            gate1 = torch.sigmoid(r1[:, idx1]).to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
            delta1 = gate1 * (s_core1 - s_in1)
            s_out1 = s_in1 + delta1
            streams = streams.clone()
            streams[:, idx1] = s_out1

            # Loop 2 (hierarchical causal pointwise r2 >= tau_loop2 on Loop-1 survivors)
            r2 = self._score_router(self.loop2_router, s_out1)  # (1, k1)
            rel2 = (r2[0] >= self.tau_loop2).nonzero(as_tuple=False).squeeze(-1)
            if rel2.numel() > 0:
                idx2 = idx1[rel2]
                true_pos2 = idx2.unsqueeze(0) + past_len
                s_in2 = s_out1[:, rel2]
                e_sub2 = e_sub1[:, rel2] if e_sub1 is not None else None
                s_core2 = _run_routed_cached_loop(
                    s_in2, 2, 1 + 2 * self.num_core_blocks, true_pos2, e_sub2
                )
                gate2 = torch.sigmoid(r2[:, rel2]).to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
                streams[:, idx2] = streams[:, idx2] + gate2 * (s_core2 - s_in2)

        # Coda (last slot)
        coda_slot = 1 + self.num_loops * self.num_core_blocks
        _run_full_slot(coda_slot, self.coda, self.coda_mhc, 0, None, None)

        merge_w = F.softmax(self.stream_merge_logits.float(), dim=-1).to(streams.dtype)
        out = merge_w[0] * streams[:, :, 0, :] + merge_w[1] * streams[:, :, 1, :]
        return out, (new_kvs[0][0], new_kvs), new_convs


def patch_r4d_adaptive_mod_recurrent(
    model: nn.Module,
    cfg: Any = None,
    *,
    cap_loop1: float = 0.50,
    cap_loop2: float = 0.25,
    router_aux_weight: float = 0.01,
) -> dict[str, Any]:
    """Patch ``DummyQwenHybridModel`` with iso-byte ``d2_recurrent_mhc`` + Adaptive MoD halting."""
    base_bytes = compute_packed_inference_bytes(model)["packed_total_bytes"]
    d2_meta = patch_d2_recurrent_mhc(model, cfg)

    layers = getattr(model, "layers", None)
    if layers is None or len(layers) != 1 or not isinstance(layers[0], HyperloopSandwichCore):
        raise RuntimeError("patch_d2_recurrent_mhc did not install HyperloopSandwichCore cleanly.")

    base_core = layers[0]
    rms_eps = float(getattr(getattr(model, "cfg", None), "rms_norm_eps", 1e-6))
    mod_core = AdaptiveMoDHyperloopCore(
        base_core,
        cap_loop1=cap_loop1,
        cap_loop2=cap_loop2,
        router_aux_weight=router_aux_weight,
        rms_norm_eps=rms_eps,
    )
    model.layers = nn.ModuleList([mod_core])  # type: ignore[assignment]
    setattr(model, "_r4d_mod_core", mod_core)

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)

    after_bytes_info = compute_packed_inference_bytes(model)
    after_bytes = after_bytes_info["packed_total_bytes"]
    if after_bytes > base_bytes + 1e-6:
        raise AssertionError(
            f"r4d_adaptive_mod_recurrent violated iso-byte budget: "
            f"{after_bytes:.0f} B > {base_bytes:.0f} B."
        )

    muon_params, adamw_params, _ = partition_muon_parameters(model)
    return {
        "r4d_variant": "r4d_adaptive_mod_recurrent",
        "cap_loop1": float(cap_loop1),
        "cap_loop2": float(cap_loop2),
        "router_aux_weight": float(router_aux_weight),
        "effective_layers_adaptive": round(mod_core.expected_effective_layers, 3),
        "effective_layers_full_d2": float(mod_core.effective_layers),
        "router_extra_bytes": 2 * (mod_core.hidden_size + 1) * 2,
        "packed_total_mb": after_bytes_info["packed_total_mb"],
        "packed_delta_bytes_vs_baseline": float(after_bytes - base_bytes),
        "muon_param_tensors": len(muon_params),
        "adamw_param_tensors": len(adamw_params),
        "d2_core_target_bits": d2_meta.get("core_target_bits"),
    }


def compute_loss_r4d_adaptive_mod(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    del batch, step
    loss = base_out["loss"]
    if "aux_loss" in base_out:
        loss = loss + base_out["aux_loss"]
    mod_core: AdaptiveMoDHyperloopCore | None = getattr(model, "_r4d_mod_core", None)
    if mod_core is not None:
        aux = mod_core.pop_router_aux_loss()
        if aux is not None and mod_core.router_aux_weight > 0.0:
            loss = loss + float(mod_core.router_aux_weight) * aux.to(loss.dtype)
    return loss


def collect_diagnostics_r4d_adaptive_mod(model: nn.Module) -> dict[str, float]:
    diag: dict[str, float] = {}
    diag.update(collect_d2_diagnostics(model))
    diag.update(collect_muon_diagnostics(model))
    diag.update(_optimizer_runtime_diagnostics(model))

    mod_core: AdaptiveMoDHyperloopCore | None = getattr(model, "_r4d_mod_core", None)
    if mod_core is not None:
        diag["mod_cap_loop1"] = float(mod_core.cap_loop1)
        diag["mod_cap_loop2"] = float(mod_core.cap_loop2)
        diag["mod_train_k1_frac"] = round(float(mod_core._last_train_k1_frac), 4)
        diag["mod_train_k2_frac"] = round(float(mod_core._last_train_k2_frac), 4)
        diag["mod_eff_layers_train"] = round(
            1.0
            + float(mod_core.num_core_blocks)
            * (1.0 + mod_core._last_train_k1_frac + mod_core._last_train_k2_frac)
            + 1.0,
            4,
        )
        diag["mod_tau_loop1"] = round(float(mod_core.tau_loop1.detach().float().item()), 5)
        diag["mod_tau_loop2"] = round(float(mod_core.tau_loop2.detach().float().item()), 5)
        if mod_core._last_eval_k1_frac is not None:
            ek1 = float(mod_core._last_eval_k1_frac.item())
            ek2 = (
                float(mod_core._last_eval_k2_frac.item())
                if mod_core._last_eval_k2_frac is not None
                else 0.0
            )
            diag["mod_eval_k1_frac"] = round(ek1, 4)
            diag["mod_eval_k2_frac"] = round(ek2, 4)
            diag["mod_eff_layers_eval"] = round(
                1.0 + float(mod_core.num_core_blocks) * (1.0 + ek1 + ek2) + 1.0, 4
            )
        if mod_core._last_r1_gate_mean is not None:
            diag["mod_r1_gate_mean"] = round(float(mod_core._last_r1_gate_mean.item()), 5)
        if mod_core._last_r1_gate_std is not None:
            diag["mod_r1_gate_std"] = round(float(mod_core._last_r1_gate_std.item()), 5)
        if mod_core._last_r2_gate_mean is not None:
            diag["mod_r2_gate_mean"] = round(float(mod_core._last_r2_gate_mean.item()), 5)
        if mod_core._last_r2_gate_std is not None:
            diag["mod_r2_gate_std"] = round(float(mod_core._last_r2_gate_std.item()), 5)
        if mod_core._last_r1_bce is not None:
            diag["mod_r1_bce_last"] = round(float(mod_core._last_r1_bce.item()), 5)
        if mod_core._last_r2_bce is not None:
            diag["mod_r2_bce_last"] = round(float(mod_core._last_r2_bce.item()), 5)
        if mod_core._last_r1_thresh_acc is not None:
            diag["mod_r1_causal_thresh_acc"] = round(float(mod_core._last_r1_thresh_acc.item()), 5)
        if mod_core._last_r2_thresh_acc is not None:
            diag["mod_r2_causal_thresh_acc"] = round(float(mod_core._last_r2_thresh_acc.item()), 5)

    return diag


# =============================================================================
# PART 2: Secondary Spec — No-MidNorm Scale-Folded + Cyclic 25% Rank-Drop
# =============================================================================


def _ste_ternary_weights_with_scale(w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``_ste_ternary_weights`` returning ``(w_ste, detached_fp32_absmean_scale)`` (0 extra ops)."""
    w_fp32 = w.float()
    scale = w_fp32.abs().mean().clamp(min=eps)
    codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)
    w_quant = (codes * scale).to(w.dtype)
    return w + (w_quant - w).detach(), scale.detach()


def compute_aligned_r_keep(rank: int, rank_drop_prob: float) -> int:
    """Compute TensorCore multiple-of-8 active rank ``r_keep`` targeting ``1 - rank_drop_prob``."""
    if rank < 4 or rank_drop_prob <= 0.0:
        return int(rank)
    target = float(rank) * (1.0 - float(rank_drop_prob))
    if rank >= 24:
        # Round to nearest multiple of 8 strictly < rank; prefer keeping >= 0.67 * rank
        cand_lo = max(8, (int(math.floor(target)) // 8) * 8)
        cand_hi = min(rank - 8 if rank % 8 == 0 else (rank // 8) * 8, cand_lo + 8)
        cand_hi = max(8, cand_hi)
        if cand_hi >= rank:
            cand_hi = cand_lo
        # Pick closer to target (ties break upward for gentler drop on small r=48 -> 40)
        if abs(cand_hi - target) <= abs(target - cand_lo):
            r_keep = cand_hi
        else:
            r_keep = cand_lo
        return max(8, min(rank - 1, int(r_keep)))
    return max(2, min(rank - 1, int(round(target))))


def cyclic_rank_drop_window(
    rank: int,
    r_keep: int,
    step_idx: int,
    phase_offset: int = 0,
) -> tuple[int, int]:
    """Return ``(drop_start, drop_len)`` for exact uniform cyclic coverage over ``Z / rank Z``.

    Group-theoretic guarantee: stepping ``drop_start = ((step_idx + phase) * drop_len) % rank``
    generates a subgroup of order ``rank / gcd(drop_len, rank)`` where EVERY rank channel
    ``0 .. rank-1`` is kept with exact frequency ``r_keep / rank`` (zero edge bias, zero RNG!).
    """
    drop_len = rank - r_keep
    if drop_len <= 0:
        return 0, 0
    drop_start = ((int(step_idx) + int(phase_offset)) * drop_len) % rank
    return drop_start, drop_len


def _slice_cyclic_rank_factors(
    weight_a: torch.Tensor,
    weight_b: torch.Tensor,
    drop_start: int,
    drop_len: int,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Slice active ``(r_keep, in)`` and ``(out, r_keep)`` without ``randperm`` or ``index_add_``.

    Returns ``(wa_sub, wb_sub, is_single_contiguous_slice)``.
    """
    rank = weight_a.shape[0]
    if drop_len <= 0:
        return weight_a, weight_b, True
    drop_end = drop_start + drop_len
    if drop_start == 0:
        return weight_a[drop_len:, :], weight_b[:, drop_len:], True
    if drop_end == rank:
        return weight_a[:drop_start, :], weight_b[:, :drop_start], True
    if drop_end > rank:
        # Wrapped drop covers [drop_start:rank) U [0:drop_end-rank) -> kept region is 1 contiguous slice!
        k0 = drop_end - rank
        k1 = drop_start
        return weight_a[k0:k1, :], weight_b[:, k0:k1], True
    # Interior drop -> 2 contiguous slices concatenated (fast native backward split, zero atomics!)
    wa_sub = torch.cat((weight_a[:drop_start, :], weight_a[drop_end:, :]), dim=0)
    wb_sub = torch.cat((weight_b[:, :drop_start], weight_b[:, drop_end:]), dim=1)
    return wa_sub, wb_sub, False


class SimplifiedLowRankBitLinear(LowRankBitLinear):
    """Drop-in ``LowRankBitLinear`` subclass removing ``mid_norm`` + optional cyclic 25% rank-drop.

    Key algebraic optimization (exact odd-homogeneity folding):
        Because 8-bit absmax quantization satisfies ``Quant_8(c * z) == c * Quant_8(z)`` for every
        real scalar ``c``, replacing ``mid_norm(mid)`` with ``c_fold * mid`` folds ``c_fold``
        directly onto ``w_b`` (25x–57x smaller than ``[M, out]``) with **ZERO activation-scale
        kernels**! At inference, ``c_fold`` folds losslessly into the single FP32 ``scale_b``
        (eliminating ``mid_norm``'s 5,550 params = `-11,100 B` and 160 kernel launches/step on 40M).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        target_bits: float = 0.5,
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
        *,
        rank_drop_prob: float = 0.25,
        phase_offset: int = 0,
        step_state: dict[str, int] | None = None,
    ) -> None:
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
        # Remove mid_norm completely (-r BF16 params, -2 RMSNorm kernels/step!)
        self.mid_norm = None  # type: ignore[assignment]
        # Centered scalar gain delta: eff_gain = 1.0 + mid_gain_delta (high BF16 ULP near 0, WD -> 1.0!)
        self.mid_gain_delta = nn.Parameter(torch.zeros((), dtype=torch.float32))

        self.rank_drop_prob = float(rank_drop_prob)
        self.r_keep = compute_aligned_r_keep(self.rank, self.rank_drop_prob)
        self.phase_offset = int(phase_offset)
        self._step_state: dict[str, int] = step_state if step_state is not None else {"step": 0}
        self._inv_rms_norm_const: float = 1.0 / math.sqrt(
            EXPECTED_TERNARY_NONZERO_FRAC * float(max(1, self.in_features))
        )
        self._single_slice_hits: int = 0
        self._total_drop_steps: int = 0

    @classmethod
    @torch.no_grad()
    def from_lowrank(
        cls,
        src: LowRankBitLinear,
        *,
        rank_drop_prob: float = 0.25,
        phase_offset: int = 0,
        step_state: dict[str, int] | None = None,
    ) -> SimplifiedLowRankBitLinear:
        mod = cls(
            in_features=src.in_features,
            out_features=src.out_features,
            target_bits=src.target_bits,
            bias=(src.bias is not None),
            eps=src.eps,
            rank_align=src.rank_align,
            skip_input_norm=src.skip_input_norm,
            use_int8_mm=(src.use_int8_mm_a or src.use_int8_mm_b),
            fast_ternary_autograd=src.fast_ternary_autograd,
            cache_quantized_weights=src.cache_quantized_weights,
            matmul_backend=src.matmul_backend,
            use_triton_kernels=src.use_triton_kernels,
            cutlass_int8_epilogue_fwd=(src.use_fused_int8_fwd_a or src.use_fused_int8_fwd_b),
            cutlass_int8_backward_dx=(src.use_int8_bwd_dx_a or src.use_int8_bwd_dx_b),
            fp8_backward=(src.use_fp8_bwd_a or src.use_fp8_bwd_b),
            fp8_grad_dtype=src.fp8_grad_dtype,
            fp8_fast_accum=(src.fp8_fast_accum_a or src.fp8_fast_accum_b),
            rank_drop_prob=rank_drop_prob,
            phase_offset=phase_offset,
            step_state=step_state,
        )
        mod.weight_a.data.copy_(src.weight_a.data)
        mod.weight_b.data.copy_(src.weight_b.data)
        if mod.in_norm is not None and src.in_norm is not None:
            mod.in_norm.weight.data.copy_(src.in_norm.weight.data)
        if mod.bias is not None and src.bias is not None:
            mod.bias.data.copy_(src.bias.data)
        return mod

    def set_step(self, step: int) -> None:
        self._step_state["step"] = int(step)

    def _active_factors(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.training and self.r_keep < self.rank:
            step_idx = int(self._step_state.get("step", 0))
            drop_start, drop_len = cyclic_rank_drop_window(
                self.rank, self.r_keep, step_idx, self.phase_offset
            )
            wa_sub, wb_sub, is_single = _slice_cyclic_rank_factors(
                self.weight_a, self.weight_b, drop_start, drop_len
            )
            self._total_drop_steps += 1
            if is_single:
                self._single_slice_hits += 1
            inv_keep = float(self.rank) / float(self.r_keep)
            return wa_sub, wb_sub, inv_keep
        return self.weight_a, self.weight_b, 1.0

    def forward_from_swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Support fused SwiGLU path on 1B Blackwell configs cleanly without ``mid_norm``."""
        x = F.silu(gate) * up
        return self.forward(x)

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_act: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        del prequant_act, prequant_fp8
        eff_in_norm = self.in_norm if self.in_norm is not None else fused_in_norm
        x_norm = x if eff_in_norm is None else eff_in_norm(x)

        wa_active, wb_active, inv_keep = self._active_factors()

        # Stage A: exact baseline 8-bit activation + 1.58-bit ternary STE (returning s_a for free!)
        x_q = _ste_activations_8bit(x_norm, self.eps)
        w_a_q, s_a = _ste_ternary_weights_with_scale(wa_active, self.eps)
        if not torch.is_autocast_enabled() and w_a_q.dtype != x_q.dtype:
            w_a_q = w_a_q.to(x_q.dtype)
        mid = F.linear(x_q, w_a_q)

        # Stage Mid+B: ZERO mid_norm kernel! Exact odd-homogeneity scalar folding directly onto w_b!
        mid_q = _ste_activations_8bit(mid, self.eps)
        w_b_q = _ste_ternary_weights(wb_active, self.eps)

        eff_gain = 1.0 + self.mid_gain_delta.float()
        c_fold = (eff_gain * (self._inv_rms_norm_const * inv_keep)) / s_a
        w_b_eff = w_b_q * c_fold.to(w_b_q.dtype)

        if not torch.is_autocast_enabled() and w_b_eff.dtype != mid_q.dtype:
            w_b_eff = w_b_eff.to(mid_q.dtype)
            bias = self.bias.to(mid_q.dtype) if self.bias is not None else None
        else:
            bias = self.bias

        return F.linear(mid_q, w_b_eff, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, r_keep={self.r_keep}, rank_drop_prob={self.rank_drop_prob}, "
            f"mid_norm=None"
        )


def patch_r4d_no_midnorm(
    model: nn.Module,
    cfg: Any = None,
    *,
    rank_drop_prob: float = 0.25,
    variant_name: str = "r4d_no_midnorm_rankdrop",
) -> dict[str, Any]:
    """Replace all ``LowRankBitLinear`` modules with ``SimplifiedLowRankBitLinear``."""
    del cfg
    base_bytes = compute_packed_inference_bytes(model)["packed_total_bytes"]
    step_state: dict[str, int] = {"step": 0}
    replaced: list[SimplifiedLowRankBitLinear] = []

    def _replace_recursive(parent: nn.Module) -> None:
        for attr_name, child in list(parent.named_children()):
            if isinstance(child, LowRankBitLinear) and not isinstance(
                child, SimplifiedLowRankBitLinear
            ):
                new_mod = SimplifiedLowRankBitLinear.from_lowrank(
                    child,
                    rank_drop_prob=rank_drop_prob,
                    phase_offset=len(replaced),
                    step_state=step_state,
                )
                setattr(parent, attr_name, new_mod)
                replaced.append(new_mod)
            else:
                _replace_recursive(child)

    _replace_recursive(model)
    if not replaced:
        raise RuntimeError("patch_r4d_no_midnorm found 0 LowRankBitLinear layers to simplify.")

    setattr(model, "_r4d_simplified_layers", replaced)
    setattr(model, "_r4d_rank_drop_state", step_state)
    setattr(model, "_r4d_variant_name", variant_name)

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)

    after_info = compute_packed_inference_bytes(model)
    after_bytes = after_info["packed_total_bytes"]
    if after_bytes > base_bytes + 1e-6:
        raise AssertionError(
            f"{variant_name} violated iso-byte budget: {after_bytes:.0f} B > {base_bytes:.0f} B."
        )

    tot_full_flops = sum(m.rank * (m.in_features + m.out_features) for m in replaced)
    tot_keep_flops = sum(m.r_keep * (m.in_features + m.out_features) for m in replaced)
    flop_keep_ratio = float(tot_keep_flops) / float(max(1, tot_full_flops))

    muon_params, adamw_params, _ = partition_muon_parameters(model)
    return {
        "r4d_variant": variant_name,
        "layers_simplified": len(replaced),
        "rank_drop_prob": float(rank_drop_prob),
        "lowrank_flop_reduction_pct": round((1.0 - flop_keep_ratio) * 100.0, 2),
        "packed_total_mb": after_info["packed_total_mb"],
        "packed_delta_bytes_vs_baseline": float(after_bytes - base_bytes),
        "muon_param_tensors": len(muon_params),
        "adamw_param_tensors": len(adamw_params),
    }


def _after_step_advance_rankdrop(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    del batch, base_out
    state: dict[str, int] | None = getattr(model, "_r4d_rank_drop_state", None)
    if state is not None:
        state["step"] = int(step)


def collect_diagnostics_r4d_no_midnorm(model: nn.Module) -> dict[str, float]:
    diag: dict[str, float] = {}
    diag.update(collect_muon_diagnostics(model))
    diag.update(_optimizer_runtime_diagnostics(model))

    layers: list[SimplifiedLowRankBitLinear] = getattr(model, "_r4d_simplified_layers", [])
    if layers:
        gains = [1.0 + float(m.mid_gain_delta.detach().float().item()) for m in layers]
        mean_g = sum(gains) / len(gains)
        var_g = sum((g - mean_g) ** 2 for g in gains) / len(gains)
        tot_full = sum(m.rank * (m.in_features + m.out_features) for m in layers)
        tot_keep = sum(m.r_keep * (m.in_features + m.out_features) for m in layers)
        single_hits = sum(m._single_slice_hits for m in layers)
        drop_steps = sum(m._total_drop_steps for m in layers)

        diag["r4d_layers_simplified"] = float(len(layers))
        diag["r4d_mid_gain_mean"] = round(mean_g, 5)
        diag["r4d_mid_gain_std"] = round(math.sqrt(var_g), 5)
        diag["r4d_mid_gain_min"] = round(min(gains), 5)
        diag["r4d_mid_gain_max"] = round(max(gains), 5)
        diag["r4d_lowrank_flop_keep_ratio"] = round(float(tot_keep) / float(max(1, tot_full)), 5)
        diag["r4d_lowrank_flop_saved_pct"] = round(
            (1.0 - float(tot_keep) / float(max(1, tot_full))) * 100.0, 2
        )
        if drop_steps > 0:
            diag["r4d_single_contiguous_slice_frac"] = round(
                float(single_hits) / float(drop_steps), 4
            )

    return diag


# =============================================================================
# PART 3: Multi-GPU Datasheet Roofline Calibration (#111) — 40M & 1B
# =============================================================================


@dataclass(frozen=True)
class GPUHardwareSpec:
    """Verified official NVIDIA datasheet specs (dense Tensor Core TFLOPS & memory bandwidth)."""

    name: str
    arch: str
    bandwidth_gb_s: float
    bf16_tflops: float
    fp8_or_int8_tflops: float

    @property
    def bf16_ridge_flop_per_byte(self) -> float:
        return (self.bf16_tflops * 1e3) / self.bandwidth_gb_s

    @property
    def lowprec_ridge_flop_per_byte(self) -> float:
        return (self.fp8_or_int8_tflops * 1e3) / self.bandwidth_gb_s


NVIDIA_ROOFLINE_GPUS: tuple[GPUHardwareSpec, ...] = (
    GPUHardwareSpec("RTX 3060 12GB", "sm_86", 360.0, 51.0, 102.0),
    GPUHardwareSpec("L4 24GB", "sm_89", 300.0, 121.0, 242.0),
    GPUHardwareSpec("RTX 5090 32GB", "sm_120", 1792.0, 209.5, 419.0),
    GPUHardwareSpec("A100-SXM4-80G", "sm_80", 2039.0, 312.0, 624.0),
    GPUHardwareSpec("H100-SXM5-80G", "sm_90", 3350.0, 989.0, 1979.0),
    GPUHardwareSpec("H200-SXM-141G", "sm_90", 4800.0, 989.0, 1979.0),
    GPUHardwareSpec("RTX PRO 6000 Blackwell", "sm_120", 1792.0, 504.0, 1008.0),
    GPUHardwareSpec("B200-SXM-192G", "sm_100", 8000.0, 2250.0, 4500.0),
)

# Exact inner LowRankBitLinear (in_features, rank, out_features, count) topologies
_LOWRANK_SHAPES_40M: tuple[tuple[int, int, int, int], ...] = (
    (512, 48, 256, 10),   # w_dq
    (256, 48, 512, 10),   # w_uq
    (512, 29, 128, 10),   # w_dkv
    (128, 31, 896, 10),   # w_ukv
    (512, 72, 512, 10),   # w_o
    (512, 109, 1536, 20), # gate_proj, up_proj
    (1536, 109, 512, 10), # down_proj
)

# Exact 1B v2 inner LowRankBitLinear topology (configs/p4_1b_v2_maxspeed.yaml, 26 inner blocks, rank_align=64)
_LOWRANK_SHAPES_1B: tuple[tuple[int, int, int, int], ...] = (
    (2048, 256, 1280, 26),  # w_dq
    (1280, 384, 2048, 26),  # w_uq
    (2048, 128, 512, 26),   # w_dkv
    (512, 128, 3584, 26),   # w_ukv
    (2048, 384, 2048, 26),  # w_o
    (2048, 576, 6656, 52),  # gate_proj, up_proj
    (6656, 576, 2048, 26),  # down_proj
)


def _analyze_lowrank_profile(
    shapes: tuple[tuple[int, int, int, int], ...],
    tokens_m: int,
    *,
    remove_midnorm: bool,
    rank_drop_prob: float,
    fused_autograd: bool,
) -> dict[str, float]:
    """Compute exact Fwd+Bwd FLOPs, HBM bytes, kernel launches, and Arithmetic Intensity."""
    total_gemm_flops = 0.0
    total_hbm_bytes = 0.0
    total_launches = 0.0
    weighted_gemm_ai_num = 0.0

    for in_f, r_full, out_f, count in shapes:
        r = compute_aligned_r_keep(r_full, rank_drop_prob) if rank_drop_prob > 0.0 else r_full
        # Fwd + Bwd dX + Bwd dW = 3x forward GEMM FLOPs
        flops_a = 6.0 * tokens_m * in_f * r
        flops_b = 6.0 * tokens_m * r * out_f
        layer_flops = flops_a + flops_b

        # Pure GEMM Arithmetic Intensity (BF16 = 2 B/elem)
        ai_a = (2.0 * tokens_m * in_f * r) / (2.0 * (tokens_m * in_f + in_f * r + tokens_m * r))
        ai_b = (2.0 * tokens_m * r * out_f) / (2.0 * (tokens_m * r + r * out_f + tokens_m * out_f))
        weighted_gemm_ai_num += count * (flops_a * ai_a + flops_b * ai_b)

        # HBM Traffic (Fwd + Bwd)
        if fused_autograd:
            # 1B Blackwell Paket C fused path: 1-byte int8 saved acts, fused RMSNorm+Quant
            hbm_a = 4.0 * tokens_m * in_f + 4.0 * tokens_m * r + 6.0 * in_f * r
            hbm_b = 4.0 * tokens_m * r + 4.0 * tokens_m * out_f + 6.0 * r * out_f
            hbm_midnorm = 0.0 if remove_midnorm else (4.0 * tokens_m * r + 8.0 * tokens_m)
            launches_layer = 6.0 if remove_midnorm else 8.0
        else:
            # 40M eager PyTorch STE path
            hbm_in = 26.0 * tokens_m * in_f
            hbm_a = 6.0 * tokens_m * in_f + 6.0 * tokens_m * r + 16.0 * in_f * r
            hbm_midnorm = 0.0 if remove_midnorm else (10.0 * tokens_m * r + 8.0 * tokens_m)
            hbm_mid_q = 16.0 * tokens_m * r
            hbm_b = 6.0 * tokens_m * r + 6.0 * tokens_m * out_f + 16.0 * r * out_f
            hbm_fold = (10.0 * r * out_f) if remove_midnorm else 0.0
            hbm_a = hbm_in + hbm_a + hbm_mid_q + hbm_fold
            launches_layer = 44.0 if remove_midnorm else 46.0

        # 2-slice concat overhead occurs on ~50% of steps when rank_drop active
        hbm_cat = 0.5 * (4.0 * (in_f + out_f) * r) if (rank_drop_prob > 0.0 and r < r_full) else 0.0
        launch_cat = 2.0 if (rank_drop_prob > 0.0 and r < r_full) else 0.0

        total_gemm_flops += count * layer_flops
        total_hbm_bytes += count * (hbm_a + hbm_midnorm + hbm_b + hbm_cat)
        total_launches += count * (launches_layer + launch_cat)

    effective_ai = total_gemm_flops / max(1.0, total_hbm_bytes)
    gemm_ai = weighted_gemm_ai_num / max(1.0, total_gemm_flops)
    return {
        "lowrank_gemm_gflops": round(total_gemm_flops / 1e9, 3),
        "lowrank_hbm_gb": round(total_hbm_bytes / 1e9, 4),
        "lowrank_kernel_launches": float(total_launches),
        "lowrank_effective_ai_flop_per_byte": round(effective_ai, 2),
        "lowrank_gemm_ai_flop_per_byte": round(gemm_ai, 2),
    }


def compute_r4d_roofline_report() -> dict[str, Any]:
    """Generate analytical Multi-GPU Datasheet Roofline Calibration (#111) for Track 4D.

    Explicitly separates *analytical calibrated roofline estimates* for BOTH 40M (``BS=8, T=256``)
    and 1B (``BS=32, T=768``) across all 8 NVIDIA GPUs and classifies compute-saving vs
    HBM-bandwidth/launch-saving levers.
    """
    regimes: dict[str, dict[str, Any]] = {}
    for label, shapes, tokens_m, fused in (
        ("40m_bs8_t256_eager", _LOWRANK_SHAPES_40M, 8 * 256, False),
        ("1b_bs32_t768_fused", _LOWRANK_SHAPES_1B, 32 * 768, True),
    ):
        base = _analyze_lowrank_profile(
            shapes, tokens_m, remove_midnorm=False, rank_drop_prob=0.0, fused_autograd=fused
        )
        no_mn = _analyze_lowrank_profile(
            shapes, tokens_m, remove_midnorm=True, rank_drop_prob=0.0, fused_autograd=fused
        )
        rd25 = _analyze_lowrank_profile(
            shapes, tokens_m, remove_midnorm=True, rank_drop_prob=0.25, fused_autograd=fused
        )

        # Adaptive MoD Recurrent Depth vs Full d2 (14 -> 9 eff. layers: Core 12 -> 7 = -41.7% Core!)
        # Note: Prelude (1) + Coda (1) unchanged; Core 3 loops -> 1.0 + 0.5 + 0.25 = 1.75 loops (-41.67%)
        mod_core_scale = 1.75 / 3.0
        mod_total_layer_scale = 9.0 / 14.0

        def _delta(cur: dict[str, float]) -> dict[str, Any]:
            flop_d = (cur["lowrank_gemm_gflops"] / base["lowrank_gemm_gflops"] - 1.0) * 100.0
            hbm_d = (cur["lowrank_hbm_gb"] / base["lowrank_hbm_gb"] - 1.0) * 100.0
            lnch_d = (cur["lowrank_kernel_launches"] / base["lowrank_kernel_launches"] - 1.0) * 100.0
            per_gpu: dict[str, dict[str, Any]] = {}
            for gpu in NVIDIA_ROOFLINE_GPUS:
                bf16_bound = (
                    "compute_bound"
                    if cur["lowrank_gemm_ai_flop_per_byte"] >= gpu.bf16_ridge_flop_per_byte
                    else "bandwidth_bound"
                )
                fp8_bound = (
                    "compute_bound"
                    if cur["lowrank_gemm_ai_flop_per_byte"] >= gpu.lowprec_ridge_flop_per_byte
                    else "bandwidth_bound"
                )
                # Analytical roofline time ratio for LowRank blocks: max(FLOP_t, HBM_t)
                base_bf16_t = max(
                    base["lowrank_gemm_gflops"] / (gpu.bf16_tflops * 1e3),
                    base["lowrank_hbm_gb"] / gpu.bandwidth_gb_s,
                )
                cur_bf16_t = max(
                    cur["lowrank_gemm_gflops"] / (gpu.bf16_tflops * 1e3),
                    cur["lowrank_hbm_gb"] / gpu.bandwidth_gb_s,
                )
                base_fp8_t = max(
                    base["lowrank_gemm_gflops"] / (gpu.fp8_or_int8_tflops * 1e3),
                    base["lowrank_hbm_gb"] / gpu.bandwidth_gb_s,
                )
                cur_fp8_t = max(
                    cur["lowrank_gemm_gflops"] / (gpu.fp8_or_int8_tflops * 1e3),
                    cur["lowrank_hbm_gb"] / gpu.bandwidth_gb_s,
                )
                per_gpu[gpu.name] = {
                    "arch": gpu.arch,
                    "bf16_ridge": round(gpu.bf16_ridge_flop_per_byte, 1),
                    "lowprec_ridge": round(gpu.lowprec_ridge_flop_per_byte, 1),
                    "bf16_regime": bf16_bound,
                    "lowprec_regime": fp8_bound,
                    "lowrank_bf16_speedup_est": round(base_bf16_t / max(1e-12, cur_bf16_t), 3),
                    "lowrank_lowprec_speedup_est": round(base_fp8_t / max(1e-12, cur_fp8_t), 3),
                }
            return {
                **cur,
                "flop_delta_pct": round(flop_d, 2),
                "hbm_delta_pct": round(hbm_d, 2),
                "launch_delta_pct": round(lnch_d, 2),
                "gpu_roofline_estimates": per_gpu,
            }

        regimes[label] = {
            "tokens_per_step": tokens_m,
            "baseline_lowrank": base,
            "r4d_no_midnorm_only": {
                "classification": "memory_bandwidth_and_launch_saving",
                **_delta(no_mn),
            },
            "r4d_no_midnorm_rankdrop": {
                "classification": "dual_compute_and_bandwidth_saving",
                **_delta(rd25),
            },
            "r4d_adaptive_mod_recurrent_vs_d2": {
                "classification": "dual_compute_and_bandwidth_saving_token_level",
                "core_flop_delta_pct": round((mod_core_scale - 1.0) * 100.0, 2),
                "core_hbm_delta_pct": round((mod_core_scale - 1.0) * 100.0, 2),
                "effective_layer_delta_vs_d2_pct": round((mod_total_layer_scale - 1.0) * 100.0, 2),
                "effective_layer_delta_vs_12l_baseline_pct": round((9.0 / 12.0 - 1.0) * 100.0, 2),
                "theoretical_core_speedup_all_gpus": round(1.0 / mod_core_scale, 3),
                "theoretical_body_speedup_vs_d2": round(14.0 / 9.0, 3),
                "theoretical_body_speedup_vs_12l_baseline": round(12.0 / 9.0, 3),
            },
        }

    return {
        "note": (
            "All multi-GPU speedups are clearly labeled analytical datasheet roofline estimates "
            "(separate from measured RTX 3060 hardware wall-clock timing)."
        ),
        "gpus": [
            {
                "name": g.name,
                "arch": g.arch,
                "bandwidth_gb_s": g.bandwidth_gb_s,
                "bf16_tflops": g.bf16_tflops,
                "fp8_or_int8_tflops": g.fp8_or_int8_tflops,
                "bf16_ridge": round(g.bf16_ridge_flop_per_byte, 1),
                "lowprec_ridge": round(g.lowprec_ridge_flop_per_byte, 1),
            }
            for g in NVIDIA_ROOFLINE_GPUS
        ],
        "regimes": regimes,
    }


# =============================================================================
# PART 4: Harness ExperimentSpec Registry
# =============================================================================


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return Round-4 Track 4D experiments (`r4d_adaptive_mod_recurrent`, `r4d_no_midnorm_rankdrop`, control)."""
    return {
        "r4d_adaptive_mod_recurrent": ExperimentSpec(
            name="r4d_adaptive_mod_recurrent",
            track=TRACK_NAME,
            description=(
                "PRIORITY Track 4D: Token-level Adaptive Recurrent Depth (Mixture-of-Depths: "
                "Loop-0 100%, Loop-1 Top-50%, Loop-2 Top-25% -> 9.0 eff. layers vs 14.0 d2 / 12.0 "
                "base, static compile-safe train shapes, strictly causal EMA-threshold eval, "
                "-21.3 KB smaller than base) + fast b2_normuon_int8_sr."
            ),
            patch_model=lambda model, cfg=None: patch_r4d_adaptive_mod_recurrent(
                model, cfg, cap_loop1=0.50, cap_loop2=0.25, router_aux_weight=0.01
            ),
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=compute_loss_r4d_adaptive_mod,
            collect_diagnostics=collect_diagnostics_r4d_adaptive_mod,
            transform_batch=None,
            after_step=None,
            needs_logits=False,
        ),
        "r4d_no_midnorm_rankdrop": ExperimentSpec(
            name="r4d_no_midnorm_rankdrop",
            track=TRACK_NAME,
            description=(
                "Secondary Track 4D: Removes LowRankBitLinear.mid_norm (-10.9 KB net via exact "
                "odd-homogeneity scalar gain folded onto W_b) + zero-RNG Coprime-Cyclic Structured "
                "~25% Bottleneck Rank-Drop (mult-8 TensorCore r_keep, uniform channel exposure) "
                "+ fast b2_normuon_int8_sr."
            ),
            patch_model=lambda model, cfg=None: patch_r4d_no_midnorm(
                model, cfg, rank_drop_prob=0.25, variant_name="r4d_no_midnorm_rankdrop"
            ),
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=None,
            collect_diagnostics=collect_diagnostics_r4d_no_midnorm,
            transform_batch=None,
            after_step=_after_step_advance_rankdrop,
            needs_logits=False,
        ),
        "r4d_no_midnorm_only": ExperimentSpec(
            name="r4d_no_midnorm_only",
            track=TRACK_NAME,
            description=(
                "Track 4D Control: Removes LowRankBitLinear.mid_norm alone (rank_drop_prob=0.0, "
                "-10.9 KB net via scale-folded gain on W_b) + fast b2_normuon_int8_sr."
            ),
            patch_model=lambda model, cfg=None: patch_r4d_no_midnorm(
                model, cfg, rank_drop_prob=0.0, variant_name="r4d_no_midnorm_only"
            ),
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=None,
            collect_diagnostics=collect_diagnostics_r4d_no_midnorm,
            transform_batch=None,
            after_step=None,
            needs_logits=False,
        ),
    }


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "AdaptiveMoDHyperloopCore",
    "EXPERIMENTS",
    "GPUHardwareSpec",
    "NVIDIA_ROOFLINE_GPUS",
    "SimplifiedLowRankBitLinear",
    "collect_diagnostics_r4d_adaptive_mod",
    "collect_diagnostics_r4d_no_midnorm",
    "compute_aligned_r_keep",
    "compute_loss_r4d_adaptive_mod",
    "compute_r4d_roofline_report",
    "cyclic_rank_drop_window",
    "get_experiments",
    "patch_r4d_adaptive_mod_recurrent",
    "patch_r4d_no_midnorm",
]
