"""Round-4 Option (B): v4 Dream-Combo Empirical A/B (BF16 vs 1-Byte FP8 Master Weights).

Composes ALL verified Round-4 TIER-1 architectural, memory, supervision, and speed winners into
two strictly 1:1 paired 2,500-step experiments (both strictly SMALLER than the 40M baseline
``51.2634 MiB`` packed inference footprint, with ZERO edits to base ``src/model/`` or ``src/training/``):

Shared v4 Dream-Combo Architecture (identical model, losses, seeds, & hyperparameters):
  1. ``DreamAdaptiveMoDHyperloopCore`` (``AdaptiveMoDHyperloopCore`` from ``r4d_rank_simplify.py``):
     - ``d2_recurrent_mhc`` (1 Edge Prelude + 4 × 1.1557-Bit Core × 3 Loops + 1 Edge Coda,
       exact 2x2 Sinkhorn-Knopp mHC, per-loop FiLM modulation, ``-23.3 KB``).
     - Token-Level Adaptive Mixture-of-Depths (``100% / 50% / 25%`` -> ``9.0`` train / ``~9.6``
       eval effective layers, causal EMA-threshold eval, ``+2.0 KB`` routers).
     - Upgraded cleanly for BOTH 4D Hadamard Engram index gathering ``(B, T, num_tables, 2)``
       AND fused sibling ``FusedSharedMLA.w_dq_dkv`` with per-batch original-position RoPE.
  2. ``HadamardInt4STEEngram`` (``r4b_engram_frontier.py``):
     - Replaces all 4 unique Engram tables inside Hyperloop (Core ``[1, 2, 3]`` queried 3x/token
       + Coda) with coprime ``7281 × 7282`` INT4-STE Hadamard tables -> **``1.697B`` virtual slots**
       at ``-320 B`` additional savings!
  3. ``SharedFactorFused`` (``r4d_fwd_bwd_shared.py``):
     - Fuses sibling ``gate_proj + up_proj -> FusedSwiGLUMLP`` AND ``w_dq + w_dkv -> FusedSharedMLA``
       across all 6 unique blocks (Prelude, 4 Core blocks, Coda), cutting quantized linear modules
       ``48 -> 36 (-25%)`` and Muon 2D matrices ``80 -> 60 (-25%)`` with additional iso-byte savings!
  4. ``SparseMTP2Head(keep_frac=0.50)`` (``r4d_fwd_bwd_shared.py``):
     - 50% hard+strided sparse MTP-2 supervision (``lambda=0.25``, ``-50%`` MTP FLOPs/HBM, ``0 B`` inf).
  5. ``e4a_entity_contrastive_nce`` (zero-sync ``lambda=0.025``, ``0`` params, ``0 B`` inf) +
     single-CE verified loss (``slope == 1.0``) + MoD causal calibration aux (``0.01``).

Exact 1:1 Optimizer / Master-Weight A/B Isolation:
  - ``r4_dream_combo_v4_bf16``: Fast super-bucketed & compiled ``NorMuonInt8SR`` (BF16+SR masters,
    ``~5.03 B/p`` linear peak).
  - ``r4_dream_combo_v4_fp8``: Pure-GPU 1-Byte ``FP8 E4M3FN`` master weights (``w_scale=0.125``,
    exact bitwise IEEE-754 SR) + block-256 ``int8`` linear grads + Long-Axis ``NorMuonInt8SR``
    (``~3.06 B/p`` linear peak / ``~2.05 B/p`` steady) — ZERO other differences vs ``bf16``!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments import ExperimentSpec, compute_packed_inference_bytes
from src.experiments.dense_signal import collect_diagnostics_c1_mtp_t2
from src.experiments.hyperloop_routing import (
    HyperloopSandwichCore,
    collect_d2_diagnostics,
    patch_d2_recurrent_mhc,
)
from src.experiments.muon_qat import (
    collect_diagnostics as collect_muon_diagnostics,
    estimate_hybrid_muon_bytes_per_param,
    partition_muon_parameters,
)
from src.experiments.product_engram import (
    compute_baseline_engram_bytes,
    compute_module_engram_bytes,
)
from src.experiments.r4b_engram_frontier import (
    HadamardInt4STEEngram,
    _int4_quant_stats,
)
from src.experiments.r4c_fp8_normuon import (
    DEFAULT_FP8_W_SCALE,
    FP8NorMuonBitLinear,
    FP8NorMuonLowRankBitLinear,
    FP8NorMuonOptimizer,
    build_r4c_fp8_normuon_optimizer,
    collect_r4c_fp8_diagnostics,
)
from src.experiments.r4d_fwd_bwd_shared import (
    DEFAULT_SPARSE_MTP_KEEP_FRAC,
    DEFAULT_SPARSE_MTP_STRIDE,
    FusedSharedLowRankBitLinear,
    FusedSharedMLA,
    FusedSwiGLUMLP,
    _build_fused_linear_pair,
    compute_loss_r4d_sparse_mtp_50pct,
    patch_model_r4d_sparse_mtp_50pct,
)
from src.experiments.r4d_rank_simplify import (
    AdaptiveMoDHyperloopCore,
    _apply_per_batch_rope,
)
from src.experiments.round2_combo import _resolve_seed
from src.experiments.round3_sprint import (
    R3_C1_LAMBDA_MTP,
    R3_E4A_LAMBDA_NCE,
    _StepTimingTracker,
    _build_fast_b2_muon_optimizer,
    _optimizer_runtime_diagnostics,
)
from src.experiments.token_multiplier_wild import (
    _after_step_e4a,
    _collect_e4a_diagnostics,
)
from src.model.engram import EngramTable
from src.model.mla import MultiHeadLatentAttention
from src.model.sub1bit import LowRankBitLinear
from src.model.triton_kernels import fused_mla_kv_assemble

TRACK_NAME = "round4_v4_dream_combo"

# Locked v4 Dream-Combo Hyperparameters (1:1 comparable with r4a_v3_hyperloop_full)
V4_MOD_CAP_LOOP1 = 0.50
V4_MOD_CAP_LOOP2 = 0.25
V4_MOD_ROUTER_AUX_WEIGHT = 0.01
V4_SPARSE_MTP_KEEP_FRAC = DEFAULT_SPARSE_MTP_KEEP_FRAC  # 0.50
V4_SPARSE_MTP_STRIDE = DEFAULT_SPARSE_MTP_STRIDE        # 4
V4_LAMBDA_MTP = R3_C1_LAMBDA_MTP                        # 0.25
V4_LAMBDA_NCE = R3_E4A_LAMBDA_NCE                       # 0.025


# =============================================================================
# 1. DreamAdaptiveMoDHyperloopCore (4D Hadamard Engram + FusedSharedMLA Safe)
# =============================================================================


def _gather_engram_indices_nd(
    eng_idx: torch.Tensor | None,
    sel_idx: torch.Tensor,
) -> torch.Tensor | None:
    """Gather along sequence dim 1 for BOTH 3D ``(B, L, T)`` and 4D ``(B, L, T, 2)`` Engram indices."""
    if eng_idx is None:
        return None
    bsz, k_len = int(sel_idx.shape[0]), int(sel_idx.shape[1])
    if eng_idx.ndim == 3:
        e_idx = sel_idx.unsqueeze(-1).expand(bsz, k_len, eng_idx.shape[2])
        return torch.gather(eng_idx, 1, e_idx)
    if eng_idx.ndim == 4:
        e_idx = (
            sel_idx.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(bsz, k_len, eng_idx.shape[2], eng_idx.shape[3])
        )
        return torch.gather(eng_idx, 1, e_idx)
    raise ValueError(f"Unsupported engram_indices shape: {tuple(eng_idx.shape)}")


def _mla_down_project_any(
    attn: MultiHeadLatentAttention,
    x_norm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run Q/KV latent down-projection for both ``FusedSharedMLA`` and standard MLA (BF16 or FP8)."""
    if isinstance(attn, FusedSharedMLA):
        dq_dkv = attn.w_dq_dkv(x_norm)
        dq_raw, dkv_raw = dq_dkv.split((attn.q_lora_rank, attn.kv_lora_rank), dim=-1)
        return dq_raw.contiguous(), dkv_raw.contiguous()
    return attn.w_dq(x_norm), attn.w_dkv(x_norm)


def _run_mla_with_per_batch_rope_any(
    attn: MultiHeadLatentAttention,
    x_norm: torch.Tensor,
    cos_b: torch.Tensor,
    sin_b: torch.Tensor,
) -> torch.Tensor:
    """Per-batch original-position RoPE MLA supporting ``FusedSharedMLA`` + FP8/BF16 wrappers."""
    bsz, seq_len, _ = x_norm.shape
    dq_out, dkv_out = _mla_down_project_any(attn, x_norm)

    c_q = attn.q_norm(dq_out)
    q_raw = attn.w_uq(c_q).view(bsz, seq_len, attn.num_heads, attn.qk_head_dim).transpose(1, 2)
    q_nope, q_rope_raw = torch.split(q_raw, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    q_rope = _apply_per_batch_rope(q_rope_raw, cos_b, sin_b)
    q = torch.cat([q_nope, q_rope], dim=-1)

    if not torch.is_autocast_enabled() and attn.w_kr.weight.dtype != x_norm.dtype:
        k_rope_proj = F.linear(x_norm, attn.w_kr.weight.to(x_norm.dtype))
    else:
        k_rope_proj = attn.w_kr(x_norm)
    k_rope = _apply_per_batch_rope(k_rope_proj.unsqueeze(1), cos_b, sin_b)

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


def _run_mla_cached_with_per_batch_rope_any(
    attn: MultiHeadLatentAttention,
    x_norm: torch.Tensor,
    cos_b: torch.Tensor,
    sin_b: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Incremental cached MLA with per-batch RoPE supporting ``FusedSharedMLA`` + FP8/BF16."""
    bsz, step_len, _ = x_norm.shape
    dq_out, dkv_out = _mla_down_project_any(attn, x_norm)

    c_q = attn.q_norm(dq_out)
    q_raw = attn.w_uq(c_q).view(bsz, step_len, attn.num_heads, attn.qk_head_dim).transpose(1, 2)
    q_nope, q_rope_raw = torch.split(q_raw, [attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    q_rope = _apply_per_batch_rope(q_rope_raw, cos_b, sin_b)
    q = torch.cat([q_nope, q_rope], dim=-1)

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


class DreamAdaptiveMoDHyperloopCore(AdaptiveMoDHyperloopCore):
    """``AdaptiveMoDHyperloopCore`` generalized for 4D Hadamard Engram indices & ``FusedSharedMLA``.

    Preserves 100% identical parameters, buffers, causal EMA thresholding, and static-shape
    Top-K MoD routing math as ``AdaptiveMoDHyperloopCore`` while seamlessly supporting:
      - 4D ``HadamardInt4STEEngram`` index tensors ``(B, T, num_tables, 2)`` in train, eval, and cache
      - ``FusedSharedMLA`` (``w_dq_dkv``) & ``FusedSwiGLUMLP`` (``gate_proj_fused``) under BF16 & FP8
    """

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
        eng_sub = _gather_engram_indices_nd(engram_indices, pos_idx)
        return streams_sub, ids_sub, eng_sub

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
        x_in_norm = block.input_norm(x_mod)
        if block.is_mla:
            attn_out = _run_mla_with_per_batch_rope_any(block.attn, x_in_norm, cos_b, sin_b)
        else:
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
        streams = torch.stack([x, x], dim=-2)

        # 1. Unshared Prelude (Edge 1.58-Bit, 100% tokens)
        x_in, h_res, h_post = self.prelude_mhc.prepare(streams, step_idx=0)
        delta = self._run_block_delta(
            self.prelude, x_in, cos, sin, input_ids, mem_len, engram_indices, attn_mask
        )
        streams = self.prelude_mhc.combine(streams, h_res, h_post, delta)

        engram_scales = 2.0 * torch.sigmoid(self.loop_engram_logits.float())

        # 2. Loop 0 (4 Core blocks, 100% tokens — Retrieval-First Hadamard-INT4 Engram!)
        streams = self._run_core_loop_full(
            streams, 0, cos, sin, input_ids, mem_len, engram_indices, attn_mask, engram_scales
        )

        # 3. Loops 1 & 2: Hierarchical Adaptive Mixture-of-Depths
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
            k1 = max(1, min(seq_len, int(round(seq_len * self.cap_loop1))))
            k2 = max(1, min(k1, int(round(seq_len * self.cap_loop2))))
            self._last_train_k1_frac = float(k1) / float(seq_len)
            self._last_train_k2_frac = float(k2) / float(seq_len)

            r1 = self._score_router(self.loop1_router, streams)
            top1_vals, top1_raw_idx = torch.topk(r1, k=k1, dim=1, largest=True, sorted=False)
            pos_idx1, _ = torch.sort(top1_raw_idx, dim=1)
            scores1_sub = torch.gather(r1, 1, pos_idx1)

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
                    self._last_r1_thresh_acc = (
                        ((r1.detach() >= self.tau_loop1) == (target_mask1 > 0.5)).float().mean()
                    )

            bce1 = F.binary_cross_entropy_with_logits(r1, target_mask1)

            streams_in1, ids_sub1, eng_sub1 = self._gather_tokens(
                streams, input_ids, engram_indices, pos_idx1
            )
            streams_core1 = self._run_core_loop_routed(
                streams_in1, 1, pos_idx1, cos, sin, ids_sub1, eng_sub1, engram_scales
            )
            gate1_fp = torch.sigmoid(scores1_sub)
            gate1 = gate1_fp.to(streams.dtype).unsqueeze(-1).unsqueeze(-1)
            streams_out1 = streams_in1 + gate1 * (streams_core1 - streams_in1)

            if not torch.compiler.is_compiling():
                self._last_r1_gate_mean = gate1_fp.detach().mean()
                self._last_r1_gate_std = gate1_fp.detach().std(unbiased=False)
                self._last_r1_bce = bce1.detach()

            # Nested Loop 2 over Loop-1 survivors (4D-safe Hadamard Engram gather!)
            r2 = self._score_router(self.loop2_router, streams_out1)
            top2_vals, rel2_raw_idx = torch.topk(r2, k=k2, dim=1, largest=True, sorted=False)
            rel_idx2, _ = torch.sort(rel2_raw_idx, dim=1)
            pos_idx2 = torch.gather(pos_idx1, 1, rel_idx2)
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
                    self._last_r2_thresh_acc = (
                        ((r2.detach() >= self.tau_loop2) == (target_mask2 > 0.5)).float().mean()
                    )

            bce2 = F.binary_cross_entropy_with_logits(r2, target_mask2)

            s2_rel_exp = rel_idx2.unsqueeze(-1).unsqueeze(-1).expand(bsz, k2, 2, self.hidden_size)
            streams_in2 = torch.gather(streams_out1, 1, s2_rel_exp)
            ids_sub2 = torch.gather(ids_sub1, 1, rel_idx2)
            eng_sub2 = _gather_engram_indices_nd(eng_sub1, rel_idx2)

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

            idx1_exp = pos_idx1.unsqueeze(-1).unsqueeze(-1).expand(bsz, k1, 2, self.hidden_size)
            idx2_exp = pos_idx2.unsqueeze(-1).unsqueeze(-1).expand(bsz, k2, 2, self.hidden_size)
            streams = streams.scatter(1, idx1_exp, streams_out1)
            streams = streams.scatter_add(1, idx2_exp, delta2)

            if self.router_aux_weight > 0.0:
                self._pending_router_aux_loss = 0.5 * (bce1 + bce2)
        else:
            # --- EVAL: 100% Strictly Causal Pointwise Thresholding (r >= tau) ---
            r1 = self._score_router(self.loop1_router, streams)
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

                idx1_exp = pos_idx1.unsqueeze(-1).unsqueeze(-1).expand(bsz, k1_max, 2, self.hidden_size)
                streams = streams.scatter_add(1, idx1_exp, delta1)

                r2 = self._score_router(self.loop2_router, streams_out1)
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
                    eng_sub2 = _gather_engram_indices_nd(eng_sub1, rel_idx2)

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
        """Incremental MLA cached decode supporting 4D Hadamard Engram & ``FusedSharedMLA`` (B=1)."""
        bsz, step_len, _ = x.shape
        if bsz != 1:
            raise ValueError(
                f"DreamAdaptiveMoDHyperloopCore.forward_cached expects B=1, got B={bsz}."
            )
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
        # Dimension-agnostic slice: works identically for 3D (B, L, T) & 4D (B, L, T, 2)
        step_eng_indices = (
            full_eng_indices[:, -step_len:] if full_eng_indices is not None else None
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
                attn_out, present_kv = _run_mla_cached_with_per_batch_rope_any(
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

        _run_full_slot(0, self.prelude, self.prelude_mhc, 0, None, None)
        for c_idx in range(self.num_core_blocks):
            blk = self.core_blocks[c_idx]
            es = engram_scales[0, c_idx] if blk.engram is not None else None
            _run_full_slot(1 + c_idx, blk, self.core_mhcs[c_idx], 0, 0, es)

        r1 = self._score_router(self.loop1_router, streams)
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
            s_out1 = s_in1 + gate1 * (s_core1 - s_in1)
            streams = streams.clone()
            streams[:, idx1] = s_out1

            r2 = self._score_router(self.loop2_router, s_out1)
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

        coda_slot = 1 + self.num_loops * self.num_core_blocks
        _run_full_slot(coda_slot, self.coda, self.coda_mhc, 0, None, None)

        merge_w = F.softmax(self.stream_merge_logits.float(), dim=-1).to(streams.dtype)
        out = merge_w[0] * streams[:, :, 0, :] + merge_w[1] * streams[:, :, 1, :]
        return out, (new_kvs[0][0], new_kvs), new_convs


# =============================================================================
# 2. Hyperloop-Aware Compositional Patchers (Zero Param Duplication)
# =============================================================================


def _iter_unique_hyperloop_blocks(core: HyperloopSandwichCore) -> list[tuple[str, nn.Module]]:
    blocks: list[tuple[str, nn.Module]] = [("prelude", core.prelude)]
    for idx, blk in enumerate(core.core_blocks):
        blocks.append((f"core_{idx}", blk))
    blocks.append(("coda", core.coda))
    return blocks


def _upgrade_hyperloop_engrams_to_hadamard_int4(
    core: HyperloopSandwichCore,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Replace all unique ``EngramTable``s inside Hyperloop with ``HadamardInt4STEEngram``."""
    base_total_b = 0
    patched_total_b = 0
    virtual_slots_total = 0
    patched_slots: list[str] = []

    for slot_idx, (label, blk) in enumerate(_iter_unique_hyperloop_blocks(core)):
        orig = getattr(blk, "engram", None)
        if orig is None:
            continue
        if not isinstance(orig, EngramTable):
            raise TypeError(
                f"v4 dream-combo expected baseline EngramTable on {label}, got {type(orig).__name__}."
            )
        base_b = compute_baseline_engram_bytes(orig)
        rep = HadamardInt4STEEngram(orig, seed=seed + slot_idx * 1_009)
        rep_b = compute_module_engram_bytes(rep)
        if rep_b["total_bytes"] > base_b["total_bytes"]:
            raise AssertionError(
                f"Hadamard-INT4 Engram iso-byte violation on {label}: "
                f"{rep_b['total_bytes']} > {base_b['total_bytes']} B."
            )
        blk.engram = rep  # type: ignore[assignment]
        base_total_b += base_b["total_bytes"]
        patched_total_b += rep_b["total_bytes"]
        virtual_slots_total += int(rep.virtual_slot_count())
        patched_slots.append(label)

    if not patched_slots:
        raise RuntimeError("v4 dream-combo found 0 EngramTable modules inside Hyperloop to upgrade.")

    return {
        "patched_engram_slots": patched_slots,
        "baseline_engram_bytes": base_total_b,
        "patched_engram_bytes": patched_total_b,
        "engram_delta_bytes": patched_total_b - base_total_b,
        "virtual_slots_total": virtual_slots_total,
    }


def _fuse_shared_factors_in_hyperloop(core: HyperloopSandwichCore) -> dict[str, Any]:
    """Apply ``FusedSwiGLUMLP`` + ``FusedSharedMLA`` to all 6 unique blocks inside Hyperloop."""
    fused_mlp = 0
    fused_mlp_lr = 0
    fused_mla = 0
    fused_mla_lr = 0
    mlp_ranks: list[int] = []
    mla_ranks: list[int] = []
    base_pair_bytes = 0
    fused_pair_bytes = 0

    for _label, blk in _iter_unique_hyperloop_blocks(core):
        mlp = getattr(blk, "mlp", None)
        if mlp is not None and hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj"):
            fused_gate_up, info = _build_fused_linear_pair(mlp.gate_proj, mlp.up_proj)
            blk.mlp = FusedSwiGLUMLP(  # type: ignore[assignment]
                gate_proj_fused=fused_gate_up,
                down_proj=mlp.down_proj,
                intermediate_size=int(mlp.gate_proj.out_features),
                use_triton_swiglu=bool(getattr(mlp, "use_triton_swiglu", False)),
            )
            fused_mlp += 1
            if info["is_lowrank"]:
                fused_mlp_lr += 1
                mlp_ranks.append(info["fused_rank"])
            base_pair_bytes += info["baseline_bytes"]
            fused_pair_bytes += info["fused_bytes"]

        attn = getattr(blk, "attn", None)
        if isinstance(attn, MultiHeadLatentAttention) and hasattr(attn, "w_dq") and hasattr(
            attn, "w_dkv"
        ):
            fused_dq_dkv, info = _build_fused_linear_pair(attn.w_dq, attn.w_dkv)
            blk.attn = FusedSharedMLA(attn, fused_dq_dkv)  # type: ignore[assignment]
            fused_mla += 1
            if info["is_lowrank"]:
                fused_mla_lr += 1
                mla_ranks.append(info["fused_rank"])
            base_pair_bytes += info["baseline_bytes"]
            fused_pair_bytes += info["fused_bytes"]

    if fused_mlp == 0 and fused_mla == 0:
        raise RuntimeError("v4 dream-combo found no eligible MLP or MLA blocks to fuse.")

    return {
        "fused_mlp_layers": fused_mlp,
        "fused_mlp_lowrank_layers": fused_mlp_lr,
        "fused_mla_layers": fused_mla,
        "fused_mla_lowrank_layers": fused_mla_lr,
        "eliminated_quant_modules": fused_mlp + fused_mla,
        "mlp_ranks": mlp_ranks,
        "mla_ranks": mla_ranks,
        "baseline_pair_bytes": base_pair_bytes,
        "fused_pair_bytes": fused_pair_bytes,
        "fusion_delta_bytes": fused_pair_bytes - base_pair_bytes,
    }


@dataclass
class _V4DreamComboState:
    variant: str
    use_fp8_master: bool
    baseline_packed_stats: dict[str, float]
    patched_packed_stats: dict[str, float]
    fusion_meta: dict[str, Any]
    engram_meta: dict[str, Any]
    d2_core_target_bits: float


def _patch_r4_dream_combo_v4(
    model: nn.Module,
    cfg: Any,
    *,
    variant: str,
    use_fp8_master: bool,
) -> dict[str, Any]:
    """Patch identical v4 Dream-Combo architecture for BOTH BF16 and FP8 A/B variants."""
    base_pb = compute_packed_inference_bytes(model)
    seed = _resolve_seed(cfg, default=42)

    # 1. Spur D2: Iso-Byte Sandwich Recurrent Core + 2x2 Sinkhorn mHC (-23.3 KB)
    d2_meta = patch_d2_recurrent_mhc(model, cfg)
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) != 1 or not isinstance(layers[0], HyperloopSandwichCore):
        raise RuntimeError("patch_d2_recurrent_mhc did not install HyperloopSandwichCore.")
    base_core = layers[0]

    # 2. Spur 4D-MoD: Token-Level Adaptive Recurrent Depth (100% / 50% / 25% = 9.0 train eff. layers)
    rms_eps = float(getattr(getattr(model, "cfg", None), "rms_norm_eps", 1e-6))
    mod_core = DreamAdaptiveMoDHyperloopCore(
        base_core,
        cap_loop1=V4_MOD_CAP_LOOP1,
        cap_loop2=V4_MOD_CAP_LOOP2,
        router_aux_weight=V4_MOD_ROUTER_AUX_WEIGHT,
        rms_norm_eps=rms_eps,
    )
    model.layers = nn.ModuleList([mod_core])  # type: ignore[assignment]
    setattr(model, "_r4d_mod_core", mod_core)

    # 3. Spur 4D-Shared: Fuse sibling gate/up (MLP) + w_dq/w_dkv (MLA) across all 6 unique blocks
    fusion_meta = _fuse_shared_factors_in_hyperloop(mod_core)

    # 4. Spur 4B-Hadamard-INT4: Replace all 4 Engram tables with 7281x7282 INT4-STE Hadamard (1.70B slots)
    engram_meta = _upgrade_hyperloop_engrams_to_hadamard_int4(mod_core, seed=seed)

    # 5. Spur 4D-SparseMTP(50%) + Zero-Sync E4A(0.025) (0 B inference; attaches _r4d_timing_tracker)
    sp_meta = patch_model_r4d_sparse_mtp_50pct(
        model,
        cfg,
        keep_frac=V4_SPARSE_MTP_KEEP_FRAC,
        stride=V4_SPARSE_MTP_STRIDE,
        lambda_mtp=V4_LAMBDA_MTP,
        lambda_nce=V4_LAMBDA_NCE,
    )

    # Replace _r4d_timing_tracker with unified _StepTimingTracker for consistent timing keys
    r4d_tr = getattr(model, "_r4d_timing_tracker", None)
    if r4d_tr is not None and getattr(r4d_tr, "_hook_handle", None) is not None:
        r4d_tr._hook_handle.remove()
        delattr(model, "_r4d_timing_tracker")

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)

    if hasattr(model, "_cached_quant_modules"):
        model._cached_quant_modules = None  # type: ignore[attr-defined]

    # Strict iso-byte enforcement (measured BEFORE FP8 master wrapping -> identical for BF16 & FP8!)
    patched_pb = compute_packed_inference_bytes(model)
    if patched_pb["packed_total_bytes"] > base_pb["packed_total_bytes"]:
        raise AssertionError(
            f"{variant} exceeded baseline iso-byte budget: "
            f"{patched_pb['packed_total_bytes']:.0f} > {base_pb['packed_total_bytes']:.0f} B."
        )
    if patched_pb["packed_engram_bytes"] > base_pb["packed_engram_bytes"]:
        raise AssertionError(
            f"{variant} exceeded baseline Engram iso-byte budget: "
            f"{patched_pb['packed_engram_bytes']:.0f} > {base_pb['packed_engram_bytes']:.0f} B."
        )

    muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
    state = _V4DreamComboState(
        variant=variant,
        use_fp8_master=bool(use_fp8_master),
        baseline_packed_stats=base_pb,
        patched_packed_stats=patched_pb,
        fusion_meta=fusion_meta,
        engram_meta=engram_meta,
        d2_core_target_bits=float(d2_meta.get("core_target_bits", 0.0)),
    )
    setattr(model, "_r4_dream_combo_state", state)

    return {
        "r4_variant": variant,
        "use_fp8_master": bool(use_fp8_master),
        "d2_core_target_bits": state.d2_core_target_bits,
        "mod_eff_layers_train": round(mod_core.expected_effective_layers, 3),
        "fused_mlp_layers": fusion_meta["fused_mlp_layers"],
        "fused_mla_layers": fusion_meta["fused_mla_layers"],
        "eliminated_quant_modules": fusion_meta["eliminated_quant_modules"],
        "fused_mlp_rank": fusion_meta["mlp_ranks"][0] if fusion_meta["mlp_ranks"] else 0,
        "fused_mla_rank": fusion_meta["mla_ranks"][0] if fusion_meta["mla_ranks"] else 0,
        "hadamard_int4_engram_slots": engram_meta["patched_engram_slots"],
        "hadamard_int4_virtual_slots_total": engram_meta["virtual_slots_total"],
        "sparse_mtp_keep_frac": sp_meta["keep_frac"],
        "muon_param_tensors": len(muon_params),
        "adamw_param_tensors": len(adamw_params),
        "lowrank_pairs": len(lowrank_pairs),
        "baseline_packed_total_mb": base_pb["packed_total_mb"],
        "patched_packed_total_mb": patched_pb["packed_total_mb"],
        "iso_byte_delta_bytes": patched_pb["packed_total_bytes"] - base_pb["packed_total_bytes"],
        "training_only_mb": patched_pb["training_only_mb"],
    }


# =============================================================================
# 3. Paired Optimizers (BF16 NorMuon vs 1-Byte FP8 NorMuon) & Combined Loss
# =============================================================================


def _build_v4_bf16_optimizer(model: nn.Module, cfg: Any) -> torch.optim.Optimizer:
    return _build_fast_b2_muon_optimizer(
        model, cfg, fast_muon_step=True, compile_muon_step=True
    )


def _build_v4_fp8_optimizer(model: nn.Module, cfg: Any) -> torch.optim.Optimizer:
    opt = build_r4c_fp8_normuon_optimizer(
        model,
        cfg,
        w_scale=DEFAULT_FP8_W_SCALE,
        compile_muon_step=True,
        sr_seed=None,
    )
    setattr(model, "_r3_optimizer_ref", opt)
    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        tracker.wrap_optimizer_step(opt)
    return opt


def _compute_loss_r4_dream_combo_v4(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Single-CE loss: base_CE (ONCE!) + Sparse-50%-MTP(0.25) + zero-sync E4A(0.025) + MoD BCE(0.01)."""
    # 1. Sparse 50% MTP-2 + zero-sync E4A (e4a consumed BEFORE MTP reuses embed_out_proj; CE once!)
    total = compute_loss_r4d_sparse_mtp_50pct(model, batch, base_out, step)

    # 2. Add MoD causal calibration aux loss during training (always pop so no graph is retained!)
    mod_core: DreamAdaptiveMoDHyperloopCore | None = getattr(model, "_r4d_mod_core", None)
    if mod_core is not None:
        router_aux = mod_core.pop_router_aux_loss()
        if model.training and torch.is_grad_enabled() and router_aux is not None and mod_core.router_aux_weight > 0.0:
            total = total.float() + float(mod_core.router_aux_weight) * router_aux.float()

    return total


def _after_step_r4_dream_combo_v4(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    c1_state = getattr(model, "_dense_signal_c1_state", None)
    if c1_state is not None:
        c1_state.last_norm_hidden = None
    mod_core: DreamAdaptiveMoDHyperloopCore | None = getattr(model, "_r4d_mod_core", None)
    if mod_core is not None:
        mod_core.pop_router_aux_loss()
    _after_step_e4a(model, batch, base_out, step)
    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        tracker.clear_turn()


# =============================================================================
# 4. Unified Combined Diagnostics (BF16 & FP8 Safe, Zero Missing Keys)
# =============================================================================


@torch.no_grad()
def _extract_lowrank_wb_fp32(mod: nn.Module) -> tuple[torch.Tensor, float] | None:
    """Return ``(weight_b_fp32, eps)`` for both BF16 ``LowRankBitLinear`` & ``FP8NorMuonLowRankBitLinear``."""
    if isinstance(mod, LowRankBitLinear):
        return mod.weight_b.detach().float(), float(mod.eps)
    if isinstance(mod, FP8NorMuonLowRankBitLinear):
        return mod.slot_b.dequant_to_fp32_2d(), float(mod.eps)
    return None


@torch.no_grad()
def _compute_shared_subspace_cos(w_b_fp32: torch.Tensor, eps: float, out_a: int, out_b: int) -> float:
    sc = w_b_fp32.abs().mean().clamp(min=eps)
    q_b = torch.clamp(torch.round(w_b_fp32 / sc), -1.0, 1.0)
    e_a = q_b[:out_a, :].norm(dim=0)
    e_b = q_b[out_a : out_a + out_b, :].norm(dim=0)
    denom = (e_a.norm() * e_b.norm()).clamp(min=1e-12)
    return float((e_a * e_b).sum().div(denom).item())


@torch.no_grad()
def _collect_hadamard_int4_hyperloop_diagnostics(core: HyperloopSandwichCore) -> dict[str, float]:
    mods: list[HadamardInt4STEEngram] = [
        blk.engram
        for _, blk in _iter_unique_hyperloop_blocks(core)
        if isinstance(getattr(blk, "engram", None), HadamardInt4STEEngram)
    ]
    if not mods:
        return {}

    virtual_slots_total = 0
    gate_means: list[float] = []
    gate_stds: list[float] = []
    scale_means: list[float] = []
    zero_fracs: list[float] = []
    sat_fracs: list[float] = []
    u_rms_list: list[float] = []
    v_rms_list: list[float] = []
    uv_rms_list: list[float] = []

    for mod in mods:
        virtual_slots_total += int(mod.virtual_slot_count())
        gm = getattr(mod, "_last_gate_mean", None)
        gs = getattr(mod, "_last_gate_std", None)
        if isinstance(gm, torch.Tensor):
            gate_means.append(float(gm.float().item()))
        if isinstance(gs, torch.Tensor):
            gate_stds.append(float(gs.float().item()))

        su, zu, satu = _int4_quant_stats(mod.embeddings_u.weight, eps=mod.quant_eps)
        sv, zv, satv = _int4_quant_stats(mod.embeddings_v.weight, eps=mod.quant_eps)
        scale_means.append(0.5 * (su + sv))
        zero_fracs.append(0.5 * (zu + zv))
        sat_fracs.append(0.5 * (satu + satv))

        u_rms_list.append(float(mod.embeddings_u.weight.detach().float().pow(2).mean().sqrt().item()))
        v_rms_list.append(float(mod.embeddings_v.weight.detach().float().pow(2).mean().sqrt().item()))
        uv = getattr(mod, "_last_uv_rms", None)
        if isinstance(uv, torch.Tensor):
            uv_rms_list.append(float(uv.float().item()))

    n = float(len(mods))
    out: dict[str, float] = {
        "r4b_hadamard_int4_engram_layers": n,
        "engram_virtual_slots_total": float(virtual_slots_total),
        "engram_int4_scale_mean": round(sum(scale_means) / n, 6),
        "engram_int4_zero_frac": round(sum(zero_fracs) / n, 5),
        "engram_int4_sat_frac": round(sum(sat_fracs) / n, 5),
        "int4_sat": round(sum(sat_fracs) / n, 5),
        "engram_hadamard_u_rms": round(sum(u_rms_list) / n, 5),
        "engram_hadamard_v_rms": round(sum(v_rms_list) / n, 5),
    }
    if uv_rms_list:
        out["engram_hadamard_uv_rms"] = round(sum(uv_rms_list) / len(uv_rms_list), 5)
    if gate_means:
        g_mean_avg = round(sum(gate_means) / len(gate_means), 5)
        out["engram_gate_alpha_mean"] = g_mean_avg
        out["gate_alpha"] = g_mean_avg
    if gate_stds:
        out["engram_gate_alpha_std"] = round(sum(gate_stds) / len(gate_stds), 5)
    return out


@torch.no_grad()
def _collect_diagnostics_r4_dream_combo_v4(model: nn.Module) -> dict[str, float]:
    """Collect ALL combined v4 diagnostics (D2 + MoD + Hadamard-INT4 + SharedFactor + SparseMTP + E4A + BF16/FP8)."""
    diag: dict[str, float] = {}
    state: _V4DreamComboState | None = getattr(model, "_r4_dream_combo_state", None)
    mod_core: DreamAdaptiveMoDHyperloopCore | None = getattr(model, "_r4d_mod_core", None)

    # 1. D2 Hyperloop Sinkhorn & Inter-Loop Refinement
    diag.update(collect_d2_diagnostics(model))

    # 2. Adaptive MoD routing & causal threshold telemetry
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
            diag["eval_k1"] = round(ek1, 4)
            diag["eval_k2"] = round(ek2, 4)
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
            a1 = round(float(mod_core._last_r1_thresh_acc.item()), 5)
            diag["mod_r1_causal_thresh_acc"] = a1
            diag["causal_thresh_acc_l1"] = a1
        if mod_core._last_r2_thresh_acc is not None:
            a2 = round(float(mod_core._last_r2_thresh_acc.item()), 5)
            diag["mod_r2_causal_thresh_acc"] = a2
            diag["causal_thresh_acc_l2"] = a2
        if mod_core._last_r1_thresh_acc is not None and mod_core._last_r2_thresh_acc is not None:
            diag["causal_thresh_acc"] = round(
                0.5 * (diag["causal_thresh_acc_l1"] + diag["causal_thresh_acc_l2"]), 5
            )

        # 3. Hadamard-INT4 Engram diagnostics
        diag.update(_collect_hadamard_int4_hyperloop_diagnostics(mod_core))

    # 4. Shared-Factor fusion & subspace cosine overlap (works on BOTH BF16 & FP8 wrapped modules!)
    mlp_cos: list[float] = []
    mla_cos: list[float] = []
    for mod in model.modules():
        if isinstance(mod, FusedSwiGLUMLP):
            res = _extract_lowrank_wb_fp32(mod.gate_proj_fused)
            if res is not None:
                wb, eps = res
                mlp_cos.append(
                    _compute_shared_subspace_cos(wb, eps, mod.intermediate_size, mod.intermediate_size)
                )
        elif isinstance(mod, FusedSharedMLA):
            res = _extract_lowrank_wb_fp32(mod.w_dq_dkv)
            if res is not None:
                wb, eps = res
                mla_cos.append(
                    _compute_shared_subspace_cos(wb, eps, mod.q_lora_rank, mod.kv_lora_rank)
                )
    if mlp_cos:
        diag["r4d_mlp_gate_up_subspace_cos"] = round(sum(mlp_cos) / len(mlp_cos), 4)
    if mla_cos:
        diag["r4d_mla_q_kv_subspace_cos"] = round(sum(mla_cos) / len(mla_cos), 4)

    if state is not None:
        fm = state.fusion_meta
        diag["r4d_fused_mlp_layers"] = float(fm["fused_mlp_layers"])
        diag["r4d_fused_mla_layers"] = float(fm["fused_mla_layers"])
        diag["r4d_eliminated_quant_modules"] = float(fm["eliminated_quant_modules"])
        if fm["mlp_ranks"]:
            diag["r4d_fused_mlp_rank"] = float(sum(fm["mlp_ranks"]) / len(fm["mlp_ranks"]))
        if fm["mla_ranks"]:
            diag["r4d_fused_mla_rank"] = float(sum(fm["mla_ranks"]) / len(fm["mla_ranks"]))

    # 5. Sparse 50% MTP-2 & Zero-Sync E4A diagnostics
    sp_state = getattr(model, "_r4d_sparse_mtp_state", None)
    if sp_state is not None:
        diag["r4d_mtp_keep_frac_target"] = float(sp_state.keep_frac)
        diag["r4d_mtp_selected_frac"] = round(sp_state.selected_frac_last, 4)
        diag["r4d_mtp_flop_savings_pct"] = round((1.0 - sp_state.selected_frac_last) * 100.0, 2)
        diag["r4d_mtp_rarity_enrichment"] = round(sp_state.rarity_enrichment_last, 4)
        diag["r4d_mtp_surprise_enrichment"] = round(sp_state.surprise_enrichment_last, 4)
        diag["r4d_mtp_valid_selected_frac"] = round(sp_state.valid_selected_frac_last, 4)
    diag.update(collect_diagnostics_c1_mtp_t2(model))
    diag.update(_collect_e4a_diagnostics(model))

    # 6. Spectral Rank & Static Memory (BF16 vs 1-Byte FP8 Master Weights)
    fp8_opt: FP8NorMuonOptimizer | None = getattr(model, "_r4c_fp8_normuon_opt", None)
    if fp8_opt is not None:
        fp8_diag = collect_r4c_fp8_diagnostics(model)
        diag.update(fp8_diag)
        diag["fp8_sat_frac"] = round(fp8_diag.get("r4c_fp8_sat_frac", 0.0), 6)
        diag["fp8_subnormal_frac"] = round(fp8_diag.get("r4c_fp8_subnormal_frac", 0.0), 6)
        diag["linear_bytes_per_param_peak"] = round(
            fp8_diag.get("r4c_linear_static_bpp_peak", 0.0), 4
        )
        diag["linear_bytes_per_param_steady"] = round(
            fp8_diag.get("r4c_linear_static_bpp_steady", 0.0), 4
        )
        diag["full_model_bytes_per_param_peak"] = round(
            fp8_diag.get("r4c_full_model_static_bpp_peak", 0.0), 4
        )
    else:
        diag.update(collect_muon_diagnostics(model))
        mem = estimate_hybrid_muon_bytes_per_param(
            model, momentum_dtype="int8", normuon=True, adamw_state_dtype="int8"
        )
        diag["linear_bytes_per_param_peak"] = round(float(mem["muon_bytes_per_param"]), 4)
        diag["linear_bytes_per_param_steady"] = round(float(mem["muon_bytes_per_param"]) - 2.0, 4)
        diag["full_model_bytes_per_param_peak"] = round(float(mem["overall_bytes_per_param"]), 4)

    # 7. Zero-Stall CUDA-Event Timing & Runtime Summary
    diag.update(_optimizer_runtime_diagnostics(model))

    # 8. Canonical Packed-MB Accounting (uses pre-FP8 snapshot so BF16 & FP8 stay 100% consistent)
    if state is not None:
        pb = state.patched_packed_stats
        base_pb = state.baseline_packed_stats
        diag["packed_total_mb"] = pb["packed_total_mb"]
        diag["packed_linear_mb"] = pb["packed_linear_mb"]
        diag["packed_engram_mb"] = pb["packed_engram_mb"]
        diag["packed_engram_table_mb"] = pb["packed_engram_table_mb"]
        diag["packed_other_mb"] = pb["packed_other_mb"]
        diag["training_only_mb"] = pb["training_only_mb"]
        diag["baseline_packed_total_mb"] = base_pb["packed_total_mb"]
        diag["iso_byte_delta_kb"] = round(
            (pb["packed_total_bytes"] - base_pb["packed_total_bytes"]) / 1024.0, 4
        )

    return diag


# =============================================================================
# 5. Experiment Registry (1:1 Paired BF16 vs FP8 A/B)
# =============================================================================


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the paired Round-4 v4 Dream-Combo A/B experiments (BF16 vs 1-Byte FP8)."""
    specs = [
        ExperimentSpec(
            name="r4_dream_combo_v4_bf16",
            track=TRACK_NAME,
            description=(
                "v4 Dream-Combo (BF16+SR Masters): AdaptiveMoDHyperloopCore (9.0 train eff. layers) + "
                "HadamardInt4STEEngram (1.70B virtual slots) + SharedFactorFused (MLP+MLA) + "
                "SparseMTP2(50%) + zero-sync E4A(0.025) + fast compiled NorMuonInt8SR."
            ),
            patch_model=lambda model, cfg: _patch_r4_dream_combo_v4(
                model, cfg, variant="r4_dream_combo_v4_bf16", use_fp8_master=False
            ),
            build_optimizer=_build_v4_bf16_optimizer,
            compute_loss=_compute_loss_r4_dream_combo_v4,
            collect_diagnostics=_collect_diagnostics_r4_dream_combo_v4,
            transform_batch=None,
            after_step=_after_step_r4_dream_combo_v4,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="r4_dream_combo_v4_fp8",
            track=TRACK_NAME,
            description=(
                "v4 Dream-Combo (1-Byte FP8 E4M3FN Masters A/B): EXACT same architecture/losses as "
                "r4_dream_combo_v4_bf16, swapping ONLY linear masters to 1-Byte FP8 E4M3FN + "
                "w_scale=0.125 + bitwise IEEE-754 SR + block-256 int8 grads + NorMuonInt8SR."
            ),
            patch_model=lambda model, cfg: _patch_r4_dream_combo_v4(
                model, cfg, variant="r4_dream_combo_v4_fp8", use_fp8_master=True
            ),
            build_optimizer=_build_v4_fp8_optimizer,
            compute_loss=_compute_loss_r4_dream_combo_v4,
            collect_diagnostics=_collect_diagnostics_r4_dream_combo_v4,
            transform_batch=None,
            after_step=_after_step_r4_dream_combo_v4,
            needs_logits=False,
        ),
    ]
    return {s.name: s for s in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "DreamAdaptiveMoDHyperloopCore",
    "EXPERIMENTS",
    "get_experiments",
]
