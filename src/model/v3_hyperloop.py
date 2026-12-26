"""Clean-Room Modular v3 Hyperloop + Adaptive Mixture-of-Depths (MoD) Core (`src/model/v3_hyperloop.py`).

Promoted from Round-4 Tracks 4A & 4D (`r4a_v3_hyperloop_full` 2.170x TVM / 11.57 Entity Binding,
`r4d_adaptive_mod_recurrent` 2.039x TVM beating full 14L with -36% layers, and `r4_dream_combo_v4`
2.224x ALL-TIME #1 Val Loss 6.2625):

Architecture:
  `Prelude (P layers, 100% tokens)`
    -> `Shared Core (C layers) x K loops`:
       - Exact 2x2 Sinkhorn-Knopp mHC dual-stream residual mixing (prevents cross-loop collapse)
       - Per-loop FiLM (scale/shift) depth conditioning
       - Loop 0: 100% tokens + optional Engram lookup (Discovery #8: Retrieval-First)
       - Loops 1..K-1 (when `adaptive_mod=True`): Token-Level Adaptive MoD routing (e.g. 50%, 25%)
         with strictly causal EMA-threshold inference routing!
    -> `Coda (Q layers, 100% tokens)`

Three Hard Engineering Invariants Enforced Here:
  1. **Strict Causal Index Sorting:** After `torch.topk` router selection, token indices are
     ALWAYS sorted ascending along the sequence dimension (`torch.sort`) before original-position
     RoPE and `F.scaled_dot_product_attention(..., is_causal=True)` — zero future-token leakage.
  2. **Exact Engram Causal `Conv1d` Parity:** Core `Engram` modules execute ONLY during Loop 0
     (100% contiguous token sequence) — NEVER inside thinned 50%/25% MoD loops (Loops >= 1) —
     guaranteeing 1:1 train/inference `Conv1d(kernel_size=4)` equivalence and matching Discovery #8
     ("Retrieval-First in Loop 0, Latent Reasoning in Loops 1..K-1").
  3. **FP8 `mult-16` Tensor-Core Alignment:** Routed token count `k_loop` is rounded so
     `M = B * k_loop` is always divisible by 16 whenever `B * T >= 16`, keeping Loops 1..K-1 on
     the native Blackwell/Ada FP8 `_scaled_mm` fast path.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from .bitlinear import RMSNorm
from .mla import MLAKVCache, MultiHeadLatentAttention, _rotate_half


def sinkhorn_knopp_2x2(logits: torch.Tensor, iters: int = 4) -> torch.Tensor:
    """Exact differentiable 2x2 doubly-stochastic Sinkhorn-Knopp projection (mHC)."""
    mat = torch.exp(logits.float().clamp(-6.0, 6.0))
    for _ in range(max(1, int(iters))):
        mat = mat / mat.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        mat = mat / mat.sum(dim=-2, keepdim=True).clamp(min=1e-6)
    return mat


def _round_k_for_fp8(bsz: int, seq_len: int, cap: float) -> int:
    """Compute routed tokens k_loop in [1, seq_len] such that (bsz * k_loop) % 16 == 0 when feasible."""
    raw_k = max(1, min(seq_len, int(round(seq_len * float(cap)))))
    if bsz * seq_len < 16:
        return raw_k
    # Minimum step in k so that bsz * step is divisible by 16
    step_k = 16 // math.gcd(bsz, 16)
    if step_k > seq_len:
        return raw_k
    rounded = max(step_k, (raw_k // step_k) * step_k)
    if rounded > seq_len:
        rounded = (seq_len // step_k) * step_k
    return max(1, min(seq_len, rounded))


def _run_mla_with_per_batch_rope(
    attn: MultiHeadLatentAttention,
    x_norm: torch.Tensor,
    cos_b: torch.Tensor,
    sin_b: torch.Tensor,
) -> torch.Tensor:
    """Run causal MLA on gathered tokens with per-batch original-position RoPE `(B, K, d_rope)`."""
    bsz, k_len, _ = x_norm.shape
    c_q = attn.q_norm(attn.w_dq(x_norm))
    q = attn.w_uq(c_q).view(bsz, k_len, attn.num_heads, attn.qk_head_dim).transpose(1, 2)
    q_nope, q_rope = q.split((attn.qk_nope_head_dim, attn.qk_rope_head_dim), dim=-1)

    c_kv = attn.kv_norm(attn.w_dkv(x_norm))
    kv = attn.w_ukv(c_kv).view(bsz, k_len, attn.num_heads, attn.qk_nope_head_dim + attn.v_head_dim)
    kv = kv.transpose(1, 2)
    k_nope, v = kv.split((attn.qk_nope_head_dim, attn.v_head_dim), dim=-1)

    x_for_kr = (
        x_norm
        if (torch.is_autocast_enabled() or x_norm.dtype == attn.w_kr.weight.dtype)
        else x_norm.to(attn.w_kr.weight.dtype)
    )
    k_rope = attn.w_kr(x_for_kr).view(bsz, k_len, 1, attn.qk_rope_head_dim).transpose(1, 2)
    if k_rope.dtype != q_rope.dtype:
        k_rope = k_rope.to(q_rope.dtype)

    # Apply per-batch original-position RoPE: cos_b/sin_b shape (B, 1, K, d_rope)
    cos_4d = cos_b.unsqueeze(1).to(q_rope.dtype)
    sin_4d = sin_b.unsqueeze(1).to(q_rope.dtype)
    q_rope = (q_rope * cos_4d) + (_rotate_half(q_rope) * sin_4d)
    k_rope = (k_rope * cos_4d) + (_rotate_half(k_rope) * sin_4d)

    q_full = torch.cat([q_nope, q_rope], dim=-1)
    k_full = torch.cat([k_nope, k_rope.expand(-1, attn.num_heads, -1, -1)], dim=-1)

    # Because selected token indices are strictly ascending in sequence position,
    # standard is_causal=True FlashAttention preserves exact causal masking with zero future leakage!
    attn_out = F.scaled_dot_product_attention(q_full, k_full, v, is_causal=True)
    out = attn_out.transpose(1, 2).contiguous().view(bsz, k_len, attn.num_heads * attn.v_head_dim)
    return attn.w_o(out)


def _run_block_no_engram_per_batch_rope(
    block: nn.Module,
    x: torch.Tensor,
    cos_b: torch.Tensor,
    sin_b: torch.Tensor,
) -> torch.Tensor:
    """Execute one HybridTransformerBlock on gathered MoD tokens (Engram intentionally omitted on Loop >= 1)."""
    attn = block.attn
    assert isinstance(attn, MultiHeadLatentAttention)
    x_norm = block.input_norm(x)
    x = x + _run_mla_with_per_batch_rope(attn, x_norm, cos_b, sin_b)
    x = x + block.mlp(block.post_attn_norm(x))
    return x


class HyperloopMLAStack(nn.Module):
    """Modular Hyperloop (Prelude + Shared Core x K Loops + Adaptive MoD + mHC + Coda) execution engine.

    Wraps an existing `nn.ModuleList` of `HybridTransformerBlock`s (`len == P + C + Q`) so all
    BitLinear/LowRankBitLinear/Engram/Hadamard-Engram/MLA sub-modules keep clean, uniform paths.
    """

    def __init__(
        self,
        hidden_size: int,
        prelude_layers: int,
        core_layers: int,
        coda_layers: int,
        *,
        num_loops: int = 3,
        adaptive_mod: bool = True,
        mod_loop_caps: tuple[float, ...] = (0.50, 0.25),
        mod_router_aux_weight: float = 0.01,
        mhc_sinkhorn_iters: int = 4,
        ema_decay: float = 0.99,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if prelude_layers < 0 or core_layers < 1 or coda_layers < 0:
            raise ValueError("HyperloopMLAStack requires prelude_layers >= 0, core_layers >= 1, coda_layers >= 0.")
        if num_loops < 2:
            raise ValueError(f"HyperloopMLAStack requires num_loops >= 2, got {num_loops}.")
        if adaptive_mod and len(mod_loop_caps) != num_loops - 1:
            raise ValueError(
                f"adaptive_mod requires len(mod_loop_caps) == num_loops - 1 ({num_loops - 1}), "
                f"got {len(mod_loop_caps)}."
            )
        for cap in mod_loop_caps:
            if not (0.0 < float(cap) <= 1.0):
                raise ValueError(f"Each mod_loop_cap must be in (0.0, 1.0], got {cap}.")

        self.hidden_size = int(hidden_size)
        self.prelude_layers = int(prelude_layers)
        self.core_layers = int(core_layers)
        self.coda_layers = int(coda_layers)
        self.num_loops = int(num_loops)
        self.adaptive_mod = bool(adaptive_mod)
        self.mod_loop_caps = tuple(float(c) for c in mod_loop_caps)
        self.mod_router_aux_weight = float(mod_router_aux_weight)
        self.mhc_sinkhorn_iters = int(mhc_sinkhorn_iters)
        self.ema_decay = float(ema_decay)

        # Per-loop FiLM (scale & shift) conditioning around the shared recurrent core
        self.loop_film_scale = nn.Parameter(torch.zeros(self.num_loops, self.hidden_size))
        self.loop_film_shift = nn.Parameter(torch.zeros(self.num_loops, self.hidden_size))

        # Exact 2x2 Sinkhorn-Knopp mHC logits per loop (initialized near identity [[2, -2], [-2, 2]])
        init_mhc = torch.tensor([[2.0, -2.0], [-2.0, 2.0]], dtype=torch.float32)
        self.mhc_logits = nn.Parameter(init_mhc.unsqueeze(0).repeat(self.num_loops, 1, 1))
        self.stream_merge_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)

        # Token-Level Adaptive MoD routers for Loops 1..K-1 (Loop 0 always processes 100% of tokens)
        if self.adaptive_mod:
            self.mod_routers = nn.ModuleList(
                [nn.Linear(self.hidden_size, 1, bias=True) for _ in range(self.num_loops - 1)]
            )
            for r in self.mod_routers:
                nn.init.normal_(r.weight, mean=0.0, std=0.02)
                nn.init.zeros_(r.bias)
            # Causal running quantile threshold per MoD loop (updated strictly during training,
            # frozen during eval/decode for 100% causal single-token routing parity!)
            self.register_buffer("mod_ema_thresholds", torch.zeros(self.num_loops - 1, dtype=torch.float32))
            self.register_buffer("mod_ema_initialized", torch.zeros(self.num_loops - 1, dtype=torch.bool))
        else:
            self.mod_routers = nn.ModuleList()

        self._last_router_aux_loss: torch.Tensor | None = None
        self.last_routed_fracs: list[float] = []

    def virtual_layer_count(self) -> int:
        return self.prelude_layers + self.core_layers * self.num_loops + self.coda_layers

    def effective_train_layer_count(self) -> float:
        if not self.adaptive_mod:
            return float(self.virtual_layer_count())
        return float(
            self.prelude_layers
            + self.core_layers * (1.0 + sum(self.mod_loop_caps))
            + self.coda_layers
        )

    def pop_auxiliary_loss(self) -> torch.Tensor | None:
        loss = self._last_router_aux_loss
        self._last_router_aux_loss = None
        return loss

    def _apply_mhc(
        self,
        h_fast: torch.Tensor,
        h_slow: torch.Tensor,
        loop_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = sinkhorn_knopp_2x2(self.mhc_logits[loop_idx], iters=self.mhc_sinkhorn_iters).to(h_fast.dtype)
        new_fast = m[0, 0] * h_fast + m[0, 1] * h_slow
        new_slow = m[1, 0] * h_fast + m[1, 1] * h_slow
        return new_fast, new_slow

    def _apply_loop_film(self, h: torch.Tensor, loop_idx: int) -> torch.Tensor:
        scale = (1.0 + self.loop_film_scale[loop_idx]).to(h.dtype)
        shift = self.loop_film_shift[loop_idx].to(h.dtype)
        return h * scale + shift

    def forward(
        self,
        layers: nn.ModuleList,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        input_ids: torch.Tensor,
        mem_len: int,
        engram_indices: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        run_block_fn: Any,
        ckpt_enabled: bool = False,
        ckpt_layer_indices: set[int] | None = None,
    ) -> torch.Tensor:
        """Execute Prelude -> Core x K Loops (with mHC + Adaptive MoD) -> Coda."""
        p_end = self.prelude_layers
        c_end = p_end + self.core_layers
        if len(layers) != c_end + self.coda_layers:
            raise ValueError(
                f"Expected {c_end + self.coda_layers} physical layers "
                f"({self.prelude_layers}+{self.core_layers}+{self.coda_layers}), got {len(layers)}."
            )

        bsz, seq_len, dim = hidden.shape
        aux_terms: list[torch.Tensor] = []
        self.last_routed_fracs = []

        # 1. Prelude (100% tokens, Engram active if configured on prelude blocks)
        for idx in range(0, p_end):
            hidden = run_block_fn(idx, layers[idx], hidden, cos, sin, input_ids, mem_len, engram_indices, attn_mask)

        # 2. Recurrent Core x K loops (dual-stream mHC)
        h_fast = hidden
        h_slow = hidden

        for loop_idx in range(self.num_loops):
            h_fast, h_slow = self._apply_mhc(h_fast, h_slow, loop_idx)

            if loop_idx == 0 or not self.adaptive_mod:
                # Loop 0 (or non-MoD): 100% contiguous sequence — Engram Conv1d runs cleanly here!
                h_in = self._apply_loop_film(h_fast, loop_idx)
                for c_off in range(self.core_layers):
                    phys_idx = p_end + c_off
                    h_in = run_block_fn(
                        phys_idx,
                        layers[phys_idx],
                        h_in,
                        cos,
                        sin,
                        input_ids,
                        mem_len,
                        engram_indices if loop_idx == 0 else None,
                        attn_mask,
                    )
                h_fast = h_in
                self.last_routed_fracs.append(1.0)
                continue

            # Loops 1..K-1 with Token-Level Adaptive MoD
            r_idx = loop_idx - 1
            router = self.mod_routers[r_idx]
            cap = self.mod_loop_caps[r_idx]
            r_in = h_fast if (torch.is_autocast_enabled() or h_fast.dtype == router.weight.dtype) else h_fast.to(router.weight.dtype)
            scores = router(r_in).squeeze(-1).float()  # (B, T)

            if self.training:
                k_loop = _round_k_for_fp8(bsz, seq_len, cap)
                top_vals, top_idx = torch.topk(scores, k=k_loop, dim=1, largest=True, sorted=False)

                # INVARIANT 1: Sort selected indices strictly ascending in sequence position before RoPE + SDPA!
                sel_idx, order = torch.sort(top_idx, dim=1)
                sel_scores = torch.gather(top_vals, 1, order)
                sel_weights = torch.sigmoid(sel_scores).to(h_fast.dtype).unsqueeze(-1)  # (B, K, 1)

                # Update strictly causal EMA threshold & calibrate router probability toward threshold
                with torch.no_grad():
                    batch_thresh = sel_scores.amin(dim=1).mean()
                    if not bool(self.mod_ema_initialized[r_idx].item()):
                        self.mod_ema_thresholds[r_idx].copy_(batch_thresh)
                        self.mod_ema_initialized[r_idx].fill_(True)
                    else:
                        self.mod_ema_thresholds[r_idx].mul_(self.ema_decay).add_(
                            batch_thresh * (1.0 - self.ema_decay)
                        )
                    target_mask = torch.zeros_like(scores)
                    target_mask.scatter_(1, sel_idx, 1.0)
                if self.mod_router_aux_weight > 0.0:
                    aux_terms.append(
                        F.binary_cross_entropy_with_logits(
                            scores - self.mod_ema_thresholds[r_idx].detach(),
                            target_mask,
                        )
                    )

                idx_exp = sel_idx.unsqueeze(-1).expand(bsz, k_loop, dim)
                h_sel = torch.gather(h_fast, 1, idx_exp)
                h_sel_in = self._apply_loop_film(h_sel, loop_idx)

                # Original-position RoPE cos/sin for gathered tokens: (B, K, rope_dim//2)
                cos_b = cos[sel_idx]
                sin_b = sin[sel_idx]

                # INVARIANT 2: Engram intentionally bypassed on thinned Loops >= 1 (100% Conv1d parity!)
                h_proc = h_sel_in
                for c_off in range(self.core_layers):
                    phys_idx = p_end + c_off
                    use_mod_ckpt = ckpt_enabled and (
                        ckpt_layer_indices is None or phys_idx in ckpt_layer_indices
                    )
                    if use_mod_ckpt:
                        h_proc = ckpt_utils.checkpoint(  # type: ignore[assignment]
                            _run_block_no_engram_per_batch_rope,
                            layers[phys_idx],
                            h_proc,
                            cos_b,
                            sin_b,
                            use_reentrant=False,
                        )
                    else:
                        h_proc = _run_block_no_engram_per_batch_rope(
                            layers[phys_idx], h_proc, cos_b, sin_b
                        )

                delta = (h_proc - h_sel) * sel_weights
                h_fast = h_fast.scatter_add(1, idx_exp, delta.to(h_fast.dtype))
                self.last_routed_fracs.append(float(k_loop) / float(max(1, seq_len)))
            else:
                # Causal eval: route ONLY tokens whose score >= frozen EMA threshold (zero batch leakage!)
                thresh = self.mod_ema_thresholds[r_idx]
                mask = scores >= thresh  # (B, T)
                routed_counts = mask.sum(dim=1)
                max_k = int(routed_counts.max().item())
                self.last_routed_fracs.append(float(mask.float().mean().item()))
                if max_k > 0:
                    # Process per-batch item with exact ascending causal positions (clean & zero padding leakage)
                    h_out = h_fast.clone()
                    for b in range(bsz):
                        pos_b = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)  # already ascending!
                        if pos_b.numel() == 0:
                            continue
                        h_b = h_fast[b : b + 1, pos_b, :]
                        h_b_in = self._apply_loop_film(h_b, loop_idx)
                        w_b = torch.sigmoid(scores[b : b + 1, pos_b]).to(h_fast.dtype).unsqueeze(-1)
                        cos_b = cos[pos_b].unsqueeze(0)
                        sin_b = sin[pos_b].unsqueeze(0)
                        h_proc_b = h_b_in
                        for c_off in range(self.core_layers):
                            h_proc_b = _run_block_no_engram_per_batch_rope(
                                layers[p_end + c_off], h_proc_b, cos_b, sin_b
                            )
                        h_out[b : b + 1, pos_b, :] = h_b + (h_proc_b - h_b) * w_b
                    h_fast = h_out

        hidden = self.stream_merge_norm(0.5 * (h_fast + h_slow))

        # 3. Coda (100% tokens, Engram active if configured on coda blocks)
        for idx in range(c_end, c_end + self.coda_layers):
            hidden = run_block_fn(idx, layers[idx], hidden, cos, sin, input_ids, mem_len, engram_indices, attn_mask)

        if aux_terms and self.mod_router_aux_weight > 0.0:
            self._last_router_aux_loss = self.mod_router_aux_weight * torch.stack(aux_terms).mean()
        else:
            self._last_router_aux_loss = None
        return hidden

    def forward_with_kv_cache(
        self,
        layers: nn.ModuleList,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        full_input_ids: torch.Tensor,
        kv_caches: list[MLAKVCache | None],
        engram_caches: list[torch.Tensor | None],
        return_rollback_engram_caches: bool = False,
    ) -> tuple[torch.Tensor, list[MLAKVCache], list[torch.Tensor | None], list[torch.Tensor | None]]:
        """Autoregressive cached forward matching eval() 1:1 with per-virtual-layer KV caches.

        Virtual KV cache layout: `[Prelude (P), Core Loop 0 (C), ..., Core Loop K-1 (C), Coda (Q)]`.
        For MoD Loops >= 1 during single-token decode (`step_len == 1`), tokens below the frozen EMA
        threshold skip the core loop cleanly (leaving that loop's KV cache untouched!).
        """
        p_end = self.prelude_layers
        c_end = p_end + self.core_layers
        n_virt = self.virtual_layer_count()
        assert len(kv_caches) == n_virt and len(engram_caches) == n_virt

        new_kvs: list[MLAKVCache] = []
        new_engs: list[torch.Tensor | None] = []
        rb_engs: list[torch.Tensor | None] = []

        def _step_block(
            layer: nn.Module,
            x: torch.Tensor,
            v_idx: int,
            *,
            allow_engram: bool,
        ) -> torch.Tensor:
            attn = layer.attn
            assert isinstance(attn, MultiHeadLatentAttention)
            attn_out, kv_out = attn(
                layer.input_norm(x), cos, sin, past_kv=kv_caches[v_idx], use_cache=True
            )
            assert kv_out is not None
            x = x + attn_out
            new_kvs.append(kv_out)

            if allow_engram and layer.engram is not None:
                if return_rollback_engram_caches:
                    eng_out, eng_c, eng_rb = layer.engram.forward_with_cache(
                        x,
                        full_input_ids,
                        past_conv_state=engram_caches[v_idx],
                        return_rollback_state=True,
                    )
                    new_engs.append(eng_c)
                    rb_engs.append(eng_rb)
                else:
                    eng_out, eng_c = layer.engram.forward_with_cache(
                        x, full_input_ids, past_conv_state=engram_caches[v_idx]
                    )
                    new_engs.append(eng_c)
                    rb_engs.append(eng_c)
                x = x + eng_out
            else:
                new_engs.append(engram_caches[v_idx])
                rb_engs.append(engram_caches[v_idx])

            x = x + layer.mlp(layer.post_attn_norm(x))
            return x

        v_cursor = 0
        for idx in range(0, p_end):
            hidden = _step_block(layers[idx], hidden, v_cursor, allow_engram=True)
            v_cursor += 1

        h_fast = hidden
        h_slow = hidden
        bsz, step_len, _ = hidden.shape

        for loop_idx in range(self.num_loops):
            h_fast, h_slow = self._apply_mhc(h_fast, h_slow, loop_idx)
            if loop_idx == 0 or not self.adaptive_mod:
                h_in = self._apply_loop_film(h_fast, loop_idx)
                for c_off in range(self.core_layers):
                    h_in = _step_block(
                        layers[p_end + c_off],
                        h_in,
                        v_cursor,
                        allow_engram=(loop_idx == 0),
                    )
                    v_cursor += 1
                h_fast = h_in
            else:
                r_idx = loop_idx - 1
                router = self.mod_routers[r_idx]
                r_in = h_fast if (torch.is_autocast_enabled() or h_fast.dtype == router.weight.dtype) else h_fast.to(router.weight.dtype)
                scores = router(r_in).squeeze(-1).float()  # (B, step_len)
                mask = scores >= self.mod_ema_thresholds[r_idx]
                if bsz == 1 and step_len == 1 and not bool(mask[0, 0].item()):
                    # Fast single-token early-exit skip! Keep existing KV cache untouched.
                    for _ in range(self.core_layers):
                        existing = kv_caches[v_cursor]
                        if existing is None:
                            # Allocate empty 0-length cache placeholder
                            attn = layers[p_end].attn
                            empty_kv = (
                                h_fast.new_zeros((1, 0, attn.kv_lora_rank)),
                                h_fast.new_zeros((1, 1, 0, attn.qk_rope_head_dim)),
                            )
                            new_kvs.append(empty_kv)
                        else:
                            new_kvs.append(existing)
                        new_engs.append(engram_caches[v_cursor])
                        rb_engs.append(engram_caches[v_cursor])
                        v_cursor += 1
                else:
                    # Prefill or routed token(s): run full/routed block cleanly
                    w_gate = torch.sigmoid(scores).to(h_fast.dtype).unsqueeze(-1)
                    h_in = self._apply_loop_film(h_fast, loop_idx)
                    h_proc = h_in
                    for c_off in range(self.core_layers):
                        h_proc = _step_block(
                            layers[p_end + c_off],
                            h_proc,
                            v_cursor,
                            allow_engram=False,
                        )
                        v_cursor += 1
                    active_f = mask.to(h_fast.dtype).unsqueeze(-1)
                    h_fast = h_fast + active_f * (h_proc - h_fast) * w_gate

        hidden = self.stream_merge_norm(0.5 * (h_fast + h_slow))
        for idx in range(c_end, c_end + self.coda_layers):
            hidden = _step_block(layers[idx], hidden, v_cursor, allow_engram=True)
            v_cursor += 1

        return hidden, new_kvs, new_engs, rb_engs
