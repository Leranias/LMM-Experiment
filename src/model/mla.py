"""DeepSeek-V2/V3-style Multi-Head Latent Attention (MLA) with Sub-1-Bit quantization support.

Architecture features:
1. Low-Rank KV Compression: c_kv = RMSNorm(W_dkv(x)) in R^{kv_lora_rank}, up-projected via W_ukv
   to per-head k_nope (qk_nope_head_dim) and v (v_head_dim).
2. Low-Rank Q Compression: c_q = RMSNorm(W_dq(x)) in R^{q_lora_rank}, up-projected via W_uq
   to per-head q_nope (qk_nope_head_dim) and q_rope (qk_rope_head_dim).
3. Decoupled Rotary Position Embedding (RoPE):
   - Shared single-head k_rope = RoPE(W_kr(x)) kept in FP32/BF16 (unquantized) so positional
     frequencies are never distorted by sub-1-bit weight quantization.
   - Per-head q_rope = RoPE(q_rope_raw) concatenated with q_nope/k_nope before SDPA.
4. Native PyTorch F.scaled_dot_product_attention (FlashAttention / Memory-Efficient Attention).
5. Compressed Latent KV-Cache for generate(): caches ONLY (c_kv, k_rope) instead of full K/V
   tensors (~90%+ KV-cache memory reduction).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import RMSNorm, prequantize_shared_act, prequantize_shared_fp8
from .triton_kernels import (
    fused_mla_kv_assemble,
    fused_mla_q_rope_transpose,
    fused_rope_single,
)

# Compressed per-layer cache tuple: (c_kv: [B, L, kv_lora_rank], k_rope: [B, 1, L, qk_rope_head_dim])
MLAKVCache: TypeAlias = tuple[torch.Tensor, torch.Tensor]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_1tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to x of shape (B, H_or_1, T, d_rope) using cos/sin of shape (T, d_rope)."""
    return fused_rope_single(x, cos, sin)


class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-style Multi-Head Latent Attention with quantized large projections & FP/BF16 k_rope."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        kv_lora_rank: int,
        q_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rms_norm_eps: float,
        linear_builder: Callable[..., nn.Module],
        skip_redundant_double_norm: bool = False,
        value_residual_gate: bool = False,
        value_residual_init_bias: float = -4.0,
        value_residual_gate_scale: float = 12.0,
    ) -> None:
        super().__init__()
        if qk_rope_head_dim < 2 or qk_rope_head_dim % 2 != 0:
            raise ValueError(f"qk_rope_head_dim ({qk_rope_head_dim}) must be an even integer >= 2.")
        if num_heads < 1 or kv_lora_rank < 1 or q_lora_rank < 1:
            raise ValueError("num_heads, kv_lora_rank, and q_lora_rank must be >= 1.")
        if qk_nope_head_dim < 1 or v_head_dim < 1:
            raise ValueError("qk_nope_head_dim and v_head_dim must be >= 1.")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.skip_redundant_double_norm = bool(skip_redundant_double_norm)

        def _build_proj(in_f: int, out_f: int, *, skip_in_norm: bool) -> nn.Module:
            if skip_in_norm:
                return linear_builder(in_f, out_f, skip_input_norm=True)
            return linear_builder(in_f, out_f)

        # Low-rank Q compression & up-projection (quantized via model linear factory)
        self.w_dq = _build_proj(
            hidden_size, q_lora_rank, skip_in_norm=self.skip_redundant_double_norm
        )
        self.q_norm = RMSNorm(q_lora_rank, eps=rms_norm_eps)
        self.w_uq = _build_proj(
            q_lora_rank,
            num_heads * self.qk_head_dim,
            skip_in_norm=self.skip_redundant_double_norm,
        )

        # Low-rank KV compression & up-projection (quantized via model linear factory)
        self.w_dkv = _build_proj(
            hidden_size, kv_lora_rank, skip_in_norm=self.skip_redundant_double_norm
        )
        self.kv_norm = RMSNorm(kv_lora_rank, eps=rms_norm_eps)
        self.w_ukv = _build_proj(
            kv_lora_rank,
            num_heads * (qk_nope_head_dim + v_head_dim),
            skip_in_norm=self.skip_redundant_double_norm,
        )

        # Decoupled shared single-head RoPE key projection kept in FP32/BF16 (unquantized)
        # so positional frequencies are never distorted by sub-1-bit quantization.
        self.w_kr = nn.Linear(hidden_size, qk_rope_head_dim, bias=False)
        nn.init.normal_(self.w_kr.weight, mean=0.0, std=0.02)

        # Output projection (quantized via model linear factory; keeps input norm since SDPA precedes it)
        self.w_o = _build_proj(num_heads * v_head_dim, hidden_size, skip_in_norm=False)

        # Optional Spur C2 compressed c_kv value-residual scalar gate (+2 B in BF16, 0 KV-cache bytes)
        self.value_residual_init_bias = float(value_residual_init_bias)
        self.value_residual_gate_scale = float(value_residual_gate_scale)
        if value_residual_gate:
            self.value_res_gate: nn.Parameter | None = nn.Parameter(torch.zeros(()))
        else:
            self.value_res_gate = None

    def kv_cache_elements_per_token(self) -> int:
        """Floats stored per token in MLA compressed cache: kv_lora_rank + qk_rope_head_dim."""
        return self.kv_lora_rank + self.qk_rope_head_dim

    def full_mha_kv_elements_per_token(self) -> int:
        """Floats stored per token in an equivalent uncompressed MHA cache."""
        return self.num_heads * (self.qk_head_dim + self.v_head_dim)

    def kv_cache_reduction_ratio(self) -> float:
        """Fraction of KV-cache memory saved vs. full multi-head K/V caching."""
        return 1.0 - (
            float(self.kv_cache_elements_per_token())
            / float(max(1, self.full_mha_kv_elements_per_token()))
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: MLAKVCache | None = None,
        use_cache: bool = False,
        attn_mask: torch.Tensor | None = None,
        c_kv_0: torch.Tensor | None = None,
        return_c_kv: bool = False,
    ) -> tuple[torch.Tensor, MLAKVCache | None] | tuple[torch.Tensor, MLAKVCache | None, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        past_len = past_kv[0].shape[1] if past_kv is not None else 0

        if past_len == 0 and cos.shape[0] == seq_len:
            cos_step = cos
            sin_step = sin
        else:
            cos_step = cos[past_len : past_len + seq_len]
            sin_step = sin[past_len : past_len + seq_len]

        # 0. Quantize shared normalized input `x` ONCE when w_dq & w_dkv skip input norm
        shared_prequant = (
            prequantize_shared_act(
                x, eps=self.w_dq.eps, use_triton=self.w_dq.use_triton_kernels
            )
            if (
                getattr(self.w_dq, "accepts_prequant_act", False)
                and getattr(self.w_dkv, "accepts_prequant_act", False)
                and self.w_dq.eps == self.w_dkv.eps
                and self.w_dq.use_triton_kernels == self.w_dkv.use_triton_kernels
            )
            else None
        )
        shared_fp8 = (
            prequantize_shared_fp8(x, eps=self.w_dq.eps)
            if (
                shared_prequant is None
                and getattr(self.w_dq, "accepts_prequant_fp8", False)
                and getattr(self.w_dkv, "accepts_prequant_fp8", False)
                and self.w_dq.eps == self.w_dkv.eps
            )
            else None
        )

        # 1. Compressed Query -> fused (B, H, T, d_nope + d_rope)
        if shared_prequant is not None:
            dq_out = self.w_dq(x, prequant_act=shared_prequant)
        elif shared_fp8 is not None:
            dq_out = self.w_dq(x, prequant_fp8=shared_fp8)
        else:
            dq_out = self.w_dq(x)
        if getattr(self.w_uq, "accepts_fused_in_norm", False) and dq_out.is_cuda:
            q_proj_out = self.w_uq(dq_out, fused_in_norm=self.q_norm)
        else:
            c_q = self.q_norm(dq_out)
            q_proj_out = self.w_uq(c_q)
        q_raw = q_proj_out.view(bsz, seq_len, self.num_heads, self.qk_head_dim)
        q = fused_mla_q_rope_transpose(
            q_raw, cos_step, sin_step, self.qk_nope_head_dim, self.qk_rope_head_dim
        )

        # 2. Compressed Latent KV + Decoupled Shared k_rope
        if shared_prequant is not None:
            dkv_out = self.w_dkv(x, prequant_act=shared_prequant)
        elif shared_fp8 is not None:
            dkv_out = self.w_dkv(x, prequant_fp8=shared_fp8)
        else:
            dkv_out = self.w_dkv(x)
        if not torch.is_autocast_enabled() and self.w_kr.weight.dtype != x.dtype:
            k_rope_proj = F.linear(x, self.w_kr.weight.to(x.dtype))
        else:
            k_rope_proj = self.w_kr(x)
        # Single head dim=1 -> unsqueeze(1) gives contiguous (B, 1, T, d_rope) with zero transpose!
        k_rope_raw = k_rope_proj.unsqueeze(1)
        k_rope_new = apply_rope_1tensor(k_rope_raw, cos_step, sin_step)  # (B, 1, T, d_rope)

        # 3. Up-project latent c_kv -> fused contiguous (k, v) (fusing kv_norm when uncached)
        need_explicit_ckv = return_c_kv or (c_kv_0 is not None and self.value_res_gate is not None)
        c_kv_captured: torch.Tensor | None = None
        if past_kv is None and not use_cache:
            k_rope = k_rope_new
            present_kv: MLAKVCache | None = None
            kv_len = seq_len
            if (
                not need_explicit_ckv
                and getattr(self.w_ukv, "accepts_fused_in_norm", False)
                and dkv_out.is_cuda
            ):
                kv_proj_out = self.w_ukv(dkv_out, fused_in_norm=self.kv_norm)
            else:
                c_kv = self.kv_norm(dkv_out)
                if c_kv_0 is not None and self.value_res_gate is not None:
                    alpha = torch.sigmoid(
                        self.value_residual_init_bias
                        + self.value_residual_gate_scale * self.value_res_gate
                    ).to(dtype=c_kv.dtype)
                    c_kv = (1.0 - alpha) * c_kv + alpha * c_kv_0.to(dtype=c_kv.dtype)
                if return_c_kv:
                    c_kv_captured = c_kv
                kv_proj_out = self.w_ukv(c_kv)
        else:
            c_kv_new = self.kv_norm(dkv_out)  # (B, T, kv_lora_rank)
            if c_kv_0 is not None and self.value_res_gate is not None:
                alpha = torch.sigmoid(
                    self.value_residual_init_bias
                    + self.value_residual_gate_scale * self.value_res_gate
                ).to(dtype=c_kv_new.dtype)
                c_kv_new = (1.0 - alpha) * c_kv_new + alpha * c_kv_0.to(dtype=c_kv_new.dtype)
            if return_c_kv:
                c_kv_captured = c_kv_new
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

        # Ensure uniform dtype across (q, k, v) for native FlashAttention / Efficient SDPA
        if k.dtype != q.dtype:
            k = k.to(q.dtype)
        if v.dtype != q.dtype:
            v = v.to(q.dtype)

        # 4. Scaled Dot-Product Attention
        if past_kv is None:
            if attn_mask is not None:
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            else:
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif seq_len == 1:
            # Single new query at position L_kv - 1 attends to all cached positions 0..L_kv - 1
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
        out = self.w_o(attn_out)
        if return_c_kv:
            assert c_kv_captured is not None
            return out, present_kv, c_kv_captured
        return out, present_kv
