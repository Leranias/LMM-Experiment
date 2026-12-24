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

from .bitlinear import RMSNorm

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
    cos_b = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    sin_b = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    return (x * cos_b) + (_rotate_half(x) * sin_b)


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
    ) -> tuple[torch.Tensor, MLAKVCache | None]:
        bsz, seq_len, _ = x.shape
        past_len = past_kv[0].shape[1] if past_kv is not None else 0

        cos_step = cos[past_len : past_len + seq_len]
        sin_step = sin[past_len : past_len + seq_len]

        # 1. Compressed Query -> (q_nope, q_rope)
        c_q = self.q_norm(self.w_dq(x))
        q_all = (
            self.w_uq(c_q)
            .view(bsz, seq_len, self.num_heads, self.qk_head_dim)
            .transpose(1, 2)
        )
        q_nope, q_rope_raw = torch.split(
            q_all, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        q_rope = apply_rope_1tensor(q_rope_raw, cos_step, sin_step)
        q = torch.cat([q_nope, q_rope], dim=-1)  # (B, H, T, d_nope + d_rope)

        # 2. Compressed Latent KV + Decoupled Shared k_rope
        c_kv_new = self.kv_norm(self.w_dkv(x))  # (B, T, kv_lora_rank)
        if not torch.is_autocast_enabled() and self.w_kr.weight.dtype != x.dtype:
            k_rope_proj = F.linear(x, self.w_kr.weight.to(x.dtype))
        else:
            k_rope_proj = self.w_kr(x)
        k_rope_raw = k_rope_proj.view(bsz, seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        k_rope_new = apply_rope_1tensor(k_rope_raw, cos_step, sin_step)  # (B, 1, T, d_rope)

        if past_kv is not None:
            c_kv = torch.cat([past_kv[0], c_kv_new], dim=1)
            k_rope = torch.cat([past_kv[1], k_rope_new], dim=2)
        else:
            c_kv = c_kv_new
            k_rope = k_rope_new

        present_kv: MLAKVCache | None = (c_kv, k_rope) if use_cache else None

        # 3. Up-project latent c_kv -> per-head k_nope & v
        kv_len = c_kv.shape[1]
        kv_all = (
            self.w_ukv(c_kv)
            .view(bsz, kv_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )
        k_nope, v = torch.split(kv_all, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rope_expanded = k_rope.to(k_nope.dtype).expand(-1, self.num_heads, -1, -1)
        k = torch.cat([k_nope, k_rope_expanded], dim=-1)  # (B, H, L_kv, d_nope + d_rope)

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
        return self.w_o(attn_out), present_kv
