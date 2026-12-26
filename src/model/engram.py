"""EngramTable module: Deterministic Multi-Head N-Gram Hashing + Context-Aware Gating.

Inspired by DeepSeek's Engram architecture:
- Maps local token N-grams (e.g., 2-grams, 3-grams) deterministically via multi-head
  polynomial hashing (overflow-safe int64 arithmetic, identical on CPU and CUDA).
- Looks up static/factual memory embeddings from a fused trainable embedding table.
- Injects retrieved memory into selected Transformer layers via RMSNorm-normalized
  dot-product sigmoid gating and a causal depthwise conv refinement.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import RMSNorm

# Mersenne prime (2^31 - 1) keeps (h * mult + tok) strictly < 2^62 in int64 (zero overflow).
_HASH_MOD = 2_147_483_647

# Fixed large odd multipliers & seeds for deterministic cross-platform hashing.
_BASE_PRIMES = (
    1_000_003,
    1_000_033,
    1_000_037,
    1_000_039,
    1_000_081,
    1_000_099,
    1_000_117,
    1_000_121,
    1_000_133,
    1_000_151,
    1_000_159,
    1_000_171,
    1_000_183,
    1_000_187,
    1_000_193,
    1_000_199,
)


class EngramTable(nn.Module):
    """Multi-head N-gram hash lookup memory with context-aware gated residual output."""

    def __init__(
        self,
        hidden_size: int,
        table_size: int = 8192,
        ngram_orders: tuple[int, ...] = (2, 3),
        num_heads: int = 4,
        head_dim: int = 32,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not ngram_orders or any(n < 1 for n in ngram_orders):
            raise ValueError(f"ngram_orders must be non-empty positive ints, got {ngram_orders}")
        if table_size < 16 or num_heads < 1 or head_dim < 1:
            raise ValueError("table_size >= 16, num_heads >= 1, head_dim >= 1 required.")

        self.hidden_size = hidden_size
        self.table_size = table_size
        self.ngram_orders = tuple(ngram_orders)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_tables = len(self.ngram_orders) * self.num_heads
        self.engram_dim = self.num_tables * self.head_dim
        self.conv_kernel_size = conv_kernel_size

        # Single fused embedding table for fast GPU gather: shape (num_tables * table_size, head_dim)
        self.embeddings = nn.Embedding(self.num_tables * self.table_size, self.head_dim)
        nn.init.normal_(self.embeddings.weight, mean=0.0, std=0.02)

        # Register deterministic hash multipliers, seeds, and per-table offsets as buffers
        max_order = max(self.ngram_orders)
        mults = torch.zeros((self.num_tables, max_order), dtype=torch.int64)
        seeds = torch.zeros((self.num_tables,), dtype=torch.int64)
        offsets = torch.arange(self.num_tables, dtype=torch.int64) * self.table_size

        table_idx = 0
        for o_idx, order in enumerate(self.ngram_orders):
            for h_idx in range(self.num_heads):
                for k in range(order):
                    p_idx = (o_idx * 7 + h_idx * 3 + k) % len(_BASE_PRIMES)
                    mults[table_idx, k] = _BASE_PRIMES[p_idx] + 2 * (table_idx * 17 + k * 31)
                seeds[table_idx] = 104_729 * (table_idx + 1) + 7_919 * (o_idx + 1)
                table_idx += 1

        self.register_buffer("hash_mults", mults, persistent=False)
        self.register_buffer("hash_seeds", seeds, persistent=False)
        self.register_buffer("table_offsets", offsets, persistent=False)

        # Context-aware gating projections (FP32 master weights)
        self.key_proj = nn.Linear(self.engram_dim, hidden_size, bias=False)
        self.value_proj = nn.Linear(self.engram_dim, hidden_size, bias=False)
        nn.init.normal_(self.key_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.value_proj.weight, mean=0.0, std=0.02)

        self.query_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.key_norm = RMSNorm(hidden_size, eps=rms_norm_eps)

        # Short causal depthwise conv refinement on gated values
        self.conv_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=conv_kernel_size,
            groups=hidden_size,
            bias=False,
        )
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def compute_hash_indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute deterministic fused table indices of shape (B, T, num_tables)."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")

        bsz, seq_len = input_ids.shape
        tok_i64 = input_ids if input_ids.dtype == torch.int64 else input_ids.to(torch.int64)
        tokens = tok_i64 + 1  # Shift by +1 so token ID 0 differs from left-pad 0

        max_order = max(self.ngram_orders)
        # Left-pad once with zeros so position t sees (t - k) for k = 0..order-1
        padded = F.pad(tokens, (max_order - 1, 0), value=0)

        # Vectorize across all heads per N-gram order (bit-exact with scalar loop, ~4x fewer kernels)
        order_chunks: list[torch.Tensor] = []
        head_start = 0
        for order in self.ngram_orders:
            head_end = head_start + self.num_heads
            h = self.hash_seeds[head_start:head_end].view(1, 1, self.num_heads).expand(
                bsz, seq_len, self.num_heads
            )
            mults_o = self.hash_mults[head_start:head_end, :order]
            for k in range(order):
                tok_k = padded[:, (max_order - 1 - k) : (max_order - 1 - k + seq_len)].unsqueeze(-1)
                h = torch.remainder(h * mults_o[:, k].view(1, 1, self.num_heads) + tok_k, _HASH_MOD)
            offsets_o = self.table_offsets[head_start:head_end].view(1, 1, self.num_heads)
            order_chunks.append(torch.remainder(h, self.table_size) + offsets_o)
            head_start = head_end

        if len(order_chunks) == 1:
            return order_chunks[0]
        return torch.cat(order_chunks, dim=-1)

    def _compute_gated_values(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        emb = self.embeddings(indices).reshape(bsz, seq_len, self.engram_dim)
        if not torch.is_autocast_enabled() and emb.dtype != hidden_states.dtype:
            emb = emb.to(hidden_states.dtype)

        k = self.key_proj(emb)
        v = self.value_proj(emb)

        q_norm = self.query_norm(hidden_states)
        k_norm = self.key_norm(k)

        # Context-aware scalar gate alpha in (0, 1) with FP32 sum reduction (zero FP32 [B,T,D] copies)
        dot = (q_norm * k_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate_fp = torch.sigmoid(dot * (1.0 / math.sqrt(self.hidden_size)))
        gate = gate_fp if gate_fp.dtype == v.dtype else gate_fp.to(v.dtype)
        return gate * v

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        precomputed_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return gated Engram residual update of shape (B, T, hidden_size)."""
        indices = (
            precomputed_indices
            if precomputed_indices is not None
            else self.compute_hash_indices(input_ids)
        )  # (B, T, num_tables)
        gated_v = self._compute_gated_values(hidden_states, indices)

        # Strictly causal left-padded depthwise Conv1d refinement
        conv_in = self.conv_norm(gated_v).transpose(1, 2)  # (B, D, T)
        conv_in = F.pad(conv_in, (self.conv_kernel_size - 1, 0))
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)  # (B, T, D)

        return gated_v + conv_out

    def forward_with_cache(
        self,
        hidden_states: torch.Tensor,
        full_input_ids: torch.Tensor,
        past_conv_state: torch.Tensor | None = None,
        *,
        return_rollback_state: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal cached step matching uncached forward() 1:1 during autoregressive generation.

        Args:
            hidden_states: (B, P, D) on prefill or (B, step_len, D) on decode/speculative verify.
            full_input_ids: All token IDs generated so far (B, L_so_far), used to extract exact N-gram hashes.
            past_conv_state: Previous (B, D, conv_kernel_size - 1) conv input tail, or None on prefill.
            return_rollback_state: When True and step_len >= 2, also returns the exact conv state
                after position 0 (excluding rejected draft token at position 1) for bit-exact
                self-speculative rollback.
        """
        step_len = hidden_states.shape[1]
        max_order = max(self.ngram_orders)
        pad_len = self.conv_kernel_size - 1

        if past_conv_state is None:
            indices = self.compute_hash_indices(full_input_ids)
            gated_v = self._compute_gated_values(hidden_states, indices)
            conv_raw = self.conv_norm(gated_v).transpose(1, 2)  # (B, D, P)
            conv_in = F.pad(conv_raw, (pad_len, 0))
            new_state = (
                conv_in[:, :, -pad_len:].detach()
                if pad_len > 0
                else conv_in[:, :, :0].detach()
            )
            conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
            out = gated_v + conv_out
            if return_rollback_state:
                rb_state = (
                    conv_in[:, :, -(pad_len + 1) : -1].detach()
                    if (pad_len > 0 and step_len >= 2)
                    else new_state
                )
                return out, new_state, rb_state
            return out, new_state

        # Incremental decode step(s): slice minimum tail of full_input_ids needed for exact N-gram hashing
        keep_tokens = step_len + max_order - 1
        if full_input_ids.shape[1] > keep_tokens:
            recent_ids = full_input_ids[:, -keep_tokens:]
        else:
            recent_ids = full_input_ids
        indices = self.compute_hash_indices(recent_ids)[:, -step_len:, :]
        gated_v = self._compute_gated_values(hidden_states, indices)
        conv_raw = self.conv_norm(gated_v).transpose(1, 2)  # (B, D, step_len)
        if pad_len > 0:
            conv_in = torch.cat([past_conv_state.to(conv_raw.dtype), conv_raw], dim=2)
            new_state = conv_in[:, :, -pad_len:].detach()
            rb_state = (
                conv_in[:, :, -(pad_len + 1) : -1].detach()
                if step_len >= 2
                else new_state
            )
        else:
            conv_in = conv_raw
            new_state = conv_raw[:, :, :0].detach()
            rb_state = new_state
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        out = gated_v + conv_out
        if return_rollback_state:
            return out, new_state, rb_state
        return out, new_state
