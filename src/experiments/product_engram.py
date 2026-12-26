"""Spur A: Iso-Byte High-Density Engram Ablations for Knowledge-Density Research Lab.

Implements three strictly isolated, exact iso-byte (`packed_engram_bytes <= baseline`)
architectural replacements for `EngramTable`, maximizing factual capacity and paraphrase
recall without increasing packed inference memory:

1. `a1_engram_hadamard` (`HadamardProductEngram`):
   - Splits each monolithic `[T, d]` table into two coprime factor tables `U [T_u, d]` and
     `V [T_v, d]` with `T_u + T_v == T` and `gcd(T_u, T_v) == 1` (exact same bytes!).
   - Uses two independent full-avalanche deterministic int64 hashes `(h1, h2)` so changing
     any N-gram token decorrelates `h1` and `h2` across power-of-two table sizes, unlocking
     `T_u * T_v` (~4.19M per table / ~33.55M per layer) unique virtual fact slots.
   - Variance- & gradient-matched Hadamard composition `scale * (U[h1] * V[h2])` with
     `sigma = 0.05`, `scale = 8.0` -> exact step-0 `std = 0.02` matching baseline while
     preserving healthy AdamW update velocity without quadratic blow-up.

2. `a2_engram_int4_ste` (`Int4STEEngramTable`):
   - Keeps the standard N-gram lookup structure, but quantizes gathered rows via per-row
     symmetric INT4 Straight-Through Estimator (`[-7, +7]` + 2-byte BF16 per-row scale)
     so packed storage drops from `2 * d` bytes/row to `ceil(d / 2) + 2` bytes/row
     (64 B -> 18 B for `d=32`).
   - Reinvests the 3.55x byte savings directly into `expanded_table_size` (`14,563` vs
     `4,096` rows per table for `d=32`), keeping total packed bytes strictly `<= baseline`.
   - Master weights stay in `master_dtype` (BF16) so `BF16MasterAdamW` + SR updates cleanly.

3. `a3_engram_latent_key` (`HybridLatentKeyEngram`):
   - Splits Engram heads 50/50: half remain sharp literal N-gram heads, and half become a
     strictly causal Differentiable Latent-Key Product Memory (Lample et al. PKM style)
     operating pointwise on hidden states `x` via unit-RMS QK-Norm sub-queries `(q1, q2)`,
     shared Product-Key codebooks `(K1, K2)` of size `M`, sparse exact Top-K softmax over
     the `M^2` Cartesian grid, and a shared latent value table `[M^2, d]`.
   - Exact integer quadratic budget solver guarantees `packed_engram_bytes <= baseline`
     (including `q_proj`, `K1`, `K2`, and `latent_values`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.engram import EngramTable, _BASE_PRIMES, _HASH_MOD

try:
    from src.experiments import ExperimentSpec  # type: ignore[attr-defined]
except ImportError:

    @dataclass
    class ExperimentSpec:  # type: ignore[no-redef]
        name: str
        track: str
        description: str
        patch_model: Callable[[nn.Module, Any], dict[str, Any]]
        build_optimizer: Callable[[nn.Module, Any], Any] | None = None
        compute_loss: Callable[..., torch.Tensor] | None = None
        collect_diagnostics: Callable[[nn.Module], dict[str, float]] | None = None


# Independent large odd primes for second hash family & full-avalanche final mixing.
_SECONDARY_PRIMES = (
    1_000_211,
    1_000_213,
    1_000_231,
    1_000_249,
    1_000_253,
    1_000_273,
    1_000_289,
    1_000_291,
    1_000_303,
    1_000_313,
    1_000_333,
    1_000_357,
    1_000_367,
    1_000_381,
    1_000_393,
    1_000_397,
)

_MIX_PRIMES_U = (
    1_000_403,
    1_000_409,
    1_000_423,
    1_000_427,
    1_000_429,
    1_000_453,
    1_000_457,
    1_000_507,
)

_MIX_PRIMES_V = (
    1_000_537,
    1_000_541,
    1_000_547,
    1_000_577,
    1_000_579,
    1_000_589,
    1_000_609,
    1_000_619,
)


def _init_normal_deterministic_(
    tensor: torch.Tensor,
    *,
    std: float,
    seed: int,
) -> None:
    """Deterministic cross-device normal initialization without perturbing global RNG."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFF_FFFF)
    vals = torch.empty(tensor.shape, dtype=torch.float32, device="cpu").normal_(
        mean=0.0, std=std, generator=gen
    )
    with torch.no_grad():
        tensor.copy_(vals.to(device=tensor.device, dtype=tensor.dtype))


def _coprime_table_split(table_size: int) -> tuple[int, int]:
    """Partition `table_size` into `(T_u, T_v)` with `T_u + T_v == table_size` and `gcd(T_u, T_v) == 1`."""
    if table_size < 16:
        raise ValueError(f"table_size must be >= 16, got {table_size}")
    half = table_size // 2
    if table_size % 2 == 0:
        if half % 2 == 0:
            t_u, t_v = half - 1, half + 1
        else:
            t_u, t_v = half - 2, half + 2
    else:
        t_u, t_v = half, half + 1
    assert t_u > 0 and t_v > 0 and (t_u + t_v == table_size) and math.gcd(t_u, t_v) == 1
    return t_u, t_v


def compute_baseline_engram_bytes(engram: EngramTable) -> dict[str, int]:
    """Return exact packed BF16 (2 B/param) byte breakdown of a baseline `EngramTable`."""
    table_bytes = int(engram.embeddings.weight.numel()) * 2
    other_bytes = sum(
        int(p.numel()) * 2
        for name, p in engram.named_parameters()
        if name != "embeddings.weight"
    )
    return {
        "table_bytes": table_bytes,
        "other_bytes": other_bytes,
        "total_bytes": table_bytes + other_bytes,
    }


def compute_module_engram_bytes(mod: nn.Module) -> dict[str, int]:
    """Return exact packed inference byte breakdown for baseline or custom Engram modules."""
    if hasattr(mod, "packed_engram_bytes_breakdown"):
        return mod.packed_engram_bytes_breakdown()  # type: ignore[no-any-return]
    if isinstance(mod, EngramTable):
        return compute_baseline_engram_bytes(mod)
    total = sum(int(p.numel()) * 2 for p in mod.parameters())
    return {"table_bytes": total, "other_bytes": 0, "total_bytes": total}


def _iter_engram_layers(model: nn.Module) -> list[tuple[int, nn.Module]]:
    """Return `(layer_idx, engram_module)` pairs across `model.layers`."""
    layers = getattr(model, "layers", None)
    if layers is None:
        return []
    found: list[tuple[int, nn.Module]] = []
    for idx, layer in enumerate(layers):
        eng = getattr(layer, "engram", None)
        if eng is not None:
            found.append((idx, eng))
    return found


def _extract_seed(cfg: Any) -> int:
    if cfg is None:
        return 42
    if isinstance(cfg, dict):
        return int(cfg.get("seed", 42))
    return int(getattr(cfg, "seed", 42))


def _record_gate_stats(mod: nn.Module, gate_fp: torch.Tensor) -> None:
    """Record detached 0-d gate stats without forcing any CPU-GPU sync inside forward()."""
    if torch.compiler.is_compiling():
        return
    with torch.no_grad():
        g = gate_fp.detach()
        mod._last_gate_mean = g.mean()  # type: ignore[attr-defined]
        mod._last_gate_std = g.std(unbiased=False) if g.numel() > 1 else torch.zeros((), device=g.device)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Ablation A1: Compositional Hadamard-Product Engram (`a1_engram_hadamard`)
# ---------------------------------------------------------------------------
class HadamardProductEngram(nn.Module):
    """Iso-byte Compositional Hadamard-Product Engram (`scale * (U[h1] * V[h2])`).

    Replaces each `[T, d]` table with two coprime tables `U [T_u, d]` and `V [T_v, d]`
    (`T_u + T_v == T`, `gcd(T_u, T_v) == 1`) addressed by two independent full-avalanche
    deterministic int64 hash families. Yields `T_u * T_v` unique virtual slots per table
    at the exact same byte budget as baseline `EngramTable`.
    """

    # Variance- & gradient-matched defaults: scale * sigma^2 = 8.0 * 0.05^2 = 0.02
    DEFAULT_INIT_STD: float = 0.05
    DEFAULT_PRODUCT_SCALE: float = 8.0

    def __init__(
        self,
        orig: EngramTable,
        *,
        init_std: float = DEFAULT_INIT_STD,
        product_scale: float = DEFAULT_PRODUCT_SCALE,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.hidden_size = orig.hidden_size
        self.baseline_table_size = orig.table_size
        self.table_size_u, self.table_size_v = _coprime_table_split(orig.table_size)
        self.table_size = orig.table_size
        self.ngram_orders = tuple(orig.ngram_orders)
        self.num_heads = orig.num_heads
        self.head_dim = orig.head_dim
        self.num_tables = orig.num_tables
        self.engram_dim = orig.engram_dim
        self.conv_kernel_size = orig.conv_kernel_size
        self.init_std = float(init_std)
        self.product_scale = float(product_scale)

        # Self-describing packed-byte metadata for harness audits
        self.engram_dtype: str = "bf16"
        self.engram_quant_bits: int = 16
        self.row_scale_bytes: int = 0

        device = orig.embeddings.weight.device
        dtype = orig.embeddings.weight.dtype

        self.embeddings_u = nn.Embedding(
            self.num_tables * self.table_size_u, self.head_dim, device=device, dtype=dtype
        )
        self.embeddings_v = nn.Embedding(
            self.num_tables * self.table_size_v, self.head_dim, device=device, dtype=dtype
        )
        _init_normal_deterministic_(self.embeddings_u.weight, std=self.init_std, seed=seed)
        _init_normal_deterministic_(
            self.embeddings_v.weight, std=self.init_std, seed=seed + 17_389
        )

        # Build two independent deterministic hash parameter sets + final avalanche multipliers
        max_order = max(self.ngram_orders)
        mults_u = torch.zeros((self.num_tables, max_order), dtype=torch.int64, device=device)
        seeds_u = torch.zeros((self.num_tables,), dtype=torch.int64, device=device)
        mix_u = torch.zeros((self.num_tables,), dtype=torch.int64, device=device)
        bias_u = torch.zeros((self.num_tables,), dtype=torch.int64, device=device)

        mults_v = torch.zeros((self.num_tables, max_order), dtype=torch.int64, device=device)
        seeds_v = torch.zeros((self.num_tables,), dtype=torch.int64, device=device)
        mix_v = torch.zeros((self.num_tables,), dtype=torch.int64, device=device)
        bias_v = torch.zeros((self.num_tables,), dtype=torch.int64, device=device)

        table_idx = 0
        for o_idx, order in enumerate(self.ngram_orders):
            for h_idx in range(self.num_heads):
                for k in range(order):
                    p_u = (o_idx * 7 + h_idx * 3 + k) % len(_BASE_PRIMES)
                    p_v = (o_idx * 5 + h_idx * 11 + k * 3 + 1) % len(_SECONDARY_PRIMES)
                    mults_u[table_idx, k] = _BASE_PRIMES[p_u] + 2 * (table_idx * 17 + k * 31)
                    mults_v[table_idx, k] = _SECONDARY_PRIMES[p_v] + 2 * (table_idx * 23 + k * 43)
                seeds_u[table_idx] = 104_729 * (table_idx + 1) + 7_919 * (o_idx + 1)
                seeds_v[table_idx] = 224_737 * (table_idx + 1) + 15_485_863 // (o_idx + 2)
                mix_u[table_idx] = _MIX_PRIMES_U[table_idx % len(_MIX_PRIMES_U)] + 2 * table_idx
                mix_v[table_idx] = _MIX_PRIMES_V[table_idx % len(_MIX_PRIMES_V)] + 2 * table_idx
                bias_u[table_idx] = 31_337 * (table_idx + 1) + 1_237
                bias_v[table_idx] = 91_813 * (table_idx + 1) + 4_567
                table_idx += 1

        offsets_u = torch.arange(self.num_tables, dtype=torch.int64, device=device) * self.table_size_u
        offsets_v = torch.arange(self.num_tables, dtype=torch.int64, device=device) * self.table_size_v

        self.register_buffer("hash_mults_u", mults_u, persistent=False)
        self.register_buffer("hash_seeds_u", seeds_u, persistent=False)
        self.register_buffer("hash_mix_u", mix_u, persistent=False)
        self.register_buffer("hash_bias_u", bias_u, persistent=False)
        self.register_buffer("table_offsets_u", offsets_u, persistent=False)

        self.register_buffer("hash_mults_v", mults_v, persistent=False)
        self.register_buffer("hash_seeds_v", seeds_v, persistent=False)
        self.register_buffer("hash_mix_v", mix_v, persistent=False)
        self.register_buffer("hash_bias_v", bias_v, persistent=False)
        self.register_buffer("table_offsets_v", offsets_v, persistent=False)

        # Reuse baseline gating, norms, and causal depthwise conv (strict isolation!)
        self.key_proj = orig.key_proj
        self.value_proj = orig.value_proj
        self.query_norm = orig.query_norm
        self.key_norm = orig.key_norm
        self.conv_norm = orig.conv_norm
        self.conv = orig.conv

        # Lightweight non-persistent diagnostic handles (no CUDA sync in forward)
        self._last_gate_mean: torch.Tensor | None = None
        self._last_gate_std: torch.Tensor | None = None
        self._last_indices: torch.Tensor | None = None
        self._last_uv_rms: torch.Tensor | None = None

    def packed_table_bytes(self) -> int:
        return (
            int(self.embeddings_u.weight.numel()) + int(self.embeddings_v.weight.numel())
        ) * 2

    def packed_engram_table_bytes(self) -> int:
        return self.packed_table_bytes()

    def packed_other_bytes(self) -> int:
        return sum(
            int(p.numel()) * 2
            for name, p in self.named_parameters()
            if name not in ("embeddings_u.weight", "embeddings_v.weight")
        )

    def packed_engram_bytes(self) -> int:
        return self.packed_table_bytes() + self.packed_other_bytes()

    def packed_engram_bytes_breakdown(self) -> dict[str, int]:
        tb = self.packed_table_bytes()
        ob = self.packed_other_bytes()
        return {"table_bytes": tb, "other_bytes": ob, "total_bytes": tb + ob}

    def virtual_slot_count(self) -> int:
        return self.num_tables * self.table_size_u * self.table_size_v

    @torch.no_grad()
    def compute_hash_indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute independent deterministic `(idx_u, idx_v)` of shape `(B, T, num_tables, 2)`."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")

        bsz, seq_len = input_ids.shape
        tok_i64 = input_ids if input_ids.dtype == torch.int64 else input_ids.to(torch.int64)
        tokens = tok_i64 + 1  # Shift by +1 so token ID 0 differs from left-pad 0

        max_order = max(self.ngram_orders)
        padded = F.pad(tokens, (max_order - 1, 0), value=0)

        u_chunks: list[torch.Tensor] = []
        v_chunks: list[torch.Tensor] = []
        head_start = 0
        for order in self.ngram_orders:
            head_end = head_start + self.num_heads
            hu = self.hash_seeds_u[head_start:head_end].view(1, 1, self.num_heads).expand(
                bsz, seq_len, self.num_heads
            )
            hv = self.hash_seeds_v[head_start:head_end].view(1, 1, self.num_heads).expand(
                bsz, seq_len, self.num_heads
            )
            mu = self.hash_mults_u[head_start:head_end, :order]
            mv = self.hash_mults_v[head_start:head_end, :order]
            for k in range(order):
                tok_k = padded[:, (max_order - 1 - k) : (max_order - 1 - k + seq_len)].unsqueeze(-1)
                hu = torch.remainder(hu * mu[:, k].view(1, 1, self.num_heads) + tok_k, _HASH_MOD)
                # Process v with reverse token order (order-1-k) as well for extra algebraic independence
                tok_kv = padded[
                    :, (max_order - 1 - (order - 1 - k)) : (max_order - 1 - (order - 1 - k) + seq_len)
                ].unsqueeze(-1)
                hv = torch.remainder(hv * mv[:, k].view(1, 1, self.num_heads) + tok_kv, _HASH_MOD)

            # Overflow-safe full-avalanche final mixing (strictly < 2^52 in int64)
            hu = torch.bitwise_xor(hu, torch.bitwise_right_shift(hu, 15))
            hu = torch.remainder(
                hu * self.hash_mix_u[head_start:head_end].view(1, 1, self.num_heads)
                + self.hash_bias_u[head_start:head_end].view(1, 1, self.num_heads),
                _HASH_MOD,
            )
            hv = torch.bitwise_xor(hv, torch.bitwise_right_shift(hv, 16))
            hv = torch.remainder(
                hv * self.hash_mix_v[head_start:head_end].view(1, 1, self.num_heads)
                + self.hash_bias_v[head_start:head_end].view(1, 1, self.num_heads),
                _HASH_MOD,
            )

            off_u = self.table_offsets_u[head_start:head_end].view(1, 1, self.num_heads)
            off_v = self.table_offsets_v[head_start:head_end].view(1, 1, self.num_heads)
            u_chunks.append(torch.remainder(hu, self.table_size_u) + off_u)
            v_chunks.append(torch.remainder(hv, self.table_size_v) + off_v)
            head_start = head_end

        idx_u = u_chunks[0] if len(u_chunks) == 1 else torch.cat(u_chunks, dim=-1)
        idx_v = v_chunks[0] if len(v_chunks) == 1 else torch.cat(v_chunks, dim=-1)
        return torch.stack([idx_u, idx_v], dim=-1)

    def _compute_gated_values(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        idx_u = indices[..., 0]
        idx_v = indices[..., 1]

        u = self.embeddings_u(idx_u)
        v = self.embeddings_v(idx_v)

        target_dtype = (
            torch.get_autocast_dtype(hidden_states.device.type)
            if torch.is_autocast_enabled()
            else hidden_states.dtype
        )
        # Compute Hadamard product in FP32 to avoid BF16 product-of-small-numbers quantization noise
        prod_fp = (u.float() * v.float()) * self.product_scale
        if not torch.compiler.is_compiling():
            self._last_indices = indices.detach()
            self._last_uv_rms = prod_fp.detach().pow(2).mean().sqrt()

        emb = prod_fp.to(target_dtype).reshape(bsz, seq_len, self.engram_dim)

        k = self.key_proj(emb)
        val = self.value_proj(emb)

        q_norm = self.query_norm(hidden_states)
        k_norm = self.key_norm(k)

        dot = (q_norm * k_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate_fp = torch.sigmoid(dot * (1.0 / math.sqrt(self.hidden_size)))
        _record_gate_stats(self, gate_fp)
        gate = gate_fp if gate_fp.dtype == val.dtype else gate_fp.to(val.dtype)
        return gate * val

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        precomputed_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        indices = (
            precomputed_indices
            if precomputed_indices is not None
            else self.compute_hash_indices(input_ids)
        )
        gated_v = self._compute_gated_values(hidden_states, indices)

        conv_in = self.conv_norm(gated_v).transpose(1, 2)
        conv_in = F.pad(conv_in, (self.conv_kernel_size - 1, 0))
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out

    def forward_with_cache(
        self,
        hidden_states: torch.Tensor,
        full_input_ids: torch.Tensor,
        past_conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        step_len = hidden_states.shape[1]
        max_order = max(self.ngram_orders)
        pad_len = self.conv_kernel_size - 1

        if past_conv_state is None:
            indices = self.compute_hash_indices(full_input_ids)
            gated_v = self._compute_gated_values(hidden_states, indices)
            conv_raw = self.conv_norm(gated_v).transpose(1, 2)
            conv_in = F.pad(conv_raw, (pad_len, 0))
            new_state = (
                conv_in[:, :, -pad_len:].detach()
                if pad_len > 0
                else conv_in[:, :, :0].detach()
            )
            conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
            return gated_v + conv_out, new_state

        keep_tokens = step_len + max_order - 1
        recent_ids = (
            full_input_ids[:, -keep_tokens:]
            if full_input_ids.shape[1] > keep_tokens
            else full_input_ids
        )
        indices = self.compute_hash_indices(recent_ids)[:, -step_len:, :, :]
        gated_v = self._compute_gated_values(hidden_states, indices)
        conv_raw = self.conv_norm(gated_v).transpose(1, 2)
        if pad_len > 0:
            conv_in = torch.cat([past_conv_state.to(conv_raw.dtype), conv_raw], dim=2)
            new_state = conv_in[:, :, -pad_len:].detach()
        else:
            conv_in = conv_raw
            new_state = conv_raw[:, :, :0].detach()
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out, new_state


# ---------------------------------------------------------------------------
# Ablation A2: INT4-Quantized High-Slot Engram (`a2_engram_int4_ste`)
# ---------------------------------------------------------------------------
def int4_per_row_ste(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-row symmetric INT4 [-7, +7] quantization with 2-byte BF16 row scale and STE.

    Matches packed 4-bit inference (uint8 nibble-pair + BF16 per-row scale) bit-exactly in
    forward while passing unbiased straight-through gradients to the master BF16/FP32 table.
    """
    x_fp32 = x.float()
    amax = x_fp32.abs().amax(dim=-1, keepdim=True)
    # Round scale onto BF16 grid so QAT forward matches 2-byte BF16 packed scale bit-for-bit
    scale = (amax / 7.0).clamp(min=eps).to(torch.bfloat16).float().clamp(min=eps)
    q_int = torch.clamp(torch.round(x_fp32 / scale), -7.0, 7.0)
    deq = (q_int * scale).to(x.dtype)
    return x + (deq - x).detach()


def compute_int4_expanded_table_size(baseline_table_size: int, head_dim: int) -> int:
    """Largest `table_size` whose INT4 + 2-byte per-row scale storage is `<=` BF16 baseline."""
    bf16_row_bytes = head_dim * 2
    int4_row_bytes = math.ceil(head_dim / 2) + 2  # packed nibbles + 2-byte BF16 scale
    return (baseline_table_size * bf16_row_bytes) // int4_row_bytes


class Int4STEEngramTable(nn.Module):
    """Iso-byte INT4-STE High-Slot Engram Table (~3.55x rows at <= baseline packed bytes)."""

    def __init__(
        self,
        orig: EngramTable,
        *,
        quant_eps: float = 1e-6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.hidden_size = orig.hidden_size
        self.baseline_table_size = orig.table_size
        self.ngram_orders = tuple(orig.ngram_orders)
        self.num_heads = orig.num_heads
        self.head_dim = orig.head_dim
        self.num_tables = orig.num_tables
        self.engram_dim = orig.engram_dim
        self.conv_kernel_size = orig.conv_kernel_size
        self.quant_eps = float(quant_eps)

        self.table_size = compute_int4_expanded_table_size(orig.table_size, self.head_dim)
        self.row_packed_bytes = math.ceil(self.head_dim / 2) + 2

        # Self-describing packed-byte metadata for harness audits
        self.engram_dtype: str = "int4"
        self.engram_quant_bits: int = 4
        self.row_scale_bytes: int = 2

        device = orig.embeddings.weight.device
        dtype = orig.embeddings.weight.dtype

        # Master weights stay in configured master_dtype (BF16) for clean BF16+SR AdamW updates
        self.embeddings = nn.Embedding(
            self.num_tables * self.table_size, self.head_dim, device=device, dtype=dtype
        )
        _init_normal_deterministic_(self.embeddings.weight, std=0.02, seed=seed)
        # Leaf-table metadata for compute_packed_inference_bytes() audits
        self.embeddings.engram_quant_bits = 4  # type: ignore[attr-defined]
        self.embeddings.quant_bits = 4  # type: ignore[attr-defined]
        self.embeddings.row_scale_bytes = 2  # type: ignore[attr-defined]

        # Keep exact baseline hash multipliers/seeds, updating only table_offsets for expanded table_size
        offsets = torch.arange(self.num_tables, dtype=torch.int64, device=device) * self.table_size
        self.register_buffer("hash_mults", orig.hash_mults.detach().clone().to(device), persistent=False)
        self.register_buffer("hash_seeds", orig.hash_seeds.detach().clone().to(device), persistent=False)
        self.register_buffer("table_offsets", offsets, persistent=False)

        # Reuse baseline gating, norms, and causal depthwise conv (strict isolation!)
        self.key_proj = orig.key_proj
        self.value_proj = orig.value_proj
        self.query_norm = orig.query_norm
        self.key_norm = orig.key_norm
        self.conv_norm = orig.conv_norm
        self.conv = orig.conv

        self._last_gate_mean: torch.Tensor | None = None
        self._last_gate_std: torch.Tensor | None = None
        self._last_indices: torch.Tensor | None = None

    def packed_table_bytes(self) -> int:
        num_rows = self.num_tables * self.table_size
        return num_rows * (math.ceil(self.head_dim / 2) + self.row_scale_bytes)

    def packed_engram_table_bytes(self) -> int:
        return self.packed_table_bytes()

    def packed_other_bytes(self) -> int:
        return sum(
            int(p.numel()) * 2
            for name, p in self.named_parameters()
            if name != "embeddings.weight"
        )

    def packed_engram_bytes(self) -> int:
        return self.packed_table_bytes() + self.packed_other_bytes()

    def packed_engram_bytes_breakdown(self) -> dict[str, int]:
        tb = self.packed_table_bytes()
        ob = self.packed_other_bytes()
        return {"table_bytes": tb, "other_bytes": ob, "total_bytes": tb + ob}

    def virtual_slot_count(self) -> int:
        return self.num_tables * self.table_size

    @torch.no_grad()
    def pack_int4_table(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack master embedding table to `(uint8 [rows, ceil(d/2)], bf16 [rows])` for inference audit."""
        w_f = self.embeddings.weight.detach().float()
        num_rows, emb_dim = w_f.shape
        scale_bf16 = (w_f.abs().amax(dim=-1) / 7.0).clamp(min=self.quant_eps).to(torch.bfloat16)
        scale_f = scale_bf16.float().clamp(min=self.quant_eps).unsqueeze(-1)
        q = torch.clamp(torch.round(w_f / scale_f), -7.0, 7.0).to(torch.int8)
        u = (q + 8).to(torch.uint8)  # [-7..+7] -> [1..15]
        if emb_dim % 2 != 0:
            u = F.pad(u, (0, 1), value=8)
        u = u.view(num_rows, -1, 2)
        packed = (u[..., 0] | (u[..., 1] << 4)).contiguous()
        return packed, scale_bf16.contiguous()

    @torch.no_grad()
    def compute_hash_indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute deterministic fused table indices of shape `(B, T, num_tables)`."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")

        bsz, seq_len = input_ids.shape
        tok_i64 = input_ids if input_ids.dtype == torch.int64 else input_ids.to(torch.int64)
        tokens = tok_i64 + 1

        max_order = max(self.ngram_orders)
        padded = F.pad(tokens, (max_order - 1, 0), value=0)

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
        # Quantize ONLY gathered rows (per-row op is bit-identical to full-table quant, ~7x faster!)
        raw_rows = self.embeddings(indices)  # (B, T, num_tables, head_dim)
        quant_rows = int4_per_row_ste(raw_rows, eps=self.quant_eps)
        emb = quant_rows.reshape(bsz, seq_len, self.engram_dim)
        if not torch.is_autocast_enabled() and emb.dtype != hidden_states.dtype:
            emb = emb.to(hidden_states.dtype)

        if not torch.compiler.is_compiling():
            self._last_indices = indices.detach()

        k = self.key_proj(emb)
        v = self.value_proj(emb)

        q_norm = self.query_norm(hidden_states)
        k_norm = self.key_norm(k)

        dot = (q_norm * k_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate_fp = torch.sigmoid(dot * (1.0 / math.sqrt(self.hidden_size)))
        _record_gate_stats(self, gate_fp)
        gate = gate_fp if gate_fp.dtype == v.dtype else gate_fp.to(v.dtype)
        return gate * v

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        precomputed_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        indices = (
            precomputed_indices
            if precomputed_indices is not None
            else self.compute_hash_indices(input_ids)
        )
        gated_v = self._compute_gated_values(hidden_states, indices)

        conv_in = self.conv_norm(gated_v).transpose(1, 2)
        conv_in = F.pad(conv_in, (self.conv_kernel_size - 1, 0))
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out

    def forward_with_cache(
        self,
        hidden_states: torch.Tensor,
        full_input_ids: torch.Tensor,
        past_conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        step_len = hidden_states.shape[1]
        max_order = max(self.ngram_orders)
        pad_len = self.conv_kernel_size - 1

        if past_conv_state is None:
            indices = self.compute_hash_indices(full_input_ids)
            gated_v = self._compute_gated_values(hidden_states, indices)
            conv_raw = self.conv_norm(gated_v).transpose(1, 2)
            conv_in = F.pad(conv_raw, (pad_len, 0))
            new_state = (
                conv_in[:, :, -pad_len:].detach()
                if pad_len > 0
                else conv_in[:, :, :0].detach()
            )
            conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
            return gated_v + conv_out, new_state

        keep_tokens = step_len + max_order - 1
        recent_ids = (
            full_input_ids[:, -keep_tokens:]
            if full_input_ids.shape[1] > keep_tokens
            else full_input_ids
        )
        indices = self.compute_hash_indices(recent_ids)[:, -step_len:, :]
        gated_v = self._compute_gated_values(hidden_states, indices)
        conv_raw = self.conv_norm(gated_v).transpose(1, 2)
        if pad_len > 0:
            conv_in = torch.cat([past_conv_state.to(conv_raw.dtype), conv_raw], dim=2)
            new_state = conv_in[:, :, -pad_len:].detach()
        else:
            conv_in = conv_raw
            new_state = conv_raw[:, :, :0].detach()
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out, new_state


# ---------------------------------------------------------------------------
# Ablation A3: Hybrid N-Gram + Semantic Latent-Key Product Memory (`a3_engram_latent_key`)
# ---------------------------------------------------------------------------
def _solve_latent_key_budget(
    *,
    baseline_emb_params: int,
    hidden_size: int,
    head_dim: int,
    table_size: int,
    num_ngram_tables: int,
    num_latent_heads: int,
    preferred_subkey_dim: int = 16,
) -> tuple[int, int, int]:
    """Solve exact `(ngram_table_size, subkey_dim, codebook_size M)` within `baseline_emb_params`.

    Guarantees:
        num_ngram_tables * ngram_table_size * head_dim
        + hidden_size * (num_latent_heads * 2 * subkey_dim)
        + 2 * M * subkey_dim
        + (M * M) * head_dim
        <= baseline_emb_params
    """
    ngram_table_size = table_size
    subkey_dim = min(preferred_subkey_dim, max(4, head_dim // 2))

    # Try preferred ngram_table_size first; shrink subkey_dim or ngram_table_size only for tiny toy configs
    for _ in range(8):
        ngram_params = num_ngram_tables * ngram_table_size * head_dim
        q_proj_params = hidden_size * (num_latent_heads * 2 * subkey_dim)
        avail = baseline_emb_params - ngram_params - q_proj_params
        if avail >= head_dim * 16 + 2 * subkey_dim * 4:
            disc = 4 * subkey_dim * subkey_dim + 4 * head_dim * avail
            m = (-2 * subkey_dim + math.isqrt(disc)) // (2 * head_dim)
            while m >= 4 and (
                ngram_params + q_proj_params + 2 * m * subkey_dim + m * m * head_dim
                > baseline_emb_params
            ):
                m -= 1
            if m >= 4:
                return ngram_table_size, subkey_dim, m
        if subkey_dim > 2:
            subkey_dim = max(2, subkey_dim // 2)
        else:
            ngram_table_size = max(16, ngram_table_size // 2)

    raise ValueError(
        "Engram baseline parameter budget is too small to fit HybridLatentKeyEngram "
        f"(baseline_emb_params={baseline_emb_params}, hidden_size={hidden_size})."
    )


class HybridLatentKeyEngram(nn.Module):
    """Iso-byte Hybrid Literal N-Gram + Differentiable Latent-Key Product Memory.

    Splits the Engram heads into:
    - Literal N-Gram branch (`num_ngram_tables` tables): exact-match lexical facts.
    - Latent-Key Product Memory branch (`num_latent_heads` query heads sharing `K1, K2, V`):
      strictly causal pointwise semantic retrieval enabling paraphrase generalization!
    """

    def __init__(
        self,
        orig: EngramTable,
        *,
        top_k: int = 8,
        ngram_drop_prob: float = 0.30,
        rms_norm_eps: float = 1e-6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if orig.num_tables < 2:
            raise ValueError(
                f"HybridLatentKeyEngram requires num_tables >= 2 to split heads, got {orig.num_tables}"
            )

        self.hidden_size = orig.hidden_size
        self.head_dim = orig.head_dim
        self.num_tables = orig.num_tables
        self.engram_dim = orig.engram_dim
        self.conv_kernel_size = orig.conv_kernel_size
        self.rms_norm_eps = float(rms_norm_eps)

        # Split heads 50/50 between literal N-gram lookup and semantic Latent-Key retrieval
        if orig.num_heads >= 2:
            self.ngram_orders = tuple(orig.ngram_orders)
            self.num_ngram_heads = orig.num_heads // 2
            self.num_ngram_tables = len(self.ngram_orders) * self.num_ngram_heads
        else:
            half_orders = max(1, len(orig.ngram_orders) // 2)
            self.ngram_orders = tuple(orig.ngram_orders[:half_orders])
            self.num_ngram_heads = 1
            self.num_ngram_tables = len(self.ngram_orders)

        self.num_latent_heads = self.num_tables - self.num_ngram_tables
        self.ngram_dim = self.num_ngram_tables * self.head_dim
        self.latent_dim = self.num_latent_heads * self.head_dim
        assert self.ngram_dim + self.latent_dim == self.engram_dim

        baseline_emb_params = int(orig.embeddings.weight.numel())
        self.table_size, self.subkey_dim, self.codebook_size = _solve_latent_key_budget(
            baseline_emb_params=baseline_emb_params,
            hidden_size=self.hidden_size,
            head_dim=self.head_dim,
            table_size=orig.table_size,
            num_ngram_tables=self.num_ngram_tables,
            num_latent_heads=self.num_latent_heads,
            preferred_subkey_dim=16,
        )
        self.num_latent_slots = self.codebook_size * self.codebook_size
        self.top_k = min(int(top_k), self.codebook_size)
        self.k_cand = self.top_k
        self.ngram_drop_prob = float(ngram_drop_prob)

        # Self-describing packed-byte metadata for harness audits
        self.engram_dtype: str = "bf16"
        self.engram_quant_bits: int = 16
        self.row_scale_bytes: int = 0

        device = orig.embeddings.weight.device
        dtype = orig.embeddings.weight.dtype

        # 1) Literal N-Gram branch
        self.ngram_embeddings = nn.Embedding(
            self.num_ngram_tables * self.table_size, self.head_dim, device=device, dtype=dtype
        )
        _init_normal_deterministic_(self.ngram_embeddings.weight, std=0.02, seed=seed)

        max_order = max(self.ngram_orders)
        mults = torch.zeros((self.num_ngram_tables, max_order), dtype=torch.int64, device=device)
        seeds = torch.zeros((self.num_ngram_tables,), dtype=torch.int64, device=device)
        offsets = torch.arange(self.num_ngram_tables, dtype=torch.int64, device=device) * self.table_size

        table_idx = 0
        for o_idx, order in enumerate(self.ngram_orders):
            for h_idx in range(self.num_ngram_heads):
                for k in range(order):
                    p_idx = (o_idx * 7 + h_idx * 3 + k) % len(_BASE_PRIMES)
                    mults[table_idx, k] = _BASE_PRIMES[p_idx] + 2 * (table_idx * 17 + k * 31)
                seeds[table_idx] = 104_729 * (table_idx + 1) + 7_919 * (o_idx + 1)
                table_idx += 1

        self.register_buffer("hash_mults", mults, persistent=False)
        self.register_buffer("hash_seeds", seeds, persistent=False)
        self.register_buffer("table_offsets", offsets, persistent=False)

        # 2) Differentiable Latent-Key Product Memory branch (strictly pointwise/causal!)
        self.latent_q_proj = nn.Linear(
            self.hidden_size,
            self.num_latent_heads * 2 * self.subkey_dim,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.latent_k1 = nn.Parameter(
            torch.empty((self.codebook_size, self.subkey_dim), device=device, dtype=dtype)
        )
        self.latent_k2 = nn.Parameter(
            torch.empty((self.codebook_size, self.subkey_dim), device=device, dtype=dtype)
        )
        self.latent_values = nn.Embedding(
            self.num_latent_slots, self.head_dim, device=device, dtype=dtype
        )

        # Init std=0.02 for q_proj & codebooks (unit-RMS normalized -> healthy 4%/step angular lr)
        # Init std=0.02*sqrt(2) for values to offset top-K softmax averaging variance reduction
        _init_normal_deterministic_(self.latent_q_proj.weight, std=0.02, seed=seed + 3_001)
        _init_normal_deterministic_(self.latent_k1, std=0.02, seed=seed + 6_007)
        _init_normal_deterministic_(self.latent_k2, std=0.02, seed=seed + 9_013)
        _init_normal_deterministic_(
            self.latent_values.weight, std=0.02 * math.sqrt(2.0), seed=seed + 12_017
        )

        # Split baseline key_proj/value_proj into independent branch projections (EXACT 0 extra bytes!)
        # Independent gating stops unseen literal N-grams on paraphrases from poisoning latent retrieval.
        self.ngram_key_proj = nn.Linear(
            self.ngram_dim, self.hidden_size, bias=False, device=device, dtype=dtype
        )
        self.ngram_value_proj = nn.Linear(
            self.ngram_dim, self.hidden_size, bias=False, device=device, dtype=dtype
        )
        self.latent_key_proj = nn.Linear(
            self.latent_dim, self.hidden_size, bias=False, device=device, dtype=dtype
        )
        self.latent_value_proj = nn.Linear(
            self.latent_dim, self.hidden_size, bias=False, device=device, dtype=dtype
        )
        with torch.no_grad():
            self.ngram_key_proj.weight.copy_(orig.key_proj.weight[:, : self.ngram_dim])
            self.latent_key_proj.weight.copy_(orig.key_proj.weight[:, self.ngram_dim :])
            self.ngram_value_proj.weight.copy_(orig.value_proj.weight[:, : self.ngram_dim])
            self.latent_value_proj.weight.copy_(orig.value_proj.weight[:, self.ngram_dim :])

        self.query_norm = orig.query_norm
        self.key_norm = orig.key_norm
        self.conv_norm = orig.conv_norm
        self.conv = orig.conv

        self._last_gate_mean: torch.Tensor | None = None
        self._last_gate_std: torch.Tensor | None = None
        self._last_ngram_gate_mean: torch.Tensor | None = None
        self._last_latent_gate_mean: torch.Tensor | None = None
        self._last_ngram_indices: torch.Tensor | None = None
        self._last_latent_indices: torch.Tensor | None = None
        self._last_latent_entropy: torch.Tensor | None = None

    def packed_table_bytes(self) -> int:
        memory_params = (
            int(self.ngram_embeddings.weight.numel())
            + int(self.latent_q_proj.weight.numel())
            + int(self.latent_k1.numel())
            + int(self.latent_k2.numel())
            + int(self.latent_values.weight.numel())
        )
        return memory_params * 2

    def packed_engram_table_bytes(self) -> int:
        return self.packed_table_bytes()

    def packed_other_bytes(self) -> int:
        mem_names = {
            "ngram_embeddings.weight",
            "latent_q_proj.weight",
            "latent_k1",
            "latent_k2",
            "latent_values.weight",
        }
        return sum(
            int(p.numel()) * 2
            for name, p in self.named_parameters()
            if name not in mem_names
        )

    def packed_engram_bytes(self) -> int:
        return self.packed_table_bytes() + self.packed_other_bytes()

    def packed_engram_bytes_breakdown(self) -> dict[str, int]:
        tb = self.packed_table_bytes()
        ob = self.packed_other_bytes()
        return {"table_bytes": tb, "other_bytes": ob, "total_bytes": tb + ob}

    def virtual_slot_count(self) -> int:
        return (self.num_ngram_tables * self.table_size) + self.num_latent_slots

    @torch.no_grad()
    def compute_hash_indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute deterministic literal N-gram indices of shape `(B, T, num_ngram_tables)`."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")

        bsz, seq_len = input_ids.shape
        tok_i64 = input_ids if input_ids.dtype == torch.int64 else input_ids.to(torch.int64)
        tokens = tok_i64 + 1

        max_order = max(self.ngram_orders)
        padded = F.pad(tokens, (max_order - 1, 0), value=0)

        order_chunks: list[torch.Tensor] = []
        head_start = 0
        for order in self.ngram_orders:
            head_end = head_start + self.num_ngram_heads
            h = self.hash_seeds[head_start:head_end].view(1, 1, self.num_ngram_heads).expand(
                bsz, seq_len, self.num_ngram_heads
            )
            mults_o = self.hash_mults[head_start:head_end, :order]
            for k in range(order):
                tok_k = padded[:, (max_order - 1 - k) : (max_order - 1 - k + seq_len)].unsqueeze(-1)
                h = torch.remainder(
                    h * mults_o[:, k].view(1, 1, self.num_ngram_heads) + tok_k, _HASH_MOD
                )
            offsets_o = self.table_offsets[head_start:head_end].view(1, 1, self.num_ngram_heads)
            order_chunks.append(torch.remainder(h, self.table_size) + offsets_o)
            head_start = head_end

        if len(order_chunks) == 1:
            return order_chunks[0]
        return torch.cat(order_chunks, dim=-1)

    def _query_latent_memory(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Strictly causal pointwise Product-Key Top-K lookup returning `(B, T, latent_dim)`."""
        bsz, seq_len, _ = hidden_states.shape
        d_k = self.subkey_dim
        m = self.codebook_size
        k_cand = self.k_cand
        top_k = self.top_k

        # Parameter-free token-wise RMSNorm keeps queries well-conditioned with 0 extra bytes
        x_norm = F.rms_norm(hidden_states, (self.hidden_size,), weight=None, eps=self.rms_norm_eps)
        if not torch.is_autocast_enabled() and x_norm.dtype != self.latent_q_proj.weight.dtype:
            x_norm = x_norm.to(self.latent_q_proj.weight.dtype)
        q = self.latent_q_proj(x_norm).view(bsz, seq_len, self.num_latent_heads, 2, d_k)
        q1 = F.rms_norm(q[..., 0, :], (d_k,), weight=None, eps=self.rms_norm_eps)
        q2 = F.rms_norm(q[..., 1, :], (d_k,), weight=None, eps=self.rms_norm_eps)

        k1_w = self.latent_k1 if self.latent_k1.dtype == q1.dtype else self.latent_k1.to(q1.dtype)
        k2_w = self.latent_k2 if self.latent_k2.dtype == q2.dtype else self.latent_k2.to(q2.dtype)
        k1 = F.rms_norm(k1_w, (d_k,), weight=None, eps=self.rms_norm_eps)
        k2 = F.rms_norm(k2_w, (d_k,), weight=None, eps=self.rms_norm_eps)

        inv_sqrt_dk = 1.0 / math.sqrt(float(d_k))
        # O(M) sub-key dot products; std(s1) = std(s2) = 1.0, std(s1 + s2) = sqrt(2)
        s1 = torch.matmul(q1, k1.t()) * inv_sqrt_dk  # (B, T, H_lat, M)
        s2 = torch.matmul(q2, k2.t()) * inv_sqrt_dk  # (B, T, H_lat, M)

        top_s1, top_i1 = torch.topk(s1, k_cand, dim=-1)
        top_s2, top_i2 = torch.topk(s2, k_cand, dim=-1)

        # Exact global top-K over M^2 Cartesian pairs inside the k_cand x k_cand candidate grid
        cand_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).reshape(
            bsz, seq_len, self.num_latent_heads, k_cand * k_cand
        )
        cand_idx = (top_i1.unsqueeze(-1) * m + top_i2.unsqueeze(-2)).reshape(
            bsz, seq_len, self.num_latent_heads, k_cand * k_cand
        )

        final_scores, pos = torch.topk(cand_scores, top_k, dim=-1)
        final_idx = torch.gather(cand_idx, dim=-1, index=pos)

        weights_fp = F.softmax(final_scores.float(), dim=-1)
        if not torch.compiler.is_compiling():
            with torch.no_grad():
                w_det = weights_fp.detach().clamp(min=1e-9)
                ent = -(w_det * w_det.log()).sum(dim=-1).mean()
                self._last_latent_entropy = ent
                self._last_latent_indices = final_idx.detach()

        vals = self.latent_values(final_idx)  # (B, T, H_lat, top_k, head_dim)
        weights = weights_fp if weights_fp.dtype == vals.dtype else weights_fp.to(vals.dtype)
        latent_out = (weights.unsqueeze(-1) * vals).sum(dim=-2)  # (B, T, H_lat, head_dim)
        return latent_out.reshape(bsz, seq_len, self.latent_dim)

    def _compute_gated_values(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        ngram_emb = self.ngram_embeddings(indices).reshape(bsz, seq_len, self.ngram_dim)
        latent_emb = self._query_latent_memory(hidden_states)

        if not torch.compiler.is_compiling():
            self._last_ngram_indices = indices.detach()

        target_dtype = (
            torch.get_autocast_dtype(hidden_states.device.type)
            if torch.is_autocast_enabled()
            else hidden_states.dtype
        )
        if ngram_emb.dtype != target_dtype:
            ngram_emb = ngram_emb.to(target_dtype)
        if latent_emb.dtype != target_dtype:
            latent_emb = latent_emb.to(target_dtype)

        k_ng = self.ngram_key_proj(ngram_emb)
        v_ng = self.ngram_value_proj(ngram_emb)
        k_lt = self.latent_key_proj(latent_emb)
        v_lt = self.latent_value_proj(latent_emb)

        q_norm = self.query_norm(hidden_states)
        k_ng_norm = self.key_norm(k_ng)
        k_lt_norm = self.key_norm(k_lt)

        inv_sqrt_d = 1.0 / math.sqrt(self.hidden_size)
        dot_ng = (q_norm * k_ng_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        dot_lt = (q_norm * k_lt_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate_ng_fp = torch.sigmoid(dot_ng * inv_sqrt_d)
        gate_lt_fp = torch.sigmoid(dot_lt * inv_sqrt_d)

        if not torch.compiler.is_compiling():
            with torch.no_grad():
                combined_gate = 0.5 * (gate_ng_fp.detach() + gate_lt_fp.detach())
                self._last_gate_mean = combined_gate.mean()
                self._last_gate_std = (
                    combined_gate.std(unbiased=False)
                    if combined_gate.numel() > 1
                    else torch.zeros((), device=combined_gate.device)
                )
                self._last_ngram_gate_mean = gate_ng_fp.detach().mean()
                self._last_latent_gate_mean = gate_lt_fp.detach().mean()

        # Training-only pointwise literal-branch dropout prevents lazy N-gram shortcut collapse
        # so semantic Latent-Key memory learns facts independently for zero-overlap paraphrases.
        if self.training and self.ngram_drop_prob > 0.0:
            keep_mask = (
                torch.rand((bsz, seq_len, 1), device=gate_ng_fp.device, dtype=torch.float32)
                >= self.ngram_drop_prob
            ).to(gate_ng_fp.dtype)
            gate_ng_fp = gate_ng_fp * keep_mask

        gate_ng = gate_ng_fp if gate_ng_fp.dtype == v_ng.dtype else gate_ng_fp.to(v_ng.dtype)
        gate_lt = gate_lt_fp if gate_lt_fp.dtype == v_lt.dtype else gate_lt_fp.to(v_lt.dtype)
        return (gate_ng * v_ng) + (gate_lt * v_lt)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        precomputed_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        indices = (
            precomputed_indices
            if precomputed_indices is not None
            else self.compute_hash_indices(input_ids)
        )
        gated_v = self._compute_gated_values(hidden_states, indices)

        conv_in = self.conv_norm(gated_v).transpose(1, 2)
        conv_in = F.pad(conv_in, (self.conv_kernel_size - 1, 0))
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out

    def forward_with_cache(
        self,
        hidden_states: torch.Tensor,
        full_input_ids: torch.Tensor,
        past_conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        step_len = hidden_states.shape[1]
        max_order = max(self.ngram_orders)
        pad_len = self.conv_kernel_size - 1

        if past_conv_state is None:
            indices = self.compute_hash_indices(full_input_ids)
            gated_v = self._compute_gated_values(hidden_states, indices)
            conv_raw = self.conv_norm(gated_v).transpose(1, 2)
            conv_in = F.pad(conv_raw, (pad_len, 0))
            new_state = (
                conv_in[:, :, -pad_len:].detach()
                if pad_len > 0
                else conv_in[:, :, :0].detach()
            )
            conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
            return gated_v + conv_out, new_state

        keep_tokens = step_len + max_order - 1
        recent_ids = (
            full_input_ids[:, -keep_tokens:]
            if full_input_ids.shape[1] > keep_tokens
            else full_input_ids
        )
        indices = self.compute_hash_indices(recent_ids)[:, -step_len:, :]
        gated_v = self._compute_gated_values(hidden_states, indices)
        conv_raw = self.conv_norm(gated_v).transpose(1, 2)
        if pad_len > 0:
            conv_in = torch.cat([past_conv_state.to(conv_raw.dtype), conv_raw], dim=2)
            new_state = conv_in[:, :, -pad_len:].detach()
        else:
            conv_in = conv_raw
            new_state = conv_raw[:, :, :0].detach()
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out, new_state


# ---------------------------------------------------------------------------
# Patching & Diagnostics Entry Points
# ---------------------------------------------------------------------------
def _patch_engram_layers(
    model: nn.Module,
    cfg: Any,
    builder: Callable[[EngramTable, int, int], nn.Module],
    variant_name: str,
) -> dict[str, Any]:
    engram_layers = _iter_engram_layers(model)
    if not engram_layers:
        raise ValueError(f"[{variant_name}] Model has no EngramTable layers to patch.")

    base_seed = _extract_seed(cfg)
    baseline_total_bytes = 0
    baseline_table_bytes = 0
    patched_total_bytes = 0
    patched_table_bytes = 0
    total_virtual_slots = 0
    patched_indices: list[int] = []

    for layer_idx, orig in engram_layers:
        if not isinstance(orig, EngramTable):
            raise TypeError(
                f"[{variant_name}] Expected baseline EngramTable at layer {layer_idx}, "
                f"got {type(orig).__name__}."
            )
        base_b = compute_baseline_engram_bytes(orig)
        baseline_total_bytes += base_b["total_bytes"]
        baseline_table_bytes += base_b["table_bytes"]

        replacement = builder(orig, layer_idx, base_seed + layer_idx * 1_009)
        rep_b = compute_module_engram_bytes(replacement)
        if rep_b["total_bytes"] > base_b["total_bytes"]:
            raise AssertionError(
                f"[{variant_name}] Iso-byte budget violated at layer {layer_idx}: "
                f"{rep_b['total_bytes']} > {base_b['total_bytes']} bytes."
            )

        model.layers[layer_idx].engram = replacement  # type: ignore[index]
        patched_total_bytes += rep_b["total_bytes"]
        patched_table_bytes += rep_b["table_bytes"]
        total_virtual_slots += int(replacement.virtual_slot_count())  # type: ignore[attr-defined]
        patched_indices.append(layer_idx)

    return {
        "variant": variant_name,
        "patched_layers": patched_indices,
        "baseline_engram_bytes": baseline_total_bytes,
        "patched_engram_bytes": patched_total_bytes,
        "baseline_table_bytes": baseline_table_bytes,
        "patched_table_bytes": patched_table_bytes,
        "packed_engram_mb": round(patched_total_bytes / (1024.0**2), 4),
        "baseline_engram_mb": round(baseline_total_bytes / (1024.0**2), 4),
        "iso_byte_ok": patched_total_bytes <= baseline_total_bytes,
        "virtual_slots_total": total_virtual_slots,
    }


def patch_a1_engram_hadamard(model: nn.Module, cfg: Any = None) -> dict[str, Any]:
    return _patch_engram_layers(
        model,
        cfg,
        lambda orig, _idx, seed: HadamardProductEngram(orig, seed=seed),
        variant_name="a1_engram_hadamard",
    )


def patch_a2_engram_int4_ste(model: nn.Module, cfg: Any = None) -> dict[str, Any]:
    return _patch_engram_layers(
        model,
        cfg,
        lambda orig, _idx, seed: Int4STEEngramTable(orig, seed=seed),
        variant_name="a2_engram_int4_ste",
    )


def patch_a3_engram_latent_key(model: nn.Module, cfg: Any = None) -> dict[str, Any]:
    rms_eps = 1e-6
    if cfg is not None:
        m_cfg = getattr(cfg, "model", cfg)
        rms_eps = float(getattr(m_cfg, "rms_norm_eps", 1e-6))
    return _patch_engram_layers(
        model,
        cfg,
        lambda orig, _idx, seed: HybridLatentKeyEngram(orig, rms_norm_eps=rms_eps, seed=seed),
        variant_name="a3_engram_latent_key",
    )


@torch.no_grad()
def collect_engram_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect packed memory, virtual slot capacity, table norm/utilization, and gate stats."""
    engram_layers = _iter_engram_layers(model)
    if not engram_layers:
        return {}

    total_bytes = 0
    table_bytes = 0
    virtual_slots_total = 0

    gate_means: list[float] = []
    gate_stds: list[float] = []
    table_rms_vals: list[float] = []
    batch_unique_ratios: list[float] = []

    had_u_rms: list[float] = []
    had_v_rms: list[float] = []
    had_uv_rms: list[float] = []

    int4_scale_means: list[float] = []
    int4_zero_fracs: list[float] = []
    int4_sat_fracs: list[float] = []
    int4_expansions: list[float] = []

    lat_entropies: list[float] = []
    lat_slot_utils: list[float] = []
    lat_key_rms: list[float] = []
    lat_val_rms: list[float] = []
    lat_gate_means: list[float] = []
    ng_gate_means: list[float] = []

    for _, mod in engram_layers:
        b = compute_module_engram_bytes(mod)
        total_bytes += b["total_bytes"]
        table_bytes += b["table_bytes"]

        if hasattr(mod, "virtual_slot_count"):
            virtual_slots_total += int(mod.virtual_slot_count())  # type: ignore[attr-defined]
        elif isinstance(mod, EngramTable):
            virtual_slots_total += int(mod.num_tables * mod.table_size)

        g_mean = getattr(mod, "_last_gate_mean", None)
        g_std = getattr(mod, "_last_gate_std", None)
        if isinstance(g_mean, torch.Tensor):
            gate_means.append(float(g_mean.item()))
        if isinstance(g_std, torch.Tensor):
            gate_stds.append(float(g_std.item()))

        if isinstance(mod, HadamardProductEngram):
            u_rms = float(mod.embeddings_u.weight.detach().float().pow(2).mean().sqrt().item())
            v_rms = float(mod.embeddings_v.weight.detach().float().pow(2).mean().sqrt().item())
            had_u_rms.append(u_rms)
            had_v_rms.append(v_rms)
            table_rms_vals.append(math.sqrt(0.5 * (u_rms * u_rms + v_rms * v_rms)))
            uv_rms = getattr(mod, "_last_uv_rms", None)
            if isinstance(uv_rms, torch.Tensor):
                had_uv_rms.append(float(uv_rms.item()))
            last_idx = getattr(mod, "_last_indices", None)
            if isinstance(last_idx, torch.Tensor) and last_idx.numel() > 0:
                idx_u = last_idx[..., 0]
                idx_v = last_idx[..., 1]
                pair_keys = idx_u * (mod.num_tables * mod.table_size_v) + idx_v
                uniq = int(pair_keys.unique().numel())
                batch_unique_ratios.append(uniq / float(pair_keys.numel()))

        elif isinstance(mod, Int4STEEngramTable):
            w_f = mod.embeddings.weight.detach().float()
            table_rms_vals.append(float(w_f.pow(2).mean().sqrt().item()))
            amax = w_f.abs().amax(dim=-1, keepdim=True)
            scale = (amax / 7.0).clamp(min=mod.quant_eps).to(torch.bfloat16).float().clamp(min=mod.quant_eps)
            q_int = torch.clamp(torch.round(w_f / scale), -7.0, 7.0)
            int4_scale_means.append(float(scale.mean().item()))
            int4_zero_fracs.append(float((q_int == 0).float().mean().item()))
            int4_sat_fracs.append(float((q_int.abs() == 7).float().mean().item()))
            int4_expansions.append(float(mod.table_size) / float(mod.baseline_table_size))
            last_idx = getattr(mod, "_last_indices", None)
            if isinstance(last_idx, torch.Tensor) and last_idx.numel() > 0:
                uniq = int(last_idx.unique().numel())
                batch_unique_ratios.append(uniq / float(last_idx.numel()))

        elif isinstance(mod, HybridLatentKeyEngram):
            ng_rms = float(mod.ngram_embeddings.weight.detach().float().pow(2).mean().sqrt().item())
            lv_rms = float(mod.latent_values.weight.detach().float().pow(2).mean().sqrt().item())
            k1_rms = float(mod.latent_k1.detach().float().pow(2).mean().sqrt().item())
            k2_rms = float(mod.latent_k2.detach().float().pow(2).mean().sqrt().item())
            table_rms_vals.append(math.sqrt(0.5 * (ng_rms * ng_rms + lv_rms * lv_rms)))
            lat_val_rms.append(lv_rms)
            lat_key_rms.append(math.sqrt(0.5 * (k1_rms * k1_rms + k2_rms * k2_rms)))
            ent = getattr(mod, "_last_latent_entropy", None)
            if isinstance(ent, torch.Tensor):
                lat_entropies.append(float(ent.item()))
            lat_idx = getattr(mod, "_last_latent_indices", None)
            if isinstance(lat_idx, torch.Tensor) and lat_idx.numel() > 0:
                uniq_lat = int(lat_idx.unique().numel())
                lat_slot_utils.append(uniq_lat / float(mod.num_latent_slots))
                batch_unique_ratios.append(uniq_lat / float(lat_idx.numel()))
            lt_gm = getattr(mod, "_last_latent_gate_mean", None)
            ng_gm = getattr(mod, "_last_ngram_gate_mean", None)
            if isinstance(lt_gm, torch.Tensor):
                lat_gate_means.append(float(lt_gm.item()))
            if isinstance(ng_gm, torch.Tensor):
                ng_gate_means.append(float(ng_gm.item()))

        elif isinstance(mod, EngramTable):
            table_rms_vals.append(
                float(mod.embeddings.weight.detach().float().pow(2).mean().sqrt().item())
            )

    n_layers = len(engram_layers)
    diag: dict[str, float] = {
        "packed_engram_mb": total_bytes / (1024.0**2),
        "packed_engram_table_mb": table_bytes / (1024.0**2),
        "packed_engram_bytes": float(total_bytes),
        "engram_num_layers": float(n_layers),
        "engram_virtual_slots_total": float(virtual_slots_total),
        "engram_virtual_slots_per_layer": float(virtual_slots_total) / float(n_layers),
    }
    if table_rms_vals:
        diag["engram_table_rms"] = sum(table_rms_vals) / len(table_rms_vals)
    if batch_unique_ratios:
        diag["engram_batch_unique_slot_ratio"] = sum(batch_unique_ratios) / len(batch_unique_ratios)
    if gate_means:
        diag["engram_gate_alpha_mean"] = sum(gate_means) / len(gate_means)
    if gate_stds:
        diag["engram_gate_alpha_std"] = sum(gate_stds) / len(gate_stds)

    if had_u_rms:
        diag["hadamard_u_rms"] = sum(had_u_rms) / len(had_u_rms)
        diag["hadamard_v_rms"] = sum(had_v_rms) / len(had_v_rms)
    if had_uv_rms:
        diag["hadamard_uv_rms"] = sum(had_uv_rms) / len(had_uv_rms)

    if int4_scale_means:
        diag["int4_row_scale_mean"] = sum(int4_scale_means) / len(int4_scale_means)
        diag["int4_zero_frac"] = sum(int4_zero_fracs) / len(int4_zero_fracs)
        diag["int4_sat_frac"] = sum(int4_sat_fracs) / len(int4_sat_fracs)
        diag["int4_row_expansion_ratio"] = sum(int4_expansions) / len(int4_expansions)

    if lat_entropies:
        diag["latent_topk_entropy"] = sum(lat_entropies) / len(lat_entropies)
    if lat_slot_utils:
        diag["latent_batch_slot_utilization"] = sum(lat_slot_utils) / len(lat_slot_utils)
    if lat_key_rms:
        diag["latent_key_rms"] = sum(lat_key_rms) / len(lat_key_rms)
    if lat_val_rms:
        diag["latent_val_rms"] = sum(lat_val_rms) / len(lat_val_rms)
    if lat_gate_means:
        diag["latent_gate_alpha_mean"] = sum(lat_gate_means) / len(lat_gate_means)
    if ng_gate_means:
        diag["ngram_gate_alpha_mean"] = sum(ng_gate_means) / len(ng_gate_means)

    return diag


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the 3 strictly isolated Spur A Product-Engram experiments."""
    specs = [
        ExperimentSpec(
            name="a1_engram_hadamard",
            track="spur_a_engram",
            description=(
                "Iso-byte Compositional Hadamard-Product Engram: splits each [T, d] table into "
                "coprime U [T_u, d] and V [T_v, d] (T_u + T_v == T) with independent avalanched "
                "hashes and variance-matched product scaling, yielding T_u * T_v virtual slots."
            ),
            patch_model=patch_a1_engram_hadamard,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_engram_diagnostics,
        ),
        ExperimentSpec(
            name="a2_engram_int4_ste",
            track="spur_a_engram",
            description=(
                "Iso-byte INT4-STE High-Slot Engram: per-row symmetric INT4 [-7,+7] STE + 2-byte "
                "BF16 per-row scale on BF16 master table, reinvesting byte savings into ~3.55x "
                "more Engram rows strictly within the baseline packed byte budget."
            ),
            patch_model=patch_a2_engram_int4_ste,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_engram_diagnostics,
        ),
        ExperimentSpec(
            name="a3_engram_latent_key",
            track="spur_a_engram",
            description=(
                "Iso-byte Hybrid Literal N-Gram + Differentiable Latent-Key Product Memory: "
                "50% literal N-gram heads + 50% strictly causal QK-normed Product-Key Top-K "
                "semantic memory heads enabling paraphrase factual retrieval."
            ),
            patch_model=patch_a3_engram_latent_key,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_engram_diagnostics,
        ),
    ]
    return {s.name: s for s in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()
