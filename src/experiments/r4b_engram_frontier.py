"""Track 4B: 424M-Slot Hadamard-INT4 Engram & Two-Stage Warm-Started PKM+JEPA Engram.

Implements two strictly iso-byte (``packed_engram_bytes <= baseline``) frontier Engram
experiments paired with fast batched/compiled 8-bit NorMuon-QAT (``b2_normuon_int8_sr``)
and zero-stall CUDA-event step timing diagnostics:

1. ``r4b_hadamard_int4_muon`` (``HadamardInt4STEEngram`` + fast ``b2_normuon_int8_sr``):
   - Unifies ``a1_engram_hadamard`` (coprime product factorization ``T_u + T_v == T_exp``,
     ``gcd(T_u, T_v) == 1``, independent full-avalanche int64 hashes with reverse token
     order on ``V``) with ``a2_engram_int4_ste`` (per-row symmetric INT4 ``[-7, +7]`` STE
     + 2-byte BF16 scale -> ``18 B/row`` vs ``64 B/row``).
   - On the 40M proxy geometry (``T=4096, d=32, 8 tables/layer, 4 layers``): expands to
     ``T_exp = 14,563`` rows split into coprime ``(7281, 7282)`` -> ``53,020,242`` virtual
     slots/table (**``424,161,936`` virtual slots/layer**, **``1.697B`` total across 4 layers**)
     at ``10,514,112 B`` (``10.0270 MiB``, ``-320 B`` strictly under baseline!).
   - Uses variance- & velocity-matched Hadamard scaling (``init_std=0.04, product_scale=12.5``
     -> exact step-0 ``std=0.02``, ``0.707*lr`` bilinear update speed).

2. ``r4b_twostage_pkm_jepa_muon`` (``TwoStageInt4PKMEngram`` + ``PKMJEPAQueryAligner`` + fast ``b2``):
   - Attacks the unsolved zero-overlap paraphrase entity-binding gap
     (``fact_paraphrase_binding_gain_nats > 0``) at ``<= baseline`` packed inference bytes
     (``10,514,272 B`` = ``10.0272 MiB``, ``-160 B`` smaller than baseline; training-only
     JEPA predictor & probes tagged ``training_only_for_inference=True`` -> ``0.0000 MiB``).
   - Splits 40M Engram 50/50 by byte budget:
     * 4 INT4-STE literal N-gram tables (``14,563`` rows/table = ``58,252`` physical literal
       slots, ``1.78x`` full BF16 baseline -> zero Stage-1 literal penalty!).
     * 4 semantic Product-Key Memory (PKM) heads sharing ``M=224`` codebooks ``K1, K2`` and
       an INT4-STE value table of ``224^2 = 50,176`` semantic slots (exact iso-byte fit!).
   - Four-part cure for Round-1 ``a3`` cold-start drift & dead codebooks:
     * **Stage 1A (steps 1..150):** ``latent_scale=0.0``, ``ngram_drop=0.0``; Backbone Causal
       JEPA (``H=4, lambda=0.10``) + fast NorMuon matures conceptual ``h_t``.
     * **Stage 1B (steps 151..350):** ``latent_scale=0.0`` (zero noisy PKM residual!), while
       training-only ``PKMJEPAQueryAligner`` pre-aligns ``(q1, q2)`` on ``x_norm.detach()``
       to predict stop-grad future latent ``LayerNorm(mean(h_{t+1..t+4}))`` + direct VICReg
       spread on ``q_flat``; steps ``335..350`` collect a strided query reservoir.
     * **Step 350 Transition (``after_step``):** 1-shot deterministic 5-step spherical K-Means
       cone-seeding (with empty-cluster respawn) initializes ``K1, K2`` directly inside the
       mature query cone (rescaled to ``rms=0.02`` for healthy AdamW angular velocity).
     * **Stage 2 (steps 351..end):** ``latent_scale`` linearly ramps ``0.0 -> 1.0`` over
       ``100`` steps, sharpened Top-8 softmax temperature (``tau=0.35``), gentle training-only
       ``ngram_drop = 0.15 * latent_scale`` (``0.0`` at eval), and live ``x_norm`` JEPA
       query co-adaptation (``weight=0.04``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments import ExperimentSpec
from src.experiments.muon_qat import collect_diagnostics as collect_muon_diagnostics
from src.experiments.product_engram import (
    _MIX_PRIMES_U,
    _MIX_PRIMES_V,
    _SECONDARY_PRIMES,
    _coprime_table_split,
    _extract_seed,
    _init_normal_deterministic_,
    _iter_engram_layers,
    _record_gate_stats,
    compute_baseline_engram_bytes,
    compute_int4_expanded_table_size,
    compute_module_engram_bytes,
    int4_per_row_ste,
)
from src.experiments.round3_sprint import (
    _StepTimingTracker,
    _build_fast_b2_muon_optimizer,
    _optimizer_runtime_diagnostics,
)
from src.experiments.token_jepa import (
    CausalJEPAPredictor,
    build_causal_jepa_targets,
    compute_document_ids,
    compute_shannon_effective_rank_from_cov,
)
from src.model.engram import EngramTable, _BASE_PRIMES, _HASH_MOD

TRACK_NAME = "track_4b_engram"


# ---------------------------------------------------------------------------
# Shared Helpers (Zero-Sync VICReg, Spherical K-Means, INT4 Packing)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _pack_int4_weight(
    weight: torch.Tensor, *, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D table `[rows, dim]` into `(uint8 [rows, ceil(dim/2)], bf16 [rows])`."""
    w_f = weight.detach().float()
    num_rows, emb_dim = w_f.shape
    scale_bf16 = (w_f.abs().amax(dim=-1) / 7.0).clamp(min=eps).to(torch.bfloat16)
    scale_f = scale_bf16.float().clamp(min=eps).unsqueeze(-1)
    q = torch.clamp(torch.round(w_f / scale_f), -7.0, 7.0).to(torch.int8)
    u = (q + 8).to(torch.uint8)  # [-7..+7] -> [1..15]
    if emb_dim % 2 != 0:
        u = F.pad(u, (0, 1), value=8)
    u = u.view(num_rows, -1, 2)
    packed = (u[..., 0] | (u[..., 1] << 4)).contiguous()
    return packed, scale_bf16.contiguous()


@torch.no_grad()
def _int4_quant_stats(weight: torch.Tensor, *, eps: float = 1e-6) -> tuple[float, float, float]:
    """Return `(scale_mean, zero_frac, sat_frac)` for a master weight quantized via INT4-STE."""
    w_f = weight.detach().float()
    amax = w_f.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp(min=eps).to(torch.bfloat16).float().clamp(min=eps)
    q_int = torch.clamp(torch.round(w_f / scale), -7.0, 7.0)
    return (
        float(scale.mean().item()),
        float((q_int == 0.0).float().mean().item()),
        float((q_int.abs() == 7.0).float().mean().item()),
    )


@torch.no_grad()
def spherical_kmeans_cone_seed(
    queries: torch.Tensor,
    num_centroids: int,
    *,
    num_iters: int = 5,
    target_rms: float = 0.02,
    seed: int = 42,
) -> tuple[torch.Tensor, float]:
    """Deterministic spherical K-Means placing `num_centroids` inside the active query cone.

    Args:
        queries: Float tensor `[N, d_k]` of query vectors collected from Stage 1B.
        num_centroids: Codebook size `M`.
        num_iters: Spherical K-Means refinement iterations (default 5, <5 ms on GPU/CPU).
        target_rms: Output per-element RMS magnitude (0.02 matches AdamW angular step scale).
        seed: Deterministic CPU RNG seed for reproducible initialization.

    Returns:
        `(centroids_fp32 [M, d_k], mean_max_cosine)` where centroids have exact per-row RMS
        equal to `target_rms` (invariant direction under `F.rms_norm`).
    """
    if queries.ndim != 2 or queries.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D queries [N, d_k], got {tuple(queries.shape)}")
    device = queries.device
    n_pts, d_k = int(queries.shape[0]), int(queries.shape[1])
    x = F.normalize(queries.detach().float(), p=2, dim=-1, eps=1e-6)

    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFF_FFFF)

    if n_pts >= num_centroids:
        perm = torch.randperm(n_pts, generator=gen)[:num_centroids].to(device=device)
        centroids = x.index_select(0, perm).clone()
    else:
        # Handle tiny test reservoirs (N < M) cleanly with deterministic jittered tiling
        reps = (num_centroids + n_pts - 1) // n_pts
        base = x.repeat(reps, 1)[:num_centroids].clone()
        jitter = torch.empty((num_centroids, d_k), dtype=torch.float32, device="cpu").normal_(
            mean=0.0, std=0.05, generator=gen
        ).to(device=device)
        # Keep the first n_pts unjittered so observed points are covered directly
        jitter[:n_pts].zero_()
        centroids = F.normalize(base + jitter, p=2, dim=-1, eps=1e-6)

    mean_max_cos = 0.0
    for _ in range(max(1, int(num_iters))):
        sim = x @ centroids.t()  # (N, M)
        max_sim, assign = sim.max(dim=-1)  # (N,)
        mean_max_cos = float(max_sim.mean().item())

        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=num_centroids)
        empty_idx = torch.nonzero(counts == 0, as_tuple=False).squeeze(-1)

        if empty_idx.numel() > 0:
            # Respawn dead centroids onto the worst-covered query points in the reservoir
            n_empty = int(empty_idx.numel())
            _, worst_order = torch.sort(max_sim, descending=False)
            pick = worst_order[torch.arange(n_empty, device=device) % n_pts]
            respawn = x.index_select(0, pick)
            # Add tiny deterministic jitter if multiple empty clusters pick the same point
            if n_empty > n_pts:
                j = torch.empty((n_empty, d_k), dtype=torch.float32, device="cpu").normal_(
                    mean=0.0, std=0.02, generator=gen
                ).to(device=device)
                respawn = respawn + j
            new_c.index_copy_(0, empty_idx, respawn)

        centroids = F.normalize(new_c, p=2, dim=-1, eps=1e-6)

    # Final coverage cosine after last centroid update
    mean_max_cos = float((x @ centroids.t()).max(dim=-1).values.mean().item())
    # Unit-L2 vector has RMS = 1/sqrt(d_k); rescale to target_rms (preserves exact F.rms_norm!)
    centroids_scaled = centroids * (float(target_rms) * math.sqrt(float(d_k)))
    return centroids_scaled, mean_max_cos


def _compute_vicreg_jepa_loss_fast(
    pred_flat: torch.Tensor,
    target_flat: torch.Tensor,
    *,
    var_weight: float = 0.15,
    cov_weight: float = 0.25,
    var_gamma: float = 1.0,
    eps: float = 1e-4,
    record_stats: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bit-exact ``token_jepa.compute_vicreg_jepa_loss`` with zero `.item()` syncs unless requested."""
    n_valid, dim = pred_flat.shape
    pred_fp = pred_flat.float()
    tgt_fp = target_flat.detach().float()

    if n_valid == 0:
        return pred_fp.sum() * 0.0, {}

    cos_sim = F.cosine_similarity(pred_fp, tgt_fp, dim=-1, eps=1e-6)
    loss_pred = (1.0 - cos_sim).mean()

    if n_valid >= 2 and dim >= 2:
        pred_centered = pred_fp - pred_fp.mean(dim=0, keepdim=True)
        var_per_dim = pred_centered.pow(2).mean(dim=0)
        std_per_dim = torch.sqrt(var_per_dim + eps)
        loss_var = F.relu(float(var_gamma) - std_per_dim).mean()

        cov = (pred_centered.t() @ pred_centered) / float(n_valid - 1)
        off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        loss_cov = off_diag_sq / float(dim * (dim - 1))
    else:
        std_per_dim = pred_fp.new_zeros((dim,))
        loss_var = pred_fp.new_zeros(())
        loss_cov = pred_fp.new_zeros(())

    total_jepa = loss_pred + float(var_weight) * loss_var + float(cov_weight) * loss_cov
    stats: dict[str, float] = {}
    if record_stats:
        with torch.no_grad():
            stats = {
                "cos_sim": float(cos_sim.mean().item()),
                "pred_loss": float(loss_pred.item()),
                "var_loss": float(loss_var.item()),
                "cov_loss": float(loss_cov.item()),
                "pred_std_mean": float(std_per_dim.mean().item()) if n_valid >= 2 else 0.0,
                "pred_std_min": float(std_per_dim.min().item()) if n_valid >= 2 else 0.0,
            }
    return total_jepa, stats


# ---------------------------------------------------------------------------
# Experiment 1: Hadamard-INT4-STE Engram (`r4b_hadamard_int4_muon`)
# ---------------------------------------------------------------------------


class HadamardInt4STEEngram(nn.Module):
    """Iso-byte 424M-Slot Coprime Hadamard-Product × INT4-STE Engram Table.

    Combines:
    - Per-row symmetric INT4 [-7, +7] STE + 2-byte BF16 per-row scale (18 B/row vs 64 B/row),
      expanding total physical rows ~3.555x (4096 -> 14,563 for d=32).
    - Coprime product factorization `U [T_u, d] * V [T_v, d]` (`T_u=7281, T_v=7282`,
      `T_u + T_v == 14,563`, `gcd(T_u, T_v) == 1`) with independent full-avalanche int64
      hashing and reverse token order on `V` -> `424,161,936` virtual slots/layer at `-320 B`
      strictly under the BF16 baseline budget!
    """

    # Variance- & velocity-matched defaults: 12.5 * 0.04^2 = 0.02 exact step-0 std parity
    DEFAULT_INIT_STD: float = 0.04
    DEFAULT_PRODUCT_SCALE: float = 12.5

    def __init__(
        self,
        orig: EngramTable,
        *,
        init_std: float = DEFAULT_INIT_STD,
        product_scale: float = DEFAULT_PRODUCT_SCALE,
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
        self.init_std = float(init_std)
        self.product_scale = float(product_scale)
        self.quant_eps = float(quant_eps)

        self.expanded_table_size = compute_int4_expanded_table_size(orig.table_size, self.head_dim)
        self.table_size_u, self.table_size_v = _coprime_table_split(self.expanded_table_size)
        self.table_size = self.expanded_table_size
        self.row_packed_bytes = math.ceil(self.head_dim / 2) + 2

        # Self-describing packed-byte metadata for compute_packed_inference_bytes() audits
        self.engram_dtype: str = "int4"
        self.engram_quant_bits: int = 4
        self.row_scale_bytes: int = 2
        self.is_engram_module: bool = True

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
        for leaf in (self.embeddings_u, self.embeddings_v):
            leaf.engram_quant_bits = 4  # type: ignore[attr-defined]
            leaf.quant_bits = 4  # type: ignore[attr-defined]
            leaf.row_scale_bytes = 2  # type: ignore[attr-defined]

        # Independent deterministic prime families + avalanche mix multipliers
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

        # Reuse baseline gating, norms, and causal depthwise conv
        self.key_proj = orig.key_proj
        self.value_proj = orig.value_proj
        self.query_norm = orig.query_norm
        self.key_norm = orig.key_norm
        self.conv_norm = orig.conv_norm
        self.conv = orig.conv

        self._last_gate_mean: torch.Tensor | None = None
        self._last_gate_std: torch.Tensor | None = None
        self._last_indices: torch.Tensor | None = None
        self._last_uv_rms: torch.Tensor | None = None

    def packed_table_bytes(self) -> int:
        total_rows = self.num_tables * (self.table_size_u + self.table_size_v)
        return total_rows * (math.ceil(self.head_dim / 2) + self.row_scale_bytes)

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
    def pack_int4_tables(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Pack both `U` and `V` tables to `(uint8, bf16)` pairs for bit-exact inference audits."""
        return (
            _pack_int4_weight(self.embeddings_u.weight, eps=self.quant_eps),
            _pack_int4_weight(self.embeddings_v.weight, eps=self.quant_eps),
        )

    @torch.no_grad()
    def compute_hash_indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute independent deterministic `(idx_u, idx_v)` of shape `(B, T, num_tables, 2)`."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")

        bsz, seq_len = input_ids.shape
        tok_i64 = input_ids if input_ids.dtype == torch.int64 else input_ids.to(torch.int64)
        tokens = tok_i64 + 1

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

        # Quantize ONLY gathered rows (per-row op is bit-identical to full-table quant, ~7x faster!)
        u_q = int4_per_row_ste(self.embeddings_u(idx_u), eps=self.quant_eps)
        v_q = int4_per_row_ste(self.embeddings_v(idx_v), eps=self.quant_eps)

        target_dtype = (
            torch.get_autocast_dtype(hidden_states.device.type)
            if torch.is_autocast_enabled()
            else hidden_states.dtype
        )
        prod_fp = (u_q.float() * v_q.float()) * self.product_scale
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
# Experiment 2: Two-Stage INT4-PKM Engram + Causal JEPA Query Alignment
# ---------------------------------------------------------------------------


def _solve_int4_pkm_budget(
    *,
    baseline_table_bytes: int,
    hidden_size: int,
    head_dim: int,
    num_tables: int,
    num_ngram_tables: int,
    num_latent_heads: int,
    preferred_subkey_dim: int = 16,
) -> tuple[int, int, int]:
    """Solve exact `(ngram_table_size, subkey_dim, codebook_size M)` strictly `<= baseline_table_bytes`.

    Both literal `ngram_embeddings` and semantic `latent_values` pack at INT4 + 2-byte BF16
    per-row scale (`int4_row_bytes = ceil(head_dim / 2) + 2`), while `latent_q_proj`, `latent_k1`,
    and `latent_k2` pack at BF16 (`2 B/param`).

    For the 40M config (`table_size=4096, head_dim=32, num_tables=8, hidden_size=512`):
    - Literal INT4 half: `4 * 14,563 * 18 = 1,048,536 B` (`58,252` physical literal slots)
    - Latent PKM half: `q_proj (131,072 B) + K1/K2 (14,336 B) + V (50,176 * 18 = 903,168 B)`
      `= 1,048,576 B` (`M = 224`, exact `50,176` semantic slots!)
    - Total: `2,097,112 <= 2,097,152 B` (`-40 B/layer`, `-160 B` across 4 layers!).
    """
    int4_row_bytes = math.ceil(head_dim / 2) + 2
    ngram_budget = (baseline_table_bytes * num_ngram_tables) // num_tables
    latent_budget = baseline_table_bytes - ngram_budget

    ngram_table_size = max(16, ngram_budget // (num_ngram_tables * int4_row_bytes))
    subkey_dim = min(preferred_subkey_dim, max(4, head_dim // 2))

    for _ in range(8):
        ngram_bytes = num_ngram_tables * ngram_table_size * int4_row_bytes
        q_proj_bytes = hidden_size * (num_latent_heads * 2 * subkey_dim) * 2
        avail_latent = min(latent_budget, baseline_table_bytes - ngram_bytes) - q_proj_bytes
        if avail_latent >= int4_row_bytes * 16 + (4 * subkey_dim) * 4:
            # Solve: int4_row_bytes * M^2 + (4 * d_k) * M <= avail_latent
            b_lin = 4 * subkey_dim
            disc = b_lin * b_lin + 4 * int4_row_bytes * avail_latent
            m = (-b_lin + math.isqrt(disc)) // (2 * int4_row_bytes)
            while m >= 4 and (
                ngram_bytes + q_proj_bytes + b_lin * m + int4_row_bytes * m * m
                > baseline_table_bytes
            ):
                m -= 1
            if m >= 4:
                return ngram_table_size, subkey_dim, m
        if subkey_dim > 2:
            subkey_dim = max(2, subkey_dim // 2)
        else:
            ngram_table_size = max(16, ngram_table_size // 2)

    raise ValueError(
        "Engram baseline byte budget too small for TwoStageInt4PKMEngram "
        f"(baseline_table_bytes={baseline_table_bytes}, hidden_size={hidden_size})."
    )


class TwoStageInt4PKMEngram(nn.Module):
    """Iso-byte Two-Stage Warm-Started INT4 Literal N-Gram + INT4 Semantic PKM Engram.

    Implements the full 4-part cure for Round-1 `a3` cold-start & dead-codebook drift:
    1. INT4-STE on both literal N-gram (`58,252` slots/layer) and semantic PKM values
       (`M=224 -> 50,176` slots/layer) strictly within `-160 B` of BF16 baseline.
    2. Stage 1A (`1..150`): PKM bypassed (`_latent_scale=0.0`), 100% literal N-gram (`drop=0.0`).
    3. Stage 1B (`151..350`): PKM output still bypassed (`_latent_scale=0.0`), while detached
       queries `(q1, q2)` train via JEPA query alignment + VICReg spread and fill a strided
       reservoir (`steps 335..350`) for 1-shot deterministic spherical K-Means cone-seeding
       at `step == 350`.
    4. Stage 2 (`351..end`): `_latent_scale` smoothly ramps `0 -> 1` over `100` steps with
       sharpened PKM softmax (`tau=0.35`), gentle training-only `ngram_drop = 0.15 * scale`
       (`0.0` in eval!), and live `x_norm` JEPA query co-adaptation.
    """

    def __init__(
        self,
        orig: EngramTable,
        *,
        top_k: int = 8,
        pkm_temperature: float = 0.35,
        max_ngram_drop_prob: float = 0.15,
        prealign_start: int = 150,
        cone_seed_start: int = 335,
        stage1_steps: int = 350,
        ramp_steps: int = 100,
        reservoir_per_step: int = 256,
        reservoir_max_rows: int = 4096,
        quant_eps: float = 1e-6,
        rms_norm_eps: float = 1e-6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if orig.num_tables < 2:
            raise ValueError(
                f"TwoStageInt4PKMEngram requires num_tables >= 2 to split heads, got {orig.num_tables}"
            )

        self.hidden_size = orig.hidden_size
        self.head_dim = orig.head_dim
        self.num_tables = orig.num_tables
        self.engram_dim = orig.engram_dim
        self.conv_kernel_size = orig.conv_kernel_size
        self.quant_eps = float(quant_eps)
        self.rms_norm_eps = float(rms_norm_eps)
        self.pkm_temperature = float(pkm_temperature)
        self.max_ngram_drop_prob = float(max_ngram_drop_prob)
        self.prealign_start = int(prealign_start)
        self.cone_seed_start = int(cone_seed_start)
        self.stage1_steps = int(stage1_steps)
        self.ramp_steps = max(1, int(ramp_steps))
        self.reservoir_per_step = int(reservoir_per_step)
        self.reservoir_max_rows = int(reservoir_max_rows)
        self._init_seed = int(seed)

        # 50/50 head split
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

        baseline_table_bytes = int(orig.embeddings.weight.numel()) * 2
        self.table_size, self.subkey_dim, self.codebook_size = _solve_int4_pkm_budget(
            baseline_table_bytes=baseline_table_bytes,
            hidden_size=self.hidden_size,
            head_dim=self.head_dim,
            num_tables=self.num_tables,
            num_ngram_tables=self.num_ngram_tables,
            num_latent_heads=self.num_latent_heads,
            preferred_subkey_dim=16,
        )
        self.latent_q_dim = self.num_latent_heads * 2 * self.subkey_dim
        self.num_latent_slots = self.codebook_size * self.codebook_size
        self.row_packed_bytes = math.ceil(self.head_dim / 2) + 2
        self.top_k = min(int(top_k), self.codebook_size)
        self.k_cand = self.top_k

        # Self-describing packed-byte metadata for harness audits
        self.engram_dtype: str = "int4"
        self.engram_quant_bits: int = 4
        self.row_scale_bytes: int = 2
        self.is_engram_module: bool = True

        device = orig.embeddings.weight.device
        dtype = orig.embeddings.weight.dtype

        # 1) Literal INT4-STE N-gram branch
        self.ngram_embeddings = nn.Embedding(
            self.num_ngram_tables * self.table_size, self.head_dim, device=device, dtype=dtype
        )
        _init_normal_deterministic_(self.ngram_embeddings.weight, std=0.02, seed=seed)
        self.ngram_embeddings.engram_quant_bits = 4  # type: ignore[attr-defined]
        self.ngram_embeddings.quant_bits = 4  # type: ignore[attr-defined]
        self.ngram_embeddings.row_scale_bytes = 2  # type: ignore[attr-defined]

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

        # 2) Semantic INT4-STE Product-Key Memory branch (strictly pointwise/causal!)
        self.latent_q_proj = nn.Linear(
            self.hidden_size,
            self.latent_q_dim,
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
        self.latent_values.engram_quant_bits = 4  # type: ignore[attr-defined]
        self.latent_values.quant_bits = 4  # type: ignore[attr-defined]
        self.latent_values.row_scale_bytes = 2  # type: ignore[attr-defined]

        _init_normal_deterministic_(self.latent_q_proj.weight, std=0.02, seed=seed + 3_001)
        _init_normal_deterministic_(self.latent_k1, std=0.02, seed=seed + 6_007)
        _init_normal_deterministic_(self.latent_k2, std=0.02, seed=seed + 9_013)
        _init_normal_deterministic_(
            self.latent_values.weight, std=0.02 * math.sqrt(2.0), seed=seed + 12_017
        )

        # Split baseline key_proj/value_proj into independent branch projections (0 extra bytes!)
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

        # Dynamic two-stage schedule state (non-Module scalars/lists -> 0 B inference)
        self._current_step: int = 0
        self._latent_scale: float = 0.0
        self._capture_jepa_queries: bool = False
        self._detach_query_input: bool = True
        self._collect_seed_queries: bool = False
        self.ngram_drop_prob: float = 0.0

        # JEPA query hook output & cone-seeding reservoir (cleared in after_step)
        self._last_q_flat: torch.Tensor | None = None
        self._seed_q1_buf: list[torch.Tensor] = []
        self._seed_q2_buf: list[torch.Tensor] = []
        self._seed_rows_collected: int = 0
        self._codebooks_seeded: bool = False
        self._cone_seed_k1_cos: float = 0.0
        self._cone_seed_k2_cos: float = 0.0

        # Non-blocking diagnostic tensors (no CUDA sync inside forward())
        self._last_gate_mean: torch.Tensor | None = None
        self._last_gate_std: torch.Tensor | None = None
        self._last_ngram_gate_mean: torch.Tensor | None = None
        self._last_latent_gate_mean: torch.Tensor | None = None
        self._last_ngram_indices: torch.Tensor | None = None
        self._last_latent_indices: torch.Tensor | None = None
        self._last_latent_entropy: torch.Tensor | None = None

    def set_stage_schedule(self, step: int) -> None:
        """Update two-stage PKM warm-start flags cleanly before each training step."""
        s = int(step)
        self._current_step = s
        if s <= self.stage1_steps:
            self._latent_scale = 0.0
            self._capture_jepa_queries = s > self.prealign_start
            self._detach_query_input = True
            self._collect_seed_queries = (self.cone_seed_start <= s <= self.stage1_steps) and (
                not self._codebooks_seeded
            )
            self.ngram_drop_prob = 0.0
        else:
            ramp = min(1.0, float(s - self.stage1_steps) / float(self.ramp_steps))
            self._latent_scale = ramp
            self._capture_jepa_queries = True
            self._detach_query_input = False
            self._collect_seed_queries = False
            self.ngram_drop_prob = self.max_ngram_drop_prob * ramp

    @torch.no_grad()
    def seed_codebooks_from_reservoir(self, *, num_iters: int = 5) -> bool:
        """Run 1-shot spherical K-Means cone-seeding on collected Stage-1B queries at step 350."""
        if not self._seed_q1_buf or not self._seed_q2_buf:
            return False

        q1_all = torch.cat(self._seed_q1_buf, dim=0)
        q2_all = torch.cat(self._seed_q2_buf, dim=0)
        self._seed_q1_buf.clear()
        self._seed_q2_buf.clear()

        c1, cos1 = spherical_kmeans_cone_seed(
            q1_all,
            self.codebook_size,
            num_iters=num_iters,
            target_rms=0.02,
            seed=self._init_seed + 41_117,
        )
        c2, cos2 = spherical_kmeans_cone_seed(
            q2_all,
            self.codebook_size,
            num_iters=num_iters,
            target_rms=0.02,
            seed=self._init_seed + 82_231,
        )

        self.latent_k1.data.copy_(c1.to(device=self.latent_k1.device, dtype=self.latent_k1.dtype))
        self.latent_k2.data.copy_(c2.to(device=self.latent_k2.device, dtype=self.latent_k2.dtype))
        self._codebooks_seeded = True
        self._cone_seed_k1_cos = float(cos1)
        self._cone_seed_k2_cos = float(cos2)
        return True

    def packed_table_bytes(self) -> int:
        ngram_bytes = (self.num_ngram_tables * self.table_size) * self.row_packed_bytes
        latent_val_bytes = self.num_latent_slots * self.row_packed_bytes
        bf16_router_bytes = (
            int(self.latent_q_proj.weight.numel())
            + int(self.latent_k1.numel())
            + int(self.latent_k2.numel())
        ) * 2
        return ngram_bytes + latent_val_bytes + bf16_router_bytes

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
    def pack_int4_tables(
        self,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Pack literal N-gram table & semantic PKM value table to INT4 `(uint8, bf16)` pairs."""
        return (
            _pack_int4_weight(self.ngram_embeddings.weight, eps=self.quant_eps),
            _pack_int4_weight(self.latent_values.weight, eps=self.quant_eps),
        )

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

    def _compute_subqueries(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal pointwise projection into unit-RMS sub-queries `(q1, q2)`."""
        bsz, seq_len, _ = hidden_states.shape
        d_k = self.subkey_dim
        x_in = (
            hidden_states.detach()
            if (self.training and self._detach_query_input)
            else hidden_states
        )
        x_norm = F.rms_norm(x_in, (self.hidden_size,), weight=None, eps=self.rms_norm_eps)
        if not torch.is_autocast_enabled() and x_norm.dtype != self.latent_q_proj.weight.dtype:
            x_norm = x_norm.to(self.latent_q_proj.weight.dtype)

        q = self.latent_q_proj(x_norm).view(bsz, seq_len, self.num_latent_heads, 2, d_k)
        q1 = F.rms_norm(q[..., 0, :], (d_k,), weight=None, eps=self.rms_norm_eps)
        q2 = F.rms_norm(q[..., 1, :], (d_k,), weight=None, eps=self.rms_norm_eps)

        if self.training and torch.is_grad_enabled() and self._capture_jepa_queries:
            self._last_q_flat = torch.cat([q1, q2], dim=-1).reshape(bsz, seq_len, self.latent_q_dim)

        if (
            self.training
            and self._collect_seed_queries
            and self._seed_rows_collected < self.reservoir_max_rows
            and not torch.compiler.is_compiling()
        ):
            with torch.no_grad():
                q1_flat = q1.detach().float().reshape(-1, d_k)
                q2_flat = q2.detach().float().reshape(-1, d_k)
                n_avail = int(q1_flat.shape[0])
                budget = min(
                    self.reservoir_per_step,
                    self.reservoir_max_rows - self._seed_rows_collected,
                    n_avail,
                )
                if budget > 0:
                    stride = max(1, n_avail // budget)
                    s1 = q1_flat[::stride][:budget].clone()
                    s2 = q2_flat[::stride][:budget].clone()
                    self._seed_q1_buf.append(s1)
                    self._seed_q2_buf.append(s2)
                    self._seed_rows_collected += int(s1.shape[0])

        return q1, q2

    def _query_latent_memory(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Strictly causal pointwise Product-Key Top-K INT4-STE lookup (short-circuits in Stage 1)."""
        need_pkm_out = self._latent_scale > 0.0
        need_jepa_q = self.training and self._capture_jepa_queries

        if not need_pkm_out and not need_jepa_q:
            return None

        q1, q2 = self._compute_subqueries(hidden_states)
        if not need_pkm_out:
            return None

        bsz, seq_len, _ = hidden_states.shape
        d_k = self.subkey_dim
        m = self.codebook_size
        k_cand = self.k_cand
        top_k = self.top_k

        k1_w = self.latent_k1 if self.latent_k1.dtype == q1.dtype else self.latent_k1.to(q1.dtype)
        k2_w = self.latent_k2 if self.latent_k2.dtype == q2.dtype else self.latent_k2.to(q2.dtype)
        k1 = F.rms_norm(k1_w, (d_k,), weight=None, eps=self.rms_norm_eps)
        k2 = F.rms_norm(k2_w, (d_k,), weight=None, eps=self.rms_norm_eps)

        inv_sqrt_dk = 1.0 / math.sqrt(float(d_k))
        s1 = torch.matmul(q1, k1.t()) * inv_sqrt_dk  # (B, T, H_lat, M)
        s2 = torch.matmul(q2, k2.t()) * inv_sqrt_dk  # (B, T, H_lat, M)

        top_s1, top_i1 = torch.topk(s1, k_cand, dim=-1)
        top_s2, top_i2 = torch.topk(s2, k_cand, dim=-1)

        cand_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).reshape(
            bsz, seq_len, self.num_latent_heads, k_cand * k_cand
        )
        cand_idx = (top_i1.unsqueeze(-1) * m + top_i2.unsqueeze(-2)).reshape(
            bsz, seq_len, self.num_latent_heads, k_cand * k_cand
        )

        final_scores, pos = torch.topk(cand_scores, top_k, dim=-1)
        final_idx = torch.gather(cand_idx, dim=-1, index=pos)

        # Sharpened softmax temperature (tau=0.35) breaks Round-1's flat 2.00 entropy!
        weights_fp = F.softmax(final_scores.float() / self.pkm_temperature, dim=-1)
        if not torch.compiler.is_compiling():
            with torch.no_grad():
                w_det = weights_fp.detach().clamp(min=1e-9)
                self._last_latent_entropy = -(w_det * w_det.log()).sum(dim=-1).mean()
                self._last_latent_indices = final_idx.detach()

        # Gather active INT4-STE semantic value rows only (~7x faster than full-table quant)
        raw_vals = self.latent_values(final_idx)  # (B, T, H_lat, top_k, head_dim)
        vals = int4_per_row_ste(raw_vals, eps=self.quant_eps)
        weights = weights_fp if weights_fp.dtype == vals.dtype else weights_fp.to(vals.dtype)
        latent_out = (weights.unsqueeze(-1) * vals).sum(dim=-2)  # (B, T, H_lat, head_dim)
        return latent_out.reshape(bsz, seq_len, self.latent_dim)

    def _compute_gated_values(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        target_dtype = (
            torch.get_autocast_dtype(hidden_states.device.type)
            if torch.is_autocast_enabled()
            else hidden_states.dtype
        )

        # 1) Literal INT4-STE N-gram branch (always active!)
        raw_ng = self.ngram_embeddings(indices)
        ngram_emb = int4_per_row_ste(raw_ng, eps=self.quant_eps).reshape(
            bsz, seq_len, self.ngram_dim
        )
        if not torch.is_autocast_enabled() and ngram_emb.dtype != target_dtype:
            ngram_emb = ngram_emb.to(target_dtype)
        if not torch.compiler.is_compiling():
            self._last_ngram_indices = indices.detach()

        k_ng = self.ngram_key_proj(ngram_emb)
        v_ng = self.ngram_value_proj(ngram_emb)
        q_norm = self.query_norm(hidden_states)
        k_ng_norm = self.key_norm(k_ng)

        inv_sqrt_d = 1.0 / math.sqrt(self.hidden_size)
        dot_ng = (q_norm * k_ng_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate_ng_fp = torch.sigmoid(dot_ng * inv_sqrt_d)

        # 2) Semantic PKM branch (Stage 1A bypassed, Stage 1B query-only, Stage 2 ramped active!)
        latent_emb = self._query_latent_memory(hidden_states)

        if latent_emb is None:
            if not torch.compiler.is_compiling():
                with torch.no_grad():
                    g_det = gate_ng_fp.detach()
                    self._last_gate_mean = g_det.mean()
                    self._last_gate_std = (
                        g_det.std(unbiased=False)
                        if g_det.numel() > 1
                        else torch.zeros((), device=g_det.device)
                    )
                    self._last_ngram_gate_mean = g_det.mean()
            gate_ng = gate_ng_fp if gate_ng_fp.dtype == v_ng.dtype else gate_ng_fp.to(v_ng.dtype)
            return gate_ng * v_ng

        if not torch.is_autocast_enabled() and latent_emb.dtype != target_dtype:
            latent_emb = latent_emb.to(target_dtype)

        k_lt = self.latent_key_proj(latent_emb)
        v_lt = self.latent_value_proj(latent_emb)
        k_lt_norm = self.key_norm(k_lt)

        dot_lt = (q_norm * k_lt_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate_lt_fp = torch.sigmoid(dot_lt * inv_sqrt_d)

        if not torch.compiler.is_compiling():
            with torch.no_grad():
                g_ng_det = gate_ng_fp.detach()
                g_lt_det = gate_lt_fp.detach()
                combined = 0.5 * (g_ng_det + g_lt_det)
                self._last_gate_mean = combined.mean()
                self._last_gate_std = (
                    combined.std(unbiased=False)
                    if combined.numel() > 1
                    else torch.zeros((), device=combined.device)
                )
                self._last_ngram_gate_mean = g_ng_det.mean()
                self._last_latent_gate_mean = g_lt_det.mean()

        if self.training and self.ngram_drop_prob > 0.0:
            keep_mask = (
                torch.rand((bsz, seq_len, 1), device=gate_ng_fp.device, dtype=torch.float32)
                >= self.ngram_drop_prob
            ).to(gate_ng_fp.dtype)
            gate_ng_fp = gate_ng_fp * keep_mask

        eff_gate_lt_fp = gate_lt_fp * float(self._latent_scale)
        gate_ng = gate_ng_fp if gate_ng_fp.dtype == v_ng.dtype else gate_ng_fp.to(v_ng.dtype)
        gate_lt = (
            eff_gate_lt_fp if eff_gate_lt_fp.dtype == v_lt.dtype else eff_gate_lt_fp.to(v_lt.dtype)
        )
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
# Training-Only JEPA Query-Aligner (0.0000 MiB Inference Bytes)
# ---------------------------------------------------------------------------


class PKMJEPAQueryAligner(nn.Module):
    """Training-only Backbone Causal JEPA + Per-Layer PKM Query-Alignment Probes (0 B inf)."""

    training_only_for_inference: bool = True
    _is_training_only: bool = True

    def __init__(
        self,
        hidden_size: int,
        pkm_q_dims: list[int],
        *,
        bottleneck_dim: int = 256,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.training_only_for_inference = True
        self._is_training_only = True
        self.backbone_pred = CausalJEPAPredictor(
            hidden_size, bottleneck_dim=bottleneck_dim, eps=eps
        )
        self.q_probes = nn.ModuleList(
            [nn.Linear(int(qd), int(hidden_size), bias=True) for qd in pkm_q_dims]
        )
        for probe in self.q_probes:
            nn.init.normal_(probe.weight, mean=0.0, std=1.0 / math.sqrt(float(probe.in_features)))
            nn.init.zeros_(probe.bias)
        for sub in self.modules():
            sub.training_only_for_inference = True  # type: ignore[attr-defined]
            sub._is_training_only = True  # type: ignore[attr-defined]


def compute_pkm_jepa_aux_loss(
    aligner: PKMJEPAQueryAligner,
    h_norm: torch.Tensor,
    pkm_q_flats: list[torch.Tensor | None],
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    eos_token_id: int | None,
    step: int,
    *,
    horizon: int = 4,
    jepa_weight: float = 0.10,
    jepa_warmup: int = 50,
    pkm_align_weight_s1: float = 0.05,
    pkm_align_weight_s2: float = 0.04,
    prealign_start: int = 150,
    stage1_steps: int = 350,
    ignore_index: int = -100,
    diag_every_steps: int = 25,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor | None]:
    """Compute Backbone Causal JEPA + Per-Layer PKM Query Alignment + VICReg spread.

    Strictly causal (``h_t`` / ``q_t`` depend only on ``<= t``; targets are strictly stop-grad
    in-document future means). Periodic diagnostics keep per-step GPU syncs to zero on 96% of steps.
    """
    target_len = int(input_ids.shape[1])
    if target_len < 2:
        return h_norm.sum() * 0.0, {}, None

    h_target = h_norm[:, -target_len:, :]
    doc_ids = compute_document_ids(
        input_ids, labels, eos_token_id=eos_token_id, ignore_index=ignore_index
    )
    valid_anchors, targets_flat, _ = build_causal_jepa_targets(
        h_target, doc_ids, horizon=horizon
    )
    if targets_flat.shape[0] == 0:
        return h_norm.sum() * 0.0, {}, None

    record_stats = (
        (step <= 2)
        or (step == prealign_start + 1)
        or (step == stage1_steps + 1)
        or (diag_every_steps > 0 and (step % diag_every_steps == 0))
    )

    # 1) Backbone Causal JEPA (steps 1..end)
    anchor_h = h_target[:, :-1, :][valid_anchors]
    pred_h = aligner.backbone_pred(anchor_h)
    raw_bb, bb_stats = _compute_vicreg_jepa_loss_fast(
        pred_h,
        targets_flat,
        var_weight=0.15,
        cov_weight=0.25,
        record_stats=record_stats,
    )
    eff_jepa_w = float(jepa_weight) * min(1.0, float(max(1, step)) / float(max(1, jepa_warmup)))
    total_aux = raw_bb * eff_jepa_w

    # 2) Per-Layer PKM Query Alignment + Direct Query-Space VICReg Spread (steps > prealign_start)
    pkm_losses: list[torch.Tensor] = []
    pkm_cos_vals: list[float] = []
    if step > prealign_start:
        for probe, q_flat in zip(aligner.q_probes, pkm_q_flats):
            if q_flat is None:
                continue
            q_tgt = q_flat[:, -target_len:, :][:, :-1, :][valid_anchors]
            if not torch.is_autocast_enabled() and q_tgt.dtype != probe.weight.dtype:
                q_tgt = q_tgt.to(probe.weight.dtype)
            q_pred = probe(q_tgt).float()
            cos_q = F.cosine_similarity(q_pred, targets_flat, dim=-1, eps=1e-6)
            l_cos_q = (1.0 - cos_q).mean()

            q_fp = q_tgt.float()
            if q_fp.shape[0] >= 2 and q_fp.shape[1] >= 2:
                q_c = q_fp - q_fp.mean(dim=0, keepdim=True)
                q_std = torch.sqrt(q_c.pow(2).mean(dim=0) + 1e-4)
                l_var_q = F.relu(1.0 - q_std).mean()
                q_cov = (q_c.t() @ q_c) / float(q_fp.shape[0] - 1)
                qd = q_fp.shape[1]
                l_cov_q = (q_cov.pow(2).sum() - q_cov.diagonal().pow(2).sum()) / float(
                    qd * max(1, qd - 1)
                )
            else:
                l_var_q = q_fp.new_zeros(())
                l_cov_q = q_fp.new_zeros(())

            pkm_losses.append(l_cos_q + 0.15 * l_var_q + 0.25 * l_cov_q)
            if record_stats:
                pkm_cos_vals.append(float(cos_q.detach().mean().item()))

        if pkm_losses:
            ramp = min(1.0, float(step - prealign_start) / 50.0)
            w_pkm = (
                float(pkm_align_weight_s1) if step <= stage1_steps else float(pkm_align_weight_s2)
            ) * ramp
            total_aux = total_aux + torch.stack(pkm_losses).mean() * w_pkm

    diag: dict[str, float] = {}
    h_cov_cpu: torch.Tensor | None = None
    if record_stats:
        diag["jepa_cos_sim"] = bb_stats.get("cos_sim", 0.0)
        diag["jepa_pred_std_mean"] = bb_stats.get("pred_std_mean", 0.0)
        diag["jepa_aux_loss_last"] = float(total_aux.detach().item())
        if pkm_cos_vals:
            diag["pkm_jepa_q_cos_sim"] = sum(pkm_cos_vals) / len(pkm_cos_vals)
        with torch.no_grad():
            h_flat = anchor_h.detach().float()
            if h_flat.shape[0] >= 2:
                h_c = h_flat - h_flat.mean(dim=0, keepdim=True)
                h_cov_cpu = ((h_c.t() @ h_c) / float(h_flat.shape[0] - 1)).detach().cpu()

    return total_aux, diag, h_cov_cpu


@dataclass
class _R4BTwoStagePKMJEPAState:
    horizon: int = 4
    jepa_weight: float = 0.10
    jepa_warmup: int = 50
    pkm_align_weight_s1: float = 0.05
    pkm_align_weight_s2: float = 0.04
    prealign_start: int = 150
    cone_seed_start: int = 335
    stage1_steps: int = 350
    ramp_steps: int = 100
    hook_handles: list[Any] = field(default_factory=list)
    captured_h_norm: torch.Tensor | None = None
    last_h_cov_cpu: torch.Tensor | None = None
    steps_seen: int = 0
    cone_seeded_at_step: int = 0
    metrics: dict[str, float] = field(default_factory=dict)


def strip_r4b_training_only_modules(model: nn.Module) -> list[str]:
    """Remove training-only JEPA aligner & hooks for clean deployment (0 extra inference bytes)."""
    removed: list[str] = []
    state: _R4BTwoStagePKMJEPAState | None = getattr(model, "_r4b_pkm_jepa_state", None)
    if state is not None:
        for h in state.hook_handles:
            h.remove()
        delattr(model, "_r4b_pkm_jepa_state")
        removed.append("_r4b_pkm_jepa_state")
    if hasattr(model, "_train_only_r4b_jepa_aligner"):
        delattr(model, "_train_only_r4b_jepa_aligner")
        removed.append("_train_only_r4b_jepa_aligner")
    return removed


# ---------------------------------------------------------------------------
# Patchers, Hooks & Diagnostics for Both Track 4B Experiments
# ---------------------------------------------------------------------------


def _patch_engram_layers_r4b(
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
        "iso_byte_delta_bytes": patched_total_bytes - baseline_total_bytes,
        "iso_byte_ok": patched_total_bytes <= baseline_total_bytes,
        "virtual_slots_total": total_virtual_slots,
    }


def patch_r4b_hadamard_int4_muon(model: nn.Module, cfg: Any = None) -> dict[str, Any]:
    meta = _patch_engram_layers_r4b(
        model,
        cfg,
        lambda orig, _idx, seed: HadamardInt4STEEngram(orig, seed=seed),
        variant_name="r4b_hadamard_int4_muon",
    )
    setattr(model, "_muon_qat_mode", "b2_normuon_int8_sr")
    setattr(model, "_muon_qat_momentum_dtype", "int8")
    setattr(model, "_muon_qat_normuon", True)

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)
    return meta


def _after_step_r4b_hadamard_int4_muon(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    del batch, base_out, step
    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        tracker.clear_turn()


def patch_r4b_twostage_pkm_jepa_muon(
    model: nn.Module,
    cfg: Any = None,
    *,
    prealign_start: int = 150,
    cone_seed_start: int = 335,
    stage1_steps: int = 350,
    ramp_steps: int = 100,
    horizon: int = 4,
    jepa_weight: float = 0.10,
    jepa_warmup: int = 50,
    pkm_align_weight_s1: float = 0.05,
    pkm_align_weight_s2: float = 0.04,
) -> dict[str, Any]:
    if not hasattr(model, "norm"):
        raise ValueError("r4b_twostage_pkm_jepa_muon requires model.norm.")

    rms_eps = 1e-6
    if cfg is not None:
        m_cfg = getattr(cfg, "model", cfg)
        rms_eps = float(getattr(m_cfg, "rms_norm_eps", 1e-6))

    meta = _patch_engram_layers_r4b(
        model,
        cfg,
        lambda orig, _idx, seed: TwoStageInt4PKMEngram(
            orig,
            prealign_start=prealign_start,
            cone_seed_start=cone_seed_start,
            stage1_steps=stage1_steps,
            ramp_steps=ramp_steps,
            rms_norm_eps=rms_eps,
            seed=seed,
        ),
        variant_name="r4b_twostage_pkm_jepa_muon",
    )

    pkm_mods = [
        mod for _, mod in _iter_engram_layers(model) if isinstance(mod, TwoStageInt4PKMEngram)
    ]
    pkm_q_dims = [mod.latent_q_dim for mod in pkm_mods]

    hidden_size = int(
        getattr(getattr(model, "cfg", None), "hidden_size", model.norm.weight.numel())
    )
    bottleneck_dim = min(256, max(32, hidden_size // 2))
    aligner = PKMJEPAQueryAligner(
        hidden_size=hidden_size,
        pkm_q_dims=pkm_q_dims,
        bottleneck_dim=bottleneck_dim,
        eps=rms_eps,
    )
    ref_param = next(model.parameters(), None)
    if ref_param is not None:
        aligner.to(device=ref_param.device, dtype=ref_param.dtype)

    # Clean up any prior state before attaching fresh hook
    strip_r4b_training_only_modules(model)
    setattr(model, "_train_only_r4b_jepa_aligner", aligner)

    state = _R4BTwoStagePKMJEPAState(
        horizon=int(horizon),
        jepa_weight=float(jepa_weight),
        jepa_warmup=int(jepa_warmup),
        pkm_align_weight_s1=float(pkm_align_weight_s1),
        pkm_align_weight_s2=float(pkm_align_weight_s2),
        prealign_start=int(prealign_start),
        cone_seed_start=int(cone_seed_start),
        stage1_steps=int(stage1_steps),
        ramp_steps=int(ramp_steps),
    )

    def _hook_norm(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        if model.training and torch.is_grad_enabled():
            tensor_out = out[0] if isinstance(out, tuple) else out
            if isinstance(tensor_out, torch.Tensor):
                state.captured_h_norm = tensor_out

    state.hook_handles.append(model.norm.register_forward_hook(_hook_norm))
    setattr(model, "_r4b_pkm_jepa_state", state)

    setattr(model, "_muon_qat_mode", "b2_normuon_int8_sr")
    setattr(model, "_muon_qat_momentum_dtype", "int8")
    setattr(model, "_muon_qat_normuon", True)

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)

    train_only_params = sum(int(p.numel()) for p in aligner.parameters())
    meta["training_only_jepa_params"] = train_only_params
    meta["pkm_codebook_size"] = pkm_mods[0].codebook_size if pkm_mods else 0
    meta["pkm_semantic_slots_per_layer"] = pkm_mods[0].num_latent_slots if pkm_mods else 0
    meta["stage1_steps"] = int(stage1_steps)
    meta["prealign_start"] = int(prealign_start)
    return meta


def _transform_batch_r4b_twostage_pkm_jepa(
    batch: dict[str, Any],
    step: int,
    model: nn.Module,
) -> dict[str, Any]:
    """Update two-stage PKM schedule before forward without mutating tokens or labels."""
    for _, mod in _iter_engram_layers(model):
        if isinstance(mod, TwoStageInt4PKMEngram):
            mod._last_q_flat = None
            mod.set_stage_schedule(step)
    return batch


def _compute_loss_r4b_twostage_pkm_jepa(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    base_loss = base_out["loss"]
    aux_model = base_out.get("aux_loss")
    if aux_model is not None:
        base_loss = base_loss + aux_model

    state: _R4BTwoStagePKMJEPAState | None = getattr(model, "_r4b_pkm_jepa_state", None)
    aligner: PKMJEPAQueryAligner | None = getattr(model, "_train_only_r4b_jepa_aligner", None)
    if state is None or aligner is None:
        return base_loss

    h_norm = state.captured_h_norm
    state.captured_h_norm = None

    pkm_q_flats: list[torch.Tensor | None] = []
    for _, mod in _iter_engram_layers(model):
        if isinstance(mod, TwoStageInt4PKMEngram):
            pkm_q_flats.append(mod._last_q_flat)
            mod._last_q_flat = None

    if not model.training or not torch.is_grad_enabled() or h_norm is None:
        return base_loss

    input_ids = batch["input_ids"]
    labels = batch.get("labels", input_ids)
    if labels is None:
        labels = input_ids
    if input_ids.device != h_norm.device:
        input_ids = input_ids.to(h_norm.device)
    if labels.device != h_norm.device:
        labels = labels.to(h_norm.device)
    ignore_index = int(batch.get("ignore_index", -100))

    eos_raw = batch.get("eos_token_id")
    if eos_raw is not None:
        eos_id: int | None = int(eos_raw.item()) if isinstance(eos_raw, torch.Tensor) else int(eos_raw)
    else:
        cfg = getattr(model, "cfg", None)
        eos_id = 151643 if (cfg is not None and getattr(cfg, "vocab_size", None) == 151936) else None

    jepa_aux, diag, h_cov_cpu = compute_pkm_jepa_aux_loss(
        aligner,
        h_norm,
        pkm_q_flats,
        input_ids,
        labels,
        eos_id,
        step,
        horizon=state.horizon,
        jepa_weight=state.jepa_weight,
        jepa_warmup=state.jepa_warmup,
        pkm_align_weight_s1=state.pkm_align_weight_s1,
        pkm_align_weight_s2=state.pkm_align_weight_s2,
        prealign_start=state.prealign_start,
        stage1_steps=state.stage1_steps,
        ignore_index=ignore_index,
        diag_every_steps=25,
    )

    state.steps_seen += 1
    if diag:
        state.metrics.update(diag)
    if h_cov_cpu is not None:
        state.last_h_cov_cpu = h_cov_cpu

    return base_loss + jepa_aux.to(base_loss.dtype)


def _after_step_r4b_twostage_pkm_jepa(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    del batch, base_out
    state: _R4BTwoStagePKMJEPAState | None = getattr(model, "_r4b_pkm_jepa_state", None)
    if state is not None:
        state.captured_h_norm = None

    # 1-shot deterministic spherical K-Means cone-seeding at the end of Stage 1 (step == 350)
    if state is not None and int(step) == state.stage1_steps and state.cone_seeded_at_step == 0:
        seeded_any = False
        for _, mod in _iter_engram_layers(model):
            if isinstance(mod, TwoStageInt4PKMEngram):
                if mod.seed_codebooks_from_reservoir(num_iters=5):
                    seeded_any = True
        if seeded_any:
            state.cone_seeded_at_step = int(step)

    # Always release any stale graph references
    for _, mod in _iter_engram_layers(model):
        if isinstance(mod, TwoStageInt4PKMEngram):
            mod._last_q_flat = None

    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        tracker.clear_turn()


@torch.no_grad()
def collect_r4b_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect unified Track 4B Engram + JEPA + NorMuon + step-timing diagnostics."""
    diag: dict[str, float] = {}
    engram_layers = _iter_engram_layers(model)

    total_bytes = 0
    table_bytes = 0
    virtual_slots_total = 0
    gate_means: list[float] = []
    gate_stds: list[float] = []
    batch_unique_ratios: list[float] = []

    had_u_rms: list[float] = []
    had_v_rms: list[float] = []
    had_uv_rms: list[float] = []
    int4_scales: list[float] = []
    int4_zeros: list[float] = []
    int4_sats: list[float] = []

    lat_entropies: list[float] = []
    lat_slot_utils: list[float] = []
    lat_gate_means: list[float] = []
    ng_gate_means: list[float] = []
    lat_scales: list[float] = []
    cone_k1_cos: list[float] = []
    cone_k2_cos: list[float] = []
    cone_seeded_count = 0

    for _, mod in engram_layers:
        b = compute_module_engram_bytes(mod)
        total_bytes += b["total_bytes"]
        table_bytes += b["table_bytes"]
        if hasattr(mod, "virtual_slot_count"):
            virtual_slots_total += int(mod.virtual_slot_count())  # type: ignore[attr-defined]

        g_m = getattr(mod, "_last_gate_mean", None)
        g_s = getattr(mod, "_last_gate_std", None)
        if isinstance(g_m, torch.Tensor):
            gate_means.append(float(g_m.item()))
        if isinstance(g_s, torch.Tensor):
            gate_stds.append(float(g_s.item()))

        if isinstance(mod, HadamardInt4STEEngram):
            u_rms = float(mod.embeddings_u.weight.detach().float().pow(2).mean().sqrt().item())
            v_rms = float(mod.embeddings_v.weight.detach().float().pow(2).mean().sqrt().item())
            had_u_rms.append(u_rms)
            had_v_rms.append(v_rms)
            uv_rms = getattr(mod, "_last_uv_rms", None)
            if isinstance(uv_rms, torch.Tensor):
                had_uv_rms.append(float(uv_rms.item()))
            su, zu, satu = _int4_quant_stats(mod.embeddings_u.weight, eps=mod.quant_eps)
            sv, zv, satv = _int4_quant_stats(mod.embeddings_v.weight, eps=mod.quant_eps)
            int4_scales.append(0.5 * (su + sv))
            int4_zeros.append(0.5 * (zu + zv))
            int4_sats.append(0.5 * (satu + satv))

            last_idx = getattr(mod, "_last_indices", None)
            if isinstance(last_idx, torch.Tensor) and last_idx.numel() > 0:
                idx_u = last_idx[..., 0]
                idx_v = last_idx[..., 1]
                pair_keys = idx_u * (mod.num_tables * mod.table_size_v) + idx_v
                uniq = int(pair_keys.unique().numel())
                batch_unique_ratios.append(uniq / float(pair_keys.numel()))

        elif isinstance(mod, TwoStageInt4PKMEngram):
            s_ng, z_ng, sat_ng = _int4_quant_stats(mod.ngram_embeddings.weight, eps=mod.quant_eps)
            s_lt, z_lt, sat_lt = _int4_quant_stats(mod.latent_values.weight, eps=mod.quant_eps)
            int4_scales.append(0.5 * (s_ng + s_lt))
            int4_zeros.append(0.5 * (z_ng + z_lt))
            int4_sats.append(0.5 * (sat_ng + sat_lt))
            lat_scales.append(float(mod._latent_scale))
            if mod._codebooks_seeded:
                cone_seeded_count += 1
                cone_k1_cos.append(mod._cone_seed_k1_cos)
                cone_k2_cos.append(mod._cone_seed_k2_cos)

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

    n_layers = len(engram_layers)
    if n_layers > 0:
        diag["packed_engram_mb"] = round(total_bytes / (1024.0**2), 4)
        diag["packed_engram_table_mb"] = round(table_bytes / (1024.0**2), 4)
        diag["packed_engram_bytes"] = float(total_bytes)
        diag["engram_virtual_slots_total"] = float(virtual_slots_total)
        diag["engram_virtual_slots_per_layer"] = float(virtual_slots_total) / float(n_layers)
    if gate_means:
        diag["engram_gate_alpha_mean"] = round(sum(gate_means) / len(gate_means), 5)
    if gate_stds:
        diag["engram_gate_alpha_std"] = round(sum(gate_stds) / len(gate_stds), 5)
    if batch_unique_ratios:
        diag["engram_batch_unique_slot_ratio"] = round(
            sum(batch_unique_ratios) / len(batch_unique_ratios), 5
        )

    if had_u_rms:
        diag["had_int4_u_rms"] = round(sum(had_u_rms) / len(had_u_rms), 5)
        diag["had_int4_v_rms"] = round(sum(had_v_rms) / len(had_v_rms), 5)
    if had_uv_rms:
        diag["had_int4_uv_rms"] = round(sum(had_uv_rms) / len(had_uv_rms), 5)
    if int4_scales:
        diag["int4_row_scale_mean"] = round(sum(int4_scales) / len(int4_scales), 6)
        diag["int4_zero_frac"] = round(sum(int4_zeros) / len(int4_zeros), 5)
        diag["int4_sat_frac"] = round(sum(int4_sats) / len(int4_sats), 5)

    if lat_scales:
        diag["pkm_latent_scale_last"] = round(sum(lat_scales) / len(lat_scales), 4)
        diag["pkm_codebooks_seeded_layers"] = float(cone_seeded_count)
    if cone_k1_cos:
        diag["pkm_cone_seed_k1_cos"] = round(sum(cone_k1_cos) / len(cone_k1_cos), 5)
        diag["pkm_cone_seed_k2_cos"] = round(sum(cone_k2_cos) / len(cone_k2_cos), 5)
    if lat_entropies:
        diag["latent_topk_entropy"] = round(sum(lat_entropies) / len(lat_entropies), 5)
    if lat_slot_utils:
        diag["latent_batch_slot_utilization"] = round(
            sum(lat_slot_utils) / len(lat_slot_utils), 5
        )
    if lat_gate_means:
        diag["latent_gate_alpha_mean"] = round(sum(lat_gate_means) / len(lat_gate_means), 5)
    if ng_gate_means:
        diag["ngram_gate_alpha_mean"] = round(sum(ng_gate_means) / len(ng_gate_means), 5)

    pkm_state: _R4BTwoStagePKMJEPAState | None = getattr(model, "_r4b_pkm_jepa_state", None)
    if pkm_state is not None:
        diag["r4b_jepa_steps_seen"] = float(pkm_state.steps_seen)
        diag["r4b_cone_seeded_step"] = float(pkm_state.cone_seeded_at_step)
        for k, v in pkm_state.metrics.items():
            diag[k] = round(float(v), 5)
        if pkm_state.last_h_cov_cpu is not None:
            diag["jepa_hidden_eff_rank"] = round(
                compute_shannon_effective_rank_from_cov(pkm_state.last_h_cov_cpu), 3
            )

    # Merge NorMuon singular-rank + timing diagnostics (verified zero key overlap)
    diag.update(collect_muon_diagnostics(model))
    diag.update(_optimizer_runtime_diagnostics(model))
    return diag


# ---------------------------------------------------------------------------
# ExperimentSpec Registry
# ---------------------------------------------------------------------------


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the 2 Track 4B frontier Engram experiments."""
    specs = [
        ExperimentSpec(
            name="r4b_hadamard_int4_muon",
            track=TRACK_NAME,
            description=(
                "Iso-byte 424M-slot Coprime Hadamard-Product (7281x7282) x INT4-STE Engram "
                "(-320 B vs baseline, 18 B/row) paired with fast/compiled b2_normuon_int8_sr."
            ),
            patch_model=patch_r4b_hadamard_int4_muon,
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=None,
            collect_diagnostics=collect_r4b_diagnostics,
            transform_batch=None,
            after_step=_after_step_r4b_hadamard_int4_muon,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="r4b_twostage_pkm_jepa_muon",
            track=TRACK_NAME,
            description=(
                "Iso-byte Two-Stage Warm-Started INT4 PKM-Engram (50,176 semantic + 58,252 literal "
                "slots, -160 B vs baseline; bypassed until step 350 with JEPA query pre-alignment "
                "+ spherical K-Means cone-seeding + tau=0.35) + fast b2_normuon_int8_sr."
            ),
            patch_model=patch_r4b_twostage_pkm_jepa_muon,
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=_compute_loss_r4b_twostage_pkm_jepa,
            collect_diagnostics=collect_r4b_diagnostics,
            transform_batch=_transform_batch_r4b_twostage_pkm_jepa,
            after_step=_after_step_r4b_twostage_pkm_jepa,
            needs_logits=False,
        ),
    ]
    return {s.name: s for s in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "HadamardInt4STEEngram",
    "PKMJEPAQueryAligner",
    "TwoStageInt4PKMEngram",
    "collect_r4b_diagnostics",
    "compute_pkm_jepa_aux_loss",
    "get_experiments",
    "patch_r4b_hadamard_int4_muon",
    "patch_r4b_twostage_pkm_jepa_muon",
    "spherical_kmeans_cone_seed",
    "strip_r4b_training_only_modules",
]
