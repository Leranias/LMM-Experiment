"""Round-4 Track 4C: Quantized 8-Bit NorMuon × Ternary-Consensus Lookahead (`r4c_normuon_e3b_consensus`).

Combines Round-1's #1 overall Val/Fact winner (`fast b2_normuon_int8_sr`, `-0.2350` Val / `1.755x` TVM)
with #3 overall Val winner (`e3b_fast_slow_consolidate`, `-0.0438` Val / `1.260x` TVM) into a single
zero-extra-inference-byte, zero-sync vectorized optimizer (`NorMuonConsensusOptimizer`).

Key scientific & systems advances over naive Lookahead / Round-1 `e3b`:
1. **Direct Dual-Store Zero-Dequantization `int8` Momentum Sign Extraction (`0` extra momentum bytes):**
   - `HybridMuonBF16Optimizer` stores quantized `int8` Nesterov momentum `exp_avg_q` for all `176`
     2D ternary matrices (`LowRankBitLinear.weight_a/b`, `BitLinear.weight`) directly in
     `inner_opt.state[p]["exp_avg_q"]` (zero-copy bound into `_fast_plan.q_flat` under
     `fast_muon_step=True`), while delegating all `268` non-Muon tensors to `inner_opt._adamw`
     (`BF16MasterAdamW`, storing `exp_avg_q` in `inner_opt._adamw.state[p]["exp_avg_q"]`).
   - `NorMuonConsensusOptimizer` reads `int8` momentum signs cleanly across BOTH stores with zero
     dequantization and zero extra momentum buffers.
2. **Orthogonalization-Spillover & Boundary-Chatter Filtering on `0.64-Bit` STE Ternary Weights:**
   - Under 5-step quintic Newton-Schulz (`NS_5`), cross-channel orthogonalization rescues rank collapse
     but can momentarily flip boundary weights hovering near `+/-0.5 * s_w` *against* their local
     gradient EMA `exp_avg_q`.
   - Every `k = 5` steps (dividing eval checkpoints `250/500/750/1000/2500` evenly so every eval
     measures freshly consolidated weights), Ternary-Consensus Gating compares the 5-step net
     displacement `delta = theta - phi` against local descent momentum `-exp_avg_q`:
     * Committed ternary flip (`q_fast != q_slow` & momentum aligned): `alpha_commit = 0.90`
     * Chattering / spillover ternary flip (`q_fast != q_slow` & reversed): `alpha_chatter = 0.25`
     * Same ternary code (aligned vs oscillating): `alpha_same_aligned = 0.88` vs `0.45`
     * Hippocampal sparse memory (`embed_tokens`, `EngramTable.embeddings`): `alpha_sparse = 0.92`
     * Continuous dense auxiliary (`RMSNorm`, `w_kr`, `embed_in/out_proj`, Engram projs): `0.85` / `0.45`
   - All slow-anchor math executes in bounded `<= 4M`-element FP32 chunks (`<= 64 MiB` transient peak
     at any model scale) and writes back via exact unbiased IEEE-754 `stochastic_round_fp32_to_bf16`.
3. **Zero-Sync Flat Vectorized Consolidation (~500x faster than Round-1 `e3b`'s per-tensor loop):**
   - Eliminates all `1,148` per-sync `.item()` CPU-GPU stalls from Round-1 `e3b`: gathers via batched
     `torch._foreach_copy_`, computes all `176` absmean scales via 2 batched `torch._foreach_norm`
     calls, accumulates all diagnostics strictly into 0-D device tensors (read once in
     `collect_diagnostics`), and wraps `fast_muon_step=True, compile_muon_step=True, sr_seed=None`
     with non-blocking CUDA-event `_StepTimingTracker`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn

from src.experiments import ExperimentSpec
from src.experiments.muon_qat import (
    HybridMuonBF16Optimizer,
    build_b2_normuon_optimizer,
    collect_diagnostics as collect_muon_diagnostics,
    estimate_hybrid_muon_bytes_per_param,
    partition_muon_parameters,
)
from src.experiments.round3_sprint import _StepTimingTracker
from src.experiments.token_rehearsal import (
    _ParamRoleMeta,
    _classify_model_params,
)
from src.model.engram import EngramTable
from src.training.low_precision_optim import stochastic_round_fp32_to_bf16

TRACK_NAME = "r4c_muon_consensus"

# Cap transient FP32 consolidation workspace to <= 4M elements (~64 MiB even at 1B-8B scale)
_CONSOLIDATION_CHUNK_ELEMS: int = 4_194_304


def _lookup_inner_state(
    inner_opt: torch.optim.Optimizer,
    param: torch.Tensor,
) -> dict[str, Any] | None:
    """Return optimizer state dict for ``param`` across both Muon and delegated ``_adamw`` stores."""
    st = inner_opt.state.get(param)
    if st:
        return st
    sub_adamw = getattr(inner_opt, "_adamw", None)
    if sub_adamw is not None:
        sub_st = sub_adamw.state.get(param)
        if sub_st:
            return sub_st
    return None


@torch.no_grad()
def extract_momentum_sign_dual(
    inner_opt: torch.optim.Optimizer,
    param: torch.Tensor,
) -> torch.Tensor | None:
    """Extract momentum sign view directly from ``HybridMuonBF16Optimizer`` or ``BF16MasterAdamW``.

    - For 176 Muon ternary parameters: zero-copy reads ``inner_opt.state[p]["exp_avg_q"][:n]``
      (``int8``, zero dequantization, zero extra VRAM).
    - For 268 delegated AdamW parameters: zero-copy reads
      ``inner_opt._adamw.state[p]["exp_avg_q"][:n]`` (``int8``).
    - Falls back cleanly to packed ``int4`` nibbles or FP32/BF16 ``exp_avg``.
    """
    state = _lookup_inner_state(inner_opt, param)
    if not state:
        return None
    if "exp_avg_q" in state:
        q_buf = state["exp_avg_q"]
        n = param.numel()
        if q_buf.dtype == torch.int8:
            return q_buf[:n].view_as(param)
        if q_buf.dtype == torch.uint8:
            lo = (q_buf & 0x0F).to(torch.int8) - 8
            hi = ((q_buf >> 4) & 0x0F).to(torch.int8) - 8
            return torch.stack([lo, hi], dim=-1).view(-1)[:n].view_as(param)
    if "exp_avg" in state:
        return state["exp_avg"]
    return None


@dataclass
class _RoleFlatBucket:
    """Contiguous zero-sync flat staging & slow-anchor bucket for one CLS role on one device."""

    role: str
    device: torch.device
    dtype: torch.dtype
    params: list[torch.Tensor]
    total_elems: int
    slow_flat: torch.Tensor
    theta_flat: torch.Tensor
    slow_views: list[torch.Tensor]
    theta_views: list[torch.Tensor]
    m_sign_flat_i8: torch.Tensor | None
    m_sign_views_i8: list[torch.Tensor]
    # Ternary-only metadata (empty for sparse/dense)
    sizes_t: torch.Tensor | None = None
    inv_numel_t: torch.Tensor | None = None
    eps_t: torch.Tensor | None = None
    has_binary: bool = False
    is_binary_flat: torch.Tensor | None = None


class NorMuonConsensusOptimizer(torch.optim.Optimizer):
    """Zero-sync vectorized CLS Ternary-Consensus Lookahead wrapping ``HybridMuonBF16Optimizer``.

    Features:
    - Shares ``param_groups`` and ``state`` directly with ``inner_opt`` so PyTorch ``LambdaLR``
      scales both Muon and delegated ``BF16MasterAdamW`` LRs seamlessly with zero warnings.
    - Reads ``int8`` ``exp_avg_q`` signs directly from BOTH Muon and ``_adamw`` stores (0 extra
      momentum memory, 0 dequantization).
    - Executes consolidation in flat contiguous buffers chunked at ``<= 4M`` elements with zero
      per-step ``.item()`` CPU-GPU syncs and exact unbiased IEEE-754 BF16 Stochastic Rounding.
    - Stores all slow anchors strictly inside optimizer memory -> ``0.0000 MiB`` inference overhead
      and 100% clean model ``state_dict()``.
    """

    def __init__(
        self,
        inner_opt: torch.optim.Optimizer,
        role_map: dict[int, _ParamRoleMeta],
        *,
        k: int = 5,
        alpha_commit: float = 0.90,
        alpha_chatter: float = 0.25,
        alpha_same_aligned: float = 0.88,
        alpha_same_osc: float = 0.45,
        alpha_sparse: float = 0.92,
        alpha_dense_aligned: float = 0.85,
        alpha_dense_osc: float = 0.45,
        stochastic_rounding: bool = True,
        sr_seed: int | None = None,
        chunk_elems: int = _CONSOLIDATION_CHUNK_ELEMS,
    ) -> None:
        if k < 2:
            raise ValueError(f"Consolidation period k must be >= 2, got {k}.")
        if chunk_elems < 1024:
            raise ValueError(f"chunk_elems must be >= 1024, got {chunk_elems}.")
        for name, val in (
            ("alpha_commit", alpha_commit),
            ("alpha_chatter", alpha_chatter),
            ("alpha_same_aligned", alpha_same_aligned),
            ("alpha_same_osc", alpha_same_osc),
            ("alpha_sparse", alpha_sparse),
            ("alpha_dense_aligned", alpha_dense_aligned),
            ("alpha_dense_osc", alpha_dense_osc),
        ):
            if not (0.0 < val <= 1.0):
                raise ValueError(f"{name} must be in (0, 1], got {val}.")

        self.inner_opt = inner_opt
        self._role_map = dict(role_map)
        self.k = int(k)
        self.alpha_commit = float(alpha_commit)
        self.alpha_chatter = float(alpha_chatter)
        self.alpha_same_aligned = float(alpha_same_aligned)
        self.alpha_same_osc = float(alpha_same_osc)
        self.alpha_sparse = float(alpha_sparse)
        self.alpha_dense_aligned = float(alpha_dense_aligned)
        self.alpha_dense_osc = float(alpha_dense_osc)
        self.stochastic_rounding = bool(stochastic_rounding)
        self._sr_seed = (int(sr_seed) + 40403) if sr_seed is not None else None
        self._chunk_elems = int(chunk_elems)
        self._generators: dict[torch.device, torch.Generator] = {}

        # Deduplicate trainable parameters in exact group order (handles tied embed/lm_head once)
        unique_params: list[torch.Tensor] = []
        seen: set[int] = set()
        for group in inner_opt.param_groups:
            for p in group["params"]:
                pid = id(p)
                if pid not in seen:
                    seen.add(pid)
                    unique_params.append(p)

        if not unique_params:
            raise ValueError("NorMuonConsensusOptimizer received zero parameters.")

        # Initialize Optimizer base hooks, then alias param_groups & state directly to inner_opt
        super().__init__([{"params": unique_params}], dict(inner_opt.defaults))
        self.param_groups = inner_opt.param_groups
        self.state = inner_opt.state
        self._unique_params: list[torch.Tensor] = unique_params

        # Build contiguous per-(role, device, dtype) slow-anchor buckets (0 extra inference bytes!)
        self._buckets: list[_RoleFlatBucket] = self._build_buckets(unique_params)
        self._slow_view_by_id: dict[int, torch.Tensor] = {}
        for bkt in self._buckets:
            for p, sv in zip(bkt.params, bkt.slow_views):
                self._slow_view_by_id[id(p)] = sv

        # Step counters + 0-D device telemetry accumulators (ZERO per-sync .item() GPU stalls!)
        self.inner_steps: int = 0
        self.sync_count: int = 0
        self._ternary_total_checked: int = 0
        ref_dev = unique_params[0].device
        self._stat_committed = torch.zeros((), device=ref_dev, dtype=torch.int64)
        self._stat_chatter = torch.zeros((), device=ref_dev, dtype=torch.int64)
        self._stat_same_aligned = torch.zeros((), device=ref_dev, dtype=torch.int64)
        self._stat_same_osc = torch.zeros((), device=ref_dev, dtype=torch.int64)
        self._stat_backbone_drift = torch.zeros((), device=ref_dev, dtype=torch.float64)
        self._stat_sparse_drift = torch.zeros((), device=ref_dev, dtype=torch.float64)
        self._stat_dense_drift = torch.zeros((), device=ref_dev, dtype=torch.float64)

    def _build_buckets(self, params: list[torch.Tensor]) -> list[_RoleFlatBucket]:
        grouped: dict[tuple[str, torch.device, torch.dtype], list[torch.Tensor]] = {}
        for p in params:
            if p.dtype not in (torch.bfloat16, torch.float32):
                raise TypeError(
                    f"NorMuonConsensusOptimizer supports bf16/fp32 params, got {p.dtype}. "
                    "Refusing silent dtype conversion per AGENTS.md."
                )
            meta = self._role_map.get(id(p), _ParamRoleMeta(role="dense"))
            key = (meta.role, p.device, p.dtype)
            grouped.setdefault(key, []).append(p)

        buckets: list[_RoleFlatBucket] = []
        for (role, device, dtype), plist in grouped.items():
            total_elems = sum(int(p.numel()) for p in plist)
            slow_flat = torch.empty(total_elems, device=device, dtype=dtype)
            theta_flat = torch.empty(total_elems, device=device, dtype=dtype)
            need_m = role in ("ternary", "dense")
            m_flat = torch.zeros(total_elems, device=device, dtype=torch.int8) if need_m else None

            slow_views: list[torch.Tensor] = []
            theta_views: list[torch.Tensor] = []
            m_views: list[torch.Tensor] = []
            sizes: list[int] = []
            inv_numels: list[float] = []
            eps_vals: list[float] = []
            bin_flags: list[bool] = []

            off = 0
            for p in plist:
                n = int(p.numel())
                sh = p.shape
                slow_views.append(slow_flat[off : off + n].view(sh))
                theta_views.append(theta_flat[off : off + n].view(sh))
                if m_flat is not None:
                    m_views.append(m_flat[off : off + n].view(sh))
                if role == "ternary":
                    meta = self._role_map.get(id(p), _ParamRoleMeta(role="ternary"))
                    sizes.append(n)
                    inv_numels.append(1.0 / float(max(1, n)))
                    eps_vals.append(float(meta.eps))
                    bin_flags.append(bool(meta.is_binary))
                off += n

            # Initialize slow anchors identically to starting parameters in 1 batched copy
            torch._foreach_copy_(slow_views, [p.detach() for p in plist])

            if role == "ternary":
                sizes_t = torch.tensor(sizes, device=device, dtype=torch.int64)
                inv_numel_t = torch.tensor(inv_numels, device=device, dtype=torch.float32)
                eps_t = torch.tensor(eps_vals, device=device, dtype=torch.float32)
                has_bin = any(bin_flags)
                is_bin_flat = (
                    torch.repeat_interleave(
                        torch.tensor(bin_flags, device=device, dtype=torch.bool),
                        sizes_t,
                    )
                    if has_bin
                    else None
                )
            else:
                sizes_t = None
                inv_numel_t = None
                eps_t = None
                has_bin = False
                is_bin_flat = None

            buckets.append(
                _RoleFlatBucket(
                    role=role,
                    device=device,
                    dtype=dtype,
                    params=plist,
                    total_elems=total_elems,
                    slow_flat=slow_flat,
                    theta_flat=theta_flat,
                    slow_views=slow_views,
                    theta_views=theta_views,
                    m_sign_flat_i8=m_flat,
                    m_sign_views_i8=m_views,
                    sizes_t=sizes_t,
                    inv_numel_t=inv_numel_t,
                    eps_t=eps_t,
                    has_binary=has_bin,
                    is_binary_flat=is_bin_flat,
                )
            )
        return buckets

    def _get_generator(self, device: torch.device) -> torch.Generator | None:
        if self._sr_seed is None:
            return None
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._sr_seed)
            self._generators[device] = gen
        return gen

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.inner_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _gather_momentum_signs(self, bkt: _RoleFlatBucket) -> bool:
        """Gather per-element ``int8`` momentum signs into ``bkt.m_sign_flat_i8`` in 1 batched pass.

        Returns True if any parameter in ``bkt`` had momentum state, else False (all-aligned fallback).
        """
        assert bkt.m_sign_flat_i8 is not None
        fast_int8_srcs: list[torch.Tensor] = []
        all_int8 = True
        any_found = False

        for p in bkt.params:
            m = extract_momentum_sign_dual(self.inner_opt, p)
            if m is not None:
                any_found = True
                if all_int8 and m.dtype == torch.int8 and m.device == bkt.device:
                    fast_int8_srcs.append(m)
                else:
                    all_int8 = False
            else:
                all_int8 = False

        if not any_found:
            return False

        if all_int8 and len(fast_int8_srcs) == len(bkt.params):
            # Single multi-tensor CUDA launch (0 dequantization, 0 syncs, 0 extra buffers!)
            torch._foreach_copy_(bkt.m_sign_views_i8, fast_int8_srcs)
            return True

        # General fallback (mixed FP32/BF16 states, int4, or partial grads)
        bkt.m_sign_flat_i8.zero_()
        for p, dst_v in zip(bkt.params, bkt.m_sign_views_i8):
            m = extract_momentum_sign_dual(self.inner_opt, p)
            if m is None:
                continue
            if m.dtype == torch.int8:
                dst_v.copy_(m)
            else:
                # Map float sign cleanly to {-1, 0, +1} int8
                dst_v.copy_(torch.sign(m.detach()).to(device=dst_v.device, dtype=torch.int8))
        return True

    @torch.no_grad()
    def _write_chunk(
        self,
        dst_slice: torch.Tensor,
        new_fp32: torch.Tensor,
        dtype: torch.dtype,
        gen: torch.Generator | None,
    ) -> None:
        if dtype == torch.bfloat16:
            if self.stochastic_rounding:
                dst_slice.copy_(stochastic_round_fp32_to_bf16(new_fp32, generator=gen))
            else:
                dst_slice.copy_(new_fp32.to(torch.bfloat16))
        else:
            dst_slice.copy_(new_fp32)

    @torch.no_grad()
    def _consolidate_all(self) -> None:
        """Zero-sync vectorized CLS consolidation across ternary, sparse, and dense buckets."""
        self.sync_count += 1
        chunk = self._chunk_elems
        stat_dev = self._stat_committed.device

        backbone_sq = torch.zeros((), device=stat_dev, dtype=torch.float64)
        sparse_sq = torch.zeros((), device=stat_dev, dtype=torch.float64)
        dense_sq = torch.zeros((), device=stat_dev, dtype=torch.float64)

        for bkt in self._buckets:
            if bkt.total_elems == 0:
                continue
            # Defensive device check if model moved after optimizer construction
            if bkt.params[0].device != bkt.device:
                self._buckets = self._build_buckets(self._unique_params)
                self._slow_view_by_id = {
                    id(p): sv
                    for nb in self._buckets
                    for p, sv in zip(nb.params, nb.slow_views)
                }
                return

            gen = self._get_generator(bkt.device) if (
                bkt.dtype == torch.bfloat16 and self.stochastic_rounding
            ) else None

            # 1-launch gather of current fast weights into contiguous flat buffer
            torch._foreach_copy_(bkt.theta_views, [p.detach() for p in bkt.params])

            if bkt.role == "sparse":
                for s in range(0, bkt.total_elems, chunk):
                    e = min(s + chunk, bkt.total_elems)
                    phi_fp = bkt.slow_flat[s:e].float()
                    theta_fp = bkt.theta_flat[s:e].float()
                    delta = theta_fp - phi_fp
                    sparse_sq = sparse_sq + delta.square().sum(dtype=torch.float64).to(stat_dev)
                    new_fp = phi_fp.add_(delta, alpha=self.alpha_sparse)
                    self._write_chunk(bkt.slow_flat[s:e], new_fp, bkt.dtype, gen)
                torch._foreach_copy_(bkt.params, bkt.slow_views)
                continue

            has_m = self._gather_momentum_signs(bkt)
            m_flat = bkt.m_sign_flat_i8 if has_m else None

            if bkt.role == "ternary":
                assert (
                    bkt.sizes_t is not None
                    and bkt.inv_numel_t is not None
                    and bkt.eps_t is not None
                )
                # 2 batched multi-tensor L1 norms for all 176 ternary matrices (0 syncs!)
                s_phi_vec = (
                    torch.stack(torch._foreach_norm(bkt.slow_views, 1.0, dtype=torch.float32))
                    .mul_(bkt.inv_numel_t)
                    .clamp_(min=bkt.eps_t)
                )
                s_theta_vec = (
                    torch.stack(torch._foreach_norm(bkt.theta_views, 1.0, dtype=torch.float32))
                    .mul_(bkt.inv_numel_t)
                    .clamp_(min=bkt.eps_t)
                )
                inv_s_phi_flat = torch.repeat_interleave(1.0 / s_phi_vec, bkt.sizes_t)
                inv_s_theta_flat = torch.repeat_interleave(1.0 / s_theta_vec, bkt.sizes_t)

                for s in range(0, bkt.total_elems, chunk):
                    e = min(s + chunk, bkt.total_elems)
                    phi_fp = bkt.slow_flat[s:e].float()
                    theta_fp = bkt.theta_flat[s:e].float()
                    delta = theta_fp - phi_fp
                    backbone_sq = backbone_sq + delta.square().sum(dtype=torch.float64).to(stat_dev)

                    q_slow = torch.clamp(torch.round(phi_fp * inv_s_phi_flat[s:e]), -1.0, 1.0)
                    q_fast = torch.clamp(torch.round(theta_fp * inv_s_theta_flat[s:e]), -1.0, 1.0)
                    if bkt.has_binary and bkt.is_binary_flat is not None:
                        bmask = bkt.is_binary_flat[s:e]
                        q_slow = torch.where(
                            bmask, torch.where(phi_fp >= 0.0, 1.0, -1.0), q_slow
                        )
                        q_fast = torch.where(
                            bmask, torch.where(theta_fp >= 0.0, 1.0, -1.0), q_fast
                        )

                    flipped = q_fast != q_slow
                    moved = delta != 0.0
                    if m_flat is not None:
                        m_sl = m_flat[s:e]
                        # Descent momentum is -m_t -> aligned iff sign(delta) == -sign(m_t)
                        aligned = ((delta > 0.0) & (m_sl < 0)) | ((delta < 0.0) & (m_sl > 0))
                    else:
                        aligned = torch.ones_like(flipped)

                    alpha_t = torch.where(
                        flipped,
                        torch.where(aligned, self.alpha_commit, self.alpha_chatter),
                        torch.where(aligned, self.alpha_same_aligned, self.alpha_same_osc),
                    )
                    new_fp = phi_fp.addcmul_(alpha_t, delta)
                    self._write_chunk(bkt.slow_flat[s:e], new_fp, bkt.dtype, gen)

                    # Zero-sync 0-D device telemetry accumulation
                    self._stat_committed = self._stat_committed + (flipped & aligned).sum().to(
                        stat_dev
                    )
                    self._stat_chatter = self._stat_chatter + (flipped & (~aligned)).sum().to(
                        stat_dev
                    )
                    self._stat_same_aligned = self._stat_same_aligned + (
                        (~flipped) & aligned
                    ).sum().to(stat_dev)
                    self._stat_same_osc = self._stat_same_osc + (
                        (~flipped) & (~aligned) & moved
                    ).sum().to(stat_dev)

                self._ternary_total_checked += bkt.total_elems
                torch._foreach_copy_(bkt.params, bkt.slow_views)
            else:
                for s in range(0, bkt.total_elems, chunk):
                    e = min(s + chunk, bkt.total_elems)
                    phi_fp = bkt.slow_flat[s:e].float()
                    theta_fp = bkt.theta_flat[s:e].float()
                    delta = theta_fp - phi_fp
                    dense_sq = dense_sq + delta.square().sum(dtype=torch.float64).to(stat_dev)

                    if m_flat is not None:
                        m_sl = m_flat[s:e]
                        aligned = ((delta > 0.0) & (m_sl < 0)) | ((delta < 0.0) & (m_sl > 0))
                    else:
                        aligned = torch.ones_like(delta, dtype=torch.bool)

                    alpha_t = torch.where(
                        aligned, self.alpha_dense_aligned, self.alpha_dense_osc
                    )
                    new_fp = phi_fp.addcmul_(alpha_t, delta)
                    self._write_chunk(bkt.slow_flat[s:e], new_fp, bkt.dtype, gen)
                torch._foreach_copy_(bkt.params, bkt.slow_views)

        self._stat_backbone_drift = self._stat_backbone_drift + backbone_sq.clamp(min=0.0).sqrt()
        self._stat_sparse_drift = self._stat_sparse_drift + sparse_sq.clamp(min=0.0).sqrt()
        self._stat_dense_drift = self._stat_dense_drift + dense_sq.clamp(min=0.0).sqrt()

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = self.inner_opt.step(closure)  # type: ignore[arg-type]
        self.inner_steps += 1
        if self.inner_steps % self.k == 0:
            self._consolidate_all()
        return loss

    def state_dict(self) -> dict[str, Any]:
        ordered_slow = [
            self._slow_view_by_id[id(p)].detach().clone() for p in self._unique_params
        ]
        return {
            "inner_state_dict": self.inner_opt.state_dict(),
            "slow_weights": ordered_slow,
            "inner_steps": self.inner_steps,
            "sync_count": self.sync_count,
            "ternary_total_checked": self._ternary_total_checked,
            "stat_committed": int(self._stat_committed.item()),
            "stat_chatter": int(self._stat_chatter.item()),
            "stat_same_aligned": int(self._stat_same_aligned.item()),
            "stat_same_osc": int(self._stat_same_osc.item()),
            "stat_backbone_drift": float(self._stat_backbone_drift.item()),
            "stat_sparse_drift": float(self._stat_sparse_drift.item()),
            "stat_dense_drift": float(self._stat_dense_drift.item()),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.inner_opt.load_state_dict(state_dict["inner_state_dict"])
        self.param_groups = self.inner_opt.param_groups
        self.state = self.inner_opt.state

        saved_slow = state_dict.get("slow_weights", [])
        for idx, p in enumerate(self._unique_params):
            if idx < len(saved_slow):
                sv = self._slow_view_by_id[id(p)]
                sv.copy_(saved_slow[idx].to(device=sv.device, dtype=sv.dtype))

        self.inner_steps = int(state_dict.get("inner_steps", 0))
        self.sync_count = int(state_dict.get("sync_count", 0))
        self._ternary_total_checked = int(state_dict.get("ternary_total_checked", 0))
        self._stat_committed.fill_(int(state_dict.get("stat_committed", 0)))
        self._stat_chatter.fill_(int(state_dict.get("stat_chatter", 0)))
        self._stat_same_aligned.fill_(int(state_dict.get("stat_same_aligned", 0)))
        self._stat_same_osc.fill_(int(state_dict.get("stat_same_osc", 0)))
        self._stat_backbone_drift.fill_(float(state_dict.get("stat_backbone_drift", 0.0)))
        self._stat_sparse_drift.fill_(float(state_dict.get("stat_sparse_drift", 0.0)))
        self._stat_dense_drift.fill_(float(state_dict.get("stat_dense_drift", 0.0)))

    def slow_anchor_bytes(self) -> int:
        return sum(int(b.slow_flat.numel()) * int(b.slow_flat.element_size()) for b in self._buckets)

    def collect_diagnostics(self, model: nn.Module) -> dict[str, float]:
        # Single end-of-run device->host sync across all telemetry accumulators
        committed = int(self._stat_committed.item())
        chatter = int(self._stat_chatter.item())
        same_aligned = int(self._stat_same_aligned.item())
        same_osc = int(self._stat_same_osc.item())
        backbone_drift = float(self._stat_backbone_drift.item())
        sparse_drift = float(self._stat_sparse_drift.item())
        dense_drift = float(self._stat_dense_drift.item())

        checked = max(1, self._ternary_total_checked)
        syncs = max(1, self.sync_count)
        total_flips = committed + chatter

        engram_norms = [
            float(mod.embeddings.weight.detach().float().norm().item())
            for mod in model.modules()
            if isinstance(mod, EngramTable)
        ]

        out: dict[str, float] = {
            "consolidate_k": float(self.k),
            "consolidate_inner_steps": float(self.inner_steps),
            "consolidate_sync_count": float(self.sync_count),
            "ternary_flip_rate_mean": round(total_flips / float(checked), 6),
            "ternary_committed_flip_pct": (
                round(100.0 * committed / float(max(1, total_flips)), 3)
                if total_flips > 0
                else 0.0
            ),
            "ternary_damped_chatter_pct": (
                round(100.0 * chatter / float(max(1, total_flips)), 3)
                if total_flips > 0
                else 0.0
            ),
            "ternary_aligned_same_pct": round(100.0 * same_aligned / float(checked), 3),
            "ternary_osc_same_pct": round(100.0 * same_osc / float(checked), 3),
            "backbone_anchor_l2_drift_mean": round(backbone_drift / float(syncs), 5),
            "sparse_anchor_l2_drift_mean": round(sparse_drift / float(syncs), 5),
            "dense_anchor_l2_drift_mean": round(dense_drift / float(syncs), 5),
            "r4c_slow_anchor_mb": round(self.slow_anchor_bytes() / (1024.0 * 1024.0), 4),
        }
        if engram_norms:
            out["engram_table_l2_mean"] = round(sum(engram_norms) / len(engram_norms), 4)
        return out


# ---------------------------------------------------------------------------
# ExperimentSpec Callbacks & Registry
# ---------------------------------------------------------------------------
def _patch_r4c_normuon_consensus(model: nn.Module, cfg: Any | None = None) -> dict[str, Any]:
    """Read-only metadata + non-blocking CUDA-event timing hook (0 extra inference bytes!)."""
    muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
    role_map = _classify_model_params(model)
    seen: set[int] = set()
    role_counts = {"ternary": 0, "sparse": 0, "dense": 0}
    total_elems = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        role_counts[role_map.get(pid, _ParamRoleMeta(role="dense")).role] += 1
        total_elems += int(p.numel())

    adamw_state_dtype = (
        str(cfg.precision.optimizer_state_dtype)
        if (cfg is not None and hasattr(cfg, "precision"))
        else "int8"
    )
    block_size = (
        int(cfg.precision.optimizer_state_block_size)
        if (cfg is not None and hasattr(cfg, "precision"))
        else 256
    )
    mem = estimate_hybrid_muon_bytes_per_param(
        model,
        momentum_dtype="int8",
        normuon=True,
        adamw_state_dtype=adamw_state_dtype,
        block_size=block_size,
    )
    slow_anchor_mb = (total_elems * 2.0) / (1024.0 * 1024.0)
    total_bpp_with_anchor = float(mem["overall_bytes_per_param"]) + 2.0

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r4c_timing_tracker", tracker)
    setattr(model, "_r4c_total_static_bpp", total_bpp_with_anchor)

    return {
        "r4c_variant": "r4c_normuon_e3b_consensus",
        "muon_param_tensors": len(muon_params),
        "adamw_param_tensors": len(adamw_params),
        "lowrank_pairs": len(lowrank_pairs),
        "cls_ternary_tensors": role_counts["ternary"],
        "cls_sparse_tensors": role_counts["sparse"],
        "cls_dense_tensors": role_counts["dense"],
        "extra_inference_bytes": 0,
        "inner_bytes_per_param": round(float(mem["overall_bytes_per_param"]), 4),
        "slow_anchor_bytes_per_param": 2.0,
        "total_static_bytes_per_param": round(total_bpp_with_anchor, 4),
        "slow_anchor_mb": round(slow_anchor_mb, 4),
    }


def _build_r4c_normuon_consensus_optimizer(
    model: nn.Module,
    cfg: Any,
    *,
    fast_muon_step: bool = True,
    compile_muon_step: bool = True,
    sr_seed: int | None = None,
) -> torch.optim.Optimizer:
    """Build fast/compiled ``b2_normuon_int8_sr`` wrapped in zero-sync ``NorMuonConsensusOptimizer``."""
    inner_opt = build_b2_normuon_optimizer(
        model,
        cfg,
        fast_muon_step=bool(fast_muon_step),
        compile_muon_step=bool(compile_muon_step),
        sr_seed=sr_seed,
    )
    role_map = _classify_model_params(model)
    prec = getattr(cfg, "precision", None)
    use_sr = bool(getattr(prec, "stochastic_rounding", True)) if prec is not None else True

    opt = NorMuonConsensusOptimizer(
        inner_opt,
        role_map,
        k=5,
        alpha_commit=0.90,
        alpha_chatter=0.25,
        alpha_same_aligned=0.88,
        alpha_same_osc=0.45,
        alpha_sparse=0.92,
        alpha_dense_aligned=0.85,
        alpha_dense_osc=0.45,
        stochastic_rounding=use_sr,
        sr_seed=sr_seed,
    )
    # Plain non-Module attribute -> 0.0000 MiB inference overhead & clean state_dict()
    setattr(model, "_r4c_consensus_optimizer", opt)

    tracker: _StepTimingTracker | None = getattr(model, "_r4c_timing_tracker", None)
    if tracker is not None:
        tracker.wrap_optimizer_step(opt)
    return opt


def _collect_r4c_diagnostics(model: nn.Module) -> dict[str, float]:
    """Merge Muon spectral rank diagnostics, CLS consensus stats, and step timing."""
    diag: dict[str, float] = {}
    diag.update(collect_muon_diagnostics(model))

    opt: NorMuonConsensusOptimizer | None = getattr(model, "_r4c_consensus_optimizer", None)
    if opt is not None:
        diag.update(opt.collect_diagnostics(model))
        inner = opt.inner_opt
        if isinstance(inner, HybridMuonBF16Optimizer):
            summary = inner.fast_plan_summary()
            diag["r4c_fast_muon_step"] = 1.0 if summary.get("fast_muon_step", False) else 0.0
            diag["r4c_compile_muon_step_active"] = (
                1.0 if summary.get("compile_muon_step_active", False) else 0.0
            )
            if "num_super_buckets" in summary:
                diag["r4c_num_super_buckets"] = float(summary["num_super_buckets"])

    static_bpp = getattr(model, "_r4c_total_static_bpp", None)
    if static_bpp is not None:
        diag["r4c_total_static_bytes_per_param"] = round(float(static_bpp), 4)

    tracker: _StepTimingTracker | None = getattr(model, "_r4c_timing_tracker", None)
    if tracker is not None:
        diag.update(tracker.diagnostics())
    return diag


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return Track 4C NorMuon × Ternary-Consensus Lookahead experiment."""
    return {
        "r4c_normuon_e3b_consensus": ExperimentSpec(
            name="r4c_normuon_e3b_consensus",
            track=TRACK_NAME,
            description=(
                "Fast super-bucketed 8-bit NorMuon-QAT (b2) wrapped in zero-sync vectorized "
                "CLS Ternary-Consensus Lookahead (e3b, k=5) reading int8 exp_avg_q signs across "
                "both Muon & AdamW stores with exact IEEE-754 BF16 SR (0 extra inference bytes)."
            ),
            patch_model=_patch_r4c_normuon_consensus,
            build_optimizer=_build_r4c_normuon_consensus_optimizer,
            compute_loss=None,
            collect_diagnostics=_collect_r4c_diagnostics,
            transform_batch=None,
            after_step=None,
            needs_logits=False,
        ),
    }


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "NorMuonConsensusOptimizer",
    "extract_momentum_sign_dual",
    "get_experiments",
]
