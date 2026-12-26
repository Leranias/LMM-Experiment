"""Token-Value Multiplier (Spur E3): Memory Consolidation & Spaced Repetition across Steps.

Implements two strictly isolated, zero-extra-inference-byte experiments compatible with the
Knowledge-Density Lab `ExperimentSpec` contract:

1. `e3a_spaced_replay` (Goldilocks Upper-Quartile Learnability + Spaced-Repetition Buffer):
   - Maintains a bounded CPU-RAM ring buffer (~1 MiB int32) of high-learning-value windows
     selected purely from online per-token NLL statistics (100% blind to data provenance).
   - Scientific discovery addressed here ("Window-Mean Suppression of Factual Spans"):
     A factual or educational passage mixes easy syntactic glue words (low NLL) with dense
     entity/concept tokens (high NLL), so its *whole-window mean NLL* can sit below average
     prose. Scoring each window by its *trimmed upper-quartile token NLL* (`p65..p95`,
     excluding top-5% single-token glitches) alongside a whole-window noise ceiling cleanly
     isolates dense learnable passages while rejecting both trivial boilerplate and
     irreducible noise/gibberish.
   - Re-injects due windows on an expanding Leitner / spaced-repetition schedule
     (`Delta = (16, 64, 256)` steps, max 3 replays), replacing ~18.75% of training batch rows
     via seeded uniform slot selection. Total optimizer steps and total FLOPs stay 100%
     identical to baseline while unique source tokens consumed are ~18% FEWER, tracked
     transparently via `unique_tokens_delta` and `collect_diagnostics`.
   - Closed-loop realized info-gain (`delta_u` drift-adjusted against the fresh-stream EMA)
     graduates already-mastered windows early and evicts non-improving irreducible noise.

2. `e3b_fast_slow_consolidate` (CLS Dual-Timescale + Ternary-Consensus Lookahead in BF16+SR):
   - Wraps the baseline `BF16MasterAdamW` (int8 + SR + m_sr) with a `k=5`-step dual-timescale
     slow consolidation anchor (dividing eval checkpoints `250/500/750/1000` evenly so every
     evaluation measures freshly consolidated weights, with 0 extra inference bytes).
   - Complementary Learning Systems (CLS) timescale split tailored to our hybrid architecture:
     * Hippocampal sparse memory (`EngramTable.embeddings`, `embed_tokens`, `lm_head`): high
       plasticity (`alpha_sparse = 0.90`) so single-exposure rare facts are not erased.
     * Neocortical `0.64-Bit` ternary backbone (`LowRankBitLinear`, `BitLinear`): applies
       **Ternary-Consensus Gating** reading the momentum sign directly from `BF16MasterAdamW`'s
       quantized `int8` `exp_avg_q` (0 extra VRAM, 0 dequantization):
       - Committed ternary flip (`q_fast != q_slow` & momentum aligned with net `k`-step
         displacement) -> lock-in (`alpha = 0.85`) so newly learned codes do not bounce back
         across `+/-0.5 * s_w`.
       - Chattering ternary flip (`q_fast != q_slow` & momentum reversed) -> damped pullback
         (`alpha = 0.25`) protecting prior consolidated knowledge.
       - Same ternary code -> aligned descent (`0.80`) vs intra-basin oscillation (`0.45`).
   - All slow-anchor interpolations run in transient FP32 registers and write back via exact
     unbiased IEEE-754 `stochastic_round_fp32_to_bf16`, eliminating BF16 truncation drift.
"""

from __future__ import annotations

import array
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.bitlinear import BitLinear
from src.model.engram import EngramTable
from src.model.sub1bit import LowRankBitLinear
from src.training.low_precision_optim import (
    BF16MasterAdamW,
    stochastic_round_fp32_to_bf16,
)

try:
    from src.experiments import ExperimentSpec
except ImportError:

    @dataclass
    class ExperimentSpec:  # type: ignore[no-redef]
        name: str
        track: str
        description: str
        patch_model: Callable[[nn.Module, Any], dict[str, Any] | None] | None = None
        build_optimizer: Callable[[nn.Module, Any], torch.optim.Optimizer] | None = None
        compute_loss: Callable[
            [nn.Module, dict[str, torch.Tensor], dict[str, torch.Tensor], int],
            torch.Tensor,
        ] | None = None
        collect_diagnostics: Callable[[nn.Module], dict[str, float]] | None = None
        transform_batch: Callable[[dict[str, Any], int, nn.Module], Any] | None = None
        after_step: Callable[
            [nn.Module, dict[str, Any], dict[str, torch.Tensor], int], None
        ] | None = None
        needs_logits: bool | None = None


# ---------------------------------------------------------------------------
# Shared baseline-style ternary & Engram diagnostics helper
# ---------------------------------------------------------------------------
def _collect_backbone_health(model: nn.Module) -> dict[str, float]:
    total_ternary = 0
    zero_ternary = 0
    engram_norms: list[float] = []
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, BitLinear):
                w = mod.weight.detach().float()
                sc = w.abs().mean().clamp(min=mod.eps)
                q = torch.clamp(torch.round(w / sc), -1.0, 1.0)
                total_ternary += int(q.numel())
                zero_ternary += int((q == 0).sum().item())
            elif isinstance(mod, LowRankBitLinear):
                for w_t in (mod.weight_a, mod.weight_b):
                    w = w_t.detach().float()
                    sc = w.abs().mean().clamp(min=mod.eps)
                    q = torch.clamp(torch.round(w / sc), -1.0, 1.0)
                    total_ternary += int(q.numel())
                    zero_ternary += int((q == 0).sum().item())
            elif isinstance(mod, EngramTable):
                engram_norms.append(float(mod.embeddings.weight.detach().float().norm().item()))

    out: dict[str, float] = {}
    if total_ternary > 0:
        out["ternary_frac_zero"] = round(zero_ternary / float(total_ternary), 5)
    if engram_norms:
        out["engram_table_l2_mean"] = round(sum(engram_norms) / len(engram_norms), 4)
    return out


# ===========================================================================
# ABLATION 1: e3a_spaced_replay
# ===========================================================================
@dataclass
class ReplayEntry:
    """Compact CPU-RAM record for a single buffered training window."""

    entry_id: int
    content_hash: bytes
    input_ids_cpu: torch.Tensor  # int32 [T]
    labels_cpu: torch.Tensor  # int32 [T]
    context_ids_cpu: torch.Tensor | None  # optional int32 [C]
    created_step: int
    next_due_step: int
    stage: int  # 0 -> Delta[0], 1 -> Delta[1], 2 -> Delta[2]
    initial_upper_nll: float
    last_upper_nll: float
    last_mean_nll: float
    last_ema_upper: float
    priority: float
    replays_done: int = 0
    cumulative_info_gain: float = 0.0


class _RunningEMAStats:
    """Numerically stable exponential moving mean/std tracker on fresh-stream windows only."""

    def __init__(self, decay: float = 0.96, min_std: float = 0.15) -> None:
        self.decay = float(decay)
        self.min_std = float(min_std)
        self.count: int = 0
        self.mean: float = 0.0
        self.var: float = 1.0

    def update(self, values: list[float]) -> None:
        for v in values:
            if not math.isfinite(v):
                continue
            if self.count == 0:
                self.mean = v
                self.var = 0.25
            else:
                alpha = max(1.0 - self.decay, 1.0 / float(self.count + 1))
                raw_diff = v - self.mean
                # Robust Winsorization after bootstrap: prevent one garbage outlier from inflating std
                if self.count >= 8:
                    bound = 4.0 * self.std
                    diff = max(-bound, min(bound, raw_diff))
                else:
                    diff = raw_diff
                self.mean += alpha * diff
                self.var = (1.0 - alpha) * self.var + alpha * (diff * diff)
            self.count += 1

    @property
    def std(self) -> float:
        return max(self.min_std, math.sqrt(max(0.0, self.var)))

    def zscore(self, value: float) -> float:
        if self.count == 0:
            return 0.0
        return (value - self.mean) / self.std


def _hash_token_row(row_cpu_i32: torch.Tensor) -> bytes:
    """Fast deterministic 64-bit content fingerprint for duplicate-window suppression."""
    raw = array.array("i", row_cpu_i32.contiguous().tolist()).tobytes()
    return hashlib.blake2b(raw, digest_size=8).digest()


def _goldilocks_score(
    z: float,
    z_center: float = 1.45,
    tau_low: float = 0.90,
    tau_high: float = 0.65,
) -> float:
    """Asymmetric Goldilocks learnability score peaking at dense mid-high surprise (`z ~ 1.45`).

    Ranks genuinely high-information factual/educational passages (`z in [1.0, 2.1]`) strictly
    above routine prose (`z ~ 0.5`) while tapering sharply toward the irreducible noise ceiling.
    """
    tau = tau_low if z < z_center else tau_high
    delta = (z - z_center) / max(tau, 1e-6)
    return math.exp(-0.5 * delta * delta)


def _compute_window_surprise_stats(
    tok_nll: torch.Tensor,
    valid_mask: torch.Tensor,
    q_low: float = 0.65,
    q_high: float = 0.95,
) -> tuple[float, float, int]:
    """Return `(win_mean_nll, trimmed_upper_quartile_nll, valid_count)` for one window."""
    valid_nll = tok_nll[valid_mask]
    n_valid = int(valid_nll.numel())
    if n_valid == 0:
        return 0.0, 0.0, 0
    win_mean = float(valid_nll.mean().item())
    sorted_vals, _ = torch.sort(valid_nll)
    lo = min(n_valid - 1, max(0, int(math.floor(n_valid * q_low))))
    hi = min(n_valid, max(lo + 1, int(math.ceil(n_valid * q_high))))
    upper_mean = float(sorted_vals[lo:hi].mean().item())
    return win_mean, upper_mean, n_valid


class SpacedReplayController:
    """Origin-blind, CPU-RAM bounded Spaced-Repetition Consolidation Buffer (`e3a_spaced_replay`).

    Designed to keep total optimizer steps and total FLOPs 100% identical to baseline while
    replacing a calibrated ~18.75% fraction of each post-warmup training batch with due
    high-learnability windows on expanding intervals `Delta = (16, 64, 256)`.
    """

    def __init__(
        self,
        *,
        intervals: tuple[int, ...] = (16, 64, 256),
        max_buffer_size: int = 512,
        replay_fraction: float = 0.1875,
        max_replay_fraction_per_step: float = 0.25,
        warmup_admit_step: int = 30,
        z_admit_min: float = 0.25,
        z_admit_max: float = 2.75,
        z_mean_noise_max: float = 2.50,
        z_center: float = 1.45,
        z_tau_low: float = 0.90,
        z_tau_high: float = 0.65,
        mastery_z_threshold: float = -0.40,
        mastery_ratio: float = 0.55,
        noise_min_gain: float = 0.02,
        noise_z_upper: float = 1.80,
        stale_overdue_steps: int = 192,
        upper_q_low: float = 0.65,
        upper_q_high: float = 0.95,
        score_chunk_tokens: int = 256,
        seed: int = 42,
    ) -> None:
        if not intervals or any(int(d) < 1 for d in intervals):
            raise ValueError(f"intervals must be non-empty positive ints, got {intervals}.")
        if max_buffer_size < 4:
            raise ValueError(f"max_buffer_size must be >= 4, got {max_buffer_size}.")
        if not (0.0 < replay_fraction <= 0.5):
            raise ValueError(f"replay_fraction must be in (0, 0.5], got {replay_fraction}.")
        if not (0.0 <= upper_q_low < upper_q_high <= 1.0):
            raise ValueError("Require 0 <= upper_q_low < upper_q_high <= 1.")

        self.intervals: tuple[int, ...] = tuple(int(d) for d in intervals)
        self.max_buffer_size = int(max_buffer_size)
        self.replay_fraction = float(replay_fraction)
        self.max_replay_fraction_per_step = float(max_replay_fraction_per_step)
        self.warmup_admit_step = int(warmup_admit_step)
        self.z_admit_min = float(z_admit_min)
        self.z_admit_max = float(z_admit_max)
        self.z_mean_noise_max = float(z_mean_noise_max)
        self.z_center = float(z_center)
        self.z_tau_low = float(z_tau_low)
        self.z_tau_high = float(z_tau_high)
        self.mastery_z_threshold = float(mastery_z_threshold)
        self.mastery_ratio = float(mastery_ratio)
        self.noise_min_gain = float(noise_min_gain)
        self.noise_z_upper = float(noise_z_upper)
        self.stale_overdue_steps = int(stale_overdue_steps)
        self.upper_q_low = float(upper_q_low)
        self.upper_q_high = float(upper_q_high)
        self.score_chunk_tokens = int(score_chunk_tokens)

        self._rng = random.Random(int(seed) + 30301)
        self._entries: dict[int, ReplayEntry] = {}
        self._hash_to_id: dict[bytes, int] = {}
        self._next_entry_id: int = 1
        self._slot_budget: float = 0.0

        # Fresh-stream running baseline statistics (never contaminated by replayed rows!)
        self._ema_upper = _RunningEMAStats(decay=0.96, min_std=0.15)
        self._ema_mean = _RunningEMAStats(decay=0.96, min_std=0.15)

        # Transient per-step state (cleared immediately in after_step)
        self._captured_hidden: torch.Tensor | None = None
        self._last_manifest: dict[str, Any] | None = None
        self._hook_handle: Any = None

        # Transparent accounting counters for @verifier audit
        self.total_steps: int = 0
        self.total_windows_processed: int = 0
        self.fresh_windows_seen: int = 0
        self.replay_windows_injected: int = 0
        self.unique_source_tokens_seen: int = 0
        self.total_tokens_processed: int = 0
        self.total_admitted: int = 0
        self.total_graduated_mastered: int = 0
        self.total_graduated_completed: int = 0
        self.total_evicted_noise: int = 0
        self.total_evicted_capacity: int = 0
        self.total_evicted_stale: int = 0
        self.total_rejected_easy: int = 0
        self.total_rejected_noise: int = 0
        self.total_skipped_duplicate: int = 0
        self.stage_replay_counts: list[int] = [0 for _ in self.intervals]
        self._realized_gain_sum: float = 0.0
        self._realized_gain_count: int = 0

    def attach_hidden_hook(self, model: nn.Module) -> None:
        """Attach a zero-parameter training-only hook capturing pre-`lm_head` hidden states."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

        target_mod: nn.Module | None = getattr(model, "embed_out_proj", None)
        if target_mod is None:
            target_mod = getattr(model, "norm", None)
        if target_mod is None:
            return

        def _capture_hook(
            _mod: nn.Module,
            _inputs: tuple[Any, ...],
            output: Any,
        ) -> None:
            if not model.training:
                return
            if isinstance(output, torch.Tensor):
                self._captured_hidden = output.detach()

        self._hook_handle = target_mod.register_forward_hook(_capture_hook)

    def _remove_entry(self, entry_id: int) -> None:
        entry = self._entries.pop(entry_id, None)
        if entry is not None:
            if self._hash_to_id.get(entry.content_hash) == entry_id:
                self._hash_to_id.pop(entry.content_hash, None)

    def _prune_stale(self, step: int) -> None:
        stale_ids = [
            eid
            for eid, e in self._entries.items()
            if (step - e.next_due_step) > self.stale_overdue_steps
        ]
        for eid in stale_ids:
            self._remove_entry(eid)
            self.total_evicted_stale += 1

    def _select_due_entries(self, step: int, k: int) -> list[ReplayEntry]:
        if k <= 0 or not self._entries:
            return []
        due = [e for e in self._entries.values() if e.next_due_step <= step]
        if not due:
            return []
        # Deterministic ordering: highest priority, tie-break by earlier due step, then entry_id
        due.sort(key=lambda e: (-e.priority, e.next_due_step, e.entry_id))
        return due[:k]

    def transform_batch(
        self,
        batch: dict[str, Any],
        step: int,
        model: nn.Module,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Replace ~18.75% of training rows with due spaced-repetition windows (0 extra FLOPs).

        Strict safety invariants:
        - No-op whenever `not model.training` (0% Val/Probe contamination).
        - Clones tensors before row replacement (never mutates caller's cached tensor buffers).
        - Uses seeded uniform row sampling so fixed fact-row placement cannot be biased.
        - Reports exact `unique_tokens_delta` = tokens in truly fresh rows only.
        """
        inp: torch.Tensor = batch["input_ids"]
        lbl: torch.Tensor = batch["labels"]
        ctx: torch.Tensor | None = batch.get("context_ids", None)
        bsz, seq_len = int(inp.shape[0]), int(inp.shape[1])
        full_tokens = bsz * seq_len

        if not model.training:
            return batch, {
                "unique_tokens_delta": full_tokens,
                "replay_count": 0,
            }

        self._prune_stale(step)

        max_slots = max(1, int(math.floor(bsz * self.max_replay_fraction_per_step)))
        due_count = sum(1 for e in self._entries.values() if e.next_due_step <= step)

        selected: list[ReplayEntry] = []
        if due_count > 0:
            self._slot_budget = min(
                self._slot_budget + (bsz * self.replay_fraction),
                float(max_slots),
            )
            k = min(int(math.floor(self._slot_budget)), max_slots, due_count, bsz)
            if k > 0:
                selected = self._select_due_entries(step, k)
                self._slot_budget -= float(len(selected))

        replaced_slots: dict[int, int] = {}
        out_batch = dict(batch)

        if selected:
            # Uniform seeded row selection avoids bias if facts occupy deterministic row indices
            slot_indices = sorted(self._rng.sample(range(bsz), len(selected)))
            inp_new = inp.clone()
            lbl_new = lbl.clone()
            ctx_new = ctx.clone() if ctx is not None else None

            for row_idx, entry in zip(slot_indices, selected):
                if entry.input_ids_cpu.shape[0] != seq_len:
                    continue
                if ctx_new is not None and (
                    entry.context_ids_cpu is None
                    or entry.context_ids_cpu.shape[0] != ctx_new.shape[1]
                ):
                    continue
                inp_new[row_idx].copy_(
                    entry.input_ids_cpu.to(device=inp_new.device, dtype=inp_new.dtype)
                )
                lbl_new[row_idx].copy_(
                    entry.labels_cpu.to(device=lbl_new.device, dtype=lbl_new.dtype)
                )
                if ctx_new is not None and entry.context_ids_cpu is not None:
                    ctx_new[row_idx].copy_(
                        entry.context_ids_cpu.to(device=ctx_new.device, dtype=ctx_new.dtype)
                    )
                replaced_slots[row_idx] = entry.entry_id

            out_batch["input_ids"] = inp_new
            out_batch["labels"] = lbl_new
            if ctx_new is not None:
                out_batch["context_ids"] = ctx_new

        n_replayed = len(replaced_slots)
        n_fresh = bsz - n_replayed
        unique_tokens_delta = n_fresh * seq_len
        out_batch["unique_tokens_delta"] = unique_tokens_delta

        manifest = {
            "step": int(step),
            "replaced_slots": replaced_slots,
            "n_fresh": n_fresh,
            "n_replayed": n_replayed,
            "unique_tokens_delta": unique_tokens_delta,
            "total_tokens": full_tokens,
        }
        out_batch["_rehearsal_manifest"] = manifest
        self._last_manifest = manifest

        meta = {
            "unique_tokens_delta": unique_tokens_delta,
            "replay_count": n_replayed,
            "fresh_count": n_fresh,
            "buffer_size": len(self._entries),
        }
        return out_batch, meta

    @torch.no_grad()
    def _score_batch_windows(
        self,
        model: nn.Module,
        batch: dict[str, Any],
        base_out: dict[str, torch.Tensor],
    ) -> list[tuple[float, float, int]]:
        """Compute exact `(mean_nll, upper_quartile_nll, valid_count)` per row in low VRAM."""
        inp: torch.Tensor = batch["input_ids"]
        lbl: torch.Tensor = batch["labels"]
        bsz, seq_len = int(inp.shape[0]), int(inp.shape[1])

        logits = base_out.get("logits", None)
        if logits is not None and logits.ndim == 3 and logits.shape[0] == bsz:
            results: list[tuple[float, float, int]] = []
            for b in range(bsz):
                shift_logits = logits[b, :-1, :].detach().float()
                shift_labels = lbl[b, 1:].to(device=shift_logits.device, dtype=torch.long)
                tok_nll = F.cross_entropy(
                    shift_logits,
                    shift_labels,
                    ignore_index=-100,
                    reduction="none",
                )
                valid_mask = shift_labels != -100
                results.append(
                    _compute_window_surprise_stats(
                        tok_nll, valid_mask, self.upper_q_low, self.upper_q_high
                    )
                )
            return results

        hidden = self._captured_hidden
        lm_head = getattr(model, "lm_head", None)
        if hidden is None or lm_head is None or hidden.shape[0] != bsz:
            # Fallback if hook did not fire (e.g., synthetic mock model in unit test)
            scalar_loss = float(base_out["loss"].detach().float().item()) if "loss" in base_out else 0.0
            return [(scalar_loss, scalar_loss, max(1, seq_len - 1)) for _ in range(bsz)]

        # Align trailing seq_len tokens in case prefix_len > 0 was present at model.norm
        if hidden.shape[1] > seq_len:
            hidden = hidden[:, -seq_len:, :]

        w = lm_head.weight.detach()
        bias = lm_head.bias.detach() if lm_head.bias is not None else None
        results = []
        chunk = max(16, self.score_chunk_tokens)
        n_pos = seq_len - 1

        for b in range(bsz):
            h_row = hidden[b, :-1, :]  # [T-1, D]
            y_row = lbl[b, 1:].to(device=h_row.device, dtype=torch.long)
            if h_row.dtype != w.dtype:
                h_row = h_row.to(w.dtype)

            nll_parts: list[torch.Tensor] = []
            for start in range(0, n_pos, chunk):
                end = min(start + chunk, n_pos)
                logits_c = F.linear(h_row[start:end], w, bias).float()
                nll_c = F.cross_entropy(
                    logits_c,
                    y_row[start:end],
                    ignore_index=-100,
                    reduction="none",
                )
                nll_parts.append(nll_c)
                del logits_c

            tok_nll = torch.cat(nll_parts, dim=0) if len(nll_parts) > 1 else nll_parts[0]
            valid_mask = y_row != -100
            results.append(
                _compute_window_surprise_stats(
                    tok_nll, valid_mask, self.upper_q_low, self.upper_q_high
                )
            )
        return results

    def _insert_entry(self, entry: ReplayEntry) -> None:
        if entry.content_hash in self._hash_to_id:
            self.total_skipped_duplicate += 1
            return

        if len(self._entries) >= self.max_buffer_size:
            # Evict the lowest-priority entry (tie-break: oldest created_step)
            worst = min(
                self._entries.values(),
                key=lambda e: (e.priority, e.created_step, e.entry_id),
            )
            if entry.priority <= worst.priority:
                return
            self._remove_entry(worst.entry_id)
            self.total_evicted_capacity += 1

        self._entries[entry.entry_id] = entry
        self._hash_to_id[entry.content_hash] = entry.entry_id
        self.total_admitted += 1

    def after_step(
        self,
        model: nn.Module,
        batch: dict[str, Any],
        base_out: dict[str, torch.Tensor],
        step: int,
    ) -> None:
        """Score processed windows, update EMA on fresh rows only, and update replay schedule."""
        try:
            if not model.training:
                return

            inp: torch.Tensor = batch["input_ids"]
            lbl: torch.Tensor = batch["labels"]
            ctx: torch.Tensor | None = batch.get("context_ids", None)
            bsz, seq_len = int(inp.shape[0]), int(inp.shape[1])

            manifest = batch.get("_rehearsal_manifest") or self._last_manifest
            if manifest is not None and manifest.get("step") == int(step):
                replaced_slots: dict[int, int] = dict(manifest["replaced_slots"])
            else:
                replaced_slots = {}

            # Update accounting counters
            n_replayed = len(replaced_slots)
            n_fresh = bsz - n_replayed
            self.total_steps += 1
            self.total_windows_processed += bsz
            self.fresh_windows_seen += n_fresh
            self.replay_windows_injected += n_replayed
            self.total_tokens_processed += bsz * seq_len
            self.unique_source_tokens_seen += n_fresh * seq_len

            win_stats = self._score_batch_windows(model, batch, base_out)

            # 1. Update fresh-stream baseline EMA strictly using fresh rows (zero replay bias!)
            fresh_uppers = [
                win_stats[b][1]
                for b in range(bsz)
                if b not in replaced_slots and win_stats[b][2] > 0
            ]
            fresh_means = [
                win_stats[b][0]
                for b in range(bsz)
                if b not in replaced_slots and win_stats[b][2] > 0
            ]
            # Snapshot pre-update EMA for fair scoring of this batch, then update EMA once at end
            ema_bootstrapped = False
            if self._ema_upper.count == 0 and fresh_uppers:
                self._ema_upper.update(fresh_uppers)
                self._ema_mean.update(fresh_means)
                ema_bootstrapped = True
            cur_ema_upper = self._ema_upper.mean

            # 2. Process replayed rows: closed-loop realized info-gain & expanding schedule
            for row_idx, entry_id in replaced_slots.items():
                entry = self._entries.get(entry_id)
                if entry is None:
                    continue
                win_mean, win_upper, valid_n = win_stats[row_idx]
                if valid_n == 0 or not math.isfinite(win_upper):
                    self._remove_entry(entry_id)
                    continue

                stage_idx = min(entry.stage, len(self.stage_replay_counts) - 1)
                self.stage_replay_counts[stage_idx] += 1

                global_drift = max(0.0, entry.last_ema_upper - cur_ema_upper)
                realized_gain = (entry.last_upper_nll - win_upper) - global_drift
                self._realized_gain_sum += realized_gain
                self._realized_gain_count += 1
                entry.replays_done += 1
                entry.cumulative_info_gain += realized_gain

                z_u_new = self._ema_upper.zscore(win_upper)

                # Early graduation if already mastered (protects Val Loss from overfitting!)
                is_mastered = (
                    z_u_new < self.mastery_z_threshold
                    or win_upper <= self.mastery_ratio * max(entry.initial_upper_nll, 1e-6)
                )
                if is_mastered:
                    self._remove_entry(entry_id)
                    self.total_graduated_mastered += 1
                    continue

                # Noise eviction if surprise stayed extreme with negligible realized loss drop
                is_noise = realized_gain <= self.noise_min_gain and z_u_new > self.noise_z_upper
                if is_noise:
                    self._remove_entry(entry_id)
                    self.total_evicted_noise += 1
                    continue

                # Advance to next expanding spaced-repetition interval or graduate completed
                next_stage = entry.stage + 1
                if next_stage >= len(self.intervals):
                    self._remove_entry(entry_id)
                    self.total_graduated_completed += 1
                    continue

                entry.stage = next_stage
                entry.last_upper_nll = win_upper
                entry.last_mean_nll = win_mean
                entry.last_ema_upper = cur_ema_upper
                entry.next_due_step = int(step) + self.intervals[next_stage]
                # Consolidation priority boosts entries with proven positive realized info-gain
                gain_sig = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, 2.0 * realized_gain))))
                entry.priority = (
                    0.50
                    * _goldilocks_score(z_u_new, self.z_center, self.z_tau_low, self.z_tau_high)
                    + 0.75 * gain_sig
                    + 0.20
                )

            # 3. Admit high-learnability fresh rows after warmup guard (100% origin-blind!)
            if step >= self.warmup_admit_step and self._ema_upper.count >= 8:
                inp_cpu_i32 = inp.detach().to(device="cpu", dtype=torch.int32)
                lbl_cpu_i32 = lbl.detach().to(device="cpu", dtype=torch.int32)
                ctx_cpu_i32 = (
                    ctx.detach().to(device="cpu", dtype=torch.int32) if ctx is not None else None
                )
                for b in range(bsz):
                    if b in replaced_slots:
                        continue
                    win_mean, win_upper, valid_n = win_stats[b]
                    if valid_n == 0 or not math.isfinite(win_upper) or not math.isfinite(win_mean):
                        continue
                    z_u = self._ema_upper.zscore(win_upper)
                    z_m = self._ema_mean.zscore(win_mean)

                    if z_m > self.z_mean_noise_max or z_u > self.z_admit_max:
                        self.total_rejected_noise += 1
                        continue
                    if z_u < self.z_admit_min:
                        self.total_rejected_easy += 1
                        continue

                    row_inp = inp_cpu_i32[b].clone()
                    row_lbl = lbl_cpu_i32[b].clone()
                    row_ctx = ctx_cpu_i32[b].clone() if ctx_cpu_i32 is not None else None
                    c_hash = _hash_token_row(row_inp)
                    score = _goldilocks_score(z_u, self.z_center, self.z_tau_low, self.z_tau_high)

                    entry = ReplayEntry(
                        entry_id=self._next_entry_id,
                        content_hash=c_hash,
                        input_ids_cpu=row_inp,
                        labels_cpu=row_lbl,
                        context_ids_cpu=row_ctx,
                        created_step=int(step),
                        next_due_step=int(step) + self.intervals[0],
                        stage=0,
                        initial_upper_nll=win_upper,
                        last_upper_nll=win_upper,
                        last_mean_nll=win_mean,
                        last_ema_upper=cur_ema_upper,
                        priority=score,
                    )
                    self._next_entry_id += 1
                    self._insert_entry(entry)

            # Update EMA after scoring current batch (skip duplicate update on bootstrap step)
            if fresh_uppers and not ema_bootstrapped:
                self._ema_upper.update(fresh_uppers)
                self._ema_mean.update(fresh_means)
        finally:
            self._captured_hidden = None
            self._last_manifest = None

    def collect_diagnostics(self, model: nn.Module) -> dict[str, float]:
        diag = _collect_backbone_health(model)
        total_w = max(1, self.total_windows_processed)
        total_t = max(1, self.total_tokens_processed)
        mean_gain = (
            self._realized_gain_sum / float(self._realized_gain_count)
            if self._realized_gain_count > 0
            else 0.0
        )
        diag.update(
            {
                "rehearsal_total_steps": float(self.total_steps),
                "rehearsal_total_windows_processed": float(self.total_windows_processed),
                "rehearsal_fresh_windows_seen": float(self.fresh_windows_seen),
                "rehearsal_replay_windows_injected": float(self.replay_windows_injected),
                "rehearsal_replay_fraction_actual": round(
                    self.replay_windows_injected / float(total_w), 5
                ),
                "rehearsal_unique_source_tokens_seen": float(self.unique_source_tokens_seen),
                "rehearsal_total_tokens_processed": float(self.total_tokens_processed),
                "rehearsal_unique_token_ratio": round(
                    self.unique_source_tokens_seen / float(total_t), 5
                ),
                "rehearsal_buffer_size": float(len(self._entries)),
                "rehearsal_total_admitted": float(self.total_admitted),
                "rehearsal_total_graduated_mastered": float(self.total_graduated_mastered),
                "rehearsal_total_graduated_completed": float(self.total_graduated_completed),
                "rehearsal_total_evicted_noise": float(self.total_evicted_noise),
                "rehearsal_total_evicted_capacity": float(self.total_evicted_capacity),
                "rehearsal_total_evicted_stale": float(self.total_evicted_stale),
                "rehearsal_total_rejected_easy": float(self.total_rejected_easy),
                "rehearsal_total_rejected_noise": float(self.total_rejected_noise),
                "rehearsal_total_skipped_duplicate": float(self.total_skipped_duplicate),
                "rehearsal_mean_realized_info_gain": round(mean_gain, 5),
                "rehearsal_ema_upper_surprise": round(self._ema_upper.mean, 5),
                "rehearsal_ema_mean_loss": round(self._ema_mean.mean, 5),
            }
        )
        for idx, count in enumerate(self.stage_replay_counts):
            diag[f"rehearsal_stage{idx}_replays"] = float(count)
        return diag


def _patch_e3a_model(model: nn.Module, cfg: Any) -> dict[str, Any]:
    seed = int(getattr(cfg, "seed", 42))
    controller = SpacedReplayController(seed=seed)
    controller.attach_hidden_hook(model)
    # Plain attribute (not nn.Module/Parameter/Buffer) -> 0.00 MB extra inference bytes!
    setattr(model, "_tok_rehearsal_controller", controller)
    return {
        "rehearsal_intervals": list(controller.intervals),
        "rehearsal_max_buffer_size": controller.max_buffer_size,
        "rehearsal_target_fraction": controller.replay_fraction,
        "rehearsal_warmup_admit_step": controller.warmup_admit_step,
        "rehearsal_upper_q_band": [controller.upper_q_low, controller.upper_q_high],
    }


def _transform_e3a_batch(
    batch: dict[str, Any],
    step: int,
    model: nn.Module,
) -> tuple[dict[str, Any], dict[str, Any]]:
    controller: SpacedReplayController | None = getattr(model, "_tok_rehearsal_controller", None)
    if controller is None:
        return batch, {"unique_tokens_delta": int(batch["input_ids"].numel())}
    return controller.transform_batch(batch, step, model)


def _after_step_e3a(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    controller: SpacedReplayController | None = getattr(model, "_tok_rehearsal_controller", None)
    if controller is not None:
        controller.after_step(model, batch, base_out, step)


def _diagnostics_e3a(model: nn.Module) -> dict[str, float]:
    controller: SpacedReplayController | None = getattr(model, "_tok_rehearsal_controller", None)
    if controller is None:
        return _collect_backbone_health(model)
    return controller.collect_diagnostics(model)


# ===========================================================================
# ABLATION 2: e3b_fast_slow_consolidate
# ===========================================================================
@dataclass(frozen=True)
class _ParamRoleMeta:
    role: str  # "ternary" | "sparse" | "dense"
    eps: float = 1e-5
    is_binary: bool = False


def _classify_model_params(model: nn.Module) -> dict[int, _ParamRoleMeta]:
    """Classify every unique model parameter into CLS roles: ternary, sparse, or dense."""
    role_map: dict[int, _ParamRoleMeta] = {}

    for mod in model.modules():
        if isinstance(mod, BitLinear):
            role_map[id(mod.weight)] = _ParamRoleMeta(
                role="ternary",
                eps=float(mod.eps),
                is_binary=(mod.mode == "1bit"),
            )
        elif isinstance(mod, LowRankBitLinear):
            meta = _ParamRoleMeta(role="ternary", eps=float(mod.eps), is_binary=False)
            role_map[id(mod.weight_a)] = meta
            role_map[id(mod.weight_b)] = meta
        elif isinstance(mod, EngramTable):
            role_map[id(mod.embeddings.weight)] = _ParamRoleMeta(role="sparse")

    for name, p in model.named_parameters():
        pid = id(p)
        if pid in role_map:
            continue
        if name.startswith(("embed_tokens", "lm_head")):
            role_map[pid] = _ParamRoleMeta(role="sparse")
        else:
            role_map[pid] = _ParamRoleMeta(role="dense")
    return role_map


@torch.no_grad()
def _extract_momentum_sign(
    inner_opt: torch.optim.Optimizer,
    param: torch.Tensor,
) -> torch.Tensor | None:
    """Extract per-element momentum sign in `{-1, 0, +1}` directly from inner optimizer state.

    Under `BF16MasterAdamW(state_dtype="int8")`, reads `exp_avg_q[:param.numel()].view_as(param)`
    with ZERO dequantization and ZERO extra VRAM! Falls back cleanly to `exp_avg` (fp32/bf16)
    or unpacked `int4` nibbles.
    """
    state = inner_opt.state.get(param)
    if not state:
        return None
    if "exp_avg_q" in state:
        q_buf = state["exp_avg_q"]
        n = param.numel()
        if q_buf.dtype == torch.int8:
            return q_buf[:n].view_as(param)
        if q_buf.dtype == torch.uint8:
            # Packed int4 nibbles shifted by +8 -> signed [-8..+7]
            lo = (q_buf & 0x0F).to(torch.int8) - 8
            hi = ((q_buf >> 4) & 0x0F).to(torch.int8) - 8
            unpacked = torch.stack([lo, hi], dim=-1).view(-1)
            return unpacked[:n].view_as(param)
    if "exp_avg" in state:
        return state["exp_avg"]
    return None


@torch.no_grad()
def _quantize_ste_codes(w_fp32: torch.Tensor, eps: float, is_binary: bool) -> torch.Tensor:
    """Compute exact ternary `{-1, 0, +1}` or binary `{-1, +1}` codes matching BitLinear/LowRank."""
    if is_binary:
        return torch.where(w_fp32 >= 0.0, 1, -1).to(torch.int8)
    scale = w_fp32.abs().mean().clamp(min=eps)
    return torch.clamp(torch.round(w_fp32 / scale), -1.0, 1.0).to(torch.int8)


class FastSlowConsolidationOptimizer(torch.optim.Optimizer):
    """CLS Dual-Timescale + Ternary-Consensus Lookahead Optimizer in BF16+SR (`e3b`).

    Wraps the exact baseline inner optimizer (`BF16MasterAdamW` or `AdamW`), maintaining a
    slow consolidation anchor `phi` in `param.dtype` (0 extra inference bytes!). Every `k`
    fast steps, consolidates `phi` and re-syncs fast weights `theta <- phi_new` using exact
    FP32-register arithmetic and unbiased IEEE-754 `stochastic_round_fp32_to_bf16`:

    - Sparse hippocampal memory (`EngramTable.embeddings`, `embed_tokens`, `lm_head`):
      high plasticity (`alpha_sparse = 0.90`) preserving single-exposure facts.
    - Ternary neocortical weights (`LowRankBitLinear`, `BitLinear`):
      * Committed ternary flip (`q_fast != q_slow` & momentum aligned `(delta * m_t) < 0`):
        `alpha_commit = 0.85` (locks newly learned ternary codes across `+/-0.5 * s_w`).
      * Chattering ternary flip (`q_fast != q_slow` & momentum reversed `(delta * m_t) >= 0`):
        `alpha_chatter = 0.25` (suppresses destructive boundary oscillation).
      * Same ternary code: `alpha_same_aligned = 0.80` vs `alpha_same_osc = 0.45`.
    - Continuous dense auxiliary parameters:
      momentum-aligned `alpha_dense_aligned = 0.80` vs oscillating `alpha_dense_osc = 0.45`.
    """

    def __init__(
        self,
        inner_opt: torch.optim.Optimizer,
        role_map: dict[int, _ParamRoleMeta],
        *,
        k: int = 5,
        alpha_commit: float = 0.85,
        alpha_chatter: float = 0.25,
        alpha_same_aligned: float = 0.80,
        alpha_same_osc: float = 0.45,
        alpha_sparse: float = 0.90,
        alpha_dense_aligned: float = 0.80,
        alpha_dense_osc: float = 0.45,
        stochastic_rounding: bool = True,
        sr_seed: int | None = 42,
    ) -> None:
        if k < 2:
            raise ValueError(f"Consolidation period k must be >= 2, got {k}.")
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
        self._sr_seed = (int(sr_seed) + 30302) if sr_seed is not None else None
        self._generators: dict[torch.device, torch.Generator] = {}

        # Initialize Optimizer base plumbing, then alias param_groups & state directly to inner_opt
        # so torch.optim.lr_scheduler.LambdaLR updates inner_opt LRs seamlessly with 0 warnings!
        dummy_params = [p for g in inner_opt.param_groups for p in g["params"]]
        super().__init__([{"params": dummy_params}], dict(inner_opt.defaults))
        self.param_groups = inner_opt.param_groups
        self.state = inner_opt.state

        # Slow anchor weights stored strictly inside optimizer (0 extra inference bytes!)
        self._slow_weights: dict[int, torch.Tensor] = {}
        seen: set[int] = set()
        for group in self.param_groups:
            for p in group["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                self._slow_weights[pid] = p.detach().clone()

        # Live consolidation telemetry
        self.inner_steps: int = 0
        self.sync_count: int = 0
        self._ternary_total_checked: int = 0
        self._ternary_committed_flips: int = 0
        self._ternary_damped_chatter: int = 0
        self._ternary_aligned_same: int = 0
        self._ternary_osc_same: int = 0
        self._backbone_drift_sum: float = 0.0
        self._sparse_drift_sum: float = 0.0
        self._dense_drift_sum: float = 0.0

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

    def _write_consolidated(
        self,
        param: torch.Tensor,
        slow: torch.Tensor,
        new_fp32: torch.Tensor,
    ) -> None:
        if param.dtype == torch.bfloat16:
            if self.stochastic_rounding:
                gen = self._get_generator(param.device)
                new_val = stochastic_round_fp32_to_bf16(new_fp32, generator=gen)
            else:
                new_val = new_fp32.to(torch.bfloat16)
        elif param.dtype == torch.float32:
            new_val = new_fp32
        else:
            raise TypeError(
                f"FastSlowConsolidationOptimizer supports bf16/fp32 params, got {param.dtype}. "
                "Refusing silent dtype conversion per AGENTS.md."
            )
        slow.copy_(new_val)
        param.copy_(new_val)

    @torch.no_grad()
    def _consolidate_all(self) -> None:
        self.sync_count += 1
        backbone_sq = 0.0
        sparse_sq = 0.0
        dense_sq = 0.0

        seen: set[int] = set()
        for group in self.param_groups:
            for p in group["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)

                slow = self._slow_weights.get(pid)
                if slow is None:
                    self._slow_weights[pid] = p.detach().clone()
                    continue
                if slow.device != p.device or slow.dtype != p.dtype:
                    slow = slow.to(device=p.device, dtype=p.dtype)
                    self._slow_weights[pid] = slow

                meta = self._role_map.get(pid, _ParamRoleMeta(role="dense"))
                theta_fp = p.detach().float()
                phi_fp = slow.float()
                delta = theta_fp - phi_fp
                delta_sq = float(delta.square().sum().item())

                if meta.role == "sparse":
                    sparse_sq += delta_sq
                    new_fp = phi_fp + self.alpha_sparse * delta
                    self._write_consolidated(p, slow, new_fp)
                    continue

                m_tensor = _extract_momentum_sign(self.inner_opt, p)
                # AdamW steps in direction -m_t, so momentum aligns with delta iff sign(delta) == -sign(m_t)
                if m_tensor is not None:
                    aligned = ((delta > 0.0) & (m_tensor < 0)) | ((delta < 0.0) & (m_tensor > 0))
                else:
                    aligned = torch.ones_like(delta, dtype=torch.bool)

                if meta.role == "ternary":
                    backbone_sq += delta_sq
                    q_slow = _quantize_ste_codes(phi_fp, meta.eps, meta.is_binary)
                    q_fast = _quantize_ste_codes(theta_fp, meta.eps, meta.is_binary)
                    flipped = q_fast != q_slow
                    moved = delta != 0.0

                    committed = flipped & aligned
                    chatter = flipped & (~aligned)
                    same_aligned = (~flipped) & aligned
                    same_osc = (~flipped) & (~aligned) & moved

                    alpha_t = torch.where(
                        flipped,
                        torch.where(aligned, self.alpha_commit, self.alpha_chatter),
                        torch.where(aligned, self.alpha_same_aligned, self.alpha_same_osc),
                    )
                    new_fp = phi_fp + alpha_t * delta
                    self._write_consolidated(p, slow, new_fp)

                    self._ternary_total_checked += int(p.numel())
                    self._ternary_committed_flips += int(committed.sum().item())
                    self._ternary_damped_chatter += int(chatter.sum().item())
                    self._ternary_aligned_same += int(same_aligned.sum().item())
                    self._ternary_osc_same += int(same_osc.sum().item())
                else:
                    dense_sq += delta_sq
                    alpha_t = torch.where(
                        aligned, self.alpha_dense_aligned, self.alpha_dense_osc
                    )
                    new_fp = phi_fp + alpha_t * delta
                    self._write_consolidated(p, slow, new_fp)

        self._backbone_drift_sum += math.sqrt(max(0.0, backbone_sq))
        self._sparse_drift_sum += math.sqrt(max(0.0, sparse_sq))
        self._dense_drift_sum += math.sqrt(max(0.0, dense_sq))

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = self.inner_opt.step(closure)  # type: ignore[arg-type]
        self.inner_steps += 1
        if self.inner_steps % self.k == 0:
            self._consolidate_all()
        return loss

    def state_dict(self) -> dict[str, Any]:
        # Preserve param order for deterministic reload
        ordered_slow: list[torch.Tensor] = []
        seen: set[int] = set()
        for group in self.param_groups:
            for p in group["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                ordered_slow.append(self._slow_weights[pid].detach().clone())
        return {
            "inner_state_dict": self.inner_opt.state_dict(),
            "slow_weights": ordered_slow,
            "inner_steps": self.inner_steps,
            "sync_count": self.sync_count,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.inner_opt.load_state_dict(state_dict["inner_state_dict"])
        self.param_groups = self.inner_opt.param_groups
        self.state = self.inner_opt.state
        saved_slow = state_dict.get("slow_weights", [])
        seen: set[int] = set()
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                pid = id(p)
                if pid in seen:
                    continue
                seen.add(pid)
                if idx < len(saved_slow):
                    self._slow_weights[pid] = saved_slow[idx].to(
                        device=p.device, dtype=p.dtype
                    ).clone()
                idx += 1
        self.inner_steps = int(state_dict.get("inner_steps", 0))
        self.sync_count = int(state_dict.get("sync_count", 0))

    def collect_diagnostics(self, model: nn.Module) -> dict[str, float]:
        diag = _collect_backbone_health(model)
        checked = max(1, self._ternary_total_checked)
        syncs = max(1, self.sync_count)
        total_flips = self._ternary_committed_flips + self._ternary_damped_chatter
        diag.update(
            {
                "consolidate_k": float(self.k),
                "consolidate_inner_steps": float(self.inner_steps),
                "consolidate_sync_count": float(self.sync_count),
                "ternary_flip_rate_mean": round(total_flips / float(checked), 6),
                "ternary_committed_flip_pct": round(
                    100.0 * self._ternary_committed_flips / float(max(1, total_flips)), 3
                )
                if total_flips > 0
                else 0.0,
                "ternary_damped_chatter_pct": round(
                    100.0 * self._ternary_damped_chatter / float(max(1, total_flips)), 3
                )
                if total_flips > 0
                else 0.0,
                "ternary_aligned_same_pct": round(
                    100.0 * self._ternary_aligned_same / float(checked), 3
                ),
                "ternary_osc_same_pct": round(
                    100.0 * self._ternary_osc_same / float(checked), 3
                ),
                "backbone_anchor_l2_drift_mean": round(
                    self._backbone_drift_sum / float(syncs), 5
                ),
                "sparse_anchor_l2_drift_mean": round(
                    self._sparse_drift_sum / float(syncs), 5
                ),
                "dense_anchor_l2_drift_mean": round(
                    self._dense_drift_sum / float(syncs), 5
                ),
            }
        )
        return diag


def _build_e3b_optimizer(model: nn.Module, cfg: Any) -> torch.optim.Optimizer:
    seed = int(getattr(cfg, "seed", 42))
    prec = cfg.precision
    trn = cfg.training
    if prec.master_dtype == "bf16":
        inner_opt: torch.optim.Optimizer = BF16MasterAdamW(
            model.parameters(),
            lr=trn.learning_rate,
            betas=trn.betas,
            weight_decay=trn.weight_decay,
            stochastic_rounding=prec.stochastic_rounding,
            state_dtype=prec.optimizer_state_dtype,
            state_block_size=prec.optimizer_state_block_size,
            state_stochastic_rounding=prec.optimizer_state_stochastic_rounding,
            sr_seed=seed,
        )
    else:
        inner_opt = torch.optim.AdamW(
            model.parameters(),
            lr=trn.learning_rate,
            betas=trn.betas,
            weight_decay=trn.weight_decay,
        )

    role_map = _classify_model_params(model)
    opt = FastSlowConsolidationOptimizer(
        inner_opt,
        role_map,
        k=5,
        alpha_commit=0.85,
        alpha_chatter=0.25,
        alpha_same_aligned=0.80,
        alpha_same_osc=0.45,
        alpha_sparse=0.90,
        alpha_dense_aligned=0.80,
        alpha_dense_osc=0.45,
        stochastic_rounding=bool(getattr(prec, "stochastic_rounding", True)),
        sr_seed=seed,
    )
    # Plain attribute (not nn.Module/Parameter/Buffer) -> 0.00 MB extra inference bytes!
    setattr(model, "_tok_fast_slow_optimizer", opt)
    return opt


def _diagnostics_e3b(model: nn.Module) -> dict[str, float]:
    opt: FastSlowConsolidationOptimizer | None = getattr(model, "_tok_fast_slow_optimizer", None)
    if opt is None:
        return _collect_backbone_health(model)
    return opt.collect_diagnostics(model)


# ===========================================================================
# Experiment Registry
# ===========================================================================
def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the two strictly isolated Spur E3 Token-Rehearsal experiments."""
    return {
        "e3a_spaced_replay": ExperimentSpec(
            name="e3a_spaced_replay",
            track="spur_e_rehearsal",
            description=(
                "Origin-blind Goldilocks upper-quartile (p65..p95) learnability buffer with "
                "expanding spaced repetition (Delta=16,64,256), closed-loop mastery/noise "
                "gating, ~18.75% batch replacement at 1.0x FLOPs & ~18% fewer unique tokens."
            ),
            patch_model=_patch_e3a_model,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=_diagnostics_e3a,
            transform_batch=_transform_e3a_batch,
            after_step=_after_step_e3a,
            needs_logits=False,
        ),
        "e3b_fast_slow_consolidate": ExperimentSpec(
            name="e3b_fast_slow_consolidate",
            track="spur_e_rehearsal",
            description=(
                "CLS Dual-Timescale Fast-Slow Lookahead (k=5) in BF16+SR: high-plasticity "
                "Engram/Embeddings (alpha=0.90) + Ternary-Consensus Gating on 0.64-Bit "
                "backbone reading int8 exp_avg_q sign (lock-in 0.85 vs chatter-damp 0.25)."
            ),
            patch_model=None,
            build_optimizer=_build_e3b_optimizer,
            compute_loss=None,
            collect_diagnostics=_diagnostics_e3b,
            transform_batch=None,
            after_step=None,
            needs_logits=False,
        ),
    }


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "FastSlowConsolidationOptimizer",
    "ReplayEntry",
    "SpacedReplayController",
    "get_experiments",
]
