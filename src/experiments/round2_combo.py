"""Round-2 "Frankenstein-vNext" Super-Multiplier Combinations (Strictly Iso-Byte <= Baseline).

Composes ONLY the empirically verified, mutually orthogonal Round-1 winners across all tracks
into two clean Round-2 2,500-step finale candidates (both strictly ``-298 B`` SMALLER than
the 40M baseline packed inference footprint of ``51.2634 MiB``, with ``<= 5.7 B/Param`` static
training memory and 100% pure L2R evaluation):

1. ``r2_super_vnext`` (Primary Headline — Iso-Byte, Iso-Step, Iso-Token Compute/Step TVM):
   - Axis 1 (Spur B): ``b2_normuon_int8_sr`` (NS5 + long-axis NorMuon + int8+SR momentum, 5.67 B/p)
   - Axis 2 (Spur A): ``a2_engram_int4_ste`` (per-row symmetric INT4 STE -> 3.555x rows, -320 B)
   - Axis 3 (Spur C2): ``c2_mla_value_res`` (layer-0 compressed c_kv_0 residual, +22 B, 0 KV-cache B)
   - Axis 4 (Spur C1): ``c1_mtp_t2`` (training-only DeepSeek-V3 MTP-2 head, lambda=0.25, 0 B inf)
   - Axis 5 (Spur E4A): ``e4a_entity_contrastive_nce`` (128-d synonym-safe InfoNCE, lambda=0.025, 0 params)
   - Axis 6 (Spur E4B): ``e4b_ngram_future_bag`` (512-d 6-step IDF bag, lambda=0.035 + final-15% L2R cooldown, 0 B inf)
   - Axis 7 (Spur E1B): ``e1b_span_denoise_aux`` (unsupervised IDF multi-span cloze, rate=0.30 + final-15% L2R cooldown, 0 B inf)

2. ``r2_super_rehearsal`` (Data-Efficiency Unique-Token TVM Gate):
   - Everything in ``r2_super_vnext`` PLUS ``ContrastAwareSpacedReplayController`` (``e3a`` upgraded
     with origin-blind scale-invariant within-window contrast ``(p95 - p50) / max(p50, 0.5)``
     alongside ``p65..p95`` so BOTH dense web prose AND lower-loss structured factual passages are
     consolidated, paired with Active-Recall ``e1b`` cloze on replayed windows during steps 1..85%
     and pure L2R polish during the final-15% cooldown).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments import ExperimentSpec
from src.experiments.dense_signal import (
    collect_diagnostics_c1_mtp_t2,
    collect_diagnostics_c2_mla_value_res,
    compute_loss_c1_mtp_t2,
    patch_model_c1_mtp_t2,
    patch_model_c2_mla_value_res,
)
from src.experiments.muon_qat import (
    _build_muon_optimizer_from_cfg,
    collect_diagnostics as collect_muon_diagnostics,
)
from src.experiments.product_engram import (
    collect_engram_diagnostics,
    patch_a2_engram_int4_ste,
)
from src.experiments.token_multiplier_wild import (
    _after_step_e4a,
    _after_step_e4b,
    _collect_e4a_diagnostics,
    _collect_e4b_diagnostics,
    _compute_e4a_loss,
    _compute_e4b_loss,
    _patch_e4a_model,
    _patch_e4b_model,
)
from src.experiments.token_multiview import apply_span_denoise_batch
from src.experiments.token_rehearsal import (
    ReplayEntry,
    SpacedReplayController,
    _RunningEMAStats,
    _goldilocks_score,
    _hash_token_row,
)

TRACK_NAME = "round2_combo"

# Locked Round-2 Hyperparameters (agreed across #79, #81, #82, #83)
R2_C2_INIT_BIAS = -4.0
R2_C2_GATE_SCALE = 12.0
R2_C1_LAMBDA_MTP = 0.25
R2_E4A_LAMBDA_NCE = 0.025
R2_E4B_LAMBDA_BAG = 0.035
R2_E1B_BASE_RATE = 0.30
R2_E1B_FRESH_RATE_WITH_REHEARSAL = 0.22
R2_TAIL_COOLDOWN_FRAC = 0.15


def l2r_tail_cooldown_scale(
    step: int,
    total_steps: int,
    tail_fraction: float = R2_TAIL_COOLDOWN_FRAC,
) -> float:
    """Return 1.0 during main training, annealing linearly to 0.0 over the final tail_fraction."""
    if total_steps <= 1 or tail_fraction <= 0.0:
        return 1.0
    start_cd = int(round(float(total_steps) * (1.0 - tail_fraction)))
    start_cd = max(1, min(total_steps - 1, start_cd))
    if step <= start_cd:
        return 1.0
    if step >= total_steps:
        return 0.0
    return max(0.0, 1.0 - float(step - start_cd) / float(max(1, total_steps - start_cd)))


def _resolve_total_steps(cfg: Any, default: int = 2500) -> int:
    if cfg is None:
        return int(default)
    trn = getattr(cfg, "training", None)
    if trn is not None and hasattr(trn, "max_steps"):
        return max(1, int(trn.max_steps))
    if isinstance(cfg, dict):
        t_sec = cfg.get("training", {})
        if isinstance(t_sec, dict) and "max_steps" in t_sec:
            return max(1, int(t_sec["max_steps"]))
    return int(default)


def _resolve_seed(cfg: Any, default: int = 42) -> int:
    if cfg is None:
        return int(default)
    if hasattr(cfg, "seed"):
        return int(cfg.seed)
    if isinstance(cfg, dict) and "seed" in cfg:
        return int(cfg["seed"])
    return int(default)


def _compute_window_contrast_stats(
    tok_nll: torch.Tensor,
    valid_mask: torch.Tensor,
    q_low: float = 0.65,
    q_high: float = 0.95,
) -> tuple[float, float, float, int]:
    """Return ``(win_mean, upper_q_mean, within_window_contrast, valid_count)``.

    Scale-invariant within-window contrast ``(p95 - p50) / max(p50, 0.5)`` stays 100%
    domain-blind while surfacing structured high-knowledge passages (facts, code, math)
    whose absolute window mean sits below high-entropy web prose.
    """
    valid_nll = tok_nll[valid_mask]
    n_valid = int(valid_nll.numel())
    if n_valid == 0:
        return 0.0, 0.0, 0.0, 0
    win_mean = float(valid_nll.mean().item())
    sorted_vals, _ = torch.sort(valid_nll)
    lo = min(n_valid - 1, max(0, int(math.floor(n_valid * q_low))))
    hi = min(n_valid, max(lo + 1, int(math.ceil(n_valid * q_high))))
    upper_mean = float(sorted_vals[lo:hi].mean().item())
    p50_idx = min(n_valid - 1, max(0, int(math.floor(0.50 * (n_valid - 1)))))
    p95_idx = min(n_valid - 1, max(0, int(math.floor(0.95 * (n_valid - 1)))))
    p50 = float(sorted_vals[p50_idx].item())
    p95 = float(sorted_vals[p95_idx].item())
    contrast = max(0.0, (p95 - p50) / max(p50, 0.5))
    return win_mean, upper_mean, contrast, n_valid


class ContrastAwareSpacedReplayController(SpacedReplayController):
    """Spaced-repetition controller upgraded with origin-blind within-window contrast (#71).

    Preserves 100% pure L2R windows inside the CPU ring buffer even when paired with
    Active-Recall ``e1b`` multi-span cloze on replayed windows (zero double-sentinel corruption).
    """

    def __init__(
        self,
        *,
        contrast_weight: float = 0.85,
        z_contrast_max: float = 3.50,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.contrast_weight = float(contrast_weight)
        self.z_contrast_max = float(z_contrast_max)
        self._ema_contrast = _RunningEMAStats(decay=0.96, min_std=0.20)
        self.total_admitted_via_contrast: int = 0
        self.total_active_recall_replays: int = 0

    @torch.no_grad()
    def _score_batch_windows_with_contrast(
        self,
        model: nn.Module,
        batch: dict[str, Any],
        base_out: dict[str, torch.Tensor],
    ) -> list[tuple[float, float, float, int]]:
        inp: torch.Tensor = batch["input_ids"]
        lbl: torch.Tensor = batch["labels"]
        bsz, seq_len = int(inp.shape[0]), int(inp.shape[1])

        logits = base_out.get("logits", None)
        if logits is not None and logits.ndim == 3 and logits.shape[0] == bsz:
            results: list[tuple[float, float, float, int]] = []
            for b in range(bsz):
                shift_logits = logits[b, :-1, :].detach().float()
                shift_labels = lbl[b, 1:].to(device=shift_logits.device, dtype=torch.long)
                tok_nll = F.cross_entropy(
                    shift_logits, shift_labels, ignore_index=-100, reduction="none"
                )
                results.append(
                    _compute_window_contrast_stats(
                        tok_nll, shift_labels != -100, self.upper_q_low, self.upper_q_high
                    )
                )
            return results

        hidden = self._captured_hidden
        lm_head = getattr(model, "lm_head", None)
        if hidden is None or lm_head is None or hidden.shape[0] != bsz:
            scalar_loss = (
                float(base_out["loss"].detach().float().item()) if "loss" in base_out else 0.0
            )
            return [(scalar_loss, scalar_loss, 0.0, max(1, seq_len - 1)) for _ in range(bsz)]

        if hidden.shape[1] > seq_len:
            hidden = hidden[:, -seq_len:, :]

        w = lm_head.weight.detach()
        bias = lm_head.bias.detach() if lm_head.bias is not None else None
        results = []
        chunk = max(16, self.score_chunk_tokens)
        n_pos = seq_len - 1

        for b in range(bsz):
            h_row = hidden[b, :-1, :]
            y_row = lbl[b, 1:].to(device=h_row.device, dtype=torch.long)
            if h_row.dtype != w.dtype:
                h_row = h_row.to(w.dtype)

            nll_parts: list[torch.Tensor] = []
            for start in range(0, n_pos, chunk):
                end = min(start + chunk, n_pos)
                logits_c = F.linear(h_row[start:end], w, bias).float()
                nll_c = F.cross_entropy(
                    logits_c, y_row[start:end], ignore_index=-100, reduction="none"
                )
                nll_parts.append(nll_c)
                del logits_c

            tok_nll = torch.cat(nll_parts, dim=0) if len(nll_parts) > 1 else nll_parts[0]
            results.append(
                _compute_window_contrast_stats(
                    tok_nll, y_row != -100, self.upper_q_low, self.upper_q_high
                )
            )
        return results

    def after_step(
        self,
        model: nn.Module,
        batch: dict[str, Any],
        base_out: dict[str, torch.Tensor],
        step: int,
    ) -> None:
        """Score windows, update fresh-L2R-only EMAs, and admit pure L2R windows."""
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

            cloze_rows: set[int] = set(batch.get("_r2_cloze_rows", ()))
            raw_pre = batch.get("_r2_pre_cloze", None)
            raw_inp = raw_pre["input_ids"] if isinstance(raw_pre, dict) else inp
            raw_lbl = raw_pre["labels"] if isinstance(raw_pre, dict) else lbl

            n_replayed = len(replaced_slots)
            n_fresh = bsz - n_replayed
            self.total_steps += 1
            self.total_windows_processed += bsz
            self.fresh_windows_seen += n_fresh
            self.replay_windows_injected += n_replayed
            self.total_tokens_processed += bsz * seq_len
            self.unique_source_tokens_seen += n_fresh * seq_len

            win_stats = self._score_batch_windows_with_contrast(model, batch, base_out)

            # Update EMAs strictly from pure un-clozed fresh L2R rows (zero replay/cloze bias!)
            pure_fresh_rows = [
                b for b in range(bsz) if (b not in replaced_slots) and (b not in cloze_rows)
            ]
            fresh_uppers = [win_stats[b][1] for b in pure_fresh_rows if win_stats[b][3] > 0]
            fresh_means = [win_stats[b][0] for b in pure_fresh_rows if win_stats[b][3] > 0]
            fresh_contrasts = [win_stats[b][2] for b in pure_fresh_rows if win_stats[b][3] > 0]

            ema_bootstrapped = False
            if self._ema_upper.count == 0 and fresh_uppers:
                self._ema_upper.update(fresh_uppers)
                self._ema_mean.update(fresh_means)
                self._ema_contrast.update(fresh_contrasts)
                ema_bootstrapped = True
            cur_ema_upper = self._ema_upper.mean

            # 1. Process replayed rows: closed-loop realized info-gain & expanding schedule
            for row_idx, entry_id in replaced_slots.items():
                entry = self._entries.get(entry_id)
                if entry is None:
                    continue
                win_mean, win_upper, _win_c, valid_n = win_stats[row_idx]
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
                is_mastered = (
                    z_u_new < self.mastery_z_threshold
                    or win_upper <= self.mastery_ratio * max(entry.initial_upper_nll, 1e-6)
                )
                if is_mastered:
                    self._remove_entry(entry_id)
                    self.total_graduated_mastered += 1
                    continue

                is_noise = realized_gain <= self.noise_min_gain and z_u_new > self.noise_z_upper
                if is_noise:
                    self._remove_entry(entry_id)
                    self.total_evicted_noise += 1
                    continue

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
                gain_sig = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, 2.0 * realized_gain))))
                entry.priority = (
                    0.50
                    * _goldilocks_score(z_u_new, self.z_center, self.z_tau_low, self.z_tau_high)
                    + 0.75 * gain_sig
                    + 0.20
                )

            # 2. Admit pure un-clozed fresh L2R rows using BOTH upper-quartile & within-window contrast
            if step >= self.warmup_admit_step and self._ema_upper.count >= 8 and pure_fresh_rows:
                raw_inp_i32 = raw_inp.detach().to(device="cpu", dtype=torch.int32)
                raw_lbl_i32 = raw_lbl.detach().to(device="cpu", dtype=torch.int32)
                ctx_i32 = (
                    ctx.detach().to(device="cpu", dtype=torch.int32) if ctx is not None else None
                )
                for b in pure_fresh_rows:
                    win_mean, win_upper, win_c, valid_n = win_stats[b]
                    if valid_n == 0 or not math.isfinite(win_upper) or not math.isfinite(win_mean):
                        continue
                    z_u = self._ema_upper.zscore(win_upper)
                    z_m = self._ema_mean.zscore(win_mean)
                    z_c = self._ema_contrast.zscore(win_c)

                    if (
                        z_m > self.z_mean_noise_max
                        or z_u > self.z_admit_max
                        or z_c > self.z_contrast_max
                    ):
                        self.total_rejected_noise += 1
                        continue

                    z_eff = max(z_u, self.contrast_weight * z_c)
                    if z_eff < self.z_admit_min:
                        self.total_rejected_easy += 1
                        continue

                    via_contrast = (z_u < self.z_admit_min) and (
                        self.contrast_weight * z_c >= self.z_admit_min
                    )

                    row_inp = raw_inp_i32[b].clone()
                    row_lbl = raw_lbl_i32[b].clone()
                    row_ctx = ctx_i32[b].clone() if ctx_i32 is not None else None
                    c_hash = _hash_token_row(row_inp)
                    score = _goldilocks_score(
                        min(z_eff, self.z_admit_max),
                        self.z_center,
                        self.z_tau_low,
                        self.z_tau_high,
                    )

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
                    prev_admitted = self.total_admitted
                    self._insert_entry(entry)
                    if via_contrast and self.total_admitted > prev_admitted:
                        self.total_admitted_via_contrast += 1

            if fresh_uppers and not ema_bootstrapped:
                self._ema_upper.update(fresh_uppers)
                self._ema_mean.update(fresh_means)
                self._ema_contrast.update(fresh_contrasts)
        finally:
            self._captured_hidden = None
            self._last_manifest = None

    def collect_diagnostics(self, model: nn.Module) -> dict[str, float]:
        diag = super().collect_diagnostics(model)
        diag["rehearsal_ema_within_window_contrast"] = round(self._ema_contrast.mean, 5)
        diag["rehearsal_admitted_via_contrast"] = float(self.total_admitted_via_contrast)
        diag["rehearsal_active_recall_replays"] = float(self.total_active_recall_replays)
        return diag


@dataclass
class _Round2ComboState:
    variant: str
    total_steps: int
    seed: int
    vocab_size: int
    tail_cooldown_frac: float
    e1b_base_rate: float
    use_rehearsal: bool
    last_cooldown_scale: float = 1.0
    e1b_windows_total: float = 0.0
    e1b_windows_transformed: float = 0.0
    e1b_bidir_targets: float = 0.0
    e1b_supervised_before: float = 0.0
    e1b_supervised_after: float = 0.0
    e1b_trigrams_preserved: float = 0.0
    e1b_trigrams_total: float = 0.0
    e1b_span_sal_sum: float = 0.0
    e1b_span_sal_cnt: float = 0.0
    e1b_body_sal_sum: float = 0.0
    e1b_body_sal_cnt: float = 0.0
    last_c1_total_loss: float = 0.0
    last_e4a_aux_loss: float = 0.0
    last_e4b_aux_loss: float = 0.0


def _patch_round2_model(
    model: nn.Module,
    cfg: Any,
    *,
    variant: str,
    use_rehearsal: bool,
) -> dict[str, Any]:
    """Attach all 7 orthogonal Round-1 winners (plus optional contrast-aware e3a rehearsal)."""
    total_steps = _resolve_total_steps(cfg, default=2500)
    seed = _resolve_seed(cfg, default=42)
    vocab_size = int(getattr(model.cfg, "vocab_size"))

    # 1. Spur A2: Iso-byte INT4-STE High-Slot Engram (-320 B, 3.555x physical rows)
    a2_meta = patch_a2_engram_int4_ste(model, cfg)
    # 2. Spur C2: Compressed MLA c_kv_0 Value-Residual (+22 B, net -298 B <= baseline)
    c2_meta = patch_model_c2_mla_value_res(
        model, cfg, init_bias=R2_C2_INIT_BIAS, gate_scale=R2_C2_GATE_SCALE
    )
    # 3. Spur C1: Training-only MTP-2 head (0 B inference)
    c1_meta = patch_model_c1_mtp_t2(model, cfg, lambda_mtp=R2_C1_LAMBDA_MTP)
    # 4. Spur E4A: Zero-param 128-d Synonym-Safe Entity-Contrastive InfoNCE (0 B inference)
    e4a_meta = _patch_e4a_model(model, cfg, lambda_nce=R2_E4A_LAMBDA_NCE)
    # 5. Spur E4B: Training-only 512-d 6-Step IDF Future Bag (moderated lambda + tail cooldown, 0 B inf)
    e4b_meta = _patch_e4b_model(model, cfg, lambda_bag=R2_E4B_LAMBDA_BAG)

    # 6. Spur B2 metadata tags (for muon_qat diagnostics & clarity)
    setattr(model, "_muon_qat_mode", "b2_normuon_int8_sr")
    setattr(model, "_muon_qat_momentum_dtype", "int8")
    setattr(model, "_muon_qat_normuon", True)

    rehearsal_meta: dict[str, Any] = {}
    if use_rehearsal:
        ctrl = ContrastAwareSpacedReplayController(seed=seed)
        ctrl.attach_hidden_hook(model)
        setattr(model, "_r2_rehearsal_controller", ctrl)
        rehearsal_meta = {
            "r2_rehearsal_enabled": True,
            "r2_rehearsal_intervals": list(ctrl.intervals),
            "r2_rehearsal_contrast_weight": ctrl.contrast_weight,
        }

    state = _Round2ComboState(
        variant=variant,
        total_steps=total_steps,
        seed=seed,
        vocab_size=vocab_size,
        tail_cooldown_frac=R2_TAIL_COOLDOWN_FRAC,
        e1b_base_rate=R2_E1B_FRESH_RATE_WITH_REHEARSAL if use_rehearsal else R2_E1B_BASE_RATE,
        use_rehearsal=use_rehearsal,
    )
    setattr(model, "_r2_combo_state", state)

    return {
        "r2_variant": variant,
        "r2_total_steps": total_steps,
        "r2_tail_cooldown_frac": R2_TAIL_COOLDOWN_FRAC,
        "r2_e1b_base_rate": state.e1b_base_rate,
        "r2_e4b_lambda_bag": R2_E4B_LAMBDA_BAG,
        "r2_a2_engram_bytes": a2_meta.get("packed_engram_bytes", 0),
        "r2_c2_extra_bytes": c2_meta.get("c2_extra_inference_bytes", 22),
        "r2_c1_train_only_params": c1_meta.get("c1_mtp_training_only_params", 0),
        "r2_e4a_extra_params": e4a_meta.get("e4a_extra_params", 0),
        "r2_e4b_train_only_params": e4b_meta.get("e4b_train_only_params", 0),
        **rehearsal_meta,
    }


def _build_round2_optimizer(model: nn.Module, cfg: Any) -> torch.optim.Optimizer:
    """Build Spur B2 quantized 8-bit NorMuon-QAT (int8+SR momentum + long-axis NorMuon)."""
    return _build_muon_optimizer_from_cfg(
        model,
        cfg,
        momentum_dtype="int8",
        momentum_stochastic_rounding=True,
        normuon=True,
        spectral_balance=False,
        sr_seed=_resolve_seed(cfg, default=42),
    )


def _record_e1b_stats(state: _Round2ComboState, stats: dict[str, float]) -> None:
    state.e1b_windows_total += stats.get("windows_total", 0.0)
    state.e1b_windows_transformed += stats.get("windows_transformed", 0.0)
    state.e1b_bidir_targets += stats.get("bidir_targets", 0.0)
    state.e1b_supervised_before += stats.get("supervised_before", 0.0)
    state.e1b_supervised_after += stats.get("supervised_after", 0.0)
    state.e1b_trigrams_preserved += stats.get("trigrams_preserved", 0.0)
    state.e1b_trigrams_total += stats.get("trigrams_total", 0.0)
    state.e1b_span_sal_sum += stats.get("span_salience_sum", 0.0)
    state.e1b_span_sal_cnt += stats.get("span_salience_count", 0.0)
    state.e1b_body_sal_sum += stats.get("body_salience_sum", 0.0)
    state.e1b_body_sal_cnt += stats.get("body_salience_count", 0.0)


def _transform_round2_batch(
    batch: dict[str, Any],
    step: int,
    model: nn.Module,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply optional e3a spaced replay + e1b IDF multi-span cloze with final-15% L2R cooldown."""
    state: _Round2ComboState | None = getattr(model, "_r2_combo_state", None)
    if state is None or not model.training:
        return batch, {"unique_tokens_delta": int(batch["input_ids"].numel())}

    cooldown = l2r_tail_cooldown_scale(step, state.total_steps, state.tail_cooldown_frac)
    state.last_cooldown_scale = cooldown

    meta: dict[str, Any] = {
        "unique_tokens_delta": int(batch.get("unique_tokens_delta", int(batch["input_ids"].numel()))),
        "r2_cooldown_scale": cooldown,
    }
    work_batch = batch
    replaced_slots: dict[int, int] = {}

    # Stage 1 (r2_super_rehearsal only): Inject due spaced-repetition windows (pure L2R)
    ctrl: ContrastAwareSpacedReplayController | None = getattr(
        model, "_r2_rehearsal_controller", None
    )
    if state.use_rehearsal and ctrl is not None:
        work_batch, reh_meta = ctrl.transform_batch(batch, step, model)
        meta.update(reh_meta)
        manifest = work_batch.get("_rehearsal_manifest")
        if isinstance(manifest, dict):
            replaced_slots = dict(manifest.get("replaced_slots", {}))
        # Preserve pure pre-cloze L2R tensors so rehearsal buffer NEVER stores sentinel-corrupted rows
        work_batch["_r2_pre_cloze"] = {
            "input_ids": work_batch["input_ids"].clone(),
            "labels": work_batch["labels"].clone(),
        }

    # Stage 2: e1b IDF Multi-Span Cloze with final-15% L2R cooldown
    eff_fresh_rate = state.e1b_base_rate * cooldown
    eos_id = work_batch.get("eos_token_id", None)
    inp: torch.Tensor = work_batch["input_ids"]
    lbl: torch.Tensor | None = work_batch.get("labels", None)
    bsz = int(inp.shape[0])

    if eff_fresh_rate <= 1e-6 and (not replaced_slots or cooldown <= 1e-6):
        work_batch["_r2_cloze_rows"] = set()
        return work_batch, meta

    if not state.use_rehearsal or not replaced_slots:
        # Pure vNext path (or rehearsal step before any replays are due): standard e1b on batch
        new_inp, new_lbl, stats = apply_span_denoise_batch(
            inp,
            lbl,
            vocab_size=state.vocab_size,
            eos_token_id=int(eos_id) if eos_id is not None else None,
            step=step,
            denoise_rate=eff_fresh_rate,
            seed=state.seed,
        )
        _record_e1b_stats(state, stats)
        cloze_rows = {b for b in range(bsz) if not torch.equal(inp[b], new_inp[b])}
        out_batch = dict(work_batch)
        out_batch["input_ids"] = new_inp
        out_batch["labels"] = new_lbl
        out_batch["_r2_cloze_rows"] = cloze_rows
        return out_batch, meta

    # Active-Recall Spaced Multi-View:
    # - Replayed slots get Active-Recall e1b cloze (probability == cooldown)
    # - Fresh slots get gentle e1b cloze (rate == eff_fresh_rate), leaving ~78% pure L2R for buffer
    out_inp = inp.clone()
    out_lbl = (lbl.clone() if lbl is not None else inp.clone())
    cloze_rows_set: set[int] = set()

    fresh_idx = [b for b in range(bsz) if b not in replaced_slots]
    replay_idx = [b for b in range(bsz) if b in replaced_slots]

    if fresh_idx and eff_fresh_rate > 1e-6:
        f_t = inp[fresh_idx]
        f_l = out_lbl[fresh_idx]
        new_f_t, new_f_l, f_stats = apply_span_denoise_batch(
            f_t,
            f_l,
            vocab_size=state.vocab_size,
            eos_token_id=int(eos_id) if eos_id is not None else None,
            step=step,
            denoise_rate=eff_fresh_rate,
            seed=state.seed,
        )
        _record_e1b_stats(state, f_stats)
        for local_i, b in enumerate(fresh_idx):
            if not torch.equal(f_t[local_i], new_f_t[local_i]):
                cloze_rows_set.add(b)
            out_inp[b] = new_f_t[local_i]
            out_lbl[b] = new_f_l[local_i]

    if replay_idx and cooldown > 1e-6:
        rng_ar = random.Random(state.seed ^ (step * 0x9E3779B1))
        active_replay_idx = [b for b in replay_idx if rng_ar.random() < cooldown]
        if active_replay_idx:
            r_t = inp[active_replay_idx]
            r_l = out_lbl[active_replay_idx]
            new_r_t, new_r_l, r_stats = apply_span_denoise_batch(
                r_t,
                r_l,
                vocab_size=state.vocab_size,
                eos_token_id=int(eos_id) if eos_id is not None else None,
                step=step + 100_003,
                denoise_rate=1.0,
                seed=state.seed + 17,
                force_transform_all=True,
            )
            _record_e1b_stats(state, r_stats)
            for local_i, b in enumerate(active_replay_idx):
                if not torch.equal(r_t[local_i], new_r_t[local_i]):
                    cloze_rows_set.add(b)
                    if ctrl is not None:
                        ctrl.total_active_recall_replays += 1
                out_inp[b] = new_r_t[local_i]
                out_lbl[b] = new_r_l[local_i]

    out_batch = dict(work_batch)
    out_batch["input_ids"] = out_inp
    out_batch["labels"] = out_lbl
    out_batch["_r2_cloze_rows"] = cloze_rows_set
    return out_batch, meta


def _compute_round2_loss(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Single-CE combined loss: base_CE (ONCE!) + c1_mtp_t2 + e4a_nce + cooldown * e4b_bag.

    Hook-ordering invariant: ``compute_loss_c1_mtp_t2`` reuses ``model.embed_out_proj`` on a
    ``(B, T - 2)`` MTP tensor, which would overwrite ``embed_out_proj`` forward hooks installed
    by ``e4a`` and ``e3a``. We therefore consume ``e4a``/``e4b`` and snapshot ``e3a`` BEFORE
    calling ``c1``, then clear ``e4a``'s re-fired cache and restore ``e3a``'s snapshot after ``c1``.
    """
    state: _Round2ComboState | None = getattr(model, "_r2_combo_state", None)
    base_loss = base_out["loss"]
    if state is None or not model.training:
        return base_loss

    ctrl: ContrastAwareSpacedReplayController | None = getattr(
        model, "_r2_rehearsal_controller", None
    )
    saved_ctrl_hidden = ctrl._captured_hidden if ctrl is not None else None

    # 1. Pass zero base_out to e4a & e4b BEFORE c1 touches embed_out_proj (primary CE NEVER doubled!)
    zero_base_out = {"loss": base_loss.new_zeros((), dtype=torch.float32)}
    e4a_aux = _compute_e4a_loss(model, batch, zero_base_out, step)

    cooldown = l2r_tail_cooldown_scale(step, state.total_steps, state.tail_cooldown_frac)
    state.last_cooldown_scale = cooldown
    if cooldown > 1e-6:
        e4b_aux_raw = _compute_e4b_loss(model, batch, zero_base_out, step)
        e4b_aux = cooldown * e4b_aux_raw.float()
    else:
        # Pure L2R cooldown tail: skip e4b computation and clear hook reference cleanly
        e4b_state = getattr(model, "_e4b_state", None)
        if e4b_state is not None:
            e4b_state.last_norm_hidden = None
        e4b_aux = base_loss.new_zeros((), dtype=torch.float32)

    # 2. c1_mtp_t2 returns (base_loss + lambda_mtp * mtp_loss) -> primary CE counted EXACTLY ONCE
    loss_with_c1 = compute_loss_c1_mtp_t2(model, batch, base_out, step)

    # 3. Clean up side-effects of c1 re-invoking model.embed_out_proj on (B, T - 2)
    e4a_state = getattr(model, "_e4a_state", None)
    if e4a_state is not None:
        e4a_state.last_hidden = None
    if ctrl is not None:
        ctrl._captured_hidden = saved_ctrl_hidden

    with torch.no_grad():
        state.last_c1_total_loss = float(loss_with_c1.detach().float().item())
        state.last_e4a_aux_loss = float(e4a_aux.detach().float().item())
        state.last_e4b_aux_loss = float(e4b_aux.detach().float().item())

    return loss_with_c1.float() + e4a_aux.float() + e4b_aux


def _after_step_round2(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    """Clear ALL read-only hook caches and update optional e3a rehearsal controller."""
    c1_state = getattr(model, "_dense_signal_c1_state", None)
    if c1_state is not None:
        c1_state.last_norm_hidden = None
    _after_step_e4a(model, batch, base_out, step)
    _after_step_e4b(model, batch, base_out, step)

    ctrl: ContrastAwareSpacedReplayController | None = getattr(
        model, "_r2_rehearsal_controller", None
    )
    if ctrl is not None:
        ctrl.after_step(model, batch, base_out, step)


def _collect_round2_diagnostics(model: nn.Module) -> dict[str, float]:
    """Aggregate mechanistic diagnostics across all 7(+1) composed Round-2 winners."""
    diag: dict[str, float] = {}
    diag.update(collect_muon_diagnostics(model))
    diag.update(collect_engram_diagnostics(model))
    diag.update(collect_diagnostics_c1_mtp_t2(model))
    diag.update(collect_diagnostics_c2_mla_value_res(model))
    diag.update(_collect_e4a_diagnostics(model))
    diag.update(_collect_e4b_diagnostics(model))

    ctrl: ContrastAwareSpacedReplayController | None = getattr(
        model, "_r2_rehearsal_controller", None
    )
    if ctrl is not None:
        diag.update(ctrl.collect_diagnostics(model))

    state: _Round2ComboState | None = getattr(model, "_r2_combo_state", None)
    if state is not None:
        win_tot = max(1.0, state.e1b_windows_total)
        sup_bef = max(1.0, state.e1b_supervised_before)
        tri_tot = max(1.0, state.e1b_trigrams_total)
        span_sal = state.e1b_span_sal_sum / max(1.0, state.e1b_span_sal_cnt)
        body_sal = state.e1b_body_sal_sum / max(1.0, state.e1b_body_sal_cnt)
        diag.update(
            {
                "r2_cooldown_scale_last": round(state.last_cooldown_scale, 5),
                "r2_e1b_transform_rate_actual": round(state.e1b_windows_transformed / win_tot, 5),
                "r2_e1b_supervised_token_ratio": round(state.e1b_supervised_after / sup_bef, 5),
                "r2_e1b_bidir_target_frac": round(state.e1b_bidir_targets / sup_bef, 5),
                "r2_e1b_engram_trigram_preserve": round(state.e1b_trigrams_preserved / tri_tot, 5)
                if state.e1b_trigrams_total > 0
                else 1.0,
                "r2_e1b_salience_enrichment": round(span_sal / max(1e-6, body_sal), 4)
                if state.e1b_span_sal_cnt > 0 and state.e1b_body_sal_cnt > 0
                else 1.0,
                "r2_last_c1_total_loss": round(state.last_c1_total_loss, 5),
                "r2_last_e4a_aux_loss": round(state.last_e4a_aux_loss, 5),
                "r2_last_e4b_aux_loss": round(state.last_e4b_aux_loss, 5),
            }
        )
    return diag


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the 2 locked Round-2 Super-Multiplier Finale combinations."""
    specs = [
        ExperimentSpec(
            name="r2_super_vnext",
            track=TRACK_NAME,
            description=(
                "Round-2 Iso-Byte Super-Multiplier (-298 B vs baseline, <=5.7 B/p): "
                "b2_normuon_int8_sr + a2_engram_int4_ste + c2_mla_value_res + c1_mtp_t2 + "
                "e4a_entity_contrastive_nce + e4b_ngram_future_bag (0.035, 15% cooldown) + "
                "e1b_span_denoise_aux (0.30, 15% L2R cooldown)."
            ),
            patch_model=lambda model, cfg: _patch_round2_model(
                model, cfg, variant="r2_super_vnext", use_rehearsal=False
            ),
            build_optimizer=_build_round2_optimizer,
            compute_loss=_compute_round2_loss,
            collect_diagnostics=_collect_round2_diagnostics,
            transform_batch=_transform_round2_batch,
            after_step=_after_step_round2,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="r2_super_rehearsal",
            track=TRACK_NAME,
            description=(
                "Round-2 Data-Efficiency Super-Multiplier (-298 B vs baseline, <=5.7 B/p): "
                "r2_super_vnext + contrast-aware e3a_spaced_replay (within-window contrast + "
                "p65..p95 + Active-Recall e1b on replays + 15% L2R tail cooldown)."
            ),
            patch_model=lambda model, cfg: _patch_round2_model(
                model, cfg, variant="r2_super_rehearsal", use_rehearsal=True
            ),
            build_optimizer=_build_round2_optimizer,
            compute_loss=_compute_round2_loss,
            collect_diagnostics=_collect_round2_diagnostics,
            transform_batch=_transform_round2_batch,
            after_step=_after_step_round2,
            needs_logits=False,
        ),
    ]
    return {s.name: s for s in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "ContrastAwareSpacedReplayController",
    "EXPERIMENTS",
    "get_experiments",
    "l2r_tail_cooldown_scale",
]
