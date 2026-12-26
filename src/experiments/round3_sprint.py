"""Round-3 Sprint Experiments: Blackwell Production Core & Muon × Hyperloop-mHC.

Implements two laser-focused 2,500-step experiments on top of fast batched/compiled
8-bit NorMuon-QAT (``b2_normuon_int8_sr``) with zero-stall CUDA-event step timing
diagnostics (``opt_step_ms_mean``, ``fwd_bwd_ms_mean``) and zero base-file edits:

1. ``r3_prod_core`` (Blackwell Production Zero-Restart Core):
   - Stack: ``b2_normuon_int8_sr`` (fast/compiled step) + ``c1_mtp_t2(lambda=0.25)``
     + ``e4a_entity_contrastive_nce(lambda=0.025)``
     + ``c2_mla_value_res(init_bias=-4.0, gate_scale=12.0)``.
   - Explicitly NO ``e1b``, NO ``e4b``, NO ``a2`` -> preserves 100% BF16 Engram shapes
     for zero-restart Blackwell resume (+22 B total inference delta = 51.2634 MiB),
     pure 100% L2R training for maximal verbatim ``fact_exact_span_acc``, and faster
     wall-clock throughput.

2. ``r3_v3_muon_recurrent`` (v3 Breakthrough Hypothesis — Iso-Byte -23.3 KB Smaller):
   - Stack: ``b2_normuon_int8_sr`` (fast/compiled step) + ``d2_recurrent_mhc``
     (1 Prelude + 4 × 1.1557-Bit Core looped 3x + 1 Coda = 14 effective layers,
     exact 2x2 Sinkhorn mHC, 3x iterative Engram re-querying, 51.2406 MiB).
   - Tests whether scale-invariant NS5 orthogonalization erases ``d2``'s +0.0155 AdamW
     FineWeb-Edu Val regression while retaining/amplifying ``d2``'s #1 Fact Recall.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
import time
import types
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
from src.experiments.hyperloop_routing import (
    collect_d2_diagnostics,
    patch_d2_recurrent_mhc,
)
from src.experiments.muon_qat import (
    build_b2_normuon_optimizer,
    collect_diagnostics as collect_muon_diagnostics,
)
from src.experiments.token_multiplier_wild import (
    _E4AContrastiveState,
    _after_step_e4a,
    _collect_e4a_diagnostics,
    _patch_e4a_model,
    _select_contrastive_anchors,
    _shannon_effective_rank,
)

TRACK_NAME = "round3_sprint"

R3_C2_INIT_BIAS = -4.0
R3_C2_GATE_SCALE = 12.0
R3_C1_LAMBDA_MTP = 0.25
R3_E4A_LAMBDA_NCE = 0.025


def _resolve_seed(cfg: Any, default: int = 42) -> int:
    if cfg is None:
        return int(default)
    if hasattr(cfg, "seed"):
        return int(cfg.seed)
    if isinstance(cfg, dict) and "seed" in cfg:
        return int(cfg["seed"])
    return int(default)


class _StepTimingTracker:
    """Zero-stall GPU/CPU timing tracker measuring ``fwd_bwd_ms_mean`` & ``opt_step_ms_mean``.

    Uses non-blocking ``torch.cuda.Event(enable_timing=True)`` triples on CUDA, harvesting
    completed events via ``event.query()`` without forcing any per-step ``cuda.synchronize()``,
    and ``time.perf_counter()`` on CPU. Stored strictly as a non-Module attribute (0 B inference).
    """

    def __init__(self, *, warmup_steps: int = 10, max_pending: int = 64) -> None:
        self.warmup_steps = int(warmup_steps)
        self.max_pending = int(max_pending)
        self.step_count: int = 0
        self._hook_handle: Any = None
        self._is_cuda: bool = False
        self._cur_fwd_start_evt: Any = None
        self._cur_fwd_start_cpu: float | None = None
        self._pending_cuda: deque[tuple[Any, Any, Any]] = deque()
        self.fwd_bwd_ms_sum: float = 0.0
        self.opt_step_ms_sum: float = 0.0
        self.samples: int = 0

    def attach_forward_pre_hook(self, model: nn.Module) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()

        def _pre_fwd(_mod: nn.Module, _inputs: tuple[Any, ...]) -> None:
            if not model.training or not torch.is_grad_enabled():
                return
            # Record only the first forward entry per optimizer step
            if self._cur_fwd_start_evt is not None or self._cur_fwd_start_cpu is not None:
                return
            try:
                ref_dev = next(model.parameters()).device
            except StopIteration:
                ref_dev = torch.device("cpu")
            if ref_dev.type == "cuda" and torch.cuda.is_available():
                self._is_cuda = True
                evt = torch.cuda.Event(enable_timing=True)
                evt.record()
                self._cur_fwd_start_evt = evt
            else:
                self._is_cuda = False
                self._cur_fwd_start_cpu = time.perf_counter()

        self._hook_handle = model.register_forward_pre_hook(_pre_fwd)

    def _drain_ready_cuda(self, *, force_sync: bool = False) -> None:
        if not self._pending_cuda:
            return
        if force_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        while self._pending_cuda:
            fwd_evt, opt_s_evt, opt_e_evt = self._pending_cuda[0]
            if not force_sync and not opt_e_evt.query():
                break
            self._pending_cuda.popleft()
            if fwd_evt is not None:
                self.fwd_bwd_ms_sum += float(fwd_evt.elapsed_time(opt_s_evt))
            self.opt_step_ms_sum += float(opt_s_evt.elapsed_time(opt_e_evt))
            self.samples += 1

    def wrap_optimizer_step(self, optimizer: torch.optim.Optimizer) -> torch.optim.Optimizer:
        """Instrument ``optimizer.step`` as a bound method (100% LambdaLR ``__func__`` compatible)."""
        orig_step = optimizer.step
        tracker = self

        def _timed_step(_self_opt: torch.optim.Optimizer, *args: Any, **kwargs: Any) -> Any:
            tracker.step_count += 1
            record_this = tracker.step_count > tracker.warmup_steps

            if tracker._is_cuda and torch.cuda.is_available():
                fwd_evt = tracker._cur_fwd_start_evt
                tracker._cur_fwd_start_evt = None
                tracker._cur_fwd_start_cpu = None
                if not record_this:
                    return orig_step(*args, **kwargs)
                opt_s = torch.cuda.Event(enable_timing=True)
                opt_e = torch.cuda.Event(enable_timing=True)
                opt_s.record()
                out = orig_step(*args, **kwargs)
                opt_e.record()
                tracker._pending_cuda.append((fwd_evt, opt_s, opt_e))
                if len(tracker._pending_cuda) >= tracker.max_pending:
                    tracker._drain_ready_cuda(force_sync=False)
                return out

            fwd_t0 = tracker._cur_fwd_start_cpu
            tracker._cur_fwd_start_evt = None
            tracker._cur_fwd_start_cpu = None
            t_opt_s = time.perf_counter()
            out = orig_step(*args, **kwargs)
            t_opt_e = time.perf_counter()
            if record_this:
                if fwd_t0 is not None:
                    tracker.fwd_bwd_ms_sum += (t_opt_s - fwd_t0) * 1000.0
                tracker.opt_step_ms_sum += (t_opt_e - t_opt_s) * 1000.0
                tracker.samples += 1
            return out

        optimizer.step = types.MethodType(_timed_step, optimizer)  # type: ignore[method-assign]
        return optimizer

    def clear_turn(self) -> None:
        self._cur_fwd_start_evt = None
        self._cur_fwd_start_cpu = None

    def diagnostics(self) -> dict[str, float]:
        self._drain_ready_cuda(force_sync=True)
        if self.samples <= 0:
            return {
                "opt_step_ms_mean": 0.0,
                "fwd_bwd_ms_mean": 0.0,
                "total_tracked_step_ms_mean": 0.0,
                "opt_step_share_pct": 0.0,
                "timing_samples_recorded": 0.0,
            }
        opt_ms = self.opt_step_ms_sum / float(self.samples)
        fb_ms = self.fwd_bwd_ms_sum / float(self.samples)
        tot_ms = opt_ms + fb_ms
        share = (100.0 * opt_ms / tot_ms) if tot_ms > 1e-9 else 0.0
        return {
            "opt_step_ms_mean": round(opt_ms, 4),
            "fwd_bwd_ms_mean": round(fb_ms, 4),
            "total_tracked_step_ms_mean": round(tot_ms, 4),
            "opt_step_share_pct": round(share, 2),
            "timing_samples_recorded": float(self.samples),
        }


def _build_fast_b2_muon_optimizer(
    model: nn.Module,
    cfg: Any,
    *,
    fast_muon_step: bool = True,
    compile_muon_step: bool = True,
) -> torch.optim.Optimizer:
    """Build quantized 8-bit NorMuon-QAT enabling fast batched & compiled step.

    Leaves ``sr_seed=None`` so ``compile_muon_step=True`` activates cleanly without
    TorchDynamo generator fallback on Linux/Blackwell and Windows fast-CUDA kernels.
    """
    opt = build_b2_normuon_optimizer(
        model,
        cfg,
        fast_muon_step=bool(fast_muon_step),
        compile_muon_step=bool(compile_muon_step),
        sr_seed=None,
    )
    setattr(model, "_r3_optimizer_ref", opt)

    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        tracker.wrap_optimizer_step(opt)
    return opt


def _optimizer_runtime_diagnostics(model: nn.Module) -> dict[str, float]:
    diag: dict[str, float] = {}
    opt = getattr(model, "_r3_optimizer_ref", None)
    if opt is not None:
        if hasattr(opt, "fast_muon_step"):
            diag["r3_fast_muon_step"] = 1.0 if getattr(opt, "fast_muon_step") else 0.0
        if hasattr(opt, "compile_muon_step"):
            diag["r3_compile_muon_step"] = 1.0 if getattr(opt, "compile_muon_step") else 0.0
        if hasattr(opt, "fast_plan_summary") and callable(opt.fast_plan_summary):
            summary = opt.fast_plan_summary()
            if isinstance(summary, dict):
                if "compile_muon_step_active" in summary:
                    diag["r3_compile_muon_step_active"] = (
                        1.0 if summary["compile_muon_step_active"] else 0.0
                    )
                if "num_super_buckets" in summary:
                    diag["r3_num_super_buckets"] = float(summary["num_super_buckets"])
    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        diag.update(tracker.diagnostics())
    return diag


def _compute_e4a_aux_zero_sync(
    model: nn.Module,
    batch: dict[str, Any],
    base_loss: torch.Tensor,
    step: int,
    *,
    diag_every_steps: int = 25,
) -> torch.Tensor:
    """Bit-exact e4a_entity_contrastive_nce auxiliary loss without per-step diagnostic syncs.

    Gates the ``no_grad()`` diagnostic block (7 ``.item()`` syncs + 262k-element GPU
    ``torch.quantile`` sort) to ``step <= 2 or step % diag_every_steps == 0`` (0.0000 math change).
    """
    zero_loss = base_loss.new_zeros((), dtype=torch.float32)
    state: _E4AContrastiveState | None = getattr(model, "_e4a_state", None)
    if state is None:
        return zero_loss

    captured = state.last_hidden
    state.last_hidden = None  # Never retain autograd graph references

    labels = batch.get("labels")
    input_ids = batch.get("input_ids")
    if captured is None or labels is None or input_ids is None or not model.training:
        return zero_loss

    target_len = int(input_ids.shape[1])
    if captured.shape[1] > target_len:
        captured = captured[:, -target_len:, :]

    if target_len < 2 or labels.shape[1] < 2:
        return zero_loss

    lm_head_weight: torch.Tensor = getattr(model, "lm_head").weight
    vocab_size = int(lm_head_weight.shape[0])

    z = captured[:, :-1, :].reshape(-1, captured.shape[-1])
    y = labels[:, 1:].reshape(-1).to(torch.long)

    valid_mask = (y != state.ignore_index) & (y >= 0) & (y < vocab_size)
    z_valid = z[valid_mask].float()
    if z_valid.shape[0] < 4:
        return zero_loss
    y_valid = y[valid_mask]

    u_all = F.normalize(z_valid, p=2, dim=-1, eps=1e-6)
    e_all = F.normalize(
        lm_head_weight.detach().index_select(0, y_valid).float(), p=2, dim=-1, eps=1e-6
    )

    _, inv_idx, counts = torch.unique(y_valid, return_inverse=True, return_counts=True)
    rarity_all = torch.rsqrt(counts.index_select(0, inv_idx).float())
    pos_cos_all = (u_all * e_all).sum(dim=-1)

    sel_idx = _select_contrastive_anchors(rarity_all, pos_cos_all, state.max_anchors)
    u = u_all.index_select(0, sel_idx)
    e = e_all.index_select(0, sel_idx)
    y_s = y_valid.index_select(0, sel_idx)
    rarity_s = rarity_all.index_select(0, sel_idx)
    pos_cos_s = pos_cos_all.index_select(0, sel_idx)

    u_keys = u.detach()
    inv_tau = 1.0 / state.temperature
    s_pos = pos_cos_s * inv_tau
    raw_h_cos = u @ u_keys.t()

    with torch.no_grad():
        sim_e = e @ e.t()
        same_tok = y_s.unsqueeze(1) == y_s.unsqueeze(0)
        synonym_mask = sim_e > state.synonym_cos_cutoff
        exclude_mask = same_tok | synonym_mask
        w_neg = (1.0 - sim_e.clamp(min=0.0, max=state.synonym_cos_cutoff)).clamp(min=1e-4)
        log_w_neg = torch.log(w_neg)

    neg_logits = torch.where(
        exclude_mask,
        torch.full_like(raw_h_cos, float("-inf")),
        raw_h_cos * inv_tau + log_w_neg,
    )

    all_logits = torch.cat([s_pos.unsqueeze(1), neg_logits], dim=1)
    nce_per_anchor = torch.logsumexp(all_logits, dim=1) - s_pos

    w_anchor = rarity_s / rarity_s.mean().clamp(min=1e-6)
    w_anchor = w_anchor.clamp(min=0.35, max=3.0)
    w_anchor = w_anchor / w_anchor.mean().clamp(min=1e-6)
    nce_loss = (nce_per_anchor * w_anchor).mean()

    ramp = min(1.0, float(max(1, step)) / float(max(1, state.warmup_steps)))
    lambda_eff = state.lambda_nce * ramp

    # Periodic diagnostic logging only -> eliminates ~7 CUDA syncs + 262k GPU sort on 96% of steps!
    if step <= 2 or (diag_every_steps > 0 and step % diag_every_steps == 0):
        with torch.no_grad():
            distinct_mask = ~exclude_mask
            if distinct_mask.any():
                distinct_cos = raw_h_cos.detach()[distinct_mask].float()
                offdiag_mean = float(distinct_cos.mean().item())
                offdiag_p95 = float(torch.quantile(distinct_cos, 0.95).item())
            else:
                offdiag_mean = 0.0
                offdiag_p95 = 0.0
            non_same = ~same_tok
            syn_frac = (
                float((synonym_mask & non_same).float().sum().item())
                / float(max(1, int(non_same.sum().item())))
            )
            state.metrics["e4a_effective_rank"] = _shannon_effective_rank(u_keys)
            state.last_rank_step = int(step)
            state.metrics["e4a_nce_loss"] = float(nce_loss.detach().item())
            state.metrics["e4a_lambda_eff"] = float(lambda_eff)
            state.metrics["e4a_pos_cos_mean"] = float(pos_cos_s.detach().mean().item())
            state.metrics["e4a_offdiag_cos_mean"] = offdiag_mean
            state.metrics["e4a_offdiag_cos_p95"] = offdiag_p95
            state.metrics["e4a_synonym_masked_frac"] = syn_frac
            state.metrics["e4a_anchors_used"] = float(u.shape[0])

    return lambda_eff * nce_loss


# =============================================================================
# Experiment 1: r3_prod_core (Blackwell Production Zero-Restart Core)
# =============================================================================


@dataclass
class _R3ProdCoreState:
    last_c1_total_loss: float = 0.0
    last_e4a_aux_loss: float = 0.0


def _patch_r3_prod_core(model: nn.Module, cfg: Any) -> dict[str, Any]:
    """Patch BF16-Engram-compatible Blackwell production core: c2 + c1 + e4a (NO e1b/e4b/a2)."""
    # 1. Spur C2: Compressed MLA c_kv_0 Value-Residual (+22 B, 0 KV-cache B)
    c2_meta = patch_model_c2_mla_value_res(
        model, cfg, init_bias=R3_C2_INIT_BIAS, gate_scale=R3_C2_GATE_SCALE
    )
    # 2. Spur C1: Training-only MTP-2 head (0 B inference)
    c1_meta = patch_model_c1_mtp_t2(model, cfg, lambda_mtp=R3_C1_LAMBDA_MTP)
    # 3. Spur E4A: Zero-param 128-d Synonym-Safe Entity-Contrastive InfoNCE (0 B inference)
    e4a_meta = _patch_e4a_model(model, cfg, lambda_nce=R3_E4A_LAMBDA_NCE)

    # 4. Spur B2 metadata tags + non-blocking step timing tracker
    setattr(model, "_muon_qat_mode", "b2_normuon_int8_sr")
    setattr(model, "_muon_qat_momentum_dtype", "int8")
    setattr(model, "_muon_qat_normuon", True)
    setattr(model, "_r3_prod_core_state", _R3ProdCoreState())

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)

    return {
        "r3_variant": "r3_prod_core",
        "r3_blackwell_engram_compatible": True,
        "r3_c2_extra_bytes": c2_meta.get("extra_inference_bytes_bf16", 22),
        "r3_c1_train_only_params": c1_meta.get("training_only_params", 0),
        "r3_e4a_extra_params": e4a_meta.get("e4a_extra_params", 0),
    }


def _compute_loss_r3_prod_core(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Single-CE loss: base_CE (ONCE!) + c1_mtp_t2 + e4a_nce with strict hook isolation.

    Consumes ``e4a`` BEFORE ``c1_mtp_t2`` so ``c1``'s reuse of ``model.embed_out_proj`` on
    ``(B, T - 2)`` never overwrites ``e4a``'s captured ``(B, T)`` hidden tensor, then clears
    ``e4a``'s re-fired cache immediately after ``c1``.
    """
    base_loss = base_out["loss"]
    state: _R3ProdCoreState | None = getattr(model, "_r3_prod_core_state", None)
    if state is None or not model.training:
        return base_loss

    # 1. Pure e4a auxiliary loss (bit-exact, periodic diagnostics -> zero per-step GPU syncs!)
    e4a_aux = _compute_e4a_aux_zero_sync(model, batch, base_loss, step, diag_every_steps=25)

    # 2. c1_mtp_t2 returns (base_loss + lambda_mtp * mtp_loss) -> primary CE counted ONCE
    loss_with_c1 = compute_loss_c1_mtp_t2(model, batch, base_out, step)

    # 3. Clear re-fired e4a hook from c1's internal embed_out_proj call
    e4a_state = getattr(model, "_e4a_state", None)
    if e4a_state is not None:
        e4a_state.last_hidden = None

    # Keep scalar snapshots purely GPU-free on non-diag steps (read via _e4a_state/c1_state at end)
    if step <= 2 or step % 25 == 0:
        with torch.no_grad():
            state.last_c1_total_loss = float(loss_with_c1.detach().float().item())
            state.last_e4a_aux_loss = float(e4a_aux.detach().float().item())

    return loss_with_c1.float() + e4a_aux.float()


def _after_step_r3_prod_core(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    c1_state = getattr(model, "_dense_signal_c1_state", None)
    if c1_state is not None:
        c1_state.last_norm_hidden = None
    _after_step_e4a(model, batch, base_out, step)
    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        tracker.clear_turn()


def _collect_diagnostics_r3_prod_core(model: nn.Module) -> dict[str, float]:
    diag: dict[str, float] = {}
    diag.update(collect_muon_diagnostics(model))
    diag.update(collect_diagnostics_c1_mtp_t2(model))
    diag.update(collect_diagnostics_c2_mla_value_res(model))
    diag.update(_collect_e4a_diagnostics(model))
    diag.update(_optimizer_runtime_diagnostics(model))

    state: _R3ProdCoreState | None = getattr(model, "_r3_prod_core_state", None)
    if state is not None:
        diag["r3_last_c1_total_loss"] = round(state.last_c1_total_loss, 5)
        diag["r3_last_e4a_aux_loss"] = round(state.last_e4a_aux_loss, 5)
    return diag


# =============================================================================
# Experiment 2: r3_v3_muon_recurrent (b2 NorMuon × d2 Hyperloop-mHC)
# =============================================================================


def _patch_r3_v3_muon_recurrent(model: nn.Module, cfg: Any) -> dict[str, Any]:
    """Patch d2_recurrent_mhc (-23.3 KB smaller) ready for fast b2_normuon_int8_sr."""
    d2_meta = patch_d2_recurrent_mhc(model, cfg)

    setattr(model, "_muon_qat_mode", "b2_normuon_int8_sr")
    setattr(model, "_muon_qat_momentum_dtype", "int8")
    setattr(model, "_muon_qat_normuon", True)

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)

    return {
        "r3_variant": "r3_v3_muon_recurrent",
        "r3_d2_core_target_bits": d2_meta.get("core_target_bits", 0.0),
        "r3_d2_effective_layers": d2_meta.get("effective_layers", 14),
        "r3_d2_iso_byte_delta_bytes": d2_meta.get("iso_byte_delta_bytes", 0),
    }


def _after_step_r3_v3_muon_recurrent(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    del batch, base_out, step
    tracker: _StepTimingTracker | None = getattr(model, "_r3_timing_tracker", None)
    if tracker is not None:
        tracker.clear_turn()


def _collect_diagnostics_r3_v3_muon_recurrent(model: nn.Module) -> dict[str, float]:
    # Verified zero key collision between collect_d2_diagnostics and collect_muon_diagnostics (#95)
    diag: dict[str, float] = {}
    diag.update(collect_d2_diagnostics(model))
    diag.update(collect_muon_diagnostics(model))
    diag.update(_optimizer_runtime_diagnostics(model))
    return diag


# =============================================================================
# Experiment Registry
# =============================================================================


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the 2 Round-3 Sprint experiments."""
    specs = [
        ExperimentSpec(
            name="r3_prod_core",
            track=TRACK_NAME,
            description=(
                "Blackwell Production Zero-Restart Core (+22 B inf, BF16 Engram preserved, "
                "100% pure L2R): fast/compiled b2_normuon_int8_sr + c1_mtp_t2(0.25) + "
                "e4a_entity_contrastive_nce(0.025) + c2_mla_value_res(-4.0/12.0)."
            ),
            patch_model=_patch_r3_prod_core,
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=_compute_loss_r3_prod_core,
            collect_diagnostics=_collect_diagnostics_r3_prod_core,
            transform_batch=None,
            after_step=_after_step_r3_prod_core,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="r3_v3_muon_recurrent",
            track=TRACK_NAME,
            description=(
                "v3 Breakthrough Hypothesis (-23.3 KB smaller than baseline, 14 eff. layers): "
                "fast/compiled b2_normuon_int8_sr + d2_recurrent_mhc (1.156-Bit Core × 3 loops "
                "+ 2x2 Sinkhorn mHC + 3x iterative Engram re-querying)."
            ),
            patch_model=_patch_r3_v3_muon_recurrent,
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=None,
            collect_diagnostics=_collect_diagnostics_r3_v3_muon_recurrent,
            transform_batch=None,
            after_step=_after_step_r3_v3_muon_recurrent,
            needs_logits=False,
        ),
    ]
    return {s.name: s for s in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "get_experiments",
]
