"""Round-4 Track 4A: Full v3 Super-Architecture (Hyperloop-BitNet × NorMuon × INT4-Engram × MTP × E4A).

Implements two strictly iso-byte (``<= 51.2403 MiB``, ``-23.62 KB`` SMALLER than the 40M baseline)
2,500-step v3 frontier architectures with zero base-file edits:

1. ``r4a_v3_hyperloop_full`` (Full v3 Super-Architecture):
   - Backbone: ``d2_recurrent_mhc`` (1 Edge Prelude + 4 × 1.1557-Bit Core looped 3x + 1 Edge Coda
     = 14 effective layers, exact 2x2 Sinkhorn-Knopp mHC, per-loop FiLM modulation, ``-23.3 KB``).
   - Memory: ``a2_engram_int4_ste`` applied to ALL 4 unique Engram tables inside ``HyperloopSandwichCore``
     (3 Core ``[1, 2, 3]`` queried 3x per token + 1 Coda -> ``14,563`` physical rows/table = ``3.555x``
     physical slots = ``466,016`` total slots at ``-320 B`` additional savings -> ``51.2403 MiB`` total!).
   - Optimizer: fast super-bucketed & compiled ``b2_normuon_int8_sr`` (``fast_muon_step=True``,
     ``compile_muon_step=True``, ``sr_seed=None`` -> 80 ternary 2D matrices on NorMuon at ``5.03 B/p``,
     all non-ternary / mHC / INT4-Engram / MTP-head tensors strictly on ``BF16MasterAdamW(int8+SR+m_sr)``).
   - Supervision (0 B inference): ``c1_mtp_t2(lambda=0.25)`` + zero-sync ``e4a_entity_contrastive_nce(lambda=0.025)``
     with verified single-CE accounting (``slope == 1.0``) and ``e4a``-before-``c1`` hook isolation.

2. ``r4a_v3_hyperloop_para_cure`` (v3 Super-Architecture + Zero-Byte Paraphrase-Sharpening Cure):
   - Everything in ``r4a_v3_hyperloop_full`` PLUS a surgical, 100% training-only (``0 B`` inference,
     ``0`` extra params, bit-exact L2R eval) dual cure targeting ``d2``'s ``para_nll=1.3945`` literal-Engram
     over-sharpening penalty discovered in Round 3 (#104/#106):
     (a) **Coherent Loop-0 / Loop-1 Stochastic Literal-Engram Dropout** (``p_loop0=0.15``, ``p_loop1=0.08``,
         ``p_loop2=0.0``, ``p_coda=0.0``, per-sequence ``(B, 1, 1)`` strictly causal keep masks active only
         under ``model.training and torch.is_grad_enabled()``): breaks the Loop-0 literal N-gram monopoly
         (``loop_engram_scale=1.263`` in R3) so MLA attention + 1.156-Bit Core MLP must jointly encode
         semantic entity bindings.
     (b) **Gentle ``e1b_span_denoise_aux`` Multi-Span Cloze with Final-15% L2R Cooldown** (``base_rate=0.18``,
         annealing linearly to ``0.0`` over the final 15% of steps): teaches prefix-invariant semantic span
         reconstruction while keeping ``>=82%`` (and final 15%: ``100%``) pure L2R windows to protect
         ``r4a_v3_hyperloop_full``'s record ``exact_span_acc`` and ``entity_binding``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from src.experiments import ExperimentSpec, compute_packed_inference_bytes
from src.experiments.dense_signal import (
    collect_diagnostics_c1_mtp_t2,
    compute_loss_c1_mtp_t2,
    patch_model_c1_mtp_t2,
)
from src.experiments.hyperloop_routing import (
    HyperloopSandwichCore,
    collect_d2_diagnostics,
    patch_d2_recurrent_mhc,
)
from src.experiments.muon_qat import (
    collect_diagnostics as collect_muon_diagnostics,
)
from src.experiments.product_engram import (
    Int4STEEngramTable,
    compute_baseline_engram_bytes,
    compute_module_engram_bytes,
)
from src.experiments.round2_combo import (
    _resolve_seed,
    _resolve_total_steps,
    l2r_tail_cooldown_scale,
)
from src.experiments.round3_sprint import (
    _StepTimingTracker,
    _build_fast_b2_muon_optimizer,
    _compute_e4a_aux_zero_sync,
    _optimizer_runtime_diagnostics,
)
from src.experiments.token_multiplier_wild import (
    _after_step_e4a,
    _collect_e4a_diagnostics,
    _patch_e4a_model,
)
from src.experiments.token_multiview import apply_span_denoise_batch
from src.model.engram import EngramTable

TRACK_NAME = "round4_track_4a"

# Locked Track 4A Hyperparameters
R4A_C1_LAMBDA_MTP = 0.25
R4A_E4A_LAMBDA_NCE = 0.025
R4A_E4A_DIAG_EVERY = 25

# Surgical zero-inference-byte paraphrase-sharpening cure hyperparameters
R4A_PARA_LOOP0_DROP_P = 0.15
R4A_PARA_LOOP1_DROP_P = 0.08
R4A_PARA_E1B_BASE_RATE = 0.18
R4A_PARA_TAIL_COOLDOWN_FRAC = 0.15


def _get_hyperloop_core(model: nn.Module) -> HyperloopSandwichCore:
    layers = getattr(model, "layers", None)
    if layers is None or len(layers) == 0 or not isinstance(layers[0], HyperloopSandwichCore):
        raise RuntimeError(
            "Expected model.layers[0] to be HyperloopSandwichCore (apply patch_d2_recurrent_mhc first)."
        )
    return layers[0]


def _iter_hyperloop_engram_blocks(core: HyperloopSandwichCore) -> list[tuple[str, nn.Module]]:
    """Return ``(slot_label, block)`` pairs for every unique block inside ``HyperloopSandwichCore``."""
    blocks: list[tuple[str, nn.Module]] = [("prelude", core.prelude)]
    for idx, blk in enumerate(core.core_blocks):
        blocks.append((f"core_{idx}", blk))
    blocks.append(("coda", core.coda))
    return blocks


def _upgrade_hyperloop_engrams_to_int4_ste(
    core: HyperloopSandwichCore,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Replace every EngramTable inside ``HyperloopSandwichCore`` with iso-byte ``Int4STEEngramTable``.

    Guarantees strict per-table and total iso-byte savings (``-320 B`` on the 40M 4-table model)
    while expanding physical rows ``3.555x`` (``4,096 -> 14,563`` rows/table = ``466,016`` total slots).
    """
    base_total_bytes = 0
    base_table_bytes = 0
    patched_total_bytes = 0
    patched_table_bytes = 0
    total_slots = 0
    patched_slots: list[str] = []

    for slot_idx, (label, blk) in enumerate(_iter_hyperloop_engram_blocks(core)):
        orig = getattr(blk, "engram", None)
        if orig is None:
            continue
        if not isinstance(orig, EngramTable):
            raise TypeError(
                f"r4a expected baseline EngramTable on {label}, got {type(orig).__name__}."
            )
        base_b = compute_baseline_engram_bytes(orig)
        rep = Int4STEEngramTable(orig, seed=seed + slot_idx * 1_009)
        rep_b = compute_module_engram_bytes(rep)
        if rep_b["total_bytes"] > base_b["total_bytes"]:
            raise AssertionError(
                f"INT4-STE Engram iso-byte budget violated on {label}: "
                f"{rep_b['total_bytes']} > {base_b['total_bytes']} B."
            )
        blk.engram = rep  # type: ignore[assignment]
        base_total_bytes += base_b["total_bytes"]
        base_table_bytes += base_b["table_bytes"]
        patched_total_bytes += rep_b["total_bytes"]
        patched_table_bytes += rep_b["table_bytes"]
        total_slots += int(rep.virtual_slot_count())
        patched_slots.append(label)

    if not patched_slots:
        raise RuntimeError("r4a found 0 EngramTable modules inside HyperloopSandwichCore to upgrade.")

    return {
        "patched_engram_slots": patched_slots,
        "baseline_engram_bytes": base_total_bytes,
        "patched_engram_bytes": patched_total_bytes,
        "engram_delta_bytes": patched_total_bytes - base_total_bytes,
        "virtual_slots_total": total_slots,
    }


@dataclass
class _LoopEngramDropoutState:
    """Strictly training-only coherent per-loop literal-Engram dropout state (0 B inference)."""

    p_loop0: float = R4A_PARA_LOOP0_DROP_P
    p_loop1: float = R4A_PARA_LOOP1_DROP_P
    core_call_counts: dict[int, int] = field(default_factory=dict)
    mask_loop0: torch.Tensor | None = None
    mask_loop1: torch.Tensor | None = None
    # Detached async GPU/CPU accumulators (zero .item() sync during forward)
    drop_l0_sum: torch.Tensor | None = None
    drop_l1_sum: torch.Tensor | None = None
    train_forwards: int = 0
    handles: list[Any] = field(default_factory=list)


def _attach_loop_engram_dropout(
    core: HyperloopSandwichCore,
    *,
    p_loop0: float = R4A_PARA_LOOP0_DROP_P,
    p_loop1: float = R4A_PARA_LOOP1_DROP_P,
) -> _LoopEngramDropoutState:
    """Attach training-only coherent per-sequence Loop-0 / Loop-1 Core Engram dropout hooks.

    Silences all Core Engram tables coherently on Loop 0 with probability ``p_loop0`` (and on
    Loop 1 with probability ``p_loop1``) per sequence ``(B, 1, 1)``. Strictly causal, strictly
    no-op under ``eval()`` or ``no_grad()``, 0 extra params, 0 ``state_dict`` changes.
    """
    if not (0.0 <= p_loop0 < 1.0) or not (0.0 <= p_loop1 < 1.0):
        raise ValueError(f"Dropout probs must be in [0, 1), got p_loop0={p_loop0}, p_loop1={p_loop1}.")

    state = _LoopEngramDropoutState(p_loop0=float(p_loop0), p_loop1=float(p_loop1))
    engram_core_indices = [
        c_idx for c_idx, blk in enumerate(core.core_blocks) if getattr(blk, "engram", None) is not None
    ]

    def _pre_core_forward(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
        state.core_call_counts = {c_idx: 0 for c_idx in engram_core_indices}
        if not core.training or not torch.is_grad_enabled() or not inputs:
            state.mask_loop0 = None
            state.mask_loop1 = None
            return
        x = inputs[0]
        if not isinstance(x, torch.Tensor) or x.ndim < 2:
            state.mask_loop0 = None
            state.mask_loop1 = None
            return
        bsz = int(x.shape[0])
        dev = x.device
        # Strictly causal per-sequence (B, 1, 1) keep masks: identical across all positions 0..T-1
        if state.p_loop0 > 0.0:
            m0 = (torch.rand((bsz, 1, 1), device=dev) >= state.p_loop0).to(torch.float32)
            state.mask_loop0 = m0
            dropped0 = (1.0 - m0.detach()).mean()
            state.drop_l0_sum = (
                dropped0 if state.drop_l0_sum is None else (state.drop_l0_sum + dropped0)
            )
        else:
            state.mask_loop0 = None

        if state.p_loop1 > 0.0:
            m1 = (torch.rand((bsz, 1, 1), device=dev) >= state.p_loop1).to(torch.float32)
            state.mask_loop1 = m1
            dropped1 = (1.0 - m1.detach()).mean()
            state.drop_l1_sum = (
                dropped1 if state.drop_l1_sum is None else (state.drop_l1_sum + dropped1)
            )
        else:
            state.mask_loop1 = None
        state.train_forwards += 1

    state.handles.append(core.register_forward_pre_hook(_pre_core_forward))

    for c_idx in engram_core_indices:
        eng_mod = core.core_blocks[c_idx].engram
        assert eng_mod is not None

        def _make_engram_hook(idx: int) -> Any:
            def _post_engram_forward(
                _mod: nn.Module,
                _inp: tuple[Any, ...],
                output: torch.Tensor,
            ) -> torch.Tensor:
                if not core.training or not torch.is_grad_enabled():
                    return output
                loop_idx = state.core_call_counts.get(idx, 0)
                state.core_call_counts[idx] = loop_idx + 1
                if loop_idx == 0 and state.mask_loop0 is not None:
                    return output * state.mask_loop0.to(dtype=output.dtype)
                if loop_idx == 1 and state.mask_loop1 is not None:
                    return output * state.mask_loop1.to(dtype=output.dtype)
                return output

            return _post_engram_forward

        state.handles.append(eng_mod.register_forward_hook(_make_engram_hook(c_idx)))

    return state


@dataclass
class _R4AState:
    variant: str
    vocab_size: int
    total_steps: int
    seed: int
    baseline_packed_total_bytes: float
    para_cure_enabled: bool = False
    e1b_base_rate: float = R4A_PARA_E1B_BASE_RATE
    tail_cooldown_frac: float = R4A_PARA_TAIL_COOLDOWN_FRAC
    last_cooldown_scale: float = 1.0
    last_c1_total_loss: float = 0.0
    last_e4a_aux_loss: float = 0.0
    # e1b cumulative counters (para_cure only)
    e1b_windows_total: float = 0.0
    e1b_windows_transformed: float = 0.0
    e1b_bidir_targets: float = 0.0
    e1b_supervised_before: float = 0.0
    e1b_supervised_after: float = 0.0
    e1b_trigrams_preserved: float = 0.0
    e1b_trigrams_total: float = 0.0


def _resolve_vocab_size(model: nn.Module, cfg: Any) -> int:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight"):
        return int(lm_head.weight.shape[0])
    m_cfg = getattr(cfg, "model", cfg)
    if m_cfg is not None and hasattr(m_cfg, "vocab_size"):
        return int(m_cfg.vocab_size)
    return 151936


def _patch_r4a_model(
    model: nn.Module,
    cfg: Any,
    *,
    variant: str,
    para_cure: bool,
    e1b_base_rate: float = R4A_PARA_E1B_BASE_RATE,
    p_loop0: float = R4A_PARA_LOOP0_DROP_P,
    p_loop1: float = R4A_PARA_LOOP1_DROP_P,
    tail_cooldown_frac: float = R4A_PARA_TAIL_COOLDOWN_FRAC,
) -> dict[str, Any]:
    """Build Track 4A v3 Hyperloop super-architecture strictly <= baseline packed bytes."""
    base_packed = compute_packed_inference_bytes(model)
    seed = _resolve_seed(cfg, default=42)
    total_steps = _resolve_total_steps(cfg, default=2500)

    # 1. Spur D2: Exact iso-byte Sandwich Recurrent Core + 2x2 Sinkhorn mHC (-23.3 KB)
    d2_meta = patch_d2_recurrent_mhc(model, cfg)
    core = _get_hyperloop_core(model)

    # 2. Spur A2: Upgrade ALL 4 unique Engram tables inside Hyperloop to INT4-STE (-320 B, 3.555x rows)
    a2_meta = _upgrade_hyperloop_engrams_to_int4_ste(core, seed=seed)

    # 3. Spur C1: Training-only DeepSeek-V3 MTP-2 head (0 B inference)
    c1_meta = patch_model_c1_mtp_t2(model, cfg, lambda_mtp=R4A_C1_LAMBDA_MTP)

    # 4. Spur E4A: Zero-param 128-d Synonym-Safe Entity-Contrastive InfoNCE (0 B inference)
    e4a_meta = _patch_e4a_model(model, cfg, lambda_nce=R4A_E4A_LAMBDA_NCE)

    # 5. Optional Para-Cure (strictly training-only, 0 B inference): Loop-0/1 Engram dropout
    if para_cure:
        drop_state = _attach_loop_engram_dropout(core, p_loop0=p_loop0, p_loop1=p_loop1)
        setattr(model, "_r4a_loop_engram_dropout_state", drop_state)

    # 6. Spur B2 metadata tags + non-blocking CUDA-event timing tracker
    setattr(model, "_muon_qat_mode", "b2_normuon_int8_sr")
    setattr(model, "_muon_qat_momentum_dtype", "int8")
    setattr(model, "_muon_qat_normuon", True)

    tracker = _StepTimingTracker(warmup_steps=10)
    tracker.attach_forward_pre_hook(model)
    setattr(model, "_r3_timing_tracker", tracker)

    patched_packed = compute_packed_inference_bytes(model)
    if patched_packed["packed_total_bytes"] > base_packed["packed_total_bytes"]:
        raise AssertionError(
            f"{variant} exceeded baseline iso-byte budget: "
            f"{patched_packed['packed_total_bytes']:.0f} > {base_packed['packed_total_bytes']:.0f} B."
        )
    if patched_packed["packed_engram_bytes"] > base_packed["packed_engram_bytes"]:
        raise AssertionError(
            f"{variant} exceeded baseline Engram iso-byte budget: "
            f"{patched_packed['packed_engram_bytes']:.0f} > {base_packed['packed_engram_bytes']:.0f} B."
        )

    r4a_state = _R4AState(
        variant=variant,
        vocab_size=_resolve_vocab_size(model, cfg),
        total_steps=total_steps,
        seed=seed,
        baseline_packed_total_bytes=float(base_packed["packed_total_bytes"]),
        para_cure_enabled=bool(para_cure),
        e1b_base_rate=float(e1b_base_rate),
        tail_cooldown_frac=float(tail_cooldown_frac),
    )
    setattr(model, "_r4a_state", r4a_state)

    return {
        "r4a_variant": variant,
        "r4a_para_cure_enabled": bool(para_cure),
        "r4a_d2_core_target_bits": d2_meta.get("core_target_bits", 0.0),
        "r4a_d2_effective_layers": d2_meta.get("effective_layers", 14),
        "r4a_a2_patched_slots": a2_meta["patched_engram_slots"],
        "r4a_a2_virtual_slots_total": a2_meta["virtual_slots_total"],
        "r4a_c1_train_only_params": c1_meta.get("training_only_params", 0),
        "r4a_e4a_extra_params": e4a_meta.get("e4a_extra_params", 0),
        "baseline_packed_total_mb": base_packed["packed_total_mb"],
        "patched_packed_total_mb": patched_packed["packed_total_mb"],
        "iso_byte_delta_bytes": (
            patched_packed["packed_total_bytes"] - base_packed["packed_total_bytes"]
        ),
        "training_only_mb": patched_packed["training_only_mb"],
    }


def _transform_batch_r4a_para_cure(
    batch: dict[str, Any],
    step: int,
    model: nn.Module,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Gentle e1b multi-span cloze (rate=0.18 -> 0 over final 15% cooldown) for para_cure."""
    state: _R4AState | None = getattr(model, "_r4a_state", None)
    inp: torch.Tensor = batch["input_ids"]
    meta: dict[str, Any] = {
        "unique_tokens_delta": int(batch.get("unique_tokens_delta", int(inp.numel()))),
    }
    if state is None or not state.para_cure_enabled or not model.training:
        return batch, meta

    cooldown = l2r_tail_cooldown_scale(step, state.total_steps, state.tail_cooldown_frac)
    state.last_cooldown_scale = cooldown
    meta["r4a_para_cooldown_scale"] = cooldown

    eff_rate = state.e1b_base_rate * cooldown
    if eff_rate <= 1e-6:
        return batch, meta

    eos_id = batch.get("eos_token_id", None)
    lbl = batch.get("labels", None)
    new_inp, new_lbl, stats = apply_span_denoise_batch(
        inp,
        lbl,
        vocab_size=state.vocab_size,
        eos_token_id=int(eos_id) if eos_id is not None else None,
        step=step,
        denoise_rate=eff_rate,
        seed=state.seed,
    )
    state.e1b_windows_total += stats.get("windows_total", 0.0)
    state.e1b_windows_transformed += stats.get("windows_transformed", 0.0)
    state.e1b_bidir_targets += stats.get("bidir_targets", 0.0)
    state.e1b_supervised_before += stats.get("supervised_before", 0.0)
    state.e1b_supervised_after += stats.get("supervised_after", 0.0)
    state.e1b_trigrams_preserved += stats.get("trigrams_preserved", 0.0)
    state.e1b_trigrams_total += stats.get("trigrams_total", 0.0)

    out_batch = dict(batch)
    out_batch["input_ids"] = new_inp
    out_batch["labels"] = new_lbl
    return out_batch, meta


def _compute_loss_r4a(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Single-CE loss: base_CE (ONCE!) + c1_mtp_t2(0.25) + zero-sync e4a_nce(0.025).

    Consumes ``e4a`` BEFORE ``c1_mtp_t2`` so ``c1``'s reuse of ``model.embed_out_proj`` never
    overwrites ``e4a``'s captured ``(B, T)`` hidden tensor, then clears ``e4a``'s re-fired cache.
    """
    base_loss = base_out["loss"]
    state: _R4AState | None = getattr(model, "_r4a_state", None)
    if state is None or not model.training:
        return base_loss

    e4a_aux = _compute_e4a_aux_zero_sync(
        model, batch, base_loss, step, diag_every_steps=R4A_E4A_DIAG_EVERY
    )
    loss_with_c1 = compute_loss_c1_mtp_t2(model, batch, base_out, step)

    e4a_state = getattr(model, "_e4a_state", None)
    if e4a_state is not None:
        e4a_state.last_hidden = None

    if step <= 2 or step % R4A_E4A_DIAG_EVERY == 0:
        with torch.no_grad():
            state.last_c1_total_loss = float(loss_with_c1.detach().float().item())
            state.last_e4a_aux_loss = float(e4a_aux.detach().float().item())

    return loss_with_c1.float() + e4a_aux.float()


def _after_step_r4a(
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


@torch.no_grad()
def _collect_hyperloop_int4_engram_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect INT4-STE Engram capacity, quantization, and gate stats across Hyperloop blocks."""
    core = _get_hyperloop_core(model)
    int4_mods: list[Int4STEEngramTable] = [
        blk.engram
        for _, blk in _iter_hyperloop_engram_blocks(core)
        if isinstance(getattr(blk, "engram", None), Int4STEEngramTable)
    ]
    if not int4_mods:
        return {}

    virtual_slots_total = 0
    gate_means: list[float] = []
    gate_stds: list[float] = []
    table_rms_vals: list[float] = []
    scale_means: list[float] = []
    zero_fracs: list[float] = []
    sat_fracs: list[float] = []
    expansions: list[float] = []

    for mod in int4_mods:
        virtual_slots_total += int(mod.virtual_slot_count())
        g_mean = getattr(mod, "_last_gate_mean", None)
        g_std = getattr(mod, "_last_gate_std", None)
        if isinstance(g_mean, torch.Tensor):
            gate_means.append(float(g_mean.float().item()))
        if isinstance(g_std, torch.Tensor):
            gate_stds.append(float(g_std.float().item()))

        w_f = mod.embeddings.weight.detach().float()
        table_rms_vals.append(float(w_f.pow(2).mean().sqrt().item()))
        amax = w_f.abs().amax(dim=-1, keepdim=True)
        scale = (amax / 7.0).clamp(min=mod.quant_eps).to(torch.bfloat16).float().clamp(min=mod.quant_eps)
        q_int = torch.clamp(torch.round(w_f / scale), -7.0, 7.0)
        scale_means.append(float(scale.mean().item()))
        zero_fracs.append(float((q_int == 0).float().mean().item()))
        sat_fracs.append(float((q_int.abs() == 7).float().mean().item()))
        expansions.append(float(mod.table_size) / float(mod.baseline_table_size))

    n = float(len(int4_mods))
    out: dict[str, float] = {
        "a2_int4_engram_layers": n,
        "engram_virtual_slots_total": float(virtual_slots_total),
        "engram_table_rms": round(sum(table_rms_vals) / n, 5),
        "engram_int4_row_scale_mean": round(sum(scale_means) / n, 6),
        "engram_int4_zero_frac": round(sum(zero_fracs) / n, 5),
        "engram_int4_sat_frac": round(sum(sat_fracs) / n, 5),
        "engram_int4_row_expansion_ratio": round(sum(expansions) / n, 4),
    }
    if gate_means:
        out["engram_gate_alpha_mean"] = round(sum(gate_means) / len(gate_means), 5)
    if gate_stds:
        out["engram_gate_alpha_std"] = round(sum(gate_stds) / len(gate_stds), 5)
    return out


def _collect_diagnostics_r4a(model: nn.Module) -> dict[str, float]:
    """Collect unified Track 4A diagnostics (D2 + A2-INT4 + B2-Muon + C1 + E4A + Para-Cure + Timing)."""
    diag: dict[str, float] = {}
    diag.update(collect_d2_diagnostics(model))
    diag.update(_collect_hyperloop_int4_engram_diagnostics(model))
    diag.update(collect_muon_diagnostics(model))
    diag.update(collect_diagnostics_c1_mtp_t2(model))
    diag.update(_collect_e4a_diagnostics(model))
    diag.update(_optimizer_runtime_diagnostics(model))

    # Overwrite packed-MB keys with canonical harness auditor so INT4 Engram & training-only
    # MTP exclusions are reported with 0-byte discrepancy vs summary JSON!
    canon_pb = compute_packed_inference_bytes(model)
    diag["packed_total_mb"] = canon_pb["packed_total_mb"]
    diag["packed_linear_mb"] = canon_pb["packed_linear_mb"]
    diag["packed_engram_mb"] = canon_pb["packed_engram_mb"]
    diag["packed_engram_table_mb"] = canon_pb["packed_engram_table_mb"]
    diag["packed_other_mb"] = canon_pb["packed_other_mb"]
    diag["training_only_mb"] = canon_pb["training_only_mb"]

    state: _R4AState | None = getattr(model, "_r4a_state", None)
    if state is not None:
        base_mb = state.baseline_packed_total_bytes / (1024.0 * 1024.0)
        diag["baseline_packed_total_mb"] = round(base_mb, 4)
        diag["iso_byte_delta_kb"] = round(
            (canon_pb["packed_total_bytes"] - state.baseline_packed_total_bytes) / 1024.0, 4
        )
        diag["r4a_last_c1_total_loss"] = round(state.last_c1_total_loss, 5)
        diag["r4a_last_e4a_aux_loss"] = round(state.last_e4a_aux_loss, 5)

        if state.para_cure_enabled:
            diag["r4a_para_cooldown_scale"] = round(state.last_cooldown_scale, 4)
            if state.e1b_windows_total > 0.0:
                diag["r4a_e1b_transform_rate"] = round(
                    state.e1b_windows_transformed / state.e1b_windows_total, 4
                )
            if state.e1b_supervised_before > 0.0:
                diag["r4a_e1b_supervised_ratio"] = round(
                    state.e1b_supervised_after / state.e1b_supervised_before, 4
                )
            if state.e1b_trigrams_total > 0.0:
                diag["r4a_e1b_trigram_preservation"] = round(
                    state.e1b_trigrams_preserved / state.e1b_trigrams_total, 4
                )

    drop_state: _LoopEngramDropoutState | None = getattr(
        model, "_r4a_loop_engram_dropout_state", None
    )
    if drop_state is not None and drop_state.train_forwards > 0:
        n_fwd = float(drop_state.train_forwards)
        if drop_state.drop_l0_sum is not None:
            diag["r4a_loop0_engram_drop_frac"] = round(
                float(drop_state.drop_l0_sum.float().item()) / n_fwd, 4
            )
        if drop_state.drop_l1_sum is not None:
            diag["r4a_loop1_engram_drop_frac"] = round(
                float(drop_state.drop_l1_sum.float().item()) / n_fwd, 4
            )

    return diag


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return the 2 Round-4 Track 4A v3 Hyperloop Super-Architecture experiments."""
    specs = [
        ExperimentSpec(
            name="r4a_v3_hyperloop_full",
            track=TRACK_NAME,
            description=(
                "Full v3 Super-Architecture (-23.62 KB smaller than baseline, 51.2403 MiB): "
                "fast/compiled b2_normuon_int8_sr + d2_recurrent_mhc (14 eff. layers, 1.156-Bit Core, "
                "2x2 Sinkhorn mHC) + a2_engram_int4_ste (3.555x physical rows across all 4 tables) + "
                "c1_mtp_t2(0.25) + zero-sync e4a_entity_contrastive_nce(0.025)."
            ),
            patch_model=lambda model, cfg: _patch_r4a_model(
                model, cfg, variant="r4a_v3_hyperloop_full", para_cure=False
            ),
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=_compute_loss_r4a,
            collect_diagnostics=_collect_diagnostics_r4a,
            transform_batch=None,
            after_step=_after_step_r4a,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="r4a_v3_hyperloop_para_cure",
            track=TRACK_NAME,
            description=(
                "v3 Super-Architecture + Zero-Byte Paraphrase Cure (-23.62 KB smaller, 51.2403 MiB): "
                "r4a_v3_hyperloop_full + coherent training-only Loop-0/1 literal-Engram dropout "
                "(p=0.15/0.08) + gentle e1b multi-span cloze (rate=0.18, final-15% L2R cooldown)."
            ),
            patch_model=lambda model, cfg: _patch_r4a_model(
                model, cfg, variant="r4a_v3_hyperloop_para_cure", para_cure=True
            ),
            build_optimizer=lambda model, cfg: _build_fast_b2_muon_optimizer(
                model, cfg, fast_muon_step=True, compile_muon_step=True
            ),
            compute_loss=_compute_loss_r4a,
            collect_diagnostics=_collect_diagnostics_r4a,
            transform_batch=_transform_batch_r4a_para_cure,
            after_step=_after_step_r4a,
            needs_logits=False,
        ),
    ]
    return {s.name: s for s in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "get_experiments",
]
