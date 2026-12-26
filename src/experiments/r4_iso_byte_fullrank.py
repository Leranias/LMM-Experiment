"""Phase 0 Iso-Byte Scientific Control: Full-Rank 1.58-Bit BitLinear vs Low-Rank 0.56-Bit.

Implements ``r4_iso_byte_fullrank_158bit`` as a strictly confound-free iso-byte control
against ``r4_dream_combo_v4_bf16`` (``51.2298 MiB``, ``3.5921 MiB`` linear, ``val=6.2625``):

Held 100% IDENTICAL to ``r4_dream_combo_v4_bf16`` (zero vocab / Engram / MoD / optimizer confounds):
  - Fixed ``hidden_size = 512``, ``embed_dim = 128`` (``37.3438 MiB`` embeddings — bit-identical).
  - Fixed MLA geometry: ``num_heads = 8``, ``q_lora_rank = 256``, ``kv_lora_rank = 128``,
    ``qk_nope_head_dim = 48``, ``qk_rope_head_dim = 16``, ``v_head_dim = 64`` (bit-identical RoPE
    and compressed KV-cache dimensions).
  - Fixed 4x ``7281 x 7282`` ``HadamardInt4STEEngram`` (``10.0270 MiB``, ``1.697B`` virtual slots).
  - Fixed ``DreamAdaptiveMoDHyperloopCore`` (1 Prelude + 4 Core x 3 Loops with 100%/50%/25%
    Adaptive MoD = ``9.0`` train eff. layers + 2x2 Sinkhorn mHC + FiLM loop modulations + Coda).
  - Fixed ``SparseMTP2Head(keep_frac=0.50)`` + zero-sync ``e4a_entity_contrastive_nce(0.025)`` +
    single-CE loss (``slope == 1.0``) + MoD causal calibration aux (``0.01``).
  - Fixed fast compiled ``NorMuonInt8SR`` (BF16+SR masters) optimizer + identical LR / WD / seed.

Isolated Single Independent Variable:
  - Replaces EVERY ``LowRankBitLinear`` / ``FusedSharedLowRankBitLinear`` across all 6 unique
    Hyperloop blocks (Prelude, 4 Core blocks, Coda) with **Full-Rank ``1.58-Bit BitLinear``**
    (1 single ternary GEMM per linear projection, 0 ``mid_norm``, 0 low-rank bottleneck;
    ``36`` Full-Rank ``BitLinear`` Muon matrices vs ``60`` factored Muon matrices in ``v4_bf16``).
  - Analytically solves the uniform SwiGLU ``intermediate_size`` across all 6 blocks (``I = 1176``
    on the 40M proxy vs ``1536`` low-rank) so **BOTH ``packed_linear_bytes`` AND
    ``packed_total_bytes`` match ``r4_dream_combo_v4_bf16`` within ``-224 B`` (``-0.0059%`` linear)
    and ``-13,744 B`` (``-0.0256%`` total, reflecting the eliminated ``9,200 B`` ``mid_norm`` +
    smaller ``down_proj.norm`` — strictly ``<= 51.2634 MiB`` baseline and well inside ``±0.5%``!)**.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn

from src.experiments import ExperimentSpec, compute_packed_inference_bytes
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.r4_dream_combo_v4 import (
    DreamAdaptiveMoDHyperloopCore,
    _after_step_r4_dream_combo_v4,
    _build_v4_bf16_optimizer,
    _collect_diagnostics_r4_dream_combo_v4,
    _compute_loss_r4_dream_combo_v4,
    _iter_unique_hyperloop_blocks,
    _patch_r4_dream_combo_v4,
)
from src.experiments.r4d_fwd_bwd_shared import FusedSharedMLA, FusedSwiGLUMLP
from src.model.bitlinear import BitLinear
from src.model.mla import MultiHeadLatentAttention
from src.model.sub1bit import LowRankBitLinear

TRACK_NAME = "round4_phase0_iso_byte_control"
MAX_ISO_BYTE_REL_ERR = 0.005  # Strict ±0.5% matching gate per #158


# =============================================================================
# 1. Closed-Form Full-Rank 1.58-Bit Packed-Byte Solver
# =============================================================================


def packed_bitlinear_158bit_matrix_bytes(
    in_features: int,
    out_features: int,
) -> int:
    """Exact packed 2-bit ternary matrix + 4B FP32 scale bytes matching ``compute_packed_inference_bytes``.

    Note: ``compute_packed_inference_bytes()`` accounts 2-bit weights + 4B scales inside
    ``packed_linear_bytes`` and counts ``BitLinear.norm`` / ``LowRankBitLinear.{in,mid}_norm``
    inside ``packed_other_bytes`` (at 2 B/param BF16).
    """
    return int(out_features) * math.ceil(int(in_features) / 4) + 4


def _template_has_in_norm(mod: nn.Module) -> bool:
    if isinstance(mod, BitLinear):
        return mod.norm is not None
    if isinstance(mod, LowRankBitLinear):
        return mod.in_norm is not None
    return False


def _block_fullrank_attn_matrix_bytes(blk: nn.Module) -> int:
    """Compute exact Full-Rank 1.58-Bit ``packed_linear_bytes`` for one block's attention."""
    attn = getattr(blk, "attn", None)
    if attn is None:
        return 0
    if isinstance(attn, FusedSharedMLA):
        projs = (attn.w_dq_dkv, attn.w_uq, attn.w_ukv, attn.w_o)
    elif isinstance(attn, MultiHeadLatentAttention):
        projs = (attn.w_dq, attn.w_dkv, attn.w_uq, attn.w_ukv, attn.w_o)
    else:
        projs = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)

    total = 0
    for proj in projs:
        if isinstance(proj, (BitLinear, LowRankBitLinear)):
            total += packed_bitlinear_158bit_matrix_bytes(proj.in_features, proj.out_features)
    return total


def _block_fullrank_mlp_matrix_bytes(
    hidden_size: int,
    intermediate_size: int,
) -> int:
    """Compute exact Full-Rank 1.58-Bit ``packed_linear_bytes`` for one fused SwiGLU MLP block."""
    gate_up_b = packed_bitlinear_158bit_matrix_bytes(hidden_size, 2 * intermediate_size)
    down_b = packed_bitlinear_158bit_matrix_bytes(intermediate_size, hidden_size)
    return gate_up_b + down_b


def _compute_eliminated_mid_norm_bytes(core: DreamAdaptiveMoDHyperloopCore) -> int:
    """Return exact BF16 bytes of all ``LowRankBitLinear.mid_norm`` weights eliminated by Full-Rank."""
    return sum(
        int(mod.mid_norm.weight.numel()) * 2
        for mod in core.modules()
        if isinstance(mod, LowRankBitLinear) and getattr(mod, "mid_norm", None) is not None
    )


def solve_fullrank_iso_byte_intermediate_size(
    core: DreamAdaptiveMoDHyperloopCore,
    *,
    target_linear_bytes: int,
    target_total_bytes: int,
    baseline_total_bytes: int,
    max_rel_err: float = MAX_ISO_BYTE_REL_ERR,
) -> tuple[int, int, int]:
    """Solve uniform ``intermediate_size`` so Full-Rank 1.58-Bit matches ``target_linear_bytes``.

    Keeps ``hidden_size``, ``q_lora_rank``, ``kv_lora_rank``, head dims, embeddings, and Engram
    100% FIXED. Accounts for BOTH exact ``packed_linear_bytes`` (2-bit matrices + 4B scales) AND
    the exact ``packed_other_bytes`` delta from eliminating ``LowRankBitLinear.mid_norm`` and
    resizing ``down_proj.norm``. Prefers multiples of 8 (clean 2-bit packing & INT8 Tensor-Core
    alignment), falling back to multiples of 4 only on tiny test models where step=8 exceeds
    ``max_rel_err``.

    Returns ``(best_intermediate_size, predicted_linear_bytes, expected_other_delta_bytes)``.
    """
    unique_blocks = [blk for _, blk in _iter_unique_hyperloop_blocks(core)]
    num_blocks = len(unique_blocks)
    if num_blocks <= 0:
        raise ValueError("Hyperloop core has 0 unique blocks.")

    attn_bytes_total = sum(_block_fullrank_attn_matrix_bytes(blk) for blk in unique_blocks)
    remaining_for_mlps = target_linear_bytes - attn_bytes_total
    if remaining_for_mlps <= 0:
        raise AssertionError(
            f"Full-rank MLA bytes ({attn_bytes_total} B) already exceed target linear budget "
            f"({target_linear_bytes} B); cannot match without shrinking MLA ranks."
        )

    hidden_size = int(core.hidden_size)
    first_mlp = unique_blocks[0].mlp
    down_has_norm = _template_has_in_norm(first_mlp.down_proj)
    orig_inter = int(first_mlp.intermediate_size)
    eliminated_mid_norm_bytes = _compute_eliminated_mid_norm_bytes(core)
    non_linear_bytes = target_total_bytes - target_linear_bytes

    # Approximate upper search bound with generous margin
    approx_bytes_per_i = max(1, num_blocks * 3 * math.ceil(hidden_size / 4))
    approx_i = max(8, remaining_for_mlps // approx_bytes_per_i)
    upper_i = max(orig_inter * 2, approx_i * 2 + 64)

    for step in (8, 4):
        best_i: int | None = None
        best_lin_b: int = 0
        best_other_delta: int = 0
        best_key: tuple[float, int, int] | None = None
        for cand_i in range(step, upper_i + 1, step):
            cand_lin_b = attn_bytes_total + num_blocks * _block_fullrank_mlp_matrix_bytes(
                hidden_size, cand_i
            )
            down_norm_delta = (
                num_blocks * 2 * (cand_i - orig_inter) if down_has_norm else 0
            )
            other_delta = -eliminated_mid_norm_bytes + down_norm_delta
            cand_tot_b = non_linear_bytes + other_delta + cand_lin_b
            if cand_tot_b > baseline_total_bytes:
                continue
            rel_lin = abs(cand_lin_b - target_linear_bytes) / float(max(1, target_linear_bytes))
            rel_tot = abs(cand_tot_b - target_total_bytes) / float(max(1, target_total_bytes))
            if rel_lin <= max_rel_err and rel_tot <= max_rel_err:
                # Primary: minimize linear byte gap; tie-break prefer <= target_linear_bytes
                over_flag = 1 if cand_lin_b > target_linear_bytes else 0
                key = (rel_lin, over_flag, abs(cand_lin_b - target_linear_bytes))
                if best_key is None or key < best_key:
                    best_key = key
                    best_i = cand_i
                    best_lin_b = cand_lin_b
                    best_other_delta = other_delta
        if best_i is not None:
            return best_i, best_lin_b, best_other_delta

    raise AssertionError(
        f"Could not find uniform Full-Rank 1.58-Bit intermediate_size within ±{max_rel_err*100:.2f}% "
        f"of target_linear_bytes={target_linear_bytes} B (attn_bytes={attn_bytes_total} B, "
        f"hidden_size={hidden_size}, num_blocks={num_blocks})."
    )


# =============================================================================
# 2. Full-Rank 1.58-Bit Replacement Helpers (0 LowRankBitLinear, 0 mid_norm)
# =============================================================================


def _build_fullrank_bitlinear_from_template(
    in_features: int,
    out_features: int,
    template: BitLinear | LowRankBitLinear,
) -> BitLinear:
    """Build a fresh Full-Rank ``1.58-Bit BitLinear`` preserving all template hardware/quant flags."""
    if isinstance(template, BitLinear):
        dev = template.weight.device
        dt = template.weight.dtype
        has_bias = template.bias is not None
        skip_in_norm = template.skip_input_norm
        use_int8_mm = bool(template.use_int8_mm)
        fast_ta = bool(template.fast_ternary_autograd)
        cache_qw = bool(template.cache_quantized_weights)
        mm_backend = str(template.matmul_backend)
        use_triton = bool(template.use_triton_kernels)
        cutlass_fwd = bool(template.use_fused_int8_fwd)
        cutlass_dx = bool(template.use_int8_bwd_dx)
        fp8_bwd = bool(template.use_fp8_bwd)
        fp8_gdt = str(template.fp8_grad_dtype)
        fp8_fa = bool(template.fp8_fast_accum)
        eps = float(template.eps)
    elif isinstance(template, LowRankBitLinear):
        dev = template.weight_a.device
        dt = template.weight_a.dtype
        has_bias = template.bias is not None
        skip_in_norm = bool(template.skip_input_norm)
        use_int8_mm = bool(template.use_int8_mm_a or template.use_int8_mm_b)
        fast_ta = bool(template.fast_ternary_autograd)
        cache_qw = bool(template.cache_quantized_weights)
        mm_backend = str(template.matmul_backend)
        use_triton = bool(template.use_triton_kernels)
        cutlass_fwd = bool(template.use_fused_int8_fwd_a or template.use_fused_int8_fwd_b)
        cutlass_dx = bool(template.use_int8_bwd_dx_a or template.use_int8_bwd_dx_b)
        fp8_bwd = bool(template.use_fp8_bwd_a or template.use_fp8_bwd_b)
        fp8_gdt = str(template.fp8_grad_dtype)
        fp8_fa = bool(template.fp8_fast_accum_a or template.fp8_fast_accum_b)
        eps = float(template.eps)
    else:
        raise TypeError(f"Expected BitLinear or LowRankBitLinear template, got {type(template).__name__}.")

    mod = BitLinear(
        in_features=int(in_features),
        out_features=int(out_features),
        bias=has_bias,
        mode="1.58bit",
        eps=eps,
        skip_input_norm=skip_in_norm,
        use_int8_mm=use_int8_mm,
        fast_ternary_autograd=fast_ta,
        cache_quantized_weights=cache_qw,
        matmul_backend=mm_backend,
        use_triton_kernels=use_triton,
        cutlass_int8_epilogue_fwd=cutlass_fwd,
        cutlass_int8_backward_dx=cutlass_dx,
        fp8_backward=fp8_bwd,
        fp8_grad_dtype=fp8_gdt,
        fp8_fast_accum=fp8_fa,
    )
    return mod.to(device=dev, dtype=dt)


def _convert_hyperloop_to_fullrank_158bit(
    core: DreamAdaptiveMoDHyperloopCore,
    *,
    fullrank_intermediate_size: int,
) -> dict[str, int]:
    """Replace every LowRankBitLinear + resize every SwiGLU MLP across all 6 blocks to Full-Rank 1.58-Bit."""
    replaced_attn_lr = 0
    replaced_mlp_blocks = 0
    hidden_size = int(core.hidden_size)

    for _label, blk in _iter_unique_hyperloop_blocks(core):
        # 1. Attention: convert any LowRankBitLinear -> Full-Rank 1.58-Bit BitLinear (keep existing 1.58-Bit Prelude/Coda intact!)
        attn = getattr(blk, "attn", None)
        if isinstance(attn, FusedSharedMLA):
            for attr in ("w_dq_dkv", "w_uq", "w_ukv", "w_o"):
                cur = getattr(attn, attr)
                if isinstance(cur, LowRankBitLinear):
                    setattr(
                        attn,
                        attr,
                        _build_fullrank_bitlinear_from_template(
                            cur.in_features, cur.out_features, cur
                        ),
                    )
                    replaced_attn_lr += 1
                elif isinstance(cur, BitLinear) and cur.mode != "1.58bit":
                    setattr(
                        attn,
                        attr,
                        _build_fullrank_bitlinear_from_template(
                            cur.in_features, cur.out_features, cur
                        ),
                    )
                    replaced_attn_lr += 1
        elif isinstance(attn, MultiHeadLatentAttention):
            for attr in ("w_dq", "w_dkv", "w_uq", "w_ukv", "w_o"):
                cur = getattr(attn, attr)
                if isinstance(cur, LowRankBitLinear) or (
                    isinstance(cur, BitLinear) and cur.mode != "1.58bit"
                ):
                    setattr(
                        attn,
                        attr,
                        _build_fullrank_bitlinear_from_template(
                            cur.in_features, cur.out_features, cur
                        ),
                    )
                    replaced_attn_lr += 1
        elif attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(attn, attr):
                    cur = getattr(attn, attr)
                    if isinstance(cur, LowRankBitLinear) or (
                        isinstance(cur, BitLinear) and cur.mode != "1.58bit"
                    ):
                        setattr(
                            attn,
                            attr,
                            _build_fullrank_bitlinear_from_template(
                                cur.in_features, cur.out_features, cur
                            ),
                        )
                        replaced_attn_lr += 1

        # 2. MLP: rebuild ALL 6 blocks with uniform Full-Rank 1.58-Bit FusedSwiGLUMLP at fullrank_intermediate_size
        mlp = getattr(blk, "mlp", None)
        if not isinstance(mlp, FusedSwiGLUMLP):
            raise TypeError(
                f"Expected FusedSwiGLUMLP inside v4 Hyperloop block, got {type(mlp).__name__}."
            )
        new_gate_up = _build_fullrank_bitlinear_from_template(
            hidden_size, 2 * fullrank_intermediate_size, mlp.gate_proj_fused
        )
        new_down = _build_fullrank_bitlinear_from_template(
            fullrank_intermediate_size, hidden_size, mlp.down_proj
        )
        blk.mlp = FusedSwiGLUMLP(  # type: ignore[assignment]
            gate_proj_fused=new_gate_up,
            down_proj=new_down,
            intermediate_size=fullrank_intermediate_size,
            use_triton_swiglu=mlp.use_triton_swiglu,
        )
        replaced_mlp_blocks += 1

    return {
        "replaced_attn_lowrank_modules": replaced_attn_lr,
        "replaced_mlp_blocks": replaced_mlp_blocks,
    }


@dataclass
class _FullRankIsoByteState:
    baseline_intermediate_size: int
    fullrank_intermediate_size: int
    dream_v4_linear_bytes: float
    fullrank_linear_bytes: float
    dream_v4_total_bytes: float
    fullrank_total_bytes: float
    baseline_total_bytes: float
    dream_v4_linear_params: int
    fullrank_linear_params: int
    fullrank_bitlinear_count: int
    fullrank_lowrank_count: int


# =============================================================================
# 3. Patcher, Diagnostics, & Registry
# =============================================================================


def patch_r4_iso_byte_fullrank_158bit(model: nn.Module, cfg: Any) -> dict[str, Any]:
    """Build exact iso-byte Full-Rank 1.58-Bit control on top of the v4 Dream-Combo stack."""
    # 1. Install exact v4 Dream-Combo stack (MoD Hyperloop + Hadamard-INT4 Engram + SparseMTP + E4A)
    v4_meta = _patch_r4_dream_combo_v4(
        model, cfg, variant="r4_iso_byte_fullrank_158bit", use_fp8_master=False
    )
    v4_state = getattr(model, "_r4_dream_combo_state")
    base_pb = dict(v4_state.baseline_packed_stats)
    dream_v4_pb = dict(v4_state.patched_packed_stats)
    mod_core: DreamAdaptiveMoDHyperloopCore = getattr(model, "_r4d_mod_core")

    dream_v4_muon_params, _, _ = partition_muon_parameters(model)
    dream_v4_linear_params = sum(int(p.numel()) for p in dream_v4_muon_params)
    baseline_inter = int(mod_core.prelude.mlp.intermediate_size)

    # 2. Solve uniform Full-Rank 1.58-Bit intermediate_size matching dream_v4 linear & total bytes
    fullrank_inter, _pred_lin_b, expected_other_delta = solve_fullrank_iso_byte_intermediate_size(
        mod_core,
        target_linear_bytes=int(round(dream_v4_pb["packed_linear_bytes"])),
        target_total_bytes=int(round(dream_v4_pb["packed_total_bytes"])),
        baseline_total_bytes=int(round(base_pb["packed_total_bytes"])),
        max_rel_err=MAX_ISO_BYTE_REL_ERR,
    )

    # 3. Replace EVERY LowRankBitLinear + resize MLPs across all 6 unique blocks to Full-Rank 1.58-Bit
    conv_meta = _convert_hyperloop_to_fullrank_158bit(
        mod_core, fullrank_intermediate_size=fullrank_inter
    )
    if hasattr(model, "_cached_quant_modules"):
        model._cached_quant_modules = None  # type: ignore[attr-defined]

    # 4. Hard verification: 0 LowRankBitLinear, all BitLinear 1.58-Bit, strict ±0.5% iso-byte parity!
    lr_count = sum(1 for m in model.modules() if isinstance(m, LowRankBitLinear))
    bl_mods = [m for m in model.modules() if isinstance(m, BitLinear)]
    if lr_count != 0:
        raise AssertionError(f"Expected 0 LowRankBitLinear after conversion, found {lr_count}.")
    if not bl_mods or any(m.mode != "1.58bit" for m in bl_mods):
        raise AssertionError("All quantized linear modules must be Full-Rank 1.58-Bit BitLinear.")

    fullrank_pb = compute_packed_inference_bytes(model)
    lin_rel_err = abs(
        fullrank_pb["packed_linear_bytes"] - dream_v4_pb["packed_linear_bytes"]
    ) / max(1.0, dream_v4_pb["packed_linear_bytes"])
    tot_rel_err = abs(
        fullrank_pb["packed_total_bytes"] - dream_v4_pb["packed_total_bytes"]
    ) / max(1.0, dream_v4_pb["packed_total_bytes"])

    if lin_rel_err > MAX_ISO_BYTE_REL_ERR:
        raise AssertionError(
            f"Full-Rank linear byte mismatch exceeds ±0.5%: "
            f"{fullrank_pb['packed_linear_bytes']:.0f} vs {dream_v4_pb['packed_linear_bytes']:.0f} B "
            f"({lin_rel_err * 100.0:.4f}%)."
        )
    if tot_rel_err > MAX_ISO_BYTE_REL_ERR:
        raise AssertionError(
            f"Full-Rank total byte mismatch exceeds ±0.5%: "
            f"{fullrank_pb['packed_total_bytes']:.0f} vs {dream_v4_pb['packed_total_bytes']:.0f} B "
            f"({tot_rel_err * 100.0:.4f}%)."
        )
    if fullrank_pb["packed_total_bytes"] > base_pb["packed_total_bytes"]:
        raise AssertionError(
            f"Full-Rank control exceeded 40M baseline budget: "
            f"{fullrank_pb['packed_total_bytes']:.0f} > {base_pb['packed_total_bytes']:.0f} B."
        )
    if fullrank_pb["packed_embed_bytes"] != dream_v4_pb["packed_embed_bytes"]:
        raise AssertionError("Confound detected: embedding bytes drifted from r4_dream_combo_v4_bf16.")
    if fullrank_pb["packed_engram_bytes"] != dream_v4_pb["packed_engram_bytes"]:
        raise AssertionError("Confound detected: Engram bytes drifted from r4_dream_combo_v4_bf16.")
    expected_other_bytes = dream_v4_pb["packed_other_bytes"] + float(expected_other_delta)
    if fullrank_pb["packed_other_bytes"] != expected_other_bytes:
        raise AssertionError(
            f"Confound detected in packed_other_bytes: got {fullrank_pb['packed_other_bytes']:.0f} B, "
            f"expected {expected_other_bytes:.0f} B (exact mid_norm elimination + down_proj.norm delta)."
        )

    # Update canonical v4 packed snapshot & attach dedicated Full-Rank control state
    v4_state.patched_packed_stats = fullrank_pb
    v4_state.fusion_meta = {
        **v4_state.fusion_meta,
        "fused_mlp_lowrank_layers": 0,
        "fused_mla_lowrank_layers": 0,
        "mlp_ranks": [],
        "mla_ranks": [],
    }

    muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
    fullrank_linear_params = sum(int(p.numel()) for p in muon_params)
    if len(lowrank_pairs) != 0:
        raise AssertionError(f"Expected 0 lowrank_pairs, got {len(lowrank_pairs)}.")

    fr_state = _FullRankIsoByteState(
        baseline_intermediate_size=baseline_inter,
        fullrank_intermediate_size=fullrank_inter,
        dream_v4_linear_bytes=float(dream_v4_pb["packed_linear_bytes"]),
        fullrank_linear_bytes=float(fullrank_pb["packed_linear_bytes"]),
        dream_v4_total_bytes=float(dream_v4_pb["packed_total_bytes"]),
        fullrank_total_bytes=float(fullrank_pb["packed_total_bytes"]),
        baseline_total_bytes=float(base_pb["packed_total_bytes"]),
        dream_v4_linear_params=dream_v4_linear_params,
        fullrank_linear_params=fullrank_linear_params,
        fullrank_bitlinear_count=len(bl_mods),
        fullrank_lowrank_count=lr_count,
    )
    setattr(model, "_r4_fullrank_iso_state", fr_state)

    lin_delta_b = fullrank_pb["packed_linear_bytes"] - dream_v4_pb["packed_linear_bytes"]
    tot_delta_b = fullrank_pb["packed_total_bytes"] - dream_v4_pb["packed_total_bytes"]
    return {
        "r4_variant": "r4_iso_byte_fullrank_158bit",
        "hidden_size": int(mod_core.hidden_size),
        "baseline_intermediate_size": baseline_inter,
        "fullrank_intermediate_size": fullrank_inter,
        "fullrank_bitlinear_count": len(bl_mods),
        "fullrank_lowrank_count": lr_count,
        "replaced_attn_lowrank_modules": conv_meta["replaced_attn_lowrank_modules"],
        "replaced_mlp_blocks": conv_meta["replaced_mlp_blocks"],
        "mod_eff_layers_train": v4_meta["mod_eff_layers_train"],
        "hadamard_int4_virtual_slots_total": v4_meta["hadamard_int4_virtual_slots_total"],
        "muon_param_tensors": len(muon_params),
        "adamw_param_tensors": len(adamw_params),
        "lowrank_pairs": len(lowrank_pairs),
        "dream_v4_linear_params": dream_v4_linear_params,
        "fullrank_linear_params": fullrank_linear_params,
        "dream_v4_linear_bytes": dream_v4_pb["packed_linear_bytes"],
        "fullrank_linear_bytes": fullrank_pb["packed_linear_bytes"],
        "linear_delta_bytes": lin_delta_b,
        "linear_rel_delta_pct": round(
            100.0 * lin_delta_b / max(1.0, dream_v4_pb["packed_linear_bytes"]), 5
        ),
        "dream_v4_total_mb": dream_v4_pb["packed_total_mb"],
        "fullrank_total_mb": fullrank_pb["packed_total_mb"],
        "total_delta_bytes": tot_delta_b,
        "total_rel_delta_pct": round(
            100.0 * tot_delta_b / max(1.0, dream_v4_pb["packed_total_bytes"]), 6
        ),
        "baseline_packed_total_mb": base_pb["packed_total_mb"],
        "iso_byte_delta_bytes": fullrank_pb["packed_total_bytes"] - base_pb["packed_total_bytes"],
    }


@torch.no_grad()
def _collect_diagnostics_r4_iso_byte_fullrank(model: nn.Module) -> dict[str, float]:
    """Collect unified v4 diagnostics + exact Full-Rank 1.58-Bit vs Low-Rank iso-byte telemetry."""
    diag = _collect_diagnostics_r4_dream_combo_v4(model)
    fr: _FullRankIsoByteState | None = getattr(model, "_r4_fullrank_iso_state", None)
    if fr is not None:
        lin_delta = fr.fullrank_linear_bytes - fr.dream_v4_linear_bytes
        tot_delta = fr.fullrank_total_bytes - fr.dream_v4_total_bytes
        diag["fullrank_intermediate_size"] = float(fr.fullrank_intermediate_size)
        diag["baseline_intermediate_size"] = float(fr.baseline_intermediate_size)
        diag["fullrank_bitlinear_count"] = float(fr.fullrank_bitlinear_count)
        diag["fullrank_lowrank_count"] = float(fr.fullrank_lowrank_count)
        diag["dream_v4_linear_bytes"] = float(fr.dream_v4_linear_bytes)
        diag["fullrank_linear_bytes"] = float(fr.fullrank_linear_bytes)
        diag["fullrank_vs_dream_v4_linear_delta_bytes"] = float(lin_delta)
        diag["fullrank_vs_dream_v4_linear_rel_delta_pct"] = round(
            100.0 * lin_delta / max(1.0, fr.dream_v4_linear_bytes), 5
        )
        diag["fullrank_vs_dream_v4_total_delta_bytes"] = float(tot_delta)
        diag["fullrank_vs_dream_v4_total_rel_delta_pct"] = round(
            100.0 * tot_delta / max(1.0, fr.dream_v4_total_bytes), 6
        )
        diag["dream_v4_linear_params"] = float(fr.dream_v4_linear_params)
        diag["fullrank_linear_params"] = float(fr.fullrank_linear_params)
    return diag


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return Phase 0 Iso-Byte Full-Rank 1.58-Bit control ExperimentSpec."""
    spec = ExperimentSpec(
        name="r4_iso_byte_fullrank_158bit",
        track=TRACK_NAME,
        description=(
            "Phase 0 Iso-Byte Scientific Control: EXACT same v4 Dream-Combo stack as "
            "r4_dream_combo_v4_bf16 (fixed hidden=512, MLA q/kv=256/128, 9L MoD Hyperloop, "
            "4x Hadamard-INT4 Engram, SparseMTP-50%, E4A, NorMuonInt8SR BF16+SR), replacing ALL "
            "LowRankBitLinear with Full-Rank 1.58-Bit BitLinear (1 GEMM, 0 mid_norm, uniform "
            "iso-byte intermediate_size=1176 -> -224 B / -0.0059% linear match)."
        ),
        patch_model=patch_r4_iso_byte_fullrank_158bit,
        build_optimizer=_build_v4_bf16_optimizer,
        compute_loss=_compute_loss_r4_dream_combo_v4,
        collect_diagnostics=_collect_diagnostics_r4_iso_byte_fullrank,
        transform_batch=None,
        after_step=_after_step_r4_dream_combo_v4,
        needs_logits=False,
    )
    return {spec.name: spec}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "get_experiments",
    "packed_bitlinear_158bit_matrix_bytes",
    "patch_r4_iso_byte_fullrank_158bit",
    "solve_fullrank_iso_byte_intermediate_size",
]
