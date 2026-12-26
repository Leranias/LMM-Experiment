"""Experiment specification contract and iso-byte inference accounting for the Knowledge-Density Lab.

All experimental tracks (Spur A/B/C/D and Round-2 combinations) plug into the benchmark harness
via `ExperimentSpec` and are audited strictly on their exact packed inference footprint using
`compute_packed_inference_bytes(model)`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import importlib
import math
from typing import Any

import torch
import torch.nn as nn

from src.model.bitlinear import BitLinear
from src.model.engram import EngramTable
from src.model.packed import (
    PackedBitLinear,
    PackedEngramEmbedding,
    PackedLowRankBitLinear,
)
from src.model.sub1bit import CodebookLinear, LowRankBitLinear

# Standard track modules discovered automatically when present in src/experiments/
TRACK_MODULES: tuple[str, ...] = (
    "src.experiments.muon_qat",
    "src.experiments.product_engram",
    "src.experiments.dense_signal",
    "src.experiments.hyperloop_routing",
    "src.experiments.token_multiview",
    "src.experiments.token_jepa",
    "src.experiments.token_rehearsal",
    "src.experiments.token_multiplier_wild",
    "src.experiments.round2_combo",
    "src.experiments.round3_sprint",
    "src.experiments.r4a_v3_hyperloop",
    "src.experiments.r4b_engram_frontier",
    "src.experiments.r4c_fp8_normuon",
    "src.experiments.r4c_muon_consensus",
    "src.experiments.r4d_fwd_bwd_shared",
    "src.experiments.r4d_rank_simplify",
    "src.experiments.r4e_inference_pareto",
    "src.experiments.r4_dream_combo_v4",
    "src.experiments.r4_iso_byte_fullrank",
)

_EMBED_TOP_PREFIXES = (
    "embed_tokens",
    "embed_in_proj",
    "embed_out_proj",
    "lm_head",
)


@dataclass
class ExperimentSpec:
    """Isolated experiment contract consumed by `scripts/run_knowledge_lab.py`.

    Attributes:
        name: Unique experiment identifier (e.g. ``"baseline_40m"``, ``"b1_muon_bf16_sr"``).
        track: Track label (e.g. ``"baseline"``, ``"spur_a"``, ``"spur_b"``, ``"spur_c"``, ``"spur_d"``).
        description: Short one-line scientific hypothesis for this isolated ablation.
        patch_model: Optional ``(model, cfg) -> dict | None`` mutating/patching the model in-place
            before device transfer and BF16 master-weight alignment.
        build_optimizer: Optional ``(model, cfg) -> torch.optim.Optimizer`` overriding the default
            ``BF16MasterAdamW`` (int8 + SR + m_sr).
        compute_loss: Optional ``(model, batch, base_out, step) -> torch.Tensor`` returning the
            scalar training loss. When set, ``base_out`` includes both ``"loss"`` and ``"logits"``
            and ``step`` is 1-indexed (``1..max_steps``). Evaluation always uses standard ``t+1`` CE.
        collect_diagnostics: Optional ``(model) -> dict[str, float]`` returning end-of-run
            mechanistic diagnostics logged into the experiment summary JSON.
        transform_batch: Optional ``(batch, step, model) -> dict[str, Any]`` called before the
            training forward pass (e.g., for FIM multiview or spaced-replay batch injection).
            May update ``"input_ids"``, ``"labels"``, and ``"unique_tokens_delta"``.
        after_step: Optional ``(model, batch, base_out, step) -> None`` called right after
            ``optimizer.step()`` (e.g., Lookahead slow-anchor consolidation or replay-buffer updates).
        needs_logits: Optional bool controlling whether ``model(...)`` materializes full
            ``[B, T, V]`` logits during training. Defaults to ``True`` when ``compute_loss`` is
            set and ``False`` otherwise; set ``False`` explicitly for low-VRAM hook-based losses.
    """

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
    transform_batch: Callable[[dict[str, Any], int, nn.Module], dict[str, Any]] | None = None
    after_step: Callable[[nn.Module, dict[str, Any], dict[str, torch.Tensor], int], None] | None = None
    needs_logits: bool | None = None


def normalize_experiment_spec(obj: Any) -> ExperimentSpec:
    """Convert an ExperimentSpec, compatible dataclass, or dict into a canonical ExperimentSpec."""
    if isinstance(obj, ExperimentSpec):
        return obj
    if isinstance(obj, dict):
        return ExperimentSpec(
            name=str(obj["name"]),
            track=str(obj.get("track", "unknown")),
            description=str(obj.get("description", "")),
            patch_model=obj.get("patch_model"),
            build_optimizer=obj.get("build_optimizer"),
            compute_loss=obj.get("compute_loss"),
            collect_diagnostics=obj.get("collect_diagnostics"),
            transform_batch=obj.get("transform_batch"),
            after_step=obj.get("after_step"),
            needs_logits=obj.get("needs_logits"),
        )
    return ExperimentSpec(
        name=str(getattr(obj, "name")),
        track=str(getattr(obj, "track", "unknown")),
        description=str(getattr(obj, "description", "")),
        patch_model=getattr(obj, "patch_model", None),
        build_optimizer=getattr(obj, "build_optimizer", None),
        compute_loss=getattr(obj, "compute_loss", None),
        collect_diagnostics=getattr(obj, "collect_diagnostics", None),
        transform_batch=getattr(obj, "transform_batch", None),
        after_step=getattr(obj, "after_step", None),
        needs_logits=getattr(obj, "needs_logits", None),
    )


def _is_training_only_module(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "training_only_for_inference", False)
        or getattr(mod, "is_training_only", False)
        or getattr(mod, "_is_training_only", False)
        or getattr(mod, "inference_bytes_excluded", False)
    )


def _is_engram_context(path: str, mod: nn.Module, in_engram: bool) -> bool:
    if in_engram or isinstance(mod, EngramTable):
        return True
    if getattr(mod, "is_engram_module", False):
        return True
    parts = path.lower().split(".") if path else []
    return any("engram" in p for p in parts)


def _packed_2bit_matrix_bytes(rows: int, cols: int, *, is_binary: bool = False) -> int:
    """Exact packed inference bytes for a ternary (2-bit) or binary (1-bit) 2D weight + FP32 scale."""
    if is_binary:
        return rows * math.ceil(cols / 8) + 4
    return rows * math.ceil(cols / 4) + 4


def _quantized_table_bytes(
    tensor: torch.Tensor,
    quant_bits: float,
    *,
    per_row_scale: bool = True,
    scale_bytes_per_row: int = 2,
) -> int:
    """Compute exact packed inference bytes for a quantized lookup table tensor."""
    if tensor.ndim >= 2:
        rows = int(tensor.numel() // tensor.shape[-1])
        cols = int(tensor.shape[-1])
    else:
        rows = 1
        cols = int(tensor.numel())

    bits = float(quant_bits)
    if bits <= 1.0 + 1e-6:
        data_bytes = rows * math.ceil(cols / 8)
    elif bits <= 2.0 + 1e-6:
        data_bytes = rows * math.ceil(cols / 4)
    elif bits <= 4.0 + 1e-6:
        data_bytes = rows * math.ceil(cols / 2)
    elif bits <= 8.0 + 1e-6:
        data_bytes = rows * cols
    else:
        data_bytes = rows * cols * 2

    if bits >= 16.0 - 1e-6:
        scale_bytes = 0
    elif per_row_scale:
        scale_bytes = rows * int(scale_bytes_per_row)
    else:
        scale_bytes = 4
    return data_bytes + scale_bytes


def _param_key(p: torch.Tensor) -> tuple[int, int, tuple[int, ...]]:
    """Deduplication key respecting tied weights and recurrently shared blocks."""
    try:
        ptr = int(p.data_ptr())
    except Exception:
        ptr = id(p)
    return (ptr, int(p.numel()), tuple(p.shape))


def compute_packed_inference_bytes(model: nn.Module) -> dict[str, float]:
    """Audit exact packed inference footprint in MiB and raw bytes on a true iso-byte basis.

    Accounting rules:
      - ``BitLinear`` / ``LowRankBitLinear`` weights: 2 bits per ternary weight (4 weights/byte,
        row-aligned ``ceil(in_features / 4)``) + 4-byte FP32 absmean scale per quantized matrix.
      - ``EngramTable`` & custom Engram modules: lookup tables counted at their actual storage
        precision (16-bit BF16 by default; 4-bit INT4 + per-row scale or 2-bit ternary + scale
        when a module exposes ``quant_bits`` / ``engram_quant_bits`` or ``packed_table_bytes()``).
        All Engram projections, convs, norms, and latent-key codebooks are counted at BF16
        (2 bytes/param) inside ``packed_engram_mb``.
      - Embeddings (``embed_tokens``, ``embed_in_proj``, ``embed_out_proj``, untied ``lm_head``),
        RMSNorms, MLA ``w_kr``, micro-routing gates, mHC weights, and value-residual gates:
        BF16 (2 bytes/param).
      - Tied parameters (e.g. ``lm_head.weight is embed_tokens.weight``) and recurrently shared
        blocks (e.g. Hyperloop core blocks) are deduplicated and counted ONCE.
      - Training-only submodules marked with ``training_only_for_inference = True`` (e.g. C1 MTP
        head) are excluded from ``packed_total_mb`` and reported separately in ``training_only_mb``.
    """
    seen_params: set[tuple[int, int, tuple[int, ...]]] = set()
    seen_modules: set[int] = set()

    packed_linear_bytes = 0
    packed_engram_bytes = 0
    packed_engram_table_bytes = 0
    packed_embed_bytes = 0
    packed_other_bytes = 0
    total_inference_params = 0

    def _mark_seen(p: torch.Tensor) -> bool:
        key = _param_key(p)
        if key in seen_params:
            return False
        seen_params.add(key)
        return True

    def _walk_inference(mod: nn.Module, path: str, in_engram: bool) -> None:
        nonlocal packed_linear_bytes, packed_engram_bytes, packed_engram_table_bytes
        nonlocal packed_embed_bytes, packed_other_bytes, total_inference_params

        if _is_training_only_module(mod):
            return
        if id(mod) in seen_modules:
            return
        seen_modules.add(id(mod))

        cur_engram = _is_engram_context(path, mod, in_engram)

        # 1. Ternary / Binary quantized linear layers
        if isinstance(mod, BitLinear):
            if _mark_seen(mod.weight):
                is_bin = mod.mode == "1bit"
                packed_linear_bytes += _packed_2bit_matrix_bytes(
                    mod.out_features, mod.in_features, is_binary=is_bin
                )
                total_inference_params += int(mod.weight.numel())
        elif isinstance(mod, LowRankBitLinear):
            if _mark_seen(mod.weight_a):
                packed_linear_bytes += _packed_2bit_matrix_bytes(
                    mod.rank, mod.in_features, is_binary=False
                )
                total_inference_params += int(mod.weight_a.numel())
            if _mark_seen(mod.weight_b):
                packed_linear_bytes += _packed_2bit_matrix_bytes(
                    mod.out_features, mod.rank, is_binary=False
                )
                total_inference_params += int(mod.weight_b.numel())
        elif isinstance(mod, PackedBitLinear):
            packed_linear_bytes += int(mod.packed_weight.numel()) + int(mod.weight_scale.numel()) * 4
            total_inference_params += int(mod.in_features * mod.out_features)
        elif isinstance(mod, PackedLowRankBitLinear):
            packed_linear_bytes += (
                int(mod.packed_weight_a.numel())
                + int(mod.packed_weight_b.numel())
                + (int(mod.scale_a.numel()) + int(mod.scale_b.numel())) * 4
            )
            total_inference_params += int(mod.stored_weight_count)
        elif isinstance(mod, CodebookLinear):
            n_blocks = (mod.out_features * mod.in_features) // mod.block_size
            idx_bits = math.ceil(math.log2(max(2, mod.codebook_size)))
            idx_bytes = math.ceil((n_blocks * idx_bits) / 8.0)
            cb_bytes = int(mod.codebook_size * mod.block_size * 2)
            packed_linear_bytes += idx_bytes + cb_bytes
            if hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
                _mark_seen(mod.weight)
            total_inference_params += int(mod.out_features * mod.in_features)
        elif isinstance(mod, PackedEngramEmbedding):
            b = int(mod.storage_bytes())
            packed_engram_bytes += b
            packed_engram_table_bytes += b
            total_inference_params += int(mod.num_embeddings * mod.embedding_dim)
        elif cur_engram:
            # 1) Whole-module Engram accounting hook (e.g. a2_engram_int4_ste / a1 / a3)
            if callable(getattr(mod, "packed_engram_bytes", None)):
                all_params = list(mod.parameters())
                unseen_all = [p for p in all_params if _mark_seen(p)]
                if unseen_all or not all_params:
                    b_total = int(mod.packed_engram_bytes())
                    b_table = (
                        int(mod.packed_engram_table_bytes())
                        if callable(getattr(mod, "packed_engram_table_bytes", None))
                        else b_total
                    )
                    packed_engram_bytes += b_total
                    packed_engram_table_bytes += b_table
                    total_inference_params += sum(int(p.numel()) for p in unseen_all)
                return

            # 2) Leaf lookup-table hooks via packed_table_bytes() or quant_bits/engram_quant_bits
            q_bits = getattr(mod, "quant_bits", getattr(mod, "engram_quant_bits", None))
            if callable(getattr(mod, "packed_table_bytes", None)):
                direct_params = list(mod.named_parameters(recurse=False))
                unseen_direct = [p for _, p in direct_params if _mark_seen(p)]
                if unseen_direct:
                    b = int(mod.packed_table_bytes())
                    packed_engram_bytes += b
                    packed_engram_table_bytes += b
                    total_inference_params += sum(int(p.numel()) for p in unseen_direct)
            elif q_bits is not None:
                per_row = bool(getattr(mod, "per_row_scale", True))
                sc_b = int(
                    getattr(mod, "scale_bytes_per_row", getattr(mod, "row_scale_bytes", 2))
                )
                for p_name, p in mod.named_parameters(recurse=False):
                    if _mark_seen(p):
                        b = _quantized_table_bytes(
                            p, float(q_bits), per_row_scale=per_row, scale_bytes_per_row=sc_b
                        )
                        packed_engram_bytes += b
                        packed_engram_table_bytes += b
                        total_inference_params += int(p.numel())

        # 2. Account for any remaining direct parameters on this module at BF16 (2 B/param)
        for p_name, p in mod.named_parameters(recurse=False):
            if not _mark_seen(p):
                continue
            n_el = int(p.numel())
            b = n_el * 2  # BF16 inference storage
            total_inference_params += n_el
            full_name = f"{path}.{p_name}" if path else p_name

            if cur_engram:
                packed_engram_bytes += b
                is_table_like = isinstance(mod, nn.Embedding) or any(
                    tok in full_name.lower()
                    for tok in ("embeddings", "table", "codebook", "values", "mem_")
                )
                if is_table_like:
                    packed_engram_table_bytes += b
            elif full_name.startswith(_EMBED_TOP_PREFIXES):
                packed_embed_bytes += b
            else:
                packed_other_bytes += b

        # 3. Recurse into children
        for child_name, child in mod.named_children():
            child_path = f"{path}.{child_name}" if path else child_name
            _walk_inference(child, child_path, cur_engram)

    _walk_inference(model, "", False)

    # Second pass: measure training-only parameters excluded from inference (for full auditability)
    training_only_bytes = 0
    seen_train_only: set[tuple[int, int, tuple[int, ...]]] = set()
    for mod in model.modules():
        if _is_training_only_module(mod):
            for p in mod.parameters():
                key = _param_key(p)
                if key in seen_params or key in seen_train_only:
                    continue
                seen_train_only.add(key)
                training_only_bytes += int(p.numel()) * 2

    packed_total_bytes = (
        packed_linear_bytes + packed_engram_bytes + packed_embed_bytes + packed_other_bytes
    )
    packed_body_bytes = packed_linear_bytes + packed_engram_bytes + packed_other_bytes
    mib = 1024.0 * 1024.0

    return {
        "packed_total_mb": round(packed_total_bytes / mib, 4),
        "packed_linear_mb": round(packed_linear_bytes / mib, 4),
        "packed_engram_mb": round(packed_engram_bytes / mib, 4),
        "packed_engram_table_mb": round(packed_engram_table_bytes / mib, 4),
        "packed_embed_mb": round(packed_embed_bytes / mib, 4),
        "packed_other_mb": round(packed_other_bytes / mib, 4),
        "packed_body_mb": round(packed_body_bytes / mib, 4),
        "training_only_mb": round(training_only_bytes / mib, 4),
        "packed_total_bytes": float(packed_total_bytes),
        "packed_linear_bytes": float(packed_linear_bytes),
        "packed_engram_bytes": float(packed_engram_bytes),
        "packed_engram_table_bytes": float(packed_engram_table_bytes),
        "packed_embed_bytes": float(packed_embed_bytes),
        "packed_other_bytes": float(packed_other_bytes),
        "training_only_bytes": float(training_only_bytes),
        "total_inference_params": float(total_inference_params),
    }


def collect_baseline_diagnostics(model: nn.Module) -> dict[str, float]:
    """Lightweight universal diagnostics for baseline (ternary sparsity & Engram norms)."""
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


def get_baseline_experiments() -> dict[str, ExperimentSpec]:
    """Return the unmodified 40M MLA + 0.64-Bit + Engram baseline experiment."""
    return {
        "baseline_40m": ExperimentSpec(
            name="baseline_40m",
            track="baseline",
            description=(
                "Unmodified 40M MLA + 0.64-Bit LowRankBitLinear (Edge 1.58-Bit) + BF16 Engram "
                "trained with BF16MasterAdamW (int8 + SR + m_sr)."
            ),
            patch_model=None,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_baseline_diagnostics,
        )
    }


def discover_experiments(extra_modules: tuple[str, ...] = ()) -> dict[str, ExperimentSpec]:
    """Discover baseline + all available track experiments in `src/experiments/`."""
    registry: dict[str, ExperimentSpec] = dict(get_baseline_experiments())
    for mod_name in (*TRACK_MODULES, *extra_modules):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name or (exc.name and mod_name.startswith(exc.name)):
                continue
            raise
        raw_exps: Any = None
        if hasattr(mod, "get_experiments") and callable(mod.get_experiments):
            raw_exps = mod.get_experiments()
        elif hasattr(mod, "EXPERIMENTS"):
            raw_exps = mod.EXPERIMENTS
        if isinstance(raw_exps, dict):
            for k, v in raw_exps.items():
                spec = normalize_experiment_spec(v)
                registry[spec.name] = spec
        elif isinstance(raw_exps, (list, tuple)):
            for v in raw_exps:
                spec = normalize_experiment_spec(v)
                registry[spec.name] = spec
    return registry


__all__ = [
    "ExperimentSpec",
    "TRACK_MODULES",
    "collect_baseline_diagnostics",
    "compute_packed_inference_bytes",
    "discover_experiments",
    "get_baseline_experiments",
    "normalize_experiment_spec",
]
