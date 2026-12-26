"""Spur C: Denser Training Signals (STRICTLY ISOLATED, ~0 Extra Inference Bytes).

Implements three strictly isolated training-signal / latent-residual ablations for the
40M MLA + 0.64-Bit LowRankBitLinear + Engram proxy without modifying any base model,
trainer, or config files:

1. ``c1_mtp_t2`` — Lightweight DeepSeek-V3 style Multi-Token Prediction (t+1 & t+2):
   Training-only RMSNorm + bilinear gated projection combining causal hidden state
   ``h_t`` with shifted next-token embedding ``e_{t+1}``, projected through the existing
   factorized ``embed_out_proj`` and tied ``lm_head`` via ``chunked_linear_cross_entropy``
   to predict ``token_{t+2}`` with weight ``lambda_mtp = 0.25``. Discarded at inference
   (0 extra inference bytes); eval/val/fact probes remain 100% standard t+1 prediction.

2. ``c2_mla_value_res`` — MLA Compressed Latent Value-Residual (``c_kv`` Shortcut):
   Saves layer 0's compressed latent ``c_kv_0`` (only ``kv_lora_rank`` dims) and mixes it
   into every deeper MLA layer via a learned per-layer scalar gate:
       ``c_kv_l = (1 - sigma(g_l)) * c_kv_l + sigma(g_l) * c_kv_0``
   Centered-parameterized as ``logit = init_bias + gate_scale * raw_g`` so step 0 starts
   near 0 (matching baseline), weight decay pulls toward baseline, BF16+SR maintains fine
   resolution near 0, and AdamW can smoothly open gates within 1,000 steps. Total extra
   inference size across 11 deeper layers: 22 bytes in BF16 (< 0.0001 MB << 0.001 MB).

3. ``c3_surprise_loss`` — Online Info-Density / Surprise-Weighted Token Loss:
   Gentle, detached per-token surprise weighting active only after warmup:
       ``w_i = clamp((min(loss_i, q95) / ema_loss)^gamma, 0.5, 2.0)``
   normalized to exact mean 1.0 over valid tokens (``gamma = 0.35``), capping extreme
   >95th-percentile irreducible noise outliers. Uses a 0-recompute chunked weighted CE
   kernel when full logits are not materialized (RTX 3060 VRAM-safe) and adds 0 extra
   parameters / 0 extra inference bytes. Eval remains 100% unweighted standard CE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.bitlinear import RMSNorm
from src.model.chunked_ce import (
    chunked_linear_cross_entropy,
    resolve_chunked_ce_chunk_size,
)
from src.model.mla import MultiHeadLatentAttention

try:
    from src.experiments import ExperimentSpec  # type: ignore[import-not-found]
except ImportError:  # Fallback when src/experiments/__init__.py is not yet present on branch

    @dataclass
    class ExperimentSpec:  # type: ignore[no-redef]
        name: str
        track: str
        description: str
        patch_model: Callable[[nn.Module, Any], dict[str, Any] | None] | None = None
        build_optimizer: Callable[[nn.Module, Any], Any] | None = None
        compute_loss: (
            Callable[[nn.Module, Any, dict[str, torch.Tensor], int], torch.Tensor] | None
        ) = None
        collect_diagnostics: Callable[[nn.Module], dict[str, float]] | None = None
        transform_batch: Callable[[dict[str, Any], int, nn.Module], Any] | None = None
        after_step: Callable[[nn.Module, dict[str, Any], dict[str, torch.Tensor], int], None] | None = None
        needs_logits: bool | None = None


TRACK_NAME = "spur_c"

# Default scientific hyperparameters for the 3 isolated Spur C ablations
DEFAULT_MTP_LAMBDA = 0.25
DEFAULT_CKV_INIT_BIAS = -4.5
DEFAULT_CKV_GATE_SCALE = 10.0
DEFAULT_SURPRISE_GAMMA = 0.35
DEFAULT_SURPRISE_W_MIN = 0.5
DEFAULT_SURPRISE_W_MAX = 2.0
DEFAULT_SURPRISE_OUTLIER_Q = 0.95
DEFAULT_SURPRISE_EMA_DECAY = 0.98
DEFAULT_SURPRISE_WARMUP = 100


# ---------------------------------------------------------------------------
# Shared Utilities
# ---------------------------------------------------------------------------


def _extract_batch_tensors(
    batch: Any,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
    """Extract ``(input_ids, context_ids, labels, ignore_index)`` from dict or tuple batches."""
    if isinstance(batch, dict):
        if "input_ids" not in batch:
            raise KeyError(f"Batch dict missing 'input_ids'; keys={list(batch.keys())}")
        input_ids = batch["input_ids"]
        context_ids = batch.get("context_ids", None)
        labels = batch.get("labels", input_ids)
        if labels is None:
            labels = input_ids
        ignore_index = int(batch.get("ignore_index", -100))
        return input_ids, context_ids, labels, ignore_index

    if isinstance(batch, (tuple, list)):
        if len(batch) == 2:
            context_ids, input_ids = batch
            return input_ids, context_ids, input_ids, -100
        if len(batch) == 3:
            context_ids, input_ids, labels = batch
            return input_ids, context_ids, labels, -100

    raise TypeError(f"Unsupported batch container type: {type(batch)!r}")


def _resolve_warmup_steps(cfg: Any, default: int = DEFAULT_SURPRISE_WARMUP) -> int:
    """Read ``cfg.training.warmup_steps`` from either dataclass or dict config."""
    if cfg is None:
        return int(default)
    if isinstance(cfg, dict):
        train_sec = cfg.get("training", {})
        if isinstance(train_sec, dict) and "warmup_steps" in train_sec:
            return max(0, int(train_sec["warmup_steps"]))
        if "warmup_steps" in cfg:
            return max(0, int(cfg["warmup_steps"]))
        return int(default)
    train_cfg = getattr(cfg, "training", None)
    if train_cfg is not None and hasattr(train_cfg, "warmup_steps"):
        return max(0, int(train_cfg.warmup_steps))
    if hasattr(cfg, "warmup_steps"):
        return max(0, int(cfg.warmup_steps))
    return int(default)


def _reference_param(model: nn.Module) -> torch.nn.Parameter:
    embed = getattr(model, "embed_tokens", None)
    if embed is not None and hasattr(embed, "weight"):
        return embed.weight
    first = next(model.parameters(), None)
    if first is None:
        raise ValueError("Model has no parameters.")
    return first


def _model_hidden_size_and_eps(model: nn.Module) -> tuple[int, float]:
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "hidden_size"):
        hidden_size = int(cfg.hidden_size)
        eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
        return hidden_size, eps
    norm = getattr(model, "norm", None)
    if norm is not None and hasattr(norm, "weight"):
        return int(norm.weight.shape[0]), float(getattr(norm, "eps", 1e-6))
    raise ValueError("Cannot infer hidden_size from model.")


def _mark_training_only(module: nn.Module) -> None:
    """Tag a module and every submodule/parameter as training-only (0 extra inference bytes)."""
    for sub in module.modules():
        sub.training_only = True  # type: ignore[attr-defined]
        sub._training_only = True  # type: ignore[attr-defined]
        sub._is_training_only = True  # type: ignore[attr-defined]
        sub.is_training_only = True  # type: ignore[attr-defined]
        sub.training_only_for_inference = True  # type: ignore[attr-defined]
        sub.inference_bytes_excluded = True  # type: ignore[attr-defined]
    for param in module.parameters():
        param._training_only = True  # type: ignore[attr-defined]
        param.training_only = True  # type: ignore[attr-defined]


def _resolve_chunk_size(
    model: nn.Module,
    n_tokens: int,
    vocab_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> int:
    raw_csz = getattr(model, "chunked_ce_chunk_size", 512)
    return resolve_chunked_ce_chunk_size(
        raw_csz,
        n_tokens=max(1, int(n_tokens)),
        vocab_size=max(1, int(vocab_size)),
        device=device,
        dtype=dtype,
    )


def _compute_dtype_for(tensor: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled():
        return torch.get_autocast_dtype(tensor.device.type)
    return tensor.dtype


def _embed_tokens_to_hidden(model: nn.Module, token_ids: torch.Tensor) -> torch.Tensor:
    """Embed token IDs into backbone ``hidden_size`` space (handles factorized embeddings)."""
    if hasattr(model, "_embed_ids") and callable(model._embed_ids):
        return model._embed_ids(token_ids)
    emb = model.embed_tokens(token_ids)
    embed_in_proj = getattr(model, "embed_in_proj", None)
    if embed_in_proj is not None:
        return embed_in_proj(emb)
    return emb


# ===========================================================================
# ABLATION C1: Lightweight Multi-Token Prediction (t+1 & t+2) — 0 Inference B
# ===========================================================================


class LightweightMTPHead(nn.Module):
    """DeepSeek-V3 style training-only MTP-2 predictor module (0 extra inference bytes).

    Combines normalized final hidden state ``h_t`` with normalized shifted next-token
    embedding ``e_{t+1}`` via a token-wise bilinear gated residual projection:
        ``h_n = RMSNorm(h_t)``, ``e_n = RMSNorm(e_{t+1})``
        ``cat = [h_n, e_n]``
        ``h_mtp = RMSNorm(h_n + W_out(SiLU(W_gate(cat)) * W_val(cat)))``

    Strictly token-wise (zero sequence mixing): output at position ``t`` depends ONLY on
    ``h_t`` (tokens ``<= t``) and ``e_{t+1}`` (token ``t+1``), predicting ``token_{t+2}``.
    Discarded completely at inference/eval.
    """

    training_only: bool = True

    def __init__(self, hidden_size: int, rms_norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.h_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.e_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        self.val_proj = nn.Linear(2 * self.hidden_size, self.hidden_size, bias=False)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.out_norm = RMSNorm(self.hidden_size, eps=rms_norm_eps)

        nn.init.normal_(self.gate_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.val_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        _mark_training_only(self)

    def packed_inference_bytes(self) -> int:
        """Training-only head is discarded at inference -> strictly 0 inference bytes."""
        return 0

    def forward(self, h_t: torch.Tensor, e_next: torch.Tensor) -> torch.Tensor:
        if e_next.dtype != h_t.dtype:
            e_next = e_next.to(h_t.dtype)
        h_n = self.h_norm(h_t)
        e_n = self.e_norm(e_next)
        cat = torch.cat([h_n, e_n], dim=-1)
        if not torch.is_autocast_enabled() and cat.dtype != self.gate_proj.weight.dtype:
            cat = cat.to(self.gate_proj.weight.dtype)
            h_n = h_n.to(self.gate_proj.weight.dtype)
        gated = F.silu(self.gate_proj(cat)) * self.val_proj(cat)
        delta = self.out_proj(gated)
        if delta.dtype != h_n.dtype:
            delta = delta.to(h_n.dtype)
        return self.out_norm(h_n + delta)


@dataclass
class _C1MTPState:
    lambda_mtp: float = DEFAULT_MTP_LAMBDA
    ema_decay: float = 0.95
    last_norm_hidden: torch.Tensor | None = None
    last_mtp_loss: torch.Tensor | None = None
    last_base_loss: torch.Tensor | None = None
    ema_mtp_loss: torch.Tensor | None = None
    ema_base_loss: torch.Tensor | None = None
    ema_steps: int = 0
    training_only_params: int = 0
    hook_handle: Any = None


def patch_model_c1_mtp_t2(
    model: nn.Module,
    cfg: Any = None,
    *,
    lambda_mtp: float = DEFAULT_MTP_LAMBDA,
) -> dict[str, Any]:
    """Attach the training-only MTP-2 head and final-norm capture hook to ``model``."""
    del cfg  # Unused; hidden_size & eps are read directly from model
    if lambda_mtp < 0.0:
        raise ValueError(f"lambda_mtp must be >= 0.0, got {lambda_mtp}")
    if hasattr(model, "_dense_signal_c1_state"):
        raise RuntimeError("c1_mtp_t2 is already attached to this model.")
    if not hasattr(model, "norm") or not hasattr(model, "lm_head"):
        raise ValueError("Model must expose `.norm` and `.lm_head` for c1_mtp_t2.")

    ref = _reference_param(model)
    hidden_size, eps = _model_hidden_size_and_eps(model)

    mtp_head = LightweightMTPHead(hidden_size=hidden_size, rms_norm_eps=eps).to(
        device=ref.device, dtype=ref.dtype
    )
    _mark_training_only(mtp_head)
    # Register as submodule so build_optimizer(model, cfg) trains it automatically
    model._training_only_mtp_head = mtp_head

    n_mtp_params = sum(p.numel() for p in mtp_head.parameters())
    state = _C1MTPState(
        lambda_mtp=float(lambda_mtp),
        training_only_params=int(n_mtp_params),
    )

    def _capture_norm_hidden(
        _mod: nn.Module,
        _inp: tuple[Any, ...],
        output: torch.Tensor,
    ) -> None:
        if model.training and torch.is_grad_enabled():
            state.last_norm_hidden = output
        else:
            state.last_norm_hidden = None

    state.hook_handle = model.norm.register_forward_hook(_capture_norm_hidden)
    model._dense_signal_c1_state = state

    return {
        "experiment": "c1_mtp_t2",
        "lambda_mtp": float(lambda_mtp),
        "training_only_params": int(n_mtp_params),
        "extra_inference_bytes": 0,
    }


def strip_c1_mtp_for_inference(model: nn.Module) -> None:
    """Discard the training-only MTP-2 module & hook for deployment (exact 0 extra bytes)."""
    state: _C1MTPState | None = getattr(model, "_dense_signal_c1_state", None)
    if state is not None:
        state.last_norm_hidden = None
        if state.hook_handle is not None:
            state.hook_handle.remove()
            state.hook_handle = None
        delattr(model, "_dense_signal_c1_state")
    if hasattr(model, "_training_only_mtp_head"):
        delattr(model, "_training_only_mtp_head")


def compute_loss_c1_mtp_t2(
    model: nn.Module,
    batch: Any,
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Compute ``base_t1_loss + lambda_mtp * mtp_t2_loss`` during training; pure ``t+1`` at eval."""
    del step
    state: _C1MTPState | None = getattr(model, "_dense_signal_c1_state", None)
    mtp_head: LightweightMTPHead | None = getattr(model, "_training_only_mtp_head", None)
    if state is None or mtp_head is None:
        raise RuntimeError("compute_loss_c1_mtp_t2 called on a model not patched with c1_mtp_t2.")

    norm_hidden = state.last_norm_hidden
    state.last_norm_hidden = None  # Always clear immediately to avoid retaining graph

    base_loss = base_out["loss"]
    if not model.training or not torch.is_grad_enabled() or norm_hidden is None:
        return base_loss

    input_ids, _context_ids, labels, ignore_index = _extract_batch_tensors(batch)
    target_len = int(input_ids.shape[1])
    if target_len < 3:
        return base_loss

    # Strip any MLA context prefix or Mamba memory prefix cleanly
    target_hidden = norm_hidden[:, -target_len:, :]

    # Strict causal MTP-2 shift alignment:
    #   position t in [0 .. T-3]: h_t (<= t) + e_{t+1} (token t+1) -> target labels[:, t+2]
    h_t = target_hidden[:, :-2, :]
    next_token_ids = input_ids[:, 1:-1]
    e_next = _embed_tokens_to_hidden(model, next_token_ids)

    # Mask cross-document / ignored mid-token transitions without CPU-GPU sync
    mid_ignored = labels[:, 1:-1] == ignore_index
    mtp_labels = torch.where(
        mid_ignored,
        labels.new_full((), ignore_index),
        labels[:, 2:],
    )

    h_mtp = mtp_head(h_t, e_next)
    embed_out_proj = getattr(model, "embed_out_proj", None)
    if embed_out_proj is not None:
        if not torch.is_autocast_enabled() and h_mtp.dtype != embed_out_proj.weight.dtype:
            h_mtp = h_mtp.to(embed_out_proj.weight.dtype)
        mtp_emb = embed_out_proj(h_mtp)
    else:
        mtp_emb = h_mtp

    lm_head = model.lm_head
    compute_dtype = _compute_dtype_for(mtp_emb)
    chunk_size = _resolve_chunk_size(
        model,
        n_tokens=int(mtp_emb.shape[0] * mtp_emb.shape[1]),
        vocab_size=int(lm_head.weight.shape[0]),
        device=mtp_emb.device,
        dtype=compute_dtype,
    )
    mtp_loss = chunked_linear_cross_entropy(
        mtp_emb,
        lm_head.weight,
        mtp_labels,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        bias=lm_head.bias,
    )

    with torch.no_grad():
        mtp_det = mtp_loss.detach().float()
        base_det = base_loss.detach().float()
        state.last_mtp_loss = mtp_det
        state.last_base_loss = base_det
        state.ema_steps += 1
        d = state.ema_decay
        if state.ema_mtp_loss is None:
            state.ema_mtp_loss = mtp_det.clone()
            state.ema_base_loss = base_det.clone()
        else:
            state.ema_mtp_loss = state.ema_mtp_loss * d + mtp_det * (1.0 - d)
            assert state.ema_base_loss is not None
            state.ema_base_loss = state.ema_base_loss * d + base_det * (1.0 - d)

    return base_loss + state.lambda_mtp * mtp_loss


def collect_diagnostics_c1_mtp_t2(model: nn.Module) -> dict[str, float]:
    """Return scalar MTP-2 auxiliary loss diagnostics."""
    state: _C1MTPState | None = getattr(model, "_dense_signal_c1_state", None)
    if state is None:
        return {}
    diag: dict[str, float] = {
        "c1_mtp_lambda": float(state.lambda_mtp),
        "c1_mtp_steps": float(state.ema_steps),
        "c1_mtp_training_only_params": float(state.training_only_params),
        "c1_extra_inference_bytes": 0.0,
    }
    if state.last_mtp_loss is not None:
        diag["c1_mtp_loss_last"] = float(state.last_mtp_loss.item())
    if state.last_base_loss is not None:
        diag["c1_base_loss_last"] = float(state.last_base_loss.item())
    if state.ema_mtp_loss is not None and state.ema_base_loss is not None:
        ema_mtp = float(state.ema_mtp_loss.item())
        ema_base = float(state.ema_base_loss.item())
        diag["c1_mtp_loss_ema"] = ema_mtp
        diag["c1_base_loss_ema"] = ema_base
        diag["c1_mtp_to_base_ratio"] = ema_mtp / max(ema_base, 1e-8)
    return diag


# ===========================================================================
# ABLATION C2: MLA Compressed Latent Value-Residual (c_kv Shortcut, <0.001 MB)
# ===========================================================================


class MLACkvResidualGates(nn.Module):
    """Per-layer scalar residual gates for mixing layer 0's ``c_kv_0`` into deeper MLA layers.

    Uses centered parameterization ``alpha_l = sigmoid(init_bias + gate_scale * gate_logits[i])``
    with ``gate_logits`` initialized to ``0.0``:
    - Step 0 starts near 0 (``sigmoid(-4.5) ~= 0.011``), matching baseline dynamics.
    - Weight decay pulls toward ``0.0`` (baseline), never artificially opening the gate.
    - Under BF16+SR and cosine AdamW over 1,000 steps (``sum(lr) ~= 0.41``), ``gate_scale=10``
      lets effective logits move cleanly across ``[-8.6, -0.4]`` (``alpha in [0.0002, 0.40]``)
      with fine BF16 mantissa resolution near ``0.0``.
    - Overhead for 11 deeper layers: 11 params = 22 bytes in BF16 (``0.000021 MB << 0.001 MB``).
    """

    def __init__(
        self,
        layer_indices: list[int] | tuple[int, ...],
        *,
        init_bias: float = DEFAULT_CKV_INIT_BIAS,
        gate_scale: float = DEFAULT_CKV_GATE_SCALE,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.layer_indices: tuple[int, ...] = tuple(int(i) for i in layer_indices)
        self.init_bias = float(init_bias)
        self.gate_scale = float(gate_scale)
        self.gate_logits = nn.Parameter(
            torch.zeros(len(self.layer_indices), device=device, dtype=dtype or torch.float32)
        )

    def alpha_for(self, slot_idx: int) -> torch.Tensor:
        return torch.sigmoid(self.init_bias + self.gate_scale * self.gate_logits[slot_idx])

    @torch.no_grad()
    def effective_alphas(self) -> torch.Tensor:
        return torch.sigmoid(self.init_bias + self.gate_scale * self.gate_logits.detach().float())


@dataclass
class _C2MLACkvState:
    first_layer_idx: int
    last_layer_idx: int
    deeper_layer_indices: tuple[int, ...]
    c_kv_0: torch.Tensor | None = None
    awaiting_backward_recompute: bool = False
    active_cached_call: bool = False
    outer_grad_enabled: bool = False
    hook_handles: list[Any] = field(default_factory=list)


def patch_model_c2_mla_value_res(
    model: nn.Module,
    cfg: Any = None,
    *,
    init_bias: float = DEFAULT_CKV_INIT_BIAS,
    gate_scale: float = DEFAULT_CKV_GATE_SCALE,
) -> dict[str, Any]:
    """Install layer-0 compressed ``c_kv`` residual shortcuts across all deeper MLA layers."""
    del cfg
    if hasattr(model, "_dense_signal_c2_state"):
        raise RuntimeError("c2_mla_value_res is already attached to this model.")
    layers = getattr(model, "layers", None)
    if layers is None:
        raise ValueError("Model must expose `.layers` for c2_mla_value_res.")

    mla_entries: list[tuple[int, MultiHeadLatentAttention]] = []
    for idx, block in enumerate(layers):
        attn = getattr(block, "attn", None)
        if isinstance(attn, MultiHeadLatentAttention):
            mla_entries.append((idx, attn))

    if len(mla_entries) < 2:
        raise ValueError(
            f"c2_mla_value_res requires >= 2 MultiHeadLatentAttention layers, found {len(mla_entries)}."
        )

    base_rank = mla_entries[0][1].kv_lora_rank
    for idx, attn in mla_entries[1:]:
        if attn.kv_lora_rank != base_rank:
            raise ValueError(
                f"Mismatched kv_lora_rank at layer {idx}: {attn.kv_lora_rank} != {base_rank}."
            )

    first_idx, first_attn = mla_entries[0]
    deeper_entries = mla_entries[1:]
    deeper_indices = tuple(idx for idx, _ in deeper_entries)
    last_idx = deeper_indices[-1]

    ref = _reference_param(model)
    gates = MLACkvResidualGates(
        deeper_indices,
        init_bias=init_bias,
        gate_scale=gate_scale,
        device=ref.device,
        dtype=ref.dtype,
    )
    model.mla_value_res_gates = gates

    state = _C2MLACkvState(
        first_layer_idx=first_idx,
        last_layer_idx=last_idx,
        deeper_layer_indices=deeper_indices,
    )

    def _model_pre_hook(_mod: nn.Module, _inp: tuple[Any, ...]) -> None:
        state.c_kv_0 = None
        state.awaiting_backward_recompute = False
        state.active_cached_call = False
        state.outer_grad_enabled = torch.is_grad_enabled()

    state.hook_handles.append(model.register_forward_pre_hook(_model_pre_hook))

    def _first_attn_pre_hook(
        _mod: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        # Detect use_cache=True (including forward_with_kv_cache, which bypasses model.forward)
        use_cache = kwargs.get("use_cache", None)
        if use_cache is None and len(args) > 4:
            use_cache = args[4]
        is_cached = bool(use_cache)
        state.active_cached_call = is_cached
        if is_cached:
            state.awaiting_backward_recompute = False
            state.c_kv_0 = None

    state.hook_handles.append(
        first_attn.register_forward_pre_hook(_first_attn_pre_hook, with_kwargs=True)
    )

    # Ensure kv_norm always fires even if w_ukv uses fused_in_norm on CUDA fast_ternary_autograd
    def _make_ukv_unwrap_hook() -> Callable[..., Any]:
        def _unwrap_fused_in_norm(
            _mod: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            fused_norm = kwargs.get("fused_in_norm", None)
            if fused_norm is not None:
                c_kv = fused_norm(args[0])
                new_kwargs = dict(kwargs)
                new_kwargs["fused_in_norm"] = None
                return (c_kv, *args[1:]), new_kwargs
            return None

        return _unwrap_fused_in_norm

    for _, attn in mla_entries:
        state.hook_handles.append(
            attn.w_ukv.register_forward_pre_hook(_make_ukv_unwrap_hook(), with_kwargs=True)
        )

    def _save_c_kv_0(
        _mod: nn.Module,
        _inp: tuple[Any, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        if state.awaiting_backward_recompute:
            # Layer 0's own backward recompute: do not overwrite or re-arm state
            return output
        state.c_kv_0 = output
        need_ckpt_keep = bool(
            getattr(model, "gradient_checkpointing", False)
            and model.training
            and state.outer_grad_enabled
            and not state.active_cached_call
        )
        if need_ckpt_keep and output.requires_grad:

            def _clear_after_consumers(grad: torch.Tensor) -> torch.Tensor:
                state.c_kv_0 = None
                state.awaiting_backward_recompute = False
                return grad

            output.register_hook(_clear_after_consumers)
        return output

    state.hook_handles.append(first_attn.kv_norm.register_forward_hook(_save_c_kv_0))

    def _make_mix_hook(layer_idx: int, slot_idx: int) -> Callable[..., torch.Tensor]:
        is_last = layer_idx == last_idx

        def _mix_c_kv(
            _mod: nn.Module,
            _inp: tuple[Any, ...],
            output: torch.Tensor,
        ) -> torch.Tensor:
            c0 = state.c_kv_0
            if c0 is None:
                raise RuntimeError(
                    f"c2_mla_value_res: layer {layer_idx} expected saved c_kv_0 from layer "
                    f"{first_idx}, but c_kv_0 is None."
                )
            if c0.shape != output.shape:
                raise RuntimeError(
                    f"c2_mla_value_res: shape mismatch at layer {layer_idx}: "
                    f"c_kv_0={tuple(c0.shape)} vs c_kv_l={tuple(output.shape)}."
                )

            alpha = gates.alpha_for(slot_idx).to(device=output.device, dtype=output.dtype)
            c0_cast = c0 if c0.dtype == output.dtype else c0.to(output.dtype)
            mixed = (1.0 - alpha) * output + alpha * c0_cast

            if is_last:
                need_ckpt_keep = bool(
                    getattr(model, "gradient_checkpointing", False)
                    and model.training
                    and state.outer_grad_enabled
                    and not state.active_cached_call
                )
                if need_ckpt_keep:
                    state.awaiting_backward_recompute = True
                else:
                    state.c_kv_0 = None
            return mixed

        return _mix_c_kv

    for slot_idx, (layer_idx, attn) in enumerate(deeper_entries):
        state.hook_handles.append(
            attn.kv_norm.register_forward_hook(_make_mix_hook(layer_idx, slot_idx))
        )

    model._dense_signal_c2_state = state

    extra_params = int(gates.gate_logits.numel())
    extra_bytes_bf16 = extra_params * 2
    init_alpha_val = 1.0 / (1.0 + math.exp(-float(init_bias)))
    return {
        "experiment": "c2_mla_value_res",
        "source_layer": int(first_idx),
        "target_layers": list(deeper_indices),
        "kv_lora_rank": int(base_rank),
        "init_alpha": init_alpha_val,
        "extra_params": extra_params,
        "extra_inference_bytes_bf16": extra_bytes_bf16,
        "extra_inference_mb_bf16": extra_bytes_bf16 / (1024.0 * 1024.0),
    }


def collect_diagnostics_c2_mla_value_res(model: nn.Module) -> dict[str, float]:
    """Return per-layer effective ``sigma(g_l)`` gate values and summary statistics."""
    gates: MLACkvResidualGates | None = getattr(model, "mla_value_res_gates", None)
    if gates is None:
        return {}
    alphas = gates.effective_alphas()
    vals = alphas.cpu().tolist()
    extra_bytes = float(gates.gate_logits.numel() * 2)
    diag: dict[str, float] = {
        "c2_gate_mean": float(alphas.mean().item()),
        "c2_gate_min": float(alphas.min().item()),
        "c2_gate_max": float(alphas.max().item()),
        "c2_gate_std": float(alphas.std(unbiased=False).item()) if alphas.numel() > 1 else 0.0,
        "c2_extra_inference_bytes": extra_bytes,
    }
    for layer_idx, val in zip(gates.layer_indices, vals):
        diag[f"c2_gate_l{layer_idx}"] = float(val)
    return diag


# ===========================================================================
# ABLATION C3: Online Info-Density / Surprise-Weighted Token Loss (0 Bytes)
# ===========================================================================


@torch.no_grad()
def _chunked_per_token_nll_no_grad(
    hidden_2d: torch.Tensor,
    weight: torch.Tensor,
    labels_1d: torch.Tensor,
    bias: torch.Tensor | None,
    chunk_size: int,
    ignore_index: int,
) -> torch.Tensor:
    """Compute exact FP32 per-token NLL in chunks without materializing ``[N, V]`` logits."""
    n_tokens = int(hidden_2d.shape[0])
    if n_tokens == 0:
        return hidden_2d.new_zeros((0,), dtype=torch.float32)

    compute_dtype = _compute_dtype_for(hidden_2d)
    h_comp = hidden_2d.to(compute_dtype)
    w_comp = weight.to(compute_dtype)
    b_comp = bias.to(compute_dtype) if bias is not None else None
    labels_long = labels_1d.to(torch.long)
    valid_mask = labels_long != ignore_index

    out_nll = torch.zeros((n_tokens,), device=hidden_2d.device, dtype=torch.float32)
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        hc = h_comp[start:end]
        yc = labels_long[start:end]
        mc = valid_mask[start:end]
        safe_yc = torch.where(mc, yc, 0)

        logits = F.linear(hc, w_comp, b_comp).float()
        log_probs = F.log_softmax(logits, dim=-1)
        nll = -log_probs.gather(dim=-1, index=safe_yc.unsqueeze(-1)).squeeze(-1)
        out_nll[start:end] = nll * mc.to(torch.float32)
        del logits, log_probs
    return out_nll


class ChunkedWeightedLinearCrossEntropyFn(torch.autograd.Function):
    """Single-pass, 0-recompute chunked weighted Linear + FP32 Cross-Entropy autograd op.

    Computes ``sum_i (w_i * NLL_i) / sum_i (w_i * mask_i)`` with exact FP32 log-softmax
    and analytical gradients ``dlogits_i = (softmax_i - one_hot(y_i)) * w_i / sum_w``,
    never materializing the full ``[N, V]`` logits matrix in VRAM.
    """

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        labels_1d: torch.Tensor,
        weights_1d: torch.Tensor,
        bias: torch.Tensor | None,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        if hidden_2d.ndim != 2:
            raise ValueError(f"Expected 2D hidden_2d [N, D], got {tuple(hidden_2d.shape)}.")
        if weight.ndim != 2 or weight.shape[1] != hidden_2d.shape[1]:
            raise ValueError(
                f"Weight shape {tuple(weight.shape)} incompatible with hidden_2d {tuple(hidden_2d.shape)}."
            )
        n_tokens = int(hidden_2d.shape[0])
        vocab_size = int(weight.shape[0])
        if labels_1d.shape != (n_tokens,) or weights_1d.shape != (n_tokens,):
            raise ValueError(
                f"labels_1d {tuple(labels_1d.shape)} and weights_1d {tuple(weights_1d.shape)} "
                f"must both have shape ({n_tokens},)."
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

        compute_dtype = _compute_dtype_for(hidden_2d)
        need_h_grad = bool(ctx.needs_input_grad[0])
        need_w_grad = bool(ctx.needs_input_grad[1])
        need_b_grad = bool(bias is not None and ctx.needs_input_grad[4])
        need_any_grad = need_h_grad or need_w_grad or need_b_grad

        ctx.h_dtype = hidden_2d.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None

        if n_tokens == 0:
            grad_h = (
                torch.zeros((0, hidden_2d.shape[1]), device=hidden_2d.device, dtype=compute_dtype)
                if need_h_grad
                else None
            )
            grad_w = (
                torch.zeros((vocab_size, hidden_2d.shape[1]), device=weight.device, dtype=compute_dtype)
                if need_w_grad
                else None
            )
            grad_b = (
                torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
                if need_b_grad
                else None
            )
            ctx.save_for_backward(grad_h, grad_w, grad_b)
            return hidden_2d.new_zeros((), dtype=torch.float32)

        h_comp = hidden_2d.to(compute_dtype)
        w_comp = weight.to(compute_dtype)
        b_comp = bias.to(compute_dtype) if bias is not None else None
        labels_long = labels_1d.to(torch.long)
        valid_mask = labels_long != ignore_index
        eff_weights = weights_1d.detach().float() * valid_mask.to(torch.float32)
        weight_sum = eff_weights.sum()
        inv_wsum = torch.where(
            weight_sum > 0.0,
            1.0 / weight_sum.clamp(min=1e-12),
            weight_sum.new_zeros((), dtype=torch.float32),
        )

        loss_sum = h_comp.new_zeros((), dtype=torch.float32)
        grad_h = torch.empty_like(h_comp) if need_h_grad else None
        grad_w = torch.zeros_like(w_comp) if need_w_grad else None
        grad_b = (
            torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
            if need_b_grad
            else None
        )

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            hc = h_comp[start:end]
            yc = labels_long[start:end]
            mc = valid_mask[start:end]
            mc_f = mc.to(torch.float32)
            wc = eff_weights[start:end]
            safe_yc = torch.where(mc, yc, 0)

            logits = F.linear(hc, w_comp, b_comp).float()
            log_probs = F.log_softmax(logits, dim=-1)
            nll = -log_probs.gather(dim=-1, index=safe_yc.unsqueeze(-1)).squeeze(-1)
            loss_sum = loss_sum + (nll * wc).sum()

            if need_any_grad:
                probs = log_probs.exp_()
                probs.scatter_add_(
                    dim=-1,
                    index=safe_yc.unsqueeze(-1),
                    src=(-mc_f).unsqueeze(-1),
                )
                probs.mul_((wc * inv_wsum).unsqueeze(-1))

                if grad_b is not None:
                    grad_b.add_(probs.sum(dim=0))

                dlogits = probs.to(compute_dtype)
                if grad_h is not None:
                    grad_h[start:end] = dlogits @ w_comp
                if grad_w is not None:
                    grad_w.addmm_(dlogits.t(), hc)
                del probs, dlogits

            del logits, log_probs

        ctx.save_for_backward(grad_h, grad_w, grad_b)
        return loss_sum * inv_wsum

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        torch.Tensor | None,
        None,
        None,
    ]:
        grad_h, grad_w, grad_b = ctx.saved_tensors
        out_h = (grad_h * grad_output.to(grad_h.dtype)).to(ctx.h_dtype) if grad_h is not None else None
        out_w = (grad_w * grad_output.to(grad_w.dtype)).to(ctx.w_dtype) if grad_w is not None else None
        out_b = (grad_b * grad_output.to(grad_b.dtype)).to(ctx.b_dtype) if grad_b is not None else None
        return out_h, out_w, None, None, out_b, None, None


def chunked_weighted_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    token_weights: torch.Tensor,
    *,
    chunk_size: int = 512,
    ignore_index: int = -100,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute weighted exact FP32 Cross-Entropy over ``hidden_states @ weight.T + bias`` in chunks."""
    if hidden_states.ndim < 2:
        raise ValueError(
            f"Expected hidden_states with ndim >= 2, got {tuple(hidden_states.shape)}."
        )
    hidden_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    labels_1d = labels.reshape(-1)
    weights_1d = token_weights.reshape(-1)
    return ChunkedWeightedLinearCrossEntropyFn.apply(
        hidden_2d,
        weight,
        labels_1d,
        weights_1d,
        bias,
        int(chunk_size),
        int(ignore_index),
    )


@dataclass
class _C3SurpriseState:
    gamma: float = DEFAULT_SURPRISE_GAMMA
    w_min: float = DEFAULT_SURPRISE_W_MIN
    w_max: float = DEFAULT_SURPRISE_W_MAX
    outlier_quantile: float = DEFAULT_SURPRISE_OUTLIER_Q
    ema_decay: float = DEFAULT_SURPRISE_EMA_DECAY
    warmup_steps: int = DEFAULT_SURPRISE_WARMUP
    last_lm_input: torch.Tensor | None = None
    ema_loss: torch.Tensor | None = None
    ema_steps: int = 0
    active_last: float = 0.0
    last_unweighted_loss: torch.Tensor | None = None
    last_weighted_loss: torch.Tensor | None = None
    last_w_mean: torch.Tensor | None = None
    last_w_std: torch.Tensor | None = None
    last_w_min: torch.Tensor | None = None
    last_w_max: torch.Tensor | None = None
    last_w_p95: torch.Tensor | None = None
    last_q95_loss: torch.Tensor | None = None
    last_frac_clipped: torch.Tensor | None = None
    hook_handle: Any = None


@torch.no_grad()
def _update_ema_loss(state: _C3SurpriseState, batch_mean_loss: torch.Tensor) -> torch.Tensor:
    """Update and return running online EMA of unweighted token loss (pure tensor op)."""
    val = batch_mean_loss.detach().float()
    state.ema_steps += 1
    if state.ema_loss is None:
        state.ema_loss = val.clone()
    else:
        d = state.ema_decay
        state.ema_loss = state.ema_loss * d + val * (1.0 - d)
    return state.ema_loss


@torch.no_grad()
def compute_surprise_token_weights(
    per_token_nll: torch.Tensor,
    valid_mask: torch.Tensor,
    state: _C3SurpriseState,
) -> torch.Tensor:
    """Compute detached, outlier-capped, mean-1.0-normalized surprise weights for 1D NLLs.

    Formula:
      1. Cap extreme irreducible outliers at the batch ``outlier_quantile`` (default 95th pct):
             ``l_cap_i = min(loss_i, q95)``
      2. Compute gentle bounded surprise weight relative to online ``ema_loss``:
             ``raw_w_i = clamp((l_cap_i / ema_loss) ** gamma, w_min, w_max)``
      3. Normalize valid weights to exact mean 1.0 (0.0 on ignored positions) so effective
         step scale remains matched to unweighted CE.
    """
    nll_fp32 = per_token_nll.detach().float()
    valid_f = valid_mask.to(torch.float32)
    valid_count = valid_f.sum()

    # Handle empty / all-ignored edge case without CPU-GPU sync when valid_count == 0
    valid_losses = nll_fp32[valid_mask]
    if valid_losses.numel() == 0:
        return torch.zeros_like(nll_fp32)

    batch_mean = valid_losses.mean()
    ema_ref = _update_ema_loss(state, batch_mean).clamp(min=1e-4)

    if valid_losses.numel() >= 2 and 0.0 < state.outlier_quantile < 1.0:
        q_cap = torch.quantile(valid_losses, state.outlier_quantile)
        capped_valid = torch.minimum(valid_losses, q_cap)
        frac_clipped = (valid_losses > q_cap).to(torch.float32).mean()
    else:
        q_cap = valid_losses.max()
        capped_valid = valid_losses
        frac_clipped = valid_losses.new_zeros(())

    ratio = (capped_valid / ema_ref).clamp(min=1e-6)
    raw_w = torch.pow(ratio, state.gamma).clamp(min=state.w_min, max=state.w_max)
    norm_w = raw_w / raw_w.mean().clamp(min=1e-6)

    weights_full = torch.zeros_like(nll_fp32)
    weights_full[valid_mask] = norm_w

    state.last_unweighted_loss = batch_mean
    state.last_w_mean = norm_w.mean()
    state.last_w_std = norm_w.std(unbiased=False) if norm_w.numel() > 1 else norm_w.new_zeros(())
    state.last_w_min = norm_w.min()
    state.last_w_max = norm_w.max()
    state.last_w_p95 = (
        torch.quantile(norm_w, 0.95) if norm_w.numel() >= 2 else norm_w.max()
    )
    state.last_q95_loss = q_cap
    state.last_frac_clipped = frac_clipped
    del valid_count
    return weights_full.detach()


def patch_model_c3_surprise_loss(
    model: nn.Module,
    cfg: Any = None,
    *,
    gamma: float = DEFAULT_SURPRISE_GAMMA,
    w_min: float = DEFAULT_SURPRISE_W_MIN,
    w_max: float = DEFAULT_SURPRISE_W_MAX,
    outlier_quantile: float = DEFAULT_SURPRISE_OUTLIER_Q,
    ema_decay: float = DEFAULT_SURPRISE_EMA_DECAY,
    warmup_steps: int | None = None,
) -> dict[str, Any]:
    """Attach read-only pre-``lm_head`` capture hook for online surprise-weighted loss (0 bytes)."""
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0.0, got {gamma}")
    if not (0.0 < w_min <= 1.0 <= w_max):
        raise ValueError(f"Expected 0 < w_min <= 1 <= w_max, got [{w_min}, {w_max}].")
    if not (0.0 < outlier_quantile <= 1.0):
        raise ValueError(f"outlier_quantile must be in (0, 1], got {outlier_quantile}.")
    if not (0.0 <= ema_decay < 1.0):
        raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}.")
    if hasattr(model, "_dense_signal_c3_state"):
        raise RuntimeError("c3_surprise_loss is already attached to this model.")
    if not hasattr(model, "lm_head"):
        raise ValueError("Model must expose `.lm_head` for c3_surprise_loss.")

    resolved_warmup = (
        int(warmup_steps)
        if warmup_steps is not None
        else _resolve_warmup_steps(cfg, default=DEFAULT_SURPRISE_WARMUP)
    )
    state = _C3SurpriseState(
        gamma=float(gamma),
        w_min=float(w_min),
        w_max=float(w_max),
        outlier_quantile=float(outlier_quantile),
        ema_decay=float(ema_decay),
        warmup_steps=max(0, resolved_warmup),
    )

    # Capture the exact input entering lm_head: embed_out_proj output if factorized, else norm output
    capture_mod = getattr(model, "embed_out_proj", None)
    if capture_mod is None:
        capture_mod = getattr(model, "norm", None)
    if capture_mod is None:
        raise ValueError("Model must expose `.embed_out_proj` or `.norm` for c3_surprise_loss.")

    def _capture_lm_input(
        _mod: nn.Module,
        _inp: tuple[Any, ...],
        output: torch.Tensor,
    ) -> None:
        if model.training and torch.is_grad_enabled():
            state.last_lm_input = output
        else:
            state.last_lm_input = None

    state.hook_handle = capture_mod.register_forward_hook(_capture_lm_input)
    model._dense_signal_c3_state = state

    return {
        "experiment": "c3_surprise_loss",
        "gamma": float(gamma),
        "w_min": float(w_min),
        "w_max": float(w_max),
        "outlier_quantile": float(outlier_quantile),
        "ema_decay": float(ema_decay),
        "warmup_steps": int(state.warmup_steps),
        "extra_params": 0,
        "extra_inference_bytes": 0,
    }


def compute_loss_c3_surprise_loss(
    model: nn.Module,
    batch: Any,
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Compute online surprise-weighted CE after warmup; exact unweighted CE during warmup & eval."""
    state: _C3SurpriseState | None = getattr(model, "_dense_signal_c3_state", None)
    if state is None:
        raise RuntimeError(
            "compute_loss_c3_surprise_loss called on a model not patched with c3_surprise_loss."
        )

    lm_input = state.last_lm_input
    state.last_lm_input = None  # Always clear immediately to avoid retaining graph

    base_loss = base_out["loss"]
    if not model.training or not torch.is_grad_enabled():
        return base_loss

    # step is 1-indexed in harness (1..max_steps); warmup_steps=100 keeps steps 1..100 untouched
    is_warmup = (state.warmup_steps > 0) and (step <= state.warmup_steps)
    if is_warmup:
        with torch.no_grad():
            _update_ema_loss(state, base_loss)
            state.active_last = 0.0
            state.last_unweighted_loss = base_loss.detach().float()
            state.last_weighted_loss = base_loss.detach().float()
            one = base_loss.new_ones((), dtype=torch.float32)
            zero = base_loss.new_zeros((), dtype=torch.float32)
            state.last_w_mean = one
            state.last_w_std = zero
            state.last_w_min = one
            state.last_w_max = one
            state.last_w_p95 = one
            state.last_frac_clipped = zero
        return base_loss

    input_ids, _context_ids, labels, ignore_index = _extract_batch_tensors(batch)
    target_len = int(input_ids.shape[1])
    if target_len < 2:
        return base_loss

    shift_labels = labels[:, 1:].contiguous()
    shift_labels_1d = shift_labels.view(-1)
    valid_mask = shift_labels_1d != ignore_index

    # Fast exact path when logits are already materialized in base_out
    logits = base_out.get("logits", None)
    if logits is not None:
        shift_logits = logits[:, :-1, :].contiguous()
        vocab_size = int(shift_logits.shape[-1])
        per_tok_nll = F.cross_entropy(
            shift_logits.view(-1, vocab_size).float(),
            shift_labels_1d.to(torch.long),
            reduction="none",
            ignore_index=ignore_index,
        )
        token_weights = compute_surprise_token_weights(per_tok_nll.detach(), valid_mask, state)
        w_sum = token_weights.sum()
        weighted_loss = torch.where(
            w_sum > 0.0,
            (per_tok_nll * token_weights).sum() / w_sum.clamp(min=1e-12),
            per_tok_nll.sum() * 0.0,
        )
        state.active_last = 1.0
        state.last_weighted_loss = weighted_loss.detach().float()
        return weighted_loss

    # Low-VRAM chunked path (used when return_logits=False / chunked_ce is enabled)
    if lm_input is None:
        raise RuntimeError(
            "c3_surprise_loss: base_out has no 'logits' and pre-lm_head hidden was not captured."
        )

    target_hidden = lm_input[:, -target_len:, :]
    shift_hidden = target_hidden[:, :-1, :].contiguous()
    shift_hidden_2d = shift_hidden.view(-1, shift_hidden.shape[-1])

    lm_head = model.lm_head
    compute_dtype = _compute_dtype_for(shift_hidden_2d)
    chunk_size = min(
        256,
        _resolve_chunk_size(
            model,
            n_tokens=int(shift_hidden_2d.shape[0]),
            vocab_size=int(lm_head.weight.shape[0]),
            device=shift_hidden_2d.device,
            dtype=compute_dtype,
        ),
    )

    per_tok_nll_det = _chunked_per_token_nll_no_grad(
        shift_hidden_2d,
        lm_head.weight,
        shift_labels_1d,
        lm_head.bias,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
    )
    token_weights = compute_surprise_token_weights(per_tok_nll_det, valid_mask, state)
    weighted_loss = chunked_weighted_linear_cross_entropy(
        shift_hidden_2d,
        lm_head.weight,
        shift_labels_1d,
        token_weights,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        bias=lm_head.bias,
    )
    state.active_last = 1.0
    state.last_weighted_loss = weighted_loss.detach().float()
    return weighted_loss


def collect_diagnostics_c3_surprise_loss(model: nn.Module) -> dict[str, float]:
    """Return online surprise-weighting distribution and EMA loss diagnostics."""
    state: _C3SurpriseState | None = getattr(model, "_dense_signal_c3_state", None)
    if state is None:
        return {}
    diag: dict[str, float] = {
        "c3_active": float(state.active_last),
        "c3_gamma": float(state.gamma),
        "c3_warmup_steps": float(state.warmup_steps),
        "c3_ema_steps": float(state.ema_steps),
        "c3_extra_inference_bytes": 0.0,
    }
    if state.ema_loss is not None:
        diag["c3_ema_loss"] = float(state.ema_loss.item())
    if state.last_unweighted_loss is not None:
        diag["c3_unweighted_loss_last"] = float(state.last_unweighted_loss.item())
    if state.last_weighted_loss is not None:
        diag["c3_weighted_loss_last"] = float(state.last_weighted_loss.item())
    if state.last_w_mean is not None:
        diag["c3_weight_mean"] = float(state.last_w_mean.item())
    if state.last_w_std is not None:
        diag["c3_weight_std"] = float(state.last_w_std.item())
    if state.last_w_min is not None:
        diag["c3_weight_min"] = float(state.last_w_min.item())
    if state.last_w_max is not None:
        diag["c3_weight_max"] = float(state.last_w_max.item())
    if state.last_w_p95 is not None:
        diag["c3_weight_p95"] = float(state.last_w_p95.item())
    if state.last_q95_loss is not None:
        diag["c3_outlier_q95_loss"] = float(state.last_q95_loss.item())
    if state.last_frac_clipped is not None:
        diag["c3_frac_clipped_outliers"] = float(state.last_frac_clipped.item())
    return diag


# ===========================================================================
# Experiment Registry (Strictly Isolated Spur C Ablations)
# ===========================================================================


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return all 3 strictly isolated Spur C experiments keyed by experiment name."""
    specs = [
        ExperimentSpec(
            name="c1_mtp_t2",
            track=TRACK_NAME,
            description=(
                "Lightweight DeepSeek-V3 style training-only MTP-2 head (h_t + e_{t+1} -> y_{t+2}, "
                "lambda=0.25) sharing embed_out_proj & tied lm_head via chunked CE; 0 extra inference bytes."
            ),
            patch_model=patch_model_c1_mtp_t2,
            build_optimizer=None,
            compute_loss=compute_loss_c1_mtp_t2,
            collect_diagnostics=collect_diagnostics_c1_mtp_t2,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="c2_mla_value_res",
            track=TRACK_NAME,
            description=(
                "MLA compressed latent c_kv value-residual shortcut from layer 0 to all deeper MLA "
                "layers via learned per-layer scalar gates initialized near 0 (<0.001 MB overhead)."
            ),
            patch_model=patch_model_c2_mla_value_res,
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_diagnostics_c2_mla_value_res,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="c3_surprise_loss",
            track=TRACK_NAME,
            description=(
                "Online surprise-weighted token CE (w_i = clamp((min(loss_i, q95)/ema)^0.35, 0.5, 2.0), "
                "mean-1.0 normalized, detached, post-warmup only); 0 extra inference bytes."
            ),
            patch_model=patch_model_c3_surprise_loss,
            build_optimizer=None,
            compute_loss=compute_loss_c3_surprise_loss,
            collect_diagnostics=collect_diagnostics_c3_surprise_loss,
            needs_logits=False,
        ),
    ]
    return {spec.name: spec for spec in specs}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()
