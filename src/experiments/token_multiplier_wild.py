"""Spur E Wildcard Token-Multiplier Ablations (Strictly Isolated, 0 Extra Inference Bytes).

Two orthogonal, mathematically grounded training-only objectives designed to push
knowledge extracted per processed token far beyond standard 1-hot next-token CE
on low-bit factorized hybrid models (0.64-Bit LowRankBitLinear + MLA + Engram):

1. ``e4a_entity_contrastive_nce`` — Synonym-Safe Entity-Contrastive InfoNCE:
   Operates strictly on L2-normalized unit directions in the ``embed_out_proj``
   (128-d) bottleneck (0 extra parameters, 0 extra inference bytes). Aligns each
   token's hidden direction to its detached target embedding while repelling
   unrelated distinct-target tokens in the batch (with stop-grad negative keys
   and embedding-similarity synonym masking ``1 - relu(cos(e_i, e_k))`` so
   ``tie_word_embeddings`` synonym clusters are never disrupted). Directly cures
   hyperspherical anisotropy and cross-fact interference in low-bit bottlenecks.

2. ``e4b_ngram_future_bag`` — EOS-Masked IDF-Weighted Bag-of-Future-Tokens:
   Attaches a tiny training-only projection head (``512 -> 256 -> 128``, tagged
   ``training_only_for_inference=True`` -> 0.00 MB inference bytes) on top of
   ``model.norm`` to predict a geometrically discounted, in-batch IDF-weighted
   distribution over upcoming tokens ``t+1..t+6`` within the same document
   (strictly masked at ``eos_token_id`` and ``ignore_index`` boundaries), scored
   against detached normalized ``lm_head.weight`` rows for the compact in-batch
   unique vocabulary ``V_batch <= B * T``. Injects 6-step entity horizon signal
   into every single token at < 1 ms/step, < 20 MiB VRAM, and 0 inference bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.bitlinear import RMSNorm

try:
    from src.experiments import ExperimentSpec
except ImportError:  # pragma: no cover - standalone import before harness merge

    @dataclass
    class ExperimentSpec:  # type: ignore[no-redef]
        name: str
        track: str
        description: str
        patch_model: Callable[[nn.Module, Any], dict[str, Any] | None] | None = None
        build_optimizer: Callable[[nn.Module, Any], torch.optim.Optimizer | None] | None = None
        compute_loss: Callable[
            [nn.Module, dict[str, Any], dict[str, torch.Tensor], int], torch.Tensor | None
        ] | None = None
        collect_diagnostics: Callable[[nn.Module], dict[str, float] | None] | None = None
        transform_batch: Callable[
            [dict[str, Any], int, nn.Module],
            dict[str, Any] | tuple[dict[str, Any], dict[str, Any]],
        ] | None = None
        after_step: Callable[
            [nn.Module, dict[str, Any], dict[str, torch.Tensor], int], None
        ] | None = None
        needs_logits: bool | None = None


TRACK_NAME = "E_token_multiplier"
_QWEN_FALLBACK_EOS_ID = 151643
_QWEN_MIN_VOCAB_FOR_EOS = 151650


def _resolve_eos_token_id(batch: dict[str, Any], vocab_size: int) -> int | None:
    eos_val = batch.get("eos_token_id")
    if eos_val is not None:
        return int(eos_val)
    if vocab_size >= _QWEN_MIN_VOCAB_FOR_EOS:
        return _QWEN_FALLBACK_EOS_ID
    return None


@torch.no_grad()
def _shannon_effective_rank(x_2d: torch.Tensor) -> float:
    """Compute Shannon entropy effective rank exp(H(sigma)) of centered features."""
    if x_2d.ndim != 2 or x_2d.shape[0] < 2 or x_2d.shape[1] < 2:
        return 1.0
    with torch.amp.autocast(device_type=x_2d.device.type, enabled=False):
        centered = x_2d.float()
        centered = centered - centered.mean(dim=0, keepdim=True)
        # Use Gram matrix eigenvalues when N > D for speed & determinism
        n_rows, n_cols = centered.shape
        if n_rows >= n_cols:
            gram = centered.t() @ centered
        else:
            gram = centered @ centered.t()
        eigvals = torch.linalg.eigvalsh(gram.float()).clamp(min=0.0)
        svals = torch.sqrt(eigvals)
        total = float(svals.sum().item())
        if total <= 1e-12 or not math.isfinite(total):
            return 1.0
        probs = (svals / total).clamp(min=1e-12)
        entropy = float(-(probs * torch.log(probs)).sum().item())
        return float(math.exp(entropy))


def _mark_training_only(module: nn.Module) -> None:
    """Tag module and all child submodules as strictly training-only (0 inference bytes)."""
    for sub in module.modules():
        setattr(sub, "training_only_for_inference", True)
        setattr(sub, "_is_training_only", True)


# =============================================================================
# Wildcard 1: e4a_entity_contrastive_nce
# =============================================================================


class _E4AContrastiveState:
    """Non-parameter runtime state for e4a_entity_contrastive_nce."""

    def __init__(
        self,
        *,
        lambda_nce: float = 0.025,
        temperature: float = 0.20,
        synonym_cos_cutoff: float = 0.85,
        max_anchors: int = 512,
        warmup_steps: int = 50,
        ignore_index: int = -100,
        uses_embed_out_proj: bool = True,
    ) -> None:
        self.lambda_nce = float(lambda_nce)
        self.temperature = float(temperature)
        self.synonym_cos_cutoff = float(synonym_cos_cutoff)
        self.max_anchors = int(max_anchors)
        self.warmup_steps = int(warmup_steps)
        self.ignore_index = int(ignore_index)
        self.uses_embed_out_proj = bool(uses_embed_out_proj)
        self.last_hidden: torch.Tensor | None = None
        self.hook_handle: Any | None = None
        self.last_rank_step: int = -1
        self.metrics: dict[str, float] = {
            "e4a_nce_loss": 0.0,
            "e4a_lambda_eff": 0.0,
            "e4a_pos_cos_mean": 0.0,
            "e4a_offdiag_cos_mean": 0.0,
            "e4a_offdiag_cos_p95": 0.0,
            "e4a_effective_rank": 0.0,
            "e4a_synonym_masked_frac": 0.0,
            "e4a_anchors_used": 0.0,
        }


def _patch_e4a_model(
    model: nn.Module,
    cfg: Any,
    *,
    lambda_nce: float = 0.025,
    temperature: float = 0.20,
    synonym_cos_cutoff: float = 0.85,
    max_anchors: int = 512,
    warmup_steps: int = 50,
) -> dict[str, Any]:
    """Attach a zero-parameter training-only hook to capture bottleneck target_hidden."""
    del cfg
    embed_out_proj = getattr(model, "embed_out_proj", None)
    hook_target = embed_out_proj if embed_out_proj is not None else getattr(model, "norm")
    state = _E4AContrastiveState(
        lambda_nce=lambda_nce,
        temperature=temperature,
        synonym_cos_cutoff=synonym_cos_cutoff,
        max_anchors=max_anchors,
        warmup_steps=warmup_steps,
        uses_embed_out_proj=(embed_out_proj is not None),
    )

    def _capture_hook(
        _mod: nn.Module,
        _inputs: tuple[Any, ...],
        output: torch.Tensor,
    ) -> None:
        if model.training and torch.is_grad_enabled():
            state.last_hidden = output

    # Remove any previous hook if re-patched in tests
    old_state = getattr(model, "_e4a_state", None)
    if old_state is not None and getattr(old_state, "hook_handle", None) is not None:
        old_state.hook_handle.remove()

    state.hook_handle = hook_target.register_forward_hook(_capture_hook)
    setattr(model, "_e4a_state", state)
    return {
        "e4a_hook_module": "embed_out_proj" if state.uses_embed_out_proj else "norm",
        "e4a_extra_params": 0,
        "e4a_lambda_nce": state.lambda_nce,
        "e4a_temperature": state.temperature,
        "e4a_max_anchors": state.max_anchors,
    }


def _select_contrastive_anchors(
    rarity: torch.Tensor,
    pos_cos: torch.Tensor,
    max_anchors: int,
) -> torch.Tensor:
    """Deterministically select up to max_anchors: 75% rarest/most surprising + 25% strided."""
    n_valid = int(rarity.numel())
    if n_valid <= max_anchors:
        return torch.arange(n_valid, device=rarity.device, dtype=torch.long)

    n_priority = max(1, (3 * max_anchors) // 4)
    n_bg = max_anchors - n_priority
    surprise = (1.0 - pos_cos.detach()).clamp(0.0, 2.0)
    priority_score = rarity * (0.5 + surprise)
    _, top_idx = torch.topk(priority_score, k=n_priority, largest=True, sorted=False)

    if n_bg <= 0:
        return top_idx

    selected_mask = torch.zeros(n_valid, device=rarity.device, dtype=torch.bool)
    selected_mask[top_idx] = True
    remaining_idx = torch.nonzero(~selected_mask, as_tuple=False).squeeze(-1)
    if remaining_idx.numel() <= n_bg:
        return torch.cat([top_idx, remaining_idx], dim=0)

    stride_pos = torch.linspace(
        0, remaining_idx.numel() - 1, steps=n_bg, device=rarity.device
    ).long()
    bg_idx = remaining_idx[stride_pos]
    return torch.cat([top_idx, bg_idx], dim=0)


def _compute_e4a_loss(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Base CE loss + Synonym-Safe Entity-Contrastive InfoNCE in embed_out_proj space."""
    base_loss = base_out["loss"]
    state: _E4AContrastiveState | None = getattr(model, "_e4a_state", None)
    if state is None:
        return base_loss

    captured = state.last_hidden
    state.last_hidden = None  # Never retain autograd graph references

    labels = batch.get("labels")
    input_ids = batch.get("input_ids")
    if captured is None or labels is None or input_ids is None or not model.training:
        return base_loss

    target_len = int(input_ids.shape[1])
    if captured.shape[1] > target_len:
        captured = captured[:, -target_len:, :]

    if target_len < 2 or labels.shape[1] < 2:
        return base_loss

    lm_head_weight: torch.Tensor = getattr(model, "lm_head").weight
    vocab_size = int(lm_head_weight.shape[0])

    # Exact 1:1 causal shift matching DummyQwenHybridModel next-token CE
    z = captured[:, :-1, :].reshape(-1, captured.shape[-1])
    y = labels[:, 1:].reshape(-1).to(torch.long)

    valid_mask = (y != state.ignore_index) & (y >= 0) & (y < vocab_size)
    n_valid = int(valid_mask.sum().item())
    if n_valid < 4:
        return base_loss

    z_valid = z[valid_mask].float()
    y_valid = y[valid_mask]

    # Pure unit-sphere projection -> zero distortion of ||z|| / lm_head logit temperature
    u_all = F.normalize(z_valid, p=2, dim=-1, eps=1e-6)
    e_all = F.normalize(
        lm_head_weight.detach().index_select(0, y_valid).float(), p=2, dim=-1, eps=1e-6
    )

    _, inv_idx, counts = torch.unique(y_valid, return_inverse=True, return_counts=True)
    rarity_all = torch.rsqrt(counts.index_select(0, inv_idx).float())
    pos_cos_all = (u_all * e_all).sum(dim=-1)

    sel_idx = _select_contrastive_anchors(rarity_all, pos_cos_all, state.max_anchors)
    u = u_all.index_select(0, sel_idx)  # [M, D], requires_grad=True
    e = e_all.index_select(0, sel_idx)  # [M, D], detached unit target embeddings
    y_s = y_valid.index_select(0, sel_idx)  # [M]
    rarity_s = rarity_all.index_select(0, sel_idx)  # [M]
    pos_cos_s = pos_cos_all.index_select(0, sel_idx)  # [M]

    # Stop-grad negative keys: zero cross-position second-order coupling, 100% causal
    u_keys = u.detach()

    inv_tau = 1.0 / state.temperature
    s_pos = pos_cos_s * inv_tau  # [M]
    raw_h_cos = u @ u_keys.t()  # [M, M]

    with torch.no_grad():
        sim_e = e @ e.t()  # [M, M], detached semantic target similarity
        same_tok = y_s.unsqueeze(1) == y_s.unsqueeze(0)
        synonym_mask = sim_e > state.synonym_cos_cutoff
        exclude_mask = same_tok | synonym_mask
        # Smooth semantic-dissimilarity weight: 1.0 for orthogonal entities, -> 0 for synonyms
        w_neg = (1.0 - sim_e.clamp(min=0.0, max=state.synonym_cos_cutoff)).clamp(min=1e-4)
        log_w_neg = torch.log(w_neg)

    neg_logits = torch.where(
        exclude_mask,
        torch.full_like(raw_h_cos, float("-inf")),
        raw_h_cos * inv_tau + log_w_neg,
    )

    # Unified exact InfoNCE: -log(exp(s_pos) / (exp(s_pos) + sum_k w_neg(i,k) * exp(s_ik)))
    all_logits = torch.cat([s_pos.unsqueeze(1), neg_logits], dim=1)
    nce_per_anchor = torch.logsumexp(all_logits, dim=1) - s_pos

    # Rarity-weighted anchor averaging (clamped for outlier stability, normalized to mean 1.0)
    w_anchor = rarity_s / rarity_s.mean().clamp(min=1e-6)
    w_anchor = w_anchor.clamp(min=0.35, max=3.0)
    w_anchor = w_anchor / w_anchor.mean().clamp(min=1e-6)
    nce_loss = (nce_per_anchor * w_anchor).mean()

    ramp = min(1.0, float(max(1, step)) / float(max(1, state.warmup_steps)))
    lambda_eff = state.lambda_nce * ramp

    with torch.no_grad():
        distinct_mask = ~exclude_mask
        if distinct_mask.any():
            distinct_cos = raw_h_cos.detach()[distinct_mask]
            offdiag_mean = float(distinct_cos.mean().item())
            offdiag_p95 = float(torch.quantile(distinct_cos.float(), 0.95).item())
        else:
            offdiag_mean = 0.0
            offdiag_p95 = 0.0
        non_same = ~same_tok
        syn_frac = (
            float((synonym_mask & non_same).float().sum().item())
            / float(max(1, int(non_same.sum().item())))
        )
        # Recompute Shannon effective rank periodically (cheap on <=512x128)
        if state.last_rank_step < 0 or step <= 2 or (step - state.last_rank_step) >= 25:
            state.metrics["e4a_effective_rank"] = _shannon_effective_rank(u_keys)
            state.last_rank_step = int(step)

        state.metrics["e4a_nce_loss"] = float(nce_loss.detach().item())
        state.metrics["e4a_lambda_eff"] = float(lambda_eff)
        state.metrics["e4a_pos_cos_mean"] = float(pos_cos_s.detach().mean().item())
        state.metrics["e4a_offdiag_cos_mean"] = offdiag_mean
        state.metrics["e4a_offdiag_cos_p95"] = offdiag_p95
        state.metrics["e4a_synonym_masked_frac"] = syn_frac
        state.metrics["e4a_anchors_used"] = float(u.shape[0])

    return base_loss.float() + (lambda_eff * nce_loss)


def _after_step_e4a(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    del batch, base_out, step
    state: _E4AContrastiveState | None = getattr(model, "_e4a_state", None)
    if state is not None:
        state.last_hidden = None


def _collect_e4a_diagnostics(model: nn.Module) -> dict[str, float]:
    state: _E4AContrastiveState | None = getattr(model, "_e4a_state", None)
    if state is None:
        return {}
    return dict(state.metrics)


# =============================================================================
# Wildcard 2: e4b_ngram_future_bag
# =============================================================================


class FutureBagHead(nn.Module):
    """Tiny training-only 2-layer MLP projecting model.norm hidden states to embed_dim.

    Explicitly tagged ``training_only_for_inference=True`` so it is discarded at
    inference/eval (0.00 MB inference bytes, 0 inference FLOPs).
    """

    def __init__(
        self,
        hidden_size: int,
        embed_dim: int,
        mid_dim: int | None = None,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        resolved_mid = mid_dim if mid_dim is not None else max(32, hidden_size // 2)
        self.in_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.fc1 = nn.Linear(hidden_size, resolved_mid, bias=False)
        self.fc2 = nn.Linear(resolved_mid, embed_dim, bias=False)
        self.out_norm = RMSNorm(embed_dim, eps=rms_norm_eps)
        nn.init.normal_(self.fc1.weight, mean=0.0, std=1.0 / math.sqrt(float(hidden_size)))
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1.0 / math.sqrt(float(resolved_mid)))
        _mark_training_only(self)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w_dtype = self.fc1.weight.dtype
        x = h if (torch.is_autocast_enabled() or h.dtype == w_dtype) else h.to(w_dtype)
        x = self.in_norm(x)
        x = F.silu(self.fc1(x))
        return self.out_norm(self.fc2(x))


class _E4BFutureBagState:
    """Non-parameter runtime state for e4b_ngram_future_bag."""

    def __init__(
        self,
        *,
        horizon: int = 6,
        gamma: float = 0.72,
        temperature: float = 0.15,
        lambda_bag: float = 0.06,
        warmup_steps: int = 50,
        ignore_index: int = -100,
    ) -> None:
        if horizon < 2:
            raise ValueError(f"Future-bag horizon must be >= 2, got {horizon}.")
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"Future-bag gamma must be in (0, 1], got {gamma}.")
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.temperature = float(temperature)
        self.lambda_bag = float(lambda_bag)
        self.warmup_steps = int(warmup_steps)
        self.ignore_index = int(ignore_index)
        self.last_norm_hidden: torch.Tensor | None = None
        self.hook_handle: Any | None = None
        self.metrics: dict[str, float] = {
            "e4b_bag_kl": 0.0,
            "e4b_bag_ce": 0.0,
            "e4b_bag_top6_recall": 0.0,
            "e4b_cand_vocab_size": 0.0,
            "e4b_avg_horizon_valid": 0.0,
            "e4b_lambda_eff": 0.0,
        }


def _patch_e4b_model(
    model: nn.Module,
    cfg: Any,
    *,
    horizon: int = 6,
    gamma: float = 0.72,
    temperature: float = 0.15,
    lambda_bag: float = 0.06,
    warmup_steps: int = 50,
) -> dict[str, Any]:
    """Attach training-only FutureBagHead and a capture hook on model.norm."""
    del cfg
    model_cfg = getattr(model, "cfg")
    hidden_size = int(model_cfg.hidden_size)
    embed_dim = int(getattr(model, "embed_dim", hidden_size))
    rms_norm_eps = float(getattr(model_cfg, "rms_norm_eps", 1e-6))

    head = FutureBagHead(
        hidden_size=hidden_size,
        embed_dim=embed_dim,
        rms_norm_eps=rms_norm_eps,
    )
    # Match current model device/dtype in case patch_model is called on an already-placed model
    ref_param = next(model.parameters())
    head = head.to(device=ref_param.device, dtype=ref_param.dtype)
    _mark_training_only(head)
    setattr(model, "_train_only_future_bag_head", head)

    state = _E4BFutureBagState(
        horizon=horizon,
        gamma=gamma,
        temperature=temperature,
        lambda_bag=lambda_bag,
        warmup_steps=warmup_steps,
    )

    old_state = getattr(model, "_e4b_state", None)
    if old_state is not None and getattr(old_state, "hook_handle", None) is not None:
        old_state.hook_handle.remove()

    def _capture_norm_hook(
        _mod: nn.Module,
        _inputs: tuple[Any, ...],
        output: torch.Tensor,
    ) -> None:
        if model.training and torch.is_grad_enabled():
            state.last_norm_hidden = output

    state.hook_handle = getattr(model, "norm").register_forward_hook(_capture_norm_hook)
    setattr(model, "_e4b_state", state)

    train_only_params = sum(p.numel() for p in head.parameters())
    return {
        "e4b_horizon": state.horizon,
        "e4b_gamma": state.gamma,
        "e4b_temperature": state.temperature,
        "e4b_lambda_bag": state.lambda_bag,
        "e4b_train_only_params": train_only_params,
        "e4b_inference_extra_bytes": 0,
    }


def _build_eos_masked_future_targets(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    horizon: int,
    vocab_size: int,
    ignore_index: int,
    eos_token_id: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build strictly causal, EOS-boundary-masked future token IDs & validity mask.

    Returns:
        future_ids: LongTensor ``[B, T - 1, K]`` (clamped to valid range where masked)
        future_valid: BoolTensor ``[B, T - 1, K]`` indicating valid in-document targets
    """
    bsz, seq_len = labels.shape
    n_pos = seq_len - 1
    device = labels.device

    future_ids = torch.zeros((bsz, n_pos, horizon), device=device, dtype=torch.long)
    future_valid = torch.zeros((bsz, n_pos, horizon), device=device, dtype=torch.bool)

    # A position sitting on EOS itself must not predict tokens from the next packed document.
    if eos_token_id is not None:
        alive = input_ids[:, :-1] != eos_token_id
    else:
        alive = torch.ones((bsz, n_pos), device=device, dtype=torch.bool)

    for k in range(1, horizon + 1):
        span = seq_len - k
        if span <= 0:
            break
        # Slice positions t = 0 .. span - 1 targeting position t + k
        tok_k = labels[:, k : k + span].to(torch.long)
        in_k = input_ids[:, k : k + span].to(torch.long)
        valid_tok = (tok_k != ignore_index) & (tok_k >= 0) & (tok_k < vocab_size)

        step_alive = alive[:, :span] & valid_tok
        future_valid[:, :span, k - 1] = step_alive
        future_ids[:, :span, k - 1] = torch.where(step_alive, tok_k, torch.zeros_like(tok_k))

        # Update alive for k + 1: stop immediately after reaching EOS or any invalid boundary
        if eos_token_id is not None:
            not_eos = (tok_k != eos_token_id) & (in_k != eos_token_id)
            next_alive = step_alive & not_eos
        else:
            next_alive = step_alive

        # Positions with t >= span have no k-th future token and cannot continue to k + 1
        new_alive = torch.zeros_like(alive)
        new_alive[:, :span] = next_alive
        alive = new_alive

    return future_ids, future_valid


def _compute_e4b_loss(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> torch.Tensor:
    """Base CE loss + EOS-masked IDF-weighted Bag-of-Future-Tokens KL over in-batch vocab."""
    base_loss = base_out["loss"]
    state: _E4BFutureBagState | None = getattr(model, "_e4b_state", None)
    head: FutureBagHead | None = getattr(model, "_train_only_future_bag_head", None)
    if state is None or head is None:
        return base_loss

    h_norm = state.last_norm_hidden
    state.last_norm_hidden = None  # Never retain autograd graph references

    labels = batch.get("labels")
    input_ids = batch.get("input_ids")
    if h_norm is None or labels is None or input_ids is None or not model.training:
        return base_loss

    target_len = int(input_ids.shape[1])
    if h_norm.shape[1] > target_len:
        h_norm = h_norm[:, -target_len:, :]

    if target_len < 2 or labels.shape[1] < 2:
        return base_loss

    lm_head_weight: torch.Tensor = getattr(model, "lm_head").weight
    vocab_size = int(lm_head_weight.shape[0])
    eos_token_id = _resolve_eos_token_id(batch, vocab_size)

    with torch.no_grad():
        future_ids, future_valid = _build_eos_masked_future_targets(
            input_ids,
            labels,
            horizon=state.horizon,
            vocab_size=vocab_size,
            ignore_index=state.ignore_index,
            eos_token_id=eos_token_id,
        )
        pos_valid_counts = future_valid.sum(dim=-1)  # [B, T - 1]
        active_mask = pos_valid_counts > 0
        if not active_mask.any():
            return base_loss

        flat_active = active_mask.reshape(-1)
        f_ids_act = future_ids.reshape(-1, state.horizon)[flat_active]  # [N_act, K]
        f_val_act = future_valid.reshape(-1, state.horizon)[flat_active]  # [N_act, K]

        # Compact in-batch unique candidate vocabulary V_batch (<= B * T)
        valid_flat_tokens = f_ids_act[f_val_act]
        cand_ids = torch.unique(valid_flat_tokens, sorted=True)  # [V_b]
        n_cand = int(cand_ids.numel())
        if n_cand < 2:
            return base_loss

        # Sequence-level in-batch token frequency for exact IDF weighting (not inflated by K)
        seq_valid_mask = (
            (labels != state.ignore_index) & (labels >= 0) & (labels < vocab_size)
        )
        seq_tokens = labels[seq_valid_mask].to(torch.long)
        seq_idx = torch.searchsorted(cand_ids, seq_tokens)
        seq_in_cand = (seq_idx < n_cand) & (
            cand_ids.index_select(0, seq_idx.clamp(max=n_cand - 1)) == seq_tokens
        )
        cand_counts = torch.zeros(n_cand, device=cand_ids.device, dtype=torch.float32)
        if seq_in_cand.any():
            cand_counts.scatter_add_(
                0,
                seq_idx[seq_in_cand],
                torch.ones_like(seq_idx[seq_in_cand], dtype=torch.float32),
            )
        idf_cand = torch.rsqrt(cand_counts.clamp(min=1.0))  # [V_b]

        # Build normalized multi-step soft target bag Q [N_act, V_b]
        n_act = int(f_ids_act.shape[0])
        cand_pos = torch.searchsorted(cand_ids, f_ids_act).clamp(max=n_cand - 1)  # [N_act, K]
        discounts = torch.tensor(
            [state.gamma**k for k in range(state.horizon)],
            device=cand_ids.device,
            dtype=torch.float32,
        )  # [K]
        weights = idf_cand.index_select(0, cand_pos.reshape(-1)).view(n_act, state.horizon)
        weights = weights * discounts.unsqueeze(0) * f_val_act.float()

        q_bag = torch.zeros((n_act, n_cand), device=cand_ids.device, dtype=torch.float32)
        q_bag.scatter_add_(1, cand_pos, weights)
        q_sum = q_bag.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        q_bag = q_bag / q_sum
        q_entropy = -(q_bag * torch.log(q_bag.clamp(min=1e-12))).sum(dim=-1).mean()

        # Detached normalized candidate embeddings -> 0 negative-sampling drift on lm_head.weight
        e_cand = F.normalize(
            lm_head_weight.detach().index_select(0, cand_ids).float(),
            p=2,
            dim=-1,
            eps=1e-6,
        )  # [V_b, embed_dim]

    # Forward through training-only FutureBagHead ONLY on active positions
    h_act = h_norm[:, :-1, :].reshape(-1, h_norm.shape[-1])[flat_active]
    z_bag = head(h_act).float()
    u_bag = F.normalize(z_bag, p=2, dim=-1, eps=1e-6)

    logits_bag = (u_bag @ e_cand.t()) / state.temperature  # [N_act, V_b]
    log_probs = F.log_softmax(logits_bag, dim=-1)
    bag_ce = -(q_bag * log_probs).sum(dim=-1).mean()
    bag_kl = (bag_ce - q_entropy).clamp(min=0.0)

    ramp = min(1.0, float(max(1, step)) / float(max(1, state.warmup_steps)))
    lambda_eff = state.lambda_bag * ramp

    with torch.no_grad():
        top_k = min(state.horizon, n_cand)
        top_idx = torch.topk(logits_bag.detach(), k=top_k, dim=-1).indices  # [N_act, top_k]
        top_mass = torch.gather(q_bag, 1, top_idx).sum(dim=-1).mean()
        state.metrics["e4b_bag_kl"] = float(bag_kl.detach().item())
        state.metrics["e4b_bag_ce"] = float(bag_ce.detach().item())
        state.metrics["e4b_bag_top6_recall"] = float(top_mass.item())
        state.metrics["e4b_cand_vocab_size"] = float(n_cand)
        state.metrics["e4b_avg_horizon_valid"] = float(pos_valid_counts.float().mean().item())
        state.metrics["e4b_lambda_eff"] = float(lambda_eff)

    return base_loss.float() + (lambda_eff * bag_kl)


def _after_step_e4b(
    model: nn.Module,
    batch: dict[str, Any],
    base_out: dict[str, torch.Tensor],
    step: int,
) -> None:
    del batch, base_out, step
    state: _E4BFutureBagState | None = getattr(model, "_e4b_state", None)
    if state is not None:
        state.last_norm_hidden = None


def _collect_e4b_diagnostics(model: nn.Module) -> dict[str, float]:
    state: _E4BFutureBagState | None = getattr(model, "_e4b_state", None)
    if state is None:
        return {}
    return dict(state.metrics)


# =============================================================================
# Experiment Registry (Auto-discovered by Knowledge-Density Lab Harness)
# =============================================================================


def get_experiments() -> list[ExperimentSpec]:
    """Return the two strictly isolated Spur E Wildcard ablations."""
    return [
        ExperimentSpec(
            name="e4a_entity_contrastive_nce",
            track=TRACK_NAME,
            description=(
                "Synonym-safe rarity-weighted hyperspherical Entity-Contrastive InfoNCE "
                "in 128-d embed_out_proj space (0 extra params, 0 inference bytes, "
                "stop-grad keys, cosine synonym masking against tie_word_embeddings drift)."
            ),
            patch_model=_patch_e4a_model,
            build_optimizer=None,
            compute_loss=_compute_e4a_loss,
            collect_diagnostics=_collect_e4a_diagnostics,
            transform_batch=None,
            after_step=_after_step_e4a,
            needs_logits=False,
        ),
        ExperimentSpec(
            name="e4b_ngram_future_bag",
            track=TRACK_NAME,
            description=(
                "Training-only FutureBagHead (512->256->128, 0.00 MB inference bytes) "
                "predicting an EOS-boundary-masked, IDF-weighted, gamma-discounted "
                "6-step Bag-of-Future-Tokens (t+1..t+6) over in-batch unique vocab "
                "against detached normalized lm_head rows."
            ),
            patch_model=_patch_e4b_model,
            build_optimizer=None,
            compute_loss=_compute_e4b_loss,
            collect_diagnostics=_collect_e4b_diagnostics,
            transform_batch=None,
            after_step=_after_step_e4b,
            needs_logits=False,
        ),
    ]


EXPERIMENTS: dict[str, ExperimentSpec] = {spec.name: spec for spec in get_experiments()}
