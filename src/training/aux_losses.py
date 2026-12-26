"""Training-Only Auxiliary Knowledge-Density Objectives (Zero Extra Inference Bytes).

Promoted from `exp/knowledge-density-lab` (`r3_prod_core`: 2.084x TVM, +29.4% counterfactual
entity binding, 0 extra inference bytes, 100% compatible with existing model checkpoints):

1. ``LightweightMTPHead`` + ``compute_mtp_t2_loss`` (`c1_mtp_t2`):
   DeepSeek-V3 style token-wise bilinear gated MTP-2 predictor taking final normalized
   hidden state ``h_t`` and shifted next-token embedding ``e_{t+1}`` to predict ``token_{t+2}``
   via ``chunked_linear_cross_entropy`` (zero ``[B, T, V]`` VRAM spike). Managed outside
   ``DummyQwenHybridModel`` so ``model_state_dict`` stays 100% unchanged for inference/packing.

2. ``compute_entity_contrastive_nce_loss`` (`e4a_entity_contrastive_nce`):
   Zero-parameter, zero-sync Synonym-Safe Entity-Contrastive InfoNCE operating on L2-normalized
   unit directions in ``embed_out_proj`` (or ``norm``) space. Aligns each token's bottleneck
   direction with its detached target embedding while repelling semantically distinct targets
   (excluding same tokens & high-cosine synonym clusters), curing low-bit bottleneck anisotropy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.bitlinear import RMSNorm
from src.model.chunked_ce import chunked_linear_cross_entropy, resolve_chunked_ce_chunk_size


class LightweightMTPHead(nn.Module):
    """Training-only token-wise bilinear gated MTP-2 head (0 extra inference bytes)."""

    training_only_for_inference: bool = True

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


def compute_mtp_t2_loss(
    model: nn.Module,
    mtp_head: LightweightMTPHead,
    norm_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute causal t+2 cross-entropy via ChunkedLinearCE (0 VRAM logits spike, 0 CPU syncs)."""
    target_len = int(input_ids.shape[1])
    if target_len < 3 or int(labels.shape[1]) < 3:
        return norm_hidden.new_zeros((), dtype=torch.float32)

    target_hidden = (
        norm_hidden[:, -target_len:, :] if norm_hidden.shape[1] > target_len else norm_hidden
    )
    h_t = target_hidden[:, :-2, :]
    next_token_ids = input_ids[:, 1:-1]
    e_next = model._embed_ids(next_token_ids)  # type: ignore[operator]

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

    lm_head = getattr(model, "lm_head")
    compute_dtype = (
        torch.get_autocast_dtype(mtp_emb.device.type)
        if torch.is_autocast_enabled()
        else mtp_emb.dtype
    )
    raw_csz = getattr(model, "chunked_ce_chunk_size", 512)
    chunk_size = resolve_chunked_ce_chunk_size(
        raw_csz,
        n_tokens=max(1, int(mtp_emb.shape[0] * mtp_emb.shape[1])),
        vocab_size=max(1, int(lm_head.weight.shape[0])),
        device=mtp_emb.device,
        dtype=compute_dtype,
    )
    return chunked_linear_cross_entropy(
        mtp_emb,
        lm_head.weight,
        mtp_labels,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        bias=lm_head.bias,
    ).float()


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


def compute_entity_contrastive_nce_loss(
    bottleneck_hidden: torch.Tensor,
    labels: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    step: int,
    lambda_nce: float = 0.025,
    temperature: float = 0.20,
    synonym_cos_cutoff: float = 0.85,
    max_anchors: int = 512,
    warmup_steps: int = 50,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Zero-parameter, zero-sync Synonym-Safe Entity-Contrastive InfoNCE loss.

    Returns ``lambda_eff * nce_loss`` (already scaled by ``lambda_nce`` and linear warmup ramp).
    """
    zero_loss = bottleneck_hidden.new_zeros((), dtype=torch.float32)
    if lambda_nce <= 0.0:
        return zero_loss

    target_len = int(labels.shape[1])
    if target_len < 2 or bottleneck_hidden.shape[1] < 2:
        return zero_loss

    captured = (
        bottleneck_hidden[:, -target_len:, :]
        if bottleneck_hidden.shape[1] > target_len
        else bottleneck_hidden
    )
    vocab_size = int(lm_head_weight.shape[0])

    z = captured[:, :-1, :].reshape(-1, captured.shape[-1])
    y = labels[:, 1:].reshape(-1).to(torch.long)

    valid_mask = (y != ignore_index) & (y >= 0) & (y < vocab_size)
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

    sel_idx = _select_contrastive_anchors(rarity_all, pos_cos_all, max_anchors)
    u = u_all.index_select(0, sel_idx)
    e = e_all.index_select(0, sel_idx)
    y_s = y_valid.index_select(0, sel_idx)
    rarity_s = rarity_all.index_select(0, sel_idx)
    pos_cos_s = pos_cos_all.index_select(0, sel_idx)

    u_keys = u.detach()
    inv_tau = 1.0 / float(temperature)
    s_pos = pos_cos_s * inv_tau
    raw_h_cos = u @ u_keys.t()

    with torch.no_grad():
        sim_e = e @ e.t()
        same_tok = y_s.unsqueeze(1) == y_s.unsqueeze(0)
        synonym_mask = sim_e > synonym_cos_cutoff
        exclude_mask = same_tok | synonym_mask
        w_neg = (1.0 - sim_e.clamp(min=0.0, max=synonym_cos_cutoff)).clamp(min=1e-4)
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

    ramp = min(1.0, float(max(1, step)) / float(max(1, warmup_steps)))
    return (float(lambda_nce) * ramp) * nce_loss
