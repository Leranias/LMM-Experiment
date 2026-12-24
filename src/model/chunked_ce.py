"""0-Recompute Chunked Linear + Cross-Entropy Loss for Large-Vocabulary Training.

Eliminates the multi-gigabyte `[B, T, V]` logits VRAM spike (e.g. `V = 151,936`) without
the bandwidth pathology of tiny-chunk Liger kernels (`chunk_size = 32` under factorized
`embed_dim = 768`) and without double-computing `F.linear` via activation checkpointing.

Design:
- Single-pass chunked forward (`chunk_size = 512` by default): computes `F.linear`, exact
  FP32 `log_softmax` NLL, in-place `(softmax - one_hot) / valid_count`, and immediately
  accumulates `grad_h` and `grad_w` (`addmm_`) before freeing each chunk's `[c, V]` buffer.
- Peak transient VRAM is strictly `O(chunk_size * V)` (~749 MiB at `chunk=512, V=151,936`)
  regardless of micro-batch size.
- Zero graph breaks under `torch.compile(..., fullgraph=True)` (no data-dependent `.item()`
  or `.any()` branches inside the chunk loop).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class ChunkedLinearCrossEntropyFn(torch.autograd.Function):
    """Single-pass, zero-recompute chunked Linear + FP32 Cross-Entropy autograd function."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        labels_1d: torch.Tensor,
        bias: torch.Tensor | None,
        chunk_size: int,
        ignore_index: int,
    ) -> torch.Tensor:
        if hidden_2d.ndim != 2:
            raise ValueError(
                f"ChunkedLinearCrossEntropyFn expects 2D hidden_2d [N, D], got {tuple(hidden_2d.shape)}."
            )
        if weight.ndim != 2 or weight.shape[1] != hidden_2d.shape[1]:
            raise ValueError(
                f"Weight shape {tuple(weight.shape)} incompatible with hidden_2d {tuple(hidden_2d.shape)}."
            )
        if labels_1d.ndim != 1 or labels_1d.shape[0] != hidden_2d.shape[0]:
            raise ValueError(
                f"Labels shape {tuple(labels_1d.shape)} incompatible with N={hidden_2d.shape[0]}."
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

        n_tokens = hidden_2d.shape[0]
        vocab_size = weight.shape[0]

        if torch.is_autocast_enabled():
            compute_dtype = torch.get_autocast_dtype(hidden_2d.device.type)
        else:
            compute_dtype = hidden_2d.dtype

        h_comp = hidden_2d.to(compute_dtype)
        w_comp = weight.to(compute_dtype)
        b_comp = bias.to(compute_dtype) if bias is not None else None
        labels_long = labels_1d.to(torch.long)

        valid_mask = labels_long != ignore_index
        valid_count = valid_mask.sum()
        inv_valid = torch.where(
            valid_count > 0,
            1.0 / valid_count.clamp(min=1).to(torch.float32),
            valid_count.new_zeros((), dtype=torch.float32),
        )

        need_h_grad = bool(ctx.needs_input_grad[0])
        need_w_grad = bool(ctx.needs_input_grad[1])
        need_b_grad = bool(bias is not None and ctx.needs_input_grad[3])
        need_any_grad = need_h_grad or need_w_grad or need_b_grad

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
            safe_yc = torch.where(mc, yc, 0)

            logits = F.linear(hc, w_comp, b_comp).float()  # [c, V] in FP32
            log_probs = F.log_softmax(logits, dim=-1)
            nll = -log_probs.gather(dim=-1, index=safe_yc.unsqueeze(-1)).squeeze(-1)
            loss_sum = loss_sum + (nll * mc_f).sum()

            if need_any_grad:
                # Analytical gradient w.r.t. logits: (softmax - one_hot(y)) * mask / valid_count
                probs = log_probs.exp_()
                probs.scatter_add_(
                    dim=-1,
                    index=safe_yc.unsqueeze(-1),
                    src=(-mc_f).unsqueeze(-1),
                )
                probs.mul_((mc_f * inv_valid).unsqueeze(-1))

                if grad_b is not None:
                    grad_b.add_(probs.sum(dim=0))

                dlogits = probs.to(compute_dtype)
                if grad_h is not None:
                    grad_h[start:end] = dlogits @ w_comp
                if grad_w is not None:
                    grad_w.addmm_(dlogits.t(), hc)
                del probs, dlogits

            del logits, log_probs

        ctx.h_dtype = hidden_2d.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(grad_h, grad_w, grad_b)
        return loss_sum * inv_valid

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, torch.Tensor | None, None, None]:
        grad_h, grad_w, grad_b = ctx.saved_tensors
        out_h: torch.Tensor | None = None
        out_w: torch.Tensor | None = None
        out_b: torch.Tensor | None = None

        if grad_h is not None:
            out_h = (grad_h * grad_output.to(grad_h.dtype)).to(ctx.h_dtype)
        if grad_w is not None:
            out_w = (grad_w * grad_output.to(grad_w.dtype)).to(ctx.w_dtype)
        if grad_b is not None:
            out_b = (grad_b * grad_output.to(grad_b.dtype)).to(ctx.b_dtype)

        return out_h, out_w, None, out_b, None, None


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 512,
    ignore_index: int = -100,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact FP32 Cross-Entropy loss over `hidden_states @ weight.T + bias` in chunks.

    Accepts either 3D `[B, T, D]` (with `[B, T]` labels) or 2D `[N, D]` (with `[N]` labels).
    """
    if hidden_states.ndim < 2:
        raise ValueError(
            f"chunked_linear_cross_entropy expects hidden_states with ndim >= 2, got {tuple(hidden_states.shape)}."
        )
    hidden_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    labels_1d = labels.reshape(-1)
    return ChunkedLinearCrossEntropyFn.apply(
        hidden_2d,
        weight,
        labels_1d,
        bias,
        int(chunk_size),
        int(ignore_index),
    )
