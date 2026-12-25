"""0-Recompute Chunked Linear + Cross-Entropy Loss for Large-Vocabulary Training.

Eliminates the multi-gigabyte `[B, T, V]` logits VRAM spike (e.g. `V = 151,936`) without
the bandwidth pathology of tiny-chunk Liger kernels (`chunk_size = 32` under factorized
`embed_dim = 768`) and without double-computing `F.linear` via activation checkpointing.

Design:
- Single-pass chunked forward+backward (`chunk_size = 512` by default, or `"auto"` /
  `1024` / `2048` / `4096`):
  - **Fused Native CUDA BF16 Fast Path** (Windows & Linux CUDA): computes BF16 logits into
    a single reusable `[min(chunk_size, N), V]` BF16 buffer (ZERO `[c, V]` FP32 allocation,
    ZERO tail-chunk allocator fragmentation), launches a single 128-bit vectorized (`uint4`)
    online-LSE CUDA kernel producing exact FP32 per-row NLL and overwriting `logits` IN-PLACE
    with BF16 `dlogits = (softmax - one_hot) * inv_valid` (or `0` for ignored rows), then
    accumulates `grad_h` (`torch.mm(..., out=...)`) and `grad_w` (`torch.mm(..., out=...)` on
    chunk 0, `addmm_` thereafter). Peak transient VRAM is strictly `2 * chunk_size * V` bytes
    (5x smaller than eager FP32: 148 MiB @ csz=512, 593 MiB @ csz=2048, 1.16 GiB @ csz=4096).
  - **Graceful PyTorch Fallback** (CPU, FP32/FP16, or `torch.compiler.is_compiling()`): exact
    FP32 `log_softmax` NLL + analytical gradient with zero Dynamo graph breaks under
    `torch.compile(..., fullgraph=True)`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .cuda_kernels import cuda_kernels_available
from .triton_kernels import TRITON_AVAILABLE, fused_ce_chunk_fwd_bwd

_AUTO_CHUNK_BUCKETS: tuple[int, ...] = (4096, 2048, 1024, 512, 256, 128, 64, 32, 16)
_GPU_TOTAL_MEM_CACHE: dict[int, int] = {}


def _has_fused_ce_backend() -> bool:
    return bool(cuda_kernels_available() or TRITON_AVAILABLE)


def _get_gpu_total_memory_bytes(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _GPU_TOTAL_MEM_CACHE.get(idx)
    if cached is not None:
        return cached
    total = int(torch.cuda.get_device_properties(idx).total_memory)
    _GPU_TOTAL_MEM_CACHE[idx] = total
    return total


def resolve_chunked_ce_chunk_size(
    chunk_size: int | str,
    *,
    n_tokens: int,
    vocab_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    fused_inplace: bool | None = None,
    total_memory_bytes: int | None = None,
    available_memory_bytes: int | None = None,
) -> int:
    """Resolve explicit integer `chunk_size` or `"auto"` into a concrete VRAM-safe chunk size.

    For `"auto"`:
    - Uses GPU total memory tier + live available VRAM (including PyTorch caching allocator free
      blocks) to target a clean power-of-2 chunk size capped at `n_tokens`:
        - >= 40 GB GPUs (A100-40/80GB, H100, Blackwell-96GB): up to `4096` (budget <= 1.5 GiB)
        - 20–39 GB GPUs (L4-24GB, RTX 3090/4090, RTX 5090-32GB): up to `2048` (budget <= 1.0 GiB)
        - 10–19 GB GPUs (RTX 3060-12GB, T4-16GB): up to `1024` (budget <= 0.5 GiB)
        - < 10 GB GPUs: up to `512` (budget <= 0.25 GiB)
    - Automatically accounts for `2 B/logit` (fused in-place BF16 CUDA) vs `10 B/logit`
      (PyTorch FP32 fallback) and never exceeds 35% of available VRAM.
    """
    if isinstance(chunk_size, bool):
        raise ValueError(f"chunk_size must be a positive int or 'auto', got bool {chunk_size!r}.")
    if isinstance(chunk_size, int):
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        return int(chunk_size)
    if isinstance(chunk_size, str):
        if chunk_size.strip().lower() != "auto":
            raise ValueError(
                f"chunk_size must be a positive int or 'auto', got {chunk_size!r}."
            )
    else:
        raise ValueError(f"chunk_size must be a positive int or 'auto', got {chunk_size!r}.")

    if n_tokens <= 0:
        return 1
    if vocab_size <= 0:
        return min(512, n_tokens)

    is_cuda_target = (device.type == "cuda" and torch.cuda.is_available()) or (
        total_memory_bytes is not None
    )
    if not is_cuda_target:
        return min(512, n_tokens)

    compiling = torch.compiler.is_compiling()
    if fused_inplace is not None:
        is_fused = bool(fused_inplace)
    else:
        is_fused = (
            device.type == "cuda"
            and dtype == torch.bfloat16
            and not compiling
            and _has_fused_ce_backend()
        )
    bytes_per_logit = 2 if is_fused else 10

    if total_memory_bytes is not None:
        total_bytes = max(0, int(total_memory_bytes))
    elif compiling:
        # Avoid non-traceable CUDA driver property calls during TorchDynamo tracing
        total_bytes = _GPU_TOTAL_MEM_CACHE.get(
            device.index if device.index is not None else 0,
            12 * (1024**3),
        )
    else:
        total_bytes = _get_gpu_total_memory_bytes(device)

    total_gib = total_bytes / float(1024**3)
    if total_gib >= 38.0:
        tier_cap = 4096
        budget_bytes = int(1.5 * (1024**3))
    elif total_gib >= 20.0:
        tier_cap = 2048
        budget_bytes = int(1.0 * (1024**3))
    elif total_gib >= 10.0:
        tier_cap = 1024
        budget_bytes = int(0.5 * (1024**3))
    else:
        tier_cap = 512
        budget_bytes = int(0.25 * (1024**3))

    if available_memory_bytes is not None:
        avail_bytes = max(0, int(available_memory_bytes))
        budget_bytes = min(budget_bytes, int(avail_bytes * 0.35))
    elif (
        device.type == "cuda"
        and torch.cuda.is_available()
        and not compiling
        and total_memory_bytes is None
    ):
        # Pure O(1) CPU-side allocator readout (avoids cuMemGetInfo driver/WDDM stalls)
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        usable_total = int(total_bytes * 0.90)
        allocated = int(torch.cuda.memory_allocated(dev_idx))
        avail_bytes = max(0, usable_total - allocated)
        budget_bytes = min(budget_bytes, int(avail_bytes * 0.35))

    max_by_mem = budget_bytes // max(1, int(vocab_size) * bytes_per_logit)
    target = min(tier_cap, max_by_mem)

    chosen = 16
    for bucket in _AUTO_CHUNK_BUCKETS:
        if bucket <= target:
            chosen = bucket
            break
    return min(chosen, int(n_tokens))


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

        need_h_grad = bool(ctx.needs_input_grad[0])
        need_w_grad = bool(ctx.needs_input_grad[1])
        need_b_grad = bool(bias is not None and ctx.needs_input_grad[3])
        need_any_grad = need_h_grad or need_w_grad or need_b_grad

        ctx.h_dtype = hidden_2d.dtype
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype if bias is not None else None

        if n_tokens == 0:
            grad_h = (
                torch.zeros(
                    (0, hidden_2d.shape[1]), device=hidden_2d.device, dtype=compute_dtype
                )
                if need_h_grad
                else None
            )
            grad_w = (
                torch.zeros(
                    (vocab_size, hidden_2d.shape[1]), device=weight.device, dtype=compute_dtype
                )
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
        valid_count = valid_mask.sum()
        inv_valid = torch.where(
            valid_count > 0,
            1.0 / valid_count.clamp(min=1).to(torch.float32),
            valid_count.new_zeros((), dtype=torch.float32),
        )

        # Fast path: 1-pass vectorized native CUDA (or Triton) online-LSE CE directly on BF16 logits
        if (
            h_comp.is_cuda
            and compute_dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
            and _has_fused_ce_backend()
        ):
            h_comp = h_comp.contiguous()
            w_comp = w_comp.contiguous()
            w_comp_t = w_comp.t()
            labels_long_c = labels_long.contiguous()
            inv_valid_c = inv_valid.contiguous()

            row_losses = torch.empty((n_tokens,), device=h_comp.device, dtype=torch.float32)
            grad_h = torch.empty_like(h_comp) if need_h_grad else None
            grad_w = torch.empty_like(w_comp) if need_w_grad else None
            grad_b = (
                torch.zeros((vocab_size,), device=weight.device, dtype=torch.float32)
                if need_b_grad
                else None
            )

            buf_rows = min(chunk_size, n_tokens)
            logits_buf = torch.empty(
                (buf_rows, vocab_size),
                device=h_comp.device,
                dtype=compute_dtype,
            )

            for start in range(0, n_tokens, chunk_size):
                end = min(start + chunk_size, n_tokens)
                c = end - start
                hc = h_comp[start:end]
                yc = labels_long_c[start:end]
                logits = logits_buf[:c]

                if b_comp is not None:
                    torch.addmm(b_comp, hc, w_comp_t, out=logits)
                else:
                    torch.mm(hc, w_comp_t, out=logits)

                ok = fused_ce_chunk_fwd_bwd(
                    logits,
                    yc,
                    row_losses[start:end],
                    inv_valid_c,
                    ignore_index=ignore_index,
                    need_grad=need_any_grad,
                )
                if not ok:
                    raise RuntimeError("Fused CUDA/Triton CE kernel failed unexpectedly.")

                if need_any_grad:
                    # `logits` now contains BF16 dlogits in-place: (softmax - one_hot) * inv_valid
                    if grad_b is not None:
                        grad_b.add_(logits.sum(dim=0, dtype=torch.float32))
                    if grad_h is not None:
                        torch.mm(logits, w_comp, out=grad_h[start:end])
                    if grad_w is not None:
                        if start == 0:
                            torch.mm(logits.t(), hc, out=grad_w)
                        else:
                            grad_w.addmm_(logits.t(), hc)

            del logits_buf
            ctx.save_for_backward(grad_h, grad_w, grad_b)
            return row_losses.sum() * inv_valid_c

        # Exact PyTorch fallback (CPU, FP32/FP16, or torch.compile / Dynamo tracing)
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
    chunk_size: int | str = 512,
    ignore_index: int = -100,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact FP32 Cross-Entropy loss over `hidden_states @ weight.T + bias` in chunks.

    Accepts either 3D `[B, T, D]` (with `[B, T]` labels) or 2D `[N, D]` (with `[N]` labels),
    and `chunk_size` as either a positive integer or `"auto"`.
    """
    if hidden_states.ndim < 2:
        raise ValueError(
            f"chunked_linear_cross_entropy expects hidden_states with ndim >= 2, got {tuple(hidden_states.shape)}."
        )
    hidden_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    labels_1d = labels.reshape(-1)
    if isinstance(chunk_size, int) and not isinstance(chunk_size, bool):
        resolved_chunk_size = int(chunk_size)
        if resolved_chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    else:
        if torch.is_autocast_enabled():
            compute_dtype = torch.get_autocast_dtype(hidden_2d.device.type)
        else:
            compute_dtype = hidden_2d.dtype
        resolved_chunk_size = resolve_chunked_ce_chunk_size(
            chunk_size,
            n_tokens=int(hidden_2d.shape[0]),
            vocab_size=int(weight.shape[0]),
            device=hidden_2d.device,
            dtype=compute_dtype,
        )
    return ChunkedLinearCrossEntropyFn.apply(
        hidden_2d,
        weight,
        labels_1d,
        bias,
        resolved_chunk_size,
        int(ignore_index),
    )
