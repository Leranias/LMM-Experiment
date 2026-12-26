"""BitLinear layer (1.58-Bit BitNet b1.58 and 1-Bit) with Straight-Through Estimator (STE).

Design invariants:
- Master weights stay in configured master_dtype (FP32 or BF16+SR) so small STE updates
  are never rounded away during training.
- Forward pass quantizes weights to ternary {-1, 0, +1} (1.58bit) or binary {-1, +1} (1bit)
  with absmean scaling, and activations to 8-bit per-token absmax after RMSNorm.
- Backward pass routes gradients straight through to master weights via STE.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cuda_kernels import (
    cuda_rmsnorm_bwd_scaled_bf16,
    cuda_rmsnorm_fp8_rstd_bf16,
    cuda_sm80_int8_gemm_epilogue_bf16,
    cuda_swiglu_rmsnorm_fp8_rstd_bf16,
    cuda_transpose_1byte_2d,
    cuda_transpose_i8_2d_inplace,
    sm80_int8_gemm_available,
)
from .triton_kernels import (
    fp8_quantize_and_transpose,
    fp8_quantize_per_tensor,
    fp8_ternary_linear_bwd_dx,
    fp8_ternary_linear_bwd_dw,
    fp8_ternary_linear_fwd_with_cache,
    fused_dequant_act_int8,
    fused_int32_dequant_epilogue,
    fused_quant_act_int8,
    fused_quant_act_int8_and_dequant,
    fused_quant_ternary_cached_inplace,
    fused_quant_ternary_int8,
    fused_rmsnorm_quant_int8,
    fused_rmsnorm_quant_int8_rstd,
    fused_swiglu_rmsnorm_bwd_scaled,
    fused_swiglu_rmsnorm_quant_int8_rstd,
    supports_fp8_matmul,
)

_SCALAR_ONE_FP32_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_one_fp32(device: torch.device) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return torch.ones((), device=device, dtype=torch.float32)
    t = _SCALAR_ONE_FP32_CACHE.get(device)
    if t is None:
        t = torch.ones((), device=device, dtype=torch.float32)
        _SCALAR_ONE_FP32_CACHE[device] = t
    return t


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization via native PyTorch F.rms_norm (FP32 internal acc)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        if x.is_cuda and torch.is_autocast_enabled():
            ac_dtype = torch.get_autocast_dtype(x.device.type)
            if x.dtype == ac_dtype and ac_dtype in (torch.bfloat16, torch.float16):
                # CUDA F.rms_norm already accumulates variance/rstd in FP32 internally.
                # Bypassing autocast's FP32 promotion avoids redundant BF16<->FP32 full-tensor
                # copies while preserving 0.0 bit-exact output & gradient parity.
                with torch.amp.autocast(device_type=x.device.type, enabled=False):
                    return F.rms_norm(x, (x.shape[-1],), w, self.eps)
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)


def should_use_int8_mm(in_features: int, out_features: int) -> bool:
    """Return True when INT8 Tensor Core forward (torch._int_mm) beats BF16 without int32 epilogue wall."""
    return (
        in_features >= 512
        and in_features >= (out_features // 2)
        and (in_features % 8 == 0)
        and (out_features % 8 == 0)
    )


def should_use_fused_int8_gemm(in_features: int, out_features: int) -> bool:
    """Return True when sm_80+ fused-epilogue INT8 Tensor Core GEMM beats BF16 (0 INT32 HBM)."""
    return (
        in_features >= 256
        and out_features >= 128
        and (in_features % 32 == 0)
        and (out_features % 8 == 0)
    )


class Int8TernaryLinearFn(torch.autograd.Function):
    """Exact-STE INT8 Tensor Core forward (torch._int_mm) + BF16/compute-dtype STE backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        eps: float = 1e-5,
        is_binary: bool = False,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )

        x_2d = x.reshape(-1, orig_shape[-1])
        x_fp32 = x_2d.float()
        sx = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
        x_i8 = torch.clamp(torch.round(x_fp32 * (127.0 / sx)), -128.0, 127.0).to(torch.int8)

        w_fp32 = weight.float()
        sw = w_fp32.abs().mean().clamp(min=eps)
        if is_binary:
            w_i8 = torch.where(
                w_fp32 >= 0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32)
            ).to(torch.int8)
        else:
            w_i8 = torch.clamp(torch.round(w_fp32 / sw), -1.0, 1.0).to(torch.int8)

        use_int_mm = (
            x_i8.is_cuda
            and x_i8.shape[0] > 16
            and (x_i8.shape[1] % 8 == 0)
            and (w_i8.shape[0] % 8 == 0)
        )
        if use_int_mm:
            y_i32 = torch._int_mm(x_i8, w_i8.t())
            y_fp32 = y_i32.float() * (sx * (sw / 127.0))
            if bias is not None:
                y_fp32 = y_fp32 + bias.float()
            y_2d = y_fp32.to(out_dtype)
        else:
            x_q = x_i8.to(out_dtype) * (sx * (1.0 / 127.0)).to(out_dtype)
            w_q = w_i8.to(out_dtype) * sw.to(out_dtype)
            b_q = bias.to(out_dtype) if bias is not None else None
            y_2d = F.linear(x_q, w_q, b_q)

        ctx.save_for_backward(x_i8, sx, w_i8, sw)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.compute_dtype = out_dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y_2d.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        x_i8, sx, w_i8, sw = ctx.saved_tensors
        compute_dtype = ctx.compute_dtype
        dy = grad_out.reshape(-1, grad_out.shape[-1]).to(compute_dtype)

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ w_i8.to(compute_dtype)) * sw.to(compute_dtype)
            grad_x = dx.to(ctx.x_dtype).view(ctx.orig_shape)

        grad_w: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            x_q = x_i8.to(compute_dtype) * (sx * (1.0 / 127.0)).to(compute_dtype)
            dw = dy.t() @ x_q
            grad_w = dw.to(ctx.w_dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = dy.float().sum(dim=0).to(ctx.bias_dtype)

        return grad_x, grad_w, grad_b, None, None


def prequantize_shared_act(
    x: torch.Tensor,
    eps: float = 1e-5,
    use_triton: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a shared normalized input tensor ONCE into `(x_i8, sx)` for sibling projections."""
    with torch.no_grad():
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )
        x_2d = x.reshape(-1, x.shape[-1])
        x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)
        return fused_quant_act_int8(x_c, eps=eps, use_triton=use_triton)


def prequantize_shared_fp8(
    x: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Quantize a shared normalized input ONCE into `(x_fp8, scale_x)` for sibling FP8 projections.

    Returns `None` when FP8 Tensor Cores are unsupported or `M`/`K` are not mult-16 (e.g. `M=1`
    decoding), allowing sibling projections to fall back cleanly.
    """
    if not x.is_cuda or not supports_fp8_matmul(x.device):
        return None
    k = x.shape[-1]
    m = x.numel() // k if k > 0 else 0
    if m < 16 or (m % 16 != 0) or (k % 16 != 0):
        return None
    with torch.no_grad():
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )
        x_2d = x.reshape(-1, k)
        x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)
        return fp8_quantize_per_tensor(x_c, torch.float8_e4m3fn, eps=max(eps, 1e-12))


class FastTernaryLinearFn(torch.autograd.Function):
    """Zero-FP32-copy BF16/INT8/FP8 ternary linear with fused STE, compile-safe pre-scaled
    weight caching, shared pre-quantized inputs, and 1-byte int8 saved activations.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        eps: float = 1e-5,
        is_binary: bool = False,
        use_int8_fwd: bool = False,
        use_fp8_fwd: bool = False,
        use_triton: bool = False,
        cached_w_i8: torch.Tensor | None = None,
        cached_sw: torch.Tensor | None = None,
        cached_w_scaled: torch.Tensor | None = None,
        prequant_x_i8: torch.Tensor | None = None,
        prequant_sx: torch.Tensor | None = None,
        use_fused_int8_fwd: bool = False,
        use_int8_bwd_dx: bool = False,
        cached_w_i8_t: torch.Tensor | None = None,
        use_fp8_bwd: bool = False,
        fp8_grad_dtype: str = "e5m2",
        cached_w_fp8: torch.Tensor | None = None,
        cached_w_fp8_t: torch.Tensor | None = None,
        prequant_x_fp8: torch.Tensor | None = None,
        prequant_sx_fp8: torch.Tensor | None = None,
        fp8_fast_accum: bool = False,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )
        has_prequant = prequant_x_i8 is not None and prequant_sx is not None
        if has_prequant:
            assert prequant_x_i8 is not None and prequant_sx is not None
            x_c: torch.Tensor | None = None
            m, k = prequant_x_i8.shape
        else:
            x_2d = x.reshape(-1, orig_shape[-1])
            x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)
            m, k = x_c.shape

        n = weight.shape[0]
        has_w_scaled = cached_w_scaled is not None and cached_w_scaled.dtype == out_dtype

        run_fp8 = (
            use_fp8_fwd
            and x.is_cuda
            and m >= 16
            and (m % 16 == 0)
            and (k % 16 == 0)
            and (n % 16 == 0)
            and supports_fp8_matmul(x.device)
        )
        run_fp8_bwd = run_fp8 and use_fp8_bwd
        sm80_ok = (
            (use_fused_int8_fwd or use_int8_bwd_dx)
            and x.is_cuda
            and out_dtype == torch.bfloat16
            and m > 16
            and sm80_int8_gemm_available(x.device)
        )
        run_fused_int8 = (
            (not run_fp8)
            and use_fused_int8_fwd
            and sm80_ok
            and should_use_fused_int8_gemm(k, n)
        )
        run_int8 = (
            (not run_fp8)
            and (not run_fused_int8)
            and use_int8_fwd
            and x.is_cuda
            and m > 16
            and (k % 8 == 0)
            and (n % 8 == 0)
        )
        run_bwd_dx_int8 = (
            (not run_fp8)
            and use_int8_bwd_dx
            and sm80_ok
            and should_use_fused_int8_gemm(n, k)
        )

        w_i8: torch.Tensor | None = cached_w_i8
        sw: torch.Tensor | None = cached_sw
        x_fp8_saved: torch.Tensor | None = None
        sx_fp8_saved: torch.Tensor | None = None

        if run_fp8:
            if x_c is None:
                x_2d = x.reshape(-1, orig_shape[-1])
                x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)
            if sw is None or (cached_w_fp8 is None and w_i8 is None):
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=eps, is_binary=is_binary, use_triton=use_triton
                )
            y_2d, x_fp8_saved, sx_fp8_saved = fp8_ternary_linear_fwd_with_cache(
                x_c,
                w_i8,
                sw,
                bias,
                eps,
                out_dtype,
                cached_w_fp8=cached_w_fp8,
                prequant_x_fp8=prequant_x_fp8,
                prequant_scale_x=prequant_sx_fp8,
                use_fast_accum=fp8_fast_accum,
            )
            x_i8 = x_fp8_saved
            sx = sx_fp8_saved
        elif run_fused_int8:
            if has_prequant:
                assert prequant_x_i8 is not None and prequant_sx is not None
                x_i8, sx = prequant_x_i8, prequant_sx
            else:
                assert x_c is not None
                x_i8, sx = fused_quant_act_int8(x_c, eps=eps, use_triton=use_triton)
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=eps, is_binary=is_binary, use_triton=use_triton
                )
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_fused = cuda_sm80_int8_gemm_epilogue_bf16(x_i8, w_i8, sx, sw, b_q)
            if y_fused is not None:
                y_2d = y_fused
            else:
                y_i32 = torch._int_mm(x_i8, w_i8.t())
                y_2d = fused_int32_dequant_epilogue(
                    y_i32, sx, sw, bias, out_dtype, use_triton=use_triton
                )
        elif run_int8:
            if has_prequant:
                assert prequant_x_i8 is not None and prequant_sx is not None
                x_i8, sx = prequant_x_i8, prequant_sx
            else:
                assert x_c is not None
                x_i8, sx = fused_quant_act_int8(x_c, eps=eps, use_triton=use_triton)
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=eps, is_binary=is_binary, use_triton=use_triton
                )
            y_i32 = torch._int_mm(x_i8, w_i8.t())
            y_2d = fused_int32_dequant_epilogue(
                y_i32, sx, sw, bias, out_dtype, use_triton=use_triton
            )
        elif has_w_scaled:
            assert cached_w_scaled is not None
            if has_prequant:
                assert prequant_x_i8 is not None and prequant_sx is not None
                x_i8, sx = prequant_x_i8, prequant_sx
                x_q = fused_dequant_act_int8(x_i8, sx, out_dtype, use_triton=use_triton)
            else:
                assert x_c is not None
                x_i8, sx, x_q = fused_quant_act_int8_and_dequant(
                    x_c, eps=eps, use_triton=use_triton
                )
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_2d = F.linear(x_q, cached_w_scaled, b_q)
        else:
            if has_prequant:
                assert prequant_x_i8 is not None and prequant_sx is not None
                x_i8, sx = prequant_x_i8, prequant_sx
            else:
                assert x_c is not None
                x_i8, sx = fused_quant_act_int8(x_c, eps=eps, use_triton=use_triton)
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=eps, is_binary=is_binary, use_triton=use_triton
                )
            scale_x = (sx * (sw * (1.0 / 127.0))).to(out_dtype)
            x_q = x_i8.to(out_dtype) * scale_x
            w_q = w_i8.to(out_dtype)
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_2d = F.linear(x_q, w_q, b_q)

        if run_fp8_bwd:
            assert x_fp8_saved is not None and sx_fp8_saved is not None and sw is not None
            if cached_w_fp8_t is not None:
                w_fp8_t = cached_w_fp8_t
            elif cached_w_fp8 is not None:
                w_fp8_t = cuda_transpose_1byte_2d(cached_w_fp8)
            else:
                assert w_i8 is not None
                w_fp8_t = cuda_transpose_1byte_2d(
                    w_i8.contiguous().to(torch.bfloat16).to(torch.float8_e4m3fn)
                )
            ctx.save_for_backward(x_fp8_saved, sx_fp8_saved, w_fp8_t, sw)
            ctx.use_fp8_bwd = True
            ctx.fp8_saved_act = True
            ctx.fp8_grad_dtype = (
                torch.float8_e4m3fn if fp8_grad_dtype == "e4m3" else torch.float8_e5m2
            )
            ctx.use_int8_bwd_dx = False
            ctx.has_w_scaled = False
        elif run_bwd_dx_int8:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=eps, is_binary=is_binary, use_triton=use_triton
                )
            w_i8_t = cached_w_i8_t if cached_w_i8_t is not None else w_i8.t().contiguous()
            ctx.save_for_backward(x_i8, sx, w_i8_t, sw)
            ctx.use_fp8_bwd = False
            ctx.fp8_saved_act = False
            ctx.use_int8_bwd_dx = True
            ctx.has_w_scaled = False
        elif has_w_scaled:
            assert cached_w_scaled is not None
            ctx.save_for_backward(x_i8, sx, cached_w_scaled)
            ctx.use_fp8_bwd = False
            ctx.fp8_saved_act = run_fp8
            ctx.use_int8_bwd_dx = False
            ctx.has_w_scaled = True
        else:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=eps, is_binary=is_binary, use_triton=use_triton
                )
            ctx.save_for_backward(x_i8, sx, w_i8, sw)
            ctx.use_fp8_bwd = False
            ctx.fp8_saved_act = run_fp8
            ctx.use_int8_bwd_dx = False
            ctx.has_w_scaled = False
        ctx.use_triton = use_triton
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.compute_dtype = out_dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        cdtype = ctx.compute_dtype
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        dy = dy_2d if dy_2d.dtype == cdtype else dy_2d.to(cdtype)

        grad_x: torch.Tensor | None = None
        grad_w: torch.Tensor | None = None

        if ctx.use_fp8_bwd:
            x_fp8, scale_x, w_fp8_t, sw = ctx.saved_tensors
            need_dx = ctx.needs_input_grad[0]
            need_dw = ctx.needs_input_grad[1]
            if need_dx or need_dw:
                if need_dw:
                    dy_fp8, dy_t, scale_dy = fp8_quantize_and_transpose(
                        dy, ctx.fp8_grad_dtype, eps=1e-12
                    )
                else:
                    dy_fp8, scale_dy = fp8_quantize_per_tensor(dy, ctx.fp8_grad_dtype, eps=1e-12)
                    dy_t = None
                if need_dx:
                    dx = fp8_ternary_linear_bwd_dx(dy_fp8, scale_dy, w_fp8_t, sw, cdtype)
                    if dx.dtype != ctx.x_dtype:
                        dx = dx.to(ctx.x_dtype)
                    grad_x = dx.view(ctx.orig_shape)
                if need_dw:
                    dw = fp8_ternary_linear_bwd_dw(
                        dy_fp8,
                        scale_dy,
                        x_fp8,
                        scale_x,
                        cdtype,
                        dy_t_precomputed=dy_t,
                    )
                    grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)
        else:
            if ctx.use_int8_bwd_dx:
                x_i8, sx, w_i8_t, sw = ctx.saved_tensors
                if ctx.needs_input_grad[0]:
                    dy_i8, s_dy = fused_quant_act_int8(dy, eps=1e-12, use_triton=ctx.use_triton)
                    dx_opt = cuda_sm80_int8_gemm_epilogue_bf16(dy_i8, w_i8_t, s_dy, sw, None)
                    if dx_opt is not None:
                        dx = dx_opt
                    else:
                        dx = (dy @ w_i8_t.t().to(cdtype)) * sw.to(cdtype)
                    if dx.dtype != ctx.x_dtype:
                        dx = dx.to(ctx.x_dtype)
                    grad_x = dx.view(ctx.orig_shape)
            elif ctx.has_w_scaled:
                x_i8, sx, w_scaled = ctx.saved_tensors
                if ctx.needs_input_grad[0]:
                    dx = dy @ w_scaled
                    if dx.dtype != ctx.x_dtype:
                        dx = dx.to(ctx.x_dtype)
                    grad_x = dx.view(ctx.orig_shape)
            else:
                x_i8, sx, w_i8, sw = ctx.saved_tensors
                if ctx.needs_input_grad[0]:
                    dx = (dy @ w_i8.to(cdtype)) * sw.to(cdtype)
                    if dx.dtype != ctx.x_dtype:
                        dx = dx.to(ctx.x_dtype)
                    grad_x = dx.view(ctx.orig_shape)

            if ctx.needs_input_grad[1]:
                if ctx.fp8_saved_act:
                    x_q = x_i8.to(cdtype) * sx.to(cdtype)
                else:
                    x_q = fused_dequant_act_int8(x_i8, sx, cdtype, use_triton=ctx.use_triton)
                dw = dy.t() @ x_q
                grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            gb = dy.sum(dim=0, dtype=torch.float32)
            grad_b = gb if gb.dtype == ctx.bias_dtype else gb.to(ctx.bias_dtype)

        return (
            grad_x,
            grad_w,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class FusedRMSNormTernaryLinearFn(torch.autograd.Function):
    """1-pass Fused RMSNorm + INT8 Activation Quantization + Ternary Linear (STE).

    Combines 1-pass RMSNorm+Quant (7 B/elem -> 3 B/elem), pre-scaled BF16 weight caching
    (zero `w_i8 -> bf16` casts in forward & backward), 1-pass INT32/INT8 epilogues, and
    1-pass persistent-CTA vectorized RMSNorm backward.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        norm_eps: float = 1e-5,
        quant_eps: float = 1e-5,
        is_binary: bool = False,
        use_int8_fwd: bool = False,
        use_triton: bool = False,
        cached_w_i8: torch.Tensor | None = None,
        cached_sw: torch.Tensor | None = None,
        cached_w_scaled: torch.Tensor | None = None,
        use_fused_int8_fwd: bool = False,
        use_int8_bwd_dx: bool = False,
        cached_w_i8_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )
        x_2d = x.reshape(-1, orig_shape[-1])
        x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)
        norm_w_c = norm_weight if norm_weight.dtype == out_dtype else norm_weight.to(out_dtype)

        # 1. Single-pass RMSNorm + per-token INT8 activation quant + rstd
        x_i8, sx, rstd = fused_rmsnorm_quant_int8_rstd(
            x_c, norm_w_c, norm_eps=norm_eps, quant_eps=quant_eps, use_triton=use_triton
        )

        m, k = x_i8.shape
        n = weight.shape[0]
        has_w_scaled = cached_w_scaled is not None and cached_w_scaled.dtype == out_dtype
        sm80_ok = (
            (use_fused_int8_fwd or use_int8_bwd_dx)
            and x_i8.is_cuda
            and out_dtype == torch.bfloat16
            and m > 16
            and sm80_int8_gemm_available(x_i8.device)
        )
        run_fused_int8 = (
            use_fused_int8_fwd and sm80_ok and should_use_fused_int8_gemm(k, n)
        )
        run_int8 = (
            (not run_fused_int8)
            and use_int8_fwd
            and x_i8.is_cuda
            and m > 16
            and (k % 8 == 0)
            and (n % 8 == 0)
        )
        run_bwd_dx_int8 = (
            use_int8_bwd_dx and sm80_ok and should_use_fused_int8_gemm(n, k)
        )

        w_i8: torch.Tensor | None = cached_w_i8
        sw: torch.Tensor | None = cached_sw

        if run_fused_int8:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_fused = cuda_sm80_int8_gemm_epilogue_bf16(x_i8, w_i8, sx, sw, b_q)
            if y_fused is not None:
                y_2d = y_fused
            else:
                y_i32 = torch._int_mm(x_i8, w_i8.t())
                y_2d = fused_int32_dequant_epilogue(
                    y_i32, sx, sw, bias, out_dtype, use_triton=use_triton
                )
        elif run_int8:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            y_i32 = torch._int_mm(x_i8, w_i8.t())
            y_2d = fused_int32_dequant_epilogue(
                y_i32, sx, sw, bias, out_dtype, use_triton=use_triton
            )
        elif has_w_scaled:
            assert cached_w_scaled is not None
            x_q = fused_dequant_act_int8(x_i8, sx, out_dtype, use_triton=use_triton)
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_2d = F.linear(x_q, cached_w_scaled, b_q)
        else:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            scale_x = (sx * (sw * (1.0 / 127.0))).to(out_dtype)
            x_q = x_i8.to(out_dtype) * scale_x
            w_q = w_i8.to(out_dtype)
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_2d = F.linear(x_q, w_q, b_q)

        if run_bwd_dx_int8:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            w_i8_t = cached_w_i8_t if cached_w_i8_t is not None else w_i8.t().contiguous()
            ctx.save_for_backward(x_c, norm_w_c, rstd, x_i8, sx, w_i8_t, sw)
            ctx.use_int8_bwd_dx = True
            ctx.has_w_scaled = False
        elif has_w_scaled:
            assert cached_w_scaled is not None
            ctx.save_for_backward(x_c, norm_w_c, rstd, x_i8, sx, cached_w_scaled)
            ctx.use_int8_bwd_dx = False
            ctx.has_w_scaled = True
        else:
            assert w_i8 is not None and sw is not None
            ctx.save_for_backward(x_c, norm_w_c, rstd, x_i8, sx, w_i8, sw)
            ctx.use_int8_bwd_dx = False
            ctx.has_w_scaled = False
        ctx.use_triton = use_triton
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.norm_w_dtype = norm_weight.dtype
        ctx.w_dtype = weight.dtype
        ctx.compute_dtype = out_dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        cdtype = ctx.compute_dtype
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        dy = dy_2d if dy_2d.dtype == cdtype else dy_2d.to(cdtype)

        if ctx.use_int8_bwd_dx:
            x_c, norm_w_c, rstd, x_i8, sx, w_i8_t, sw = ctx.saved_tensors
            w_i8 = None
            w_scaled = None
        elif ctx.has_w_scaled:
            x_c, norm_w_c, rstd, x_i8, sx, w_scaled = ctx.saved_tensors
            w_i8 = None
            w_i8_t = None
            sw = None
        else:
            x_c, norm_w_c, rstd, x_i8, sx, w_i8, sw = ctx.saved_tensors
            w_i8_t = None
            w_scaled = None

        k = x_c.shape[-1]
        need_dx = ctx.needs_input_grad[0]
        need_dnw = ctx.needs_input_grad[1]
        grad_x: torch.Tensor | None = None
        grad_norm_w: torch.Tensor | None = None

        if need_dx or need_dnw:
            already_scaled = False
            if ctx.use_int8_bwd_dx:
                assert w_i8_t is not None and sw is not None
                dy_i8, s_dy = fused_quant_act_int8(dy, eps=1e-12, use_triton=ctx.use_triton)
                dx_opt = cuda_sm80_int8_gemm_epilogue_bf16(dy_i8, w_i8_t, s_dy, sw, None)
                if dx_opt is not None:
                    dx_raw = dx_opt
                    eff_sw = _get_one_fp32(x_c.device)
                    already_scaled = True
                else:
                    dx_raw = dy @ w_i8_t.t().to(cdtype)
                    eff_sw = sw
            elif ctx.has_w_scaled:
                assert w_scaled is not None
                dx_raw = dy @ w_scaled
                eff_sw = _get_one_fp32(x_c.device)
                already_scaled = True
            else:
                assert w_i8 is not None and sw is not None
                dx_raw = dy @ w_i8.to(cdtype)
                eff_sw = sw

            cu_bwd = (
                cuda_rmsnorm_bwd_scaled_bf16(
                    dx_raw,
                    eff_sw,
                    x_c,
                    norm_w_c,
                    rstd,
                    need_dx=need_dx,
                    need_dw=need_dnw,
                    dw_dtype=(
                        ctx.norm_w_dtype
                        if ctx.norm_w_dtype in (torch.bfloat16, torch.float32)
                        else torch.float32
                    ),
                )
                if cdtype == torch.bfloat16
                else None
            )
            if cu_bwd is not None:
                dx_2d, dw_norm = cu_bwd
            else:
                dx_norm = dx_raw if already_scaled else (dx_raw * eff_sw.to(cdtype))
                if x_c.is_cuda:
                    dx_2d, dw_norm = torch.ops.aten._fused_rms_norm_backward(
                        dx_norm, x_c, [k], rstd, norm_w_c, [need_dx, need_dnw]
                    )
                else:
                    gf = dx_norm.float()
                    xf = x_c.float()
                    wf = norm_w_c.float()
                    rf = rstd.float()
                    if need_dx:
                        gw = gf * wf
                        c = (gw * xf).mean(dim=-1, keepdim=True) * (rf * rf)
                        dx_2d = (rf * (gw - c * xf)).to(cdtype)
                    else:
                        dx_2d = None
                    dw_norm = (gf * xf * rf).sum(dim=0) if need_dnw else None

            if need_dx and dx_2d is not None:
                grad_x = (dx_2d if dx_2d.dtype == ctx.x_dtype else dx_2d.to(ctx.x_dtype)).view(
                    ctx.orig_shape
                )
            if need_dnw and dw_norm is not None:
                grad_norm_w = (
                    dw_norm if dw_norm.dtype == ctx.norm_w_dtype else dw_norm.to(ctx.norm_w_dtype)
                )

        grad_w: torch.Tensor | None = None
        if ctx.needs_input_grad[2]:
            x_q = fused_dequant_act_int8(x_i8, sx, cdtype, use_triton=ctx.use_triton)
            dw = dy.t() @ x_q
            grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            gb = dy.sum(dim=0, dtype=torch.float32)
            grad_b = gb if gb.dtype == ctx.bias_dtype else gb.to(ctx.bias_dtype)

        return (
            grad_x,
            grad_norm_w,
            grad_w,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class FusedSwiGLURMSNormTernaryLinearFn(torch.autograd.Function):
    """1-pass Fused SwiGLU + RMSNorm + INT8 Activation Quant + Ternary Linear (STE).

    Never materializes or saves the intermediate `[M, K]` BF16 SwiGLU activation `h` or its
    gradient `dh`, eliminating 45.8 GB/step HBM traffic and ~4.6 GB activation VRAM on 1B MLA,
    while leveraging pre-scaled BF16 weight caching to eliminate `w_i8 -> bf16` casts.
    """

    @staticmethod
    def forward(
        ctx: Any,
        gate: torch.Tensor,
        up: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        norm_eps: float = 1e-5,
        quant_eps: float = 1e-5,
        is_binary: bool = False,
        use_int8_fwd: bool = False,
        use_triton: bool = False,
        cached_w_i8: torch.Tensor | None = None,
        cached_sw: torch.Tensor | None = None,
        cached_w_scaled: torch.Tensor | None = None,
        use_fused_int8_fwd: bool = False,
        use_int8_bwd_dx: bool = False,
        cached_w_i8_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = gate.shape
        out_dtype = (
            torch.get_autocast_dtype(gate.device.type)
            if torch.is_autocast_enabled()
            else gate.dtype
        )
        g_2d = gate.reshape(-1, orig_shape[-1])
        u_2d = up.reshape(-1, orig_shape[-1])
        g_c = g_2d if g_2d.dtype == out_dtype else g_2d.to(out_dtype)
        u_c = u_2d if u_2d.dtype == out_dtype else u_2d.to(out_dtype)
        norm_w_c = norm_weight if norm_weight.dtype == out_dtype else norm_weight.to(out_dtype)

        # 1. Single-pass SwiGLU + RMSNorm + INT8 activation quant + rstd (zero intermediate `h`)
        x_i8, sx, rstd = fused_swiglu_rmsnorm_quant_int8_rstd(
            g_c, u_c, norm_w_c, norm_eps=norm_eps, quant_eps=quant_eps, use_triton=use_triton
        )

        m, k = x_i8.shape
        n = weight.shape[0]
        has_w_scaled = cached_w_scaled is not None and cached_w_scaled.dtype == out_dtype
        sm80_ok = (
            (use_fused_int8_fwd or use_int8_bwd_dx)
            and x_i8.is_cuda
            and out_dtype == torch.bfloat16
            and m > 16
            and sm80_int8_gemm_available(x_i8.device)
        )
        run_fused_int8 = (
            use_fused_int8_fwd and sm80_ok and should_use_fused_int8_gemm(k, n)
        )
        run_int8 = (
            (not run_fused_int8)
            and use_int8_fwd
            and x_i8.is_cuda
            and m > 16
            and (k % 8 == 0)
            and (n % 8 == 0)
        )
        run_bwd_dx_int8 = (
            use_int8_bwd_dx and sm80_ok and should_use_fused_int8_gemm(n, k)
        )

        w_i8: torch.Tensor | None = cached_w_i8
        sw: torch.Tensor | None = cached_sw

        if run_fused_int8:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_fused = cuda_sm80_int8_gemm_epilogue_bf16(x_i8, w_i8, sx, sw, b_q)
            if y_fused is not None:
                y_2d = y_fused
            else:
                y_i32 = torch._int_mm(x_i8, w_i8.t())
                y_2d = fused_int32_dequant_epilogue(
                    y_i32, sx, sw, bias, out_dtype, use_triton=use_triton
                )
        elif run_int8:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            y_i32 = torch._int_mm(x_i8, w_i8.t())
            y_2d = fused_int32_dequant_epilogue(
                y_i32, sx, sw, bias, out_dtype, use_triton=use_triton
            )
        elif has_w_scaled:
            assert cached_w_scaled is not None
            x_q = fused_dequant_act_int8(x_i8, sx, out_dtype, use_triton=use_triton)
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_2d = F.linear(x_q, cached_w_scaled, b_q)
        else:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            scale_x = (sx * (sw * (1.0 / 127.0))).to(out_dtype)
            x_q = x_i8.to(out_dtype) * scale_x
            w_q = w_i8.to(out_dtype)
            b_q = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(out_dtype))
            y_2d = F.linear(x_q, w_q, b_q)

        if run_bwd_dx_int8:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            w_i8_t = cached_w_i8_t if cached_w_i8_t is not None else w_i8.t().contiguous()
            ctx.save_for_backward(g_c, u_c, norm_w_c, rstd, x_i8, sx, w_i8_t, sw)
            ctx.use_int8_bwd_dx = True
            ctx.has_w_scaled = False
        elif has_w_scaled:
            assert cached_w_scaled is not None
            ctx.save_for_backward(g_c, u_c, norm_w_c, rstd, x_i8, sx, cached_w_scaled)
            ctx.use_int8_bwd_dx = False
            ctx.has_w_scaled = True
        else:
            assert w_i8 is not None and sw is not None
            ctx.save_for_backward(g_c, u_c, norm_w_c, rstd, x_i8, sx, w_i8, sw)
            ctx.use_int8_bwd_dx = False
            ctx.has_w_scaled = False
        ctx.orig_shape = orig_shape
        ctx.gate_dtype = gate.dtype
        ctx.up_dtype = up.dtype
        ctx.norm_w_dtype = norm_weight.dtype
        ctx.w_dtype = weight.dtype
        ctx.compute_dtype = out_dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.use_triton = use_triton
        return y_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        cdtype = ctx.compute_dtype
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        dy = dy_2d if dy_2d.dtype == cdtype else dy_2d.to(cdtype)

        if ctx.use_int8_bwd_dx:
            g_c, u_c, norm_w_c, rstd, x_i8, sx, w_i8_t, sw = ctx.saved_tensors
            w_i8 = None
            w_scaled = None
        elif ctx.has_w_scaled:
            g_c, u_c, norm_w_c, rstd, x_i8, sx, w_scaled = ctx.saved_tensors
            w_i8 = None
            w_i8_t = None
            sw = None
        else:
            g_c, u_c, norm_w_c, rstd, x_i8, sx, w_i8, sw = ctx.saved_tensors
            w_i8_t = None
            w_scaled = None

        need_dg = ctx.needs_input_grad[0]
        need_du = ctx.needs_input_grad[1]
        need_dnw = ctx.needs_input_grad[2]

        grad_gate: torch.Tensor | None = None
        grad_up: torch.Tensor | None = None
        grad_norm_w: torch.Tensor | None = None

        if need_dg or need_du or need_dnw:
            if ctx.use_int8_bwd_dx:
                assert w_i8_t is not None and sw is not None
                dy_i8, s_dy = fused_quant_act_int8(dy, eps=1e-12, use_triton=ctx.use_triton)
                dx_opt = cuda_sm80_int8_gemm_epilogue_bf16(dy_i8, w_i8_t, s_dy, sw, None)
                if dx_opt is not None:
                    dx_raw = dx_opt
                    eff_sw = _get_one_fp32(g_c.device)
                else:
                    dx_raw = dy @ w_i8_t.t().to(cdtype)
                    eff_sw = sw
            elif ctx.has_w_scaled:
                assert w_scaled is not None
                dx_raw = dy @ w_scaled
                eff_sw = _get_one_fp32(g_c.device)
            else:
                assert w_i8 is not None and sw is not None
                dx_raw = dy @ w_i8.to(cdtype)
                eff_sw = sw
            dw_target_dtype = (
                ctx.norm_w_dtype
                if ctx.norm_w_dtype in (torch.bfloat16, torch.float32)
                else torch.float32
            )
            dg_2d, du_2d, dw_norm = fused_swiglu_rmsnorm_bwd_scaled(
                dx_raw,
                eff_sw,
                g_c,
                u_c,
                norm_w_c,
                rstd,
                need_dg=need_dg,
                need_du=need_du,
                need_dw=need_dnw,
                dw_dtype=dw_target_dtype,
                use_triton=ctx.use_triton,
            )
            if need_dg and dg_2d is not None:
                grad_gate = (
                    dg_2d if dg_2d.dtype == ctx.gate_dtype else dg_2d.to(ctx.gate_dtype)
                ).view(ctx.orig_shape)
            if need_du and du_2d is not None:
                grad_up = (
                    du_2d if du_2d.dtype == ctx.up_dtype else du_2d.to(ctx.up_dtype)
                ).view(ctx.orig_shape)
            if need_dnw and dw_norm is not None:
                grad_norm_w = (
                    dw_norm if dw_norm.dtype == ctx.norm_w_dtype else dw_norm.to(ctx.norm_w_dtype)
                )

        grad_w: torch.Tensor | None = None
        if ctx.needs_input_grad[3]:
            x_q = fused_dequant_act_int8(x_i8, sx, cdtype, use_triton=ctx.use_triton)
            dw = dy.t() @ x_q
            grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[4]:
            gb = dy.sum(dim=0, dtype=torch.float32)
            grad_b = gb if gb.dtype == ctx.bias_dtype else gb.to(ctx.bias_dtype)

        return (
            grad_gate,
            grad_up,
            grad_norm_w,
            grad_w,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class FusedRMSNormFP8LinearFn(torch.autograd.Function):
    """Fused 100%-exact-dynamic RMSNorm + FP8 E4M3 Activation Quant + Ternary FP8 Linear (Fwd + Bwd).

    Eliminates the separate `amax` reduction pass over normalized activations (`RMSNorm` computes
    exact tensor-wide `amax` in registers), frees temporary BF16 normalized activations immediately,
    uses 1-pass dual-output `fp8_quantize_and_transpose` for `dy`, and dispatches RMSNorm backward
    through the persistent-CTA vectorized CUDA C `lmm::rmsnorm_bwd_scaled_bf16` custom op.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        norm_eps: float = 1e-5,
        quant_eps: float = 1e-5,
        is_binary: bool = False,
        use_triton: bool = False,
        cached_w_i8: torch.Tensor | None = None,
        cached_sw: torch.Tensor | None = None,
        cached_w_scaled: torch.Tensor | None = None,
        cached_w_fp8: torch.Tensor | None = None,
        cached_w_fp8_t: torch.Tensor | None = None,
        use_fp8_bwd: bool = False,
        fp8_grad_dtype: str = "e5m2",
        fp8_fast_accum: bool = False,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )
        x_2d = x.reshape(-1, orig_shape[-1])
        x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)
        norm_w_c = norm_weight if norm_weight.dtype == out_dtype else norm_weight.to(out_dtype)

        x_fp8, scale_x, rstd = cuda_rmsnorm_fp8_rstd_bf16(
            x_c, norm_w_c, norm_eps=norm_eps, quant_eps=max(quant_eps, 1e-12)
        )
        w_i8: torch.Tensor | None = cached_w_i8
        sw: torch.Tensor | None = cached_sw
        if sw is None or (cached_w_fp8 is None and w_i8 is None):
            w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
            w_i8, sw = fused_quant_ternary_int8(
                w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
            )
        y_2d, x_fp8_saved, sx_fp8_saved = fp8_ternary_linear_fwd_with_cache(
            x_c,
            w_i8,
            sw,
            bias,
            quant_eps,
            out_dtype,
            cached_w_fp8=cached_w_fp8,
            prequant_x_fp8=x_fp8,
            prequant_scale_x=scale_x,
            use_fast_accum=fp8_fast_accum,
        )

        n = weight.shape[0]
        has_w_scaled = cached_w_scaled is not None and cached_w_scaled.dtype == out_dtype
        if use_fp8_bwd:
            assert sw is not None
            if cached_w_fp8_t is not None:
                w_fp8_t = cached_w_fp8_t
            elif cached_w_fp8 is not None:
                w_fp8_t = cuda_transpose_1byte_2d(cached_w_fp8)
            else:
                assert w_i8 is not None
                w_fp8_t = cuda_transpose_1byte_2d(
                    w_i8.contiguous().to(torch.bfloat16).to(torch.float8_e4m3fn)
                )
            ctx.save_for_backward(x_c, norm_w_c, rstd, x_fp8_saved, sx_fp8_saved, w_fp8_t, sw)
            ctx.use_fp8_bwd = True
            ctx.has_w_scaled = False
            ctx.fp8_grad_dtype = (
                torch.float8_e4m3fn if fp8_grad_dtype == "e4m3" else torch.float8_e5m2
            )
        elif has_w_scaled:
            assert cached_w_scaled is not None
            ctx.save_for_backward(x_c, norm_w_c, rstd, x_fp8_saved, sx_fp8_saved, cached_w_scaled)
            ctx.use_fp8_bwd = False
            ctx.has_w_scaled = True
        else:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            ctx.save_for_backward(x_c, norm_w_c, rstd, x_fp8_saved, sx_fp8_saved, w_i8, sw)
            ctx.use_fp8_bwd = False
            ctx.has_w_scaled = False
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.norm_w_dtype = norm_weight.dtype
        ctx.w_dtype = weight.dtype
        ctx.compute_dtype = out_dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        cdtype = ctx.compute_dtype
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        dy = dy_2d if dy_2d.dtype == cdtype else dy_2d.to(cdtype)

        need_dx = ctx.needs_input_grad[0]
        need_dnw = ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]
        grad_x: torch.Tensor | None = None
        grad_norm_w: torch.Tensor | None = None
        grad_w: torch.Tensor | None = None

        if ctx.use_fp8_bwd:
            x_c, norm_w_c, rstd, x_fp8, scale_x, w_fp8_t, sw = ctx.saved_tensors
            if need_dx or need_dnw or need_dw:
                if need_dw:
                    dy_fp8, dy_t, scale_dy = fp8_quantize_and_transpose(
                        dy, ctx.fp8_grad_dtype, eps=1e-12
                    )
                else:
                    dy_fp8, scale_dy = fp8_quantize_per_tensor(dy, ctx.fp8_grad_dtype, eps=1e-12)
                    dy_t = None
                if need_dx or need_dnw:
                    dx_norm = fp8_ternary_linear_bwd_dx(dy_fp8, scale_dy, w_fp8_t, sw, cdtype)
                    dw_target_dt = (
                        ctx.norm_w_dtype
                        if ctx.norm_w_dtype in (torch.bfloat16, torch.float32)
                        else torch.float32
                    )
                    cu_bwd = (
                        cuda_rmsnorm_bwd_scaled_bf16(
                            dx_norm,
                            None,
                            x_c,
                            norm_w_c,
                            rstd,
                            need_dx=need_dx,
                            need_dw=need_dnw,
                            dw_dtype=dw_target_dt,
                        )
                        if cdtype == torch.bfloat16
                        else None
                    )
                    if cu_bwd is not None:
                        dx_2d, dw_norm = cu_bwd
                    else:
                        dx_2d, dw_norm = torch.ops.aten._fused_rms_norm_backward(
                            dx_norm, x_c, [x_c.shape[-1]], rstd, norm_w_c, [need_dx, need_dnw]
                        )
                    if need_dx and dx_2d is not None:
                        grad_x = (
                            dx_2d if dx_2d.dtype == ctx.x_dtype else dx_2d.to(ctx.x_dtype)
                        ).view(ctx.orig_shape)
                    if need_dnw and dw_norm is not None:
                        grad_norm_w = (
                            dw_norm
                            if dw_norm.dtype == ctx.norm_w_dtype
                            else dw_norm.to(ctx.norm_w_dtype)
                        )
                if need_dw:
                    dw = fp8_ternary_linear_bwd_dw(
                        dy_fp8,
                        scale_dy,
                        x_fp8,
                        scale_x,
                        cdtype,
                        dy_t_precomputed=dy_t,
                    )
                    grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)
        else:
            if ctx.has_w_scaled:
                x_c, norm_w_c, rstd, x_fp8, scale_x, w_scaled = ctx.saved_tensors
                w_i8 = None
                sw = None
            else:
                x_c, norm_w_c, rstd, x_fp8, scale_x, w_i8, sw = ctx.saved_tensors
                w_scaled = None
            if need_dx or need_dnw:
                if ctx.has_w_scaled:
                    assert w_scaled is not None
                    dx_raw = dy @ w_scaled
                    eff_sw = None
                else:
                    assert w_i8 is not None and sw is not None
                    dx_raw = dy @ w_i8.to(cdtype)
                    eff_sw = sw
                dw_target_dt = (
                    ctx.norm_w_dtype
                    if ctx.norm_w_dtype in (torch.bfloat16, torch.float32)
                    else torch.float32
                )
                cu_bwd = (
                    cuda_rmsnorm_bwd_scaled_bf16(
                        dx_raw,
                        eff_sw,
                        x_c,
                        norm_w_c,
                        rstd,
                        need_dx=need_dx,
                        need_dw=need_dnw,
                        dw_dtype=dw_target_dt,
                    )
                    if cdtype == torch.bfloat16
                    else None
                )
                if cu_bwd is not None:
                    dx_2d, dw_norm = cu_bwd
                else:
                    dx_norm = dx_raw if eff_sw is None else (dx_raw * eff_sw.to(cdtype))
                    dx_2d, dw_norm = torch.ops.aten._fused_rms_norm_backward(
                        dx_norm, x_c, [x_c.shape[-1]], rstd, norm_w_c, [need_dx, need_dnw]
                    )
                if need_dx and dx_2d is not None:
                    grad_x = (
                        dx_2d if dx_2d.dtype == ctx.x_dtype else dx_2d.to(ctx.x_dtype)
                    ).view(ctx.orig_shape)
                if need_dnw and dw_norm is not None:
                    grad_norm_w = (
                        dw_norm
                        if dw_norm.dtype == ctx.norm_w_dtype
                        else dw_norm.to(ctx.norm_w_dtype)
                    )
            if need_dw:
                x_q = x_fp8.to(cdtype) * scale_x.to(cdtype)
                dw = dy.t() @ x_q
                grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            gb = dy.sum(dim=0, dtype=torch.float32)
            grad_b = gb if gb.dtype == ctx.bias_dtype else gb.to(ctx.bias_dtype)

        return (
            grad_x,
            grad_norm_w,
            grad_w,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class FusedSwiGLURMSNormFP8LinearFn(torch.autograd.Function):
    """Fused 100%-exact-dynamic SwiGLU + RMSNorm + FP8 E4M3 Quant + Ternary FP8 Linear (Fwd + Bwd).

    Never materializes or saves intermediate `[M, K]` BF16 `h = silu(gate) * up`, freeing ~18 GiB
    Peak VRAM on 1B MLA @ BS=32 while eliminating unfused SwiGLU + RMSNorm + amax passes.
    """

    @staticmethod
    def forward(
        ctx: Any,
        gate: torch.Tensor,
        up: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        norm_eps: float = 1e-5,
        quant_eps: float = 1e-5,
        is_binary: bool = False,
        use_triton: bool = False,
        cached_w_i8: torch.Tensor | None = None,
        cached_sw: torch.Tensor | None = None,
        cached_w_scaled: torch.Tensor | None = None,
        cached_w_fp8: torch.Tensor | None = None,
        cached_w_fp8_t: torch.Tensor | None = None,
        use_fp8_bwd: bool = False,
        fp8_grad_dtype: str = "e5m2",
        fp8_fast_accum: bool = False,
    ) -> torch.Tensor:
        orig_shape = gate.shape
        out_dtype = (
            torch.get_autocast_dtype(gate.device.type)
            if torch.is_autocast_enabled()
            else gate.dtype
        )
        g_2d = gate.reshape(-1, orig_shape[-1])
        u_2d = up.reshape(-1, orig_shape[-1])
        g_c = g_2d if g_2d.dtype == out_dtype else g_2d.to(out_dtype)
        u_c = u_2d if u_2d.dtype == out_dtype else u_2d.to(out_dtype)
        norm_w_c = norm_weight if norm_weight.dtype == out_dtype else norm_weight.to(out_dtype)

        x_fp8, scale_x, rstd = cuda_swiglu_rmsnorm_fp8_rstd_bf16(
            g_c, u_c, norm_w_c, norm_eps=norm_eps, quant_eps=max(quant_eps, 1e-12)
        )
        w_i8: torch.Tensor | None = cached_w_i8
        sw: torch.Tensor | None = cached_sw
        if sw is None or (cached_w_fp8 is None and w_i8 is None):
            w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
            w_i8, sw = fused_quant_ternary_int8(
                w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
            )
        y_2d, x_fp8_saved, sx_fp8_saved = fp8_ternary_linear_fwd_with_cache(
            g_c,
            w_i8,
            sw,
            bias,
            quant_eps,
            out_dtype,
            cached_w_fp8=cached_w_fp8,
            prequant_x_fp8=x_fp8,
            prequant_scale_x=scale_x,
            use_fast_accum=fp8_fast_accum,
        )

        n = weight.shape[0]
        has_w_scaled = cached_w_scaled is not None and cached_w_scaled.dtype == out_dtype
        if use_fp8_bwd:
            assert sw is not None
            if cached_w_fp8_t is not None:
                w_fp8_t = cached_w_fp8_t
            elif cached_w_fp8 is not None:
                w_fp8_t = cuda_transpose_1byte_2d(cached_w_fp8)
            else:
                assert w_i8 is not None
                w_fp8_t = cuda_transpose_1byte_2d(
                    w_i8.contiguous().to(torch.bfloat16).to(torch.float8_e4m3fn)
                )
            ctx.save_for_backward(g_c, u_c, norm_w_c, rstd, x_fp8_saved, sx_fp8_saved, w_fp8_t, sw)
            ctx.use_fp8_bwd = True
            ctx.has_w_scaled = False
            ctx.fp8_grad_dtype = (
                torch.float8_e4m3fn if fp8_grad_dtype == "e4m3" else torch.float8_e5m2
            )
        elif has_w_scaled:
            assert cached_w_scaled is not None
            ctx.save_for_backward(g_c, u_c, norm_w_c, rstd, x_fp8_saved, sx_fp8_saved, cached_w_scaled)
            ctx.use_fp8_bwd = False
            ctx.has_w_scaled = True
        else:
            if w_i8 is None or sw is None:
                w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
                w_i8, sw = fused_quant_ternary_int8(
                    w_c, eps=quant_eps, is_binary=is_binary, use_triton=use_triton
                )
            ctx.save_for_backward(g_c, u_c, norm_w_c, rstd, x_fp8_saved, sx_fp8_saved, w_i8, sw)
            ctx.use_fp8_bwd = False
            ctx.has_w_scaled = False
        ctx.use_triton = use_triton
        ctx.orig_shape = orig_shape
        ctx.gate_dtype = gate.dtype
        ctx.up_dtype = up.dtype
        ctx.norm_w_dtype = norm_weight.dtype
        ctx.w_dtype = weight.dtype
        ctx.compute_dtype = out_dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        cdtype = ctx.compute_dtype
        dy_2d = grad_out.reshape(-1, grad_out.shape[-1])
        dy = dy_2d if dy_2d.dtype == cdtype else dy_2d.to(cdtype)

        need_dg = ctx.needs_input_grad[0]
        need_du = ctx.needs_input_grad[1]
        need_dnw = ctx.needs_input_grad[2]
        need_dw = ctx.needs_input_grad[3]
        grad_gate: torch.Tensor | None = None
        grad_up: torch.Tensor | None = None
        grad_norm_w: torch.Tensor | None = None
        grad_w: torch.Tensor | None = None

        if ctx.use_fp8_bwd:
            g_c, u_c, norm_w_c, rstd, x_fp8, scale_x, w_fp8_t, sw = ctx.saved_tensors
            if need_dg or need_du or need_dnw or need_dw:
                if need_dw:
                    dy_fp8, dy_t, scale_dy = fp8_quantize_and_transpose(
                        dy, ctx.fp8_grad_dtype, eps=1e-12
                    )
                else:
                    dy_fp8, scale_dy = fp8_quantize_per_tensor(dy, ctx.fp8_grad_dtype, eps=1e-12)
                    dy_t = None
                if need_dg or need_du or need_dnw:
                    dx_norm = fp8_ternary_linear_bwd_dx(dy_fp8, scale_dy, w_fp8_t, sw, cdtype)
                    dw_target_dt = (
                        ctx.norm_w_dtype
                        if ctx.norm_w_dtype in (torch.bfloat16, torch.float32)
                        else torch.float32
                    )
                    dg_2d, du_2d, dw_norm = fused_swiglu_rmsnorm_bwd_scaled(
                        dx_norm,
                        _get_one_fp32(g_c.device),
                        g_c,
                        u_c,
                        norm_w_c,
                        rstd,
                        need_dg=need_dg,
                        need_du=need_du,
                        need_dw=need_dnw,
                        dw_dtype=dw_target_dt,
                        use_triton=ctx.use_triton,
                    )
                    if need_dg and dg_2d is not None:
                        grad_gate = (
                            dg_2d if dg_2d.dtype == ctx.gate_dtype else dg_2d.to(ctx.gate_dtype)
                        ).view(ctx.orig_shape)
                    if need_du and du_2d is not None:
                        grad_up = (
                            du_2d if du_2d.dtype == ctx.up_dtype else du_2d.to(ctx.up_dtype)
                        ).view(ctx.orig_shape)
                    if need_dnw and dw_norm is not None:
                        grad_norm_w = (
                            dw_norm
                            if dw_norm.dtype == ctx.norm_w_dtype
                            else dw_norm.to(ctx.norm_w_dtype)
                        )
                if need_dw:
                    dw = fp8_ternary_linear_bwd_dw(
                        dy_fp8,
                        scale_dy,
                        x_fp8,
                        scale_x,
                        cdtype,
                        dy_t_precomputed=dy_t,
                    )
                    grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)
        else:
            if ctx.has_w_scaled:
                g_c, u_c, norm_w_c, rstd, x_fp8, scale_x, w_scaled = ctx.saved_tensors
                w_i8 = None
                sw = None
            else:
                g_c, u_c, norm_w_c, rstd, x_fp8, scale_x, w_i8, sw = ctx.saved_tensors
                w_scaled = None
            if need_dg or need_du or need_dnw:
                if ctx.has_w_scaled:
                    assert w_scaled is not None
                    dx_raw = dy @ w_scaled
                    eff_sw = _get_one_fp32(g_c.device)
                else:
                    assert w_i8 is not None and sw is not None
                    dx_raw = dy @ w_i8.to(cdtype)
                    eff_sw = sw
                dw_target_dt = (
                    ctx.norm_w_dtype
                    if ctx.norm_w_dtype in (torch.bfloat16, torch.float32)
                    else torch.float32
                )
                dg_2d, du_2d, dw_norm = fused_swiglu_rmsnorm_bwd_scaled(
                    dx_raw,
                    eff_sw,
                    g_c,
                    u_c,
                    norm_w_c,
                    rstd,
                    need_dg=need_dg,
                    need_du=need_du,
                    need_dw=need_dnw,
                    dw_dtype=dw_target_dt,
                    use_triton=ctx.use_triton,
                )
                if need_dg and dg_2d is not None:
                    grad_gate = (
                        dg_2d if dg_2d.dtype == ctx.gate_dtype else dg_2d.to(ctx.gate_dtype)
                    ).view(ctx.orig_shape)
                if need_du and du_2d is not None:
                    grad_up = (
                        du_2d if du_2d.dtype == ctx.up_dtype else du_2d.to(ctx.up_dtype)
                    ).view(ctx.orig_shape)
                if need_dnw and dw_norm is not None:
                    grad_norm_w = (
                        dw_norm
                        if dw_norm.dtype == ctx.norm_w_dtype
                        else dw_norm.to(ctx.norm_w_dtype)
                    )
            if need_dw:
                x_q = x_fp8.to(cdtype) * scale_x.to(cdtype)
                dw = dy.t() @ x_q
                grad_w = dw if dw.dtype == ctx.w_dtype else dw.to(ctx.w_dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[4]:
            gb = dy.sum(dim=0, dtype=torch.float32)
            grad_b = gb if gb.dtype == ctx.bias_dtype else gb.to(ctx.bias_dtype)

        return (
            grad_gate,
            grad_up,
            grad_norm_w,
            grad_w,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class BitLinear(nn.Module):
    """Linear projection with 1.58-bit (ternary) or 1-bit (binary) weight quantization via STE."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        mode: Literal["1.58bit", "1bit"] = "1.58bit",
        eps: float = 1e-5,
        skip_input_norm: bool = False,
        use_int8_mm: bool = False,
        fast_ternary_autograd: bool = False,
        cache_quantized_weights: bool = False,
        matmul_backend: str = "auto",
        use_triton_kernels: bool = False,
        cutlass_int8_epilogue_fwd: bool = False,
        cutlass_int8_backward_dx: bool = False,
        fp8_backward: bool = False,
        fp8_grad_dtype: str = "e5m2",
        fp8_fast_accum: bool = False,
    ) -> None:
        super().__init__()
        if mode not in ("1.58bit", "1bit"):
            raise ValueError(f"Unsupported BitLinear mode '{mode}'. Expected '1.58bit' or '1bit'.")

        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.eps = eps
        self.skip_input_norm = bool(skip_input_norm)
        self.matmul_backend = matmul_backend
        if matmul_backend == "bf16":
            self.use_int8_mm = False
            self.use_fp8_mm = False
        elif matmul_backend == "int8":
            self.use_int8_mm = (in_features % 8 == 0) and (out_features % 8 == 0)
            self.use_fp8_mm = False
        elif matmul_backend == "fp8":
            self.use_int8_mm = bool(use_int8_mm) and should_use_int8_mm(in_features, out_features)
            self.use_fp8_mm = (in_features % 16 == 0) and (out_features % 16 == 0)
        else:  # "auto"
            self.use_int8_mm = bool(use_int8_mm) and should_use_int8_mm(in_features, out_features)
            self.use_fp8_mm = False
        self.fast_ternary_autograd = bool(fast_ternary_autograd)
        self.cache_quantized_weights = bool(cache_quantized_weights)
        self.use_triton_kernels = bool(use_triton_kernels)
        self.use_fused_int8_fwd = (
            bool(cutlass_int8_epilogue_fwd)
            and self.fast_ternary_autograd
            and not self.use_fp8_mm
            and matmul_backend != "bf16"
            and should_use_fused_int8_gemm(in_features, out_features)
        )
        self.use_int8_bwd_dx = (
            bool(cutlass_int8_backward_dx)
            and self.fast_ternary_autograd
            and not self.use_fp8_mm
            and matmul_backend != "bf16"
            and should_use_fused_int8_gemm(out_features, in_features)
        )
        self.use_fp8_bwd = bool(fp8_backward) and self.use_fp8_mm and self.fast_ternary_autograd
        self.fp8_grad_dtype = str(fp8_grad_dtype).lower()
        self.fp8_fast_accum = bool(fp8_fast_accum) and self.use_fp8_mm
        self._cache_key: tuple[int, int, torch.device, torch.dtype] | None = None
        self._cached_w_i8: torch.Tensor | None = None
        self._cached_w_i8_t: torch.Tensor | None = None
        self._cached_w_fp8: torch.Tensor | None = None
        self._cached_w_fp8_t: torch.Tensor | None = None
        self._cached_sw: torch.Tensor | None = None
        self._cached_w_scaled: torch.Tensor | None = None
        self._compiled_cache_active: bool = False

        self.norm: RMSNorm | None = None if self.skip_input_norm else RMSNorm(in_features, eps=eps)
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def quantize_weight_codes(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw quantized codes ({-1, 0, +1} or {-1, +1}) and absmean scale in FP32."""
        w_fp32 = w.float()
        scale = w_fp32.abs().mean().clamp(min=self.eps)
        if self.mode == "1.58bit":
            codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)
        else:
            codes = torch.where(w_fp32 >= 0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32))
        return codes, scale

    def _ste_quantize_weights(self, w: torch.Tensor) -> torch.Tensor:
        codes, scale = self.quantize_weight_codes(w)
        w_quant = (codes * scale).to(w.dtype)
        return w + (w_quant - w).detach()

    def _ste_quantize_activations(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        scale = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=self.eps)
        q_max = 127.0
        x_quant_fp32 = torch.clamp(torch.round(x_fp32 * (q_max / scale)), -128.0, 127.0) * (
            scale / q_max
        )
        x_quant = x_quant_fp32.to(x.dtype)
        return x + (x_quant - x).detach()

    def invalidate_quantized_weight_cache(self) -> None:
        """Invalidate cached ternary/scaled weights (never touches state_dict)."""
        self._cache_key = None
        self._compiled_cache_active = False

    def _need_cached_i8(self) -> bool:
        return (
            self.use_int8_mm
            or self.use_fp8_mm
            or self.use_fused_int8_fwd
            or self.use_int8_bwd_dx
        )

    def _need_cached_fp8(self) -> bool:
        return self.use_fp8_mm and self.weight.is_cuda and supports_fp8_matmul(self.weight.device)

    def _ensure_cache_buffers(self, target_dtype: torch.dtype) -> None:
        need_i8 = self._need_cached_i8()
        need_i8_t = self.use_int8_bwd_dx
        need_fp8 = self._need_cached_fp8()
        need_fp8_t = need_fp8 and self.use_fp8_bwd
        if (
            self._cached_w_scaled is None
            or self._cached_w_scaled.shape != self.weight.shape
            or self._cached_w_scaled.dtype != target_dtype
            or self._cached_w_scaled.device != self.weight.device
        ):
            self._cached_w_scaled = torch.empty(
                self.weight.shape, device=self.weight.device, dtype=target_dtype
            )
        if (
            self._cached_sw is None
            or self._cached_sw.device != self.weight.device
            or self._cached_sw.dtype != torch.float32
        ):
            self._cached_sw = torch.empty((), device=self.weight.device, dtype=torch.float32)
        if need_i8:
            if (
                self._cached_w_i8 is None
                or self._cached_w_i8.shape != self.weight.shape
                or self._cached_w_i8.device != self.weight.device
            ):
                self._cached_w_i8 = torch.empty(
                    self.weight.shape, device=self.weight.device, dtype=torch.int8
                )
        else:
            self._cached_w_i8 = None
        if need_i8_t:
            t_shape = (self.weight.shape[1], self.weight.shape[0])
            if (
                self._cached_w_i8_t is None
                or self._cached_w_i8_t.shape != t_shape
                or self._cached_w_i8_t.device != self.weight.device
            ):
                self._cached_w_i8_t = torch.empty(
                    t_shape, device=self.weight.device, dtype=torch.int8
                )
        else:
            self._cached_w_i8_t = None
        if need_fp8:
            if (
                self._cached_w_fp8 is None
                or self._cached_w_fp8.shape != self.weight.shape
                or self._cached_w_fp8.device != self.weight.device
            ):
                self._cached_w_fp8 = torch.empty(
                    self.weight.shape, device=self.weight.device, dtype=torch.float8_e4m3fn
                )
        else:
            self._cached_w_fp8 = None
        if need_fp8_t:
            t_shape = (self.weight.shape[1], self.weight.shape[0])
            if (
                self._cached_w_fp8_t is None
                or self._cached_w_fp8_t.shape != t_shape
                or self._cached_w_fp8_t.device != self.weight.device
            ):
                self._cached_w_fp8_t = torch.empty(
                    t_shape, device=self.weight.device, dtype=torch.float8_e4m3fn
                )
        else:
            self._cached_w_fp8_t = None

    def _needs_cache_refresh(self, target_dtype: torch.dtype) -> bool:
        if not self.cache_quantized_weights or self.weight.is_meta:
            return False
        key = (self.weight.data_ptr(), self.weight._version, self.weight.device, target_dtype)
        need_i8 = self._need_cached_i8()
        need_fp8 = self._need_cached_fp8()
        need_fp8_t = need_fp8 and self.use_fp8_bwd
        return not (
            self._cache_key == key
            and self._cached_w_scaled is not None
            and self._cached_sw is not None
            and (not need_i8 or self._cached_w_i8 is not None)
            and (not self.use_int8_bwd_dx or self._cached_w_i8_t is not None)
            and (not need_fp8 or self._cached_w_fp8 is not None)
            and (not need_fp8_t or self._cached_w_fp8_t is not None)
        )

    def refresh_quantized_weight_cache(
        self,
        compute_dtype: torch.dtype | None = None,
        *,
        enable_compiled_cache: bool = True,
        sw_already_populated: bool = False,
    ) -> bool:
        """Refresh pre-quantized weight cache in-place if master weight version changed."""
        if not self.cache_quantized_weights or self.weight.is_meta:
            return False
        target_dtype = compute_dtype if compute_dtype is not None else self.weight.dtype
        if not sw_already_populated and not self._needs_cache_refresh(target_dtype):
            if enable_compiled_cache:
                self._compiled_cache_active = True
            return False

        key = (self.weight.data_ptr(), self.weight._version, self.weight.device, target_dtype)
        with torch.no_grad():
            self._ensure_cache_buffers(target_dtype)
            assert self._cached_w_scaled is not None and self._cached_sw is not None
            fp8_written = fused_quant_ternary_cached_inplace(
                self.weight,
                self._cached_w_scaled,
                self._cached_sw,
                out_w_i8=self._cached_w_i8,
                out_w_fp8=self._cached_w_fp8,
                eps=self.eps,
                is_binary=(self.mode == "1bit"),
                use_triton=self.use_triton_kernels,
                sw_already_populated=sw_already_populated,
            )
            if self._cached_w_i8_t is not None and self._cached_w_i8 is not None:
                if not cuda_transpose_i8_2d_inplace(self._cached_w_i8, self._cached_w_i8_t):
                    self._cached_w_i8_t.copy_(self._cached_w_i8.t())
            if self._cached_w_fp8 is not None:
                if not fp8_written and self._cached_w_i8 is not None:
                    self._cached_w_fp8.copy_(
                        self._cached_w_i8.to(torch.bfloat16).to(torch.float8_e4m3fn)
                    )
                if self._cached_w_fp8_t is not None:
                    if not cuda_transpose_i8_2d_inplace(self._cached_w_fp8, self._cached_w_fp8_t):
                        self._cached_w_fp8_t.copy_(self._cached_w_fp8.t())

        self._cache_key = key
        if enable_compiled_cache:
            self._compiled_cache_active = True
        return True

    def _get_cached_ternary_weight(
        self, compute_dtype: torch.dtype
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if not self.cache_quantized_weights:
            return None, None, None, None, None, None
        need_i8 = self._need_cached_i8()
        need_fp8 = self._need_cached_fp8()
        need_fp8_t = need_fp8 and self.use_fp8_bwd
        if torch.compiler.is_compiling():
            if (
                self._compiled_cache_active
                and self._cached_w_scaled is not None
                and self._cached_w_scaled.dtype == compute_dtype
                and self._cached_sw is not None
                and (not need_i8 or self._cached_w_i8 is not None)
                and (not self.use_int8_bwd_dx or self._cached_w_i8_t is not None)
                and (not need_fp8 or self._cached_w_fp8 is not None)
                and (not need_fp8_t or self._cached_w_fp8_t is not None)
            ):
                return (
                    self._cached_w_i8,
                    self._cached_sw,
                    self._cached_w_scaled,
                    self._cached_w_i8_t,
                    self._cached_w_fp8,
                    self._cached_w_fp8_t,
                )
            return None, None, None, None, None, None
        self.refresh_quantized_weight_cache(
            compute_dtype=compute_dtype, enable_compiled_cache=False
        )
        return (
            self._cached_w_i8,
            self._cached_sw,
            self._cached_w_scaled,
            self._cached_w_i8_t,
            self._cached_w_fp8,
            self._cached_w_fp8_t,
        )

    @property
    def accepts_prequant_act(self) -> bool:
        """True when this layer takes an already-normalized input directly into INT8/BF16 FastTernaryLinearFn."""
        return self.norm is None and self.fast_ternary_autograd and not self.use_fp8_mm

    @property
    def accepts_prequant_fp8(self) -> bool:
        """True when sibling projections can share one FP8 E4M3 quantization of a normalized input."""
        return self.norm is None and self.fast_ternary_autograd and self.use_fp8_mm

    @property
    def accepts_fused_in_norm(self) -> bool:
        """True when an external input RMSNorm can be fused into FusedRMSNorm(Ternary|FP8)LinearFn."""
        return self.norm is None and self.fast_ternary_autograd

    @property
    def accepts_fused_swiglu(self) -> bool:
        """True when SwiGLU(gate, up) can fuse directly into this layer's RMSNorm+Quant+Linear."""
        return self.norm is not None and self.fast_ternary_autograd

    def _can_run_fp8_shape(self, x: torch.Tensor) -> bool:
        if not (self.use_fp8_mm and x.is_cuda and supports_fp8_matmul(x.device)):
            return False
        m = x.numel() // self.in_features if self.in_features > 0 else 0
        return (
            m >= 16
            and (m % 16 == 0)
            and (self.in_features % 16 == 0)
            and (self.out_features % 16 == 0)
        )

    def forward_from_swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Execute fused `self(silu(gate) * up)` without materializing intermediate `[M, K]` BF16."""
        assert self.norm is not None
        out_dtype = (
            torch.get_autocast_dtype(gate.device.type)
            if torch.is_autocast_enabled()
            else gate.dtype
        )
        cw, cs, cws, cwt, cw_fp8, cw_fp8_t = self._get_cached_ternary_weight(out_dtype)
        if self._can_run_fp8_shape(gate):
            return FusedSwiGLURMSNormFP8LinearFn.apply(
                gate,
                up,
                self.norm.weight,
                self.weight,
                self.bias,
                self.norm.eps,
                self.eps,
                self.mode == "1bit",
                self.use_triton_kernels,
                cw,
                cs,
                cws,
                cw_fp8,
                cw_fp8_t,
                self.use_fp8_bwd,
                self.fp8_grad_dtype,
                self.fp8_fast_accum,
            )
        return FusedSwiGLURMSNormTernaryLinearFn.apply(
            gate,
            up,
            self.norm.weight,
            self.weight,
            self.bias,
            self.norm.eps,
            self.eps,
            self.mode == "1bit",
            self.use_int8_mm,
            self.use_triton_kernels,
            cw,
            cs,
            cws,
            self.use_fused_int8_fwd,
            self.use_int8_bwd_dx,
            cwt,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_act: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        eff_norm = self.norm if self.norm is not None else fused_in_norm
        if self.fast_ternary_autograd or self.use_fp8_mm:
            out_dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled()
                else x.dtype
            )
            cw, cs, cws, cwt, cw_fp8, cw_fp8_t = self._get_cached_ternary_weight(out_dtype)
            if eff_norm is not None and x.is_cuda:
                if self._can_run_fp8_shape(x):
                    return FusedRMSNormFP8LinearFn.apply(
                        x,
                        eff_norm.weight,
                        self.weight,
                        self.bias,
                        eff_norm.eps,
                        self.eps,
                        self.mode == "1bit",
                        self.use_triton_kernels,
                        cw,
                        cs,
                        cws,
                        cw_fp8,
                        cw_fp8_t,
                        self.use_fp8_bwd,
                        self.fp8_grad_dtype,
                        self.fp8_fast_accum,
                    )
                if not self.use_fp8_mm:
                    return FusedRMSNormTernaryLinearFn.apply(
                        x,
                        eff_norm.weight,
                        self.weight,
                        self.bias,
                        eff_norm.eps,
                        self.eps,
                        self.mode == "1bit",
                        self.use_int8_mm,
                        self.use_triton_kernels,
                        cw,
                        cs,
                        cws,
                        self.use_fused_int8_fwd,
                        self.use_int8_bwd_dx,
                        cwt,
                    )
            x_norm = x if eff_norm is None else eff_norm(x)
            pq_i8, pq_sx = (
                prequant_act if (prequant_act is not None and eff_norm is None) else (None, None)
            )
            pq_fp8, pq_sx_fp8 = (
                prequant_fp8 if (prequant_fp8 is not None and eff_norm is None) else (None, None)
            )
            return FastTernaryLinearFn.apply(
                x_norm,
                self.weight,
                self.bias,
                self.eps,
                self.mode == "1bit",
                self.use_int8_mm,
                self.use_fp8_mm,
                self.use_triton_kernels,
                cw,
                cs,
                cws,
                pq_i8,
                pq_sx,
                self.use_fused_int8_fwd,
                self.use_int8_bwd_dx,
                cwt,
                self.use_fp8_bwd,
                self.fp8_grad_dtype,
                cw_fp8,
                cw_fp8_t,
                pq_fp8,
                pq_sx_fp8,
                self.fp8_fast_accum,
            )

        x_norm = x if eff_norm is None else eff_norm(x)
        if self.use_int8_mm:
            return Int8TernaryLinearFn.apply(
                x_norm, self.weight, self.bias, self.eps, self.mode == "1bit"
            )

        x_q = self._ste_quantize_activations(x_norm)
        w_q = self._ste_quantize_weights(self.weight)

        if not torch.is_autocast_enabled() and w_q.dtype != x_q.dtype:
            w_q = w_q.to(x_q.dtype)
            bias = self.bias.to(x_q.dtype) if self.bias is not None else None
        else:
            bias = self.bias

        return F.linear(x_q, w_q, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode={self.mode}"
        )
