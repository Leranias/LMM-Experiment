"""BitLinear layer (1.58-Bit BitNet b1.58 and 1-Bit) with Straight-Through Estimator (STE).

Design invariants:
- Master weights stay in FP32 (configured via PrecisionConfig.master_dtype) so small STE
  updates are never rounded away during training.
- Forward pass quantizes weights to ternary {-1, 0, +1} (1.58bit) or binary {-1, +1} (1bit)
  with absmean scaling, and activations to 8-bit per-token absmax after RMSNorm.
- Backward pass routes gradients straight through to the FP32 master weights via STE.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_kernels import (
    fp8_ternary_linear_fwd,
    fused_quant_act_int8,
    fused_quant_ternary_int8,
    fused_rmsnorm_quant_int8,
    supports_fp8_matmul,
)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization via native PyTorch F.rms_norm (FP32 internal acc)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def should_use_int8_mm(in_features: int, out_features: int) -> bool:
    """Return True when INT8 Tensor Core forward (torch._int_mm) beats BF16 without int32 epilogue wall."""
    return (
        in_features >= 512
        and in_features >= (out_features // 2)
        and (in_features % 8 == 0)
        and (out_features % 8 == 0)
    )


class Int8TernaryLinearFn(torch.autograd.Function):
    """Exact-STE INT8 Tensor Core forward (torch._int_mm) + BF16/compute-dtype STE backward.

    Quantizes activations to per-token symmetric int8 [-128, 127] and weights to ternary {-1, 0, +1}
    (or binary {-1, +1}) int8. Saves compact int8 tensors instead of BF16 activations for backward
    (halving Linear-input saved VRAM) and falls back cleanly to standard matmul when not on CUDA,
    when M <= 16 (e.g. autoregressive decode), or when K/N are not multiples of 8.
    """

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


class FastTernaryLinearFn(torch.autograd.Function):
    """Zero-FP32-copy BF16/INT8/FP8 ternary linear with fused STE & 1-byte int8 saved activations.

    Eliminates full-tensor FP32 copies (`w.float()`, `x.float()`) and Python STE `sub`/`add`
    kernels across ALL BitLinear & LowRankBitLinear projections (1.3x-2.1x faster on RTX 3060),
    cuts saved activation VRAM in half (int8 instead of BF16), supports optional Triton fused
    RMSNorm+Quant and per-step `weight._version` ternary caching, and supports Ada/Hopper/Blackwell
    FP8 (`torch._scaled_mm`) forward while strictly preserving BF16 master weights.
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
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )
        x_2d = x.reshape(-1, orig_shape[-1])
        x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)

        # 1. Zero-FP32-copy per-token 8-bit activation quantization (Triton or fast PyTorch)
        x_i8, sx = fused_quant_act_int8(x_c, eps=eps, use_triton=use_triton)

        # 2. Zero-FP32-copy ternary weight quantization (or per-step cache hit)
        if cached_w_i8 is not None and cached_sw is not None:
            w_i8, sw = cached_w_i8, cached_sw
        else:
            w_c = weight if weight.dtype == out_dtype else weight.to(out_dtype)
            w_i8, sw = fused_quant_ternary_int8(
                w_c, eps=eps, is_binary=is_binary, use_triton=use_triton
            )

        m, k = x_i8.shape
        n = w_i8.shape[0]
        if (
            use_fp8_fwd
            and x_c.is_cuda
            and m > 16
            and (k % 16 == 0)
            and (n % 16 == 0)
            and supports_fp8_matmul(x_c.device)
        ):
            y_2d = fp8_ternary_linear_fwd(x_c, w_i8, sw, bias, eps, out_dtype)
        elif use_int8_fwd and x_i8.is_cuda and m > 16 and (k % 8 == 0) and (n % 8 == 0):
            y_i32 = torch._int_mm(x_i8, w_i8.t())
            scale_y = sx * (sw * (1.0 / 127.0))
            y_2d = (y_i32.float() * scale_y).to(out_dtype)
            if bias is not None:
                y_2d = y_2d + bias.to(out_dtype)
        else:
            # Fold scalar sw into tiny [M, 1] activation scale (avoids multiplying full [N, K] w_i8)
            scale_x = (sx * (sw * (1.0 / 127.0))).to(out_dtype)
            x_q = x_i8.to(out_dtype).mul_(scale_x)
            w_q = w_i8.to(out_dtype)
            b_q = bias.to(out_dtype) if bias is not None else None
            y_2d = F.linear(x_q, w_q, b_q)

        ctx.save_for_backward(x_i8, sx, w_i8, sw)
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
    ]:
        x_i8, sx, w_i8, sw = ctx.saved_tensors
        cdtype = ctx.compute_dtype
        dy = grad_out.reshape(-1, grad_out.shape[-1]).to(cdtype)

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ w_i8.to(cdtype)) * sw.to(cdtype)
            grad_x = dx.to(ctx.x_dtype).view(ctx.orig_shape)

        grad_w: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            x_q = x_i8.to(cdtype).mul_((sx * (1.0 / 127.0)).to(cdtype))
            grad_w = (dy.t() @ x_q).to(ctx.w_dtype)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = dy.float().sum(dim=0).to(ctx.bias_dtype)

        return grad_x, grad_w, grad_b, None, None, None, None, None, None, None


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
        self._cache_key: tuple[int, int, torch.device] | None = None
        self._cached_w_i8: torch.Tensor | None = None
        self._cached_sw: torch.Tensor | None = None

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
            # Strict binary {-1, +1} (note: torch.sign(0) == 0, so we use torch.where)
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

    def _get_cached_ternary_weight(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.cache_quantized_weights or torch.compiler.is_compiling():
            return None, None
        key = (self.weight.data_ptr(), self.weight._version, self.weight.device)
        if self._cache_key == key and self._cached_w_i8 is not None and self._cached_sw is not None:
            return self._cached_w_i8, self._cached_sw
        with torch.no_grad():
            w_i8, sw = fused_quant_ternary_int8(
                self.weight,
                eps=self.eps,
                is_binary=(self.mode == "1bit"),
                use_triton=self.use_triton_kernels,
            )
        self._cache_key = key
        self._cached_w_i8 = w_i8
        self._cached_sw = sw
        return w_i8, sw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.norm is None else self.norm(x)
        if self.fast_ternary_autograd or self.use_fp8_mm:
            cw, cs = self._get_cached_ternary_weight()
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
            )
        if self.use_int8_mm:
            return Int8TernaryLinearFn.apply(
                x_norm, self.weight, self.bias, self.eps, self.mode == "1bit"
            )

        x_q = self._ste_quantize_activations(x_norm)
        w_q = self._ste_quantize_weights(self.weight)

        # When autocast is active, F.linear handles BF16/FP16 matmul while keeping FP32 master weights.
        # When autocast is disabled, align dtypes explicitly if needed.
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
