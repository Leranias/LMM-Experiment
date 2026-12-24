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
    ) -> None:
        super().__init__()
        if mode not in ("1.58bit", "1bit"):
            raise ValueError(f"Unsupported BitLinear mode '{mode}'. Expected '1.58bit' or '1bit'.")

        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.eps = eps
        self.skip_input_norm = bool(skip_input_norm)
        self.use_int8_mm = bool(use_int8_mm) and should_use_int8_mm(in_features, out_features)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.norm is None else self.norm(x)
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
