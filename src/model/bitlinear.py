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
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_fp32 * inv_rms).to(orig_dtype)
        return normed * self.weight.to(orig_dtype)


class BitLinear(nn.Module):
    """Linear projection with 1.58-bit (ternary) or 1-bit (binary) weight quantization via STE."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        mode: Literal["1.58bit", "1bit"] = "1.58bit",
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if mode not in ("1.58bit", "1bit"):
            raise ValueError(f"Unsupported BitLinear mode '{mode}'. Expected '1.58bit' or '1bit'.")

        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.eps = eps

        self.norm = RMSNorm(in_features, eps=eps)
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
        x_norm = self.norm(x)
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
