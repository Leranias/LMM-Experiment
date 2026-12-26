"""Round-4 Track 4C: Pure-GPU 1-Byte FP8 E4M3FN Master Weights + Exact Bitwise IEEE-754 SR
driven by Long-Axis NorMuonInt8SR (``r4c_fp8_normuon_int8``).

Combines two breakthroughs at strictly 0 extra inference bytes:
1. Pure-GPU 1-Byte ``FP8 E4M3FN`` (``uint8``) master weights with exact bitwise IEEE-754
   Stochastic Rounding (works identically on CPU, sm_86/RTX 3060, and sm_89+/Blackwell
   with zero hardware FP8 requirement) on ALL 2D ``LowRankBitLinear`` (``weight_a``, ``weight_b``)
   and ``BitLinear`` (``weight``) ternary projections.
   - Uses a zero-byte fixed power-of-2 exponent shift ``w_scale = 0.125`` (``2^-3``, range
     ``[-56.0, +56.0]``, normal range down to ``0.00195`` vs ``0.0156`` at ``w_scale=1.0``)
     so >95% of ``LowRankBitLinear`` weights (including ``down_proj.weight_a`` with Kaiming
     ``std ~ 0.015``) stay in FP8's full-precision normal mantissa range with 4x-64x lower
     SR variance around the ternary flip threshold ``±0.5 * absmean``.
2. Block-256 symmetric ``int8`` scaled linear gradients (``1.016 B/param``, freed immediately
   inside ``step()``) + Long-Axis ``NorMuonInt8SR`` (TensorCore mult-16 super-bucketed
   ``torch.baddbmm`` NS5 + block-256 ``int8+SR`` momentum ``1.016 B/param`` + long-axis
   NorMuon ``v`` ``0.032 B/param``):
   - Linear static PEAK VRAM (without LOMO): **~3.06 B/Param** (vs 5.05 B/p ``b2`` & 6.03 B/p AdamW).
   - Linear static STEADY VRAM (after ``step()``): **~2.05 B/Param**.
   - Non-linear params (embeddings, Engram, ``w_kr``, RMSNorms) remain strictly on baseline
     ``BF16MasterAdamW(int8+SR+m_sr)`` so the ONLY experimental delta vs ``b2_normuon_int8_sr``
     is FP8 E4M3FN master weights + 1-byte linear gradients (zero confounders!).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments import ExperimentSpec
from src.experiments.muon_qat import (
    _FastSuperBucket,
    _composed_lowrank_product_util,
    _fast_int8_momentum_nesterov_kernel,
    _fast_ns5_normuon_bucket_kernel,
    _plan_super_bucket_groups,
    _ternary_codes_and_scale,
    _triton_is_available,
    effective_singular_rank,
    muon_rms_scale,
    partition_muon_parameters,
)
from src.model.bitlinear import BitLinear, RMSNorm
from src.model.cuda_kernels import cuda_dequant_fp8_e4m3_to_bf16, cuda_kernels_available
from src.model.sub1bit import TERNARY_BITS, LowRankBitLinear
from src.model.triton_kernels import fused_quant_act_int8, fused_quant_ternary_int8
from src.training.low_precision_optim import (
    BF16MasterAdamW,
    estimate_static_bytes_per_param,
)

TRACK_NAME = "spur_r4c_fp8_normuon"

# Fixed power-of-2 FP8 E4M3FN exponent scale (2^-3 = 0.125):
# Maps [-56.0, +56.0] -> [-448.0, +448.0], placing LowRankBitLinear weights (absmean ~ 0.013..0.09)
# solidly inside FP8 E4M3FN's normal mantissa range with 4x-64x lower SR variance & 0 extra bytes.
DEFAULT_FP8_W_SCALE: float = 0.125

_FP8_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


# ---------------------------------------------------------------------------
# 1. Exact Bitwise IEEE-754 FP8 E4M3FN Encode / Decode / Stochastic Rounding
#    (100% bit-exact with src/model/cuda_kernels.cu, CPU + sm_86 + Blackwell safe)
# ---------------------------------------------------------------------------


def _build_fp8_e4m3_lut_cpu() -> torch.Tensor:
    """Build exact 256-entry FP8 E4M3FN -> FP32 lookup table matching cuda_kernels.cu."""
    vals = torch.empty(256, dtype=torch.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            vals[b] = sign * (float(mant) / 512.0)
        elif exp == 15 and mant == 7:
            vals[b] = float("nan")
        else:
            vals[b] = sign * (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))
    return vals


_FP8_LUT_CPU: torch.Tensor = _build_fp8_e4m3_lut_cpu()


def _get_fp8_lut(device: torch.device) -> torch.Tensor:
    lut = _FP8_LUT_CACHE.get(device)
    if lut is None:
        lut = _FP8_LUT_CPU.to(device=device)
        _FP8_LUT_CACHE[device] = lut
    return lut


@torch.no_grad()
def fp8_e4m3_to_fp32(
    u8: torch.Tensor,
    *,
    w_scale: float = 1.0,
) -> torch.Tensor:
    """Exact FP8 E4M3FN (``uint8``) -> FP32 decoding via 1 KB L1-cached 256-entry LUT.

    Works identically on CPU, Ampere sm_86 (RTX 3060), and sm_89+/Blackwell.
    """
    if u8.dtype != torch.uint8:
        raise TypeError(f"fp8_e4m3_to_fp32 expects torch.uint8, got {u8.dtype}.")
    lut = _get_fp8_lut(u8.device)
    out = lut[u8.to(torch.int64)]
    if w_scale != 1.0:
        out = out * float(w_scale)
    return out


@torch.no_grad()
def fp8_e4m3_to_bf16(
    u8: torch.Tensor,
    *,
    w_scale: float = 1.0,
) -> torch.Tensor:
    """Decode FP8 E4M3FN ``uint8`` -> BF16 using 1-pass native CUDA kernel when available."""
    if u8.dtype != torch.uint8:
        raise TypeError(f"fp8_e4m3_to_bf16 expects torch.uint8, got {u8.dtype}.")
    if u8.is_cuda and u8.is_contiguous() and cuda_kernels_available():
        out = cuda_dequant_fp8_e4m3_to_bf16(u8.view(-1), w_scale=float(w_scale))
        if out is not None:
            return out.view(u8.shape)
    return fp8_e4m3_to_fp32(u8, w_scale=w_scale).to(torch.bfloat16)


@torch.no_grad()
def fp32_to_fp8_e4m3_sr(
    x_fp32: torch.Tensor,
    *,
    w_scale: float = 1.0,
    use_sr: bool = True,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact bitwise IEEE-754 FP32 -> FP8 E4M3FN (``uint8``) with unbiased Stochastic Rounding.

    Matches ``fp32_to_fp8_e4m3_sr`` in ``src/model/cuda_kernels.cu`` bit-for-bit across all
    regimes:
    - Exact grid points (both normal and subnormal) have carry probability 0 (zero perturbation).
    - Normal range ``[2^-6, 448)``: adds uniform 20-bit integer ``r20 in [0, 2^20 - 1]`` to FP32
      magnitude bits before masking lower 20 mantissa bits (automatic carry across power-of-2
      exponent boundaries, exact unbiased expectation ``E[SR(x)] == x``).
    - Subnormal range ``(0, 2^-6)``: ``floor(|x| * 512 + U[0, 1))`` with clean carry from ``7 -> 8``
      (smallest normal ``0x08``).
    - Saturation at ``+/-448.0`` (``0x7E`` / ``0xFE``): never emits FP8 NaN byte ``0x7F``/``0xFF``.
    - Works identically on CPU, sm_86 RTX 3060, and Blackwell (and is Dynamo ``fullgraph=True`` safe
      when ``generator is None``).
    """
    if x_fp32.dtype != torch.float32:
        raise TypeError(f"fp32_to_fp8_e4m3_sr expects torch.float32, got {x_fp32.dtype}.")

    val = x_fp32 if w_scale == 1.0 else (x_fp32 * (1.0 / float(w_scale)))
    val_c = val.contiguous()
    bits = val_c.view(torch.int32)
    sign_u8 = ((bits >> 24) & 0x80).to(torch.uint8)
    abits = bits & 0x7FFFFFFF
    a = val_c.abs()

    if use_sr:
        r20 = torch.randint(
            0,
            1048576,  # 2^20 exact fractional width of FP32 -> FP8 E4M3 mantissa
            bits.shape,
            device=bits.device,
            dtype=torch.int32,
            generator=generator,
        )
        # Normal range rounding
        rounded_norm = (abits + r20) & -1048576  # 0xFFF00000 in signed int32
        # Subnormal range rounding: floor(a * 512 + r20 / 2^20)
        u_sub = r20.float() * (1.0 / 1048576.0)
        q_sub = torch.floor(a * 512.0 + u_sub).to(torch.int32)
    else:
        # Round-to-nearest-even (RNE)
        lsb = (abits >> 20) & 1
        rounded_norm = (abits + (0x7FFFF + lsb)) & -1048576
        q_sub = torch.round(a * 512.0).to(torch.int32)

    # Assemble normal FP8 magnitude byte
    exp_f32 = (rounded_norm >> 23) & 0xFF
    mant3 = (rounded_norm >> 20) & 0x07
    exp_e4 = exp_f32 - 120
    norm_byte = ((exp_e4.clamp(1, 15) << 3) | mant3).to(torch.int32)
    # Clamp normal overflow (> 448.0 -> 0x7E, never 0x7F NaN) and underflow (<= 0 -> 0x08)
    norm_overflow = (exp_e4 > 15) | ((exp_e4 == 15) & (mant3 >= 7))
    norm_byte = torch.where(norm_overflow, torch.full_like(norm_byte, 0x7E), norm_byte)
    norm_byte = torch.where(exp_e4 <= 0, torch.full_like(norm_byte, 0x08), norm_byte)

    # Assemble subnormal FP8 magnitude byte (qi >= 8 carries cleanly into 0x08 = 2^-6)
    sub_byte = torch.where(q_sub >= 8, torch.full_like(q_sub, 0x08), q_sub.clamp(0, 7))

    # Select regime: zero -> 0, saturated (>= 448) -> 0x7E, subnormal (< 0.015625) -> sub, else norm
    mag_byte = torch.where(a < 0.015625, sub_byte, norm_byte)
    mag_byte = torch.where(a >= 448.0, torch.full_like(mag_byte, 0x7E), mag_byte)
    mag_byte = torch.where(a == 0.0, torch.zeros_like(mag_byte), mag_byte)

    return sign_u8 | mag_byte.to(torch.uint8)


# ---------------------------------------------------------------------------
# 2. Pure-Functional Dynamo-Fullgraph-Safe FP8 Step Kernels
# ---------------------------------------------------------------------------


def _fast_fp8_wd_sr_update_kernel(
    w_fp8_flat: torch.Tensor,
    lut_fp32: torch.Tensor,
    delta_flat_fp32: torch.Tensor,
    decay_t: torch.Tensor,
    lr_t: torch.Tensor,
    *,
    w_scale: float,
    apply_wd: bool,
    use_sr: bool,
) -> torch.Tensor:
    """Decode FP8 E4M3 -> FP32, apply decoupled WD + step, write back via exact FP8 SR.

    Plain function (not wrapped in ``@torch.no_grad()``) so ``torch.compile`` does not
    consume slots in PyTorch's shared ``decorate_context`` Dynamo frame cache.
    """
    w_fp = lut_fp32[w_fp8_flat.to(torch.int64)]
    if w_scale != 1.0:
        w_fp = w_fp * w_scale
    if apply_wd:
        w_fp = w_fp * decay_t
    w_fp = w_fp - delta_flat_fp32 * lr_t
    return fp32_to_fp8_e4m3_sr(w_fp, w_scale=w_scale, use_sr=use_sr, generator=None)


@torch.no_grad()
def _quantize_grad_int8_block(
    dw_fp32: torch.Tensor,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a flat or 2D linear gradient to symmetric block-wise int8 [-127, 127] (1.016 B/p)."""
    flat = dw_fp32.reshape(-1).float()
    n = flat.numel()
    padded_n = ((n + block_size - 1) // block_size) * block_size
    if padded_n != n:
        buf = torch.zeros(padded_n, device=flat.device, dtype=torch.float32)
        buf[:n].copy_(flat)
    else:
        buf = flat
    blk = buf.view(-1, block_size)
    scale = blk.abs().amax(dim=1).clamp_(min=1e-12) / 127.0
    q = torch.round(blk / scale.unsqueeze(1)).clamp_(-127.0, 127.0).to(torch.int8).view(-1)
    return q, scale


@torch.no_grad()
def _dequantize_grad_int8_block(
    q_g: torch.Tensor,
    sc_g: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    """Dequantize block-wise int8 gradient back to flat FP32."""
    return (q_g.view(-1, block_size).float() * sc_g.unsqueeze(1)).view(-1)


# ---------------------------------------------------------------------------
# 3. Pure-GPU 1-Byte FP8 E4M3 Linear Wrappers & Autograd STE Function
# ---------------------------------------------------------------------------


class _FP8NorMuonSlot:
    """Metadata and 1-byte FP8 E4M3FN master weight storage for one 2D linear matrix."""

    def __init__(
        self,
        name: str,
        init_weight: torch.Tensor,
        *,
        device: torch.device,
        eps: float = 1e-5,
        is_binary: bool = False,
        block_size: int = 256,
        w_scale: float = DEFAULT_FP8_W_SCALE,
    ) -> None:
        self.name = name
        self.out_features = int(init_weight.shape[0])
        self.in_features = int(init_weight.shape[1])
        self.n_elems = self.out_features * self.in_features
        self.device = device
        self.eps = float(eps)
        self.is_binary = bool(is_binary)
        self.block_size = int(block_size)
        self.w_scale = float(w_scale)

        padded_n = ((self.n_elems + block_size - 1) // block_size) * block_size
        self.padded_n = padded_n
        self.num_blocks = padded_n // block_size
        self.step_count: int = 0

        # Initialize 1-byte FP8 E4M3FN master weight using deterministic RNE
        w_fp = init_weight.detach().to(device=device, dtype=torch.float32).contiguous().view(-1)
        self.w_storage: torch.Tensor = fp32_to_fp8_e4m3_sr(
            w_fp, w_scale=self.w_scale, use_sr=False
        ).contiguous()

        # Transient 1.016 B/param block-256 int8 gradient (allocated in backward, freed in step())
        self.grad_q: torch.Tensor | None = None
        self.grad_scale: torch.Tensor | None = None

    @torch.no_grad()
    def dequant_to_bf16_2d(self) -> torch.Tensor:
        return fp8_e4m3_to_bf16(self.w_storage, w_scale=self.w_scale).view(
            self.out_features, self.in_features
        )

    @torch.no_grad()
    def dequant_to_fp32_2d(self) -> torch.Tensor:
        return fp8_e4m3_to_fp32(self.w_storage, w_scale=self.w_scale).view(
            self.out_features, self.in_features
        )

    @torch.no_grad()
    def quantize_ternary_for_forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize 1-byte FP8 master -> transient ternary int8 + FP32 absmean scale."""
        w_bf = self.dequant_to_bf16_2d()
        return fused_quant_ternary_int8(
            w_bf, eps=self.eps, is_binary=self.is_binary, use_triton=False
        )

    @torch.no_grad()
    def accumulate_grad(self, dw_fp32: torch.Tensor) -> None:
        """Store or accumulate gradient in block-256 symmetric int8 (~1.016 B/param)."""
        if self.grad_q is None or self.grad_scale is None:
            self.grad_q, self.grad_scale = _quantize_grad_int8_block(dw_fp32, self.block_size)
        else:
            prev = _dequantize_grad_int8_block(self.grad_q, self.grad_scale, self.block_size)
            prev[: self.n_elems].add_(dw_fp32.reshape(-1).float())
            self.grad_q, self.grad_scale = _quantize_grad_int8_block(
                prev[: self.n_elems], self.block_size
            )


class _FP8NorMuonLinearFn(torch.autograd.Function):
    """Exact STE forward/backward over 1-byte FP8 E4M3FN master weights + 1-byte int8 gradients."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        slot: _FP8NorMuonSlot,
        use_int8_fwd: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if torch.is_autocast_enabled()
            else x.dtype
        )
        x_2d = x.reshape(-1, orig_shape[-1])
        x_c = x_2d if x_2d.dtype == out_dtype else x_2d.to(out_dtype)

        x_i8, sx = fused_quant_act_int8(x_c, eps=slot.eps, use_triton=False)
        w_i8, sw = slot.quantize_ternary_for_forward()
        m, k = x_i8.shape
        n = slot.out_features

        if use_int8_fwd and x_i8.is_cuda and m > 16 and (k % 8 == 0) and (n % 8 == 0):
            y_i32 = torch._int_mm(x_i8, w_i8.t())
            y_2d = (y_i32.float() * (sx * (sw * (1.0 / 127.0)))).to(out_dtype)
            if bias is not None:
                y_2d = y_2d + bias.to(out_dtype)
        else:
            scale_x = (sx * (sw * (1.0 / 127.0))).to(out_dtype)
            x_q = x_i8.to(out_dtype).mul_(scale_x)
            y_2d = F.linear(
                x_q, w_i8.to(out_dtype), bias.to(out_dtype) if bias is not None else None
            )

        ctx.save_for_backward(x_i8, sx, w_i8, sw)
        ctx.slot = slot
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.compute_dtype = out_dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y_2d.view(*orig_shape[:-1], n)

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        x_i8, sx, w_i8, sw = ctx.saved_tensors
        slot: _FP8NorMuonSlot = ctx.slot
        cdtype = ctx.compute_dtype
        dy = grad_out.reshape(-1, grad_out.shape[-1]).to(cdtype)

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ w_i8.to(cdtype)) * sw.to(cdtype)
            grad_x = dx.to(ctx.x_dtype).view(ctx.orig_shape)

        # Transient exact dW -> immediately compressed to 1.016 B/param block-256 int8
        x_q = x_i8.to(cdtype).mul_((sx * (1.0 / 127.0)).to(cdtype))
        dw = (dy.t() @ x_q).float()
        slot.accumulate_grad(dw)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            grad_b = dy.float().sum(dim=0).to(ctx.bias_dtype)
        return grad_x, grad_b, None, None


class FP8NorMuonBitLinear(nn.Module):
    """Drop-in replacement for ``BitLinear`` storing its master weight as 1-byte FP8 E4M3FN."""

    def __init__(self, orig: BitLinear, slot: _FP8NorMuonSlot) -> None:
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.mode = orig.mode
        self.eps = float(orig.eps)
        self.use_int8_mm = bool(orig.use_int8_mm)
        self.norm = orig.norm
        self.bias = orig.bias
        self.slot = slot
        self.register_buffer("w_fp8_storage", slot.w_storage)

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    def effective_bits_per_param(self) -> float:
        return TERNARY_BITS if self.mode == "1.58bit" else 1.0

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_act: Any = None,
        prequant_fp8: Any = None,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        del prequant_act, prequant_fp8
        eff_norm = self.norm if self.norm is not None else fused_in_norm
        x_norm = x if eff_norm is None else eff_norm(x)
        return _FP8NorMuonLinearFn.apply(x_norm, self.bias, self.slot, self.use_int8_mm)


class FP8NorMuonLowRankBitLinear(nn.Module):
    """Drop-in replacement for ``LowRankBitLinear`` storing A & B masters as 1-byte FP8 E4M3FN."""

    def __init__(
        self,
        orig: LowRankBitLinear,
        slot_a: _FP8NorMuonSlot,
        slot_b: _FP8NorMuonSlot,
    ) -> None:
        super().__init__()
        self.in_features = int(orig.in_features)
        self.out_features = int(orig.out_features)
        self.rank = int(orig.rank)
        self.eps = float(orig.eps)
        self.use_int8_mm_a = bool(orig.use_int8_mm_a)
        self.use_int8_mm_b = bool(orig.use_int8_mm_b)
        self.in_norm = orig.in_norm
        self.mid_norm = orig.mid_norm
        self.bias = orig.bias
        self.slot_a = slot_a
        self.slot_b = slot_b
        self.register_buffer("w_fp8_storage_a", slot_a.w_storage)
        self.register_buffer("w_fp8_storage_b", slot_b.w_storage)

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    @property
    def stored_weight_count(self) -> int:
        return self.rank * (self.in_features + self.out_features)

    def effective_bits_per_param(self) -> float:
        return (self.stored_weight_count * TERNARY_BITS) / float(self.virtual_weight_count)

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_act: Any = None,
        prequant_fp8: Any = None,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        del prequant_act, prequant_fp8
        eff_norm = self.in_norm if self.in_norm is not None else fused_in_norm
        x_norm = x if eff_norm is None else eff_norm(x)
        mid = _FP8NorMuonLinearFn.apply(x_norm, None, self.slot_a, self.use_int8_mm_a)
        mid_norm = self.mid_norm(mid)
        return _FP8NorMuonLinearFn.apply(mid_norm, self.bias, self.slot_b, self.use_int8_mm_b)


# ---------------------------------------------------------------------------
# 4. FP8 E4M3 + Long-Axis NorMuonInt8SR Optimizer Engine (~3.06 B/p Linear!)
# ---------------------------------------------------------------------------


class FP8NorMuonOptimizer(torch.optim.Optimizer):
    """Pure-GPU 1-Byte FP8 E4M3FN + Exact Bitwise SR + Long-Axis NorMuonInt8SR Optimizer.

    - Converts every ``BitLinear`` and ``LowRankBitLinear`` in ``model`` into 1-byte FP8 E4M3FN
      master storage (zero persistent BF16 master copies, zero persistent BF16 linear grads).
    - Runs our Tensor-Core mult-16 super-bucketed ``torch.baddbmm`` NS5 + Long-Axis NorMuon +
      block-256 ``int8+SR`` momentum engine (with optional ``torch.compile(fullgraph=True)`` and
      graceful Windows fallback when Triton is absent).
    - Delegates ALL non-linear BF16 parameters (embeddings, Engram, ``w_kr``, RMSNorms) directly
      to exact baseline ``BF16MasterAdamW``.
    - Full ``torch.optim.Optimizer`` subclass: native ``LambdaLR`` cosine schedule & checkpointing.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 8e-4,
        weight_decay: float = 0.05,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        grad_clip_norm: float = 1.0,
        muon_momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_eps: float = 1e-7,
        ns_dtype: Literal["auto", "bf16", "fp32"] = "auto",
        rms_scale: float = 0.2,
        w_scale: float = DEFAULT_FP8_W_SCALE,
        stochastic_rounding: bool = True,
        momentum_block_size: int = 256,
        momentum_stochastic_rounding: bool = True,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-7,
        adamw_state_dtype: Literal["fp32", "bf16", "int8", "int4"] = "int8",
        adamw_state_block_size: int = 256,
        adamw_state_stochastic_rounding: bool = True,
        compile_muon_step: bool = False,
        compile_backend: Any | None = None,
        sr_seed: int | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if w_scale <= 0.0 or not math.isfinite(w_scale):
            raise ValueError(f"Invalid w_scale: {w_scale}")
        if momentum_block_size < 16 or (momentum_block_size & (momentum_block_size - 1)) != 0:
            raise ValueError(
                f"momentum_block_size ({momentum_block_size}) must be a power of 2 >= 16."
            )

        self.model = model
        self.grad_clip_norm = float(grad_clip_norm)
        self.muon_momentum = float(muon_momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.ns_eps = float(ns_eps)
        self.ns_dtype_mode = ns_dtype
        self.rms_scale = float(rms_scale)
        self.w_scale = float(w_scale)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.momentum_block_size = int(momentum_block_size)
        self.momentum_stochastic_rounding = bool(momentum_stochastic_rounding)
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_eps = float(normuon_eps)
        self._sr_seed = sr_seed
        self._generators: dict[torch.device, torch.Generator] = {}

        # Telemetry
        self._linear_gnorm_sum: float = 0.0
        self._linear_gnorm_count: int = 0
        self._linear_gnorm_max: float = 0.0
        self._step_count: int = 0

        # Convert all BitLinear / LowRankBitLinear layers to 1-byte FP8 E4M3FN master slots
        first_p = next(model.parameters(), None)
        if first_p is None:
            raise RuntimeError("FP8NorMuonOptimizer received a model with zero parameters.")
        self.device = first_p.device
        self.slots: list[_FP8NorMuonSlot] = []
        self._slot_modules: list[tuple[nn.Module, str, _FP8NorMuonSlot]] = []
        self._convert_module(model, prefix="")
        if not self.slots:
            raise RuntimeError(
                "FP8NorMuonOptimizer found zero BitLinear/LowRankBitLinear modules to convert. "
                "Refusing silent no-op per AGENTS.md."
            )

        # Build persistent zero-copy flat FP8 weight + int8 momentum + mult-16 NS5 super-buckets
        self._build_packed_plan()

        # Collect all remaining non-linear BF16 parameters for baseline BF16MasterAdamW
        non_linear_params: list[nn.Parameter] = []
        seen_ids: set[int] = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"FP8NorMuonOptimizer requires non-linear parameter '{name}' in torch.bfloat16, "
                    f"got {p.dtype}. Refusing silent dtype cast per AGENTS.md."
                )
            seen_ids.add(id(p))
            non_linear_params.append(p)

        # Optional torch.compile(fullgraph=True, dynamic=False) with safe Windows fallback
        self.compile_muon_step_requested = bool(compile_muon_step)
        self.compile_muon_step_active: bool = False
        self.compile_muon_step_backend: str | None = (
            str(compile_backend) if compile_backend is not None else None
        )
        self.compile_muon_step_fallback_reason: str | None = None
        self._compiled_int8_mom_fn: Any | None = None
        self._compiled_ns5_fn: Any | None = None
        self._compiled_fp8_wd_sr_fn: Any | None = None

        if self.compile_muon_step_requested:
            if self._sr_seed is not None:
                self.compile_muon_step_fallback_reason = "deterministic_sr_seed_generator"
            elif compile_backend is not None or _triton_is_available():
                ckwargs: dict[str, Any] = {"fullgraph": True, "dynamic": False}
                if compile_backend is not None:
                    ckwargs["backend"] = compile_backend
                try:
                    self._compiled_int8_mom_fn = torch.compile(
                        _fast_int8_momentum_nesterov_kernel, **ckwargs
                    )
                    self._compiled_ns5_fn = torch.compile(
                        _fast_ns5_normuon_bucket_kernel, **ckwargs
                    )
                    self._compiled_fp8_wd_sr_fn = torch.compile(
                        _fast_fp8_wd_sr_update_kernel, **ckwargs
                    )
                    self.compile_muon_step_active = True
                    if self.compile_muon_step_backend is None:
                        self.compile_muon_step_backend = "inductor"
                except Exception as exc:
                    self.compile_muon_step_active = False
                    self.compile_muon_step_fallback_reason = f"{type(exc).__name__}: {exc}"
            else:
                self.compile_muon_step_fallback_reason = "triton_unavailable"

        # Register non-linear params in torch.optim.Optimizer so LambdaLR drives group[0]["lr"]
        # (if model has zero non-linear params in a tiny unit test, register a 1-elem dummy group)
        defaults = {
            "lr": float(lr),
            "betas": betas,
            "eps": float(eps),
            "weight_decay": float(weight_decay),
        }
        if non_linear_params:
            super().__init__(non_linear_params, defaults)
            self._adamw: BF16MasterAdamW | None = BF16MasterAdamW(
                non_linear_params,
                lr=float(lr),
                betas=betas,
                eps=float(eps),
                weight_decay=float(weight_decay),
                stochastic_rounding=self.stochastic_rounding,
                state_dtype=adamw_state_dtype,
                state_block_size=adamw_state_block_size,
                state_stochastic_rounding=adamw_state_stochastic_rounding,
                sr_seed=sr_seed,
            )
        else:
            dummy = nn.Parameter(torch.zeros(1, device=self.device, dtype=torch.bfloat16))
            super().__init__([dummy], defaults)
            self._adamw = None

        # Attach optimizer reference on model for read-only diagnostics
        setattr(model, "_r4c_fp8_normuon_opt", self)
        model._cached_quant_modules = None  # type: ignore[attr-defined]

    def _convert_module(self, parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, BitLinear):
                if child.weight.dtype != torch.bfloat16:
                    raise TypeError(
                        f"FP8NorMuonOptimizer expects '{full_name}.weight' in torch.bfloat16 "
                        f"before conversion, got {child.weight.dtype}."
                    )
                slot = _FP8NorMuonSlot(
                    f"{full_name}.weight",
                    child.weight,
                    device=child.weight.device,
                    eps=child.eps,
                    is_binary=(child.mode == "1bit"),
                    block_size=self.momentum_block_size,
                    w_scale=self.w_scale,
                )
                wrapped = FP8NorMuonBitLinear(child, slot).to(child.weight.device)
                setattr(parent, child_name, wrapped)
                self.slots.append(slot)
                self._slot_modules.append((wrapped, "w_fp8_storage", slot))
            elif isinstance(child, LowRankBitLinear):
                if child.weight_a.dtype != torch.bfloat16 or child.weight_b.dtype != torch.bfloat16:
                    raise TypeError(
                        f"FP8NorMuonOptimizer expects '{full_name}.weight_{{a,b}}' in torch.bfloat16 "
                        f"before conversion, got ({child.weight_a.dtype}, {child.weight_b.dtype})."
                    )
                slot_a = _FP8NorMuonSlot(
                    f"{full_name}.weight_a",
                    child.weight_a,
                    device=child.weight_a.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.momentum_block_size,
                    w_scale=self.w_scale,
                )
                slot_b = _FP8NorMuonSlot(
                    f"{full_name}.weight_b",
                    child.weight_b,
                    device=child.weight_b.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.momentum_block_size,
                    w_scale=self.w_scale,
                )
                wrapped_lr = FP8NorMuonLowRankBitLinear(child, slot_a, slot_b).to(
                    child.weight_a.device
                )
                setattr(parent, child_name, wrapped_lr)
                self.slots.extend([slot_a, slot_b])
                self._slot_modules.append((wrapped_lr, "w_fp8_storage_a", slot_a))
                self._slot_modules.append((wrapped_lr, "w_fp8_storage_b", slot_b))
            else:
                self._convert_module(child, full_name)

    def _build_packed_plan(self) -> None:
        """Pack all FP8 weights, int8 momenta, and NorMuon v into persistent zero-copy buffers."""
        dev = self.device
        bs = self.momentum_block_size
        tc_align = 16

        # 1. Pack 1-byte FP8 weights & int8 momentum into contiguous flat block-aligned buffers
        self._slot_offsets: list[tuple[int, int, int, int, int]] = []  # (off, padded_n, n, r, c)
        total_padded = 0
        exact_shapes: set[tuple[int, int]] = set()
        for slot in self.slots:
            exact_shapes.add((slot.out_features, slot.in_features))
            self._slot_offsets.append(
                (total_padded, slot.padded_n, slot.n_elems, slot.out_features, slot.in_features)
            )
            total_padded += slot.padded_n

        self._total_padded = total_padded
        self._total_blocks = total_padded // bs
        self._num_exact_shapes = len(exact_shapes)

        # Persistent 1-byte FP8 weight storage (zero-copy sliced into every slot & module buffer!)
        self.w_fp8_flat = torch.zeros(total_padded, device=dev, dtype=torch.uint8)
        # Persistent block-256 int8 momentum + FP32 scale
        self.q_flat = torch.zeros(total_padded, device=dev, dtype=torch.int8)
        self.sc_flat = torch.zeros(self._total_blocks, device=dev, dtype=torch.float32)

        # Bind zero-copy slices back onto every slot & module registered buffer (0 duplicate bytes!)
        for idx, (mod, buf_name, slot) in enumerate(self._slot_modules):
            off, _pn, n_el, _rows, _cols = self._slot_offsets[idx]
            w_view = self.w_fp8_flat[off : off + n_el]
            w_view.copy_(slot.w_storage)
            slot.w_storage = w_view
            mod._buffers[buf_name] = w_view

        # Pre-allocated 0-D scalar tensors (0 Dynamo recompilations & 0 GPU allocator churn)
        self._scalar_inv_bc2 = torch.ones((), device=dev, dtype=torch.float32)
        self._scalar_decay = torch.ones((), device=dev, dtype=torch.float32)
        self._scalar_lr = torch.zeros((), device=dev, dtype=torch.float32)

        # 2. Build FLOP-aware mult-16 Tensor-Core-aligned NS5 + NorMuon super-buckets
        dummy_shapes = [
            torch.empty((s.out_features, s.in_features), device="meta") for s in self.slots
        ]
        bucket_groups = _plan_super_bucket_groups(
            dummy_shapes, align_tc=tc_align, ns_steps=self.ns_steps
        )
        self._super_buckets: list[_FastSuperBucket] = []
        self._ns_dst_views: list[torch.Tensor] = []
        self._ns_src_specs: list[tuple[int, int, int, int, bool]] = []
        self._u_scatter_specs: list[tuple[int, int, int, int]] = []

        for pad_r, pad_c, member_idxs in bucket_groups:
            k_b = len(member_idxs)
            x_buf = torch.zeros((k_b, pad_r, pad_c), device=dev, dtype=torch.float32)
            v_buf = torch.zeros((k_b, 1, pad_c), device=dev, dtype=torch.float32)
            inv_r_vals: list[float] = []
            rms_vals: list[float] = []
            unpack_specs: list[tuple[int, int, int, bool]] = []
            member_shapes: list[tuple[int, int]] = []

            for k_local, s_idx in enumerate(member_idxs):
                off, _pn, n_el, rows, cols = self._slot_offsets[s_idx]
                transposed = rows >= cols
                true_r = cols if transposed else rows
                true_c = rows if transposed else cols

                inv_r_vals.append(1.0 / float(true_r))
                rms_vals.append(muon_rms_scale(rows, cols, rms_target=self.rms_scale))
                unpack_specs.append((k_local, true_r, true_c, transposed))
                member_shapes.append((rows, cols))

                self._ns_dst_views.append(x_buf[k_local, :true_r, :true_c])
                self._ns_src_specs.append((off, n_el, rows, cols, transposed))
                self._u_scatter_specs.append((off, n_el, rows, cols))

            self._super_buckets.append(
                _FastSuperBucket(
                    padded_r=pad_r,
                    padded_c=pad_c,
                    x_buf=x_buf,
                    v_buf=v_buf,
                    inv_r_vec=torch.tensor(inv_r_vals, device=dev, dtype=torch.float32).view(
                        k_b, 1, 1
                    ),
                    rms_scale_vec=torch.tensor(rms_vals, device=dev, dtype=torch.float32).view(
                        k_b, 1, 1
                    ),
                    unpack_specs=unpack_specs,
                    member_shapes=member_shapes,
                )
            )

    def _get_generator(self, device: torch.device) -> torch.Generator | None:
        if self._sr_seed is None:
            return None
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._sr_seed)
            self._generators[device] = gen
        return gen

    def _resolve_ns_dtype(self, device: torch.device) -> torch.dtype:
        if self.ns_dtype_mode == "bf16":
            return torch.bfloat16
        if self.ns_dtype_mode == "fp32":
            return torch.float32
        return torch.bfloat16 if device.type == "cuda" else torch.float32

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        if self._adamw is not None:
            self._adamw.zero_grad(set_to_none=set_to_none)
        for slot in self.slots:
            slot.grad_q = None
            slot.grad_scale = None

    def static_memory_summary(self) -> dict[str, float]:
        """Return exact static training Bytes/Parameter (peak with 1B int8 grad & steady-state)."""
        bs = self.momentum_block_size
        lin_elems = sum(s.n_elems for s in self.slots)
        lin_w_bytes = float(sum(s.n_elems for s in self.slots))  # 1.00 B/p FP8 E4M3FN
        lin_g_bytes = float(
            sum(s.padded_n + 4 * s.num_blocks for s in self.slots)
        )  # 1.016 B/p block-256 int8 grad
        lin_m_bytes = float(
            sum(s.padded_n + 4 * s.num_blocks for s in self.slots)
        )  # 1.016 B/p block-256 int8 momentum
        lin_v_bytes = float(
            sum(4 * max(s.out_features, s.in_features) for s in self.slots)
        )  # ~0.032 B/p long-axis NorMuon v

        lin_peak = lin_w_bytes + lin_g_bytes + lin_m_bytes + lin_v_bytes
        lin_steady = lin_w_bytes + lin_m_bytes + lin_v_bytes

        nonlin_elems = (
            sum(p.numel() for p in self._adamw.param_groups[0]["params"])
            if self._adamw is not None
            else 0
        )
        adamw_state_dt = self._adamw.state_dtype_name if self._adamw is not None else "int8"
        adamw_peak_bpp = estimate_static_bytes_per_param(
            master_dtype="bf16",
            optimizer="adamw_fused",
            optimizer_state_dtype=adamw_state_dt,
            optimizer_state_block_size=bs,
        )
        adamw_steady_bpp = adamw_peak_bpp - 2.0  # excluding transient BF16 grad
        tot_elems = max(1, lin_elems + nonlin_elems)
        full_peak = lin_peak + adamw_peak_bpp * float(nonlin_elems)
        full_steady = lin_steady + adamw_steady_bpp * float(nonlin_elems)

        return {
            "r4c_linear_params": float(lin_elems),
            "r4c_nonlinear_params": float(nonlin_elems),
            "r4c_linear_static_bpp_peak": lin_peak / float(max(1, lin_elems)),
            "r4c_linear_static_bpp_steady": lin_steady / float(max(1, lin_elems)),
            "r4c_full_model_static_bpp_peak": full_peak / float(tot_elems),
            "r4c_full_model_static_bpp_steady": full_steady / float(tot_elems),
            "r4c_linear_static_mb_peak": lin_peak / (1024.0 * 1024.0),
            "r4c_linear_static_mb_steady": lin_steady / (1024.0 * 1024.0),
            "r4c_full_model_static_mb_peak": full_peak / (1024.0 * 1024.0),
        }

    def fast_plan_summary(self) -> dict[str, Any]:
        return {
            "num_slots": len(self.slots),
            "num_exact_shapes": self._num_exact_shapes,
            "num_super_buckets": len(self._super_buckets),
            "bucket_shapes": [
                (sb.x_buf.shape[0], sb.padded_r, sb.padded_c) for sb in self._super_buckets
            ],
            "w_scale": self.w_scale,
            "compile_muon_step_requested": self.compile_muon_step_requested,
            "compile_muon_step_active": self.compile_muon_step_active,
            "compile_muon_step_backend": self.compile_muon_step_backend,
            "compile_muon_step_fallback_reason": self.compile_muon_step_fallback_reason,
        }

    def verify_fp8_invariants(self) -> None:
        if self.w_fp8_flat.dtype != torch.uint8:
            raise AssertionError(f"w_fp8_flat drifted from uint8 to {self.w_fp8_flat.dtype}")
        for slot in self.slots:
            if slot.w_storage.dtype != torch.uint8:
                raise AssertionError(
                    f"FP8 master '{slot.name}' drifted from uint8 to {slot.w_storage.dtype}"
                )

    @torch.no_grad()
    def _step_fp8_normuon(self) -> None:
        dev = self.device
        bs = self.momentum_block_size
        group = self.param_groups[0]
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        decay_factor = 1.0 - lr * weight_decay
        apply_wd = weight_decay != 0.0
        mu = self.muon_momentum
        use_sr = self.stochastic_rounding
        gen = (
            self._get_generator(dev)
            if (use_sr or self.momentum_stochastic_rounding)
            else None
        )
        use_compiled = self.compile_muon_step_active and gen is None
        use_bf16_ns = self._resolve_ns_dtype(dev) == torch.bfloat16

        # 1. Assemble flat block-256 int8 linear grads -> transient FP32, then free per-slot grads!
        g_q_flat = torch.zeros(self._total_padded, device=dev, dtype=torch.int8)
        g_sc_flat = torch.zeros(self._total_blocks, device=dev, dtype=torch.float32)
        q_dsts: list[torch.Tensor] = []
        q_srcs: list[torch.Tensor] = []
        sc_dsts: list[torch.Tensor] = []
        sc_srcs: list[torch.Tensor] = []
        any_grad = False
        for idx, slot in enumerate(self.slots):
            if slot.grad_q is None or slot.grad_scale is None:
                continue
            any_grad = True
            off, pn, _n_el, _r, _c = self._slot_offsets[idx]
            b_off = off // bs
            nb = pn // bs
            q_dsts.append(g_q_flat[off : off + pn])
            q_srcs.append(slot.grad_q)
            sc_dsts.append(g_sc_flat[b_off : b_off + nb])
            sc_srcs.append(slot.grad_scale)
            slot.grad_q = None
            slot.grad_scale = None

        if not any_grad:
            return

        torch._foreach_copy_(q_dsts, q_srcs)
        torch._foreach_copy_(sc_dsts, sc_srcs)

        g_flat_fp32 = _dequantize_grad_int8_block(g_q_flat, g_sc_flat, bs)
        del g_q_flat, g_sc_flat

        # 2. Exact finiteness check + L2 clip across all FP8 linear gradients (AGENTS.md Rule 1)
        lin_gnorm_t = torch.linalg.vector_norm(g_flat_fp32, ord=2.0)
        lin_gnorm = float(lin_gnorm_t.item())
        if not math.isfinite(lin_gnorm):
            raise RuntimeError(
                f"Non-finite (NaN/Inf) linear gradients detected in FP8NorMuonOptimizer: {lin_gnorm}. "
                "Aborting without modifying config per AGENTS.md."
            )
        self._linear_gnorm_sum += lin_gnorm
        self._linear_gnorm_count += 1
        if lin_gnorm > self._linear_gnorm_max:
            self._linear_gnorm_max = lin_gnorm
        if self.grad_clip_norm > 0.0 and lin_gnorm > self.grad_clip_norm:
            g_flat_fp32.mul_(self.grad_clip_norm / (lin_gnorm + 1e-6))

        self._step_count += 1
        step_val = self._step_count
        for slot in self.slots:
            slot.step_count = step_val

        # 3. Single global flat int8+SR momentum EMA + Nesterov
        g_flat_bf16 = g_flat_fp32.to(torch.bfloat16)
        del g_flat_fp32

        def _run_phase1(compiled: bool) -> torch.Tensor:
            if compiled and self._compiled_int8_mom_fn is not None:
                u_fp, new_q, new_sc = self._compiled_int8_mom_fn(
                    g_flat_bf16,
                    self.q_flat,
                    self.sc_flat,
                    block_size=bs,
                    mu=mu,
                    nesterov=self.nesterov,
                    use_state_sr=self.momentum_stochastic_rounding,
                )
                self.q_flat.copy_(new_q)
                self.sc_flat.copy_(new_sc)
                return u_fp
            if gen is None:
                u_fp, new_q, new_sc = _fast_int8_momentum_nesterov_kernel(
                    g_flat_bf16,
                    self.q_flat,
                    self.sc_flat,
                    block_size=bs,
                    mu=mu,
                    nesterov=self.nesterov,
                    use_state_sr=self.momentum_stochastic_rounding,
                )
                self.q_flat.copy_(new_q)
                self.sc_flat.copy_(new_sc)
                return u_fp
            # Generator-seeded eager path (unit tests)
            n_blk = self.sc_flat.shape[0]
            g_fp = g_flat_bf16.float()
            m_fp = (self.q_flat.view(n_blk, bs).float() * self.sc_flat.unsqueeze(1)).view(-1)
            m_fp.mul_(mu).add_(g_fp, alpha=1.0 - mu)
            m_blk = m_fp.view(n_blk, bs)
            new_sc = m_blk.abs().amax(dim=1).clamp_(min=1e-12) / 127.0
            scaled = m_blk / new_sc.unsqueeze(1)
            if self.momentum_stochastic_rounding:
                noise = torch.rand(
                    scaled.shape, device=scaled.device, dtype=torch.float32, generator=gen
                )
                q_f = torch.floor(scaled + noise)
            else:
                q_f = torch.round(scaled)
            self.q_flat.copy_(q_f.clamp_(-127.0, 127.0).to(torch.int8).view(-1))
            self.sc_flat.copy_(new_sc)
            return g_fp.mul(1.0 - mu).add_(m_fp, alpha=mu) if self.nesterov else m_fp

        try:
            u_fp32 = _run_phase1(use_compiled)
        except Exception as exc:
            if not use_compiled:
                raise
            self.compile_muon_step_active = False
            self.compile_muon_step_fallback_reason = f"{type(exc).__name__}: {exc}"
            use_compiled = False
            u_fp32 = _run_phase1(False)
        del g_flat_bf16

        # 4. Gather canonical-oriented Nesterov slices into mult-16 TensorCore super-buckets
        ns_src_views = [
            u_fp32[off : off + n_el].view(rows, cols).t()
            if transposed
            else u_fp32[off : off + n_el].view(rows, cols)
            for off, n_el, rows, cols, transposed in self._ns_src_specs
        ]
        torch._foreach_copy_(self._ns_dst_views, ns_src_views)

        # 5. Run baddbmm NS5 + Long-Axis NorMuon across ~5-7 super-buckets
        bc2 = 1.0 - (self.normuon_beta2 ** step_val)
        inv_bc2_t = self._scalar_inv_bc2.fill_(1.0 / bc2)
        scatter_srcs: list[torch.Tensor] = []

        for sb in self._super_buckets:
            ns_fn = (
                self._compiled_ns5_fn
                if (use_compiled and self._compiled_ns5_fn is not None)
                else _fast_ns5_normuon_bucket_kernel
            )
            try:
                scaled_ortho, v_new = ns_fn(
                    sb.x_buf,
                    sb.v_buf,
                    sb.inv_r_vec,
                    sb.rms_scale_vec,
                    inv_bc2_t,
                    ns_steps=self.ns_steps,
                    ns_eps=self.ns_eps,
                    use_bf16_ns=use_bf16_ns,
                    normuon=True,
                    beta2=self.normuon_beta2,
                    normuon_eps=self.normuon_eps,
                )
            except Exception as exc:
                if not use_compiled:
                    raise
                self.compile_muon_step_active = False
                self.compile_muon_step_fallback_reason = f"{type(exc).__name__}: {exc}"
                use_compiled = False
                scaled_ortho, v_new = _fast_ns5_normuon_bucket_kernel(
                    sb.x_buf,
                    sb.v_buf,
                    sb.inv_r_vec,
                    sb.rms_scale_vec,
                    inv_bc2_t,
                    ns_steps=self.ns_steps,
                    ns_eps=self.ns_eps,
                    use_bf16_ns=use_bf16_ns,
                    normuon=True,
                    beta2=self.normuon_beta2,
                    normuon_eps=self.normuon_eps,
                )
            sb.v_buf.copy_(v_new)
            for k_local, true_r, true_c, transposed in sb.unpack_specs:
                sl = scaled_ortho[k_local, :true_r, :true_c]
                scatter_srcs.append(sl.t() if transposed else sl)

        # Scatter scaled updates back into a flat FP32 delta buffer (reusing u_fp32 storage!)
        u_fp32.zero_()
        u_dst_views = [
            u_fp32[off : off + n_el].view(rows, cols)
            for off, n_el, rows, cols in self._u_scatter_specs
        ]
        torch._foreach_copy_(u_dst_views, scatter_srcs)

        # 6. Single flat FP8 E4M3FN master weight update + exact bitwise IEEE-754 FP8 SR!
        lut_fp32 = _get_fp8_lut(dev)
        decay_t = self._scalar_decay.fill_(decay_factor)
        lr_t = self._scalar_lr.fill_(lr)

        if use_compiled and self._compiled_fp8_wd_sr_fn is not None:
            try:
                w_new_u8 = self._compiled_fp8_wd_sr_fn(
                    self.w_fp8_flat,
                    lut_fp32,
                    u_fp32,
                    decay_t,
                    lr_t,
                    w_scale=self.w_scale,
                    apply_wd=apply_wd,
                    use_sr=use_sr,
                )
            except Exception as exc:
                self.compile_muon_step_active = False
                self.compile_muon_step_fallback_reason = f"{type(exc).__name__}: {exc}"
                w_new_u8 = _fast_fp8_wd_sr_update_kernel(
                    self.w_fp8_flat,
                    lut_fp32,
                    u_fp32,
                    decay_t,
                    lr_t,
                    w_scale=self.w_scale,
                    apply_wd=apply_wd,
                    use_sr=use_sr,
                )
        elif gen is None:
            w_new_u8 = _fast_fp8_wd_sr_update_kernel(
                self.w_fp8_flat,
                lut_fp32,
                u_fp32,
                decay_t,
                lr_t,
                w_scale=self.w_scale,
                apply_wd=apply_wd,
                use_sr=use_sr,
            )
        else:
            w_fp = fp8_e4m3_to_fp32(self.w_fp8_flat, w_scale=self.w_scale)
            if apply_wd:
                w_fp.mul_(decay_factor)
            w_fp.add_(u_fp32, alpha=-lr)
            w_new_u8 = fp32_to_fp8_e4m3_sr(
                w_fp, w_scale=self.w_scale, use_sr=use_sr, generator=gen
            )

        # Zero-copy in-place writeback updates every slot.w_storage & module buffer simultaneously!
        self.w_fp8_flat.copy_(w_new_u8)

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # 1. Step non-linear BF16 parameters via exact baseline BF16MasterAdamW
        if self._adamw is not None:
            pg_src = self.param_groups[0]
            pg_dst = self._adamw.param_groups[0]
            pg_dst["lr"] = float(pg_src["lr"])
            pg_dst["weight_decay"] = float(pg_src["weight_decay"])
            pg_dst["betas"] = pg_src["betas"]
            pg_dst["eps"] = float(pg_src["eps"])
            self._adamw.step()

        # 2. Step all 1-byte FP8 E4M3FN linear layers via Long-Axis NorMuonInt8SR
        self._step_fp8_normuon()
        return loss

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": "r4c_fp8_normuon_int8_v1",
            "step_count": int(self._step_count),
            "w_scale": float(self.w_scale),
            "param_groups": [
                {k: v for k, v in pg.items() if k != "params"} for pg in self.param_groups
            ],
            "adamw_state_dict": self._adamw.state_dict() if self._adamw is not None else None,
            "q_flat": self.q_flat.detach().clone(),
            "sc_flat": self.sc_flat.detach().clone(),
            "v_bufs": [sb.v_buf.detach().clone() for sb in self._super_buckets],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("format") != "r4c_fp8_normuon_int8_v1":
            raise ValueError(
                f"Incompatible state_dict format for FP8NorMuonOptimizer: {state_dict.get('format')!r}"
            )
        self._step_count = int(state_dict["step_count"])
        for slot in self.slots:
            slot.step_count = self._step_count
            slot.grad_q = None
            slot.grad_scale = None

        saved_pgs = state_dict.get("param_groups", [])
        for pg, saved_pg in zip(self.param_groups, saved_pgs):
            for k, v in saved_pg.items():
                if k != "params":
                    pg[k] = v

        adamw_sd = state_dict.get("adamw_state_dict")
        if self._adamw is not None and adamw_sd is not None:
            self._adamw.load_state_dict(adamw_sd)

        self.q_flat.copy_(state_dict["q_flat"].to(device=self.device, dtype=torch.int8))
        self.sc_flat.copy_(state_dict["sc_flat"].to(device=self.device, dtype=torch.float32))
        saved_vs = state_dict.get("v_bufs", [])
        if len(saved_vs) != len(self._super_buckets):
            raise ValueError(
                f"v_bufs count mismatch: expected {len(self._super_buckets)}, got {len(saved_vs)}."
            )
        for sb, sv in zip(self._super_buckets, saved_vs):
            sb.v_buf.copy_(sv.to(device=self.device, dtype=torch.float32))


# ---------------------------------------------------------------------------
# 5. Read-Only Diagnostics (Exact 1:1 Spectral Parity + FP8 Regime Telemetry)
# ---------------------------------------------------------------------------


@torch.no_grad()
def collect_r4c_fp8_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect Low-Rank Collapse, ternary sparsity, balance, and FP8 master weight diagnostics."""
    erank_a_list: list[float] = []
    erank_b_list: list[float] = []
    util_a_list: list[float] = []
    util_b_list: list[float] = []
    prod_util_list: list[float] = []
    cond_a_list: list[float] = []
    cond_b_list: list[float] = []
    frac_zero_a_list: list[float] = []
    frac_zero_b_list: list[float] = []
    frob_ratios: list[float] = []
    absmean_ratios: list[float] = []
    dead_ranks = 0
    total_ranks = 0

    bl_erank_list: list[float] = []
    bl_util_list: list[float] = []
    bl_frac_zero_list: list[float] = []

    fp8_total = 0
    fp8_zero = 0
    fp8_subnormal = 0
    fp8_sat = 0

    def _tally_fp8(u8: torch.Tensor) -> None:
        nonlocal fp8_total, fp8_zero, fp8_subnormal, fp8_sat
        mag = u8 & 0x7F
        fp8_total += int(mag.numel())
        fp8_zero += int((mag == 0).sum().item())
        fp8_subnormal += int(((mag > 0) & (mag < 0x08)).sum().item())
        fp8_sat += int((mag == 0x7E).sum().item())

    for mod in model.modules():
        if isinstance(mod, FP8NorMuonLowRankBitLinear):
            _tally_fp8(mod.slot_a.w_storage)
            _tally_fp8(mod.slot_b.w_storage)
            wa = mod.slot_a.dequant_to_fp32_2d()
            wb = mod.slot_b.dequant_to_fp32_2d()
            codes_a, sa = _ternary_codes_and_scale(wa, eps=mod.eps, is_binary=False)
            codes_b, sb = _ternary_codes_and_scale(wb, eps=mod.eps, is_binary=False)

            ea, ua, ca = effective_singular_rank(codes_a)
            eb, ub, cb = effective_singular_rank(codes_b)
            erank_a_list.append(ea)
            erank_b_list.append(eb)
            util_a_list.append(ua)
            util_b_list.append(ub)
            if math.isfinite(ca):
                cond_a_list.append(ca)
            if math.isfinite(cb):
                cond_b_list.append(cb)
            prod_util_list.append(_composed_lowrank_product_util(codes_a, codes_b))

            frac_zero_a_list.append(float((codes_a == 0.0).float().mean().item()))
            frac_zero_b_list.append(float((codes_b == 0.0).float().mean().item()))

            row_dead_a = codes_a.abs().sum(dim=1) == 0.0
            col_dead_b = codes_b.abs().sum(dim=0) == 0.0
            dead_ranks += int((row_dead_a | col_dead_b).sum().item())
            total_ranks += int(wa.shape[0])

            frob_ratios.append(float(wa.norm().item()) / max(float(wb.norm().item()), 1e-12))
            absmean_ratios.append(float(sa.item()) / max(float(sb.item()), 1e-12))
        elif isinstance(mod, FP8NorMuonBitLinear):
            _tally_fp8(mod.slot.w_storage)
            w = mod.slot.dequant_to_fp32_2d()
            codes, _ = _ternary_codes_and_scale(w, eps=mod.eps, is_binary=(mod.mode == "1bit"))
            ew, uw, _ = effective_singular_rank(codes)
            bl_erank_list.append(ew)
            bl_util_list.append(uw)
            bl_frac_zero_list.append(float((codes == 0.0).float().mean().item()))

    def _mean(vals: list[float]) -> float:
        return float(sum(vals) / len(vals)) if vals else 0.0

    def _median(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        mid = len(s) // 2
        return float(s[mid]) if len(s) % 2 == 1 else float(0.5 * (s[mid - 1] + s[mid]))

    all_utils = util_a_list + util_b_list
    all_frac_zero = frac_zero_a_list + frac_zero_b_list + bl_frac_zero_list

    diag: dict[str, float] = {
        "lowrank_erank_a_mean": _mean(erank_a_list),
        "lowrank_erank_b_mean": _mean(erank_b_list),
        "lowrank_rank_util_a_mean": _mean(util_a_list),
        "lowrank_rank_util_b_mean": _mean(util_b_list),
        "lowrank_rank_util_min": float(min(all_utils)) if all_utils else 0.0,
        "lowrank_product_rank_util_mean": _mean(prod_util_list),
        "lowrank_dead_rank_frac": float(dead_ranks / total_ranks) if total_ranks > 0 else 0.0,
        "lowrank_frac_zero_a": _mean(frac_zero_a_list),
        "lowrank_frac_zero_b": _mean(frac_zero_b_list),
        "bitlinear_erank_mean": _mean(bl_erank_list),
        "bitlinear_rank_util_mean": _mean(bl_util_list),
        "bitlinear_frac_zero": _mean(bl_frac_zero_list),
        "ternary_frac_zero_mean": _mean(all_frac_zero),
        "lowrank_frob_ratio_mean": _mean(frob_ratios),
        "lowrank_absmean_ratio_mean": _mean(absmean_ratios),
        "lowrank_cond_a_median": _median(cond_a_list),
        "lowrank_cond_b_median": _median(cond_b_list),
        "r4c_fp8_zero_frac": float(fp8_zero / max(1, fp8_total)),
        "r4c_fp8_subnormal_frac": float(fp8_subnormal / max(1, fp8_total)),
        "r4c_fp8_sat_frac": float(fp8_sat / max(1, fp8_total)),
    }

    opt: FP8NorMuonOptimizer | None = getattr(model, "_r4c_fp8_normuon_opt", None)
    if opt is not None:
        diag.update(opt.static_memory_summary())
        diag["r4c_fp8_w_scale"] = float(opt.w_scale)
        diag["r4c_num_super_buckets"] = float(len(opt._super_buckets))
        diag["r4c_compile_active"] = 1.0 if opt.compile_muon_step_active else 0.0
        diag["r4c_linear_gnorm_mean"] = (
            float(opt._linear_gnorm_sum / opt._linear_gnorm_count)
            if opt._linear_gnorm_count > 0
            else 0.0
        )
        diag["r4c_linear_gnorm_max"] = float(opt._linear_gnorm_max)
    return diag


# ---------------------------------------------------------------------------
# 6. ExperimentSpec Registration (Strict Isolation, 0 Extra Inference Bytes)
# ---------------------------------------------------------------------------


def _patch_r4c_metadata(model: nn.Module, cfg: Any | None = None) -> dict[str, Any]:
    """Read-only pre-conversion metadata audit (preserves exact 51.2634 MiB packed audit)."""
    muon_params, adamw_params, pairs = partition_muon_parameters(model)
    bs = (
        int(cfg.precision.optimizer_state_block_size)
        if (cfg is not None and hasattr(cfg, "precision"))
        else 256
    )
    adamw_dt = (
        str(cfg.precision.optimizer_state_dtype)
        if (cfg is not None and hasattr(cfg, "precision"))
        else "int8"
    )
    lin_elems = sum(p.numel() for p in muon_params)
    nonlin_elems = sum(p.numel() for p in adamw_params)
    lin_peak_bytes = 0.0
    lin_steady_bytes = 0.0
    for p in muon_params:
        n = p.numel()
        pn = ((n + bs - 1) // bs) * bs
        nb = pn // bs
        w_b = float(n)
        g_b = float(pn + 4 * nb)
        m_b = float(pn + 4 * nb)
        v_b = float(4 * max(int(p.shape[0]), int(p.shape[1])))
        lin_peak_bytes += w_b + g_b + m_b + v_b
        lin_steady_bytes += w_b + m_b + v_b
    adamw_bpp = estimate_static_bytes_per_param(
        master_dtype="bf16",
        optimizer="adamw_fused",
        optimizer_state_dtype=adamw_dt,
        optimizer_state_block_size=bs,
    )
    tot_elems = max(1, lin_elems + nonlin_elems)
    return {
        "r4c_variant": "r4c_fp8_normuon_int8",
        "r4c_fp8_w_scale": DEFAULT_FP8_W_SCALE,
        "r4c_linear_slots": len(muon_params),
        "r4c_lowrank_pairs": len(pairs),
        "r4c_nonlinear_tensors": len(adamw_params),
        "r4c_linear_static_bpp_peak": round(lin_peak_bytes / float(max(1, lin_elems)), 4),
        "r4c_linear_static_bpp_steady": round(lin_steady_bytes / float(max(1, lin_elems)), 4),
        "r4c_full_model_static_bpp_peak": round(
            (lin_peak_bytes + adamw_bpp * float(nonlin_elems)) / float(tot_elems), 4
        ),
        "extra_inference_bytes": 0,
    }


def build_r4c_fp8_normuon_optimizer(
    model: nn.Module,
    cfg: Any,
    *,
    w_scale: float = DEFAULT_FP8_W_SCALE,
    compile_muon_step: bool = True,
    compile_backend: Any | None = None,
    sr_seed: int | None = None,
) -> FP8NorMuonOptimizer:
    """Build ``r4c_fp8_normuon_int8`` optimizer strictly matching config hyperparameters."""
    master_dtype = str(cfg.precision.master_dtype)
    if master_dtype != "bf16":
        raise RuntimeError(
            f"r4c_fp8_normuon_int8 expects base precision.master_dtype='bf16', got '{master_dtype}'. "
            "Refusing silent precision fallback per AGENTS.md."
        )
    return FP8NorMuonOptimizer(
        model,
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
        betas=tuple(float(b) for b in cfg.training.betas),  # type: ignore[arg-type]
        grad_clip_norm=float(getattr(cfg.training, "grad_clip_norm", 1.0)),
        muon_momentum=0.95,
        nesterov=True,
        ns_steps=5,
        ns_eps=1e-7,
        ns_dtype="auto",
        rms_scale=0.2,
        w_scale=w_scale,
        stochastic_rounding=bool(cfg.precision.stochastic_rounding),
        momentum_block_size=int(cfg.precision.optimizer_state_block_size),
        momentum_stochastic_rounding=bool(cfg.precision.optimizer_state_stochastic_rounding),
        normuon_beta2=0.95,
        normuon_eps=1e-7,
        adamw_state_dtype=str(cfg.precision.optimizer_state_dtype),  # type: ignore[arg-type]
        adamw_state_block_size=int(cfg.precision.optimizer_state_block_size),
        adamw_state_stochastic_rounding=bool(cfg.precision.optimizer_state_stochastic_rounding),
        compile_muon_step=compile_muon_step,
        compile_backend=compile_backend,
        sr_seed=sr_seed,
    )


def get_experiments() -> dict[str, ExperimentSpec]:
    """Return Round-4 Track 4C FP8 E4M3FN + NorMuonInt8SR ExperimentSpec."""
    spec = ExperimentSpec(
        name="r4c_fp8_normuon_int8",
        track=TRACK_NAME,
        description=(
            "Ultra-Low-VRAM FP8 E4M3FN Master Weights (1 B/p, exact bitwise IEEE-754 SR, "
            "w_scale=0.125) + block-256 int8 linear grads + Long-Axis NorMuonInt8SR "
            "(~3.06 B/p linear peak / ~2.05 B/p steady, 0 extra inference bytes)."
        ),
        patch_model=_patch_r4c_metadata,
        build_optimizer=lambda model, cfg: build_r4c_fp8_normuon_optimizer(
            model, cfg, w_scale=DEFAULT_FP8_W_SCALE, compile_muon_step=True, sr_seed=None
        ),
        compute_loss=None,
        collect_diagnostics=collect_r4c_fp8_diagnostics,
        needs_logits=False,
    )
    return {spec.name: spec}


EXPERIMENTS: dict[str, ExperimentSpec] = get_experiments()
