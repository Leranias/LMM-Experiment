"""Low-precision training optimizer with exact IEEE-754 FP32 -> BF16 Stochastic Rounding
and Phase 2 block-wise 8-bit optimizer states (~6.03 Bytes/Parameter static).

Phase 1 (BF16 Master Weights + Stochastic Rounding -> 12.0 B/param):
- Eliminates persistent FP32 master weights: model parameters and gradients live purely in BF16.
- Computes decoupled AdamW updates transiently in FP32 registers and writes back to BF16 using
  exact unbiased bit-level IEEE-754 stochastic rounding (or RNE for control runs).

Phase 2 (Block-wise 8-bit Optimizer States -> ~6.03 B/param):
- First moment m_t: symmetric block-wise int8 [-127, 127] with FP32 per-block scale (block_size=256).
- Second moment v_t: unsigned block-wise uint8 [0, 255] storing sqrt(v_t) (quadratic grid giving
  65,025:1 dynamic range in v_t and 0.39% resolution near v_max) with FP32 per-block scale and
  a 1-LSB positive floor (q_v >= 1 whenever sqrt(v_t) > 0) to prevent AdamW 1/eps explosions.
- Bucketed <= 4M-element chunk execution using torch._foreach_copy_ (~2.9x faster than per-tensor
  eager Python loops on Windows CUDA without requiring Triton, with bounded transient VRAM).
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Iterable
from typing import Any, Literal

import torch

from src.model.cuda_kernels import (
    MultiTensorAdamWWorkspace,
    cuda_bf16_sr_int4_adamw_inplace,
    cuda_bf16_sr_int4_adamw_multi_inplace,
    cuda_bf16_sr_int8_adamw_inplace,
    cuda_bf16_sr_int8_adamw_multi_inplace,
    cuda_kernels_available,
)
from src.model.triton_kernels import run_triton_bf16_sr_int8_adamw_chunk

ALLOWED_STATE_DTYPES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "int4": torch.uint8,
}

# Cap transient FP32 workspace to <= 4M elements (~64-80 MiB even for 1B+ models)
_DEFAULT_BUCKET_ELEMS = 4_194_304


def _triton_is_available() -> bool:
    """Return True if Triton is installed (available on Linux/Colab CUDA for Inductor fusion)."""
    return importlib.util.find_spec("triton") is not None


@torch.no_grad()
def stochastic_round_fp32_to_bf16(
    x_fp32: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Unbiased IEEE-754 bit-level stochastic rounding from FP32 to BF16.

    BF16 shares the exact sign bit (bit 31), 8 exponent bits (bits 30..23), and upper 7 mantissa
    bits (bits 22..16) of FP32, truncating only the lower 16 mantissa bits (bits 15..0).
    Adding a uniform 16-bit integer r in [0, 65535] to the int32 bit pattern before masking off
    the lower 16 bits carries into bit 16 with exact probability (bits & 0xFFFF) / 65536:
      - Unbiased expectation E[SR(x)] == x for both positive and negative numbers.
      - Automatically handles carry across power-of-2 exponent boundaries.
      - Exact BF16 grid points (lower 16 bits == 0) have carry probability 0 (zero perturbation).
      - Preserves +/-0.0 and +/-Inf.
    """
    if x_fp32.dtype != torch.float32:
        raise TypeError(
            f"stochastic_round_fp32_to_bf16 expects torch.float32 input, got {x_fp32.dtype}."
        )
    x_contig = x_fp32.contiguous()
    bits = x_contig.view(torch.int32)
    rand_16 = torch.randint(
        0,
        65536,
        bits.shape,
        device=bits.device,
        dtype=torch.int32,
        generator=generator,
    )
    rounded_bits = (bits + rand_16) & -65536  # -65536 == 0xFFFF0000 in two's complement int32
    return rounded_bits.view(torch.float32).to(torch.bfloat16)


@torch.no_grad()
def quantize_first_moment_int8(
    m_fp32: torch.Tensor,
    block_size: int = 256,
    *,
    stochastic_rounding: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric block-wise int8 quantization [-127, 127] with FP32 per-block scale.

    When stochastic_rounding=True, uses unbiased floor(scaled + U[0, 1)) rounding so tiny
    sub-LSB momenta (< 0.5 / 127 of block absmax, e.g. in sparse embeddings/Engram tables)
    never deterministically underflow to 0 while keeping exact integer grid points unperturbed.
    """
    flat = m_fp32.contiguous().view(-1)
    n = flat.numel()
    padded_n = ((n + block_size - 1) // block_size) * block_size
    if padded_n != n:
        buf = torch.zeros(padded_n, device=flat.device, dtype=torch.float32)
        buf[:n].copy_(flat)
    else:
        buf = flat
    blk = buf.view(-1, block_size)
    scale = blk.abs().amax(dim=1).clamp_(min=1e-12).div_(127.0)
    scaled = blk / scale.unsqueeze(1)
    if stochastic_rounding:
        noise = torch.rand(
            scaled.shape, device=scaled.device, dtype=torch.float32, generator=generator
        )
        q_f = torch.floor(scaled + noise)
    else:
        q_f = torch.round(scaled)
    q = q_f.clamp_(-127.0, 127.0).to(torch.int8)
    return q.view(-1), scale


@torch.no_grad()
def dequantize_first_moment_int8(
    q_m: torch.Tensor, scale: torch.Tensor, block_size: int = 256
) -> torch.Tensor:
    """Dequantize block-wise int8 first moment back to flat FP32."""
    return (q_m.view(-1, block_size).float() * scale.unsqueeze(1)).view(-1)


@torch.no_grad()
def quantize_second_moment_sqrt_uint8(
    v_fp32: torch.Tensor, block_size: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise uint8 quantization of sqrt(v_t) with FP32 scale and 1-LSB positive floor.

    Storing s_t = sqrt(v_t) in uint8 [0, 255] spans 65,025:1 dynamic range in v_t with 0.39%
    top-end resolution. Any strictly positive s_t > 0 is floored to q >= 1 so active weights
    never collapse to v_t = 0 and trigger 1/eps AdamW denominator explosions.
    """
    flat = v_fp32.contiguous().view(-1).clamp(min=0.0)
    n = flat.numel()
    padded_n = ((n + block_size - 1) // block_size) * block_size
    if padded_n != n:
        buf = torch.zeros(padded_n, device=flat.device, dtype=torch.float32)
        buf[:n].copy_(flat)
    else:
        buf = flat
    s_blk = buf.sqrt().view(-1, block_size)
    scale = s_blk.amax(dim=1).clamp_(min=1e-12).div_(255.0)
    q_f = torch.round(s_blk / scale.unsqueeze(1)).clamp_(0.0, 255.0)
    q_f = torch.where(s_blk > 0.0, q_f.clamp(min=1.0), q_f)
    return q_f.to(torch.uint8).view(-1), scale


@torch.no_grad()
def dequantize_second_moment_sqrt_uint8(
    q_v: torch.Tensor, scale: torch.Tensor, block_size: int = 256
) -> torch.Tensor:
    """Dequantize block-wise uint8 sqrt(v_t) back to flat FP32 v_t = s_t^2."""
    s_fp = q_v.view(-1, block_size).float() * scale.unsqueeze(1)
    return s_fp.square_().view(-1)


def estimate_static_bytes_per_param(
    *,
    master_dtype: str,
    optimizer: str,
    optimizer_state_dtype: str = "fp32",
    optimizer_state_block_size: int = 256,
    in_backward_step: bool = False,
) -> float:
    """Return theoretical static training memory in Bytes/Parameter (weights + grads + Adam states)."""
    if master_dtype == "fp8_e4m3":
        weight_bytes = 1.0
        grad_bytes = 0.0 if in_backward_step else 2.0
        state_bytes = 1.0 + (8.0 / float(max(1, optimizer_state_block_size)))
        return weight_bytes + grad_bytes + state_bytes

    weight_bytes = 4.0 if master_dtype == "fp32" else 2.0
    grad_bytes = 0.0 if in_backward_step else (4.0 if master_dtype == "fp32" else 2.0)
    if optimizer == "adamw8bit":
        state_bytes = 2.0  # 1B m_t + 1B v_t
    elif master_dtype == "bf16":
        if optimizer_state_dtype == "int4":
            # 0.5B packed int4 m_t + 0.5B packed uint4 v_t^(1/4) + 2 x 4B FP32 scales per block
            state_bytes = 1.0 + (8.0 / float(max(1, optimizer_state_block_size)))
        elif optimizer_state_dtype == "int8":
            # 1B int8 m_t + 1B uint8 sqrt(v_t) + 2 x 4B FP32 scales per block
            state_bytes = 2.0 + (8.0 / float(max(1, optimizer_state_block_size)))
        elif optimizer_state_dtype == "bf16":
            state_bytes = 4.0
        else:
            state_bytes = 8.0
    else:
        state_bytes = 8.0  # 4B m_t + 4B v_t in FP32 AdamW
    return weight_bytes + grad_bytes + state_bytes


@torch.no_grad()
def _compute_int8_chunk(
    w_chunk: torch.Tensor,
    g_chunk: torch.Tensor,
    m_q_chunk: torch.Tensor,
    m_sc_chunk: torch.Tensor,
    v_q_chunk: torch.Tensor,
    v_sc_chunk: torch.Tensor,
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    use_sr: bool,
    use_state_sr: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure functional, Dynamo-fullgraph-safe block-wise 8-bit AdamW + BF16 SR chunk update.

    Returns (w_new_bf16, m_q_new_int8, m_sc_new_fp32, v_q_new_uint8, v_sc_new_fp32).
    """
    nb = m_sc_chunk.shape[0]
    g_fp = g_chunk.float()

    # 1. Dequantize m_t (int8 linear) & v_t = (uint8 sqrt(v_t))^2 in FP32 registers
    m_fp = (m_q_chunk.view(nb, block_size).float() * m_sc_chunk.unsqueeze(1)).view(-1)
    v_fp = (v_q_chunk.view(nb, block_size).float() * v_sc_chunk.unsqueeze(1)).square().view(-1)

    # 2. Exact FP32 decoupled AdamW moment updates
    m_fp = m_fp * beta1 + g_fp * (1.0 - beta1)
    v_fp = v_fp * beta2 + (g_fp * g_fp) * (1.0 - beta2)

    # 3. Re-quantize m_t -> symmetric int8 [-127, 127] with FP32 block scale (optional SR)
    m_blk = m_fp.view(nb, block_size)
    new_m_sc = m_blk.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    m_scaled = m_blk / new_m_sc.unsqueeze(1)
    if use_state_sr:
        m_noise = torch.rand(m_scaled.shape, device=m_scaled.device, dtype=torch.float32)
        q_m_f = torch.floor(m_scaled + m_noise)
    else:
        q_m_f = torch.round(m_scaled)
    q_m = q_m_f.clamp(-127.0, 127.0).to(torch.int8).view(-1)

    # 4. Re-quantize s_new = sqrt(v_t) -> uint8 [0, 255] with 1-LSB positive floor
    s_new = v_fp.sqrt()
    s_blk = s_new.view(nb, block_size)
    new_v_sc = s_blk.amax(dim=1).clamp(min=1e-12) / 255.0
    q_v_f = torch.round(s_blk / new_v_sc.unsqueeze(1)).clamp(0.0, 255.0)
    q_v_f = torch.where(s_blk > 0.0, q_v_f.clamp(min=1.0), q_v_f)
    q_v = q_v_f.to(torch.uint8).view(-1)

    # 5. Weight update in FP32 registers using fresh moments -> SR or RNE into BF16
    denom = s_new * inv_sqrt_bc2 + eps
    w_fp = w_chunk.float()
    if weight_decay != 0.0:
        w_fp = w_fp * decay_factor
    w_fp = w_fp - step_size * (m_fp / denom)

    if use_sr:
        bits = w_fp.contiguous().view(torch.int32)
        rand_16 = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32)
        w_new = ((bits + rand_16) & -65536).view(torch.float32).to(torch.bfloat16)
    else:
        w_new = w_fp.to(torch.bfloat16)

    return w_new, q_m, new_m_sc, q_v, new_v_sc


@torch.no_grad()
def _update_int8_chunk_inplace(
    w_chunk: torch.Tensor,
    g_chunk: torch.Tensor,
    m_q_chunk: torch.Tensor,
    m_sc_chunk: torch.Tensor,
    v_q_chunk: torch.Tensor,
    v_sc_chunk: torch.Tensor,
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    use_sr: bool,
    use_state_sr: bool,
    generator: torch.Generator | None,
    compiled_compute_fn: Any | None = None,
) -> None:
    """Vectorized in-place block-wise 8-bit AdamW + BF16 SR update on a flat block-aligned chunk."""
    if compiled_compute_fn is not None and generator is None:
        w_new, q_m, new_m_sc, q_v, new_v_sc = compiled_compute_fn(
            w_chunk,
            g_chunk,
            m_q_chunk,
            m_sc_chunk,
            v_q_chunk,
            v_sc_chunk,
            block_size=block_size,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            decay_factor=decay_factor,
            step_size=step_size,
            inv_sqrt_bc2=inv_sqrt_bc2,
            use_sr=use_sr,
            use_state_sr=use_state_sr,
        )
        w_chunk.copy_(w_new)
        m_q_chunk.copy_(q_m)
        m_sc_chunk.copy_(new_m_sc)
        v_q_chunk.copy_(q_v)
        v_sc_chunk.copy_(new_v_sc)
        return

    nb = m_sc_chunk.numel()
    g_fp = g_chunk.float()

    # 1. Dequantize m_t (int8 linear) & v_t = (uint8 sqrt(v_t))^2 in FP32 registers
    m_fp = m_q_chunk.view(nb, block_size).float().mul_(m_sc_chunk.unsqueeze(1)).view(-1)
    v_fp = (
        v_q_chunk.view(nb, block_size)
        .float()
        .mul_(v_sc_chunk.unsqueeze(1))
        .square_()
        .view(-1)
    )

    # 2. Exact FP32 decoupled AdamW moment updates
    m_fp.mul_(beta1).add_(g_fp, alpha=1.0 - beta1)
    v_fp.mul_(beta2).addcmul_(g_fp, g_fp, value=1.0 - beta2)

    # 3. Re-quantize m_t -> symmetric int8 [-127, 127] with FP32 block scale (optional SR)
    m_blk = m_fp.view(nb, block_size)
    new_m_sc = m_blk.abs().amax(dim=1).clamp_(min=1e-12).div_(127.0)
    m_sc_chunk.copy_(new_m_sc)
    m_scaled = m_blk / new_m_sc.unsqueeze(1)
    if use_state_sr:
        m_noise = torch.rand(
            m_scaled.shape, device=m_scaled.device, dtype=torch.float32, generator=generator
        )
        q_m_f = torch.floor(m_scaled + m_noise)
    else:
        q_m_f = torch.round(m_scaled)
    q_m = q_m_f.clamp_(-127.0, 127.0).to(torch.int8)
    m_q_chunk.copy_(q_m.view(-1))

    # 4. Re-quantize s_new = sqrt(v_t) -> uint8 [0, 255] with 1-LSB positive floor
    s_new = v_fp.sqrt()
    s_blk = s_new.view(nb, block_size)
    new_v_sc = s_blk.amax(dim=1).clamp_(min=1e-12).div_(255.0)
    v_sc_chunk.copy_(new_v_sc)
    q_v_f = torch.round(s_blk / new_v_sc.unsqueeze(1)).clamp_(0.0, 255.0)
    q_v_f = torch.where(s_blk > 0.0, q_v_f.clamp(min=1.0), q_v_f)
    v_q_chunk.copy_(q_v_f.to(torch.uint8).view(-1))

    # 5. Weight update in FP32 registers using fresh moments -> SR or RNE into BF16
    denom = s_new.mul_(inv_sqrt_bc2).add_(eps)
    w_fp = w_chunk.float()
    if weight_decay != 0.0:
        w_fp.mul_(decay_factor)
    w_fp.addcdiv_(m_fp, denom, value=-step_size)

    if use_sr:
        w_chunk.copy_(stochastic_round_fp32_to_bf16(w_fp, generator=generator))
    else:
        w_chunk.copy_(w_fp.to(torch.bfloat16))


@torch.no_grad()
def _update_int4_chunk_inplace(
    w_chunk: torch.Tensor,
    g_chunk: torch.Tensor,
    m_q_packed: torch.Tensor,
    m_sc_chunk: torch.Tensor,
    v_q_packed: torch.Tensor,
    v_sc_chunk: torch.Tensor,
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    use_sr: bool,
    use_state_sr: bool,
    generator: torch.Generator | None,
) -> None:
    """Pure-PyTorch fallback for block-wise 4-bit AdamW (signed int4 m_t + 4th-root uint4 v_t) + BF16 SR."""
    nb = m_sc_chunk.numel()
    padded_n = nb * block_size
    n = w_chunk.numel()

    # Unpack 2 nibbles/byte -> flat FP32 m_t & v_t = (r_t)^4
    m_lo = (m_q_packed & 0x0F).to(torch.int16) - 8
    m_hi = ((m_q_packed >> 4) & 0x0F).to(torch.int16) - 8
    m_q_full = torch.stack([m_lo, m_hi], dim=-1).view(nb, block_size).float()
    m_fp = (m_q_full * m_sc_chunk.unsqueeze(1)).view(-1)

    v_lo = (v_q_packed & 0x0F).to(torch.int16)
    v_hi = ((v_q_packed >> 4) & 0x0F).to(torch.int16)
    r_old = torch.stack([v_lo, v_hi], dim=-1).view(nb, block_size).float() * v_sc_chunk.unsqueeze(1)
    v_fp = r_old.square().square().view(-1)

    if n == padded_n:
        g_fp = g_chunk.float()
    else:
        g_fp = torch.zeros(padded_n, device=w_chunk.device, dtype=torch.float32)
        g_fp[:n].copy_(g_chunk.float())

    m_fp.mul_(beta1).add_(g_fp, alpha=1.0 - beta1)
    v_fp.mul_(beta2).addcmul_(g_fp, g_fp, value=1.0 - beta2)
    if n < padded_n:
        m_fp[n:] = 0.0
        v_fp[n:] = 0.0

    # Requantize m_t -> signed int4 [-7..+7] shifted by +8 -> [1..15]
    m_blk = m_fp.view(nb, block_size)
    new_m_sc = m_blk.abs().amax(dim=1).clamp_(min=1e-12).div_(7.0)
    m_sc_chunk.copy_(new_m_sc)
    m_scaled = m_blk / new_m_sc.unsqueeze(1)
    if use_state_sr:
        noise = torch.rand(m_scaled.shape, device=m_scaled.device, dtype=torch.float32, generator=generator)
        q_m = torch.floor(m_scaled + noise)
    else:
        q_m = torch.round(m_scaled)
    u_m = (q_m.clamp_(-7.0, 7.0).to(torch.int8) + 8).to(torch.uint8).view(-1, 2)
    m_q_packed.copy_(u_m[:, 0] | (u_m[:, 1] << 4))

    # Requantize r_new = v_t^(1/4) -> uint4 [0..15] with 1-LSB positive floor
    s_new = v_fp.clamp(min=0.0).sqrt()
    r_new = s_new.sqrt()
    r_blk = r_new.view(nb, block_size)
    new_v_sc = r_blk.amax(dim=1).clamp_(min=1e-12).div_(15.0)
    v_sc_chunk.copy_(new_v_sc)
    q_v = torch.round(r_blk / new_v_sc.unsqueeze(1)).clamp_(0.0, 15.0)
    q_v = torch.where(r_blk > 0.0, q_v.clamp(min=1.0), q_v).to(torch.uint8).view(-1, 2)
    v_q_packed.copy_(q_v[:, 0] | (q_v[:, 1] << 4))

    # Weight update in FP32 -> BF16 (SR or RNE)
    denom = s_new[:n].mul_(inv_sqrt_bc2).add_(eps)
    w_fp = w_chunk.float()
    if weight_decay != 0.0:
        w_fp.mul_(decay_factor)
    w_fp.addcdiv_(m_fp[:n], denom, value=-step_size)
    if use_sr:
        w_chunk.copy_(stochastic_round_fp32_to_bf16(w_fp, generator=generator))
    else:
        w_chunk.copy_(w_fp.to(torch.bfloat16))


class BF16MasterAdamW(torch.optim.Optimizer):
    """Decoupled AdamW operating directly on BF16 master weights with optional Stochastic Rounding
    and FP32, BF16, or block-wise 8-bit (int8/uint8) optimizer moment states.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        *,
        stochastic_rounding: bool = True,
        state_dtype: Literal["fp32", "bf16", "int8", "int4"] = "fp32",
        state_block_size: int = 256,
        state_stochastic_rounding: bool = False,
        bucket_max_elems: int = _DEFAULT_BUCKET_ELEMS,
        sr_seed: int | None = None,
        compile_step: bool = False,
        compile_backend: Any | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid betas: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if state_dtype not in ALLOWED_STATE_DTYPES:
            raise ValueError(
                f"Invalid state_dtype='{state_dtype}'. Allowed: {sorted(ALLOWED_STATE_DTYPES)}"
            )
        if state_stochastic_rounding and state_dtype == "fp32":
            raise ValueError(
                "state_stochastic_rounding=True requires state_dtype in ('int8', 'int4', 'bf16')."
            )
        if state_block_size < 16 or (state_block_size & (state_block_size - 1)) != 0:
            raise ValueError(
                f"state_block_size ({state_block_size}) must be a power of 2 >= 16 (e.g. 256, 512, 2048)."
            )
        if bucket_max_elems < state_block_size:
            raise ValueError(
                f"bucket_max_elems ({bucket_max_elems}) must be >= state_block_size ({state_block_size})."
            )

        self.stochastic_rounding = bool(stochastic_rounding)
        self.state_dtype_name = state_dtype
        self.state_torch_dtype = ALLOWED_STATE_DTYPES[state_dtype]
        self.state_block_size = int(state_block_size)
        self.state_stochastic_rounding = bool(state_stochastic_rounding)
        # Align bucket size down to a multiple of state_block_size
        self.bucket_max_elems = (int(bucket_max_elems) // self.state_block_size) * self.state_block_size
        self._sr_seed = sr_seed
        self._generators: dict[torch.device, torch.Generator] = {}
        self._multi_tensor_workspaces: dict[
            tuple[int, torch.device, str, int], MultiTensorAdamWWorkspace
        ] = {}

        # Optional fullgraph dynamic-shape torch.compile fusion on pure functional _compute_int8_chunk.
        # When an explicit `compile_backend` is passed (e.g. unit tests with "aot_eager"), honor the
        # compiled chunk path. Otherwise (`compile_backend is None`), prefer the 1-launch batched
        # native CUDA kernel whenever CUDA kernels are available rather than falling back to the
        # bucketed `_foreach_copy_` path.
        self.compile_step_requested = bool(compile_step)
        self._force_compiled_step = bool(compile_step and compile_backend is not None)
        self.compile_step_active = False
        self._compiled_compute_fn: Any | None = None
        if self.compile_step_requested and self.state_dtype_name == "int8" and sr_seed is None:
            can_compile = (compile_backend is not None) or (
                _triton_is_available() and not cuda_kernels_available()
            )
            if can_compile:
                compile_kwargs: dict[str, Any] = {"fullgraph": True, "dynamic": True}
                if compile_backend is not None:
                    compile_kwargs["backend"] = compile_backend
                self._compiled_compute_fn = torch.compile(_compute_int8_chunk, **compile_kwargs)
                self.compile_step_active = True

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    def _get_generator(self, device: torch.device) -> torch.Generator | None:
        if self._sr_seed is None:
            return None
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self._sr_seed)
            self._generators[device] = gen
        return gen

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state while preserving exact state dtypes (int8/uint8/fp32/bf16).

        Prevents PyTorch's base Optimizer.load_state_dict() from silently casting FP32 moments,
        FP32 block scales, or int8/uint8 quantized state buffers to param.dtype (BF16).
        """
        orig_states: dict[Any, dict[str, Any]] = {}
        for k, v in state_dict.get("state", {}).items():
            if isinstance(v, dict):
                orig_states[k] = {
                    sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
        super().load_state_dict(state_dict)

        int8_expected_dtypes: dict[str, torch.dtype] = {
            "exp_avg_q": torch.int8,
            "exp_avg_sq_q": torch.uint8,
            "exp_avg_scale": torch.float32,
            "exp_avg_sq_scale": torch.float32,
        }
        int4_expected_dtypes: dict[str, torch.dtype] = {
            "exp_avg_q": torch.uint8,
            "exp_avg_sq_q": torch.uint8,
            "exp_avg_scale": torch.float32,
            "exp_avg_sq_scale": torch.float32,
        }

        saved_groups = state_dict.get("param_groups", [])
        for group, saved_group in zip(self.param_groups, saved_groups):
            for p, p_id in zip(group["params"], saved_group["params"]):
                if p_id not in orig_states or p not in self.state:
                    continue
                for sk, sv in orig_states[p_id].items():
                    if not isinstance(sv, torch.Tensor):
                        continue
                    if self.state_dtype_name == "int8" and sk in int8_expected_dtypes:
                        self.state[p][sk] = sv.to(
                            device=p.device, dtype=int8_expected_dtypes[sk]
                        ).contiguous()
                    elif self.state_dtype_name == "int4" and sk in int4_expected_dtypes:
                        self.state[p][sk] = sv.to(
                            device=p.device, dtype=int4_expected_dtypes[sk]
                        ).contiguous()
                    elif sv.is_floating_point():
                        self.state[p][sk] = sv.to(
                            device=p.device, dtype=self.state_torch_dtype
                        )
        self._multi_tensor_workspaces.clear()

    def _step_int8_group(
        self,
        group: dict[str, Any],
        group_idx: int = 0,
    ) -> None:
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        weight_decay = float(group["weight_decay"])
        decay_factor = 1.0 - lr * weight_decay
        bs = self.state_block_size
        use_sr = self.stochastic_rounding
        use_state_sr = self.state_stochastic_rounding
        chunk_cap = self.bucket_max_elems

        # Collect active parameters grouped by (device, step_val) for exact bucketed vectorization
        buckets_by_key: dict[tuple[torch.device, int], list[torch.Tensor]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"BF16MasterAdamW requires torch.bfloat16 parameters, got {p.dtype}. "
                    "Refusing silent dtype conversion per AGENTS.md."
                )
            if p.grad.is_sparse:
                raise RuntimeError("BF16MasterAdamW does not support sparse gradients.")

            state = self.state[p]
            if len(state) == 0:
                n = p.numel()
                padded_n = ((n + bs - 1) // bs) * bs
                num_blocks = padded_n // bs
                state["step"] = 0
                state["exp_avg_q"] = torch.zeros(padded_n, device=p.device, dtype=torch.int8)
                state["exp_avg_scale"] = torch.zeros(num_blocks, device=p.device, dtype=torch.float32)
                state["exp_avg_sq_q"] = torch.zeros(padded_n, device=p.device, dtype=torch.uint8)
                state["exp_avg_sq_scale"] = torch.zeros(
                    num_blocks, device=p.device, dtype=torch.float32
                )

            state["step"] += 1
            step_val = int(state["step"])
            buckets_by_key.setdefault((p.device, step_val), []).append(p)

        for (device, step_val), plist in buckets_by_key.items():
            bias_correction1 = 1.0 - (beta1**step_val)
            bias_correction2 = 1.0 - (beta2**step_val)
            step_size = lr / bias_correction1
            inv_sqrt_bc2 = 1.0 / math.sqrt(bias_correction2)
            base_seed = (self._sr_seed if self._sr_seed is not None else 0x51F15EED) ^ (
                step_val * 2654435761
            )

            # Fast Path 0: 1-launch batched multi-tensor native CUDA kernel (zero per-tensor launch
            # overhead, cached static GPU descriptor table, single async pinned H2D copy, 1 version bump)
            remaining_entries: list[tuple[int, torch.Tensor]] = []
            if (
                device.type == "cuda"
                and not self._force_compiled_step
                and 32 <= bs <= 1024
                and not torch.compiler.is_compiling()
                and cuda_kernels_available()
            ):
                cu_params: list[torch.Tensor] = []
                cu_grads: list[torch.Tensor] = []
                cu_mqs: list[torch.Tensor] = []
                cu_mscs: list[torch.Tensor] = []
                cu_vqs: list[torch.Tensor] = []
                cu_vscs: list[torch.Tensor] = []
                cu_seeds: list[int] = []
                for p_idx, p in enumerate(plist):
                    g = p.grad
                    st = self.state[p]
                    mq = st["exp_avg_q"]
                    msc = st["exp_avg_scale"]
                    vq = st["exp_avg_sq_q"]
                    vsc = st["exp_avg_sq_scale"]
                    if (
                        g is not None
                        and g.dtype == torch.bfloat16
                        and p.is_contiguous()
                        and g.is_contiguous()
                        and mq.is_contiguous()
                        and msc.is_contiguous()
                        and vq.is_contiguous()
                        and vsc.is_contiguous()
                        and p.numel() > 0
                    ):
                        cu_params.append(p)
                        cu_grads.append(g)
                        cu_mqs.append(mq)
                        cu_mscs.append(msc)
                        cu_vqs.append(vq)
                        cu_vscs.append(vsc)
                        cu_seeds.append((base_seed ^ (p_idx * 0x9E3779B9)) & 0xFFFFFFFF)
                    else:
                        remaining_entries.append((p_idx, p))

                if cu_params:
                    ws_key = (group_idx, device, "int8", bs)
                    ws = self._multi_tensor_workspaces.get(ws_key)
                    if ws is None:
                        ws = MultiTensorAdamWWorkspace(device)
                        self._multi_tensor_workspaces[ws_key] = ws
                    ok = cuda_bf16_sr_int8_adamw_multi_inplace(
                        cu_params,
                        cu_grads,
                        cu_mqs,
                        cu_mscs,
                        cu_vqs,
                        cu_vscs,
                        cu_seeds,
                        block_size=bs,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        decay_factor=decay_factor,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        use_sr=use_sr,
                        use_state_sr=use_state_sr,
                        workspace=ws,
                    )
                    if not ok:
                        remaining_entries = list(enumerate(plist))
            else:
                remaining_entries = list(enumerate(plist))

            if not remaining_entries:
                continue

            gen = self._get_generator(device) if (use_sr or use_state_sr) else None
            small_params: list[torch.Tensor] = []

            for p_idx, p in remaining_entries:
                state = self.state[p]
                n = p.numel()
                padded_n = state["exp_avg_q"].numel()
                p_seed = (base_seed ^ (p_idx * 0x9E3779B9)) & 0xFFFFFFFF

                # Fast Path 1: 1-pass native CUDA kernel directly in-place (zero copy)
                if (
                    p.is_cuda
                    and p.is_contiguous()
                    and p.grad is not None
                    and p.grad.is_contiguous()
                    and not self._force_compiled_step
                ):
                    if cuda_bf16_sr_int8_adamw_inplace(
                        p.view(-1),
                        p.grad.view(-1),
                        state["exp_avg_q"],
                        state["exp_avg_scale"],
                        state["exp_avg_sq_q"],
                        state["exp_avg_sq_scale"],
                        block_size=bs,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        decay_factor=decay_factor,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        rng_seed=p_seed,
                        use_sr=use_sr,
                        use_state_sr=use_state_sr,
                    ):
                        continue

                # Fast Path 2: 1-pass Triton kernel on Linux CUDA for block-aligned contiguous tensors
                if (
                    p.is_cuda
                    and n == padded_n
                    and p.is_contiguous()
                    and p.grad is not None
                    and p.grad.is_contiguous()
                    and not self._force_compiled_step
                    and run_triton_bf16_sr_int8_adamw_chunk(
                        p.view(-1),
                        p.grad.view(-1),
                        state["exp_avg_q"],
                        state["exp_avg_scale"],
                        state["exp_avg_sq_q"],
                        state["exp_avg_sq_scale"],
                        block_size=bs,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                        decay_factor=decay_factor,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        use_sr=use_sr,
                        use_state_sr=use_state_sr,
                        rng_seed=p_seed,
                    )
                ):
                    continue

                # Large block-aligned contiguous tensors update directly in-place in chunks (zero copy!)
                if (
                    padded_n >= (chunk_cap // 2)
                    and n == padded_n
                    and p.is_contiguous()
                    and p.grad is not None
                    and p.grad.is_contiguous()
                ):
                    p_flat = p.view(-1)
                    g_flat = p.grad.view(-1)
                    m_q = state["exp_avg_q"]
                    m_sc = state["exp_avg_scale"]
                    v_q = state["exp_avg_sq_q"]
                    v_sc = state["exp_avg_sq_scale"]
                    for start in range(0, padded_n, chunk_cap):
                        end = min(start + chunk_cap, padded_n)
                        b0, b1 = start // bs, end // bs
                        _update_int8_chunk_inplace(
                            p_flat[start:end],
                            g_flat[start:end],
                            m_q[start:end],
                            m_sc[b0:b1],
                            v_q[start:end],
                            v_sc[b0:b1],
                            block_size=bs,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            weight_decay=weight_decay,
                            decay_factor=decay_factor,
                            step_size=step_size,
                            inv_sqrt_bc2=inv_sqrt_bc2,
                            use_sr=use_sr,
                            use_state_sr=use_state_sr,
                            generator=gen,
                            compiled_compute_fn=self._compiled_compute_fn,
                        )
                else:
                    small_params.append(p)

            # Pack remaining tensors into <= chunk_cap buckets via multi-tensor torch._foreach_copy_
            idx = 0
            while idx < len(small_params):
                bucket: list[torch.Tensor] = []
                bucket_elems = 0
                while idx < len(small_params):
                    cand = small_params[idx]
                    cand_pad = self.state[cand]["exp_avg_q"].numel()
                    if bucket and (bucket_elems + cand_pad > chunk_cap):
                        break
                    bucket.append(cand)
                    bucket_elems += cand_pad
                    idx += 1

                num_blocks = bucket_elems // bs
                w_buf = torch.zeros(bucket_elems, device=device, dtype=torch.bfloat16)
                g_buf = torch.zeros(bucket_elems, device=device, dtype=torch.bfloat16)
                m_q_buf = torch.empty(bucket_elems, device=device, dtype=torch.int8)
                v_q_buf = torch.empty(bucket_elems, device=device, dtype=torch.uint8)
                m_sc_buf = torch.empty(num_blocks, device=device, dtype=torch.float32)
                v_sc_buf = torch.empty(num_blocks, device=device, dtype=torch.float32)

                w_dst: list[torch.Tensor] = []
                g_dst: list[torch.Tensor] = []
                mq_dst: list[torch.Tensor] = []
                vq_dst: list[torch.Tensor] = []
                msc_dst: list[torch.Tensor] = []
                vsc_dst: list[torch.Tensor] = []

                p_srcs: list[torch.Tensor] = []
                g_srcs: list[torch.Tensor] = []
                mq_srcs: list[torch.Tensor] = []
                vq_srcs: list[torch.Tensor] = []
                msc_srcs: list[torch.Tensor] = []
                vsc_srcs: list[torch.Tensor] = []

                off = 0
                b_off = 0
                for p in bucket:
                    st = self.state[p]
                    n = p.numel()
                    pn = st["exp_avg_q"].numel()
                    nb_p = pn // bs
                    assert p.grad is not None
                    p_flat = p.reshape(-1)
                    g_flat = p.grad.reshape(-1)

                    w_dst.append(w_buf[off : off + n])
                    g_dst.append(g_buf[off : off + n])
                    mq_dst.append(m_q_buf[off : off + pn])
                    vq_dst.append(v_q_buf[off : off + pn])
                    msc_dst.append(m_sc_buf[b_off : b_off + nb_p])
                    vsc_dst.append(v_sc_buf[b_off : b_off + nb_p])

                    p_srcs.append(p_flat)
                    g_srcs.append(g_flat)
                    mq_srcs.append(st["exp_avg_q"])
                    vq_srcs.append(st["exp_avg_sq_q"])
                    msc_srcs.append(st["exp_avg_scale"])
                    vsc_srcs.append(st["exp_avg_sq_scale"])

                    off += pn
                    b_off += nb_p

                torch._foreach_copy_(w_dst, p_srcs)
                torch._foreach_copy_(g_dst, g_srcs)
                torch._foreach_copy_(mq_dst, mq_srcs)
                torch._foreach_copy_(vq_dst, vq_srcs)
                torch._foreach_copy_(msc_dst, msc_srcs)
                torch._foreach_copy_(vsc_dst, vsc_srcs)

                _update_int8_chunk_inplace(
                    w_buf,
                    g_buf,
                    m_q_buf,
                    m_sc_buf,
                    v_q_buf,
                    v_sc_buf,
                    block_size=bs,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    weight_decay=weight_decay,
                    decay_factor=decay_factor,
                    step_size=step_size,
                    inv_sqrt_bc2=inv_sqrt_bc2,
                    use_sr=use_sr,
                    use_state_sr=use_state_sr,
                    generator=gen,
                    compiled_compute_fn=self._compiled_compute_fn,
                )

                torch._foreach_copy_(p_srcs, w_dst)
                torch._foreach_copy_(mq_srcs, mq_dst)
                torch._foreach_copy_(vq_srcs, vq_dst)
                torch._foreach_copy_(msc_srcs, msc_dst)
                torch._foreach_copy_(vsc_srcs, vsc_dst)

    def _step_int4_group(self, group: dict[str, Any], group_idx: int = 0) -> None:
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        weight_decay = float(group["weight_decay"])
        decay_factor = 1.0 - lr * weight_decay
        bs = self.state_block_size
        use_sr = self.stochastic_rounding
        use_state_sr = self.state_stochastic_rounding

        buckets_by_key: dict[tuple[torch.device, int], list[tuple[int, torch.Tensor]]] = {}
        for p_idx, p in enumerate(group["params"]):
            if p.grad is None:
                continue
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"BF16MasterAdamW requires torch.bfloat16 parameters, got {p.dtype}. "
                    "Refusing silent dtype conversion per AGENTS.md."
                )
            if p.grad.is_sparse:
                raise RuntimeError("BF16MasterAdamW does not support sparse gradients.")

            state = self.state[p]
            if len(state) == 0:
                n = p.numel()
                padded_n = ((n + bs - 1) // bs) * bs
                num_blocks = padded_n // bs
                packed_bytes = padded_n // 2
                state["step"] = 0
                # 0x88 encodes two signed zeros (+8 shifted) for m_t; 0x00 encodes two zeros for v_t
                state["exp_avg_q"] = torch.full((packed_bytes,), 0x88, device=p.device, dtype=torch.uint8)
                state["exp_avg_scale"] = torch.zeros(num_blocks, device=p.device, dtype=torch.float32)
                state["exp_avg_sq_q"] = torch.zeros(packed_bytes, device=p.device, dtype=torch.uint8)
                state["exp_avg_sq_scale"] = torch.zeros(num_blocks, device=p.device, dtype=torch.float32)

            state["step"] += 1
            step_val = int(state["step"])
            buckets_by_key.setdefault((p.device, step_val), []).append((p_idx, p))

        for (device, step_val), entries in buckets_by_key.items():
            bias_correction1 = 1.0 - (beta1**step_val)
            bias_correction2 = 1.0 - (beta2**step_val)
            step_size = lr / bias_correction1
            inv_sqrt_bc2 = 1.0 / math.sqrt(bias_correction2)
            base_seed = (self._sr_seed if self._sr_seed is not None else 0x51F15EED) ^ (
                step_val * 2654435761
            )

            remaining_entries: list[tuple[int, torch.Tensor]] = []
            if (
                device.type == "cuda"
                and 64 <= bs <= 2048
                and (bs % 2 == 0)
                and not torch.compiler.is_compiling()
                and cuda_kernels_available()
            ):
                cu_params: list[torch.Tensor] = []
                cu_grads: list[torch.Tensor] = []
                cu_mqs: list[torch.Tensor] = []
                cu_mscs: list[torch.Tensor] = []
                cu_vqs: list[torch.Tensor] = []
                cu_vscs: list[torch.Tensor] = []
                cu_seeds: list[int] = []
                for p_idx, p in entries:
                    g = p.grad
                    st = self.state[p]
                    mq = st["exp_avg_q"]
                    msc = st["exp_avg_scale"]
                    vq = st["exp_avg_sq_q"]
                    vsc = st["exp_avg_sq_scale"]
                    if (
                        g is not None
                        and g.dtype == torch.bfloat16
                        and p.is_contiguous()
                        and g.is_contiguous()
                        and mq.is_contiguous()
                        and msc.is_contiguous()
                        and vq.is_contiguous()
                        and vsc.is_contiguous()
                        and p.numel() > 0
                    ):
                        cu_params.append(p)
                        cu_grads.append(g)
                        cu_mqs.append(mq)
                        cu_mscs.append(msc)
                        cu_vqs.append(vq)
                        cu_vscs.append(vsc)
                        cu_seeds.append((base_seed ^ (p_idx * 0x9E3779B9)) & 0xFFFFFFFF)
                    else:
                        remaining_entries.append((p_idx, p))

                if cu_params:
                    ws_key = (group_idx, device, "int4", bs)
                    ws = self._multi_tensor_workspaces.get(ws_key)
                    if ws is None:
                        ws = MultiTensorAdamWWorkspace(device)
                        self._multi_tensor_workspaces[ws_key] = ws
                    ok = cuda_bf16_sr_int4_adamw_multi_inplace(
                        cu_params,
                        cu_grads,
                        cu_mqs,
                        cu_mscs,
                        cu_vqs,
                        cu_vscs,
                        cu_seeds,
                        block_size=bs,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        decay_factor=decay_factor,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        use_sr=use_sr,
                        use_state_sr=use_state_sr,
                        workspace=ws,
                    )
                    if not ok:
                        remaining_entries = entries
            else:
                remaining_entries = entries

            for p_idx, p in remaining_entries:
                assert p.grad is not None
                state = self.state[p]
                p_seed = (base_seed ^ (p_idx * 0x9E3779B9)) & 0xFFFFFFFF

                if (
                    p.is_cuda
                    and p.is_contiguous()
                    and p.grad.is_contiguous()
                    and cuda_bf16_sr_int4_adamw_inplace(
                        p.view(-1),
                        p.grad.view(-1),
                        state["exp_avg_q"],
                        state["exp_avg_scale"],
                        state["exp_avg_sq_q"],
                        state["exp_avg_sq_scale"],
                        block_size=bs,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        decay_factor=decay_factor,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        rng_seed=p_seed,
                        use_sr=use_sr,
                        use_state_sr=use_state_sr,
                    )
                ):
                    continue

                # Pure-PyTorch fallback (CPU or non-contiguous)
                gen = self._get_generator(p.device) if (use_sr or use_state_sr) else None
                p_flat = p.reshape(-1)
                g_flat = p.grad.reshape(-1)
                _update_int4_chunk_inplace(
                    p_flat,
                    g_flat,
                    state["exp_avg_q"],
                    state["exp_avg_scale"],
                    state["exp_avg_sq_q"],
                    state["exp_avg_sq_scale"],
                    block_size=bs,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    weight_decay=weight_decay,
                    decay_factor=decay_factor,
                    step_size=step_size,
                    inv_sqrt_bc2=inv_sqrt_bc2,
                    use_sr=use_sr,
                    use_state_sr=use_state_sr,
                    generator=gen,
                )

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        """Perform a single decoupled AdamW optimization step on BF16 master weights."""
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self.state_dtype_name == "int8":
            for group_idx, group in enumerate(self.param_groups):
                self._step_int8_group(group, group_idx)
            return loss
        if self.state_dtype_name == "int4":
            for group_idx, group in enumerate(self.param_groups):
                self._step_int4_group(group, group_idx)
            return loss

        use_sr = self.stochastic_rounding
        state_dtype = self.state_torch_dtype

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            decay_factor = 1.0 - lr * weight_decay

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dtype != torch.bfloat16:
                    raise TypeError(
                        f"BF16MasterAdamW requires torch.bfloat16 parameters, got {p.dtype}. "
                        "Refusing silent dtype conversion per AGENTS.md."
                    )
                if p.grad.is_sparse:
                    raise RuntimeError("BF16MasterAdamW does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros(
                        p.shape, device=p.device, dtype=state_dtype
                    )
                    state["exp_avg_sq"] = torch.zeros(
                        p.shape, device=p.device, dtype=state_dtype
                    )

                state["step"] += 1
                step_val = int(state["step"])
                exp_avg: torch.Tensor = state["exp_avg"]
                exp_avg_sq: torch.Tensor = state["exp_avg_sq"]

                bias_correction1 = 1.0 - (beta1**step_val)
                bias_correction2 = 1.0 - (beta2**step_val)
                step_size = lr / bias_correction1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bias_correction2)

                grad_fp32 = p.grad.float()
                gen = (
                    self._get_generator(p.device)
                    if (use_sr or self.state_stochastic_rounding)
                    else None
                )

                if state_dtype == torch.float32:
                    exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                    denom = exp_avg_sq.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                    w_fp32 = p.float()
                    if weight_decay != 0.0:
                        w_fp32.mul_(decay_factor)
                    w_fp32.addcdiv_(exp_avg, denom, value=-step_size)
                else:
                    m_fp32 = exp_avg.float().mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
                    v_fp32 = exp_avg_sq.float().mul_(beta2).addcmul_(
                        grad_fp32, grad_fp32, value=1.0 - beta2
                    )
                    if self.state_stochastic_rounding:
                        exp_avg.copy_(stochastic_round_fp32_to_bf16(m_fp32, generator=gen))
                    else:
                        exp_avg.copy_(m_fp32.to(torch.bfloat16))
                    exp_avg_sq.copy_(v_fp32.to(torch.bfloat16))
                    denom = v_fp32.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                    w_fp32 = p.float()
                    if weight_decay != 0.0:
                        w_fp32.mul_(decay_factor)
                    w_fp32.addcdiv_(m_fp32, denom, value=-step_size)

                if use_sr:
                    p.copy_(stochastic_round_fp32_to_bf16(w_fp32, generator=gen))
                else:
                    p.copy_(w_fp32.to(torch.bfloat16))

        return loss
