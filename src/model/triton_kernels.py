"""Fused Triton kernels with 100% mathematically equivalent PyTorch fallbacks (Paket C & D).

Targets Linux CUDA (RunPod RTX 5090 / RTX PRO 6000 Blackwell / Colab L4) when `triton` is
installed, and transparently falls back to fast, zero-FP32-copy PyTorch paths on Windows CUDA
or CPU without breaking any config or checkpoint.

Kernels provided:
1. `fused_quant_act_int8`          - 1-pass per-token absmax + symmetric int8 activation quant.
2. `fused_rmsnorm_quant_int8`      - 1-pass fused RMSNorm + per-token int8 activation quant.
3. `fused_quant_ternary_int8`      - Absmean scale + ternary {-1,0,+1} / binary {-1,+1} int8 quant.
4. `fused_swiglu`                  - Fused `silu(gate) * up` forward + backward autograd fn.
5. `fused_rope_single`             - Fused RoPE rotation forward + backward (zero `_rotate_half` cat).
6. `fused_ce_chunk_fwd_bwd`        - 1-pass online-LSE NLL + (softmax - one_hot) / valid_count.
7. `fused_bf16_sr_int8_adamw_chunk`- 1-pass fused dequant -> FP32 AdamW -> requant int8+mSR &
                                     sqrt-uint8 -> IEEE-754 FP32->BF16 Stochastic Rounding.
8. `supports_fp8_matmul` / `fp8_ternary_linear_fwd` - Ada/Hopper/Blackwell FP8 (`torch._scaled_mm`)
                                     path strictly preserving BF16 master weights.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .cuda_kernels import (
    cuda_dequant_act_int8_bf16,
    cuda_fp8_quant_bf16,
    cuda_fused_ce_logits_bwd_bf16,
    cuda_int32_dequant_bf16,
    cuda_kernels_available,
    cuda_mla_kv_assemble_bwd_bf16,
    cuda_mla_kv_assemble_fwd_bf16,
    cuda_mla_q_rope_transpose_bwd_bf16,
    cuda_mla_q_rope_transpose_fwd_bf16,
    cuda_quant_act_int8_bf16,
    cuda_quant_act_int8_dequant_bf16,
    cuda_quant_ternary_bf16,
    cuda_quant_ternary_scaled_bf16_inplace,
    cuda_rmsnorm_fp8_rstd_bf16,
    cuda_rmsnorm_quant_int8_rstd_bf16,
    cuda_rope_single_bf16,
    cuda_swiglu_bwd_bf16,
    cuda_swiglu_fwd_bf16,
    cuda_swiglu_rmsnorm_bwd_scaled_bf16,
    cuda_swiglu_rmsnorm_fp8_rstd_bf16,
    cuda_swiglu_rmsnorm_quant_int8_rstd_bf16,
    cuda_transpose_1byte_2d,
)

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def supports_fp8_matmul(device: torch.device | None = None) -> bool:
    """Return True if CUDA device supports native FP8 Tensor Cores (Ada sm_89 / Hopper sm_90 / Blackwell sm_100/120)."""
    if not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        return False
    if device is not None and device.type != "cuda":
        return False
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(idx)
    return (major > 8) or (major == 8 and minor >= 9)


# ---------------------------------------------------------------------------
# Triton Kernel Definitions (compiled lazily only when Triton is installed)
# ---------------------------------------------------------------------------
if TRITON_AVAILABLE:

    @triton.jit
    def _quant_act_int8_kernel(
        x_ptr,
        y_ptr,
        scale_ptr,
        K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        mask = offs < K
        row_off = row * K
        x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        sx = tl.maximum(amax, EPS)
        q = tl.extra.cuda.libdevice.rint(x * (127.0 / sx))
        q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
        tl.store(y_ptr + row_off + offs, q, mask=mask)
        tl.store(scale_ptr + row, sx)

    @triton.jit
    def _quant_act_int8_multirow_kernel(
        x_ptr,
        y_ptr,
        scale_ptr,
        M,
        K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K
        mask = mask_m[:, None] & mask_k[None, :]
        ptrs_off = offs_m[:, None] * K + offs_k[None, :]
        x = tl.load(x_ptr + ptrs_off, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        sx = tl.maximum(amax, EPS)
        q = tl.extra.cuda.libdevice.rint(x * (127.0 / sx[:, None]))
        q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
        tl.store(y_ptr + ptrs_off, q, mask=mask)
        tl.store(scale_ptr + offs_m, sx, mask=mask_m)

    @triton.jit
    def _rmsnorm_quant_int8_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        scale_ptr,
        rstd_ptr,
        K: tl.constexpr,
        NORM_EPS: tl.constexpr,
        QUANT_EPS: tl.constexpr,
        BLOCK_K: tl.constexpr,
        STORE_RSTD: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        mask = offs < K
        row_off = row * K
        x = tl.load(x_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / K
        rstd = tl.rsqrt(mean_sq + NORM_EPS)
        xn = x * rstd * w
        amax = tl.max(tl.abs(xn), axis=0)
        sx = tl.maximum(amax, QUANT_EPS)
        q = tl.extra.cuda.libdevice.rint(xn * (127.0 / sx))
        q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
        tl.store(y_ptr + row_off + offs, q, mask=mask)
        tl.store(scale_ptr + row, sx)
        if STORE_RSTD:
            tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _rmsnorm_quant_int8_multirow_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        scale_ptr,
        rstd_ptr,
        M,
        K: tl.constexpr,
        NORM_EPS: tl.constexpr,
        QUANT_EPS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        STORE_RSTD: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_k = offs_k < K
        mask = mask_m[:, None] & mask_k[None, :]
        ptrs_off = offs_m[:, None] * K + offs_k[None, :]
        x = tl.load(x_ptr + ptrs_off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=1) / K
        rstd = tl.rsqrt(mean_sq + NORM_EPS)
        xn = x * rstd[:, None] * w[None, :]
        amax = tl.max(tl.abs(xn), axis=1)
        sx = tl.maximum(amax, QUANT_EPS)
        q = tl.extra.cuda.libdevice.rint(xn * (127.0 / sx[:, None]))
        q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
        tl.store(y_ptr + ptrs_off, q, mask=mask)
        tl.store(scale_ptr + offs_m, sx, mask=mask_m)
        if STORE_RSTD:
            tl.store(rstd_ptr + offs_m, rstd, mask=mask_m)

    @triton.jit
    def _quant_ternary_int8_kernel(
        w_ptr,
        out_ptr,
        inv_scale_ptr,
        n_elements,
        IS_BINARY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if IS_BINARY:
            q = tl.where(w >= 0.0, 1, -1).to(tl.int8)
        else:
            inv_s = tl.load(inv_scale_ptr)
            q = tl.extra.cuda.libdevice.rint(w * inv_s)
            q = tl.minimum(tl.maximum(q, -1.0), 1.0).to(tl.int8)
        tl.store(out_ptr + offs, q, mask=mask)

    @triton.jit
    def _quant_ternary_scaled_kernel(
        w_ptr,
        out_i8_ptr,
        out_scaled_ptr,
        scale_ptr,
        n_elements,
        IS_BINARY: tl.constexpr,
        WRITE_I8: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(scale_ptr)
        if IS_BINARY:
            q_f = tl.where(w >= 0.0, 1.0, -1.0)
        else:
            q_f = tl.extra.cuda.libdevice.rint(w * (1.0 / s))
            q_f = tl.minimum(tl.maximum(q_f, -1.0), 1.0)
        if WRITE_I8:
            tl.store(out_i8_ptr + offs, q_f.to(tl.int8), mask=mask)
        tl.store(out_scaled_ptr + offs, q_f * s, mask=mask)

    @triton.jit
    def _quant_act_int8_dequant_kernel(
        x_ptr,
        y_i8_ptr,
        scale_ptr,
        x_q_ptr,
        stride_xm,
        stride_ym,
        stride_qm,
        K: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        sx = tl.maximum(amax, EPS)
        q_f = tl.extra.cuda.libdevice.rint(x * (127.0 / sx))
        q_f = tl.minimum(tl.maximum(q_f, -128.0), 127.0)
        tl.store(y_i8_ptr + row * stride_ym + offs, q_f.to(tl.int8), mask=mask)
        tl.store(scale_ptr + row, sx)
        tl.store(x_q_ptr + row * stride_qm + offs, q_f * (sx * (1.0 / 127.0)), mask=mask)

    @triton.jit
    def _dequant_act_int8_kernel(
        x_i8_ptr,
        scale_ptr,
        out_ptr,
        stride_xm,
        stride_om,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        q = tl.load(x_i8_ptr + row * stride_xm + offs, mask=mask, other=0).to(tl.float32)
        s = tl.load(scale_ptr + row) * (1.0 / 127.0)
        tl.store(out_ptr + row * stride_om + offs, q * s, mask=mask)

    @triton.jit
    def _int32_dequant_kernel(
        y_i32_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        out_ptr,
        stride_ym,
        stride_om,
        N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        y = tl.load(y_i32_ptr + row * stride_ym + offs, mask=mask, other=0).to(tl.float32)
        s = tl.load(sx_ptr + row) * (tl.load(sw_ptr) * (1.0 / 127.0))
        val = y * s
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            val = val + b
        tl.store(out_ptr + row * stride_om + offs, val, mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        y = (g * sig) * u
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        dy_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, n_elements, BLOCK: tl.constexpr
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        mask = offs < n_elements
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        dup = dy * silu_g
        dgate = dy * u * (sig * (1.0 + g * (1.0 - sig)))
        tl.store(dgate_ptr + offs, dgate, mask=mask)
        tl.store(dup_ptr + offs, dup, mask=mask)

    @triton.jit
    def _swiglu_rmsnorm_quant_int8_rstd_kernel(
        gate_ptr,
        up_ptr,
        w_ptr,
        y_ptr,
        scale_ptr,
        rstd_ptr,
        K: tl.constexpr,
        NORM_EPS: tl.constexpr,
        QUANT_EPS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        mask = offs < K
        row_off = row * K
        g = tl.load(gate_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        h = (g * tl.sigmoid(g)) * u
        mean_sq = tl.sum(h * h, axis=0) / K
        rstd = tl.rsqrt(mean_sq + NORM_EPS)
        hn = h * rstd * w
        amax = tl.max(tl.abs(hn), axis=0)
        sx = tl.maximum(amax, QUANT_EPS)
        q = tl.extra.cuda.libdevice.rint(hn * (127.0 / sx))
        q = tl.minimum(tl.maximum(q, -128.0), 127.0).to(tl.int8)
        tl.store(y_ptr + row_off + offs, q, mask=mask)
        tl.store(scale_ptr + row, sx)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _swiglu_rmsnorm_bwd_scaled_kernel(
        dx_raw_ptr,
        sw_ptr,
        gate_ptr,
        up_ptr,
        w_ptr,
        rstd_ptr,
        dgate_ptr,
        dup_ptr,
        partial_dw_ptr,
        M,
        num_groups,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
        NEED_DG: tl.constexpr,
        NEED_DU: tl.constexpr,
        NEED_DW: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
        mask = offs < K
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr).to(tl.float32)
        dw_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)

        num_iters = (M - pid + num_groups - 1) // num_groups
        for step in range(0, num_iters):
            row = pid + step * num_groups
            row_off = row * K
            r = tl.load(rstd_ptr + row).to(tl.float32)
            g_raw = tl.load(dx_raw_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + row_off + offs, mask=mask, other=0.0).to(tl.float32)

            sig = tl.sigmoid(g)
            silu_g = g * sig
            h = silu_g * u

            if NEED_DW:
                dw_acc += g_raw * h * r

            if NEED_DG or NEED_DU:
                dot = tl.sum(g_raw * w * h, axis=0)
                scale_h = (r * r / K) * dot
                dh = (r * sw) * (g_raw * w - scale_h * h)
                if NEED_DG:
                    dgate = dh * u * (sig * (1.0 + g * (1.0 - sig)))
                    tl.store(dgate_ptr + row_off + offs, dgate, mask=mask)
                if NEED_DU:
                    dup = dh * silu_g
                    tl.store(dup_ptr + row_off + offs, dup, mask=mask)

        if NEED_DW:
            tl.store(partial_dw_ptr + pid * K + offs, dw_acc * sw, mask=mask)

    @triton.jit
    def _bf16_sr_int8_adamw_kernel(
        w_ptr,
        g_ptr,
        mq_ptr,
        msc_ptr,
        vq_ptr,
        vsc_ptr,
        num_blocks,
        beta1,
        beta2,
        eps,
        weight_decay,
        decay_factor,
        step_size,
        inv_sqrt_bc2,
        rng_seed,
        USE_SR: tl.constexpr,
        USE_STATE_SR: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """1-pass fused block-wise 8-bit AdamW + IEEE-754 FP32->BF16 Stochastic Rounding."""
        blk = tl.program_id(0)
        if blk >= num_blocks:
            return
        offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

        w_fp = tl.load(w_ptr + offs).to(tl.float32)
        g_fp = tl.load(g_ptr + offs).to(tl.float32)
        m_sc = tl.load(msc_ptr + blk).to(tl.float32)
        v_sc = tl.load(vsc_ptr + blk).to(tl.float32)
        m_q = tl.load(mq_ptr + offs).to(tl.float32)
        v_q = tl.load(vq_ptr + offs).to(tl.float32)

        m_fp = m_q * m_sc
        s_old = v_q * v_sc
        v_fp = s_old * s_old

        m_fp = m_fp * beta1 + g_fp * (1.0 - beta1)
        v_fp = v_fp * beta2 + (g_fp * g_fp) * (1.0 - beta2)

        # Requantize m_t -> symmetric int8 [-127, 127] with optional SR
        new_m_sc = tl.maximum(tl.max(tl.abs(m_fp), axis=0), 1e-12) / 127.0
        m_scaled = m_fp / new_m_sc
        if USE_STATE_SR:
            u_m = tl.rand(rng_seed + 1337, offs)
            q_m_f = tl.floor(m_scaled + u_m)
        else:
            q_m_f = tl.extra.cuda.libdevice.rint(m_scaled)
        q_m_i8 = tl.minimum(tl.maximum(q_m_f, -127.0), 127.0).to(tl.int8)

        # Requantize sqrt(v_t) -> uint8 [0, 255] with 1-LSB positive floor
        s_new = tl.sqrt(tl.maximum(v_fp, 0.0))
        new_v_sc = tl.maximum(tl.max(s_new, axis=0), 1e-12) / 255.0
        q_v_f = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(s_new / new_v_sc), 0.0), 255.0)
        q_v_f = tl.where(s_new > 0.0, tl.maximum(q_v_f, 1.0), q_v_f)
        q_v_u8 = q_v_f.to(tl.uint8)

        # Decoupled AdamW weight update in FP32 registers
        denom = s_new * inv_sqrt_bc2 + eps
        if weight_decay != 0.0:
            w_fp = w_fp * decay_factor
        w_fp = w_fp - step_size * (m_fp / denom)

        if USE_SR:
            # Exact IEEE-754 16-bit integer carry stochastic rounding FP32 -> BF16
            bits = w_fp.to(tl.int32, bitcast=True)
            r_u32 = tl.randint(rng_seed, offs)
            rand_16 = (r_u32 & 0xFFFF).to(tl.int32)
            rounded_bits = (bits + rand_16) & (-65536)
            w_bf16 = rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)
        else:
            w_bf16 = w_fp.to(tl.bfloat16)

        tl.store(w_ptr + offs, w_bf16)
        tl.store(mq_ptr + offs, q_m_i8)
        tl.store(msc_ptr + blk, new_m_sc)
        tl.store(vq_ptr + offs, q_v_u8)
        tl.store(vsc_ptr + blk, new_v_sc)

    @triton.jit
    def _fused_ce_logits_bwd_triton_kernel(
        logits_ptr,
        labels_ptr,
        row_losses_ptr,
        inv_valid_ptr,
        stride_m,
        V,
        ignore_index,
        NEED_GRAD: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Tiled online-LSE CE fwd + in-place BF16 dlogits bwd fallback when nvcc is absent."""
        row = tl.program_id(0)
        row_start = logits_ptr + row * stride_m
        y = tl.load(labels_ptr + row).to(tl.int64)

        if y == ignore_index:
            tl.store(row_losses_ptr + row, 0.0)
            if NEED_GRAD:
                for off in range(0, V, BLOCK_V):
                    cols = off + tl.arange(0, BLOCK_V)
                    mask = cols < V
                    tl.store(
                        row_start + cols,
                        tl.zeros([BLOCK_V], dtype=tl.bfloat16),
                        mask=mask,
                    )
            return

        m = -float("inf")
        d = 0.0
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
            blk_max = tl.max(x, axis=0)
            new_m = tl.maximum(m, blk_max)
            d = tl.where(d > 0.0, d * tl.exp(m - new_m), 0.0) + tl.sum(
                tl.where(mask, tl.exp(x - new_m), 0.0), axis=0
            )
            m = new_m

        lse = m + tl.log(d)
        valid_y = (y >= 0) & (y < V)
        safe_y = tl.where(valid_y, y, 0)
        target_logit = tl.load(row_start + safe_y).to(tl.float32)
        tl.store(row_losses_ptr + row, tl.where(valid_y, lse - target_logit, 0.0))

        if not NEED_GRAD:
            return

        scale = tl.load(inv_valid_ptr).to(tl.float32)
        for off in range(0, V, BLOCK_V):
            cols = off + tl.arange(0, BLOCK_V)
            mask = cols < V
            x = tl.load(row_start + cols, mask=mask, other=-float("inf")).to(tl.float32)
            p = tl.exp(x - lse)
            p = tl.where(valid_y & (cols.to(tl.int64) == y), p - 1.0, p)
            tl.store(row_start + cols, (p * scale).to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------
# Public Wrappers with Automatic Graceful PyTorch Fallbacks
# ---------------------------------------------------------------------------
def _triton_row_tiling_cfg(k: int) -> tuple[int, int]:
    """Return `(block_m, num_warps)` tuned for A100/Blackwell row-wise quantization/RMSNorm."""
    if k <= 256:
        return 8, 4
    if k <= 512:
        return 4, 4
    if k <= 1024:
        return 4, 8
    if k <= 4096:
        return 1, 8
    return 1, 16


def fused_quant_act_int8(
    x_2d: torch.Tensor,
    eps: float = 1e-5,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 activation quantization -> (x_i8 [M, K], sx_fp32 [M, 1])."""
    m, k = x_2d.shape
    if not torch.compiler.is_compiling():
        # Fast Path 1: 1-pass 128-bit vectorized native CUDA C kernel (Windows & Linux CUDA)
        cu_res = cuda_quant_act_int8_bf16(x_2d, eps=eps)
        if cu_res is not None:
            return cu_res

        # Fast Path 2: Tuned Triton kernel fallback (when nvcc unavailable or non-BF16 CUDA)
        if TRITON_AVAILABLE and use_triton and x_2d.is_cuda and m > 0 and 0 < k <= 16384:
            x_c = x_2d.contiguous()
            y_i8 = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
            sx = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
            block_k = max(16, triton.next_power_of_2(k))
            block_m, num_warps = _triton_row_tiling_cfg(k)
            if block_m > 1:
                grid = ((m + block_m - 1) // block_m,)
                _quant_act_int8_multirow_kernel[grid](
                    x_c, y_i8, sx, m, K=k, EPS=eps, BLOCK_M=block_m, BLOCK_K=block_k, num_warps=num_warps
                )
            else:
                _quant_act_int8_kernel[(m,)](
                    x_c, y_i8, sx, K=k, EPS=eps, BLOCK_K=block_k, num_warps=num_warps
                )
            return y_i8, sx

    # Pure functional FP32-register PyTorch fallback (fuses cleanly into 1 kernel under TorchInductor
    # and matches CUDA C / Triton FP32 rounding bit-for-bit).
    xf = x_2d.float()
    sx = xf.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_i8 = (xf * (127.0 / sx)).round().clamp(-128.0, 127.0).to(torch.int8)
    return x_i8, sx


def fused_rmsnorm_quant_int8_rstd(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-5,
    quant_eps: float = 1e-5,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass RMSNorm + symmetric INT8 activation quant returning `(x_i8, sx, rstd)`."""
    m, k = x_2d.shape
    if not torch.compiler.is_compiling():
        cu_res = cuda_rmsnorm_quant_int8_rstd_bf16(
            x_2d, norm_weight, norm_eps=norm_eps, quant_eps=quant_eps, return_rstd=True
        )
        if cu_res is not None:
            y_i8, sx, rstd = cu_res
            assert rstd is not None
            return y_i8, sx, rstd

        if TRITON_AVAILABLE and use_triton and x_2d.is_cuda and m > 0 and 0 < k <= 16384:
            x_c = x_2d.contiguous()
            w_c = norm_weight.contiguous()
            y_i8 = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
            sx = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
            rstd = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
            block_k = max(16, triton.next_power_of_2(k))
            block_m, num_warps = _triton_row_tiling_cfg(k)
            if block_m > 1:
                grid = ((m + block_m - 1) // block_m,)
                _rmsnorm_quant_int8_multirow_kernel[grid](
                    x_c,
                    w_c,
                    y_i8,
                    sx,
                    rstd,
                    m,
                    K=k,
                    NORM_EPS=norm_eps,
                    QUANT_EPS=quant_eps,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    STORE_RSTD=True,
                    num_warps=num_warps,
                )
            else:
                _rmsnorm_quant_int8_kernel[(m,)](
                    x_c,
                    w_c,
                    y_i8,
                    sx,
                    rstd,
                    K=k,
                    NORM_EPS=norm_eps,
                    QUANT_EPS=quant_eps,
                    BLOCK_K=block_k,
                    STORE_RSTD=True,
                    num_warps=num_warps,
                )
            return y_i8, sx, rstd

    xf = x_2d.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    xn = xf * rstd * norm_weight.float()
    sx = xn.abs().amax(dim=-1, keepdim=True).clamp(min=quant_eps)
    x_i8 = (xn * (127.0 / sx)).round().clamp(-128.0, 127.0).to(torch.int8)
    return x_i8, sx, rstd


def fused_rmsnorm_quant_int8(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float = 1e-5,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-pass RMSNorm + per-token symmetric int8 quantization -> (x_i8 [M, K], sx_fp32 [M, 1])."""
    m, k = x_2d.shape
    if not torch.compiler.is_compiling():
        cu_res = cuda_rmsnorm_quant_int8_rstd_bf16(
            x_2d, norm_weight, norm_eps=eps, quant_eps=eps, return_rstd=False
        )
        if cu_res is not None:
            return cu_res[0], cu_res[1]

        if TRITON_AVAILABLE and use_triton and x_2d.is_cuda and m > 0 and 0 < k <= 16384:
            x_c = x_2d.contiguous()
            w_c = norm_weight.contiguous()
            y_i8 = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
            sx = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
            block_k = max(16, triton.next_power_of_2(k))
            block_m, num_warps = _triton_row_tiling_cfg(k)
            if block_m > 1:
                grid = ((m + block_m - 1) // block_m,)
                _rmsnorm_quant_int8_multirow_kernel[grid](
                    x_c,
                    w_c,
                    y_i8,
                    sx,
                    sx,  # unused when STORE_RSTD=False
                    m,
                    K=k,
                    NORM_EPS=eps,
                    QUANT_EPS=eps,
                    BLOCK_M=block_m,
                    BLOCK_K=block_k,
                    STORE_RSTD=False,
                    num_warps=num_warps,
                )
            else:
                _rmsnorm_quant_int8_kernel[(m,)](
                    x_c,
                    w_c,
                    y_i8,
                    sx,
                    sx,  # unused when STORE_RSTD=False
                    K=k,
                    NORM_EPS=eps,
                    QUANT_EPS=eps,
                    BLOCK_K=block_k,
                    STORE_RSTD=False,
                    num_warps=num_warps,
                )
            return y_i8, sx

    x_norm = F.rms_norm(x_2d, (k,), norm_weight.to(x_2d.dtype), eps)
    return fused_quant_act_int8(x_norm, eps=eps, use_triton=False)


def fused_quant_ternary_int8(
    weight: torch.Tensor,
    eps: float = 1e-5,
    is_binary: bool = False,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absmean ternary {-1,0,+1} (or binary {-1,+1}) quantization -> (w_i8 [N, K], sw_fp32)."""
    sw = weight.abs().mean(dtype=torch.float32).clamp(min=eps)
    if not torch.compiler.is_compiling():
        cu_out = cuda_quant_ternary_bf16(weight, sw, is_binary=is_binary)
        if cu_out is not None:
            return cu_out, sw

        if TRITON_AVAILABLE and use_triton and weight.is_cuda:
            w_c = weight.contiguous()
            out = torch.empty(w_c.shape, device=w_c.device, dtype=torch.int8)
            inv_s = (1.0 / sw).contiguous()
            n_el = w_c.numel()
            block = 1024
            grid = ((n_el + block - 1) // block,)
            _quant_ternary_int8_kernel[grid](
                w_c, out, inv_s, n_el, IS_BINARY=is_binary, BLOCK=block
            )
            return out, sw

    if is_binary:
        w_i8 = torch.where(
            weight >= 0,
            weight.new_ones((), dtype=torch.int8),
            weight.new_full((), -1, dtype=torch.int8),
        )
    else:
        w_i8 = (weight * (1.0 / sw).to(weight.dtype)).round().clamp(-1.0, 1.0).to(torch.int8)
    return w_i8, sw


def fused_quant_ternary_cached_inplace(
    weight: torch.Tensor,
    out_w_scaled: torch.Tensor,
    out_sw: torch.Tensor,
    *,
    out_w_i8: torch.Tensor | None = None,
    out_w_fp8: torch.Tensor | None = None,
    eps: float = 1e-5,
    is_binary: bool = False,
    use_triton: bool = True,
    sw_already_populated: bool = False,
) -> bool:
    """1-pass in-place ternary/binary quantization writing `out_w_scaled` (+ optional `out_w_i8` & `out_w_fp8`) & `out_sw`.

    Writes strictly into pre-allocated buffers (preserving `data_ptr` for CUDA Graphs & torch.compile).
    When `sw_already_populated=True`, `out_sw` already holds the clamped FP32 absmean scale
    (e.g. from batched `torch._foreach_norm`), skipping per-layer scale reduction & copy.
    Returns True if `out_w_fp8` was populated directly in-pass (False if caller should populate it).
    """
    if not sw_already_populated:
        if weight.is_cuda:
            torch.linalg.vector_norm(weight, ord=1, dtype=torch.float32, out=out_sw)
            out_sw.mul_(1.0 / float(max(1, weight.numel()))).clamp_(min=eps)
        else:
            sw = weight.abs().mean(dtype=torch.float32).clamp_(min=eps)
            out_sw.copy_(sw)

    # Fast Path 1: 1-pass native CUDA C kernel on BF16 (writes w_scaled + w_i8 + w_fp8 in 1 pass!)
    if (
        weight.is_cuda
        and weight.dtype == torch.bfloat16
        and out_w_scaled.dtype == torch.bfloat16
        and cuda_quant_ternary_scaled_bf16_inplace(
            weight,
            out_sw,
            out_w_scaled,
            out_w_i8=out_w_i8,
            out_w_fp8=out_w_fp8,
            is_binary=is_binary,
        )
    ):
        return out_w_fp8 is not None

    # Fast Path 2: 1-pass Triton kernel on Linux CUDA (any floating dtype)
    if TRITON_AVAILABLE and use_triton and weight.is_cuda and not torch.compiler.is_compiling():
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        n_el = w_c.numel()
        block = 1024
        grid = ((n_el + block - 1) // block,)
        dummy_i8 = out_w_i8 if out_w_i8 is not None else out_w_scaled
        _quant_ternary_scaled_kernel[grid](
            w_c,
            dummy_i8,
            out_w_scaled,
            out_sw,
            n_el,
            IS_BINARY=is_binary,
            WRITE_I8=(out_w_i8 is not None),
            BLOCK=block,
        )
        return False

    # Graceful pure-PyTorch fallback (CPU / FP32 / FP16)
    if is_binary:
        w_i8 = torch.where(
            weight >= 0,
            weight.new_ones((), dtype=torch.int8),
            weight.new_full((), -1, dtype=torch.int8),
        )
    else:
        w_i8 = (weight * (1.0 / out_sw).to(weight.dtype)).round_().clamp_(-1.0, 1.0).to(torch.int8)
    if out_w_i8 is not None:
        out_w_i8.copy_(w_i8)
    out_w_scaled.copy_(w_i8.to(out_w_scaled.dtype) * out_sw.to(out_w_scaled.dtype))
    return False


def fused_quant_act_int8_and_dequant(
    x_2d: torch.Tensor,
    eps: float = 1e-5,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass per-token int8 activation quant + dequant -> `(x_i8 [M, K], sx_fp32 [M, 1], x_q [M, K])`.

    Eliminates separate `x_i8.to(out_dtype)` + `.mul_(scale)` passes in BF16 forward!
    """
    m, k = x_2d.shape
    if not torch.compiler.is_compiling():
        cu_res = cuda_quant_act_int8_dequant_bf16(x_2d, eps=eps)
        if cu_res is not None:
            return cu_res

        if TRITON_AVAILABLE and use_triton and x_2d.is_cuda and m > 0 and 0 < k <= 16384:
            x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
            y_i8 = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
            sx = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
            x_q = torch.empty((m, k), device=x_c.device, dtype=x_c.dtype)
            block_k = max(16, triton.next_power_of_2(k))
            _quant_act_int8_dequant_kernel[(m,)](
                x_c,
                y_i8,
                sx,
                x_q,
                x_c.stride(0),
                y_i8.stride(0),
                x_q.stride(0),
                K=k,
                EPS=eps,
                BLOCK_K=block_k,
            )
            return y_i8, sx, x_q

    # Pure functional FP32-register PyTorch fallback (zero in-place mutation -> fuses cleanly under Inductor
    # and matches CUDA C / Triton FP32 rounding bit-for-bit).
    xf = x_2d.float()
    sx = xf.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_i8 = (xf * (127.0 / sx)).round().clamp(-128.0, 127.0).to(torch.int8)
    x_q = (x_i8.float() * (sx * (1.0 / 127.0))).to(x_2d.dtype)
    return x_i8, sx, x_q


def fused_dequant_act_int8(
    x_i8: torch.Tensor,
    sx: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """1-pass per-token int8 activation dequantization -> `x_q [M, K]` in `out_dtype`.

    Eliminates separate `x_i8.to(out_dtype)` + `.mul_(scale)` kernels in backward!
    """
    if not torch.compiler.is_compiling():
        if out_dtype == torch.bfloat16:
            cu_out = cuda_dequant_act_int8_bf16(x_i8, sx)
            if cu_out is not None:
                return cu_out
        if TRITON_AVAILABLE and use_triton and x_i8.is_cuda and x_i8.shape[1] <= 16384:
            x_c = x_i8 if x_i8.is_contiguous() else x_i8.contiguous()
            sx_c = sx if sx.is_contiguous() else sx.contiguous()
            m, k = x_c.shape
            out = torch.empty((m, k), device=x_c.device, dtype=out_dtype)
            block_k = triton.next_power_of_2(k)
            _dequant_act_int8_kernel[(m,)](
                x_c, sx_c, out, x_c.stride(0), out.stride(0), K=k, BLOCK_K=block_k
            )
            return out

    # Pure functional PyTorch fallback (automatically fused into 1 kernel by TorchInductor)
    return (x_i8.float() * (sx * (1.0 / 127.0))).to(out_dtype)


def fused_int32_dequant_epilogue(
    y_i32: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """1-pass INT32 GEMM dequant epilogue: `(y_i32 * sx * sw / 127.0 + opt_bias).to(out_dtype)`."""
    if not torch.compiler.is_compiling():
        if out_dtype == torch.bfloat16:
            b_bf16 = (
                None
                if bias is None
                else (bias if bias.dtype == torch.bfloat16 else bias.to(torch.bfloat16))
            )
            cu_out = cuda_int32_dequant_bf16(y_i32, sx, sw, b_bf16)
            if cu_out is not None:
                return cu_out
        if TRITON_AVAILABLE and use_triton and y_i32.is_cuda and y_i32.shape[1] <= 16384:
            y_c = y_i32 if y_i32.is_contiguous() else y_i32.contiguous()
            sx_c = sx if sx.is_contiguous() else sx.contiguous()
            sw_c = sw if sw.is_contiguous() else sw.contiguous()
            m, n = y_c.shape
            out = torch.empty((m, n), device=y_c.device, dtype=out_dtype)
            block_n = triton.next_power_of_2(n)
            b_arg = bias.contiguous() if bias is not None else out
            _int32_dequant_kernel[(m,)](
                y_c,
                sx_c,
                sw_c,
                b_arg,
                out,
                y_c.stride(0),
                out.stride(0),
                N=n,
                HAS_BIAS=(bias is not None),
                BLOCK_N=block_n,
            )
            return out

    # Pure functional PyTorch fallback (automatically fused into 1 kernel by TorchInductor)
    scale_y = sx * (sw * (1.0 / 127.0))
    y_fp = y_i32.to(torch.float32) * scale_y
    if bias is not None:
        b_fp = bias if bias.dtype == torch.float32 else bias.to(torch.float32)
        y_fp = y_fp + b_fp
    return y_fp.to(out_dtype)


class _FusedRopeSingleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos_b = cos if (cos.dtype == torch.bfloat16 and cos.is_contiguous()) else cos.to(torch.bfloat16).contiguous()
        sin_b = sin if (sin.dtype == torch.bfloat16 and sin.is_contiguous()) else sin.to(torch.bfloat16).contiguous()
        out = cuda_rope_single_bf16(x, cos_b, sin_b, is_backward=False)
        assert out is not None
        ctx.save_for_backward(cos_b, sin_b)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        cos_b, sin_b = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        dy = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(torch.bfloat16)
        if dy.stride(3) != 1:
            dy = dy.contiguous()
        dx = cuda_rope_single_bf16(dy, cos_b, sin_b, is_backward=True)
        assert dx is not None
        return dx, None, None


class _FusedMLAQRoPETransposeFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        d_nope: int,
        d_rope: int,
    ) -> torch.Tensor:
        q_c = q_raw if q_raw.is_contiguous() else q_raw.contiguous()
        cos_b = cos if (cos.dtype == torch.bfloat16 and cos.is_contiguous()) else cos.to(torch.bfloat16).contiguous()
        sin_b = sin if (sin.dtype == torch.bfloat16 and sin.is_contiguous()) else sin.to(torch.bfloat16).contiguous()
        out = cuda_mla_q_rope_transpose_fwd_bf16(q_c, cos_b, sin_b, d_nope, d_rope)
        assert out is not None
        ctx.save_for_backward(cos_b, sin_b)
        ctx.d_nope = d_nope
        ctx.d_rope = d_rope
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        cos_b, sin_b = ctx.saved_tensors
        dy = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(torch.bfloat16)
        if dy.stride(3) != 1:
            dy = dy.contiguous()
        dx = cuda_mla_q_rope_transpose_bwd_bf16(dy, cos_b, sin_b, ctx.d_nope, ctx.d_rope)
        assert dx is not None
        return dx, None, None, None, None


class _FusedMLAKVAssembleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        kv_raw: torch.Tensor,
        k_rope: torch.Tensor,
        d_nope: int,
        d_rope: int,
        d_v: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kv_c = kv_raw if kv_raw.is_contiguous() else kv_raw.contiguous()
        kr_c = k_rope if (k_rope.dtype == torch.bfloat16 and k_rope.stride(3) == 1) else k_rope.to(torch.bfloat16).contiguous()
        res = cuda_mla_kv_assemble_fwd_bf16(kv_c, kr_c, d_nope, d_rope, d_v)
        assert res is not None
        ctx.d_nope = d_nope
        ctx.d_rope = d_rope
        ctx.d_v = d_v
        ctx.kr_dtype = k_rope.dtype
        return res

    @staticmethod
    def backward(
        ctx: Any, dk: torch.Tensor, dv: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        dk_c = dk if dk.dtype == torch.bfloat16 else dk.to(torch.bfloat16)
        if dk_c.stride(3) != 1:
            dk_c = dk_c.contiguous()
        dv_c = dv if dv.dtype == torch.bfloat16 else dv.to(torch.bfloat16)
        if dv_c.stride(3) != 1:
            dv_c = dv_c.contiguous()

        dkv_raw: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dkv_raw = cuda_mla_kv_assemble_bwd_bf16(dk_c, dv_c, ctx.d_nope, ctx.d_v)
            assert dkv_raw is not None

        dk_rope: torch.Tensor | None = None
        if ctx.needs_input_grad[1]:
            dk_r = dk_c[:, :, :, ctx.d_nope :].sum(dim=1, keepdim=True)
            dk_rope = dk_r if dk_r.dtype == ctx.kr_dtype else dk_r.to(ctx.kr_dtype)

        return dkv_raw, dk_rope, None, None, None


class _TritonSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        n_el = g_c.numel()
        block = 4096
        _swiglu_fwd_kernel[((n_el + block - 1) // block,)](
            g_c, u_c, out, n_el, BLOCK=block, num_warps=8
        )
        ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g_c, u_c = ctx.saved_tensors
        dy = grad_out.contiguous()
        dgate = torch.empty_like(g_c)
        dup = torch.empty_like(u_c)
        n_el = g_c.numel()
        block = 2048
        _swiglu_bwd_kernel[((n_el + block - 1) // block,)](
            dy, g_c, u_c, dgate, dup, n_el, BLOCK=block, num_warps=8
        )
        return dgate, dup


class _CudaSwiGLUFn(torch.autograd.Function):
    """128-bit vectorized native CUDA C SwiGLU autograd fn for BF16 CUDA tensors."""

    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = cuda_swiglu_fwd_bf16(g_c, u_c)
        assert out is not None
        ctx.save_for_backward(g_c, u_c)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g_c, u_c = ctx.saved_tensors
        res = cuda_swiglu_bwd_bf16(grad_out, g_c, u_c)
        if res is not None:
            return res
        dy = grad_out.float()
        g = g_c.float()
        u = u_c.float()
        sig = torch.sigmoid(g)
        dup = (dy * (g * sig)).to(u_c.dtype)
        dgate = (dy * u * (sig * (1.0 + g * (1.0 - sig)))).to(g_c.dtype)
        return dgate, dup


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor, *, use_triton: bool = True) -> torch.Tensor:
    """Fused SwiGLU `silu(gate) * up` using 128-bit native CUDA C, Triton, or PyTorch fallback."""
    if (
        not torch.compiler.is_compiling()
        and gate.shape == up.shape
        and gate.numel() > 0
        and gate.is_cuda
        and up.is_cuda
    ):
        if gate.dtype == torch.bfloat16 and up.dtype == torch.bfloat16 and cuda_kernels_available():
            return _CudaSwiGLUFn.apply(gate, up)
        if TRITON_AVAILABLE and use_triton:
            return _TritonSwiGLUFn.apply(gate, up)
    return F.silu(gate) * up


def fused_swiglu_rmsnorm_quant_int8_rstd(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-5,
    quant_eps: float = 1e-5,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass SwiGLU + RMSNorm + INT8 activation quant returning `(x_i8, sx, rstd)`."""
    m, k = gate_2d.shape
    if not torch.compiler.is_compiling():
        cu_res = cuda_swiglu_rmsnorm_quant_int8_rstd_bf16(
            gate_2d, up_2d, norm_weight, norm_eps=norm_eps, quant_eps=quant_eps
        )
        if cu_res is not None:
            return cu_res

        if TRITON_AVAILABLE and use_triton and gate_2d.is_cuda and m > 0 and 0 < k <= 16384:
            g_c = gate_2d.contiguous()
            u_c = up_2d.contiguous()
            w_c = norm_weight.contiguous()
            y_i8 = torch.empty((m, k), device=g_c.device, dtype=torch.int8)
            sx = torch.empty((m, 1), device=g_c.device, dtype=torch.float32)
            rstd = torch.empty((m, 1), device=g_c.device, dtype=torch.float32)
            block_k = max(16, triton.next_power_of_2(k))
            _, num_warps = _triton_row_tiling_cfg(k)
            _swiglu_rmsnorm_quant_int8_rstd_kernel[(m,)](
                g_c,
                u_c,
                w_c,
                y_i8,
                sx,
                rstd,
                K=k,
                NORM_EPS=norm_eps,
                QUANT_EPS=quant_eps,
                BLOCK_K=block_k,
                num_warps=num_warps,
            )
            return y_i8, sx, rstd

    hf = F.silu(gate_2d.float()) * up_2d.float()
    rstd = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    hn = hf * rstd * norm_weight.float()
    sx = hn.abs().amax(dim=-1, keepdim=True).clamp(min=quant_eps)
    x_i8 = (hn * (127.0 / sx)).round().clamp(-128.0, 127.0).to(torch.int8)
    return x_i8, sx, rstd


def fused_swiglu_rmsnorm_bwd_scaled(
    dx_raw_2d: torch.Tensor,
    sw: torch.Tensor,
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dg: bool = True,
    need_du: bool = True,
    need_dw: bool = True,
    dw_dtype: torch.dtype = torch.bfloat16,
    use_triton: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """1-pass fused `* sw` + RMSNorm backward + SwiGLU backward (CUDA C / Triton / PyTorch fallback)."""
    m, k = gate_2d.shape
    cu_res = cuda_swiglu_rmsnorm_bwd_scaled_bf16(
        dx_raw_2d,
        sw,
        gate_2d,
        up_2d,
        norm_weight,
        rstd,
        need_dg=need_dg,
        need_du=need_du,
        need_dw=need_dw,
        dw_dtype=dw_dtype,
    )
    if cu_res is not None:
        return cu_res

    if not torch.compiler.is_compiling():
        if TRITON_AVAILABLE and use_triton and gate_2d.is_cuda and m > 0 and 0 < k <= 16384:
            gr_c = dx_raw_2d.contiguous()
            g_c = gate_2d.contiguous()
            u_c = up_2d.contiguous()
            w_c = norm_weight.contiguous()
            rstd_c = rstd.contiguous()
            sw_c = (sw if sw.dtype == torch.float32 else sw.to(torch.float32)).contiguous()
            dg_out = torch.empty_like(g_c) if need_dg else None
            du_out = torch.empty_like(u_c) if need_du else None
            num_groups = min(m, 128)
            partial_dw = (
                torch.empty((num_groups, k), device=g_c.device, dtype=torch.float32)
                if need_dw
                else None
            )
            block_k = max(16, triton.next_power_of_2(k))
            _, num_warps = _triton_row_tiling_cfg(k)
            _swiglu_rmsnorm_bwd_scaled_kernel[(num_groups,)](
                gr_c,
                sw_c,
                g_c,
                u_c,
                w_c,
                rstd_c,
                dg_out if dg_out is not None else g_c,
                du_out if du_out is not None else u_c,
                partial_dw if partial_dw is not None else sw_c,
                m,
                num_groups,
                K=k,
                BLOCK_K=block_k,
                NEED_DG=need_dg,
                NEED_DU=need_du,
                NEED_DW=need_dw,
                num_warps=num_warps,
            )
            dw_out = partial_dw.sum(dim=0).to(dw_dtype) if partial_dw is not None else None
            return dg_out, du_out, dw_out

    # Clean, 0-graph-break FP32-register PyTorch fallback (Inductor fuses into 1 kernel under torch.compile)
    cdtype = gate_2d.dtype
    gnf = dx_raw_2d.float() * sw.float()
    gf = gate_2d.float()
    uf = up_2d.float()
    sig = torch.sigmoid(gf)
    silu_g = gf * sig
    hf = silu_g * uf
    wf = norm_weight.float()
    rf = rstd.float()
    need_dh = need_dg or need_du
    if need_dh:
        gw = gnf * wf
        c = (gw * hf).mean(dim=-1, keepdim=True) * (rf * rf)
        dhf = rf * (gw - c * hf)
    else:
        dhf = None
    dw_norm = (gnf * hf * rf).sum(dim=0) if need_dw else None

    dg_out = (
        (dhf * uf * (sig * (1.0 + gf * (1.0 - sig)))).to(cdtype)
        if (need_dg and dhf is not None)
        else None
    )
    du_out = (dhf * silu_g).to(cdtype) if (need_du and dhf is not None) else None
    dw_out = (
        (dw_norm if dw_norm.dtype == dw_dtype else dw_norm.to(dw_dtype))
        if (need_dw and dw_norm is not None)
        else None
    )
    return dg_out, du_out, dw_out


def fused_rope_single(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE to `x` of shape (B, H, T, D) without redundant dtype casts or full-tensor cat."""
    if (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 4
        and x.stride(3) == 1
        and (x.shape[3] & 1) == 0
        and cuda_kernels_available()
    ):
        return _FusedRopeSingleFn.apply(x, cos, sin)  # type: ignore[return-value]
    cos_f = cos.float().unsqueeze(0).unsqueeze(0)
    sin_f = sin.float().unsqueeze(0).unsqueeze(0)
    x1, x2 = x.float().chunk(2, dim=-1)
    c1, c2 = cos_f.chunk(2, dim=-1)
    s1, s2 = sin_f.chunk(2, dim=-1)
    return torch.cat([(x1 * c1 - x2 * s1).to(x.dtype), (x2 * c2 + x1 * s2).to(x.dtype)], dim=-1)


def fused_mla_q_rope_transpose(
    q_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_nope: int,
    d_rope: int,
) -> torch.Tensor:
    """Fused MLA Q split + RoPE + transpose: (B, T, H, d_nope+d_rope) -> (B, H, T, d_nope+d_rope)."""
    if (
        not torch.compiler.is_compiling()
        and q_raw.is_cuda
        and q_raw.dtype == torch.bfloat16
        and q_raw.ndim == 4
        and q_raw.is_contiguous()
        and (d_rope & 1) == 0
        and cuda_kernels_available()
    ):
        return _FusedMLAQRoPETransposeFn.apply(q_raw, cos, sin, d_nope, d_rope)  # type: ignore[return-value]
    q_all = q_raw.transpose(1, 2)
    q_nope, q_rope_raw = torch.split(q_all, [d_nope, d_rope], dim=-1)
    q_rope = fused_rope_single(q_rope_raw, cos, sin)
    return torch.cat([q_nope, q_rope], dim=-1)


def fused_mla_kv_assemble(
    kv_raw: torch.Tensor,
    k_rope: torch.Tensor,
    d_nope: int,
    d_rope: int,
    d_v: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MLA KV split + expand + concat + transpose: (B, L, H, d_nope+d_v) + (B, 1, L, d_rope) -> (k, v)."""
    if (
        not torch.compiler.is_compiling()
        and kv_raw.is_cuda
        and kv_raw.dtype == torch.bfloat16
        and kv_raw.ndim == 4
        and kv_raw.is_contiguous()
        and k_rope.ndim == 4
        and cuda_kernels_available()
    ):
        return _FusedMLAKVAssembleFn.apply(kv_raw, k_rope, d_nope, d_rope, d_v)  # type: ignore[return-value]
    kv_all = kv_raw.transpose(1, 2)
    k_nope, v = torch.split(kv_all, [d_nope, d_v], dim=-1)
    k_rope_c = k_rope if k_rope.dtype == k_nope.dtype else k_rope.to(k_nope.dtype)
    k_rope_expanded = k_rope_c.expand(-1, kv_raw.shape[2], -1, -1)
    k = torch.cat([k_nope, k_rope_expanded], dim=-1)
    return k, v


def _supports_fp8_fast_accum_fwd(device: torch.device | None = None) -> bool:
    """Return True on Hopper sm_90 where E4M3xE4M3 use_fast_accum=True is supported and fastest."""
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(idx)
    return major == 9 and minor == 0


def fp8_quantize_per_tensor(
    x_2d: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact dynamic per-tensor FP8 quantization -> `(x_fp8 [M, K] row-major, scale_fp32 scalar)`.

    On CUDA BF16, uses the 128-bit vectorized native CUDA C op (`lmm::fp8_quant_bf16`, compile- &
    CUDAGraph-safe, 0 Dynamo breaks, hardware PTX `cvt.rn.satfinite` on sm_89+). Falls back to
    exact FP32-register PyTorch on CPU / non-BF16.
    """
    if x_2d.is_cuda and x_2d.dtype == torch.bfloat16:
        q_row, _, scale = cuda_fp8_quant_bf16(x_2d, fp8_dtype, eps=eps, need_t=False)
        return q_row, scale
    fp8_max = 57344.0 if fp8_dtype == torch.float8_e5m2 else 448.0
    x_f = x_2d.float()
    amax = x_f.abs().amax().clamp(min=eps)
    scale = (amax / fp8_max).reshape(())
    inv_scale = fp8_max / amax
    x_fp8 = (x_f * inv_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype).contiguous()
    return x_fp8, scale


def fp8_quantize_and_transpose(
    x_2d: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e5m2,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-Pass fused exact dynamic FP8 quant + transpose -> `(q_row [R, C], q_t [C, R], scale ())`.

    Eliminates the separate GDDR7 transpose pass on `dy` in FP8 backward while remaining an opaque
    CUDA C custom op (`lmm::fp8_quant_bf16`, immune to sm_89 Triton/ptxas dual-layout bugs).
    """
    if x_2d.is_cuda and x_2d.dtype == torch.bfloat16:
        q_row, q_t, scale = cuda_fp8_quant_bf16(x_2d, fp8_dtype, eps=eps, need_t=True)
        assert q_t is not None
        return q_row, q_t, scale
    q_row, scale = fp8_quantize_per_tensor(x_2d, fp8_dtype, eps=eps)
    q_t = cuda_transpose_1byte_2d(q_row)
    return q_row, q_t, scale


def fp8_ternary_linear_fwd_with_cache(
    x_2d: torch.Tensor,
    w_i8: torch.Tensor | None,
    sw: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    *,
    cached_w_fp8: torch.Tensor | None = None,
    prequant_x_fp8: torch.Tensor | None = None,
    prequant_scale_x: torch.Tensor | None = None,
    use_fast_accum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ada/Hopper/Blackwell FP8 (`torch._scaled_mm`) forward returning `(y_2d, x_fp8, scale_x)`.

    Quantizes activations per-tensor ONCE to FP8 E4M3 (`scale_a = scale_x`, or reuses
    `prequant_x_fp8`/`prequant_scale_x` from fused RMSNorm/SwiGLU or shared-input pre-quant)
    and multiplies by exact ternary FP8 E4M3 weights (`scale_b = sw`). Reuses pre-cached
    `cached_w_fp8` when provided (zero per-microbatch `int8 -> bf16 -> fp8` cast!).
    `use_fast_accum` defaults to `False` (strict full-precision FP32 accumulation).
    """
    if prequant_x_fp8 is not None and prequant_scale_x is not None:
        x_fp8, scale_a = prequant_x_fp8, prequant_scale_x.to(torch.float32).reshape(())
    else:
        x_fp8, scale_a = fp8_quantize_per_tensor(x_2d, torch.float8_e4m3fn, eps=max(eps, 1e-12))
    if cached_w_fp8 is not None:
        w_fp8_t = cached_w_fp8.t()
    else:
        assert w_i8 is not None
        # Ternary {-1, 0, +1} are EXACT in BF16 and FP8 E4M3; intermediate BF16 cast avoids
        # TorchInductor/Triton `AssertionError: cannot cast int8 to fp8e4nv`.
        w_fp8_t = w_i8.contiguous().to(torch.bfloat16).to(torch.float8_e4m3fn).t()
    scale_b = sw.to(torch.float32).reshape(())
    use_fused_bias = bias is not None and out_dtype in (torch.bfloat16, torch.float16)
    y_2d = torch._scaled_mm(
        x_fp8,
        w_fp8_t,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=out_dtype,
        bias=bias.to(out_dtype) if use_fused_bias else None,
        use_fast_accum=bool(use_fast_accum),
    )
    if bias is not None and not use_fused_bias:
        y_2d = y_2d + bias.to(out_dtype)
    return y_2d, x_fp8, scale_a


def fp8_ternary_linear_fwd(
    x_2d: torch.Tensor,
    w_i8: torch.Tensor,
    sw: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Backward-compatible wrapper returning only `y_2d` for Ada/Hopper/Blackwell FP8 forward."""
    y_2d, _, _ = fp8_ternary_linear_fwd_with_cache(x_2d, w_i8, sw, bias, eps, out_dtype)
    return y_2d


def fp8_ternary_linear_bwd_dx(
    dy_fp8: torch.Tensor,
    scale_dy: torch.Tensor,
    w_fp8_t: torch.Tensor,
    sw: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Ada/Hopper/Blackwell FP8 (`torch._scaled_mm`) backward `dX = dY @ (W_ternary * sw)`.

    `dy_fp8` is `[M, N]` row-major (`float8_e5m2` or `float8_e4m3fn`); `w_fp8_t` is `[K, N]`
    row-major (`float8_e4m3fn`) so `w_fp8_t.t()` is `[N, K]` column-major as required by cuBLASLt.
    Uses `use_fast_accum=False` for full FP32 accumulation precision in backward.
    """
    return torch._scaled_mm(
        dy_fp8,
        w_fp8_t.t(),
        scale_a=scale_dy.to(torch.float32).reshape(()),
        scale_b=sw.to(torch.float32).reshape(()),
        out_dtype=out_dtype,
        use_fast_accum=False,
    )


def fp8_ternary_linear_bwd_dw(
    dy_fp8: torch.Tensor,
    scale_dy: torch.Tensor,
    x_fp8: torch.Tensor,
    scale_x: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    dy_t_precomputed: torch.Tensor | None = None,
    x_t_precomputed: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ada/Hopper/Blackwell FP8 (`torch._scaled_mm`) backward `dW = dY^T @ X`.

    Accepts optional pre-transposed `dy_t_precomputed` (from 1-pass `fp8_quantize_and_transpose`)
    and `x_t_precomputed`, falling back to the opaque vectorized `lmm::transpose_1byte_2d` custom
    op (preventing sm_89 CUDA 12.x `ptxas` dual-layout Triton miscompilation — PyTorch #210854 /
    Triton #13052 — while preserving 0 Dynamo graph breaks and CUDAGraphs compatibility).
    Uses `use_fast_accum=False` for full FP32 accumulation precision in backward.
    """
    dy_t = dy_t_precomputed if dy_t_precomputed is not None else cuda_transpose_1byte_2d(dy_fp8)
    x_col = (x_t_precomputed if x_t_precomputed is not None else cuda_transpose_1byte_2d(x_fp8)).t()
    return torch._scaled_mm(
        dy_t,
        x_col,
        scale_a=scale_dy.to(torch.float32).reshape(()),
        scale_b=scale_x.to(torch.float32).reshape(()),
        out_dtype=out_dtype,
        use_fast_accum=False,
    )


def run_triton_bf16_sr_int8_adamw_chunk(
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
    rng_seed: int,
) -> bool:
    """Run 1-pass fused Triton block-wise 8-bit AdamW + BF16 SR kernel in-place; returns False if unavailable."""
    if not (TRITON_AVAILABLE and w_chunk.is_cuda and w_chunk.is_contiguous() and g_chunk.is_contiguous()):
        return False
    num_blocks = m_sc_chunk.numel()
    if num_blocks == 0:
        return True
    _bf16_sr_int8_adamw_kernel[(num_blocks,)](
        w_chunk,
        g_chunk,
        m_q_chunk,
        m_sc_chunk,
        v_q_chunk,
        v_sc_chunk,
        num_blocks,
        beta1,
        beta2,
        eps,
        weight_decay,
        decay_factor,
        step_size,
        inv_sqrt_bc2,
        rng_seed,
        USE_SR=use_sr,
        USE_STATE_SR=use_state_sr,
        BLOCK_SIZE=block_size,
    )
    inc = getattr(torch._C, "_increment_version", None)
    if inc is not None:
        inc([w_chunk])
    else:
        w_chunk.detach().reshape(-1)[:0].zero_()
    return True


def fused_ce_chunk_fwd_bwd(
    logits: torch.Tensor,
    labels: torch.Tensor,
    row_losses: torch.Tensor,
    inv_valid: torch.Tensor,
    *,
    ignore_index: int = -100,
    need_grad: bool = True,
    use_triton: bool = True,
) -> bool:
    """1-pass fused online-LSE CE fwd + in-place BF16 dlogits bwd on contiguous `[C, V]` BF16 logits.

    Prefers the native CUDA C vectorized kernel (`uint4` = 8 x BF16, zero Triton JIT/launch
    overhead, works identically on Windows & Linux CUDA), falling back to Triton if `nvcc` is
    unavailable on Linux CUDA, and returning False otherwise for exact PyTorch FP32 CE fallback.
    """
    if cuda_fused_ce_logits_bwd_bf16(
        logits,
        labels,
        row_losses,
        inv_valid,
        ignore_index=ignore_index,
        need_grad=need_grad,
    ):
        return True

    if (
        TRITON_AVAILABLE
        and use_triton
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.ndim == 2
        and logits.is_contiguous()
        and labels.is_cuda
        and labels.dtype == torch.long
        and labels.is_contiguous()
        and row_losses.is_cuda
        and row_losses.dtype == torch.float32
        and row_losses.is_contiguous()
        and inv_valid.is_cuda
        and inv_valid.dtype == torch.float32
        and inv_valid.is_contiguous()
        and not torch.compiler.is_compiling()
    ):
        c_rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])
        if c_rows == 0 or vocab_size == 0:
            return True
        block_v = max(64, min(4096, triton.next_power_of_2(vocab_size)))
        _fused_ce_logits_bwd_triton_kernel[(c_rows,)](
            logits,
            labels,
            row_losses,
            inv_valid,
            logits.stride(0),
            vocab_size,
            int(ignore_index),
            NEED_GRAD=bool(need_grad),
            BLOCK_V=block_v,
            num_warps=8 if block_v >= 1024 else 4,
        )
        return True

    return False
