"""Sub-1-Bit Linear layers for Milestone 2B (0.5 Bit & 0.25 Bit experiments).

Provides two config-selectable layers while leaving BitLinear (1.58-bit reference) untouched:
1. LowRankBitLinear: Factorized ternary (1.58-bit) low-rank matrices A (r x in) and B (out x r)
   whose rank r is solved directly from target_bits (e.g. 0.5 or 0.25 bits per virtual parameter).
2. CodebookLinear: Block-wise Vector Quantization (e.g. 256 entries, block_size=16 for 0.5 bit or
   32 for 0.25 bit) with STE, EMA codebook updates, dead-code reset against codebook collapse,
   optional VQ commitment loss, and live utilization diagnostics.

Design invariants (AGENTS.md):
- Master weights remain strictly in configured master_dtype while forward/backward runs under BF16 autocast.
- Zero silent fallbacks; shape/divisibility violations raise immediately.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import (
    FastTernaryLinearFn,
    FusedRMSNormFP8LinearFn,
    FusedRMSNormTernaryLinearFn,
    FusedSwiGLURMSNormFP8LinearFn,
    FusedSwiGLURMSNormTernaryLinearFn,
    Int8TernaryLinearFn,
    RMSNorm,
    should_use_fused_int8_gemm,
    should_use_int8_mm,
)
from .cuda_kernels import cuda_transpose_i8_2d_inplace
from .triton_kernels import fused_quant_ternary_cached_inplace, supports_fp8_matmul

TERNARY_BITS = math.log2(3.0)  # ~1.5849625 bits per ternary weight


def _ste_ternary_weights(w: torch.Tensor, eps: float) -> torch.Tensor:
    w_fp32 = w.float()
    scale = w_fp32.abs().mean().clamp(min=eps)
    codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)
    w_quant = (codes * scale).to(w.dtype)
    return w + (w_quant - w).detach()


def _ste_activations_8bit(x: torch.Tensor, eps: float) -> torch.Tensor:
    x_fp32 = x.float()
    scale = x_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    x_quant_fp32 = torch.clamp(torch.round(x_fp32 * (127.0 / scale)), -128.0, 127.0) * (
        scale / 127.0
    )
    return x + (x_quant_fp32.to(x.dtype) - x).detach()


class LowRankBitLinear(nn.Module):
    """Factorized 1.58-bit linear projection targeting a configurable sub-1-bit bitrate."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        target_bits: float = 0.5,
        bias: bool = False,
        eps: float = 1e-5,
        rank_align: int | None = None,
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
        if target_bits <= 0.0 or target_bits >= TERNARY_BITS:
            raise ValueError(
                f"LowRankBitLinear target_bits={target_bits} must be in (0, {TERNARY_BITS:.4f})."
            )

        self.in_features = in_features
        self.out_features = out_features
        self.target_bits = target_bits
        self.eps = eps
        self.rank_align = rank_align
        self.skip_input_norm = bool(skip_input_norm)

        virtual_params = in_features * out_features
        exact_rank = (target_bits * virtual_params) / (TERNARY_BITS * (in_features + out_features))
        if rank_align is None:
            self.rank = max(1, int(math.floor(exact_rank)))
        else:
            if rank_align < 8 or rank_align % 8 != 0:
                raise ValueError(
                    f"LowRankBitLinear rank_align={rank_align} must be a positive multiple of 8 (>= 8)."
                )
            self.rank = max(rank_align, int(round(exact_rank / float(rank_align))) * rank_align)

        self.matmul_backend = matmul_backend
        if matmul_backend == "bf16":
            self.use_int8_mm_a = False
            self.use_int8_mm_b = False
            self.use_fp8_mm_a = False
            self.use_fp8_mm_b = False
        elif matmul_backend == "int8":
            self.use_int8_mm_a = (in_features % 8 == 0) and (self.rank % 8 == 0)
            self.use_int8_mm_b = (self.rank % 8 == 0) and (out_features % 8 == 0)
            self.use_fp8_mm_a = False
            self.use_fp8_mm_b = False
        elif matmul_backend == "fp8":
            self.use_int8_mm_a = bool(use_int8_mm) and should_use_int8_mm(in_features, self.rank)
            self.use_int8_mm_b = bool(use_int8_mm) and should_use_int8_mm(self.rank, out_features)
            self.use_fp8_mm_a = (in_features % 16 == 0) and (self.rank % 16 == 0)
            self.use_fp8_mm_b = (self.rank % 16 == 0) and (out_features % 16 == 0)
        else:  # "auto"
            self.use_int8_mm_a = bool(use_int8_mm) and should_use_int8_mm(in_features, self.rank)
            self.use_int8_mm_b = bool(use_int8_mm) and should_use_int8_mm(self.rank, out_features)
            self.use_fp8_mm_a = False
            self.use_fp8_mm_b = False

        self.fast_ternary_autograd = bool(fast_ternary_autograd)
        self.cache_quantized_weights = bool(cache_quantized_weights)
        self.use_triton_kernels = bool(use_triton_kernels)
        self.use_fused_int8_fwd_a = (
            bool(cutlass_int8_epilogue_fwd)
            and self.fast_ternary_autograd
            and not self.use_fp8_mm_a
            and matmul_backend != "bf16"
            and should_use_fused_int8_gemm(in_features, self.rank)
        )
        self.use_fused_int8_fwd_b = (
            bool(cutlass_int8_epilogue_fwd)
            and self.fast_ternary_autograd
            and not self.use_fp8_mm_b
            and matmul_backend != "bf16"
            and should_use_fused_int8_gemm(self.rank, out_features)
        )
        self.use_int8_bwd_dx_a = (
            bool(cutlass_int8_backward_dx)
            and self.fast_ternary_autograd
            and not self.use_fp8_mm_a
            and matmul_backend != "bf16"
            and should_use_fused_int8_gemm(self.rank, in_features)
        )
        self.use_int8_bwd_dx_b = (
            bool(cutlass_int8_backward_dx)
            and self.fast_ternary_autograd
            and not self.use_fp8_mm_b
            and matmul_backend != "bf16"
            and should_use_fused_int8_gemm(out_features, self.rank)
        )
        self.use_fp8_bwd_a = bool(fp8_backward) and self.use_fp8_mm_a and self.fast_ternary_autograd
        self.use_fp8_bwd_b = bool(fp8_backward) and self.use_fp8_mm_b and self.fast_ternary_autograd
        self.fp8_grad_dtype = str(fp8_grad_dtype).lower()
        self.fp8_fast_accum_a = bool(fp8_fast_accum) and self.use_fp8_mm_a
        self.fp8_fast_accum_b = bool(fp8_fast_accum) and self.use_fp8_mm_b
        self._cache_key_a: tuple[int, int, torch.device, torch.dtype] | None = None
        self._cached_wa_i8: torch.Tensor | None = None
        self._cached_wa_i8_t: torch.Tensor | None = None
        self._cached_wa_fp8: torch.Tensor | None = None
        self._cached_wa_fp8_t: torch.Tensor | None = None
        self._cached_sa: torch.Tensor | None = None
        self._cached_wa_scaled: torch.Tensor | None = None
        self._cache_key_b: tuple[int, int, torch.device, torch.dtype] | None = None
        self._cached_wb_i8: torch.Tensor | None = None
        self._cached_wb_i8_t: torch.Tensor | None = None
        self._cached_wb_fp8: torch.Tensor | None = None
        self._cached_wb_fp8_t: torch.Tensor | None = None
        self._cached_sb: torch.Tensor | None = None
        self._cached_wb_scaled: torch.Tensor | None = None
        self._compiled_cache_active: bool = False

        self.in_norm: RMSNorm | None = (
            None if self.skip_input_norm else RMSNorm(in_features, eps=eps)
        )
        self.mid_norm = RMSNorm(self.rank, eps=eps)
        self.weight_a = nn.Parameter(torch.empty((self.rank, in_features), dtype=torch.float32))
        self.weight_b = nn.Parameter(torch.empty((out_features, self.rank), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight_a, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.weight_b, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.rank)
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    @property
    def stored_weight_count(self) -> int:
        return self.rank * (self.in_features + self.out_features)

    def effective_bits_per_param(self) -> float:
        return (self.stored_weight_count * TERNARY_BITS) / float(self.virtual_weight_count)

    def invalidate_quantized_weight_cache(self) -> None:
        """Invalidate cached ternary/scaled A & B weights (never touches state_dict)."""
        self._cache_key_a = None
        self._cache_key_b = None
        self._compiled_cache_active = False

    def _need_cached_i8(self, is_a: bool) -> bool:
        if is_a:
            return (
                self.use_int8_mm_a
                or self.use_fp8_mm_a
                or self.use_fused_int8_fwd_a
                or self.use_int8_bwd_dx_a
            )
        return (
            self.use_int8_mm_b
            or self.use_fp8_mm_b
            or self.use_fused_int8_fwd_b
            or self.use_int8_bwd_dx_b
        )

    def _need_cached_i8_t(self, is_a: bool) -> bool:
        return self.use_int8_bwd_dx_a if is_a else self.use_int8_bwd_dx_b

    def _need_cached_fp8(self, weight: torch.Tensor, is_a: bool) -> bool:
        use_fp8 = self.use_fp8_mm_a if is_a else self.use_fp8_mm_b
        return use_fp8 and weight.is_cuda and supports_fp8_matmul(weight.device)

    def _need_cached_fp8_t(self, weight: torch.Tensor, is_a: bool) -> bool:
        return self._need_cached_fp8(weight, is_a) and (
            self.use_fp8_bwd_a if is_a else self.use_fp8_bwd_b
        )

    def _needs_refresh_one(
        self,
        weight: torch.Tensor,
        need_i8: bool,
        target_dtype: torch.dtype,
        is_a: bool,
    ) -> bool:
        if not self.cache_quantized_weights or weight.is_meta:
            return False
        key = (weight.data_ptr(), weight._version, weight.device, target_dtype)
        cur_key = self._cache_key_a if is_a else self._cache_key_b
        cur_w_i8 = self._cached_wa_i8 if is_a else self._cached_wb_i8
        cur_w_i8_t = self._cached_wa_i8_t if is_a else self._cached_wb_i8_t
        cur_w_fp8 = self._cached_wa_fp8 if is_a else self._cached_wb_fp8
        cur_w_fp8_t = self._cached_wa_fp8_t if is_a else self._cached_wb_fp8_t
        cur_sw = self._cached_sa if is_a else self._cached_sb
        cur_w_scaled = self._cached_wa_scaled if is_a else self._cached_wb_scaled
        need_i8_t = self._need_cached_i8_t(is_a)
        need_fp8 = self._need_cached_fp8(weight, is_a)
        need_fp8_t = self._need_cached_fp8_t(weight, is_a)
        return not (
            cur_key == key
            and cur_w_scaled is not None
            and cur_sw is not None
            and (not need_i8 or cur_w_i8 is not None)
            and (not need_i8_t or cur_w_i8_t is not None)
            and (not need_fp8 or cur_w_fp8 is not None)
            and (not need_fp8_t or cur_w_fp8_t is not None)
        )

    def _ensure_buffers_one(
        self,
        weight: torch.Tensor,
        need_i8: bool,
        target_dtype: torch.dtype,
        is_a: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        cur_w_i8 = self._cached_wa_i8 if is_a else self._cached_wb_i8
        cur_w_i8_t = self._cached_wa_i8_t if is_a else self._cached_wb_i8_t
        cur_w_fp8 = self._cached_wa_fp8 if is_a else self._cached_wb_fp8
        cur_w_fp8_t = self._cached_wa_fp8_t if is_a else self._cached_wb_fp8_t
        cur_sw = self._cached_sa if is_a else self._cached_sb
        cur_w_scaled = self._cached_wa_scaled if is_a else self._cached_wb_scaled
        need_i8_t = self._need_cached_i8_t(is_a)
        need_fp8 = self._need_cached_fp8(weight, is_a)
        need_fp8_t = self._need_cached_fp8_t(weight, is_a)
        if (
            cur_w_scaled is None
            or cur_w_scaled.shape != weight.shape
            or cur_w_scaled.dtype != target_dtype
            or cur_w_scaled.device != weight.device
        ):
            cur_w_scaled = torch.empty(weight.shape, device=weight.device, dtype=target_dtype)
        if cur_sw is None or cur_sw.device != weight.device or cur_sw.dtype != torch.float32:
            cur_sw = torch.empty((), device=weight.device, dtype=torch.float32)
        if need_i8:
            if (
                cur_w_i8 is None
                or cur_w_i8.shape != weight.shape
                or cur_w_i8.device != weight.device
            ):
                cur_w_i8 = torch.empty(weight.shape, device=weight.device, dtype=torch.int8)
        else:
            cur_w_i8 = None
        if need_i8_t:
            t_shape = (weight.shape[1], weight.shape[0])
            if (
                cur_w_i8_t is None
                or cur_w_i8_t.shape != t_shape
                or cur_w_i8_t.device != weight.device
            ):
                cur_w_i8_t = torch.empty(t_shape, device=weight.device, dtype=torch.int8)
        else:
            cur_w_i8_t = None
        if need_fp8:
            if (
                cur_w_fp8 is None
                or cur_w_fp8.shape != weight.shape
                or cur_w_fp8.device != weight.device
            ):
                cur_w_fp8 = torch.empty(
                    weight.shape, device=weight.device, dtype=torch.float8_e4m3fn
                )
        else:
            cur_w_fp8 = None
        if need_fp8_t:
            t_shape = (weight.shape[1], weight.shape[0])
            if (
                cur_w_fp8_t is None
                or cur_w_fp8_t.shape != t_shape
                or cur_w_fp8_t.device != weight.device
            ):
                cur_w_fp8_t = torch.empty(
                    t_shape, device=weight.device, dtype=torch.float8_e4m3fn
                )
        else:
            cur_w_fp8_t = None
        if is_a:
            self._cached_wa_i8 = cur_w_i8
            self._cached_wa_i8_t = cur_w_i8_t
            self._cached_wa_fp8 = cur_w_fp8
            self._cached_wa_fp8_t = cur_w_fp8_t
            self._cached_sa = cur_sw
            self._cached_wa_scaled = cur_w_scaled
        else:
            self._cached_wb_i8 = cur_w_i8
            self._cached_wb_i8_t = cur_w_i8_t
            self._cached_wb_fp8 = cur_w_fp8
            self._cached_wb_fp8_t = cur_w_fp8_t
            self._cached_sb = cur_sw
            self._cached_wb_scaled = cur_w_scaled
        return cur_w_scaled, cur_sw, cur_w_i8, cur_w_i8_t, cur_w_fp8, cur_w_fp8_t

    def _refresh_one(
        self,
        weight: torch.Tensor,
        need_i8: bool,
        target_dtype: torch.dtype,
        is_a: bool,
        *,
        sw_already_populated: bool = False,
    ) -> bool:
        if not self.cache_quantized_weights or weight.is_meta:
            return False
        if not sw_already_populated and not self._needs_refresh_one(
            weight, need_i8, target_dtype, is_a
        ):
            return False

        key = (weight.data_ptr(), weight._version, weight.device, target_dtype)
        with torch.no_grad():
            cur_w_scaled, cur_sw, cur_w_i8, cur_w_i8_t, cur_w_fp8, cur_w_fp8_t = (
                self._ensure_buffers_one(weight, need_i8, target_dtype, is_a)
            )
            fp8_written = fused_quant_ternary_cached_inplace(
                weight,
                cur_w_scaled,
                cur_sw,
                out_w_i8=cur_w_i8,
                out_w_fp8=cur_w_fp8,
                eps=self.eps,
                is_binary=False,
                use_triton=self.use_triton_kernels,
                sw_already_populated=sw_already_populated,
            )
            if cur_w_i8_t is not None and cur_w_i8 is not None:
                if not cuda_transpose_i8_2d_inplace(cur_w_i8, cur_w_i8_t):
                    cur_w_i8_t.copy_(cur_w_i8.t())
            if cur_w_fp8 is not None:
                if not fp8_written and cur_w_i8 is not None:
                    cur_w_fp8.copy_(cur_w_i8.to(torch.bfloat16).to(torch.float8_e4m3fn))
                if cur_w_fp8_t is not None:
                    if not cuda_transpose_i8_2d_inplace(cur_w_fp8, cur_w_fp8_t):
                        cur_w_fp8_t.copy_(cur_w_fp8.t())

        if is_a:
            self._cache_key_a = key
        else:
            self._cache_key_b = key
        return True

    def refresh_quantized_weight_cache(
        self,
        compute_dtype: torch.dtype | None = None,
        *,
        enable_compiled_cache: bool = True,
    ) -> int:
        """Refresh pre-quantized A & B weight caches in-place; returns number of matrices refreshed (0..2)."""
        if not self.cache_quantized_weights or self.weight_a.is_meta:
            return 0
        target_dtype = compute_dtype if compute_dtype is not None else self.weight_a.dtype
        refreshed = 0
        if self._refresh_one(self.weight_a, self._need_cached_i8(True), target_dtype, is_a=True):
            refreshed += 1
        if self._refresh_one(self.weight_b, self._need_cached_i8(False), target_dtype, is_a=False):
            refreshed += 1
        if enable_compiled_cache:
            self._compiled_cache_active = True
        return refreshed

    def _get_cached_a(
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
        need_i8 = self._need_cached_i8(True)
        need_fp8 = self._need_cached_fp8(self.weight_a, True)
        need_fp8_t = self._need_cached_fp8_t(self.weight_a, True)
        if torch.compiler.is_compiling():
            if (
                self._compiled_cache_active
                and self._cached_wa_scaled is not None
                and self._cached_wa_scaled.dtype == compute_dtype
                and self._cached_sa is not None
                and (not need_i8 or self._cached_wa_i8 is not None)
                and (not self.use_int8_bwd_dx_a or self._cached_wa_i8_t is not None)
                and (not need_fp8 or self._cached_wa_fp8 is not None)
                and (not need_fp8_t or self._cached_wa_fp8_t is not None)
            ):
                return (
                    self._cached_wa_i8,
                    self._cached_sa,
                    self._cached_wa_scaled,
                    self._cached_wa_i8_t,
                    self._cached_wa_fp8,
                    self._cached_wa_fp8_t,
                )
            return None, None, None, None, None, None
        self._refresh_one(self.weight_a, need_i8, compute_dtype, is_a=True)
        return (
            self._cached_wa_i8,
            self._cached_sa,
            self._cached_wa_scaled,
            self._cached_wa_i8_t,
            self._cached_wa_fp8,
            self._cached_wa_fp8_t,
        )

    def _get_cached_b(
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
        need_i8 = self._need_cached_i8(False)
        need_fp8 = self._need_cached_fp8(self.weight_b, False)
        need_fp8_t = self._need_cached_fp8_t(self.weight_b, False)
        if torch.compiler.is_compiling():
            if (
                self._compiled_cache_active
                and self._cached_wb_scaled is not None
                and self._cached_wb_scaled.dtype == compute_dtype
                and self._cached_sb is not None
                and (not need_i8 or self._cached_wb_i8 is not None)
                and (not self.use_int8_bwd_dx_b or self._cached_wb_i8_t is not None)
                and (not need_fp8 or self._cached_wb_fp8 is not None)
                and (not need_fp8_t or self._cached_wb_fp8_t is not None)
            ):
                return (
                    self._cached_wb_i8,
                    self._cached_sb,
                    self._cached_wb_scaled,
                    self._cached_wb_i8_t,
                    self._cached_wb_fp8,
                    self._cached_wb_fp8_t,
                )
            return None, None, None, None, None, None
        self._refresh_one(self.weight_b, need_i8, compute_dtype, is_a=False)
        return (
            self._cached_wb_i8,
            self._cached_sb,
            self._cached_wb_scaled,
            self._cached_wb_i8_t,
            self._cached_wb_fp8,
            self._cached_wb_fp8_t,
        )

    @property
    def accepts_prequant_act(self) -> bool:
        """True when input skips in_norm and enters INT8/BF16 FastTernaryLinearFn directly."""
        return self.in_norm is None and self.fast_ternary_autograd and not self.use_fp8_mm_a

    @property
    def accepts_prequant_fp8(self) -> bool:
        """True when sibling projections can share one FP8 E4M3 quantization of a normalized input."""
        return self.in_norm is None and self.fast_ternary_autograd and self.use_fp8_mm_a

    @property
    def accepts_fused_in_norm(self) -> bool:
        """True when an external input RMSNorm can be fused into FusedRMSNorm(Ternary|FP8)LinearFn."""
        return self.in_norm is None and self.fast_ternary_autograd

    @property
    def accepts_fused_swiglu(self) -> bool:
        """True when SwiGLU(gate, up) can fuse directly into `in_norm` + `weight_a`."""
        return self.in_norm is not None and self.fast_ternary_autograd

    @staticmethod
    def _can_run_fp8_shape(x: torch.Tensor, k: int, n: int, use_fp8: bool) -> bool:
        if not (use_fp8 and x.is_cuda and supports_fp8_matmul(x.device)):
            return False
        m = x.numel() // k if k > 0 else 0
        return m >= 16 and (m % 16 == 0) and (k % 16 == 0) and (n % 16 == 0)

    def forward_from_swiglu(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """Execute fused `self(silu(gate) * up)` without materializing intermediate `[M, K]` BF16."""
        assert self.in_norm is not None
        out_dtype_a = (
            torch.get_autocast_dtype(gate.device.type)
            if torch.is_autocast_enabled()
            else gate.dtype
        )
        cwa, csa, cwas, cwat, cwa_fp8, cwa_fp8_t = self._get_cached_a(out_dtype_a)
        if self._can_run_fp8_shape(gate, self.in_features, self.rank, self.use_fp8_mm_a):
            mid = FusedSwiGLURMSNormFP8LinearFn.apply(
                gate,
                up,
                self.in_norm.weight,
                self.weight_a,
                None,
                self.in_norm.eps,
                self.eps,
                False,
                self.use_triton_kernels,
                cwa,
                csa,
                cwas,
                cwa_fp8,
                cwa_fp8_t,
                self.use_fp8_bwd_a,
                self.fp8_grad_dtype,
                self.fp8_fast_accum_a,
            )
        else:
            mid = FusedSwiGLURMSNormTernaryLinearFn.apply(
                gate,
                up,
                self.in_norm.weight,
                self.weight_a,
                None,
                self.in_norm.eps,
                self.eps,
                False,
                self.use_int8_mm_a,
                self.use_triton_kernels,
                cwa,
                csa,
                cwas,
                self.use_fused_int8_fwd_a,
                self.use_int8_bwd_dx_a,
                cwat,
            )
        out_dtype_b = (
            torch.get_autocast_dtype(mid.device.type)
            if torch.is_autocast_enabled()
            else mid.dtype
        )
        cwb, csb, cwbs, cwbt, cwb_fp8, cwb_fp8_t = self._get_cached_b(out_dtype_b)
        if self._can_run_fp8_shape(mid, self.rank, self.out_features, self.use_fp8_mm_b):
            return FusedRMSNormFP8LinearFn.apply(
                mid,
                self.mid_norm.weight,
                self.weight_b,
                self.bias,
                self.mid_norm.eps,
                self.eps,
                False,
                self.use_triton_kernels,
                cwb,
                csb,
                cwbs,
                cwb_fp8,
                cwb_fp8_t,
                self.use_fp8_bwd_b,
                self.fp8_grad_dtype,
                self.fp8_fast_accum_b,
            )
        if not self.use_fp8_mm_b and mid.is_cuda:
            return FusedRMSNormTernaryLinearFn.apply(
                mid,
                self.mid_norm.weight,
                self.weight_b,
                self.bias,
                self.mid_norm.eps,
                self.eps,
                False,
                self.use_int8_mm_b,
                self.use_triton_kernels,
                cwb,
                csb,
                cwbs,
                self.use_fused_int8_fwd_b,
                self.use_int8_bwd_dx_b,
                cwbt,
            )
        mid_norm = self.mid_norm(mid)
        return FastTernaryLinearFn.apply(
            mid_norm,
            self.weight_b,
            self.bias,
            self.eps,
            False,
            self.use_int8_mm_b,
            self.use_fp8_mm_b,
            self.use_triton_kernels,
            cwb,
            csb,
            cwbs,
            None,
            None,
            self.use_fused_int8_fwd_b,
            self.use_int8_bwd_dx_b,
            cwbt,
            self.use_fp8_bwd_b,
            self.fp8_grad_dtype,
            cwb_fp8,
            cwb_fp8_t,
            None,
            None,
            self.fp8_fast_accum_b,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        prequant_act: tuple[torch.Tensor, torch.Tensor] | None = None,
        prequant_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        eff_in_norm = self.in_norm if self.in_norm is not None else fused_in_norm
        if self.fast_ternary_autograd or self.use_fp8_mm_a:
            out_dtype_a = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled()
                else x.dtype
            )
            cwa, csa, cwas, cwat, cwa_fp8, cwa_fp8_t = self._get_cached_a(out_dtype_a)
            if eff_in_norm is not None and x.is_cuda and self._can_run_fp8_shape(
                x, self.in_features, self.rank, self.use_fp8_mm_a
            ):
                mid = FusedRMSNormFP8LinearFn.apply(
                    x,
                    eff_in_norm.weight,
                    self.weight_a,
                    None,
                    eff_in_norm.eps,
                    self.eps,
                    False,
                    self.use_triton_kernels,
                    cwa,
                    csa,
                    cwas,
                    cwa_fp8,
                    cwa_fp8_t,
                    self.use_fp8_bwd_a,
                    self.fp8_grad_dtype,
                    self.fp8_fast_accum_a,
                )
            elif eff_in_norm is not None and not self.use_fp8_mm_a and x.is_cuda:
                mid = FusedRMSNormTernaryLinearFn.apply(
                    x,
                    eff_in_norm.weight,
                    self.weight_a,
                    None,
                    eff_in_norm.eps,
                    self.eps,
                    False,
                    self.use_int8_mm_a,
                    self.use_triton_kernels,
                    cwa,
                    csa,
                    cwas,
                    self.use_fused_int8_fwd_a,
                    self.use_int8_bwd_dx_a,
                    cwat,
                )
            else:
                x_norm = x if eff_in_norm is None else eff_in_norm(x)
                pq_i8, pq_sx = (
                    prequant_act
                    if (prequant_act is not None and eff_in_norm is None)
                    else (None, None)
                )
                pq_fp8, pq_sx_fp8 = (
                    prequant_fp8
                    if (prequant_fp8 is not None and eff_in_norm is None)
                    else (None, None)
                )
                mid = FastTernaryLinearFn.apply(
                    x_norm,
                    self.weight_a,
                    None,
                    self.eps,
                    False,
                    self.use_int8_mm_a,
                    self.use_fp8_mm_a,
                    self.use_triton_kernels,
                    cwa,
                    csa,
                    cwas,
                    pq_i8,
                    pq_sx,
                    self.use_fused_int8_fwd_a,
                    self.use_int8_bwd_dx_a,
                    cwat,
                    self.use_fp8_bwd_a,
                    self.fp8_grad_dtype,
                    cwa_fp8,
                    cwa_fp8_t,
                    pq_fp8,
                    pq_sx_fp8,
                    self.fp8_fast_accum_a,
                )
        elif self.use_int8_mm_a:
            x_norm = x if eff_in_norm is None else eff_in_norm(x)
            mid = Int8TernaryLinearFn.apply(x_norm, self.weight_a, None, self.eps, False)
        else:
            x_norm = x if eff_in_norm is None else eff_in_norm(x)
            x_q = _ste_activations_8bit(x_norm, self.eps)
            w_a = _ste_ternary_weights(self.weight_a, self.eps)
            if not torch.is_autocast_enabled() and w_a.dtype != x_q.dtype:
                w_a = w_a.to(x_q.dtype)
            mid = F.linear(x_q, w_a)

        if self.fast_ternary_autograd or self.use_fp8_mm_b:
            out_dtype_b = (
                torch.get_autocast_dtype(mid.device.type)
                if torch.is_autocast_enabled()
                else mid.dtype
            )
            cwb, csb, cwbs, cwbt, cwb_fp8, cwb_fp8_t = self._get_cached_b(out_dtype_b)
            if self._can_run_fp8_shape(mid, self.rank, self.out_features, self.use_fp8_mm_b):
                return FusedRMSNormFP8LinearFn.apply(
                    mid,
                    self.mid_norm.weight,
                    self.weight_b,
                    self.bias,
                    self.mid_norm.eps,
                    self.eps,
                    False,
                    self.use_triton_kernels,
                    cwb,
                    csb,
                    cwbs,
                    cwb_fp8,
                    cwb_fp8_t,
                    self.use_fp8_bwd_b,
                    self.fp8_grad_dtype,
                    self.fp8_fast_accum_b,
                )
            if not self.use_fp8_mm_b and mid.is_cuda:
                return FusedRMSNormTernaryLinearFn.apply(
                    mid,
                    self.mid_norm.weight,
                    self.weight_b,
                    self.bias,
                    self.mid_norm.eps,
                    self.eps,
                    False,
                    self.use_int8_mm_b,
                    self.use_triton_kernels,
                    cwb,
                    csb,
                    cwbs,
                    self.use_fused_int8_fwd_b,
                    self.use_int8_bwd_dx_b,
                    cwbt,
                )
            mid_norm = self.mid_norm(mid)
            return FastTernaryLinearFn.apply(
                mid_norm,
                self.weight_b,
                self.bias,
                self.eps,
                False,
                self.use_int8_mm_b,
                self.use_fp8_mm_b,
                self.use_triton_kernels,
                cwb,
                csb,
                cwbs,
                None,
                None,
                self.use_fused_int8_fwd_b,
                self.use_int8_bwd_dx_b,
                cwbt,
                self.use_fp8_bwd_b,
                self.fp8_grad_dtype,
                cwb_fp8,
                cwb_fp8_t,
                None,
                None,
                self.fp8_fast_accum_b,
            )

        mid_norm = self.mid_norm(mid)
        if self.use_int8_mm_b:
            return Int8TernaryLinearFn.apply(
                mid_norm, self.weight_b, self.bias, self.eps, False
            )

        mid_q = _ste_activations_8bit(mid_norm, self.eps)
        w_b = _ste_ternary_weights(self.weight_b, self.eps)
        if not torch.is_autocast_enabled() and w_b.dtype != mid_q.dtype:
            w_b = w_b.to(mid_q.dtype)
            bias = self.bias.to(mid_q.dtype) if self.bias is not None else None
        else:
            bias = self.bias

        return F.linear(mid_q, w_b, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, target_bits={self.target_bits}, "
            f"eff_bits={self.effective_bits_per_param():.4f}"
        )


class CodebookLinear(nn.Module):
    """Vector-quantized sub-1-bit linear layer with STE, EMA updates, and dead-code reset."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        codebook_size: int = 256,
        block_size: int = 16,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 0.5,
        commitment_weight: float = 0.05,
        bias: bool = False,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if in_features % block_size != 0:
            raise ValueError(
                f"CodebookLinear requires in_features ({in_features}) divisible by block_size ({block_size})."
            )
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}.")

        self.in_features = in_features
        self.out_features = out_features
        self.codebook_size = codebook_size
        self.block_size = block_size
        self.num_blocks = (out_features * in_features) // block_size
        self.ema_decay = ema_decay
        self.dead_code_threshold = dead_code_threshold
        self.commitment_weight = commitment_weight
        self.eps = eps

        self.norm = RMSNorm(in_features, eps=eps)
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.register_buffer("codebook", torch.zeros((codebook_size, block_size), dtype=torch.float32))
        self.register_buffer(
            "ema_cluster_size", torch.ones((codebook_size,), dtype=torch.float32)
        )
        self.register_buffer(
            "ema_weight_sum", torch.zeros((codebook_size, block_size), dtype=torch.float32)
        )

        self.last_active_codes: int = 0
        self.last_utilization_pct: float = 0.0
        self.last_codebook_perplexity: float = 0.0
        self.last_dead_code_resets: int = 0
        self.total_dead_code_resets: int = 0
        self._pending_commitment_loss: torch.Tensor | None = None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

        with torch.no_grad():
            blocks = self.weight.detach().float().view(-1, self.block_size)
            n_blocks = blocks.shape[0]
            if n_blocks >= self.codebook_size:
                perm = torch.randperm(n_blocks)[: self.codebook_size]
                init_codes = blocks[perm].clone()
            else:
                idx = torch.randint(0, n_blocks, (self.codebook_size,))
                init_codes = blocks[idx].clone() + torch.randn_like(self.codebook) * 1e-4

            init_size = max(1.0, float(n_blocks) / float(self.codebook_size))
            self.codebook.copy_(init_codes)
            self.ema_cluster_size.fill_(init_size)
            self.ema_weight_sum.copy_(init_codes * init_size)

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    def index_bits_per_param(self) -> float:
        return math.log2(self.codebook_size) / float(self.block_size)

    def amortized_bits_per_param(self, codebook_dtype_bits: int = 16) -> float:
        index_bits = self.num_blocks * math.log2(self.codebook_size)
        table_bits = self.codebook_size * self.block_size * codebook_dtype_bits
        return (index_bits + table_bits) / float(self.virtual_weight_count)

    def pop_commitment_loss(self) -> torch.Tensor | None:
        loss = self._pending_commitment_loss
        self._pending_commitment_loss = None
        return loss

    @torch.no_grad()
    def _assign_and_measure(self, w_blocks_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_fp32 = self.codebook.float()
        w_sq = w_blocks_fp32.pow(2).sum(dim=1, keepdim=True)
        c_sq = c_fp32.pow(2).sum(dim=1).unsqueeze(0)
        dists = w_sq + c_sq - 2.0 * (w_blocks_fp32 @ c_fp32.t())
        indices = dists.argmin(dim=1)

        counts = torch.bincount(indices, minlength=self.codebook_size)
        active = int((counts > 0).sum().item())
        self.last_active_codes = active
        self.last_utilization_pct = 100.0 * active / float(self.codebook_size)

        probs = counts.float() / float(max(1, self.num_blocks))
        nz = probs[probs > 0]
        entropy = -(nz * nz.log()).sum()
        self.last_codebook_perplexity = float(torch.exp(entropy).item())
        return indices, counts

    @torch.no_grad()
    def _ema_update_and_reset_dead(
        self,
        w_blocks_fp32: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
    ) -> None:
        cluster_sum = torch.zeros_like(self.codebook)
        cluster_sum.index_add_(0, indices, w_blocks_fp32)

        self.ema_cluster_size.mul_(self.ema_decay).add_(counts.float(), alpha=1.0 - self.ema_decay)
        self.ema_weight_sum.mul_(self.ema_decay).add_(cluster_sum, alpha=1.0 - self.ema_decay)

        total_size = self.ema_cluster_size.sum().clamp(min=self.eps)
        smoothed = (
            (self.ema_cluster_size + self.eps)
            / (total_size + self.codebook_size * self.eps)
            * total_size
        )
        self.codebook.copy_(self.ema_weight_sum / smoothed.unsqueeze(1).clamp(min=self.eps))

        dead_mask = self.ema_cluster_size < self.dead_code_threshold
        num_dead = int(dead_mask.sum().item())
        self.last_dead_code_resets = num_dead
        if num_dead > 0:
            self.total_dead_code_resets += num_dead
            rand_idx = torch.randint(0, w_blocks_fp32.shape[0], (num_dead,), device=w_blocks_fp32.device)
            noise_scale = float(w_blocks_fp32.std().clamp(min=1e-4).item()) * 1e-3
            replacement = w_blocks_fp32[rand_idx] + torch.randn(
                (num_dead, self.block_size),
                device=w_blocks_fp32.device,
                dtype=torch.float32,
            ) * noise_scale
            reset_size = max(1.0, self.dead_code_threshold * 2.0)
            self.codebook[dead_mask] = replacement
            self.ema_cluster_size[dead_mask] = reset_size
            self.ema_weight_sum[dead_mask] = replacement * reset_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = _ste_activations_8bit(self.norm(x), self.eps)

        w_blocks = self.weight.view(-1, self.block_size)
        w_blocks_fp32 = w_blocks.detach().float()
        indices, counts = self._assign_and_measure(w_blocks_fp32)

        w_q_blocks = F.embedding(indices, self.codebook).detach()

        if self.training and torch.is_grad_enabled():
            if self.commitment_weight > 0.0:
                self._pending_commitment_loss = (
                    F.mse_loss(w_blocks.float(), w_q_blocks.float()) * self.commitment_weight
                )
            else:
                self._pending_commitment_loss = None
            self._ema_update_and_reset_dead(w_blocks_fp32, indices, counts)
        else:
            self._pending_commitment_loss = None

        w_ste = (w_blocks + (w_q_blocks.to(w_blocks.dtype) - w_blocks).detach()).view_as(
            self.weight
        )

        if not torch.is_autocast_enabled() and w_ste.dtype != x_q.dtype:
            w_ste = w_ste.to(x_q.dtype)
            bias = self.bias.to(x_q.dtype) if self.bias is not None else None
        else:
            bias = self.bias

        return F.linear(x_q, w_ste, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"codebook_size={self.codebook_size}, block_size={self.block_size}, "
            f"index_bits={self.index_bits_per_param():.4f}"
        )
