"""Sub-1-Bit Linear layers for Milestone 2B (0.5 Bit & 0.25 Bit experiments).

Provides two config-selectable layers while leaving BitLinear (1.58-bit reference) untouched:
1. LowRankBitLinear: Factorized ternary (1.58-bit) low-rank matrices A (r x in) and B (out x r)
   whose rank r is solved directly from target_bits (e.g. 0.5 or 0.25 bits per virtual parameter).
2. CodebookLinear: Block-wise Vector Quantization (e.g. 256 entries, block_size=16 for 0.5 bit or
   32 for 0.25 bit) with STE, EMA codebook updates, dead-code reset against codebook collapse,
   optional VQ commitment loss, and live utilization diagnostics.

Design invariants (AGENTS.md):
- Master weights remain strictly in FP32 while forward/backward runs under BF16 autocast.
- Zero silent fallbacks; shape/divisibility violations raise immediately.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bitlinear import FastTernaryLinearFn, Int8TernaryLinearFn, RMSNorm, should_use_int8_mm
from .triton_kernels import fused_quant_ternary_int8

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
        self._cache_key_a: tuple[int, int, torch.device] | None = None
        self._cached_wa_i8: torch.Tensor | None = None
        self._cached_sa: torch.Tensor | None = None
        self._cache_key_b: tuple[int, int, torch.device] | None = None
        self._cached_wb_i8: torch.Tensor | None = None
        self._cached_sb: torch.Tensor | None = None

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

    def _get_cached_a(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.cache_quantized_weights or torch.compiler.is_compiling():
            return None, None
        key = (self.weight_a.data_ptr(), self.weight_a._version, self.weight_a.device)
        if self._cache_key_a == key and self._cached_wa_i8 is not None and self._cached_sa is not None:
            return self._cached_wa_i8, self._cached_sa
        with torch.no_grad():
            wa_i8, sa = fused_quant_ternary_int8(
                self.weight_a, eps=self.eps, is_binary=False, use_triton=self.use_triton_kernels
            )
        self._cache_key_a = key
        self._cached_wa_i8 = wa_i8
        self._cached_sa = sa
        return wa_i8, sa

    def _get_cached_b(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.cache_quantized_weights or torch.compiler.is_compiling():
            return None, None
        key = (self.weight_b.data_ptr(), self.weight_b._version, self.weight_b.device)
        if self._cache_key_b == key and self._cached_wb_i8 is not None and self._cached_sb is not None:
            return self._cached_wb_i8, self._cached_sb
        with torch.no_grad():
            wb_i8, sb = fused_quant_ternary_int8(
                self.weight_b, eps=self.eps, is_binary=False, use_triton=self.use_triton_kernels
            )
        self._cache_key_b = key
        self._cached_wb_i8 = wb_i8
        self._cached_sb = sb
        return wb_i8, sb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.in_norm is None else self.in_norm(x)
        if self.fast_ternary_autograd or self.use_fp8_mm_a:
            cwa, csa = self._get_cached_a()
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
            )
        elif self.use_int8_mm_a:
            mid = Int8TernaryLinearFn.apply(x_norm, self.weight_a, None, self.eps, False)
        else:
            x_q = _ste_activations_8bit(x_norm, self.eps)
            w_a = _ste_ternary_weights(self.weight_a, self.eps)
            if not torch.is_autocast_enabled() and w_a.dtype != x_q.dtype:
                w_a = w_a.to(x_q.dtype)
            mid = F.linear(x_q, w_a)

        mid_norm = self.mid_norm(mid)
        if self.fast_ternary_autograd or self.use_fp8_mm_b:
            cwb, csb = self._get_cached_b()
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
            )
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

        # Codebook & EMA state live as FP32 buffers (updated via EMA, not AdamW)
        self.register_buffer("codebook", torch.zeros((codebook_size, block_size), dtype=torch.float32))
        self.register_buffer(
            "ema_cluster_size", torch.ones((codebook_size,), dtype=torch.float32)
        )
        self.register_buffer(
            "ema_weight_sum", torch.zeros((codebook_size, block_size), dtype=torch.float32)
        )

        # Live diagnostics updated every forward pass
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

        # Seed initial codebook entries directly from actual initial weight blocks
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
        """Pure index bitrate: log2(codebook_size) / block_size (e.g. 0.50 or 0.25)."""
        return math.log2(self.codebook_size) / float(self.block_size)

    def amortized_bits_per_param(self, codebook_dtype_bits: int = 16) -> float:
        """Index bitrate plus amortized storage cost of the K x B codebook table."""
        index_bits = self.num_blocks * math.log2(self.codebook_size)
        table_bits = self.codebook_size * self.block_size * codebook_dtype_bits
        return (index_bits + table_bits) / float(self.virtual_weight_count)

    def pop_commitment_loss(self) -> torch.Tensor | None:
        """Return and clear pending VQ commitment loss so autograd graphs never leak across steps."""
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

        # Laplace smoothing preserves total cluster mass and avoids division by zero
        total_size = self.ema_cluster_size.sum().clamp(min=self.eps)
        smoothed = (
            (self.ema_cluster_size + self.eps)
            / (total_size + self.codebook_size * self.eps)
            * total_size
        )
        self.codebook.copy_(self.ema_weight_sum / smoothed.unsqueeze(1).clamp(min=self.eps))

        # Dead-code reset against codebook collapse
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

        # Gather quantized weight blocks BEFORE any in-place EMA buffer update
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
