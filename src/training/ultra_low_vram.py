"""Ultra-Low-VRAM Training Primitives (Research Fork: exp/ultra-low-vram-8b).

Implements three isolated, composable memory-compression research strategies on top of
DummyQwenHybridModel without altering existing `main` training paths:

1. Experiment 1 — "2-Bit-on-GPU + Master-in-RAM" (`Offload2BitEngine`):
   - Linear weights live in GPU VRAM strictly as 2-bit packed uint8 ternary codes (0.25 B/param)
     plus a scalar FP32 absmean scale.
   - BF16 master weights (2 B/param) and block-wise INT4 optimizer states (1.03 B/param) live
     in host CPU RAM and stream layer-by-layer through ONE reusable GPU scratch buffer during
     optimizer step (with instant GPU 2-bit repack + PCIe timing telemetry).
   - Optional CPU-offloaded sparse Engram tables (0 MiB VRAM for 250M-536M Engram weights).

2. Experiment 2 — In-Backward Fused Layer-Update (LOMO Principle, ~0 B Gradient VRAM):
   - Supports BOTH:
     (a) `PureGPULOMOOptimizer`: PyTorch `register_post_accumulate_grad_hook` fires 1-pass CUDA
         BF16+SR+INT4 AdamW the microsecond each parameter's gradient finishes and immediately sets
         `param.grad = None` before earlier layers run backward (~3.03 B/param total GPU VRAM).
     (b) `Offload2BitEngine(..., in_backward_step=True)`: Fires layerwise CPU<->GPU master
         update + 2-bit repack directly inside each linear matrix's backward pass, eliminating
         BOTH persistent GPU gradients AND persistent CPU gradient buffers at `grad_accum=1`
         (~0.25 B/param GPU VRAM + 3.03 B/param CPU RAM!).

3. Experiment 3 — Pure-GPU 1-Byte Master Weights + SR + INT4 States (`PureGPU1ByteMasterEngine`):
   - Zero CPU offload! Linear master weights live in GPU VRAM as either:
     - `fp8_e4m3` (1.00 B/param, 3-bit mantissa) + INT4 states -> 2.03 B/param static.
     - `int8_block` (1.016 B/param, 7-bit mantissa + FP32 scale/256) + INT4 states -> 2.05 B/param.
   - Supports exact IEEE-754 Stochastic Rounding vs RNE control and measures exact ternary
     `weight_flip_rate` (% of weights crossing {-1, 0, +1} boundaries per step).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.bitlinear import BitLinear, RMSNorm, should_use_int8_mm
from src.model.cuda_kernels import (
    cuda_bf16_sr_int4_adamw_inplace,
    cuda_dequant_fp8_e4m3_to_bf16,
    cuda_dequant_int8_block_to_bf16,
    cuda_fp8_e4m3_sr_int4_adamw_inplace,
    cuda_int8_master_sr_int4_adamw_inplace,
    cuda_pack_ternary_2bit_bf16,
    cuda_unpack_ternary_2bit,
)
from src.model.engram import EngramTable
from src.model.packed import pack_ternary_2bit, unpack_ternary_2bit
from src.model.sub1bit import LowRankBitLinear
from src.model.triton_kernels import fused_quant_act_int8, fused_quant_ternary_int8
from src.training.low_precision_optim import BF16MasterAdamW, _update_int4_chunk_inplace


def _pack_2bit_fast(w_gpu_bf16: torch.Tensor, eps: float, is_binary: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a 2D BF16 GPU weight matrix into 2-bit uint8 + scalar FP32 scale."""
    sw = w_gpu_bf16.abs().mean(dtype=torch.float32).clamp_(min=eps)
    packed = cuda_pack_ternary_2bit_bf16(w_gpu_bf16, sw, is_binary=is_binary)
    if packed is not None:
        return packed, sw
    return pack_ternary_2bit(w_gpu_bf16, eps=eps, is_binary=is_binary)


def _pack_2bit_into(
    w_gpu_bf16: torch.Tensor,
    dst_packed: torch.Tensor,
    dst_scale: torch.Tensor,
    eps: float,
    is_binary: bool,
) -> None:
    """In-place 2-bit repack from GPU BF16 master into resident GPU `dst_packed` & `dst_scale`."""
    sw = w_gpu_bf16.abs().mean(dtype=torch.float32).clamp_(min=eps)
    dst_scale.copy_(sw)
    res = cuda_pack_ternary_2bit_bf16(w_gpu_bf16, dst_scale, out_packed=dst_packed, is_binary=is_binary)
    if res is None:
        p, s = pack_ternary_2bit(w_gpu_bf16, eps=eps, is_binary=is_binary)
        dst_packed.copy_(p)
        dst_scale.copy_(s)


def _unpack_2bit_fast(packed: torch.Tensor, cols: int, dtype: torch.dtype) -> torch.Tensor:
    res = cuda_unpack_ternary_2bit(packed, cols, dtype=dtype)
    if res is not None:
        return res
    return unpack_ternary_2bit(packed, cols, dtype)


# ---------------------------------------------------------------------------
# Reusable GPU Scratch Pool (1 buffer sized to largest single weight matrix!)
# ---------------------------------------------------------------------------
class _LayerScratchPool:
    """Single reusable GPU scratch workspace for streaming layerwise optimizer updates."""

    def __init__(self, device: torch.device, block_size: int = 256) -> None:
        self.device = device
        self.block_size = block_size
        self.cap_elems = 0
        self.w_buf: torch.Tensor | None = None
        self.g_buf: torch.Tensor | None = None
        self.mq_buf: torch.Tensor | None = None
        self.vq_buf: torch.Tensor | None = None
        self.msc_buf: torch.Tensor | None = None
        self.vsc_buf: torch.Tensor | None = None

    def ensure(self, n_elems: int) -> None:
        padded = ((n_elems + self.block_size - 1) // self.block_size) * self.block_size
        if padded <= self.cap_elems and self.w_buf is not None:
            return
        self.cap_elems = padded
        nb = padded // self.block_size
        pb = padded // 2
        self.w_buf = torch.empty(padded, device=self.device, dtype=torch.bfloat16)
        self.g_buf = torch.empty(padded, device=self.device, dtype=torch.bfloat16)
        self.mq_buf = torch.empty(pb, device=self.device, dtype=torch.uint8)
        self.vq_buf = torch.empty(pb, device=self.device, dtype=torch.uint8)
        self.msc_buf = torch.empty(nb, device=self.device, dtype=torch.float32)
        self.vsc_buf = torch.empty(nb, device=self.device, dtype=torch.float32)


# ---------------------------------------------------------------------------
# Offloaded 2-Bit Weight Slot (GPU 0.25 B/param + CPU 3.03 B/param Master & INT4)
# ---------------------------------------------------------------------------
class Offloaded2BitWeightSlot:
    """Holds one linear weight matrix: 2-bit packed in GPU VRAM, BF16 master + INT4 states in RAM."""

    def __init__(
        self,
        name: str,
        init_weight_bf16: torch.Tensor,
        *,
        device: torch.device,
        eps: float = 1e-5,
        is_binary: bool = False,
        block_size: int = 256,
        pin_master: bool = False,
        offload_grad_to_cpu: bool = True,
        in_backward_step: bool = False,
    ) -> None:
        assert init_weight_bf16.ndim == 2
        self.name = name
        self.out_features, self.in_features = int(init_weight_bf16.shape[0]), int(init_weight_bf16.shape[1])
        self.n_elems = self.out_features * self.in_features
        self.device = device
        self.eps = eps
        self.is_binary = is_binary
        self.block_size = block_size
        self.offload_grad_to_cpu = offload_grad_to_cpu
        self.in_backward_step = in_backward_step

        # 1. Pack to 2-bit directly on GPU (transient BF16 freed right after packing!)
        w_tmp = init_weight_bf16.detach().to(device=device, dtype=torch.bfloat16).contiguous()
        self.packed_w, self.scale_w = _pack_2bit_fast(w_tmp, eps=eps, is_binary=is_binary)
        del w_tmp

        # 2. Store BF16 master + INT4 optimizer states strictly in CPU RAM (3.03 B/param)
        w_cpu = init_weight_bf16.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(-1)
        if pin_master and device.type == "cuda":
            w_cpu = w_cpu.pin_memory()
        self.master_cpu = w_cpu

        padded_n = ((self.n_elems + block_size - 1) // block_size) * block_size
        num_blocks = padded_n // block_size
        packed_bytes = padded_n // 2
        self.padded_n = padded_n
        self.num_blocks = num_blocks
        self.packed_bytes = packed_bytes

        self.mq_cpu = torch.full((packed_bytes,), 0x88, dtype=torch.uint8)
        self.msc_cpu = torch.zeros((num_blocks,), dtype=torch.float32)
        self.vq_cpu = torch.zeros((packed_bytes,), dtype=torch.uint8)
        self.vsc_cpu = torch.zeros((num_blocks,), dtype=torch.float32)
        if pin_master and device.type == "cuda":
            self.mq_cpu = self.mq_cpu.pin_memory()
            self.msc_cpu = self.msc_cpu.pin_memory()
            self.vq_cpu = self.vq_cpu.pin_memory()
            self.vsc_cpu = self.vsc_cpu.pin_memory()

        # Gradient accumulator (allocated lazily; ZERO persistent grad memory in pure LOMO GA=1!)
        self.grad_buf: torch.Tensor | None = None
        self.grad_sq_norm: float = 0.0
        self.step_count: int = 0

        # Reference to parent engine for in-backward LOMO trigger & PCIe telemetry
        self.engine: Offload2BitEngine | None = None
        self.slot_idx: int = 0

    def receive_grad(self, dw_gpu: torch.Tensor) -> None:
        """Handle transient `dw_gpu` produced by backward pass of this matrix."""
        eng = self.engine
        dw_flat = dw_gpu.detach().to(torch.bfloat16).contiguous().view(-1)

        if self.in_backward_step and eng is not None:
            if eng.grad_accum_steps == 1:
                # Pure LOMO: update immediately on GPU from transient dw_gpu, ZERO grad storage!
                eng.update_single_slot_on_gpu(self, dw_flat, clip_scale=None, per_layer_clip=eng.per_layer_clip)
                return
            # Multi-microbatch LOMO: accumulate in CPU RAM for 0..ga-2, fire update on last microbatch!
            if not eng.is_last_microbatch:
                if dw_flat.is_cuda:
                    torch.cuda.synchronize(dw_flat.device)
                t0 = time.perf_counter()
                g_cpu = dw_flat.to("cpu")
                eng.last_step_pcie_ms += (time.perf_counter() - t0) * 1e3
                if self.grad_buf is None:
                    self.grad_buf = g_cpu
                else:
                    self.grad_buf.add_(g_cpu)
                return
            else:
                if self.grad_buf is not None:
                    eng.scratch.ensure(self.n_elems)
                    assert eng.scratch.g_buf is not None
                    if dw_flat.is_cuda:
                        torch.cuda.synchronize(dw_flat.device)
                    t0 = time.perf_counter()
                    g_prev_gpu = eng.scratch.g_buf[: self.n_elems]
                    g_prev_gpu.copy_(self.grad_buf)
                    if dw_flat.is_cuda:
                        torch.cuda.synchronize(dw_flat.device)
                    eng.last_step_pcie_ms += (time.perf_counter() - t0) * 1e3
                    dw_flat = dw_flat + g_prev_gpu
                    self.grad_buf = None
                eng.update_single_slot_on_gpu(self, dw_flat, clip_scale=None, per_layer_clip=eng.per_layer_clip)
                return

        # Experiment 1 (End-of-Step Layerwise Offload): accumulate grad until optimizer.step()
        if self.offload_grad_to_cpu:
            if dw_flat.is_cuda:
                torch.cuda.synchronize(dw_flat.device)
            t0 = time.perf_counter()
            g_cpu = dw_flat.to("cpu")
            if eng is not None:
                eng.last_step_pcie_ms += (time.perf_counter() - t0) * 1e3
            if self.grad_buf is None:
                self.grad_buf = g_cpu
            else:
                self.grad_buf.add_(g_cpu)
        else:
            if self.grad_buf is None:
                self.grad_buf = dw_flat.clone()
            else:
                self.grad_buf.add_(dw_flat)

    def clear_grad(self) -> None:
        self.grad_buf = None
        self.grad_sq_norm = 0.0


class _Offloaded2BitLinearFn(torch.autograd.Function):
    """Autograd Function reading ONLY 2-bit GPU weights & routing dw to Offloaded2BitWeightSlot."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        slot: Offloaded2BitWeightSlot,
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
        m, k = x_i8.shape
        n = slot.out_features

        if use_int8_fwd and x_i8.is_cuda and m > 16 and (k % 8 == 0) and (n % 8 == 0):
            w_i8 = _unpack_2bit_fast(slot.packed_w, k, torch.int8)
            y_i32 = torch._int_mm(x_i8, w_i8.t())
            del w_i8
            y_2d = (y_i32.float() * (sx * (slot.scale_w * (1.0 / 127.0)))).to(out_dtype)
            if bias is not None:
                y_2d = y_2d + bias.to(out_dtype)
        else:
            scale_x = (sx * (slot.scale_w * (1.0 / 127.0))).to(out_dtype)
            x_q = x_i8.to(out_dtype).mul_(scale_x)
            w_bf = _unpack_2bit_fast(slot.packed_w, k, out_dtype)
            b_q = bias.to(out_dtype) if bias is not None else None
            y_2d = F.linear(x_q, w_bf, b_q)
            del w_bf

        ctx.save_for_backward(x_i8, sx)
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
        x_i8, sx = ctx.saved_tensors
        slot: Offloaded2BitWeightSlot = ctx.slot
        cdtype = ctx.compute_dtype
        dy = grad_out.reshape(-1, grad_out.shape[-1]).to(cdtype)

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            w_bf = _unpack_2bit_fast(slot.packed_w, slot.in_features, cdtype)
            dx = (dy @ w_bf) * slot.scale_w.to(cdtype)
            del w_bf
            grad_x = dx.to(ctx.x_dtype).view(ctx.orig_shape)

        # Compute dw transiently & dispatch immediately to slot (Exp 1 accum OR Exp 2 LOMO update!)
        x_q = x_i8.to(cdtype).mul_((sx * (1.0 / 127.0)).to(cdtype))
        dw = dy.t() @ x_q
        del x_q
        slot.receive_grad(dw)
        del dw

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            grad_b = dy.float().sum(dim=0).to(ctx.bias_dtype)

        return grad_x, grad_b, None, None


class Offloaded2BitLinearModule(nn.Module):
    """Drop-in replacement for BitLinear holding ONLY 2-bit weights on GPU."""

    def __init__(self, orig: BitLinear, slot: Offloaded2BitWeightSlot) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.mode = orig.mode
        self.eps = orig.eps
        self.skip_input_norm = orig.skip_input_norm
        self.use_int8_mm = orig.use_int8_mm
        self.norm = orig.norm
        self.bias = orig.bias
        self.slot = slot
        # Register GPU packed buffers so .to()/state_dict/memory accounting see them cleanly
        self.register_buffer("packed_weight", slot.packed_w)
        self.register_buffer("weight_scale", slot.scale_w)

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    def effective_bits_per_param(self) -> float:
        return math.log2(3.0) if self.mode == "1.58bit" else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.norm is None else self.norm(x)
        return _Offloaded2BitLinearFn.apply(x_norm, self.bias, self.slot, self.use_int8_mm)


class Offloaded2BitLowRankModule(nn.Module):
    """Drop-in replacement for LowRankBitLinear holding ONLY 2-bit A & B on GPU."""

    def __init__(
        self,
        orig: LowRankBitLinear,
        slot_a: Offloaded2BitWeightSlot,
        slot_b: Offloaded2BitWeightSlot,
    ) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.rank = orig.rank
        self.target_bits = orig.target_bits
        self.eps = orig.eps
        self.skip_input_norm = orig.skip_input_norm
        self.use_int8_mm_a = orig.use_int8_mm_a
        self.use_int8_mm_b = orig.use_int8_mm_b
        self.in_norm = orig.in_norm
        self.mid_norm = orig.mid_norm
        self.bias = orig.bias
        self.slot_a = slot_a
        self.slot_b = slot_b
        self.register_buffer("packed_weight_a", slot_a.packed_w)
        self.register_buffer("scale_a", slot_a.scale_w)
        self.register_buffer("packed_weight_b", slot_b.packed_w)
        self.register_buffer("scale_b", slot_b.scale_w)

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    @property
    def stored_weight_count(self) -> int:
        return self.rank * (self.in_features + self.out_features)

    def effective_bits_per_param(self) -> float:
        return (self.stored_weight_count * math.log2(3.0)) / float(self.virtual_weight_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.in_norm is None else self.in_norm(x)
        mid = _Offloaded2BitLinearFn.apply(x_norm, None, self.slot_a, self.use_int8_mm_a)
        mid_norm = self.mid_norm(mid)
        return _Offloaded2BitLinearFn.apply(mid_norm, self.bias, self.slot_b, self.use_int8_mm_b)


# ---------------------------------------------------------------------------
# Sparse CPU-Offloaded Trainable Engram Table (0 MiB VRAM for 250M-536M table!)
# ---------------------------------------------------------------------------
class _SparseCPUEngramLookupFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, indices_gpu: torch.Tensor, table_cpu: torch.Tensor, holder: list[Any]) -> torch.Tensor:
        idx_cpu = indices_gpu.detach().to("cpu", dtype=torch.long)
        # Gather ONLY active rows on CPU (~0.75 MB per microbatch!) and transfer to GPU
        emb_cpu = F.embedding(idx_cpu, table_cpu)
        ctx.idx_cpu = idx_cpu
        ctx.holder = holder
        ctx.gpu_device = indices_gpu.device
        return emb_cpu.to(device=indices_gpu.device, non_blocking=False)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[None, None, None]:
        d_cpu = grad_out.detach().to("cpu", dtype=torch.float32)
        ctx.holder.append((ctx.idx_cpu, d_cpu))
        return None, None, None


class TrainableCPUOffloadEngram(nn.Module):
    """Keeps EngramTable.embeddings (hundreds of MB / GB) in CPU RAM with sparse CPU AdamW updates."""

    def __init__(self, orig: EngramTable, *, lr: float = 3e-4, weight_decay: float = 0.05) -> None:
        super().__init__()
        self.hidden_size = orig.hidden_size
        self.table_size = orig.table_size
        self.ngram_orders = orig.ngram_orders
        self.num_heads = orig.num_heads
        self.head_dim = orig.head_dim
        self.num_tables = orig.num_tables
        self.engram_dim = orig.engram_dim
        self.conv_kernel_size = orig.conv_kernel_size

        # Move ONLY the giant embedding table to CPU RAM; keep tiny gate/norm/conv on GPU
        self.table_cpu = orig.embeddings.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        self.m_cpu = torch.zeros_like(self.table_cpu, dtype=torch.bfloat16)
        self.v_cpu = torch.zeros_like(self.table_cpu, dtype=torch.bfloat16)
        self.step_count = 0
        self.lr = lr
        self.weight_decay = weight_decay
        self._pending_grads: list[tuple[torch.Tensor, torch.Tensor]] = []

        # Free GPU embedding memory immediately!
        orig.embeddings = nn.Embedding(1, 1)
        self.key_proj = orig.key_proj
        self.value_proj = orig.value_proj
        self.key_norm = orig.key_norm
        self.query_norm = orig.query_norm
        self.conv_norm = orig.conv_norm
        self.conv = orig.conv
        self.register_buffer("hash_seeds", orig.hash_seeds.detach().clone(), persistent=False)
        self.register_buffer("hash_mults", orig.hash_mults.detach().clone(), persistent=False)
        self.register_buffer("table_offsets", orig.table_offsets.detach().clone(), persistent=False)

    def compute_hash_indices(self, token_ids: torch.Tensor) -> torch.Tensor:
        from src.model.engram import _HASH_MOD

        batch_size, seq_len = token_ids.shape
        max_order = max(self.ngram_orders)
        tokens = token_ids.to(torch.int64) + 1
        padded = F.pad(tokens, (max_order - 1, 0), value=0)

        index_chunks: list[torch.Tensor] = []
        table_idx = 0
        for order in self.ngram_orders:
            h_end = table_idx + self.num_heads
            h = self.hash_seeds[table_idx:h_end].view(1, 1, self.num_heads).expand(batch_size, seq_len, self.num_heads)
            mults = self.hash_mults[table_idx:h_end, :order]
            offsets = self.table_offsets[table_idx:h_end].view(1, 1, self.num_heads)
            for k in range(order):
                start = (max_order - 1) - k
                tok_k = padded[:, start : start + seq_len].unsqueeze(-1)
                h = torch.remainder(h * mults[:, k].view(1, 1, self.num_heads) + tok_k, _HASH_MOD)
            index_chunks.append(torch.remainder(h, self.table_size) + offsets)
            table_idx = h_end
        return torch.cat(index_chunks, dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_ids: torch.Tensor,
        precomputed_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        indices = precomputed_indices if precomputed_indices is not None else self.compute_hash_indices(token_ids)
        emb = _SparseCPUEngramLookupFn.apply(indices, self.table_cpu, self._pending_grads)
        emb = emb.to(hidden_states.dtype).reshape(
            hidden_states.shape[0], hidden_states.shape[1], self.engram_dim
        )
        k = self.key_proj(emb)
        v = self.value_proj(emb)
        q_norm = self.query_norm(hidden_states)
        k_norm = self.key_norm(k)
        dot = (q_norm * k_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate = torch.sigmoid(dot * (1.0 / math.sqrt(self.hidden_size))).to(v.dtype)
        gated_v = gate * v
        conv_in = self.conv_norm(gated_v).transpose(1, 2)
        conv_in = F.pad(conv_in, (self.conv_kernel_size - 1, 0))
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out

    @torch.no_grad()
    def step_sparse_cpu(
        self,
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        grad_scale: float = 1.0,
    ) -> float:
        """Apply sparse AdamW on ONLY the unique rows touched in this step (~0.5-1.5 ms on CPU!)."""
        if not self._pending_grads:
            return 0.0
        self.step_count += 1
        beta1, beta2 = betas
        bc1 = 1.0 - beta1**self.step_count
        bc2 = 1.0 - beta2**self.step_count
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        decay = 1.0 - lr * weight_decay

        all_idx = torch.cat([idx.reshape(-1) for idx, _ in self._pending_grads], dim=0)
        all_g = torch.cat([g.reshape(-1, self.head_dim) for _, g in self._pending_grads], dim=0)
        self._pending_grads.clear()

        uniq_idx, inv = torch.unique(all_idx, return_inverse=True)
        g_uniq = torch.zeros((uniq_idx.numel(), self.head_dim), dtype=torch.float32)
        g_uniq.index_add_(0, inv, all_g)
        if grad_scale != 1.0:
            g_uniq.mul_(grad_scale)
        gnorm_sq = float(g_uniq.pow(2).sum().item())

        w_sub = self.table_cpu[uniq_idx].float()
        m_sub = self.m_cpu[uniq_idx].float()
        v_sub = self.v_cpu[uniq_idx].float()

        m_sub.mul_(beta1).add_(g_uniq, alpha=1.0 - beta1)
        v_sub.mul_(beta2).addcmul_(g_uniq, g_uniq, value=1.0 - beta2)
        denom = v_sub.sqrt().mul_(inv_sqrt_bc2).add_(eps)
        w_sub.mul_(decay).addcdiv_(m_sub, denom, value=-step_size)

        self.table_cpu[uniq_idx] = w_sub.to(torch.bfloat16)
        self.m_cpu[uniq_idx] = m_sub.to(torch.bfloat16)
        self.v_cpu[uniq_idx] = v_sub.to(torch.bfloat16)
        return gnorm_sq


# ---------------------------------------------------------------------------
# Engine for Experiment 1 ("2-Bit GPU + RAM Master") & Experiment 2B (LOMO-2Bit)
# ---------------------------------------------------------------------------
class Offload2BitEngine:
    """Converts linear layers to 2-bit GPU + CPU RAM master/INT4 states and drives layerwise updates."""

    def __init__(
        self,
        model: nn.Module,
        *,
        device: torch.device,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        block_size: int = 256,
        grad_clip_norm: float = 1.0,
        per_layer_clip: float = 0.25,
        grad_accum_steps: int = 1,
        pin_master: bool = False,
        offload_grads_to_cpu: bool = True,
        in_backward_step: bool = False,
        offload_engram_to_cpu: bool = False,
        sr_seed: int = 42,
    ) -> None:
        self.model = model
        self.device = device
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.block_size = block_size
        self.grad_clip_norm = grad_clip_norm
        self.per_layer_clip = per_layer_clip
        self.grad_accum_steps = grad_accum_steps
        self.offload_grads_to_cpu = offload_grads_to_cpu
        self.in_backward_step = in_backward_step
        self.sr_seed = sr_seed

        self.slots: list[Offloaded2BitWeightSlot] = []
        self.cpu_engrams: list[TrainableCPUOffloadEngram] = []
        self.scratch = _LayerScratchPool(device, block_size=block_size)
        self.is_last_microbatch: bool = True
        self.last_step_pcie_ms: float = 0.0
        self.last_step_opt_kernel_ms: float = 0.0
        self.last_step_repack_ms: float = 0.0
        self._max_slot_elems = 0

        # 1. Replace every BitLinear / LowRankBitLinear (and optionally EngramTable) recursively
        self._convert_module(model, prefix="", pin_master=pin_master, offload_engram=offload_engram_to_cpu)
        for i, s in enumerate(self.slots):
            s.engine = self
            s.slot_idx = i
            self._max_slot_elems = max(self._max_slot_elems, s.n_elems)
        if self._max_slot_elems > 0:
            self.scratch.ensure(self._max_slot_elems)

        # 2. Remaining GPU parameters (Embeddings/LM-Head, RMSNorms, k_rope, Engram gates)
        #    use our existing 1-pass CUDA BF16+SR+INT4 optimizer!
        remaining_params = [p for p in model.parameters() if p.requires_grad]
        self.gpu_optimizer = BF16MasterAdamW(
            remaining_params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            stochastic_rounding=True,
            state_dtype="int4",
            state_block_size=block_size,
            state_stochastic_rounding=True,
            sr_seed=sr_seed,
        )

    def _convert_module(
        self,
        parent: nn.Module,
        prefix: str,
        *,
        pin_master: bool,
        offload_engram: bool,
    ) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, BitLinear):
                slot = Offloaded2BitWeightSlot(
                    f"{full_name}.weight",
                    child.weight,
                    device=self.device,
                    eps=child.eps,
                    is_binary=(child.mode == "1bit"),
                    block_size=self.block_size,
                    pin_master=pin_master,
                    offload_grad_to_cpu=self.offload_grads_to_cpu,
                    in_backward_step=self.in_backward_step,
                )
                self.slots.append(slot)
                setattr(parent, child_name, Offloaded2BitLinearModule(child, slot).to(self.device))
            elif isinstance(child, LowRankBitLinear):
                slot_a = Offloaded2BitWeightSlot(
                    f"{full_name}.weight_a",
                    child.weight_a,
                    device=self.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.block_size,
                    pin_master=pin_master,
                    offload_grad_to_cpu=self.offload_grads_to_cpu,
                    in_backward_step=self.in_backward_step,
                )
                slot_b = Offloaded2BitWeightSlot(
                    f"{full_name}.weight_b",
                    child.weight_b,
                    device=self.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.block_size,
                    pin_master=pin_master,
                    offload_grad_to_cpu=self.offload_grads_to_cpu,
                    in_backward_step=self.in_backward_step,
                )
                self.slots.extend([slot_a, slot_b])
                setattr(
                    parent,
                    child_name,
                    Offloaded2BitLowRankModule(child, slot_a, slot_b).to(self.device),
                )
            elif offload_engram and isinstance(child, EngramTable):
                off_eng = TrainableCPUOffloadEngram(child, lr=self.lr, weight_decay=self.weight_decay).to(self.device)
                self.cpu_engrams.append(off_eng)
                setattr(parent, child_name, off_eng)
            else:
                self._convert_module(child, full_name, pin_master=pin_master, offload_engram=offload_engram)

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        for pg in self.gpu_optimizer.param_groups:
            pg["lr"] = lr

    def begin_step(self) -> None:
        self.last_step_pcie_ms = 0.0
        self.last_step_opt_kernel_ms = 0.0
        self.last_step_repack_ms = 0.0
        self.gpu_optimizer.zero_grad(set_to_none=True)
        for s in self.slots:
            s.clear_grad()

    @torch.no_grad()
    def update_single_slot_on_gpu(
        self,
        slot: Offloaded2BitWeightSlot,
        g_gpu_flat: torch.Tensor,
        *,
        clip_scale: float | None,
        per_layer_clip: float | None = None,
    ) -> float:
        """Stream 1 matrix CPU -> GPU scratch -> 1-pass CUDA INT4 AdamW -> 2-bit repack -> CPU."""
        self.scratch.ensure(slot.n_elems)
        assert self.scratch.w_buf is not None
        assert self.scratch.mq_buf is not None and self.scratch.vq_buf is not None
        assert self.scratch.msc_buf is not None and self.scratch.vsc_buf is not None

        w_gpu = self.scratch.w_buf[: slot.n_elems]
        mq_gpu = self.scratch.mq_buf[: slot.packed_bytes]
        vq_gpu = self.scratch.vq_buf[: slot.packed_bytes]
        msc_gpu = self.scratch.msc_buf[: slot.num_blocks]
        vsc_gpu = self.scratch.vsc_buf[: slot.num_blocks]

        # Optional per-layer or global gradient clip right on GPU
        gnorm = float(g_gpu_flat.float().norm().item()) if per_layer_clip is not None else 0.0
        if not math.isfinite(gnorm):
            raise RuntimeError(f"Non-finite gradient in offloaded layer {slot.name}")
        if clip_scale is not None and clip_scale < 1.0:
            g_gpu_flat = g_gpu_flat * clip_scale
        elif per_layer_clip is not None and gnorm > per_layer_clip:
            g_gpu_flat = g_gpu_flat * (per_layer_clip / (gnorm + 1e-6))

        # 1. H2D: Master BF16 + INT4 states -> GPU scratch
        t0 = time.perf_counter()
        w_gpu.copy_(slot.master_cpu, non_blocking=False)
        mq_gpu.copy_(slot.mq_cpu, non_blocking=False)
        vq_gpu.copy_(slot.vq_cpu, non_blocking=False)
        msc_gpu.copy_(slot.msc_cpu, non_blocking=False)
        vsc_gpu.copy_(slot.vsc_cpu, non_blocking=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t1 = time.perf_counter()
        self.last_step_pcie_ms += (t1 - t0) * 1e3

        # 2. 1-Pass CUDA BF16+SR+INT4 AdamW directly on GPU
        slot.step_count += 1
        beta1, beta2 = self.betas
        bc1 = 1.0 - (beta1**slot.step_count)
        bc2 = 1.0 - (beta2**slot.step_count)
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        decay_factor = 1.0 - self.lr * self.weight_decay
        p_seed = (self.sr_seed ^ (slot.step_count * 2654435761) ^ (slot.slot_idx * 0x9E3779B9)) & 0xFFFFFFFF

        ok = cuda_bf16_sr_int4_adamw_inplace(
            w_gpu,
            g_gpu_flat,
            mq_gpu,
            msc_gpu,
            vq_gpu,
            vsc_gpu,
            block_size=slot.block_size,
            beta1=beta1,
            beta2=beta2,
            eps=self.eps,
            decay_factor=decay_factor,
            step_size=step_size,
            inv_sqrt_bc2=inv_sqrt_bc2,
            rng_seed=p_seed,
            use_sr=True,
            use_state_sr=True,
        )
        if not ok:
            _update_int4_chunk_inplace(
                w_gpu,
                g_gpu_flat,
                mq_gpu,
                msc_gpu,
                vq_gpu,
                vsc_gpu,
                block_size=slot.block_size,
                beta1=beta1,
                beta2=beta2,
                eps=self.eps,
                weight_decay=self.weight_decay,
                decay_factor=decay_factor,
                step_size=step_size,
                inv_sqrt_bc2=inv_sqrt_bc2,
                use_sr=True,
                use_state_sr=True,
                generator=None,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t2 = time.perf_counter()
        self.last_step_opt_kernel_ms += (t2 - t1) * 1e3

        # 3. Instant 2-bit repack into resident GPU VRAM
        _pack_2bit_into(
            w_gpu.view(slot.out_features, slot.in_features),
            slot.packed_w,
            slot.scale_w,
            eps=slot.eps,
            is_binary=slot.is_binary,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t3 = time.perf_counter()
        self.last_step_repack_ms += (t3 - t2) * 1e3

        # 4. D2H: Updated Master BF16 + INT4 states -> CPU RAM
        slot.master_cpu.copy_(w_gpu, non_blocking=False)
        slot.mq_cpu.copy_(mq_gpu, non_blocking=False)
        slot.vq_cpu.copy_(vq_gpu, non_blocking=False)
        slot.msc_cpu.copy_(msc_gpu, non_blocking=False)
        slot.vsc_cpu.copy_(vsc_gpu, non_blocking=False)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t4 = time.perf_counter()
        self.last_step_pcie_ms += (t4 - t3) * 1e3
        return gnorm

    @torch.no_grad()
    def finish_step(self) -> float:
        """Finalize step: exact global clip + layerwise update (Exp 1) & remaining GPU/Engram params."""
        total_sq = 0.0
        gpu_grads = [p.grad for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        if gpu_grads:
            norms = torch._foreach_norm(gpu_grads, 2.0, dtype=torch.float32)
            total_sq += float(torch.stack(norms).pow(2).sum().item())

        if not self.in_backward_step:
            # Compute exact global L2 norm across all offloaded slots BEFORE clipping!
            for s in self.slots:
                if s.grad_buf is not None:
                    s.grad_sq_norm = float(s.grad_buf.float().pow(2).sum().item())
                    total_sq += s.grad_sq_norm

        total_norm = math.sqrt(total_sq)
        if not math.isfinite(total_norm):
            raise RuntimeError(f"Non-finite global gradient norm: {total_norm}")
        clip_coef = (
            self.grad_clip_norm / (total_norm + 1e-6)
            if (self.grad_clip_norm > 0.0 and total_norm > self.grad_clip_norm)
            else 1.0
        )

        # Clip & update remaining GPU params (embeddings, norms, k_rope, engram gates)
        if gpu_grads and clip_coef < 1.0:
            torch._foreach_mul_(gpu_grads, clip_coef)
        self.gpu_optimizer.step()
        self.gpu_optimizer.zero_grad(set_to_none=True)

        # Update sparse CPU-offloaded Engram tables
        for eng in self.cpu_engrams:
            eng.step_sparse_cpu(
                lr=self.lr,
                betas=self.betas,
                eps=self.eps,
                weight_decay=self.weight_decay,
                grad_scale=clip_coef,
            )

        # Exp 1: Layerwise CPU -> GPU -> 1-pass CUDA AdamW -> 2-bit repack -> CPU
        if not self.in_backward_step:
            for s in self.slots:
                if s.grad_buf is None:
                    continue
                if s.grad_buf.is_cuda:
                    g_gpu = s.grad_buf
                else:
                    assert self.scratch.g_buf is not None
                    t0 = time.perf_counter()
                    g_gpu = self.scratch.g_buf[: s.n_elems]
                    g_gpu.copy_(s.grad_buf, non_blocking=False)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    self.last_step_pcie_ms += (time.perf_counter() - t0) * 1e3
                self.update_single_slot_on_gpu(s, g_gpu, clip_scale=clip_coef, per_layer_clip=None)
                s.clear_grad()

        return total_norm

    def memory_summary_mb(self) -> dict[str, float]:
        gpu_packed_bytes = sum(s.packed_w.numel() + 4 for s in self.slots)
        cpu_master_bytes = sum(s.master_cpu.numel() * 2 for s in self.slots)
        cpu_state_bytes = sum(
            s.mq_cpu.numel() + s.vq_cpu.numel() + (s.msc_cpu.numel() + s.vsc_cpu.numel()) * 4
            for s in self.slots
        )
        cpu_engram_bytes = sum(
            e.table_cpu.numel() * 2 + e.m_cpu.numel() * 2 + e.v_cpu.numel() * 2
            for e in self.cpu_engrams
        )
        gpu_rem_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_linear_params = sum(s.n_elems for s in self.slots)
        total_engram_params = sum(e.table_cpu.numel() for e in self.cpu_engrams)
        total_params = total_linear_params + total_engram_params + gpu_rem_params
        gpu_static_bytes = gpu_packed_bytes + int(gpu_rem_params * 5.03125)
        return {
            "total_params_m": total_params / 1e6,
            "linear_params_m": total_linear_params / 1e6,
            "engram_cpu_params_m": total_engram_params / 1e6,
            "gpu_packed_2bit_mb": gpu_packed_bytes / (1024**2),
            "gpu_static_total_mb": gpu_static_bytes / (1024**2),
            "gpu_static_bytes_per_param": gpu_static_bytes / max(1, total_params),
            "cpu_master_mb": cpu_master_bytes / (1024**2),
            "cpu_int4_states_mb": cpu_state_bytes / (1024**2),
            "cpu_engram_mb": cpu_engram_bytes / (1024**2),
            "cpu_total_mb": (cpu_master_bytes + cpu_state_bytes + cpu_engram_bytes) / (1024**2),
        }


# ---------------------------------------------------------------------------
# Experiment 2A: Pure-GPU In-Backward LOMO Optimizer (~3.03 B/Param, ~0 Grad VRAM!)
# ---------------------------------------------------------------------------
class PureGPULOMOOptimizer:
    """Fires 1-pass CUDA BF16+SR+INT4 AdamW inside loss.backward() via post_accumulate_grad_hook."""

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        block_size: int = 256,
        per_param_clip: float = 0.25,
        sr_seed: int = 42,
    ) -> None:
        self.model = model
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.block_size = block_size
        self.per_param_clip = per_param_clip
        self.sr_seed = sr_seed
        self.enabled: bool = True  # Set False on microbatches 0..ga-2, True on final microbatch!

        self._states: dict[int, dict[str, Any]] = {}
        self._handles: list[Any] = []
        self._step_gnorm_sq: float = 0.0

        for idx, p in enumerate(model.parameters()):
            if not p.requires_grad:
                continue
            if p.dtype != torch.bfloat16:
                raise TypeError(f"PureGPULOMOOptimizer requires BF16 params, got {p.dtype}")
            n = p.numel()
            padded_n = ((n + block_size - 1) // block_size) * block_size
            nb = padded_n // block_size
            pb = padded_n // 2
            self._states[id(p)] = {
                "idx": idx,
                "step": 0,
                "mq": torch.full((pb,), 0x88, device=p.device, dtype=torch.uint8),
                "msc": torch.zeros((nb,), device=p.device, dtype=torch.float32),
                "vq": torch.zeros((pb,), device=p.device, dtype=torch.uint8),
                "vsc": torch.zeros((nb,), device=p.device, dtype=torch.float32),
            }
            self._handles.append(p.register_post_accumulate_grad_hook(self._make_hook(p)))

    def _make_hook(self, param: nn.Parameter) -> Any:
        @torch.no_grad()
        def _hook(p: torch.Tensor) -> None:
            if not self.enabled or p.grad is None:
                return
            st = self._states[id(p)]
            g_flat = p.grad.contiguous().view(-1)
            if self.per_param_clip > 0.0:
                gnorm = float(g_flat.float().norm().item())
                self._step_gnorm_sq += gnorm * gnorm
                if not math.isfinite(gnorm):
                    raise RuntimeError(f"Non-finite LOMO gradient in param #{st['idx']}")
                if gnorm > self.per_param_clip:
                    g_flat = g_flat * (self.per_param_clip / (gnorm + 1e-6))

            st["step"] += 1
            step_val = st["step"]
            beta1, beta2 = self.betas
            step_size = self.lr / (1.0 - beta1**step_val)
            inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - beta2**step_val)
            decay = 1.0 - self.lr * self.weight_decay
            p_seed = (self.sr_seed ^ (step_val * 2654435761) ^ (st["idx"] * 0x9E3779B9)) & 0xFFFFFFFF

            p_flat = p.view(-1) if p.is_contiguous() else p.contiguous().view(-1)
            ok = cuda_bf16_sr_int4_adamw_inplace(
                p_flat,
                g_flat,
                st["mq"],
                st["msc"],
                st["vq"],
                st["vsc"],
                block_size=self.block_size,
                beta1=beta1,
                beta2=beta2,
                eps=self.eps,
                decay_factor=decay,
                step_size=step_size,
                inv_sqrt_bc2=inv_sqrt_bc2,
                rng_seed=p_seed,
                use_sr=True,
                use_state_sr=True,
            )
            if not ok:
                _update_int4_chunk_inplace(
                    p_flat,
                    g_flat,
                    st["mq"],
                    st["msc"],
                    st["vq"],
                    st["vsc"],
                    block_size=self.block_size,
                    beta1=beta1,
                    beta2=beta2,
                    eps=self.eps,
                    weight_decay=self.weight_decay,
                    decay_factor=decay,
                    step_size=step_size,
                    inv_sqrt_bc2=inv_sqrt_bc2,
                    use_sr=True,
                    use_state_sr=True,
                    generator=None,
                )
            # CRITICAL LOMO STEP: Free gradient tensor IMMEDIATELY before earlier layers run backward!
            p.grad = None

        return _hook

    def begin_step(self) -> None:
        self._step_gnorm_sq = 0.0

    def pop_step_gnorm(self) -> float:
        return math.sqrt(self._step_gnorm_sq)

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Experiment 3: Pure-GPU 1-Byte Master Weights (FP8 E4M3FN / Block-INT8) + SR + INT4 States
# ---------------------------------------------------------------------------
Master1ByteMode = Literal["fp8_e4m3_rne", "fp8_e4m3_sr", "fp8_e4m3_sr_scaled", "int8_block_sr", "int8_block_rne"]


class PureGPU1ByteWeightSlot:
    """Holds one linear weight matrix purely on GPU in 1.00 B (FP8 E4M3) or 1.016 B (Block-INT8)
    plus INT4 optimizer states (1.031 B) -> 2.03-2.05 B/Param total static VRAM!
    """

    def __init__(
        self,
        name: str,
        init_weight_bf16: torch.Tensor,
        *,
        mode: Master1ByteMode,
        device: torch.device,
        eps: float = 1e-5,
        is_binary: bool = False,
        block_size: int = 256,
    ) -> None:
        self.name = name
        self.mode = mode
        self.out_features, self.in_features = int(init_weight_bf16.shape[0]), int(init_weight_bf16.shape[1])
        self.n_elems = self.out_features * self.in_features
        self.device = device
        self.eps = eps
        self.is_binary = is_binary
        self.block_size = block_size

        padded_n = ((self.n_elems + block_size - 1) // block_size) * block_size
        self.padded_n = padded_n
        self.num_blocks = padded_n // block_size
        self.packed_bytes = padded_n // 2
        self.step_count = 0
        self.grad_gpu: torch.Tensor | None = None

        w_fp = init_weight_bf16.detach().to(device=device, dtype=torch.float32).contiguous().view(-1)
        if mode.startswith("fp8_e4m3"):
            if mode == "fp8_e4m3_sr_scaled":
                # Scale tensor so initial absmax sits near 16.0 (full E4M3 normal exponent range!)
                amax = float(w_fp.abs().amax().clamp(min=1e-6).item())
                self.w_scale = amax / 16.0
            else:
                self.w_scale = 1.0
            w_scaled = (w_fp / self.w_scale).clamp(-448.0, 448.0)
            self.w_storage = w_scaled.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
            self.w_block_scale: torch.Tensor | None = None
        else:
            # Block-wise symmetric INT8 [-127, 127] with FP32 scale per block (1.016 B/param!)
            self.w_scale = 1.0
            if padded_n != self.n_elems:
                buf = torch.zeros(padded_n, device=device, dtype=torch.float32)
                buf[: self.n_elems].copy_(w_fp)
            else:
                buf = w_fp
            blk = buf.view(self.num_blocks, block_size)
            sc = blk.abs().amax(dim=1).clamp_(min=1e-12).div_(127.0)
            q = torch.round(blk / sc.unsqueeze(1)).clamp_(-127.0, 127.0).to(torch.int8).view(-1)
            self.w_storage = q[: self.n_elems].contiguous()
            self.w_block_scale = sc.contiguous()

        self.mq = torch.full((self.packed_bytes,), 0x88, device=device, dtype=torch.uint8)
        self.msc = torch.zeros((self.num_blocks,), device=device, dtype=torch.float32)
        self.vq = torch.zeros((self.packed_bytes,), device=device, dtype=torch.uint8)
        self.vsc = torch.zeros((self.num_blocks,), device=device, dtype=torch.float32)

        # Per-step cached ternary codes for weight-flip-rate measurement & avoiding duplicate dequant
        self._cached_ver: int = -1
        self._cached_w_i8: torch.Tensor | None = None
        self._cached_sw: torch.Tensor | None = None
        self.prev_w_i8: torch.Tensor | None = None

    @torch.no_grad()
    def get_ternary_w_and_scale(self) -> tuple[torch.Tensor, torch.Tensor]:
        ver = int(self.w_storage._version)
        if self._cached_ver == ver and self._cached_w_i8 is not None and self._cached_sw is not None:
            return self._cached_w_i8, self._cached_sw
        if self.mode.startswith("fp8_e4m3"):
            w_bf = cuda_dequant_fp8_e4m3_to_bf16(self.w_storage, self.w_scale)
            assert w_bf is not None
        else:
            assert self.w_block_scale is not None
            w_bf = cuda_dequant_int8_block_to_bf16(self.w_storage, self.w_block_scale, self.block_size)
            assert w_bf is not None
        w_bf_2d = w_bf.view(self.out_features, self.in_features)
        w_i8, sw = fused_quant_ternary_int8(w_bf_2d, eps=self.eps, is_binary=self.is_binary, use_triton=False)
        self._cached_ver = ver
        self._cached_w_i8 = w_i8
        self._cached_sw = sw
        return w_i8, sw


class _PureGPU1ByteLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        slot: PureGPU1ByteWeightSlot,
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
        w_i8, sw = slot.get_ternary_w_and_scale()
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
            y_2d = F.linear(x_q, w_i8.to(out_dtype), bias.to(out_dtype) if bias is not None else None)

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
        slot: PureGPU1ByteWeightSlot = ctx.slot
        cdtype = ctx.compute_dtype
        dy = grad_out.reshape(-1, grad_out.shape[-1]).to(cdtype)

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ w_i8.to(cdtype)) * sw.to(cdtype)
            grad_x = dx.to(ctx.x_dtype).view(ctx.orig_shape)

        x_q = x_i8.to(cdtype).mul_((sx * (1.0 / 127.0)).to(cdtype))
        dw = (dy.t() @ x_q).to(torch.bfloat16).contiguous().view(-1)
        if slot.grad_gpu is None:
            slot.grad_gpu = dw
        else:
            slot.grad_gpu.add_(dw)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            grad_b = dy.float().sum(dim=0).to(ctx.bias_dtype)
        return grad_x, grad_b, None, None


class _PureGPU1ByteBitLinear(nn.Module):
    def __init__(self, orig: BitLinear, slot: PureGPU1ByteWeightSlot) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.mode = orig.mode
        self.use_int8_mm = orig.use_int8_mm
        self.norm = orig.norm
        self.bias = orig.bias
        self.slot = slot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.norm is None else self.norm(x)
        return _PureGPU1ByteLinearFn.apply(x_norm, self.bias, self.slot, self.use_int8_mm)


class _PureGPU1ByteLowRank(nn.Module):
    def __init__(
        self,
        orig: LowRankBitLinear,
        slot_a: PureGPU1ByteWeightSlot,
        slot_b: PureGPU1ByteWeightSlot,
    ) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.rank = orig.rank
        self.use_int8_mm_a = orig.use_int8_mm_a
        self.use_int8_mm_b = orig.use_int8_mm_b
        self.in_norm = orig.in_norm
        self.mid_norm = orig.mid_norm
        self.bias = orig.bias
        self.slot_a = slot_a
        self.slot_b = slot_b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.in_norm is None else self.in_norm(x)
        mid = _PureGPU1ByteLinearFn.apply(x_norm, None, self.slot_a, self.use_int8_mm_a)
        mid_norm = self.mid_norm(mid)
        return _PureGPU1ByteLinearFn.apply(mid_norm, self.bias, self.slot_b, self.use_int8_mm_b)


class PureGPU1ByteMasterEngine:
    """Experiment 3 engine: Pure-GPU FP8 E4M3 or Block-INT8 master weights + INT4 states (2.03-2.05 B/param)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        mode: Master1ByteMode,
        device: torch.device,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        block_size: int = 256,
        grad_clip_norm: float = 1.0,
        sr_seed: int = 42,
    ) -> None:
        self.model = model
        self.mode = mode
        self.device = device
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.block_size = block_size
        self.grad_clip_norm = grad_clip_norm
        self.sr_seed = sr_seed
        self.use_sr = mode in ("fp8_e4m3_sr", "fp8_e4m3_sr_scaled", "int8_block_sr")
        self.slots: list[PureGPU1ByteWeightSlot] = []

        self._convert_module(model, prefix="")
        rem_params = [p for p in model.parameters() if p.requires_grad]
        self.gpu_optimizer = BF16MasterAdamW(
            rem_params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            stochastic_rounding=True,
            state_dtype="int4",
            state_block_size=block_size,
            state_stochastic_rounding=True,
            sr_seed=sr_seed,
        )

    def _convert_module(self, parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, BitLinear):
                slot = PureGPU1ByteWeightSlot(
                    f"{full_name}.weight",
                    child.weight,
                    mode=self.mode,
                    device=self.device,
                    eps=child.eps,
                    is_binary=(child.mode == "1bit"),
                    block_size=self.block_size,
                )
                self.slots.append(slot)
                setattr(parent, child_name, _PureGPU1ByteBitLinear(child, slot).to(self.device))
            elif isinstance(child, LowRankBitLinear):
                sa = PureGPU1ByteWeightSlot(
                    f"{full_name}.weight_a",
                    child.weight_a,
                    mode=self.mode,
                    device=self.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.block_size,
                )
                sb = PureGPU1ByteWeightSlot(
                    f"{full_name}.weight_b",
                    child.weight_b,
                    mode=self.mode,
                    device=self.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.block_size,
                )
                self.slots.extend([sa, sb])
                setattr(parent, child_name, _PureGPU1ByteLowRank(child, sa, sb).to(self.device))
            else:
                self._convert_module(child, full_name)

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        for pg in self.gpu_optimizer.param_groups:
            pg["lr"] = lr

    def begin_step(self) -> None:
        self.gpu_optimizer.zero_grad(set_to_none=True)
        for s in self.slots:
            s.grad_gpu = None

    @torch.no_grad()
    def finish_step(self, *, track_flips: bool = True) -> tuple[float, float]:
        """Run exact global clip + 1-pass CUDA 1-byte-master+INT4 update. Returns (gnorm, flip_rate_pct)."""
        gpu_grads = [p.grad for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        slot_grads = [s.grad_gpu for s in self.slots if s.grad_gpu is not None]
        all_grads = gpu_grads + slot_grads
        total_sq = 0.0
        if all_grads:
            norms = torch._foreach_norm(all_grads, 2.0, dtype=torch.float32)
            total_sq = float(torch.stack(norms).pow(2).sum().item())
        total_norm = math.sqrt(total_sq)
        if not math.isfinite(total_norm):
            raise RuntimeError(f"Non-finite gradient norm in PureGPU1Byte ({self.mode}): {total_norm}")
        clip_coef = (
            self.grad_clip_norm / (total_norm + 1e-6)
            if (self.grad_clip_norm > 0.0 and total_norm > self.grad_clip_norm)
            else 1.0
        )
        if all_grads and clip_coef < 1.0:
            torch._foreach_mul_(all_grads, clip_coef)

        self.gpu_optimizer.step()
        self.gpu_optimizer.zero_grad(set_to_none=True)

        beta1, beta2 = self.betas
        decay = 1.0 - self.lr * self.weight_decay
        total_flips = 0
        total_weights = 0

        for idx, s in enumerate(self.slots):
            if s.grad_gpu is None:
                continue
            if track_flips:
                w_before, _ = s.get_ternary_w_and_scale()
                w_before = w_before.clone()
            else:
                w_before = None

            s.step_count += 1
            step_size = self.lr / (1.0 - beta1**s.step_count)
            inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - beta2**s.step_count)
            p_seed = (self.sr_seed ^ (s.step_count * 2654435761) ^ (idx * 0x9E3779B9)) & 0xFFFFFFFF

            if self.mode.startswith("fp8_e4m3"):
                ok = cuda_fp8_e4m3_sr_int4_adamw_inplace(
                    s.w_storage,
                    s.grad_gpu,
                    s.mq,
                    s.msc,
                    s.vq,
                    s.vsc,
                    block_size=s.block_size,
                    beta1=beta1,
                    beta2=beta2,
                    eps=self.eps,
                    decay_factor=decay,
                    step_size=step_size,
                    inv_sqrt_bc2=inv_sqrt_bc2,
                    w_scale=s.w_scale,
                    rng_seed=p_seed,
                    use_sr=self.use_sr,
                    use_state_sr=True,
                )
            else:
                assert s.w_block_scale is not None
                ok = cuda_int8_master_sr_int4_adamw_inplace(
                    s.w_storage,
                    s.w_block_scale,
                    s.grad_gpu,
                    s.mq,
                    s.msc,
                    s.vq,
                    s.vsc,
                    block_size=s.block_size,
                    beta1=beta1,
                    beta2=beta2,
                    eps=self.eps,
                    decay_factor=decay,
                    step_size=step_size,
                    inv_sqrt_bc2=inv_sqrt_bc2,
                    rng_seed=p_seed,
                    use_sr=self.use_sr,
                    use_state_sr=True,
                )
            if not ok:
                raise RuntimeError(f"Native CUDA kernel unavailable for PureGPU1Byte mode={self.mode}")
            s.grad_gpu = None

            if track_flips and w_before is not None:
                w_after, _ = s.get_ternary_w_and_scale()
                total_flips += int((w_after != w_before).sum().item())
                total_weights += s.n_elems

        flip_rate_pct = (100.0 * total_flips / max(1, total_weights)) if track_flips else 0.0
        return total_norm, flip_rate_pct

    def static_bytes_per_linear_param(self) -> float:
        w_bytes = sum(
            s.w_storage.numel() + (s.w_block_scale.numel() * 4 if s.w_block_scale is not None else 0)
            for s in self.slots
        )
        st_bytes = sum(
            s.mq.numel() + s.vq.numel() + (s.msc.numel() + s.vsc.numel()) * 4
            for s in self.slots
        )
        n_lin = sum(s.n_elems for s in self.slots)
        return (w_bytes + st_bytes) / max(1, n_lin)


@torch.no_grad()
def build_offloaded_2bit_model_streaming(
    model_cfg: Any,
    *,
    device: torch.device,
    lr: float = 3e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 0.05,
    block_size: int = 256,
    grad_clip_norm: float = 1.0,
    per_layer_clip: float = 0.25,
    grad_accum_steps: int = 1,
    pin_master: bool = False,
    offload_grads_to_cpu: bool = True,
    in_backward_step: bool = False,
    offload_engram_to_cpu: bool = True,
    sr_seed: int = 42,
) -> tuple[nn.Module, Offload2BitEngine]:
    """Instantiate a 4B-8B DummyQwenHybridModel with ZERO FP32 RAM spike!

    Builds the skeleton on `meta` (0 bytes), materializes linear weights one matrix at a time
    directly in BF16 -> 2-bit GPU + CPU RAM, and materializes Engram tables directly on CPU RAM.
    """
    from src.model.dummy_model import DummyQwenHybridModel
    from src.model.packed import _reinit_non_persistent_buffers

    with torch.device("meta"):
        model = DummyQwenHybridModel(model_cfg)

    def _materialize_tree(parent: nn.Module) -> None:
        for child_name, child in list(parent.named_children()):
            if isinstance(child, BitLinear):
                w = torch.empty((child.out_features, child.in_features), dtype=torch.bfloat16, device="cpu")
                nn.init.kaiming_uniform_(w, a=math.sqrt(5))
                child.weight = nn.Parameter(w)
                if child.norm is not None:
                    child.norm.weight = nn.Parameter(torch.ones(child.in_features, dtype=torch.bfloat16, device=device))
                if child.bias is not None:
                    child.bias = nn.Parameter(torch.zeros(child.out_features, dtype=torch.bfloat16, device=device))
            elif isinstance(child, LowRankBitLinear):
                wa = torch.empty((child.rank, child.in_features), dtype=torch.bfloat16, device="cpu")
                wb = torch.empty((child.out_features, child.rank), dtype=torch.bfloat16, device="cpu")
                nn.init.kaiming_uniform_(wa, a=math.sqrt(5))
                nn.init.kaiming_uniform_(wb, a=math.sqrt(5))
                child.weight_a = nn.Parameter(wa)
                child.weight_b = nn.Parameter(wb)
                if child.in_norm is not None:
                    child.in_norm.weight = nn.Parameter(torch.ones(child.in_features, dtype=torch.bfloat16, device=device))
                child.mid_norm.weight = nn.Parameter(torch.ones(child.rank, dtype=torch.bfloat16, device=device))
                if child.bias is not None:
                    child.bias = nn.Parameter(torch.zeros(child.out_features, dtype=torch.bfloat16, device=device))
            elif isinstance(child, EngramTable) and offload_engram_to_cpu:
                # Materialize giant embedding table directly on CPU in BF16 (0 GPU VRAM!)
                t_w = torch.empty(child.embeddings.weight.shape, dtype=torch.bfloat16, device="cpu")
                nn.init.normal_(t_w, mean=0.0, std=0.02)
                child.embeddings.weight = nn.Parameter(t_w)
                # Materialize small projections/norms/conv directly on GPU in BF16
                for sub_name in ("key_proj", "value_proj", "key_norm", "query_norm", "conv_norm", "conv"):
                    sub = getattr(child, sub_name)
                    for pname, p in list(sub.named_parameters(recurse=False)):
                        t = torch.empty(p.shape, dtype=torch.bfloat16, device=device)
                        if "norm" in sub_name:
                            t.fill_(1.0)
                        elif pname == "bias":
                            t.zero_()
                        else:
                            nn.init.normal_(t, mean=0.0, std=0.02)
                        setattr(sub, pname, nn.Parameter(t))
                # Hash buffers will be re-materialized cleanly by _reinit_non_persistent_buffers(model) below
            elif len(list(child.children())) == 0:
                for pname, p in list(child.named_parameters(recurse=False)):
                    t = torch.empty(p.shape, dtype=torch.bfloat16, device=device)
                    if isinstance(child, RMSNorm):
                        t.fill_(1.0)
                    elif pname == "bias":
                        t.zero_()
                    else:
                        nn.init.normal_(t, mean=0.0, std=0.02)
                    setattr(child, pname, nn.Parameter(t))
                for bname, b in list(child.named_buffers(recurse=False)):
                    if b is not None and b.is_meta:
                        setattr(child, bname, torch.zeros(b.shape, dtype=b.dtype, device=device))
            else:
                _materialize_tree(child)

    _materialize_tree(model)
    # Materialize any top-level meta parameters/buffers (e.g. tied lm_head, RoPE cos/sin)
    if model_cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    _reinit_non_persistent_buffers(model)
    for bname, b in list(model.named_buffers()):
        if b is not None and b.is_meta:
            raise RuntimeError(f"Leftover meta buffer after streaming init: {bname}")
    # Move all remaining buffers (RoPE cos/sin, etc.) to target device
    for mod in model.modules():
        for bname, b in list(mod.named_buffers(recurse=False)):
            if b is not None and b.device != device:
                mod._buffers[bname] = b.to(device=device)

    engine = Offload2BitEngine(
        model,
        device=device,
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
        block_size=block_size,
        grad_clip_norm=grad_clip_norm,
        per_layer_clip=per_layer_clip,
        grad_accum_steps=grad_accum_steps,
        pin_master=pin_master,
        offload_grads_to_cpu=offload_grads_to_cpu,
        in_backward_step=in_backward_step,
        offload_engram_to_cpu=offload_engram_to_cpu,
        sr_seed=sr_seed,
    )
    return model, engine
