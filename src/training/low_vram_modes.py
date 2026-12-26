"""Opt-in Ultra-Low-VRAM training primitives ported from verified research experiments.

Implements the three strictly opt-in, composable low-VRAM training modes on `main`:
1. `FP8E4M3MasterEngine` (`precision.master_dtype = "fp8_e4m3"`):
   - Pure-GPU raw FP8 E4M3FN (`w_scale = 1.0`) linear master weights with exact bitwise
     IEEE-754 Stochastic Rounding + block-wise INT4 optimizer states + mSR (2.03 B/param
     static linear memory; verified 2,500-step cosine-decay gate winner).
   - Non-linear parameters (embeddings/LM-head, RMSNorms, k_rope, Engram gates) stay in BF16
     with exact IEEE-754 SR + block-wise INT4 states.
   - Composes cleanly with `in_backward_step=True` (LOMO) to also eliminate linear grad VRAM.

2. `PureGPULOMOOptimizer` (`training.in_backward_step = True`):
   - In-backward per-parameter 1-pass CUDA BF16+SR+(INT4|INT8) AdamW via
     `register_post_accumulate_grad_hook`, freeing each `param.grad` immediately before earlier
     layers run backward (~0 B persistent gradient VRAM). Requires `grad_accum_steps == 1`.

3. `TrainableCPUOffloadEngram` (`model.engram.offload_to_cpu = True`):
   - Keeps `EngramTable.embeddings` and its compact moment buffers strictly in host CPU RAM
     (0 MiB GPU VRAM for hundreds of millions of Engram weights) and performs sparse CPU AdamW
     only on unique rows touched per step, while keeping tiny projections/norms/conv on GPU.
   - Full `forward_with_cache()` support for `generate()` and leak-proof `state_dict()` resume.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.bitlinear import BitLinear
from src.model.cuda_kernels import (
    cuda_bf16_sr_int4_adamw_inplace,
    cuda_bf16_sr_int8_adamw_inplace,
    cuda_dequant_fp8_e4m3_to_bf16,
    cuda_fp8_e4m3_sr_int4_adamw_inplace,
    cuda_kernels_available,
    cuda_kernels_build_error,
)
from src.model.hybrid_model import QUANTIZED_LINEAR_PROJ_NAMES
from src.model.engram import EngramTable, _HASH_MOD
from src.model.sub1bit import TERNARY_BITS, LowRankBitLinear
from src.model.triton_kernels import fused_quant_act_int8, fused_quant_ternary_int8
from src.training.low_precision_optim import (
    BF16MasterAdamW,
    _update_int4_chunk_inplace,
    _update_int8_chunk_inplace,
)


def _classify_param_name(name: str) -> str:
    if "engram" in name:
        return "engram"
    if "mamba_adapter" in name:
        return "mamba_adapter"
    if any(k in name for k in QUANTIZED_LINEAR_PROJ_NAMES):
        return "bitlinear"
    return "other"


# ---------------------------------------------------------------------------
# 1. Sparse CPU-Offloaded Trainable Engram Table
# ---------------------------------------------------------------------------
class _SparseCPUEngramLookupFn(torch.autograd.Function):
    """Gather active Engram rows on CPU and record sparse CPU gradients in backward.

    Takes `_grad_anchor` (an active requires_grad tensor such as `hidden_states`) solely so
    PyTorch attaches a grad_fn to the output; `_grad_anchor` is NOT saved in `ctx`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        indices_or_cpu: torch.Tensor,
        table_cpu: torch.Tensor,
        holder: list[tuple[torch.Tensor, torch.Tensor]],
        _grad_anchor: torch.Tensor,
    ) -> torch.Tensor:
        idx_cpu = (
            indices_or_cpu
            if (indices_or_cpu.device.type == "cpu" and indices_or_cpu.dtype == torch.long)
            else indices_or_cpu.detach().to("cpu", dtype=torch.long)
        )
        emb_cpu = F.embedding(idx_cpu, table_cpu)
        ctx.idx_cpu = idx_cpu
        ctx.holder = holder
        return emb_cpu.to(device=_grad_anchor.device, non_blocking=False)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[None, None, None, None]:
        d_cpu = grad_out.detach().to("cpu", dtype=torch.float32)
        ctx.holder.append((ctx.idx_cpu, d_cpu))
        return None, None, None, None


class TrainableCPUOffloadEngram(nn.Module):
    """Drop-in replacement for `EngramTable` keeping the large embedding table in CPU RAM.

    - `table_cpu`, `m_cpu`, and `v_cpu` are stored as plain CPU tensor attributes (NOT registered
      parameters/buffers), so `model.to(cuda)` never copies them into GPU VRAM.
    - Custom `_save_to_state_dict` / `_load_from_state_dict` hooks serialize/restore them
      seamlessly through `CheckpointManager` while pinning loaded tensors strictly on CPU.
    """

    def __init__(self, orig: EngramTable) -> None:
        super().__init__()
        self.hidden_size = orig.hidden_size
        self.table_size = orig.table_size
        self.ngram_orders = orig.ngram_orders
        self.num_heads = orig.num_heads
        self.head_dim = orig.head_dim
        self.num_tables = orig.num_tables
        self.engram_dim = orig.engram_dim
        self.conv_kernel_size = orig.conv_kernel_size

        src_weight = orig.embeddings.weight.detach()
        self.table_dtype: torch.dtype = (
            torch.bfloat16 if src_weight.dtype == torch.bfloat16 else torch.float32
        )
        self.table_cpu: torch.Tensor = (
            src_weight.to(device="cpu", dtype=self.table_dtype).contiguous()
        )
        self.m_cpu: torch.Tensor = torch.zeros_like(self.table_cpu, dtype=self.table_dtype)
        self.v_cpu: torch.Tensor = torch.zeros_like(self.table_cpu, dtype=self.table_dtype)
        self.step_count: int = 0
        self._pending_grads: list[tuple[torch.Tensor, torch.Tensor]] = []

        # Drop reference to the large embedding weight immediately so GPU/CPU RAM is reclaimed
        orig.embeddings = nn.Embedding(1, 1)

        # Keep tiny gating/projection/conv modules on the model's compute device
        self.key_proj = orig.key_proj
        self.value_proj = orig.value_proj
        self.query_norm = orig.query_norm
        self.key_norm = orig.key_norm
        self.conv_norm = orig.conv_norm
        self.conv = orig.conv
        self.register_buffer("hash_seeds", orig.hash_seeds.detach().clone(), persistent=False)
        self.register_buffer("hash_mults", orig.hash_mults.detach().clone(), persistent=False)
        self.register_buffer("table_offsets", orig.table_offsets.detach().clone(), persistent=False)

    def _save_to_state_dict(
        self, destination: dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "table_cpu"] = self.table_cpu if keep_vars else self.table_cpu.detach()
        destination[prefix + "m_cpu"] = self.m_cpu if keep_vars else self.m_cpu.detach()
        destination[prefix + "v_cpu"] = self.v_cpu if keep_vars else self.v_cpu.detach()
        destination[prefix + "cpu_step_count"] = torch.tensor(self.step_count, dtype=torch.int64)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        for attr_name in ("table_cpu", "m_cpu", "v_cpu"):
            key = prefix + attr_name
            if key in state_dict:
                loaded = state_dict.pop(key)
                if loaded.shape != getattr(self, attr_name).shape:
                    error_msgs.append(
                        f"size mismatch for {key}: copying shape {tuple(loaded.shape)} "
                        f"into {tuple(getattr(self, attr_name).shape)}."
                    )
                else:
                    setattr(
                        self,
                        attr_name,
                        loaded.detach().to(device="cpu", dtype=self.table_dtype).contiguous(),
                    )
            elif strict:
                missing_keys.append(key)

        step_key = prefix + "cpu_step_count"
        if step_key in state_dict:
            self.step_count = int(state_dict.pop(step_key).item())
        elif strict:
            missing_keys.append(step_key)

        self._pending_grads.clear()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @torch.no_grad()
    def compute_hash_indices(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute deterministic fused table indices of shape (B, T, num_tables)."""
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")

        bsz, seq_len = input_ids.shape
        tokens = input_ids.to(torch.int64) + 1
        max_order = max(self.ngram_orders)
        padded = F.pad(tokens, (max_order - 1, 0), value=0)

        order_chunks: list[torch.Tensor] = []
        head_start = 0
        for order in self.ngram_orders:
            head_end = head_start + self.num_heads
            h = self.hash_seeds[head_start:head_end].view(1, 1, self.num_heads).expand(
                bsz, seq_len, self.num_heads
            )
            mults_o = self.hash_mults[head_start:head_end, :order]
            for k in range(order):
                tok_k = padded[:, (max_order - 1 - k) : (max_order - 1 - k + seq_len)].unsqueeze(-1)
                h = torch.remainder(h * mults_o[:, k].view(1, 1, self.num_heads) + tok_k, _HASH_MOD)
            offsets_o = self.table_offsets[head_start:head_end].view(1, 1, self.num_heads)
            order_chunks.append(torch.remainder(h, self.table_size) + offsets_o)
            head_start = head_end

        if len(order_chunks) == 1:
            return order_chunks[0]
        return torch.cat(order_chunks, dim=-1)

    def _compute_gated_values(
        self,
        hidden_states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        if torch.is_grad_enabled():
            anchor = hidden_states if hidden_states.requires_grad else self.key_proj.weight
            emb = _SparseCPUEngramLookupFn.apply(indices, self.table_cpu, self._pending_grads, anchor)
        else:
            idx_cpu = (
                indices
                if (indices.device.type == "cpu" and indices.dtype == torch.long)
                else indices.detach().to("cpu", dtype=torch.long)
            )
            emb = F.embedding(idx_cpu, self.table_cpu).to(
                device=hidden_states.device, non_blocking=False
            )
        emb = emb.reshape(bsz, seq_len, self.engram_dim)
        if not torch.is_autocast_enabled() and emb.dtype != hidden_states.dtype:
            emb = emb.to(hidden_states.dtype)

        k = self.key_proj(emb)
        v = self.value_proj(emb)
        q_norm = self.query_norm(hidden_states)
        k_norm = self.key_norm(k)
        dot = (q_norm * k_norm).sum(dim=-1, keepdim=True, dtype=torch.float32)
        gate = torch.sigmoid(dot * (1.0 / math.sqrt(self.hidden_size))).to(v.dtype)
        return gate * v

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        precomputed_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        indices = (
            precomputed_indices
            if precomputed_indices is not None
            else self.compute_hash_indices(input_ids)
        )
        gated_v = self._compute_gated_values(hidden_states, indices)
        conv_in = self.conv_norm(gated_v).transpose(1, 2)
        conv_in = F.pad(conv_in, (self.conv_kernel_size - 1, 0))
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out

    def forward_with_cache(
        self,
        hidden_states: torch.Tensor,
        full_input_ids: torch.Tensor,
        past_conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal cached step matching `EngramTable.forward_with_cache` 1:1 for generation."""
        step_len = hidden_states.shape[1]
        max_order = max(self.ngram_orders)
        pad_len = self.conv_kernel_size - 1

        if past_conv_state is None:
            indices = self.compute_hash_indices(full_input_ids)
            gated_v = self._compute_gated_values(hidden_states, indices)
            conv_raw = self.conv_norm(gated_v).transpose(1, 2)
            conv_in = F.pad(conv_raw, (pad_len, 0))
            new_state = (
                conv_in[:, :, -pad_len:].detach()
                if pad_len > 0
                else conv_in[:, :, :0].detach()
            )
            conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
            return gated_v + conv_out, new_state

        keep_tokens = step_len + max_order - 1
        recent_ids = (
            full_input_ids[:, -keep_tokens:]
            if full_input_ids.shape[1] > keep_tokens
            else full_input_ids
        )
        indices = self.compute_hash_indices(recent_ids)[:, -step_len:, :]
        gated_v = self._compute_gated_values(hidden_states, indices)
        conv_raw = self.conv_norm(gated_v).transpose(1, 2)
        if pad_len > 0:
            conv_in = torch.cat([past_conv_state.to(conv_raw.dtype), conv_raw], dim=2)
            new_state = conv_in[:, :, -pad_len:].detach()
        else:
            conv_in = conv_raw
            new_state = conv_raw[:, :, :0].detach()
        conv_out = F.silu(self.conv(conv_in)).transpose(1, 2)
        return gated_v + conv_out, new_state

    def clear_pending_grads(self) -> None:
        self._pending_grads.clear()

    @torch.no_grad()
    def prepare_pending_grad(self) -> tuple[torch.Tensor | None, torch.Tensor | None, float]:
        """Coalesce pending sparse CPU gradients into unique rows and return `(uniq_idx, g_uniq, sq_norm)`."""
        if not self._pending_grads:
            return None, None, 0.0
        all_idx = torch.cat([idx.reshape(-1) for idx, _ in self._pending_grads], dim=0)
        all_g = torch.cat([g.reshape(-1, self.head_dim) for _, g in self._pending_grads], dim=0)
        self._pending_grads.clear()

        uniq_idx, inv = torch.unique(all_idx, return_inverse=True)
        g_uniq = torch.zeros((uniq_idx.numel(), self.head_dim), dtype=torch.float32)
        g_uniq.index_add_(0, inv, all_g)
        gnorm_sq = float(g_uniq.pow(2).sum().item())
        if not math.isfinite(gnorm_sq):
            raise RuntimeError(
                "Non-finite (NaN/Inf) gradients detected in CPU-offloaded Engram table. "
                "Aborting without modifying config per AGENTS.md."
            )
        return uniq_idx, g_uniq, gnorm_sq

    @torch.no_grad()
    def step_sparse_cpu(
        self,
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        grad_scale: float = 1.0,
        max_norm: float = 0.0,
        prepared: tuple[torch.Tensor | None, torch.Tensor | None, float] | None = None,
    ) -> float:
        """Apply decoupled sparse AdamW on ONLY the unique CPU rows touched in this step."""
        uniq_idx, g_uniq, gnorm_sq = (
            prepared if prepared is not None else self.prepare_pending_grad()
        )
        if uniq_idx is None or g_uniq is None:
            return 0.0

        self.step_count += 1
        beta1, beta2 = betas
        bc1 = 1.0 - beta1**self.step_count
        bc2 = 1.0 - beta2**self.step_count
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        decay = 1.0 - lr * weight_decay

        scale = grad_scale
        if max_norm > 0.0:
            gnorm = math.sqrt(gnorm_sq)
            if gnorm > max_norm:
                scale = scale * (max_norm / (gnorm + 1e-6))
        if scale != 1.0:
            g_uniq = g_uniq * scale

        w_sub = self.table_cpu[uniq_idx].float()
        m_sub = self.m_cpu[uniq_idx].float()
        v_sub = self.v_cpu[uniq_idx].float()

        m_sub.mul_(beta1).add_(g_uniq, alpha=1.0 - beta1)
        v_sub.mul_(beta2).addcmul_(g_uniq, g_uniq, value=1.0 - beta2)
        denom = v_sub.sqrt().mul_(inv_sqrt_bc2).add_(eps)
        w_sub.mul_(decay).addcdiv_(m_sub, denom, value=-step_size)

        self.table_cpu[uniq_idx] = w_sub.to(self.table_dtype)
        self.m_cpu[uniq_idx] = m_sub.to(self.table_dtype)
        self.v_cpu[uniq_idx] = v_sub.to(self.table_dtype)
        return gnorm_sq


def offload_engram_tables_to_cpu(model: nn.Module) -> list[TrainableCPUOffloadEngram]:
    """Replace every `EngramTable` in `model` with `TrainableCPUOffloadEngram` in-place."""
    replaced: list[TrainableCPUOffloadEngram] = []

    def _visit(parent: nn.Module) -> None:
        for child_name, child in list(parent.named_children()):
            if isinstance(child, EngramTable):
                offloaded = TrainableCPUOffloadEngram(child)
                setattr(parent, child_name, offloaded)
                replaced.append(offloaded)
            else:
                _visit(child)

    _visit(model)
    return replaced


# ---------------------------------------------------------------------------
# 2. Pure-GPU In-Backward LOMO Optimizer (~0 B Persistent Gradient VRAM)
# ---------------------------------------------------------------------------
class PureGPULOMOOptimizer(torch.optim.Optimizer):
    """Fires 1-pass CUDA BF16+SR+(INT4|INT8) AdamW inside backward via post_accumulate_grad_hook.

    Immediately frees `param.grad = None` after each parameter updates, eliminating persistent
    gradient buffers (~2 B/param saved on BF16). Compatible with `LambdaLR` and `CheckpointManager`.
    """

    def __init__(
        self,
        named_params: Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.05,
        state_dtype: Literal["int4", "int8"] = "int4",
        block_size: int = 256,
        per_param_clip: float = 0.35,
        stochastic_rounding: bool = True,
        state_stochastic_rounding: bool = True,
        sr_seed: int = 42,
    ) -> None:
        if state_dtype not in ("int4", "int8"):
            raise ValueError(
                f"PureGPULOMOOptimizer supports state_dtype in ('int4', 'int8'), got '{state_dtype}'."
            )
        if block_size < 16 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size ({block_size}) must be a power of 2 >= 16.")
        if per_param_clip < 0.0:
            raise ValueError(f"per_param_clip ({per_param_clip}) must be >= 0.0.")

        # Deduplicate tied parameters cleanly while preserving deterministic order & names
        unique_named: list[tuple[str, nn.Parameter]] = []
        seen_ids: set[int] = set()
        for name, p in named_params:
            if not p.requires_grad or id(p) in seen_ids:
                continue
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"PureGPULOMOOptimizer requires torch.bfloat16 parameter '{name}', got {p.dtype}. "
                    "Refusing silent dtype cast per AGENTS.md."
                )
            seen_ids.add(id(p))
            unique_named.append((name, p))

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__([p for _, p in unique_named], defaults)

        self.state_dtype_name: Literal["int4", "int8"] = state_dtype
        self.block_size = int(block_size)
        self.per_param_clip = float(per_param_clip)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.state_stochastic_rounding = bool(state_stochastic_rounding)
        self.sr_seed = int(sr_seed)
        self.enabled: bool = True

        self._handles: list[Any] = []
        self._param_meta: dict[int, tuple[int, str, str]] = {}
        self._step_gnorm_sq: float = 0.0
        self._step_module_sq: dict[str, float] = {
            "bitlinear": 0.0,
            "engram": 0.0,
            "mamba_adapter": 0.0,
            "other": 0.0,
        }
        self._generators: dict[torch.device, torch.Generator] = {}

        for idx, (name, p) in enumerate(unique_named):
            n = p.numel()
            padded_n = ((n + self.block_size - 1) // self.block_size) * self.block_size
            nb = padded_n // self.block_size
            st = self.state[p]
            st["step"] = 0
            if self.state_dtype_name == "int4":
                pb = padded_n // 2
                st["exp_avg_q"] = torch.full((pb,), 0x88, device=p.device, dtype=torch.uint8)
                st["exp_avg_scale"] = torch.zeros((nb,), device=p.device, dtype=torch.float32)
                st["exp_avg_sq_q"] = torch.zeros((pb,), device=p.device, dtype=torch.uint8)
                st["exp_avg_sq_scale"] = torch.zeros((nb,), device=p.device, dtype=torch.float32)
            else:
                st["exp_avg_q"] = torch.zeros((padded_n,), device=p.device, dtype=torch.int8)
                st["exp_avg_scale"] = torch.zeros((nb,), device=p.device, dtype=torch.float32)
                st["exp_avg_sq_q"] = torch.zeros((padded_n,), device=p.device, dtype=torch.uint8)
                st["exp_avg_sq_scale"] = torch.zeros((nb,), device=p.device, dtype=torch.float32)

            self._param_meta[id(p)] = (idx, name, _classify_param_name(name))
            self._handles.append(p.register_post_accumulate_grad_hook(self._make_hook(p)))

    def _get_generator(self, device: torch.device) -> torch.Generator:
        gen = self._generators.get(device)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.sr_seed)
            self._generators[device] = gen
        return gen

    def _make_hook(self, param: nn.Parameter) -> Any:
        @torch.no_grad()
        def _hook(p: torch.Tensor) -> None:
            if not self.enabled or p.grad is None:
                return
            p_idx, p_name, category = self._param_meta[id(p)]
            group = self.param_groups[0]
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])

            g_flat = p.grad.contiguous().view(-1)
            gnorm = float(g_flat.float().norm().item())
            if not math.isfinite(gnorm):
                raise RuntimeError(
                    f"Non-finite (NaN/Inf) LOMO gradient detected in '{p_name}'. "
                    "Aborting without modifying config per AGENTS.md."
                )
            sq = gnorm * gnorm
            self._step_gnorm_sq += sq
            self._step_module_sq[category] += sq

            if self.per_param_clip > 0.0 and gnorm > self.per_param_clip:
                g_flat = g_flat * (self.per_param_clip / (gnorm + 1e-6))

            st = self.state[p]
            st["step"] = int(st["step"]) + 1
            step_val = int(st["step"])
            step_size = lr / (1.0 - beta1**step_val)
            inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - beta2**step_val)
            decay = 1.0 - lr * weight_decay
            p_seed = (self.sr_seed ^ (step_val * 2654435761) ^ (p_idx * 0x9E3779B9)) & 0xFFFFFFFF

            was_contig = p.is_contiguous()
            p_flat = p.view(-1) if was_contig else p.contiguous().view(-1)

            if self.state_dtype_name == "int4":
                ok = cuda_bf16_sr_int4_adamw_inplace(
                    p_flat,
                    g_flat,
                    st["exp_avg_q"],
                    st["exp_avg_scale"],
                    st["exp_avg_sq_q"],
                    st["exp_avg_sq_scale"],
                    block_size=self.block_size,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    decay_factor=decay,
                    step_size=step_size,
                    inv_sqrt_bc2=inv_sqrt_bc2,
                    rng_seed=p_seed,
                    use_sr=self.stochastic_rounding,
                    use_state_sr=self.state_stochastic_rounding,
                )
                if not ok:
                    _update_int4_chunk_inplace(
                        p_flat,
                        g_flat,
                        st["exp_avg_q"],
                        st["exp_avg_scale"],
                        st["exp_avg_sq_q"],
                        st["exp_avg_sq_scale"],
                        block_size=self.block_size,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                        decay_factor=decay,
                        step_size=step_size,
                        inv_sqrt_bc2=inv_sqrt_bc2,
                        use_sr=self.stochastic_rounding,
                        use_state_sr=self.state_stochastic_rounding,
                        generator=self._get_generator(p.device),
                    )
            else:
                ok = cuda_bf16_sr_int8_adamw_inplace(
                    p_flat,
                    g_flat,
                    st["exp_avg_q"],
                    st["exp_avg_scale"],
                    st["exp_avg_sq_q"],
                    st["exp_avg_sq_scale"],
                    block_size=self.block_size,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    decay_factor=decay,
                    step_size=step_size,
                    inv_sqrt_bc2=inv_sqrt_bc2,
                    rng_seed=p_seed,
                    use_sr=self.stochastic_rounding,
                    use_state_sr=self.state_stochastic_rounding,
                )
                if not ok:
                    padded_n = st["exp_avg_q"].numel()
                    n = p_flat.numel()
                    if n == padded_n:
                        _update_int8_chunk_inplace(
                            p_flat,
                            g_flat,
                            st["exp_avg_q"],
                            st["exp_avg_scale"],
                            st["exp_avg_sq_q"],
                            st["exp_avg_sq_scale"],
                            block_size=self.block_size,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            weight_decay=weight_decay,
                            decay_factor=decay,
                            step_size=step_size,
                            inv_sqrt_bc2=inv_sqrt_bc2,
                            use_sr=self.stochastic_rounding,
                            use_state_sr=self.state_stochastic_rounding,
                            generator=self._get_generator(p.device),
                        )
                    else:
                        w_pad = torch.zeros(padded_n, device=p.device, dtype=torch.bfloat16)
                        g_pad = torch.zeros(padded_n, device=p.device, dtype=torch.bfloat16)
                        w_pad[:n].copy_(p_flat)
                        g_pad[:n].copy_(g_flat)
                        _update_int8_chunk_inplace(
                            w_pad,
                            g_pad,
                            st["exp_avg_q"],
                            st["exp_avg_scale"],
                            st["exp_avg_sq_q"],
                            st["exp_avg_sq_scale"],
                            block_size=self.block_size,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            weight_decay=weight_decay,
                            decay_factor=decay,
                            step_size=step_size,
                            inv_sqrt_bc2=inv_sqrt_bc2,
                            use_sr=self.stochastic_rounding,
                            use_state_sr=self.state_stochastic_rounding,
                            generator=self._get_generator(p.device),
                        )
                        p_flat.copy_(w_pad[:n])

            if not was_contig:
                p.copy_(p_flat.view_as(p))

            # Free gradient tensor immediately before earlier layers execute backward
            p.grad = None

        return _hook

    def begin_step(self) -> None:
        self._step_gnorm_sq = 0.0
        for k in self._step_module_sq:
            self._step_module_sq[k] = 0.0

    def pop_step_gnorm_info(self) -> dict[str, float]:
        return {
            "total": math.sqrt(self._step_gnorm_sq),
            "bitlinear": math.sqrt(self._step_module_sq["bitlinear"]),
            "engram": math.sqrt(self._step_module_sq["engram"]),
            "mamba_adapter": math.sqrt(self._step_module_sq["mamba_adapter"]),
        }

    def step(self, closure: Any | None = None) -> Any:  # type: ignore[override]
        """No-op: all parameter updates already executed inside `loss.backward()`."""
        if closure is not None:
            with torch.enable_grad():
                return closure()
        return None

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore quantized LOMO optimizer states without silently casting dtypes to BF16."""
        orig_states: dict[Any, dict[str, Any]] = {}
        for k, v in state_dict.get("state", {}).items():
            if isinstance(v, dict):
                orig_states[k] = {
                    sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }
        super().load_state_dict(state_dict)

        expected_dtypes: dict[str, torch.dtype] = (
            {
                "exp_avg_q": torch.uint8,
                "exp_avg_sq_q": torch.uint8,
                "exp_avg_scale": torch.float32,
                "exp_avg_sq_scale": torch.float32,
            }
            if self.state_dtype_name == "int4"
            else {
                "exp_avg_q": torch.int8,
                "exp_avg_sq_q": torch.uint8,
                "exp_avg_scale": torch.float32,
                "exp_avg_sq_scale": torch.float32,
            }
        )
        saved_groups = state_dict.get("param_groups", [])
        for group, saved_group in zip(self.param_groups, saved_groups):
            for p, p_id in zip(group["params"], saved_group["params"]):
                if p_id not in orig_states or p not in self.state:
                    continue
                for sk, sv in orig_states[p_id].items():
                    if isinstance(sv, torch.Tensor) and sk in expected_dtypes:
                        self.state[p][sk] = sv.to(device=p.device, dtype=expected_dtypes[sk])

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# 3. Pure-GPU Raw FP8 E4M3FN + Exact IEEE-754 SR + INT4 Master Engine (2.03 B/Param)
# ---------------------------------------------------------------------------
class _FP8E4M3WeightSlot:
    """Stores one linear matrix on GPU as raw FP8 E4M3FN (`uint8`, `w_scale=1.0`) + INT4 states."""

    def __init__(
        self,
        name: str,
        init_weight: torch.Tensor,
        *,
        device: torch.device,
        eps: float = 1e-5,
        is_binary: bool = False,
        block_size: int = 256,
    ) -> None:
        self.name = name
        self.out_features = int(init_weight.shape[0])
        self.in_features = int(init_weight.shape[1])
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
        self.engine: FP8E4M3MasterEngine | None = None
        self.slot_idx: int = 0

        w_fp = init_weight.detach().to(device=device, dtype=torch.float32).contiguous().view(-1)
        w_clamped = w_fp.clamp(-448.0, 448.0)
        self.w_storage: torch.Tensor = (
            w_clamped.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        )

        self.mq = torch.full((self.packed_bytes,), 0x88, device=device, dtype=torch.uint8)
        self.msc = torch.zeros((self.num_blocks,), device=device, dtype=torch.float32)
        self.vq = torch.zeros((self.packed_bytes,), device=device, dtype=torch.uint8)
        self.vsc = torch.zeros((self.num_blocks,), device=device, dtype=torch.float32)

        self._cached_ver: int = -1
        self._cached_w_i8: torch.Tensor | None = None
        self._cached_sw: torch.Tensor | None = None

    def invalidate_cache(self) -> None:
        self._cached_ver = -1
        self._cached_w_i8 = None
        self._cached_sw = None

    @torch.no_grad()
    def get_ternary_w_and_scale(self) -> tuple[torch.Tensor, torch.Tensor]:
        ver = int(self.w_storage._version)
        if self._cached_ver == ver and self._cached_w_i8 is not None and self._cached_sw is not None:
            return self._cached_w_i8, self._cached_sw
        w_bf = cuda_dequant_fp8_e4m3_to_bf16(self.w_storage, w_scale=1.0)
        if w_bf is None:
            raise RuntimeError(
                f"Native CUDA FP8 E4M3 dequant kernel unavailable ({cuda_kernels_build_error()}). "
                "Refusing silent fallback per AGENTS.md."
            )
        w_bf_2d = w_bf.view(self.out_features, self.in_features)
        w_i8, sw = fused_quant_ternary_int8(
            w_bf_2d, eps=self.eps, is_binary=self.is_binary, use_triton=False
        )
        self._cached_ver = ver
        self._cached_w_i8 = w_i8
        self._cached_sw = sw
        return w_i8, sw


class _FP8E4M3LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        slot: _FP8E4M3WeightSlot,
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
        slot: _FP8E4M3WeightSlot = ctx.slot
        cdtype = ctx.compute_dtype
        dy = grad_out.reshape(-1, grad_out.shape[-1]).to(cdtype)

        grad_x: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx = (dy @ w_i8.to(cdtype)) * sw.to(cdtype)
            grad_x = dx.to(ctx.x_dtype).view(ctx.orig_shape)

        x_q = x_i8.to(cdtype).mul_((sx * (1.0 / 127.0)).to(cdtype))
        dw = (dy.t() @ x_q).to(torch.bfloat16).contiguous().view(-1)

        eng = slot.engine
        if eng is not None and eng.in_backward_step:
            eng._update_slot_in_backward(slot, dw)
        else:
            if slot.grad_gpu is None:
                slot.grad_gpu = dw
            else:
                slot.grad_gpu.add_(dw)

        grad_b: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            grad_b = dy.float().sum(dim=0).to(ctx.bias_dtype)
        return grad_x, grad_b, None, None


class _FP8E4M3BitLinear(nn.Module):
    """Drop-in replacement for `BitLinear` storing its master weight as raw FP8 E4M3 (`uint8`)."""

    def __init__(self, orig: BitLinear, slot: _FP8E4M3WeightSlot) -> None:
        super().__init__()
        self.in_features = orig.in_features
        self.out_features = orig.out_features
        self.mode = orig.mode
        self.use_int8_mm = orig.use_int8_mm
        self.norm = orig.norm
        self.bias = orig.bias
        self.slot = slot
        # Register as persistent buffer so model.state_dict() / load_state_dict() saves/restores it
        self.register_buffer("w_fp8_storage", slot.w_storage)

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    def effective_bits_per_param(self) -> float:
        return TERNARY_BITS if self.mode == "1.58bit" else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.norm is None else self.norm(x)
        return _FP8E4M3LinearFn.apply(x_norm, self.bias, self.slot, self.use_int8_mm)


class _FP8E4M3LowRank(nn.Module):
    """Drop-in replacement for `LowRankBitLinear` storing A & B master weights as raw FP8 E4M3."""

    def __init__(
        self,
        orig: LowRankBitLinear,
        slot_a: _FP8E4M3WeightSlot,
        slot_b: _FP8E4M3WeightSlot,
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.in_norm is None else self.in_norm(x)
        mid = _FP8E4M3LinearFn.apply(x_norm, None, self.slot_a, self.use_int8_mm_a)
        mid_norm = self.mid_norm(mid)
        return _FP8E4M3LinearFn.apply(mid_norm, self.bias, self.slot_b, self.use_int8_mm_b)


class FP8E4M3MasterEngine(torch.optim.Optimizer):
    """Pure-GPU Raw FP8 E4M3FN + exact IEEE-754 SR + block-wise INT4 + mSR Optimizer Engine.

    Subclasses `torch.optim.Optimizer` so `LambdaLR` and `CheckpointManager` integrate natively.
    Supports both standard end-of-step global gradient clipping (`in_backward_step=False`) and
    pure-GPU in-backward LOMO (`in_backward_step=True`, ~2.03 B/param + ~0 B linear grad VRAM).
    """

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
        in_backward_step: bool = False,
        per_param_clip: float = 0.35,
        sr_seed: int = 42,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError(
                f"precision.master_dtype='fp8_e4m3' requires a CUDA device, got '{device}'. "
                "Refusing silent fallback per AGENTS.md."
            )
        if not cuda_kernels_available():
            raise RuntimeError(
                f"precision.master_dtype='fp8_e4m3' requires compiled native CUDA kernels "
                f"(src/model/cuda_kernels.cu), build error: {cuda_kernels_build_error()}. "
                "Refusing silent fallback per AGENTS.md."
            )

        self.model = model
        self.device = device
        self.block_size = int(block_size)
        self.in_backward_step = bool(in_backward_step)
        self.per_param_clip = float(per_param_clip)
        self.sr_seed = int(sr_seed)
        self.slots: list[_FP8E4M3WeightSlot] = []
        self._step_linear_gnorm_sq: float = 0.0

        self._convert_module(model, prefix="")
        if not self.slots:
            raise RuntimeError(
                "precision.master_dtype='fp8_e4m3' found zero BitLinear/LowRankBitLinear modules "
                "to convert. Refusing silent no-op per AGENTS.md."
            )
        for idx, slot in enumerate(self.slots):
            slot.engine = self
            slot.slot_idx = idx

        non_linear_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not non_linear_named:
            raise RuntimeError("FP8E4M3MasterEngine requires at least one non-linear parameter.")
        for n, p in non_linear_named:
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"FP8E4M3MasterEngine expects non-linear parameter '{n}' in torch.bfloat16, "
                    f"got {p.dtype}. Refusing silent cast per AGENTS.md."
                )

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__([p for _, p in non_linear_named], defaults)

        self.non_linear_optimizer: BF16MasterAdamW | PureGPULOMOOptimizer
        if self.in_backward_step:
            self.non_linear_optimizer = PureGPULOMOOptimizer(
                non_linear_named,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                state_dtype="int4",
                block_size=block_size,
                per_param_clip=per_param_clip,
                stochastic_rounding=True,
                state_stochastic_rounding=True,
                sr_seed=sr_seed,
            )
        else:
            self.non_linear_optimizer = BF16MasterAdamW(
                [p for _, p in non_linear_named],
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
                slot = _FP8E4M3WeightSlot(
                    f"{full_name}.weight",
                    child.weight,
                    device=self.device,
                    eps=child.eps,
                    is_binary=(child.mode == "1bit"),
                    block_size=self.block_size,
                )
                self.slots.append(slot)
                setattr(parent, child_name, _FP8E4M3BitLinear(child, slot).to(self.device))
            elif isinstance(child, LowRankBitLinear):
                slot_a = _FP8E4M3WeightSlot(
                    f"{full_name}.weight_a",
                    child.weight_a,
                    device=self.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.block_size,
                )
                slot_b = _FP8E4M3WeightSlot(
                    f"{full_name}.weight_b",
                    child.weight_b,
                    device=self.device,
                    eps=child.eps,
                    is_binary=False,
                    block_size=self.block_size,
                )
                self.slots.extend([slot_a, slot_b])
                setattr(parent, child_name, _FP8E4M3LowRank(child, slot_a, slot_b).to(self.device))
            else:
                self._convert_module(child, full_name)

    def _sync_lr_to_inner(self) -> None:
        lr = float(self.param_groups[0]["lr"])
        for pg in self.non_linear_optimizer.param_groups:
            pg["lr"] = lr

    def begin_step(self) -> None:
        self._sync_lr_to_inner()
        self._step_linear_gnorm_sq = 0.0
        if isinstance(self.non_linear_optimizer, PureGPULOMOOptimizer):
            self.non_linear_optimizer.begin_step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.non_linear_optimizer.zero_grad(set_to_none=set_to_none)
        for slot in self.slots:
            slot.grad_gpu = None

    @torch.no_grad()
    def _update_slot_kernel(self, slot: _FP8E4M3WeightSlot, g_flat: torch.Tensor) -> None:
        group = self.param_groups[0]
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        weight_decay = float(group["weight_decay"])

        slot.step_count += 1
        step_size = lr / (1.0 - beta1**slot.step_count)
        inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - beta2**slot.step_count)
        decay = 1.0 - lr * weight_decay
        p_seed = (
            self.sr_seed ^ (slot.step_count * 2654435761) ^ (slot.slot_idx * 0x9E3779B9)
        ) & 0xFFFFFFFF

        ok = cuda_fp8_e4m3_sr_int4_adamw_inplace(
            slot.w_storage,
            g_flat,
            slot.mq,
            slot.msc,
            slot.vq,
            slot.vsc,
            block_size=slot.block_size,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            decay_factor=decay,
            step_size=step_size,
            inv_sqrt_bc2=inv_sqrt_bc2,
            rng_seed=p_seed,
            use_sr=True,
            use_state_sr=True,
            w_scale=1.0,
        )
        if not ok:
            raise RuntimeError(
                f"Native CUDA FP8 E4M3+SR+INT4 kernel failed to launch for '{slot.name}'. "
                "Refusing silent fallback per AGENTS.md."
            )

    @torch.no_grad()
    def _update_slot_in_backward(self, slot: _FP8E4M3WeightSlot, dw_flat: torch.Tensor) -> None:
        gnorm = float(dw_flat.float().norm().item())
        if not math.isfinite(gnorm):
            raise RuntimeError(
                f"Non-finite (NaN/Inf) LOMO FP8 gradient detected in '{slot.name}'. "
                "Aborting without modifying config per AGENTS.md."
            )
        self._step_linear_gnorm_sq += gnorm * gnorm
        if self.per_param_clip > 0.0 and gnorm > self.per_param_clip:
            dw_flat = dw_flat * (self.per_param_clip / (gnorm + 1e-6))
        self._update_slot_kernel(slot, dw_flat)
        slot.grad_gpu = None

    def pop_step_gnorm_info(self) -> dict[str, float]:
        if isinstance(self.non_linear_optimizer, PureGPULOMOOptimizer):
            inner = self.non_linear_optimizer.pop_step_gnorm_info()
            inner_sq = inner["total"] * inner["total"]
            lin_sq = self._step_linear_gnorm_sq
            bl_sq = inner["bitlinear"] * inner["bitlinear"] + lin_sq
            return {
                "total": math.sqrt(inner_sq + lin_sq),
                "bitlinear": math.sqrt(bl_sq),
                "engram": inner["engram"],
                "mamba_adapter": inner["mamba_adapter"],
            }
        return {
            "total": math.sqrt(self._step_linear_gnorm_sq),
            "bitlinear": math.sqrt(self._step_linear_gnorm_sq),
            "engram": 0.0,
            "mamba_adapter": 0.0,
        }

    @torch.no_grad()
    def check_and_clip_grads(
        self,
        max_norm: float,
        *,
        compute_module_breakdown: bool = False,
        extra_scalars: list[torch.Tensor] | None = None,
        extra_sq_norm: float = 0.0,
    ) -> dict[str, Any]:
        """Single-sync global L2 norm check and clipping across BF16 params + FP8 linear slots."""
        names: list[str] = []
        grads: list[torch.Tensor] = []
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                names.append(name)
                grads.append(param.grad)
        for slot in self.slots:
            if slot.grad_gpu is not None:
                names.append(slot.name)
                grads.append(slot.grad_gpu)

        if not grads:
            extra_vals = [float(t.item()) for t in (extra_scalars or [])]
            total_norm = math.sqrt(max(0.0, extra_sq_norm))
            clip_coef = (
                max_norm / (total_norm + 1e-6)
                if (max_norm > 0.0 and total_norm > max_norm)
                else 1.0
            )
            return {
                "total": total_norm,
                "bitlinear": 0.0,
                "engram": 0.0,
                "mamba_adapter": 0.0,
                "extra_scalars": extra_vals,
                "clip_coef": clip_coef,
            }

        per_tensor_norms = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
        norms_fp32 = torch.stack(per_tensor_norms)
        gpu_sq_t = norms_fp32.square().sum()

        if extra_scalars:
            sync_vec = torch.stack(
                [gpu_sq_t] + [t.to(torch.float32).reshape(()) for t in extra_scalars]
            )
            synced = sync_vec.cpu().tolist()
            gpu_sq = float(synced[0])
            extra_vals = [float(v) for v in synced[1:]]
        else:
            gpu_sq = float(gpu_sq_t.item())
            extra_vals = []

        total_sq = gpu_sq + max(0.0, extra_sq_norm)
        total_norm = math.sqrt(total_sq) if total_sq >= 0.0 else float("nan")
        if not math.isfinite(total_norm):
            bad = [n for n, g in zip(names, grads) if not torch.isfinite(g).all()]
            raise RuntimeError(
                f"Non-finite (NaN/Inf) gradients detected in {len(bad)} layers: {bad[:10]}. "
                "Aborting without modifying config per AGENTS.md."
            )

        clip_coef = 1.0
        if max_norm > 0.0 and total_norm > max_norm:
            clip_coef = max_norm / (total_norm + 1e-6)
            torch._foreach_mul_(grads, clip_coef)

        if not compute_module_breakdown:
            return {
                "total": total_norm,
                "bitlinear": 0.0,
                "engram": 0.0,
                "mamba_adapter": 0.0,
                "extra_scalars": extra_vals,
                "clip_coef": clip_coef,
            }

        sq: dict[str, float] = {
            "bitlinear": 0.0,
            "engram": 0.0,
            "mamba_adapter": 0.0,
            "other": 0.0,
        }
        for name, n_val in zip(names, norms_fp32.cpu().tolist()):
            sq[_classify_param_name(name)] += n_val * n_val
        return {
            "total": total_norm,
            "bitlinear": math.sqrt(sq["bitlinear"]),
            "engram": math.sqrt(sq["engram"]),
            "mamba_adapter": math.sqrt(sq["mamba_adapter"]),
            "extra_scalars": extra_vals,
            "clip_coef": clip_coef,
        }

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> Any:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._sync_lr_to_inner()
        if self.in_backward_step:
            return loss

        self.non_linear_optimizer.step()
        for slot in self.slots:
            if slot.grad_gpu is None:
                continue
            self._update_slot_kernel(slot, slot.grad_gpu)
            slot.grad_gpu = None
        return loss

    def state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        return {
            "format": "fp8_e4m3_master_engine_v1",
            "param_groups": [
                {k: v for k, v in pg.items() if k != "params"} for pg in self.param_groups
            ],
            "non_linear_optimizer": self.non_linear_optimizer.state_dict(),
            "slots": {
                s.name: {
                    "step_count": int(s.step_count),
                    "mq": s.mq.detach().clone(),
                    "msc": s.msc.detach().clone(),
                    "vq": s.vq.detach().clone(),
                    "vsc": s.vsc.detach().clone(),
                }
                for s in self.slots
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # type: ignore[override]
        if state_dict.get("format") != "fp8_e4m3_master_engine_v1":
            raise ValueError(
                f"Incompatible optimizer state_dict format for FP8E4M3MasterEngine: "
                f"{state_dict.get('format')!r}"
            )
        saved_pgs = state_dict.get("param_groups", [])
        for pg, saved_pg in zip(self.param_groups, saved_pgs):
            for k, v in saved_pg.items():
                if k != "params":
                    pg[k] = v

        self.non_linear_optimizer.load_state_dict(state_dict["non_linear_optimizer"])
        self._sync_lr_to_inner()

        saved_slots = state_dict.get("slots", {})
        expected_names = {s.name for s in self.slots}
        if set(saved_slots.keys()) != expected_names:
            raise ValueError(
                f"FP8E4M3MasterEngine slot mismatch on load_state_dict: "
                f"expected {len(expected_names)} slots, got {len(saved_slots)}."
            )
        for s in self.slots:
            sd = saved_slots[s.name]
            s.step_count = int(sd["step_count"])
            s.mq = sd["mq"].detach().to(device=s.device, dtype=torch.uint8).contiguous()
            s.msc = sd["msc"].detach().to(device=s.device, dtype=torch.float32).contiguous()
            s.vq = sd["vq"].detach().to(device=s.device, dtype=torch.uint8).contiguous()
            s.vsc = sd["vsc"].detach().to(device=s.device, dtype=torch.float32).contiguous()
            s.grad_gpu = None
            s.invalidate_cache()

    def verify_fp8_invariants(self) -> None:
        for s in self.slots:
            if s.w_storage.dtype != torch.uint8:
                raise AssertionError(
                    f"FP8 master storage dtype drift on '{s.name}': {s.w_storage.dtype} != torch.uint8"
                )

    def remove_hooks(self) -> None:
        if isinstance(self.non_linear_optimizer, PureGPULOMOOptimizer):
            self.non_linear_optimizer.remove_hooks()
