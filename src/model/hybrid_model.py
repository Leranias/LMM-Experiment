"""Hybrid MLA / Mamba + BitLinear / Sub-1-Bit + Engram Transformer architecture.

Integrates all core architectural components:
- Component A: EngramTable (deterministic multi-head N-gram hash lookup + gating)
- Component B: Multi-Head Latent Attention (MLA) or MambaContextAdapter
- Component C: BitLinear (1.58-bit / 1-bit) / LowRankBitLinear (sub-1-bit) / CodebookLinear
"""

from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Any
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from src.config import ModelConfig

from .bitlinear import BitLinear, RMSNorm, prequantize_shared_act, prequantize_shared_fp8
from .chunked_ce import chunked_linear_cross_entropy
from .engram import EngramTable
from .engram_hadamard import HadamardInt4STEEngram
from .mamba_adapter import MambaContextAdapter
from .mla import MLAKVCache, MultiHeadLatentAttention
from .sub1bit import TERNARY_BITS, CodebookLinear, LowRankBitLinear
from .triton_kernels import fused_swiglu
from .v3_hyperloop import HyperloopMLAStack

QUANTIZED_LINEAR_PROJ_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "w_dq",
    "w_uq",
    "w_dkv",
    "w_ukv",
    "w_o",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _build_linear(
    in_features: int,
    out_features: int,
    cfg: ModelConfig,
    bias: bool = False,
    mode_override: str | None = None,
    skip_input_norm: bool = False,
) -> nn.Module:
    if not cfg.bitlinear.enabled:
        return nn.Linear(in_features, out_features, bias=bias)

    mode = mode_override if mode_override is not None else cfg.bitlinear.mode
    if mode == "bitlinear":
        mode = "1.58bit"

    if mode in ("1.58bit", "1bit"):
        return BitLinear(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            mode=mode,  # type: ignore[arg-type]
            eps=cfg.bitlinear.eps,
            skip_input_norm=skip_input_norm,
            use_int8_mm=cfg.bitlinear.selective_int8_mm,
            fast_ternary_autograd=cfg.bitlinear.fast_ternary_autograd,
            cache_quantized_weights=cfg.bitlinear.cache_quantized_weights,
            matmul_backend=cfg.bitlinear.matmul_backend,
            use_triton_kernels=cfg.bitlinear.use_triton_kernels,
            cutlass_int8_epilogue_fwd=cfg.bitlinear.cutlass_int8_epilogue_fwd,
            cutlass_int8_backward_dx=cfg.bitlinear.cutlass_int8_backward_dx,
            fp8_backward=cfg.bitlinear.fp8_backward,
            fp8_grad_dtype=cfg.bitlinear.fp8_grad_dtype,
            fp8_fast_accum=cfg.bitlinear.fp8_fast_accum,
        )
    if mode == "lowrank_bitlinear":
        assert cfg.bitlinear.target_bits is not None
        return LowRankBitLinear(
            in_features=in_features,
            out_features=out_features,
            target_bits=cfg.bitlinear.target_bits,
            bias=bias,
            eps=cfg.bitlinear.eps,
            rank_align=cfg.bitlinear.rank_align,
            skip_input_norm=skip_input_norm,
            use_int8_mm=cfg.bitlinear.selective_int8_mm,
            fast_ternary_autograd=cfg.bitlinear.fast_ternary_autograd,
            cache_quantized_weights=cfg.bitlinear.cache_quantized_weights,
            matmul_backend=cfg.bitlinear.matmul_backend,
            use_triton_kernels=cfg.bitlinear.use_triton_kernels,
            cutlass_int8_epilogue_fwd=cfg.bitlinear.cutlass_int8_epilogue_fwd,
            cutlass_int8_backward_dx=cfg.bitlinear.cutlass_int8_backward_dx,
            fp8_backward=cfg.bitlinear.fp8_backward,
            fp8_grad_dtype=cfg.bitlinear.fp8_grad_dtype,
            fp8_fast_accum=cfg.bitlinear.fp8_fast_accum,
        )
    if mode == "codebook":
        assert cfg.bitlinear.codebook_size is not None
        assert cfg.bitlinear.block_size is not None
        assert cfg.bitlinear.ema_decay is not None
        assert cfg.bitlinear.dead_code_threshold is not None
        assert cfg.bitlinear.commitment_weight is not None
        return CodebookLinear(
            in_features=in_features,
            out_features=out_features,
            codebook_size=cfg.bitlinear.codebook_size,
            block_size=cfg.bitlinear.block_size,
            ema_decay=cfg.bitlinear.ema_decay,
            dead_code_threshold=cfg.bitlinear.dead_code_threshold,
            commitment_weight=cfg.bitlinear.commitment_weight,
            bias=bias,
            eps=cfg.bitlinear.eps,
        )
    raise ValueError(f"Unsupported bitlinear mode '{mode}'.")


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE)."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self._dtype_cache_key: tuple[torch.device, torch.dtype] | None = None
        self._cos_dtype: torch.Tensor | None = None
        self._sin_dtype: torch.Tensor | None = None

    def forward(self, seq_len: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cos_cached.dtype == dtype:
            return self.cos_cached[:seq_len], self.sin_cached[:seq_len]
        if not torch.compiler.is_compiling():
            key = (self.cos_cached.device, dtype)
            if (
                self._dtype_cache_key != key
                or self._cos_dtype is None
                or self._sin_dtype is None
            ):
                self._cos_dtype = self.cos_cached.to(dtype)
                self._sin_dtype = self.sin_cached.to(dtype)
                self._dtype_cache_key = key
            return self._cos_dtype[:seq_len], self._sin_dtype[:seq_len]
        return (
            self.cos_cached[:seq_len].to(dtype),
            self.sin_cached[:seq_len].to(dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: (B, H, L, head_dim); cos, sin: (L, head_dim)
    cos_b = cos.to(q.dtype).unsqueeze(0).unsqueeze(0)
    sin_b = sin.to(q.dtype).unsqueeze(0).unsqueeze(0)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Qwen-style Grouped-Query Attention using BitLinear (or nn.Linear)."""

    def __init__(self, cfg: ModelConfig, mode_override: str | None = None) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.kv_repeat = self.num_heads // self.num_kv_heads

        self.q_proj = _build_linear(
            cfg.hidden_size, self.num_heads * self.head_dim, cfg, mode_override=mode_override
        )
        self.k_proj = _build_linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, cfg, mode_override=mode_override
        )
        self.v_proj = _build_linear(
            cfg.hidden_size, self.num_kv_heads * self.head_dim, cfg, mode_override=mode_override
        )
        self.o_proj = _build_linear(
            self.num_heads * self.head_dim, cfg.hidden_size, cfg, mode_override=mode_override
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, cos, sin)

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(attn_out)


class SwiGLUMLP(nn.Module):
    """Qwen-style SwiGLU feed-forward block using BitLinear (or nn.Linear)."""

    def __init__(self, cfg: ModelConfig, mode_override: str | None = None) -> None:
        super().__init__()
        skip_in = cfg.bitlinear.skip_redundant_double_norm
        self.gate_proj = _build_linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg,
            mode_override=mode_override,
            skip_input_norm=skip_in,
        )
        self.up_proj = _build_linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg,
            mode_override=mode_override,
            skip_input_norm=skip_in,
        )
        self.use_triton_swiglu = bool(cfg.bitlinear.use_triton_kernels)
        self.down_proj = _build_linear(
            cfg.intermediate_size,
            cfg.hidden_size,
            cfg,
            mode_override=mode_override,
            skip_input_norm=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            getattr(self.gate_proj, "accepts_prequant_act", False)
            and getattr(self.up_proj, "accepts_prequant_act", False)
            and self.gate_proj.eps == self.up_proj.eps
            and self.gate_proj.use_triton_kernels == self.up_proj.use_triton_kernels
        ):
            prequant = prequantize_shared_act(
                x, eps=self.gate_proj.eps, use_triton=self.gate_proj.use_triton_kernels
            )
            gate = self.gate_proj(x, prequant_act=prequant)
            up = self.up_proj(x, prequant_act=prequant)
        elif (
            getattr(self.gate_proj, "accepts_prequant_fp8", False)
            and getattr(self.up_proj, "accepts_prequant_fp8", False)
            and self.gate_proj.eps == self.up_proj.eps
        ):
            prequant_fp8 = prequantize_shared_fp8(x, eps=self.gate_proj.eps)
            if prequant_fp8 is not None:
                gate = self.gate_proj(x, prequant_fp8=prequant_fp8)
                up = self.up_proj(x, prequant_fp8=prequant_fp8)
            else:
                gate = self.gate_proj(x)
                up = self.up_proj(x)
        else:
            gate = self.gate_proj(x)
            up = self.up_proj(x)
        if (
            gate.shape == up.shape
            and gate.is_cuda
            and getattr(self.down_proj, "accepts_fused_swiglu", False)
            and (
                self.use_triton_swiglu
                or getattr(self.down_proj, "use_fp8_mm", False)
                or getattr(self.down_proj, "use_fp8_mm_a", False)
            )
        ):
            return self.down_proj.forward_from_swiglu(gate, up)
        if self.use_triton_swiglu:
            return self.down_proj(fused_swiglu(gate, up, use_triton=True))
        return self.down_proj(F.silu(gate) * up)


class HybridTransformerBlock(nn.Module):
    """Single Transformer block supporting either GQA or DeepSeek-style MLA + optional EngramTable."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_mla = cfg.backend == "mla"
        is_edge_block = (layer_idx == 0) or (layer_idx == cfg.num_layers - 1)
        block_mode_override = (
            cfg.bitlinear.edge_blocks_quant_mode if is_edge_block else None
        )
        self.input_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.is_mla:
            assert cfg.mla is not None
            self.attn: nn.Module = MultiHeadLatentAttention(
                hidden_size=cfg.hidden_size,
                num_heads=cfg.mla.num_heads,
                kv_lora_rank=cfg.mla.kv_lora_rank,
                q_lora_rank=cfg.mla.q_lora_rank,
                qk_nope_head_dim=cfg.mla.qk_nope_head_dim,
                qk_rope_head_dim=cfg.mla.qk_rope_head_dim,
                v_head_dim=cfg.mla.v_head_dim,
                rms_norm_eps=cfg.rms_norm_eps,
                linear_builder=lambda in_f, out_f, skip_input_norm=False: _build_linear(
                    in_f,
                    out_f,
                    cfg,
                    mode_override=block_mode_override,
                    skip_input_norm=skip_input_norm,
                ),
                skip_redundant_double_norm=cfg.bitlinear.skip_redundant_double_norm,
                value_residual_gate=(cfg.mla.value_residual and layer_idx > 0),
                value_residual_init_bias=cfg.mla.value_residual_init_bias,
                value_residual_gate_scale=cfg.mla.value_residual_gate_scale,
            )
        else:
            self.attn = GroupedQueryAttention(cfg, mode_override=block_mode_override)
        self.post_attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg, mode_override=block_mode_override)

        if cfg.engram.enabled and layer_idx in cfg.engram.layer_indices:
            if cfg.engram.mode == "hadamard_int4_ste":
                self.engram: EngramTable | HadamardInt4STEEngram | None = HadamardInt4STEEngram(
                    hidden_size=cfg.hidden_size,
                    prime_u=cfg.engram.prime_u,
                    prime_v=cfg.engram.prime_v,
                    ngram_orders=cfg.engram.ngram_orders,
                    num_heads=cfg.engram.num_heads,
                    head_dim=cfg.engram.head_dim,
                    conv_kernel_size=cfg.engram.conv_kernel_size,
                    product_gain=cfg.engram.product_gain,
                    rms_norm_eps=cfg.rms_norm_eps,
                )
            else:
                self.engram = EngramTable(
                    hidden_size=cfg.hidden_size,
                    table_size=cfg.engram.table_size,
                    ngram_orders=cfg.engram.ngram_orders,
                    num_heads=cfg.engram.num_heads,
                    head_dim=cfg.engram.head_dim,
                    conv_kernel_size=cfg.engram.conv_kernel_size,
                    rms_norm_eps=cfg.rms_norm_eps,
                )
        else:
            self.engram = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_ids: torch.Tensor,
        mem_len: int,
        engram_indices: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        c_kv_0: torch.Tensor | None = None,
        return_c_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        c_kv_out: torch.Tensor | None = None
        if self.is_mla:
            if return_c_kv:
                attn_out, _, c_kv_out = self.attn(
                    self.input_norm(x),
                    cos,
                    sin,
                    past_kv=None,
                    use_cache=False,
                    attn_mask=attn_mask,
                    c_kv_0=c_kv_0,
                    return_c_kv=True,
                )
            elif c_kv_0 is not None:
                attn_out, _ = self.attn(
                    self.input_norm(x),
                    cos,
                    sin,
                    past_kv=None,
                    use_cache=False,
                    attn_mask=attn_mask,
                    c_kv_0=c_kv_0,
                )
            else:
                attn_out, _ = self.attn(
                    self.input_norm(x),
                    cos,
                    sin,
                    past_kv=None,
                    use_cache=False,
                    attn_mask=attn_mask,
                )
            x = x + attn_out
        else:
            x = x + self.attn(self.input_norm(x), cos, sin)

        if self.engram is not None:
            if mem_len > 0:
                mem_slice = x[:, :mem_len, :]
                tok_slice = x[:, mem_len:, :]
                tok_slice = tok_slice + self.engram(
                    tok_slice, input_ids, precomputed_indices=engram_indices
                )
                x = torch.cat([mem_slice, tok_slice], dim=1)
            else:
                x = x + self.engram(x, input_ids, precomputed_indices=engram_indices)

        x = x + self.mlp(self.post_attn_norm(x))
        if return_c_kv:
            assert c_kv_out is not None
            return x, c_kv_out
        return x

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        full_input_ids: torch.Tensor,
        past_kv: MLAKVCache | None,
        past_engram_conv: torch.Tensor | None,
        c_kv_0: torch.Tensor | None = None,
        return_c_kv: bool = False,
        return_rollback_engram: bool = False,
    ) -> tuple[Any, ...]:
        """Incremental MLA forward storing ONLY compressed (c_kv, k_rope) + Engram conv tail."""
        if not self.is_mla:
            raise RuntimeError("forward_cached is only supported for backend='mla' blocks.")
        c_kv_out: torch.Tensor | None = None
        if return_c_kv:
            attn_out, present_kv, c_kv_out = self.attn(
                self.input_norm(x),
                cos,
                sin,
                past_kv=past_kv,
                use_cache=True,
                c_kv_0=c_kv_0,
                return_c_kv=True,
            )
        elif c_kv_0 is not None:
            attn_out, present_kv = self.attn(
                self.input_norm(x), cos, sin, past_kv=past_kv, use_cache=True, c_kv_0=c_kv_0
            )
        else:
            attn_out, present_kv = self.attn(
                self.input_norm(x), cos, sin, past_kv=past_kv, use_cache=True
            )
        assert present_kv is not None
        x = x + attn_out

        new_engram_conv: torch.Tensor | None = None
        rollback_engram_conv: torch.Tensor | None = None
        if self.engram is not None:
            if return_rollback_engram:
                eng_delta, new_engram_conv, rollback_engram_conv = self.engram.forward_with_cache(
                    x,
                    full_input_ids=full_input_ids,
                    past_conv_state=past_engram_conv,
                    return_rollback_state=True,
                )
            else:
                eng_delta, new_engram_conv = self.engram.forward_with_cache(
                    x, full_input_ids=full_input_ids, past_conv_state=past_engram_conv
                )
                rollback_engram_conv = new_engram_conv
            x = x + eng_delta

        x = x + self.mlp(self.post_attn_norm(x))
        if return_c_kv:
            assert c_kv_out is not None
            if return_rollback_engram:
                return x, present_kv, new_engram_conv, c_kv_out, rollback_engram_conv
            return x, present_kv, new_engram_conv, c_kv_out
        if return_rollback_engram:
            return x, present_kv, new_engram_conv, rollback_engram_conv
        return x, present_kv, new_engram_conv


def _try_build_liger_ce(ignore_index: int = -100) -> Any | None:
    """Return a LigerFusedLinearCrossEntropyLoss instance if liger_kernel is installed, else None."""
    try:
        from liger_kernel.transformers import (  # type: ignore[import-not-found]
            LigerFusedLinearCrossEntropyLoss,
        )
    except ImportError:
        return None
    return LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index, reduction="mean")


class HybridMLATransformer(nn.Module):
    """Production Hybrid Transformer integrating LowRankBitLinear/BitLinear + MLA/Mamba + Engram."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.gradient_checkpointing = False
        self.gradient_checkpointing_ratio = 1.0
        self.gradient_checkpointing_mode = "block"
        self._ckpt_layer_indices: set[int] | None = None
        self.use_liger_cross_entropy = False
        self.use_chunked_cross_entropy = False
        self.chunked_ce_chunk_size: int | str = 512
        self.regional_compile_active = False
        self._compiled_ckpt_block: Any | None = None
        self._compiled_plain_block: Any | None = None
        self._compiled_layer0_vr_ckpt: Any | None = None
        self._compiled_layer0_vr_plain: Any | None = None
        self._compiled_vr_ckpt: Any | None = None
        self._compiled_vr_plain: Any | None = None
        self._cached_quant_modules: list[BitLinear | LowRankBitLinear] | None = None
        self._cached_quant_meta_key: tuple[int, torch.device] | None = None
        self._cached_quant_inv_t: torch.Tensor | None = None
        self._cached_quant_eps_t: torch.Tensor | None = None
        self._has_custom_liger_fn = False
        self._custom_liger_factory: Any = None
        # Kept as a plain dict (no trainable params) so state_dict keys never change
        self._liger_ce_fns: dict[int, Any] = {}
        self.embed_dim = cfg.embed_dim if cfg.embed_dim is not None else cfg.hidden_size
        self.uses_factorized_embeddings = self.embed_dim != cfg.hidden_size

        self.embed_tokens = nn.Embedding(cfg.vocab_size, self.embed_dim)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

        if self.uses_factorized_embeddings:
            self.embed_in_proj: nn.Linear | None = nn.Linear(
                self.embed_dim, cfg.hidden_size, bias=False
            )
            self.embed_out_proj: nn.Linear | None = nn.Linear(
                cfg.hidden_size, self.embed_dim, bias=False
            )
            nn.init.normal_(self.embed_in_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.embed_out_proj.weight, mean=0.0, std=0.02)
        else:
            self.embed_in_proj = None
            self.embed_out_proj = None

        rope_head_dim = (
            cfg.mla.qk_rope_head_dim
            if (cfg.backend == "mla" and cfg.mla is not None)
            else (cfg.hidden_size // cfg.num_heads)
        )
        self.rotary = RotaryEmbedding(
            head_dim=rope_head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )

        if cfg.backend != "mla" and cfg.mamba_adapter.enabled:
            self.mamba_adapter: MambaContextAdapter | None = MambaContextAdapter(
                hidden_size=cfg.hidden_size,
                num_layers=cfg.mamba_adapter.num_layers,
                d_state=cfg.mamba_adapter.d_state,
                d_conv=cfg.mamba_adapter.d_conv,
                expand=cfg.mamba_adapter.expand,
                num_memory_tokens=cfg.mamba_adapter.num_memory_tokens,
                backend=cfg.mamba_adapter.backend,  # type: ignore[arg-type]
                rms_norm_eps=cfg.rms_norm_eps,
            )
        else:
            self.mamba_adapter = None

        self.layers = nn.ModuleList(
            [HybridTransformerBlock(cfg, layer_idx=i) for i in range(cfg.num_layers)]
        )
        hl_cfg = cfg.mla.hyperloop if (cfg.backend == "mla" and cfg.mla is not None) else None
        if hl_cfg is not None and hl_cfg.enabled:
            self.hyperloop: HyperloopMLAStack | None = HyperloopMLAStack(
                hidden_size=cfg.hidden_size,
                prelude_layers=hl_cfg.prelude_layers,
                core_layers=hl_cfg.core_layers,
                coda_layers=hl_cfg.coda_layers,
                num_loops=hl_cfg.num_loops,
                adaptive_mod=hl_cfg.adaptive_mod,
                mod_loop_caps=hl_cfg.mod_loop_caps,
                mod_router_aux_weight=hl_cfg.mod_router_aux_weight,
                mhc_sinkhorn_iters=hl_cfg.mhc_sinkhorn_iters,
                rms_norm_eps=cfg.rms_norm_eps,
            )
        else:
            self.hyperloop = None
        self._first_engram_layer_idx: int | None = next(
            (i for i, layer in enumerate(self.layers) if layer.engram is not None),
            None,
        )
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(self.embed_dim, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def set_gradient_checkpointing(
        self, enabled: bool, ratio: float = 1.0, mode: str = "block"
    ) -> set[int]:
        """Configure full, Engram-priority block, or op-level selective gradient checkpointing."""
        if mode not in ("block", "selective_op"):
            raise ValueError(f"gradient_checkpointing mode must be 'block' or 'selective_op', got '{mode}'.")
        self.gradient_checkpointing = bool(enabled)
        self.gradient_checkpointing_ratio = float(ratio)
        self.gradient_checkpointing_mode = mode
        num_layers = len(self.layers)

        if not self.gradient_checkpointing or num_layers == 0:
            self._ckpt_layer_indices = set()
            return set()

        if not (0.0 < ratio <= 1.0):
            raise ValueError(
                f"gradient_checkpointing ratio must be in (0.0, 1.0], got {ratio}."
            )

        if ratio >= 1.0:
            self._ckpt_layer_indices = set(range(num_layers))
            return set(self._ckpt_layer_indices)

        n_ckpt = max(1, min(num_layers, int(round(num_layers * ratio))))
        engram_layers = [
            i for i in self.cfg.engram.layer_indices
            if 0 <= i < num_layers and self.layers[i].engram is not None
        ]
        selected: list[int] = list(engram_layers[:n_ckpt])
        remaining = n_ckpt - len(selected)
        if remaining > 0:
            selected_set = set(selected)
            non_engram = [i for i in range(num_layers) if i not in selected_set]
            for k in range(remaining):
                pos = int(((k + 0.5) * len(non_engram)) // remaining)
                pos = min(len(non_engram) - 1, max(0, pos))
                selected.append(non_engram[pos])

        self._ckpt_layer_indices = set(selected)
        return set(self._ckpt_layer_indices)

    def set_chunked_cross_entropy(self, enabled: bool, chunk_size: int | str = 512) -> None:
        """Enable 0-recompute chunked linear cross-entropy (`chunk_size`: int >= 16 or 'auto')."""
        if isinstance(chunk_size, bool):
            raise ValueError(
                f"chunked_ce chunk_size must be an integer >= 16 or 'auto', got bool {chunk_size!r}."
            )
        if isinstance(chunk_size, str):
            if chunk_size.strip().lower() != "auto":
                raise ValueError(
                    f"chunked_ce chunk_size must be an integer >= 16 or 'auto', got {chunk_size!r}."
                )
            resolved: int | str = "auto"
        else:
            csz = int(chunk_size)
            if csz < 16:
                raise ValueError(
                    f"chunked_ce chunk_size must be >= 16 or 'auto', got {chunk_size}."
                )
            resolved = csz
        self.use_chunked_cross_entropy = bool(enabled)
        self.chunked_ce_chunk_size = resolved

    def refresh_quantized_weight_cache(
        self,
        compute_dtype: torch.dtype | None = None,
        *,
        enable_compiled_cache: bool = True,
    ) -> int:
        """Refresh pre-quantized ternary/scaled weight caches in-place across all BitLinear/LowRankBitLinear.

        Uses a single batched `torch._foreach_norm(..., ord=1)` pass on CUDA to compute all
        absmean scales in ~7 launches instead of 4 * N_layers per-matrix reductions + copies.
        Call once per optimizer step (outside compiled graphs) so `cache_quantized_weights=True`
        works seamlessly under `torch.compile` and CUDA Graphs with ZERO `state_dict` changes.
        Returns the number of weight matrices actually recomputed (0 on cache hit).
        """
        if self._cached_quant_modules is None:
            self._cached_quant_modules = [
                m
                for m in self.modules()
                if isinstance(m, (BitLinear, LowRankBitLinear)) and m.cache_quantized_weights
            ]
        if not self._cached_quant_modules:
            return 0

        # Collect only stale weight matrices (instant 0-kernel no-op on microbatches 1..GA-1!)
        pending: list[tuple[BitLinear | LowRankBitLinear, bool | None, torch.Tensor, torch.dtype]] = []
        for mod in self._cached_quant_modules:
            if isinstance(mod, BitLinear):
                td = compute_dtype if compute_dtype is not None else mod.weight.dtype
                if mod._needs_cache_refresh(td):
                    pending.append((mod, None, mod.weight, td))
                elif enable_compiled_cache:
                    mod._compiled_cache_active = True
            else:
                td = compute_dtype if compute_dtype is not None else mod.weight_a.dtype
                if mod._needs_refresh_one(
                    mod.weight_a, mod._need_cached_i8(True), td, is_a=True
                ):
                    pending.append((mod, True, mod.weight_a, td))
                if mod._needs_refresh_one(
                    mod.weight_b, mod._need_cached_i8(False), td, is_a=False
                ):
                    pending.append((mod, False, mod.weight_b, td))
                if enable_compiled_cache:
                    mod._compiled_cache_active = True

        if not pending:
            return 0

        # Batched CUDA L1 absmean scale computation via torch._foreach_norm + torch._foreach_copy_
        first_w = pending[0][2]
        use_batched_cuda = (
            first_w.is_cuda
            and len(pending) > 1
            and all(
                w.is_cuda and w.device == first_w.device and w.dtype == first_w.dtype
                for _, _, w, _ in pending
            )
        )
        if use_batched_cuda:
            with torch.no_grad():
                ws = [w for _, _, w, _ in pending]
                sw_dsts: list[torch.Tensor] = []
                inv_numels: list[float] = []
                eps_vals: list[float] = []
                for mod, is_a, w, td in pending:
                    if isinstance(mod, BitLinear):
                        mod._ensure_cache_buffers(td)
                        assert mod._cached_sw is not None
                        sw_dsts.append(mod._cached_sw)
                    else:
                        assert is_a is not None
                        need_i8 = mod._need_cached_i8(is_a)
                        _, cur_sw, _, _, _, _ = mod._ensure_buffers_one(w, need_i8, td, is_a=is_a)
                        sw_dsts.append(cur_sw)
                    inv_numels.append(1.0 / float(max(1, w.numel())))
                    eps_vals.append(float(mod.eps))

                norms = torch._foreach_norm(ws, 1.0, dtype=torch.float32)
                meta_key = (len(pending), first_w.device)
                if (
                    self._cached_quant_meta_key == meta_key
                    and self._cached_quant_inv_t is not None
                    and self._cached_quant_eps_t is not None
                ):
                    inv_t = self._cached_quant_inv_t
                    eps_t = self._cached_quant_eps_t
                else:
                    inv_t = torch.tensor(inv_numels, device=first_w.device, dtype=torch.float32)
                    eps_t = torch.tensor(eps_vals, device=first_w.device, dtype=torch.float32)
                    if len(pending) >= len(self._cached_quant_modules):
                        self._cached_quant_meta_key = meta_key
                        self._cached_quant_inv_t = inv_t
                        self._cached_quant_eps_t = eps_t
                scales_vec = torch.maximum(torch.stack(norms).mul_(inv_t), eps_t)
                torch._foreach_copy_(sw_dsts, list(scales_vec.unbind(0)))

            for mod, is_a, w, td in pending:
                if isinstance(mod, BitLinear):
                    mod.refresh_quantized_weight_cache(
                        compute_dtype=td,
                        enable_compiled_cache=enable_compiled_cache,
                        sw_already_populated=True,
                    )
                else:
                    assert is_a is not None
                    need_i8 = mod._need_cached_i8(is_a)
                    mod._refresh_one(w, need_i8, td, is_a=is_a, sw_already_populated=True)
                    if enable_compiled_cache:
                        mod._compiled_cache_active = True
            return len(pending)

        refreshed = 0
        for mod, is_a, w, td in pending:
            if isinstance(mod, BitLinear):
                if mod.refresh_quantized_weight_cache(
                    compute_dtype=td, enable_compiled_cache=enable_compiled_cache
                ):
                    refreshed += 1
            else:
                assert is_a is not None
                need_i8 = mod._need_cached_i8(is_a)
                if mod._refresh_one(w, need_i8, td, is_a=is_a):
                    refreshed += 1
                if enable_compiled_cache:
                    mod._compiled_cache_active = True
        return refreshed

    def invalidate_quantized_weight_cache(self) -> None:
        """Invalidate all pre-quantized weight caches across BitLinear/LowRankBitLinear layers."""
        for mod in self.modules():
            if isinstance(mod, (BitLinear, LowRankBitLinear)):
                mod.invalidate_quantized_weight_cache()

    def enable_regional_compile(
        self,
        *,
        dynamic: bool = False,
        backend: Any | None = None,
        mode: str | None = None,
    ) -> int:
        """Compile shared per-block dispatchers (`compile(ckpt(layer))` & `compile(layer)`).

        Compiles only the unique block topologies (4–5 graphs instead of 28 unrolled layers),
        preserves recompute+backward fusion inside checkpointed blocks, keeps `state_dict()`
        100% free of `_orig_mod.` prefixes, and leaves `eval()`/`generate()` cleanly eager.
        """
        compile_kwargs: dict[str, Any] = {"fullgraph": False, "dynamic": dynamic}
        if backend is not None:
            compile_kwargs["backend"] = backend
        elif mode is not None:
            compile_kwargs["mode"] = mode

        def _run_ckpt_block(
            layer: nn.Module,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            input_ids: torch.Tensor,
            mem_len: int,
            engram_indices: torch.Tensor | None,
            attn_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            return ckpt_utils.checkpoint(  # type: ignore[return-value]
                layer,
                x,
                cos,
                sin,
                input_ids,
                mem_len,
                engram_indices,
                attn_mask,
                use_reentrant=False,
            )

        def _run_plain_block(
            layer: nn.Module,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            input_ids: torch.Tensor,
            mem_len: int,
            engram_indices: torch.Tensor | None,
            attn_mask: torch.Tensor | None,
        ) -> torch.Tensor:
            return layer(
                x,
                cos,
                sin,
                input_ids=input_ids,
                mem_len=mem_len,
                engram_indices=engram_indices,
                attn_mask=attn_mask,
            )

        def _run_layer0_vr_plain(
            layer: nn.Module,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            input_ids: torch.Tensor,
            mem_len: int,
            engram_indices: torch.Tensor | None,
            attn_mask: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return layer(  # type: ignore[return-value]
                x,
                cos,
                sin,
                input_ids=input_ids,
                mem_len=mem_len,
                engram_indices=engram_indices,
                attn_mask=attn_mask,
                return_c_kv=True,
            )

        def _run_layer0_vr_ckpt(
            layer: nn.Module,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            input_ids: torch.Tensor,
            mem_len: int,
            engram_indices: torch.Tensor | None,
            attn_mask: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return ckpt_utils.checkpoint(  # type: ignore[return-value]
                _call_layer0_vr,
                layer,
                x,
                cos,
                sin,
                input_ids,
                mem_len,
                engram_indices,
                attn_mask,
                use_reentrant=False,
            )

        def _run_vr_plain(
            layer: nn.Module,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            input_ids: torch.Tensor,
            mem_len: int,
            engram_indices: torch.Tensor | None,
            attn_mask: torch.Tensor | None,
            c_kv_0: torch.Tensor | None,
        ) -> torch.Tensor:
            return layer(
                x,
                cos,
                sin,
                input_ids=input_ids,
                mem_len=mem_len,
                engram_indices=engram_indices,
                attn_mask=attn_mask,
                c_kv_0=c_kv_0,
            )

        def _run_vr_ckpt(
            layer: nn.Module,
            x: torch.Tensor,
            cos: torch.Tensor,
            sin: torch.Tensor,
            input_ids: torch.Tensor,
            mem_len: int,
            engram_indices: torch.Tensor | None,
            attn_mask: torch.Tensor | None,
            c_kv_0: torch.Tensor | None,
        ) -> torch.Tensor:
            return ckpt_utils.checkpoint(  # type: ignore[return-value]
                _call_layer_vr,
                layer,
                x,
                cos,
                sin,
                input_ids,
                mem_len,
                engram_indices,
                attn_mask,
                c_kv_0,
                use_reentrant=False,
            )

        self._compiled_ckpt_block = torch.compile(_run_ckpt_block, **compile_kwargs)
        self._compiled_plain_block = torch.compile(_run_plain_block, **compile_kwargs)
        self._compiled_layer0_vr_ckpt = torch.compile(_run_layer0_vr_ckpt, **compile_kwargs)
        self._compiled_layer0_vr_plain = torch.compile(_run_layer0_vr_plain, **compile_kwargs)
        self._compiled_vr_ckpt = torch.compile(_run_vr_ckpt, **compile_kwargs)
        self._compiled_vr_plain = torch.compile(_run_vr_plain, **compile_kwargs)
        self.regional_compile_active = len(self.layers) > 0
        return len(self.layers)

    def compile_quantized_modules(
        self,
        *,
        dynamic: bool = False,
        backend: Any | None = None,
    ) -> int:
        """Compile only BitLinear and LowRankBitLinear submodules in-place (dynamic=False).

        Avoids TorchDynamo graph breaks and C++/Triton custom-op interactions in mamba_ssm,
        EngramTable buffer hashing, and LigerFusedLinearCrossEntropyLoss while fusing all
        quantization/RMSNorm/STE elementwise kernels and keeping state_dict keys clean.
        """
        compile_kwargs: dict[str, Any] = {"fullgraph": False, "dynamic": dynamic}
        if backend is not None:
            compile_kwargs["backend"] = backend

        compiled_count = 0
        for module in self.modules():
            if isinstance(module, (BitLinear, LowRankBitLinear)):
                module.compile(**compile_kwargs)
                compiled_count += 1
        return compiled_count

    def set_liger_cross_entropy(
        self,
        enabled: bool,
        custom_factory: Any | None = None,
    ) -> bool:
        """Enable LigerFusedLinearCrossEntropyLoss if available; warn and fall back cleanly if missing."""
        self._liger_ce_fns.clear()
        self._has_custom_liger_fn = False
        self._custom_liger_factory = None

        if not enabled:
            self.use_liger_cross_entropy = False
            return False

        if custom_factory is not None:
            self._custom_liger_factory = custom_factory
            self._has_custom_liger_fn = True
            self._liger_ce_fns[-100] = custom_factory(-100)
            self.use_liger_cross_entropy = True
            return True

        ce_fn = _try_build_liger_ce(-100)
        if ce_fn is None:
            msg = (
                "training.use_liger_cross_entropy=True requested, but 'liger_kernel' is not "
                "installed in this environment. Falling back to standard PyTorch cross_entropy."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            print(f"[Warning] {msg}", flush=True)
            self.use_liger_cross_entropy = False
            return False

        self._liger_ce_fns[-100] = ce_fn
        self.use_liger_cross_entropy = True
        return True

    @torch.compiler.disable
    def _compute_liger_fused_ce(
        self,
        shift_hidden_2d: torch.Tensor,
        shift_labels_1d: torch.Tensor,
        ignore_index: int = -100,
    ) -> torch.Tensor:
        """Run LigerFusedLinearCrossEntropyLoss without allocating [B, T, V] logits in VRAM."""
        ce_fn = self._liger_ce_fns.get(ignore_index)
        if ce_fn is None:
            if self._custom_liger_factory is not None:
                ce_fn = self._custom_liger_factory(ignore_index)
            else:
                ce_fn = _try_build_liger_ce(ignore_index)
            if ce_fn is None:
                raise RuntimeError("liger_kernel is unavailable for requested ignore_index.")
            self._liger_ce_fns[ignore_index] = ce_fn

        if torch.is_autocast_enabled():
            compute_dtype = torch.get_autocast_dtype(shift_hidden_2d.device.type)
        else:
            compute_dtype = shift_hidden_2d.dtype

        lin_w = self.lm_head.weight.to(compute_dtype)
        lin_b = self.lm_head.bias.to(compute_dtype) if self.lm_head.bias is not None else None
        inp = shift_hidden_2d.to(compute_dtype).contiguous()
        tgt = shift_labels_1d.to(torch.long).contiguous()

        if lin_b is not None:
            loss = ce_fn(lin_w, inp, tgt, lin_b)
        else:
            loss = ce_fn(lin_w, inp, tgt)
        return loss.float()

    def _embed_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        emb = self.embed_tokens(token_ids)
        if self.embed_in_proj is not None:
            return self.embed_in_proj(emb)
        return emb

    def parameter_breakdown(self) -> dict[str, int]:
        """Return parameter counts by component for inspection & logging."""
        counts = {
            "total": 0,
            "bitlinear": 0,
            "engram": 0,
            "mamba_adapter": 0,
            "embeddings_and_head": 0,
            "other": 0,
        }
        seen: set[int] = set()
        for name, param in self.named_parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            n = param.numel()
            counts["total"] += n
            if "engram" in name:
                counts["engram"] += n
            elif "mamba_adapter" in name:
                counts["mamba_adapter"] += n
            elif any(k in name for k in QUANTIZED_LINEAR_PROJ_NAMES):
                counts["bitlinear"] += n
            elif name.startswith(("embed_tokens", "lm_head", "embed_in_proj", "embed_out_proj")):
                counts["embeddings_and_head"] += n
            else:
                counts["other"] += n
        # Account for opt-in FP8 E4M3 buffer-backed linear weights and CPU-offloaded Engram tables
        for module in self.modules():
            cls_name = type(module).__name__
            if cls_name == "_FP8E4M3BitLinear":
                n = int(module.slot.n_elems)
                counts["total"] += n
                counts["bitlinear"] += n
            elif cls_name == "_FP8E4M3LowRank":
                n = int(module.slot_a.n_elems) + int(module.slot_b.n_elems)
                counts["total"] += n
                counts["bitlinear"] += n
            elif cls_name == "TrainableCPUOffloadEngram":
                n = int(module.table_cpu.numel())
                counts["total"] += n
                counts["engram"] += n
        return counts

    def quantization_stats(self) -> dict[str, float | int | str | None]:
        """Compute model-wide effective bitrate and live codebook utilization stats."""
        total_virtual = 0
        weighted_index_bits = 0.0
        weighted_amortized_bits = 0.0

        cb_layers: list[CodebookLinear] = []
        bitlinear_layer_count = 0
        lowrank_layer_count = 0
        for module in self.modules():
            cls_name = type(module).__name__
            if isinstance(module, BitLinear) or cls_name in ("PackedBitLinear", "_FP8E4M3BitLinear"):
                n_virt = module.in_features * module.out_features
                bits = TERNARY_BITS if module.mode == "1.58bit" else 1.0
                total_virtual += n_virt
                weighted_index_bits += n_virt * bits
                weighted_amortized_bits += n_virt * bits
                bitlinear_layer_count += 1
            elif isinstance(module, LowRankBitLinear) or cls_name in ("PackedLowRankBitLinear", "_FP8E4M3LowRank"):
                n_virt = module.virtual_weight_count
                bits = module.effective_bits_per_param()
                total_virtual += n_virt
                weighted_index_bits += n_virt * bits
                weighted_amortized_bits += n_virt * bits
                lowrank_layer_count += 1
            elif isinstance(module, CodebookLinear):
                n_virt = module.virtual_weight_count
                total_virtual += n_virt
                weighted_index_bits += n_virt * module.index_bits_per_param()
                weighted_amortized_bits += n_virt * module.amortized_bits_per_param()
                cb_layers.append(module)

        eff_bits = weighted_index_bits / float(total_virtual) if total_virtual > 0 else 16.0
        amort_bits = weighted_amortized_bits / float(total_virtual) if total_virtual > 0 else 16.0
        breakdown = self.parameter_breakdown()
        if not self.cfg.bitlinear.enabled:
            total_virtual = breakdown["bitlinear"]
            virtual_total = breakdown["total"]
            mode_label = "fp_linear"
        else:
            virtual_total = breakdown["total"] - breakdown["bitlinear"] + total_virtual
            if self.cfg.bitlinear.edge_blocks_quant_mode is not None:
                mode_label = (
                    f"{self.cfg.bitlinear.mode}+edge_{self.cfg.bitlinear.edge_blocks_quant_mode}"
                )
            else:
                mode_label = self.cfg.bitlinear.mode

        mla_modules = [m for m in self.modules() if isinstance(m, MultiHeadLatentAttention)]
        mla_kv_reduction_pct = (
            round(mla_modules[0].kv_cache_reduction_ratio() * 100.0, 2)
            if mla_modules
            else None
        )

        stats: dict[str, float | int | str | None] = {
            "architecture_backend": self.cfg.backend,
            "mode": mode_label,
            "edge_blocks_quant_mode": self.cfg.bitlinear.edge_blocks_quant_mode,
            "bitlinear_layers": bitlinear_layer_count,
            "lowrank_layers": lowrank_layer_count,
            "mla_kv_cache_reduction_pct": mla_kv_reduction_pct,
            "virtual_linear_params": total_virtual,
            "virtual_total_params": virtual_total,
            "effective_bits_per_param": round(eff_bits, 4),
            "amortized_bits_per_param": round(amort_bits, 4),
            "codebook_layers": len(cb_layers),
            "codebook_size": cb_layers[0].codebook_size if cb_layers else None,
            "codebook_block_size": cb_layers[0].block_size if cb_layers else None,
            "codebook_active_mean": None,
            "codebook_utilization_pct": None,
            "codebook_perplexity_mean": None,
            "codebook_step_dead_resets": None,
            "codebook_total_dead_resets": None,
        }
        if cb_layers:
            stats["codebook_active_mean"] = round(
                sum(m.last_active_codes for m in cb_layers) / len(cb_layers), 2
            )
            stats["codebook_utilization_pct"] = round(
                sum(m.last_utilization_pct for m in cb_layers) / len(cb_layers), 2
            )
            stats["codebook_perplexity_mean"] = round(
                sum(m.last_codebook_perplexity for m in cb_layers) / len(cb_layers), 2
            )
            stats["codebook_step_dead_resets"] = sum(m.last_dead_code_resets for m in cb_layers)
            stats["codebook_total_dead_resets"] = sum(m.total_dead_code_resets for m in cb_layers)
        return stats

    def collect_auxiliary_loss(self) -> torch.Tensor | None:
        """Collect and clear pending VQ commitment & Hyperloop MoD router auxiliary losses."""
        losses: list[torch.Tensor] = []
        for module in self.modules():
            if isinstance(module, CodebookLinear):
                aux = module.pop_commitment_loss()
                if aux is not None:
                    losses.append(aux)
        if self.hyperloop is not None:
            hl_aux = self.hyperloop.pop_auxiliary_loss()
            if hl_aux is not None:
                losses.append(hl_aux)
        if not losses:
            return None
        return torch.stack(losses).sum() if len(losses) > 1 else losses[0]

    def forward(
        self,
        input_ids: torch.Tensor,
        context_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        ignore_index: int = -100,
        return_logits: bool | None = None,
        attn_mask: torch.Tensor | None = None,
        return_aux_hidden: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass returning optional logits, optional next-token CE loss, and optional aux loss."""
        if self.cfg.backend == "mla":
            if context_ids is not None:
                prefix_len = context_ids.shape[1]
                block_input_ids = torch.cat([context_ids, input_ids], dim=1)
            else:
                prefix_len = 0
                block_input_ids = input_ids
            hidden = self._embed_ids(block_input_ids)
            block_mem_len = 0
        else:
            tok_embeds = self._embed_ids(input_ids)
            if self.mamba_adapter is not None:
                if context_ids is None:
                    raise ValueError(
                        "mamba_adapter is enabled in config, so context_ids must be provided."
                    )
                ctx_embeds = self._embed_ids(context_ids)
                mem_prefix = self.mamba_adapter(ctx_embeds)
                prefix_len = mem_prefix.shape[1]
                hidden = torch.cat([mem_prefix, tok_embeds], dim=1)
            else:
                prefix_len = 0
                hidden = tok_embeds
            block_input_ids = input_ids
            block_mem_len = prefix_len

        total_len = hidden.shape[1]
        if total_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Total sequence length ({total_len}) exceeds model.max_seq_len ({self.cfg.max_seq_len})."
            )

        cos, sin = self.rotary(total_len, dtype=hidden.dtype)

        # Hoist deterministic Engram N-gram hashing once per micro-batch (shared by all Engram layers).
        # If Engram tables are CPU-offloaded, transfer the shared index tensor to CPU ONCE here
        # instead of issuing N synchronous GPU->CPU transfers inside each Engram layer.
        engram_indices: torch.Tensor | None = None
        if self._first_engram_layer_idx is not None:
            first_engram = self.layers[self._first_engram_layer_idx].engram
            assert first_engram is not None
            engram_indices = first_engram.compute_hash_indices(block_input_ids)
            if (
                getattr(first_engram, "table_cpu", None) is not None
                and engram_indices.device.type != "cpu"
            ):
                engram_indices = engram_indices.detach().to("cpu", dtype=torch.long)

        ckpt_enabled_global = (
            self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        )
        use_regional = self.regional_compile_active and self.training
        if not torch.compiler.is_compiling() and self.cfg.bitlinear.cache_quantized_weights:
            cache_dtype = (
                torch.get_autocast_dtype(hidden.device.type)
                if torch.is_autocast_enabled()
                else hidden.dtype
            )
            self.refresh_quantized_weight_cache(
                compute_dtype=cache_dtype, enable_compiled_cache=use_regional
            )

        use_value_res = (
            self.cfg.backend == "mla"
            and self.cfg.mla is not None
            and self.cfg.mla.value_residual
            and len(self.layers) >= 2
        )
        if self.hyperloop is not None:
            def _run_hl_block(
                idx: int,
                layer: nn.Module,
                x_in: torch.Tensor,
                c: torch.Tensor,
                s: torch.Tensor,
                ids: torch.Tensor,
                ml: int,
                e_idx: torch.Tensor | None,
                am: torch.Tensor | None,
            ) -> torch.Tensor:
                use_ckpt = ckpt_enabled_global and (
                    self._ckpt_layer_indices is None or idx in self._ckpt_layer_indices
                )
                if use_regional:
                    if use_ckpt:
                        assert self._compiled_ckpt_block is not None
                        return self._compiled_ckpt_block(layer, x_in, c, s, ids, ml, e_idx, am)
                    assert self._compiled_plain_block is not None
                    return self._compiled_plain_block(layer, x_in, c, s, ids, ml, e_idx, am)
                if use_ckpt:
                    return ckpt_utils.checkpoint(  # type: ignore[return-value]
                        layer, x_in, c, s, ids, ml, e_idx, am, use_reentrant=False
                    )
                return layer(x_in, c, s, input_ids=ids, mem_len=ml, engram_indices=e_idx, attn_mask=am)

            hidden = self.hyperloop(
                self.layers,
                hidden,
                cos,
                sin,
                input_ids=block_input_ids,
                mem_len=block_mem_len,
                engram_indices=engram_indices,
                attn_mask=attn_mask,
                run_block_fn=_run_hl_block,
                ckpt_enabled=ckpt_enabled_global,
                ckpt_layer_indices=self._ckpt_layer_indices,
            )
            c_kv_0: torch.Tensor | None = None
            layer_iter: Any = ()
        else:
            c_kv_0 = None
            layer_iter = enumerate(self.layers)
        for idx, layer in layer_iter:
            use_ckpt = ckpt_enabled_global and (
                self._ckpt_layer_indices is None or idx in self._ckpt_layer_indices
            )
            if use_value_res:
                if idx == 0:
                    if use_regional:
                        if use_ckpt:
                            assert self._compiled_layer0_vr_ckpt is not None
                            hidden, c_kv_0 = self._compiled_layer0_vr_ckpt(
                                layer,
                                hidden,
                                cos,
                                sin,
                                block_input_ids,
                                block_mem_len,
                                engram_indices,
                                attn_mask,
                            )
                        else:
                            assert self._compiled_layer0_vr_plain is not None
                            hidden, c_kv_0 = self._compiled_layer0_vr_plain(
                                layer,
                                hidden,
                                cos,
                                sin,
                                block_input_ids,
                                block_mem_len,
                                engram_indices,
                                attn_mask,
                            )
                    elif use_ckpt:
                        hidden, c_kv_0 = ckpt_utils.checkpoint(  # type: ignore[misc]
                            _call_layer0_vr,
                            layer,
                            hidden,
                            cos,
                            sin,
                            block_input_ids,
                            block_mem_len,
                            engram_indices,
                            attn_mask,
                            use_reentrant=False,
                        )
                    else:
                        hidden, c_kv_0 = layer(  # type: ignore[misc]
                            hidden,
                            cos,
                            sin,
                            input_ids=block_input_ids,
                            mem_len=block_mem_len,
                            engram_indices=engram_indices,
                            attn_mask=attn_mask,
                            return_c_kv=True,
                        )
                elif use_regional:
                    if use_ckpt:
                        assert self._compiled_vr_ckpt is not None
                        hidden = self._compiled_vr_ckpt(
                            layer,
                            hidden,
                            cos,
                            sin,
                            block_input_ids,
                            block_mem_len,
                            engram_indices,
                            attn_mask,
                            c_kv_0,
                        )
                    else:
                        assert self._compiled_vr_plain is not None
                        hidden = self._compiled_vr_plain(
                            layer,
                            hidden,
                            cos,
                            sin,
                            block_input_ids,
                            block_mem_len,
                            engram_indices,
                            attn_mask,
                            c_kv_0,
                        )
                elif use_ckpt:
                    hidden = ckpt_utils.checkpoint(  # type: ignore[assignment]
                        _call_layer_vr,
                        layer,
                        hidden,
                        cos,
                        sin,
                        block_input_ids,
                        block_mem_len,
                        engram_indices,
                        attn_mask,
                        c_kv_0,
                        use_reentrant=False,
                    )
                else:
                    hidden = layer(
                        hidden,
                        cos,
                        sin,
                        input_ids=block_input_ids,
                        mem_len=block_mem_len,
                        engram_indices=engram_indices,
                        attn_mask=attn_mask,
                        c_kv_0=c_kv_0,
                    )
                continue
            if use_regional:
                if use_ckpt:
                    assert self._compiled_ckpt_block is not None
                    hidden = self._compiled_ckpt_block(
                        layer,
                        hidden,
                        cos,
                        sin,
                        block_input_ids,
                        block_mem_len,
                        engram_indices,
                        attn_mask,
                    )
                else:
                    assert self._compiled_plain_block is not None
                    hidden = self._compiled_plain_block(
                        layer,
                        hidden,
                        cos,
                        sin,
                        block_input_ids,
                        block_mem_len,
                        engram_indices,
                        attn_mask,
                    )
            elif use_ckpt:
                if self.gradient_checkpointing_mode == "selective_op":
                    hidden = ckpt_utils.checkpoint(
                        layer,
                        hidden,
                        cos,
                        sin,
                        block_input_ids,
                        block_mem_len,
                        engram_indices,
                        attn_mask,
                        use_reentrant=False,
                        context_fn=_selective_sdpa_ckpt_context_fn,
                    )
                else:
                    hidden = ckpt_utils.checkpoint(
                        layer,
                        hidden,
                        cos,
                        sin,
                        block_input_ids,
                        block_mem_len,
                        engram_indices,
                        attn_mask,
                        use_reentrant=False,
                    )
            else:
                hidden = layer(
                    hidden,
                    cos,
                    sin,
                    input_ids=block_input_ids,
                    mem_len=block_mem_len,
                    engram_indices=engram_indices,
                    attn_mask=attn_mask,
                )

        hidden = self.norm(hidden)
        # Window masking: strip Mamba memory prefix or MLA context prefix so loss aligns 1:1 with target input_ids
        target_norm_hidden = hidden[:, prefix_len:, :] if prefix_len > 0 else hidden
        if self.embed_out_proj is not None:
            target_hidden = self.embed_out_proj(target_norm_hidden)
        else:
            target_hidden = target_norm_hidden

        out: dict[str, torch.Tensor] = {}
        if return_aux_hidden:
            out["norm_hidden"] = target_norm_hidden
            out["bottleneck_hidden"] = target_hidden
        aux_loss = self.collect_auxiliary_loss()
        if aux_loss is not None:
            out["aux_loss"] = aux_loss

        use_fused_ce = (
            labels is not None
            and self.use_liger_cross_entropy
            and (target_hidden.is_cuda or self._has_custom_liger_fn)
        )

        if use_fused_ce:
            assert labels is not None
            shift_hidden = target_hidden[:, :-1, :].contiguous().view(-1, self.embed_dim)
            shift_labels = labels[:, 1:].contiguous().view(-1)
            out["loss"] = self._compute_liger_fused_ce(
                shift_hidden,
                shift_labels,
                ignore_index=ignore_index,
            )
            if return_logits is True:
                out["logits"] = self.lm_head(target_hidden)
            return out

        if labels is not None and self.use_chunked_cross_entropy:
            shift_hidden = target_hidden[:, :-1, :]
            shift_labels = labels[:, 1:]
            out["loss"] = chunked_linear_cross_entropy(
                shift_hidden,
                self.lm_head.weight,
                shift_labels,
                chunk_size=self.chunked_ce_chunk_size,
                ignore_index=ignore_index,
                bias=self.lm_head.bias,
            )
            if return_logits is True:
                out["logits"] = self.lm_head(target_hidden)
            return out

        if labels is not None and return_logits is False:
            # Slice BEFORE lm_head so we avoid computing logits for the unused final token
            shift_hidden = target_hidden[:, :-1, :].contiguous()
            shift_logits = self.lm_head(shift_hidden)
            shift_labels = labels[:, 1:].contiguous()
            out["loss"] = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size).float(),
                shift_labels.view(-1),
                ignore_index=ignore_index,
            )
            return out

        logits = self.lm_head(target_hidden)
        if return_logits is not False:
            out["logits"] = logits

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.cfg.vocab_size).float(),
                shift_labels.view(-1),
                ignore_index=ignore_index,
            )
            out["loss"] = loss
        return out

    def forward_with_kv_cache(
        self,
        step_input_ids: torch.Tensor,
        full_input_ids: torch.Tensor,
        kv_caches: list[MLAKVCache | None] | None = None,
        engram_caches: list[torch.Tensor | None] | None = None,
        *,
        return_norm_hidden: bool = False,
        return_rollback_engram_caches: bool = False,
    ) -> tuple[Any, ...]:
        """Run one MLA prefill or decode step storing ONLY compressed (c_kv, k_rope) caches."""
        if self.cfg.backend != "mla":
            raise ValueError("forward_with_kv_cache requires model.backend == 'mla'.")

        num_slots = (
            self.hyperloop.virtual_layer_count()
            if self.hyperloop is not None
            else len(self.layers)
        )
        past_kvs = kv_caches if kv_caches is not None else [None] * num_slots
        past_engrams = engram_caches if engram_caches is not None else [None] * num_slots

        past_len = past_kvs[0][0].shape[1] if past_kvs[0] is not None else 0
        total_len = past_len + step_input_ids.shape[1]
        if total_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Cached sequence length ({total_len}) exceeds model.max_seq_len ({self.cfg.max_seq_len})."
            )

        hidden = self._embed_ids(step_input_ids)
        cos, sin = self.rotary(total_len, dtype=hidden.dtype)

        new_kvs: list[MLAKVCache] = []
        new_engrams: list[torch.Tensor | None] = []
        rollback_engrams: list[torch.Tensor | None] = []

        if self.hyperloop is not None:
            hidden, new_kvs, new_engrams, rollback_engrams = self.hyperloop.forward_with_kv_cache(
                self.layers,
                hidden,
                cos,
                sin,
                full_input_ids=full_input_ids,
                kv_caches=past_kvs,
                engram_caches=past_engrams,
                return_rollback_engram_caches=return_rollback_engram_caches,
            )
        else:
            use_value_res = (
                self.cfg.mla is not None
                and self.cfg.mla.value_residual
                and len(self.layers) >= 2
            )
            c_kv_0: torch.Tensor | None = None
            for idx, layer in enumerate(self.layers):
                if use_value_res and idx == 0:
                    res = layer.forward_cached(
                        hidden,
                        cos,
                        sin,
                        full_input_ids=full_input_ids,
                        past_kv=past_kvs[idx],
                        past_engram_conv=past_engrams[idx],
                        return_c_kv=True,
                        return_rollback_engram=return_rollback_engram_caches,
                    )
                    if return_rollback_engram_caches:
                        hidden, present_kv, new_eng, c_kv_0, rb_eng = res
                    else:
                        hidden, present_kv, new_eng, c_kv_0 = res
                        rb_eng = new_eng
                elif use_value_res:
                    res = layer.forward_cached(
                        hidden,
                        cos,
                        sin,
                        full_input_ids=full_input_ids,
                        past_kv=past_kvs[idx],
                        past_engram_conv=past_engrams[idx],
                        c_kv_0=c_kv_0,
                        return_rollback_engram=return_rollback_engram_caches,
                    )
                    if return_rollback_engram_caches:
                        hidden, present_kv, new_eng, rb_eng = res
                    else:
                        hidden, present_kv, new_eng = res
                        rb_eng = new_eng
                else:
                    res = layer.forward_cached(
                        hidden,
                        cos,
                        sin,
                        full_input_ids=full_input_ids,
                        past_kv=past_kvs[idx],
                        past_engram_conv=past_engrams[idx],
                        return_rollback_engram=return_rollback_engram_caches,
                    )
                    if return_rollback_engram_caches:
                        hidden, present_kv, new_eng, rb_eng = res
                    else:
                        hidden, present_kv, new_eng = res
                        rb_eng = new_eng
                new_kvs.append(present_kv)
                new_engrams.append(new_eng)
                rollback_engrams.append(rb_eng)

        norm_hidden = self.norm(hidden)
        proj_hidden = self.embed_out_proj(norm_hidden) if self.embed_out_proj is not None else norm_hidden
        logits = self.lm_head(proj_hidden)
        if return_norm_hidden and return_rollback_engram_caches:
            return logits, new_kvs, new_engrams, norm_hidden, rollback_engrams
        if return_norm_hidden:
            return logits, new_kvs, new_engrams, norm_hidden
        if return_rollback_engram_caches:
            return logits, new_kvs, new_engrams, rollback_engrams
        return logits, new_kvs, new_engrams

    @torch.no_grad()
    def generate_speculative_mtp(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        mtp_head: nn.Module,
        *,
        eos_token_id: int | None = None,
        stop_token_ids: list[int] | tuple[int, ...] | set[int] | None = None,
        autocast_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Bit-exact greedy M=2 self-speculative decoding using trained LightweightMTPHead.

        Verifies `[accepted, draft]` in one cached forward pass and rolls back BOTH `MLAKVCache`
        AND every `EngramTable` / `HadamardInt4STEEngram` `past_conv_state` on rejected drafts,
        guaranteeing 100.0% bit-exact greedy token parity with standard single-token decoding.
        """
        from src.training.aux_losses import predict_mtp_t2_draft_token

        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise ValueError(f"Expected prompt_ids of shape (1, P), got {tuple(prompt_ids.shape)}")
        if self.cfg.backend != "mla":
            raise ValueError("generate_speculative_mtp requires model.backend == 'mla'.")
        if max_new_tokens < 1:
            return prompt_ids.clone(), {"drafts": 0, "accepted": 0, "acceptance_rate": 0.0, "tokens_per_step": 1.0}

        was_training = self.training
        self.eval()
        device = prompt_ids.device
        stop_set: set[int] = set(int(t) for t in stop_token_ids) if stop_token_ids is not None else set()
        if eos_token_id is not None:
            stop_set.add(int(eos_token_id))
        set_stance = getattr(torch.compiler, "set_stance", None)
        stance_ctx = set_stance("force_eager") if callable(set_stance) else nullcontext()

        generated = prompt_ids.clone()
        emitted = 0
        drafts_total = 0
        drafts_accepted = 0
        verify_steps = 0

        try:
            with stance_ctx:
                amp_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
                    if autocast_dtype is not None
                    else nullcontext()
                )
                # 1. Prefill prompt -> emit token #1 and draft token #2 via MTP-2 head
                with amp_ctx:
                    logits, kv_caches, engram_caches, norm_h = self.forward_with_kv_cache(
                        step_input_ids=generated,
                        full_input_ids=generated,
                        kv_caches=None,
                        engram_caches=None,
                        return_norm_hidden=True,
                    )
                    tok_next = logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, tok_next], dim=1)
                emitted += 1
                last_h = norm_h[:, -1:, :]
                if emitted >= max_new_tokens or (stop_set and int(tok_next.item()) in stop_set):
                    return generated, {
                        "drafts": 0,
                        "accepted": 0,
                        "acceptance_rate": 0.0,
                        "tokens_per_step": 1.0,
                    }

                while emitted < max_new_tokens:
                    # Leave 1-token room if we only need 1 final token or hit max_seq_len boundary
                    remaining = max_new_tokens - emitted
                    can_speculate = (remaining >= 2) and (generated.shape[1] + 1 <= self.cfg.max_seq_len)
                    if not can_speculate:
                        with amp_ctx:
                            logits, kv_caches, engram_caches = self.forward_with_kv_cache(
                                step_input_ids=tok_next,
                                full_input_ids=generated,
                                kv_caches=kv_caches,
                                engram_caches=engram_caches,
                            )
                            tok_next = logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
                        generated = torch.cat([generated, tok_next], dim=1)
                        emitted += 1
                        verify_steps += 1
                        if stop_set and int(tok_next.item()) in stop_set:
                            break
                        continue

                    with amp_ctx:
                        draft_tok = predict_mtp_t2_draft_token(self, mtp_head, last_h, tok_next)
                        step_2 = torch.cat([tok_next, draft_tok], dim=1)  # (1, 2)
                        full_with_draft = torch.cat([generated, draft_tok], dim=1)
                        logits_2, kv_2, eng_2, norm_2, rb_eng_2 = self.forward_with_kv_cache(
                            step_input_ids=step_2,
                            full_input_ids=full_with_draft,
                            kv_caches=kv_caches,
                            engram_caches=engram_caches,
                            return_norm_hidden=True,
                            return_rollback_engram_caches=True,
                        )
                    verify_steps += 1
                    drafts_total += 1
                    verified_t1 = logits_2[:, 0, :].float().argmax(dim=-1, keepdim=True)

                    if int(verified_t1.item()) == int(draft_tok.item()):
                        # ACCEPT draft_tok AND emit bonus token verified_t2 from position 1!
                        drafts_accepted += 1
                        generated = full_with_draft
                        emitted += 1
                        kv_caches = kv_2
                        engram_caches = eng_2
                        if stop_set and int(draft_tok.item()) in stop_set:
                            break
                        bonus_tok = logits_2[:, 1, :].float().argmax(dim=-1, keepdim=True)
                        generated = torch.cat([generated, bonus_tok], dim=1)
                        emitted += 1
                        tok_next = bonus_tok
                        last_h = norm_2[:, 1:2, :]
                        if stop_set and int(bonus_tok.item()) in stop_set:
                            break
                    else:
                        # REJECT draft_tok -> roll back BOTH MLAKVCache AND Engram past_conv_state to pos 0!
                        kv_caches = [
                            (c_kv[:, :-1, :], k_rope[:, :, :-1, :]) if c_kv.shape[1] > 0 else (c_kv, k_rope)
                            for c_kv, k_rope in kv_2
                        ]
                        engram_caches = rb_eng_2
                        generated = torch.cat([generated, verified_t1], dim=1)
                        emitted += 1
                        tok_next = verified_t1
                        last_h = norm_2[:, 0:1, :]
                        if stop_set and int(verified_t1.item()) in stop_set:
                            break
        finally:
            self.train(was_training)

        acc_rate = float(drafts_accepted) / float(max(1, drafts_total))
        tok_per_step = float(max(1, emitted - 1)) / float(max(1, verify_steps))
        return generated, {
            "drafts": int(drafts_total),
            "accepted": int(drafts_accepted),
            "acceptance_rate": round(acc_rate, 4),
            "tokens_per_step": round(tok_per_step, 4),
            "verify_steps": int(verify_steps),
            "tokens_generated": int(emitted),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        repetition_penalty_start_idx: int = 0,
        eos_token_id: int | None = None,
        stop_token_ids: list[int] | tuple[int, ...] | set[int] | None = None,
        autocast_dtype: torch.dtype | None = None,
        seed: int | None = None,
        use_cache: bool | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate up to max_new_tokens from prompt_ids of shape (1, P)."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[0] != 1:
            raise ValueError(f"Expected prompt_ids of shape (1, P), got {tuple(prompt_ids.shape)}")
        if max_new_tokens < 1:
            return prompt_ids.clone()
        if repetition_penalty <= 0.0:
            raise ValueError(f"repetition_penalty must be > 0.0, got {repetition_penalty}")
        if repetition_penalty_start_idx < 0:
            raise ValueError(
                f"repetition_penalty_start_idx must be >= 0, got {repetition_penalty_start_idx}"
            )
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")

        effective_use_cache = (
            (self.cfg.backend == "mla") if use_cache is None else bool(use_cache)
        )
        if effective_use_cache and self.cfg.backend != "mla":
            raise ValueError("KV-cache generation is only supported when model.backend == 'mla'.")

        was_training = self.training
        self.eval()
        device = prompt_ids.device
        mem_len = self.cfg.mamba_adapter.num_memory_tokens if self.mamba_adapter is not None else 0
        max_tok_window = self.cfg.max_seq_len - mem_len

        gen: torch.Generator | None = None
        if temperature > 0.0 and seed is not None:
            gen = torch.Generator(device=device).manual_seed(seed)

        generated = prompt_ids.clone()
        ctx_ids = prompt_ids if self.mamba_adapter is not None else None
        stop_set: set[int] = set(int(t) for t in stop_token_ids) if stop_token_ids is not None else set()
        if eos_token_id is not None:
            stop_set.add(int(eos_token_id))
        set_stance = getattr(torch.compiler, "set_stance", None)
        stance_ctx = set_stance("force_eager") if callable(set_stance) else nullcontext()

        def _sample_next_token(
            next_logits_fp32: torch.Tensor, history_ids: torch.Tensor
        ) -> torch.Tensor:
            logits = next_logits_fp32
            if repetition_penalty != 1.0:
                pen_slice = history_ids[0, repetition_penalty_start_idx:]
                if pen_slice.numel() > 0:
                    logits = logits.clone()
                    unique_ids = torch.unique(pen_slice)
                    scores = logits[0, unique_ids]
                    scores = torch.where(
                        scores > 0, scores / repetition_penalty, scores * repetition_penalty
                    )
                    logits[0, unique_ids] = scores

            if temperature <= 0.0:
                return logits.argmax(dim=-1, keepdim=True)
            scaled = logits / temperature
            if top_k > 0 and top_k < scaled.shape[-1]:
                top_vals, _ = torch.topk(scaled, top_k, dim=-1)
                scaled = scaled.masked_fill(scaled < top_vals[:, -1:], float("-inf"))
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove_mask = cum_probs > top_p
                remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                remove_mask[:, 0] = False
                scatter_mask = torch.zeros_like(remove_mask).scatter(1, sorted_indices, remove_mask)
                scaled = scaled.masked_fill(scatter_mask, float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1, generator=gen)

        try:
            with stance_ctx:
                if effective_use_cache and (prompt_ids.shape[1] + max_new_tokens <= self.cfg.max_seq_len):
                    kv_caches: list[MLAKVCache | None] | None = None
                    engram_caches: list[torch.Tensor | None] | None = None
                    step_ids = generated

                    for _ in range(max_new_tokens):
                        amp_ctx = (
                            torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
                            if autocast_dtype is not None
                            else nullcontext()
                        )
                        with amp_ctx:
                            step_logits, kv_caches_out, engram_caches = self.forward_with_kv_cache(
                                step_input_ids=step_ids,
                                full_input_ids=generated,
                                kv_caches=kv_caches,
                                engram_caches=engram_caches,
                            )
                        kv_caches = list(kv_caches_out)
                        next_token = _sample_next_token(step_logits[:, -1, :].float(), generated)
                        generated = torch.cat([generated, next_token], dim=1)
                        step_ids = next_token
                        if stop_set and int(next_token.item()) in stop_set:
                            break
                else:
                    for _ in range(max_new_tokens):
                        cur_input = (
                            generated[:, -max_tok_window:]
                            if generated.shape[1] > max_tok_window
                            else generated
                        )
                        amp_ctx = (
                            torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
                            if autocast_dtype is not None
                            else nullcontext()
                        )
                        with amp_ctx:
                            out = self.forward(input_ids=cur_input, context_ids=ctx_ids)

                        next_token = _sample_next_token(out["logits"][:, -1, :].float(), generated)
                        generated = torch.cat([generated, next_token], dim=1)
                        if stop_set and int(next_token.item()) in stop_set:
                            break
        finally:
            self.train(was_training)

        return generated


_NEUTRAL_MLA_PRIMER_TEXT = (
    "In coastal regions, tides follow predictable cycles governed by the gravitational pull of the "
    "Moon and the Sun combined with the rotation of the Earth. Sailors and harbor engineers have "
    "recorded tidal tables for centuries to plan safe navigation through shallow channels and estuaries. "
    "Seasonal weather patterns, ocean currents, and local basin geometry further shape the timing and "
    "height of daily high and low water marks along rocky shores and sandy beaches. "
    "Meanwhile, inland rivers carry sediment from mountain watersheds toward broad deltas where "
    "freshwater ecosystems meet salty marine habitats, supporting diverse birds, fish, and wetlands. "
)


def build_mla_context_primer_ids(tokenizer: Any, primer_len: int) -> list[int]:
    """Build a neutral unrelated-document prefix ending with EOS for masked-context MLA checkpoints.

    Models trained with MLA + prefix loss-masking (`context_len > 0`) never receive Cross-Entropy
    supervision on positions `0..context_len-1`. Prepending `primer_len` tokens ending with EOS
    places a short prompt at trained positions (`>= primer_len`) as a clean new document boundary.
    """
    if primer_len <= 0:
        return []
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None:
        raise ValueError("Tokenizer must define eos_token_id to build an MLA context primer.")
    raw_ids = list(tokenizer.encode(_NEUTRAL_MLA_PRIMER_TEXT, add_special_tokens=False))
    if not raw_ids:
        raw_ids = [int(eos_id)]
    needed_body = max(0, primer_len - 1)
    if len(raw_ids) < needed_body:
        repeats = (needed_body // len(raw_ids)) + 1
        raw_ids = (raw_ids * repeats)[:needed_body]
    else:
        raw_ids = raw_ids[:needed_body]
    return raw_ids + [int(eos_id)]


_SDPA_SAVE_OPS = {
    getattr(torch.ops.aten, name, None)
    for name in (
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_attention_math",
    )
}
_SDPA_SAVE_OPS.discard(None)


def _selective_sdpa_policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> Any:
    if op in _SDPA_SAVE_OPS or getattr(op, "overloadpacket", None) in _SDPA_SAVE_OPS:
        return ckpt_utils.CheckpointPolicy.MUST_SAVE
    return ckpt_utils.CheckpointPolicy.PREFER_RECOMPUTE


def _selective_sdpa_ckpt_context_fn() -> Any:
    return ckpt_utils.create_selective_checkpoint_contexts(_selective_sdpa_policy)


def _call_layer0_vr(
    layer: nn.Module,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    input_ids: torch.Tensor,
    mem_len: int,
    engram_indices: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return layer(  # type: ignore[return-value]
        x,
        cos,
        sin,
        input_ids=input_ids,
        mem_len=mem_len,
        engram_indices=engram_indices,
        attn_mask=attn_mask,
        return_c_kv=True,
    )


def _call_layer_vr(
    layer: nn.Module,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    input_ids: torch.Tensor,
    mem_len: int,
    engram_indices: torch.Tensor | None,
    attn_mask: torch.Tensor | None,
    c_kv_0: torch.Tensor | None,
) -> torch.Tensor:
    return layer(
        x,
        cos,
        sin,
        input_ids=input_ids,
        mem_len=mem_len,
        engram_indices=engram_indices,
        attn_mask=attn_mask,
        c_kv_0=c_kv_0,
    )


# Backward-compatible aliases (original Milestone 1 naming)
DummyQwenHybridModel = HybridMLATransformer
HybridBitMambaEngramModel = HybridMLATransformer
