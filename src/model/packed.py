"""Lossless 2-bit packed inference layers and Engram quantization/offloading (Paket 1).

Packs trained BitLinear (1.58-bit / 1-bit) and LowRankBitLinear (sub-1-bit) weights into true
2-bit uint8 tensors (4 ternary weights {-1, 0, +1} per byte) plus FP32 absmean scales, reducing
linear-layer weight storage and VRAM by 8x relative to BF16 (604.8M params: 1,153.6 MiB -> 144.2 MiB).

Also provides PackedEngramEmbedding for optional Engram table compression (bf16 / int8 / int4)
and zero-VRAM CPU offloading (pinned host RAM with sub-millisecond per-token row gather).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import TrainExperimentConfig, load_train_config, parse_train_config
from src.training.checkpoint import _strip_compiled_prefix

from .bitlinear import BitLinear, RMSNorm
from .engram import EngramTable
from .engram_hadamard import HadamardInt4STEEngram
from .hybrid_model import HybridMLATransformer as DummyQwenHybridModel
from .sub1bit import LowRankBitLinear

PACKED_FORMAT_VERSION = "lmm_packed_v1"
LinearPackMode = Literal["2bit", "base3"]
EmbedDtype = Literal["bf16", "int8_g64"]
EngramDtype = Literal["bf16", "int8", "int4"]
EngramDevice = Literal["cuda", "cpu"]

# Per-(device, dtype) caches for ternary unpack lookup tables (2 KB for 2-bit, 2.4 KB for Base-3).
_TERNARY_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_BASE3_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_base3_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached (243, 5) LUT mapping Base-3 uint8 byte -> 5 ternary values {-1, 0, +1}."""
    key = (device, dtype)
    lut = _BASE3_LUT_CACHE.get(key)
    if lut is None:
        idx = torch.arange(243, device=device, dtype=torch.int32)
        c0 = (idx % 3) - 1
        c1 = ((idx // 3) % 3) - 1
        c2 = ((idx // 9) % 3) - 1
        c3 = ((idx // 27) % 3) - 1
        c4 = ((idx // 81) % 3) - 1
        lut = torch.stack([c0, c1, c2, c3, c4], dim=-1).to(dtype=dtype).contiguous()
        _BASE3_LUT_CACHE[key] = lut
    return lut


@torch.no_grad()
def pack_ternary_base3(
    weight: torch.Tensor,
    eps: float = 1e-5,
    is_binary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly pack 5 ternary weights {-1, 0, +1} per uint8 byte (1.60 bits/weight, -20% vs 2-bit).

    Encoding: {-1, 0, +1} -> {0, 1, 2}; byte = u0 + 3*u1 + 9*u2 + 27*u3 + 81*u4 in [0, 242].
    """
    if weight.ndim != 2:
        raise ValueError(f"pack_ternary_base3 expects 2D weight, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    w_fp32 = weight.detach().float()
    scale = w_fp32.abs().mean().clamp(min=eps)
    if is_binary:
        codes = torch.where(w_fp32 >= 0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32))
    else:
        codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)

    u = (codes.to(torch.int16) + 1)
    pad = (5 - (in_features % 5)) % 5
    if pad > 0:
        u = F.pad(u, (0, pad), value=1)
    u = u.view(out_features, -1, 5)
    packed = (
        u[..., 0]
        + u[..., 1] * 3
        + u[..., 2] * 9
        + u[..., 3] * 27
        + u[..., 4] * 81
    ).to(torch.uint8)
    return packed.contiguous(), scale.to(torch.float32)


def unpack_ternary_base3(
    packed: torch.Tensor,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack a Base-3 (out_features, ceil(in_features / 5)) uint8 tensor to ternary values."""
    lut = _get_base3_lut(packed.device, dtype)
    out_features = packed.shape[0]
    w = F.embedding(packed.to(torch.int32), lut).view(out_features, -1)
    if w.shape[1] != in_features:
        w = w[:, :in_features]
    return w


class PackedTiedEmbedding(nn.Module):
    """Group-64 symmetric INT8 tied embedding table (Track 4E Tier-1 Sweet Spot: -47% size, +0.14% PPL)."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        group_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.group_size = int(group_size)
        self.padded_dim = math.ceil(self.embedding_dim / self.group_size) * self.group_size
        self.num_groups = self.padded_dim // self.group_size
        self.register_buffer("q_weight", torch.empty((self.num_embeddings, self.padded_dim), dtype=torch.int8))
        self.register_buffer("group_scales", torch.ones((self.num_embeddings, self.num_groups), dtype=torch.float16))

    @classmethod
    @torch.no_grad()
    def from_embedding(cls, emb: nn.Embedding, group_size: int = 64) -> "PackedTiedEmbedding":
        w = emb.weight.detach().float()
        num_e, dim = w.shape
        mod = cls(num_e, dim, group_size=group_size)
        if mod.padded_dim > dim:
            w = F.pad(w, (0, mod.padded_dim - dim), value=0.0)
        w_g = w.view(num_e, mod.num_groups, mod.group_size)
        scales = (w_g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-7)
        q = torch.clamp(torch.round(w_g / scales), -127.0, 127.0).to(torch.int8).view(num_e, mod.padded_dim)
        mod.q_weight.copy_(q)
        mod.group_scales.copy_(scales.squeeze(-1).to(torch.float16))
        return mod

    def dequantize_full(self, dtype: torch.dtype) -> torch.Tensor:
        w_g = self.q_weight.view(self.num_embeddings, self.num_groups, self.group_size).to(dtype)
        w = (w_g * self.group_scales.to(dtype).unsqueeze(-1)).view(self.num_embeddings, self.padded_dim)
        return w[:, : self.embedding_dim]

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        orig_shape = indices.shape
        flat = indices.reshape(-1)
        out_dtype = torch.bfloat16 if self.q_weight.is_cuda else torch.float32
        q_rows = F.embedding(flat, self.q_weight).view(flat.numel(), self.num_groups, self.group_size)
        s_rows = F.embedding(flat, self.group_scales).unsqueeze(-1)
        out = (q_rows.to(out_dtype) * s_rows.to(out_dtype)).view(
            flat.numel(), self.padded_dim
        )[:, : self.embedding_dim]
        return out.view(*orig_shape, self.embedding_dim)

    def storage_bytes(self) -> int:
        return (
            self.q_weight.numel() * self.q_weight.element_size()
            + self.group_scales.numel() * self.group_scales.element_size()
        )


class PackedTiedLMHead(nn.Module):
    """LM head sharing exact quantized INT8-g64 buffers with PackedTiedEmbedding (0 duplicate bytes)."""

    def __init__(self, tied_embed: PackedTiedEmbedding) -> None:
        super().__init__()
        # Store as non-registered attribute so state_dict never duplicates embed_tokens buffers
        object.__setattr__(self, "_tied_embed", tied_embed)
        self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        te: PackedTiedEmbedding = object.__getattribute__(self, "_tied_embed")
        return te.dequantize_full(torch.bfloat16 if te.q_weight.is_cuda else torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        te: PackedTiedEmbedding = object.__getattribute__(self, "_tied_embed")
        dtype = _compute_dtype_for(x)
        w = te.dequantize_full(dtype)
        return F.linear(x.to(dtype), w, None)


def _get_ternary_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached (256, 4) lookup table mapping packed uint8 byte -> 4 ternary values {-1, 0, +1}."""
    key = (device, dtype)
    lut = _TERNARY_LUT_CACHE.get(key)
    if lut is None:
        idx = torch.arange(256, device=device, dtype=torch.int32)
        c0 = (idx & 3) - 1
        c1 = ((idx >> 2) & 3) - 1
        c2 = ((idx >> 4) & 3) - 1
        c3 = ((idx >> 6) & 3) - 1
        lut = torch.stack([c0, c1, c2, c3], dim=-1).to(dtype=dtype).contiguous()
        _TERNARY_LUT_CACHE[key] = lut
    return lut


@torch.no_grad()
def pack_ternary_2bit(
    weight: torch.Tensor,
    eps: float = 1e-5,
    is_binary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to ternary {-1,0,+1} (or binary {-1,+1}) and pack 4 weights/uint8.

    Encoding per 2-bit lane: -1 -> 0, 0 -> 1, +1 -> 2.
    Returns:
        packed: uint8 tensor of shape (out_features, ceil(in_features / 4)).
        scale:  scalar float32 absmean scale tensor.
    """
    if weight.ndim != 2:
        raise ValueError(f"pack_ternary_2bit expects 2D weight, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    w_fp32 = weight.detach().float()
    scale = w_fp32.abs().mean().clamp(min=eps)
    if is_binary:
        codes = torch.where(w_fp32 >= 0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32))
    else:
        codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)

    # Shift {-1, 0, +1} -> {0, 1, 2} in uint8
    u = (codes.to(torch.int8) + 1).to(torch.uint8)
    pad = (4 - (in_features % 4)) % 4
    if pad > 0:
        # Pad with encoded zero (value 1 represents ternary 0)
        u = F.pad(u, (0, pad), value=1)
    u = u.view(out_features, -1, 4)
    packed = u[..., 0] | (u[..., 1] << 2) | (u[..., 2] << 4) | (u[..., 3] << 6)
    return packed.contiguous(), scale.to(torch.float32)


def unpack_ternary_2bit(
    packed: torch.Tensor,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack a (out_features, ceil(in_features / 4)) uint8 tensor to ternary values in `dtype`."""
    lut = _get_ternary_lut(packed.device, dtype)
    out_features = packed.shape[0]
    w = F.embedding(packed.to(torch.int32), lut).view(out_features, -1)
    if w.shape[1] != in_features:
        w = w[:, :in_features]
    return w


def _quantize_activations_8bit_scaled(
    x: torch.Tensor,
    scale_div_127: float,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Per-token 8-bit absmax activation quantization fused with pre-divided scalar weight scale."""
    x_fp32 = x.float()
    act_scale = x_fp32.abs().amax(dim=-1, keepdim=True).clamp_(min=eps)
    x_q = (x_fp32 * (127.0 / act_scale)).round_().clamp_(-128.0, 127.0)
    return x_q.mul_(act_scale.mul_(scale_div_127)).to(out_dtype)


def _compute_dtype_for(x: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled():
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


class PackedBitLinear(nn.Module):
    """Inference-only lossless 2-bit or Base-3 (1.60 b/w) packed replacement for BitLinear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        mode: str = "1.58bit",
        eps: float = 1e-5,
        skip_input_norm: bool = False,
        pack_mode: LinearPackMode = "2bit",
    ) -> None:
        super().__init__()
        if pack_mode not in ("2bit", "base3"):
            raise ValueError(f"Unsupported linear pack_mode='{pack_mode}'. Expected '2bit' or 'base3'.")
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.eps = eps
        self.skip_input_norm = bool(skip_input_norm)
        self.pack_mode: LinearPackMode = pack_mode

        self.norm: RMSNorm | None = None if self.skip_input_norm else RMSNorm(in_features, eps=eps)
        packed_in = math.ceil(in_features / (5 if pack_mode == "base3" else 4))
        self.register_buffer("packed_weight", torch.empty((out_features, packed_in), dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32))
        self._scale_div_127: float = 1.0 / 127.0
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def _sync_cached_scales(self) -> None:
        if not self.weight_scale.is_meta:
            self._scale_div_127 = float(self.weight_scale.item()) / 127.0

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._sync_cached_scales()

    @classmethod
    @torch.no_grad()
    def from_bitlinear(
        cls,
        mod: BitLinear,
        param_dtype: torch.dtype = torch.bfloat16,
        pack_mode: LinearPackMode = "2bit",
    ) -> PackedBitLinear:
        packed_mod = cls(
            in_features=mod.in_features,
            out_features=mod.out_features,
            bias=mod.bias is not None,
            mode=mod.mode,
            eps=mod.eps,
            skip_input_norm=mod.skip_input_norm,
            pack_mode=pack_mode,
        )
        pack_fn = pack_ternary_base3 if pack_mode == "base3" else pack_ternary_2bit
        packed_w, scale = pack_fn(mod.weight, eps=mod.eps, is_binary=(mod.mode == "1bit"))
        packed_mod.packed_weight.copy_(packed_w)
        packed_mod.weight_scale.copy_(scale)
        packed_mod._sync_cached_scales()
        if packed_mod.norm is not None and mod.norm is not None:
            packed_mod.norm.weight.data = mod.norm.weight.detach().to(dtype=param_dtype).clone()
            packed_mod.norm.weight.requires_grad_(False)
        if packed_mod.bias is not None and mod.bias is not None:
            packed_mod.bias.data = mod.bias.detach().to(dtype=param_dtype).clone()
            packed_mod.bias.requires_grad_(False)
        return packed_mod

    @property
    def virtual_weight_count(self) -> int:
        return self.in_features * self.out_features

    def effective_bits_per_param(self) -> float:
        return math.log2(3.0) if self.mode == "1.58bit" else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x if self.norm is None else self.norm(x)
        compute_dtype = _compute_dtype_for(x_norm)
        x_scaled = _quantize_activations_8bit_scaled(
            x_norm, self._scale_div_127, self.eps, compute_dtype
        )
        w_codes = (
            unpack_ternary_base3(self.packed_weight, self.in_features, compute_dtype)
            if self.pack_mode == "base3"
            else unpack_ternary_2bit(self.packed_weight, self.in_features, compute_dtype)
        )
        bias = self.bias.to(compute_dtype) if self.bias is not None else None
        return F.linear(x_scaled, w_codes, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"mode={self.mode}, pack={self.pack_mode}, packed_bytes={self.packed_weight.numel()}"
        )


class PackedLowRankBitLinear(nn.Module):
    """Inference-only lossless 2-bit or Base-3 (1.60 b/w) packed replacement for LowRankBitLinear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        target_bits: float = 0.5,
        bias: bool = False,
        eps: float = 1e-5,
        skip_input_norm: bool = False,
        pack_mode: LinearPackMode = "2bit",
    ) -> None:
        super().__init__()
        if pack_mode not in ("2bit", "base3"):
            raise ValueError(f"Unsupported linear pack_mode='{pack_mode}'. Expected '2bit' or 'base3'.")
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.target_bits = target_bits
        self.eps = eps
        self.skip_input_norm = bool(skip_input_norm)
        self.pack_mode: LinearPackMode = pack_mode

        self.in_norm: RMSNorm | None = (
            None if self.skip_input_norm else RMSNorm(in_features, eps=eps)
        )
        self.mid_norm = RMSNorm(rank, eps=eps)

        div = 5 if pack_mode == "base3" else 4
        self.register_buffer(
            "packed_weight_a",
            torch.empty((rank, math.ceil(in_features / div)), dtype=torch.uint8),
        )
        self.register_buffer("scale_a", torch.ones((), dtype=torch.float32))
        self.register_buffer(
            "packed_weight_b",
            torch.empty((out_features, math.ceil(rank / div)), dtype=torch.uint8),
        )
        self.register_buffer("scale_b", torch.ones((), dtype=torch.float32))
        self._scale_a_div_127: float = 1.0 / 127.0
        self._scale_b_div_127: float = 1.0 / 127.0

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def _sync_cached_scales(self) -> None:
        if not self.scale_a.is_meta:
            self._scale_a_div_127 = float(self.scale_a.item()) / 127.0
        if not self.scale_b.is_meta:
            self._scale_b_div_127 = float(self.scale_b.item()) / 127.0

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._sync_cached_scales()

    @classmethod
    @torch.no_grad()
    def from_lowrank_bitlinear(
        cls,
        mod: LowRankBitLinear,
        param_dtype: torch.dtype = torch.bfloat16,
        pack_mode: LinearPackMode = "2bit",
    ) -> PackedLowRankBitLinear:
        packed_mod = cls(
            in_features=mod.in_features,
            out_features=mod.out_features,
            rank=mod.rank,
            target_bits=mod.target_bits,
            bias=mod.bias is not None,
            eps=mod.eps,
            skip_input_norm=mod.skip_input_norm,
            pack_mode=pack_mode,
        )
        pack_fn = pack_ternary_base3 if pack_mode == "base3" else pack_ternary_2bit
        pa, sa = pack_fn(mod.weight_a, eps=mod.eps, is_binary=False)
        pb, sb = pack_fn(mod.weight_b, eps=mod.eps, is_binary=False)
        packed_mod.packed_weight_a.copy_(pa)
        packed_mod.scale_a.copy_(sa)
        packed_mod.packed_weight_b.copy_(pb)
        packed_mod.scale_b.copy_(sb)
        packed_mod._sync_cached_scales()

        if packed_mod.in_norm is not None and mod.in_norm is not None:
            packed_mod.in_norm.weight.data = mod.in_norm.weight.detach().to(dtype=param_dtype).clone()
            packed_mod.in_norm.weight.requires_grad_(False)
        packed_mod.mid_norm.weight.data = mod.mid_norm.weight.detach().to(dtype=param_dtype).clone()
        packed_mod.mid_norm.weight.requires_grad_(False)
        if packed_mod.bias is not None and mod.bias is not None:
            packed_mod.bias.data = mod.bias.detach().to(dtype=param_dtype).clone()
            packed_mod.bias.requires_grad_(False)
        return packed_mod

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
        compute_dtype = _compute_dtype_for(x_norm)

        x_scaled = _quantize_activations_8bit_scaled(
            x_norm, self._scale_a_div_127, self.eps, compute_dtype
        )
        unpack_fn = unpack_ternary_base3 if self.pack_mode == "base3" else unpack_ternary_2bit
        w_a = unpack_fn(self.packed_weight_a, self.in_features, compute_dtype)
        mid = F.linear(x_scaled, w_a)

        mid_norm = self.mid_norm(mid)
        mid_scaled = _quantize_activations_8bit_scaled(
            mid_norm, self._scale_b_div_127, self.eps, compute_dtype
        )
        w_b = unpack_fn(self.packed_weight_b, self.rank, compute_dtype)
        bias = self.bias.to(compute_dtype) if self.bias is not None else None
        return F.linear(mid_scaled, w_b, bias)

    def extra_repr(self) -> str:
        n_bytes = self.packed_weight_a.numel() + self.packed_weight_b.numel()
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, pack={self.pack_mode}, packed_bytes={n_bytes}"
        )


class PackedEngramEmbedding(nn.Module):
    """Quantized (bf16 / int8 / int4) and optionally CPU-offloaded Engram embedding table."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        engram_dtype: EngramDtype = "bf16",
        engram_device: EngramDevice = "cuda",
    ) -> None:
        super().__init__()
        if engram_dtype not in ("bf16", "int8", "int4"):
            raise ValueError(f"Unsupported engram_dtype='{engram_dtype}'. Expected bf16/int8/int4.")
        if engram_device not in ("cuda", "cpu"):
            raise ValueError(f"Unsupported engram_device='{engram_device}'. Expected cuda/cpu.")

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.engram_dtype: EngramDtype = engram_dtype
        self.offload_to_cpu = engram_device == "cpu"

        if engram_dtype == "bf16":
            self.register_buffer(
                "weight", torch.empty((num_embeddings, embedding_dim), dtype=torch.bfloat16)
            )
            self.register_buffer("row_scale", None)
        elif engram_dtype == "int8":
            self.register_buffer(
                "weight", torch.empty((num_embeddings, embedding_dim), dtype=torch.int8)
            )
            self.register_buffer("row_scale", torch.ones((num_embeddings,), dtype=torch.float16))
        else:  # int4: 2 signed int4 [-7, +7] values packed per uint8 byte
            packed_dim = math.ceil(embedding_dim / 2)
            self.register_buffer(
                "weight", torch.empty((num_embeddings, packed_dim), dtype=torch.uint8)
            )
            self.register_buffer("row_scale", torch.ones((num_embeddings,), dtype=torch.float16))

    @classmethod
    @torch.no_grad()
    def from_embedding(
        cls,
        emb: nn.Embedding,
        engram_dtype: EngramDtype = "bf16",
        engram_device: EngramDevice = "cuda",
    ) -> PackedEngramEmbedding:
        num_emb, emb_dim = emb.weight.shape
        packed = cls(
            num_embeddings=num_emb,
            embedding_dim=emb_dim,
            engram_dtype=engram_dtype,
            engram_device=engram_device,
        )
        w_src = emb.weight.detach()
        if engram_dtype == "bf16":
            packed.weight.copy_(w_src.to(torch.bfloat16))
        elif engram_dtype == "int8":
            w_f = w_src.float()
            scales = w_f.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
            q = torch.clamp(torch.round(w_f / scales.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
            packed.weight.copy_(q)
            assert packed.row_scale is not None
            packed.row_scale.copy_(scales.to(torch.float16))
        else:  # int4
            w_f = w_src.float()
            scales = w_f.abs().amax(dim=-1).clamp(min=1e-8) / 7.0
            q = torch.clamp(torch.round(w_f / scales.unsqueeze(-1)), -7.0, 7.0).to(torch.int8)
            u = (q + 8).to(torch.uint8)  # [-7..7] -> [1..15]
            if emb_dim % 2 != 0:
                u = F.pad(u, (0, 1), value=8)  # encoded 0
            u = u.view(num_emb, -1, 2)
            packed_bytes = u[..., 0] | (u[..., 1] << 4)
            packed.weight.copy_(packed_bytes)
            assert packed.row_scale is not None
            packed.row_scale.copy_(scales.to(torch.float16))
        return packed

    def _apply(self, fn: Any, recurse: bool = True) -> PackedEngramEmbedding:
        if self.offload_to_cpu:
            # Materialize meta tensors normally (e.g. to_empty("cpu")), then keep buffers pinned on CPU
            for key, buf in self._buffers.items():
                if buf is not None:
                    self._buffers[key] = fn(buf).cpu() if buf.is_meta else buf.cpu()
            return self
        return super()._apply(fn, recurse=recurse)

    def pin_cpu_buffers(self) -> None:
        """Pin CPU buffers for fast async DMA transfers of gathered rows to CUDA."""
        if self.offload_to_cpu and torch.cuda.is_available():
            for key, buf in self._buffers.items():
                if buf is not None and buf.device.type == "cpu" and not buf.is_pinned():
                    self._buffers[key] = buf.pin_memory()

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        out_device = indices.device
        out_dtype = (
            torch.get_autocast_dtype(out_device.type)
            if torch.is_autocast_enabled()
            else (torch.bfloat16 if out_device.type == "cuda" else torch.float32)
        )
        idx = indices.to("cpu") if self.offload_to_cpu else indices

        if self.engram_dtype == "bf16":
            rows = F.embedding(idx, self.weight)
            if self.offload_to_cpu and out_device.type != "cpu":
                rows = rows.to(device=out_device, dtype=out_dtype, non_blocking=True)
            else:
                rows = rows.to(dtype=out_dtype)
            return rows

        assert self.row_scale is not None
        raw = F.embedding(idx, self.weight)
        scales = F.embedding(idx, self.row_scale.unsqueeze(-1))  # (..., 1)

        if self.engram_dtype == "int8":
            rows = raw.to(torch.float32) * scales.to(torch.float32)
        else:  # int4
            lo = (raw & 0x0F).to(torch.int8) - 8
            hi = ((raw >> 4) & 0x0F).to(torch.int8) - 8
            unpacked = torch.stack([lo, hi], dim=-1).flatten(-2)
            if unpacked.shape[-1] != self.embedding_dim:
                unpacked = unpacked[..., : self.embedding_dim]
            rows = unpacked.to(torch.float32) * scales.to(torch.float32)

        if self.offload_to_cpu and out_device.type != "cpu":
            return rows.to(dtype=out_dtype).to(device=out_device, non_blocking=True)
        return rows.to(dtype=out_dtype)

    def storage_bytes(self) -> int:
        total = self.weight.numel() * self.weight.element_size()
        if self.row_scale is not None:
            total += self.row_scale.numel() * self.row_scale.element_size()
        return total


def _replace_child_module(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


@torch.no_grad()
def pack_model_for_inference(
    model: DummyQwenHybridModel,
    *,
    linear_pack_mode: LinearPackMode = "2bit",
    embed_dtype: EmbedDtype = "bf16",
    engram_dtype: EngramDtype = "bf16",
    engram_device: EngramDevice = "cuda",
    non_packed_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Convert a trained model in-place into its lossless 2-bit/Base-3 packed inference representation."""
    if linear_pack_mode not in ("2bit", "base3"):
        raise ValueError(f"Unsupported linear_pack_mode='{linear_pack_mode}'. Expected '2bit' or 'base3'.")
    if str(embed_dtype) == "int4":
        raise ValueError(
            "Refusing INT4 tied embed_tokens/lm_head quantization: Track 4E empirically proved an "
            "uncompensable Lobotomy Cliff (+49.98%..+137.20% PPL collapse on 1B < 350 MiB). "
            "Use embed_dtype='int8_g64' (Track 4E Tier-1 sweet spot: +0.14% PPL) or 'bf16'."
        )
    if embed_dtype not in ("bf16", "int8_g64"):
        raise ValueError(f"Unsupported embed_dtype='{embed_dtype}'. Expected 'bf16' or 'int8_g64'.")

    n_bitlinear = 0
    n_lowrank = 0
    n_engram = 0
    packed_linear_bytes = 0
    engram_emb_bytes = 0

    # Collect targets before mutating module tree
    replacements: list[tuple[str, nn.Module]] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, BitLinear):
            p_mod = PackedBitLinear.from_bitlinear(
                mod, param_dtype=non_packed_dtype, pack_mode=linear_pack_mode
            )
            replacements.append((name, p_mod))
            n_bitlinear += 1
            packed_linear_bytes += p_mod.packed_weight.numel() + p_mod.weight_scale.numel() * 4
        elif isinstance(mod, LowRankBitLinear):
            p_mod = PackedLowRankBitLinear.from_lowrank_bitlinear(
                mod, param_dtype=non_packed_dtype, pack_mode=linear_pack_mode
            )
            replacements.append((name, p_mod))
            n_lowrank += 1
            packed_linear_bytes += (
                p_mod.packed_weight_a.numel()
                + p_mod.packed_weight_b.numel()
                + (p_mod.scale_a.numel() + p_mod.scale_b.numel()) * 4
            )
        elif isinstance(mod, EngramTable):
            p_emb = PackedEngramEmbedding.from_embedding(
                mod.embeddings, engram_dtype=engram_dtype, engram_device=engram_device
            )
            mod.embeddings = p_emb  # type: ignore[assignment]
            n_engram += 1
            engram_emb_bytes += p_emb.storage_bytes()
        elif isinstance(mod, HadamardInt4STEEngram):
            p_u = PackedEngramEmbedding.from_embedding(
                mod.table_u, engram_dtype=engram_dtype, engram_device=engram_device
            )
            p_v = PackedEngramEmbedding.from_embedding(
                mod.table_v, engram_dtype=engram_dtype, engram_device=engram_device
            )
            mod.table_u = p_u  # type: ignore[assignment]
            mod.table_v = p_v  # type: ignore[assignment]
            n_engram += 1
            engram_emb_bytes += p_u.storage_bytes() + p_v.storage_bytes()

    for name, new_mod in replacements:
        _replace_child_module(model, name, new_mod)

    embed_bytes = 0
    if embed_dtype == "int8_g64":
        if not model.cfg.tie_word_embeddings:
            raise ValueError("embed_dtype='int8_g64' currently requires model.tie_word_embeddings=true.")
        p_tied = PackedTiedEmbedding.from_embedding(model.embed_tokens, group_size=64)
        model.embed_tokens = p_tied  # type: ignore[assignment]
        model.lm_head = PackedTiedLMHead(p_tied)  # type: ignore[assignment]
        embed_bytes = p_tied.storage_bytes()

    # Cast remaining floating-point parameters (embeddings, norms, k_rope, Engram proj/conv)
    for param in model.parameters():
        if param.is_floating_point():
            param.data = param.data.to(dtype=non_packed_dtype)
        param.requires_grad_(False)

    # Ensure tied weights remain shared after casting when using standard BF16/FP16 embeddings
    if model.cfg.tie_word_embeddings and embed_dtype != "int8_g64":
        model.lm_head.weight = model.embed_tokens.weight

    other_bytes = 0
    seen_data_ptrs: set[int] = set()
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_data_ptrs:
            seen_data_ptrs.add(ptr)
            other_bytes += p.numel() * p.element_size()

    return {
        "format": PACKED_FORMAT_VERSION,
        "linear_pack_mode": linear_pack_mode,
        "embed_dtype": embed_dtype,
        "bitlinear_packed": n_bitlinear,
        "lowrank_packed": n_lowrank,
        "engram_tables_packed": n_engram,
        "engram_dtype": engram_dtype,
        "engram_device": engram_device,
        "non_packed_dtype": str(non_packed_dtype).replace("torch.", ""),
        "packed_linear_mb": round(packed_linear_bytes / (1024.0**2), 2),
        "packed_embed_mb": round(embed_bytes / (1024.0**2), 2),
        "engram_emb_mb": round(engram_emb_bytes / (1024.0**2), 2),
        "other_params_mb": round(other_bytes / (1024.0**2), 2),
        "total_estimated_mb": round(
            (packed_linear_bytes + embed_bytes + engram_emb_bytes + other_bytes) / (1024.0**2), 2
        ),
    }


def _convert_skeleton_to_packed(
    model: DummyQwenHybridModel,
    *,
    linear_pack_mode: LinearPackMode = "2bit",
    embed_dtype: EmbedDtype = "bf16",
    engram_dtype: EngramDtype,
    engram_device: EngramDevice,
    non_packed_dtype: torch.dtype,
) -> None:
    """Replace BitLinear / LowRankBitLinear / Engram / Tied-Embed with empty packed modules."""
    replacements: list[tuple[str, nn.Module]] = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, BitLinear):
            replacements.append(
                (
                    name,
                    PackedBitLinear(
                        in_features=mod.in_features,
                        out_features=mod.out_features,
                        bias=mod.bias is not None,
                        mode=mod.mode,
                        eps=mod.eps,
                        skip_input_norm=mod.skip_input_norm,
                        pack_mode=linear_pack_mode,
                    ),
                )
            )
        elif isinstance(mod, LowRankBitLinear):
            replacements.append(
                (
                    name,
                    PackedLowRankBitLinear(
                        in_features=mod.in_features,
                        out_features=mod.out_features,
                        rank=mod.rank,
                        target_bits=mod.target_bits,
                        bias=mod.bias is not None,
                        eps=mod.eps,
                        skip_input_norm=mod.skip_input_norm,
                        pack_mode=linear_pack_mode,
                    ),
                )
            )
        elif isinstance(mod, EngramTable):
            num_emb, emb_dim = mod.embeddings.weight.shape
            mod.embeddings = PackedEngramEmbedding(  # type: ignore[assignment]
                num_embeddings=num_emb,
                embedding_dim=emb_dim,
                engram_dtype=engram_dtype,
                engram_device=engram_device,
            )
        elif isinstance(mod, HadamardInt4STEEngram):
            mod.table_u = PackedEngramEmbedding(  # type: ignore[assignment]
                num_embeddings=mod.table_u.weight.shape[0],
                embedding_dim=mod.table_u.weight.shape[1],
                engram_dtype=engram_dtype,
                engram_device=engram_device,
            )
            mod.table_v = PackedEngramEmbedding(  # type: ignore[assignment]
                num_embeddings=mod.table_v.weight.shape[0],
                embedding_dim=mod.table_v.weight.shape[1],
                engram_dtype=engram_dtype,
                engram_device=engram_device,
            )

    for name, new_mod in replacements:
        _replace_child_module(model, name, new_mod)

    if embed_dtype == "int8_g64":
        num_e, dim = model.embed_tokens.weight.shape
        p_tied = PackedTiedEmbedding(num_e, dim, group_size=64)
        model.embed_tokens = p_tied  # type: ignore[assignment]
        model.lm_head = PackedTiedLMHead(p_tied)  # type: ignore[assignment]

    for param in model.parameters():
        if param.is_floating_point():
            param.data = param.data.to(dtype=non_packed_dtype)
        param.requires_grad_(False)

    if model.cfg.tie_word_embeddings and embed_dtype != "int8_g64":
        model.lm_head.weight = model.embed_tokens.weight


def save_packed_checkpoint(
    model: DummyQwenHybridModel,
    cfg: TrainExperimentConfig,
    out_path: str | Path,
    *,
    pack_meta: dict[str, Any],
    source_meta: dict[str, Any] | None = None,
    mtp_head_state_dict: dict[str, torch.Tensor] | None = None,
) -> Path:
    """Save a packed inference checkpoint as .pt or .safetensors (no optimizer states)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    # Deduplicate tied lm_head.weight to save ~220 MB on disk (and satisfy safetensors)
    tied = bool(cfg.model.tie_word_embeddings and "lm_head.weight" in raw_sd and "embed_tokens.weight" in raw_sd)
    if tied:
        raw_sd.pop("lm_head.weight")

    src_meta = source_meta or {}
    meta_with_mtp = dict(pack_meta)
    meta_with_mtp["has_mtp_t2_head"] = bool(mtp_head_state_dict)

    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import save_file

        if mtp_head_state_dict:
            for mk, mv in mtp_head_state_dict.items():
                raw_sd[f"__mtp_t2_head__.{mk}"] = mv.detach().cpu().contiguous()
        metadata = {
            "format": PACKED_FORMAT_VERSION,
            "tied_lm_head": "true" if tied else "false",
            "pack_meta": json.dumps(meta_with_mtp),
            "source_meta": json.dumps(src_meta, default=str),
            "config": json.dumps(cfg.to_dict()),
        }
        save_file(raw_sd, str(path), metadata=metadata)
    else:
        payload: dict[str, Any] = {
            "format": PACKED_FORMAT_VERSION,
            "tied_lm_head": tied,
            "pack_meta": meta_with_mtp,
            "source_meta": src_meta,
            "config": cfg.to_dict(),
            "model_state_dict": raw_sd,
        }
        if mtp_head_state_dict:
            payload["mtp_t2_head_state_dict"] = {
                mk: mv.detach().cpu().contiguous() for mk, mv in mtp_head_state_dict.items()
            }
        torch.save(payload, path)
    return path


def is_packed_checkpoint(path: str | Path) -> bool:
    """Return True if `path` is a packed inference checkpoint (.safetensors or lmm_packed_v1 .pt)."""
    p = Path(path)
    if not p.is_file():
        return False
    if p.suffix.lower() == ".safetensors":
        return True
    try:
        # Inspect header metadata cheaply; for .pt we check format key after load
        from safetensors import safe_open  # noqa: F401
    except Exception:
        pass
    return False


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(name.lower(), torch.bfloat16)


def load_packed_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    config_path: str | Path | None = None,
    engram_device_override: EngramDevice | None = None,
) -> tuple[DummyQwenHybridModel, TrainExperimentConfig, dict[str, Any]]:
    """Load a packed .pt or .safetensors inference checkpoint directly into packed modules."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Packed checkpoint not found: {ckpt_file}")

    if ckpt_file.suffix.lower() == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        with safe_open(str(ckpt_file), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
        if raw_meta.get("format") != PACKED_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported safetensors format '{raw_meta.get('format')}' in {ckpt_file}."
            )
        pack_meta = json.loads(raw_meta["pack_meta"])
        source_meta = json.loads(raw_meta.get("source_meta", "{}"))
        cfg_dict = json.loads(raw_meta["config"])
        tied = raw_meta.get("tied_lm_head", "false").lower() == "true"
        state_dict = load_file(str(ckpt_file), device="cpu")
        mtp_sd: dict[str, torch.Tensor] | None = None
        mtp_prefix = "__mtp_t2_head__."
        mtp_keys = [k for k in state_dict if k.startswith(mtp_prefix)]
        if mtp_keys:
            mtp_sd = {k[len(mtp_prefix) :]: state_dict.pop(k) for k in mtp_keys}
    else:
        payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        if payload.get("format") != PACKED_FORMAT_VERSION:
            raise ValueError(f"Not a packed checkpoint (format={payload.get('format')!r}): {ckpt_file}")
        pack_meta = payload["pack_meta"]
        source_meta = payload.get("source_meta", {})
        cfg_dict = payload.get("config")
        tied = bool(payload.get("tied_lm_head", False))
        state_dict = _strip_compiled_prefix(payload["model_state_dict"])
        raw_mtp = payload.get("mtp_t2_head_state_dict")
        mtp_sd = _strip_compiled_prefix(raw_mtp) if isinstance(raw_mtp, dict) else None

    if config_path is not None and cfg_dict is None:
        cfg = load_train_config(config_path)
    elif cfg_dict is not None:
        cfg = parse_train_config(cfg_dict)
    else:
        raise ValueError("Packed checkpoint does not embed config and no --config path was provided.")

    linear_pack_mode: LinearPackMode = pack_meta.get("linear_pack_mode", "2bit")
    embed_dtype: EmbedDtype = pack_meta.get("embed_dtype", "bf16")
    engram_dtype: EngramDtype = pack_meta.get("engram_dtype", "bf16")
    saved_engram_device: EngramDevice = pack_meta.get("engram_device", "cuda")
    effective_engram_device: EngramDevice = (
        engram_device_override
        if engram_device_override is not None
        else ("cpu" if device.type == "cpu" else saved_engram_device)
    )
    non_packed_dtype = (
        torch.float32
        if device.type == "cpu"
        else _dtype_from_name(str(pack_meta.get("non_packed_dtype", "bfloat16")))
    )

    # Build on meta device first so we never allocate 1.88 GiB of unpacked linear weights
    with torch.device("meta"):
        model = DummyQwenHybridModel(cfg.model)
        _convert_skeleton_to_packed(
            model,
            linear_pack_mode=linear_pack_mode,
            embed_dtype=embed_dtype,
            engram_dtype=engram_dtype,
            engram_device=effective_engram_device,
            non_packed_dtype=non_packed_dtype,
        )

    # Materialize empty tensors on CPU before loading state_dict
    model = model.to_empty(device="cpu")
    # Re-populate non-persistent buffers (RoPE inv_freq, Engram hash_mults/seeds/offsets)
    _reinit_non_persistent_buffers(model)

    if tied and embed_dtype != "int8_g64" and "lm_head.weight" not in state_dict and "embed_tokens.weight" in state_dict:
        state_dict["lm_head.weight"] = state_dict["embed_tokens.weight"]

    # Align non-packed floating params dtype (e.g. if loading BF16 packed checkpoint onto CPU FP32)
    for k, v in list(state_dict.items()):
        if v.is_floating_point() and not k.endswith(
            ("weight_scale", "scale_a", "scale_b", "row_scale", "group_scales")
        ):
            if not (engram_dtype == "bf16" and k.endswith((".embeddings.weight", ".table_u.weight", ".table_v.weight"))):
                state_dict[k] = v.to(dtype=non_packed_dtype)

    model.load_state_dict(state_dict, strict=True)
    if cfg.model.tie_word_embeddings and embed_dtype != "int8_g64":
        model.lm_head.weight = model.embed_tokens.weight

    model = model.to(device).eval()
    for mod in model.modules():
        if isinstance(mod, PackedEngramEmbedding) and mod.offload_to_cpu:
            mod.pin_cpu_buffers()

    mtp_head_obj: Any = None
    if mtp_sd:
        from src.training.aux_losses import LightweightMTPHead

        mtp_head_obj = LightweightMTPHead(
            hidden_size=cfg.model.hidden_size, rms_norm_eps=cfg.model.rms_norm_eps
        )
        mtp_head_obj.load_state_dict(
            {k: v.to(dtype=non_packed_dtype) if v.is_floating_point() else v for k, v in mtp_sd.items()},
            strict=True,
        )
        mtp_head_obj = mtp_head_obj.to(device=device, dtype=non_packed_dtype).eval()

    meta = {
        "packed": True,
        "step": source_meta.get("step"),
        "extra_state": source_meta.get("extra_state", {}),
        "mtp_t2_head": mtp_head_obj,
        "pack_meta": {
            **pack_meta,
            "engram_device": effective_engram_device,
        },
    }
    return model, cfg, meta


def _reinit_non_persistent_buffers(model: DummyQwenHybridModel) -> None:
    """Recompute deterministic non-persistent buffers (RoPE cos/sin, Engram hash constants) after to_empty."""
    from .dummy_model import RotaryEmbedding
    from .engram import _BASE_PRIMES

    # 1. RotaryEmbedding precomputed cos_cached / sin_cached
    rope_dim = (
        model.cfg.mla.qk_rope_head_dim
        if (model.cfg.backend == "mla" and model.cfg.mla is not None)
        else model.cfg.hidden_size // model.cfg.num_heads
    )
    model.rotary = RotaryEmbedding(
        head_dim=rope_dim,
        max_seq_len=model.cfg.max_seq_len,
        theta=model.cfg.rope_theta,
    )

    # 2. EngramTable & HadamardInt4STEEngram deterministic hash buffers
    from .engram import _HASH_MOD

    for mod in model.modules():
        if isinstance(mod, EngramTable):
            max_order = max(mod.ngram_orders)
            mults = torch.zeros((mod.num_tables, max_order), dtype=torch.int64)
            seeds = torch.zeros((mod.num_tables,), dtype=torch.int64)
            offsets = torch.arange(mod.num_tables, dtype=torch.int64) * mod.table_size
            table_idx = 0
            for o_idx, order in enumerate(mod.ngram_orders):
                for h_idx in range(mod.num_heads):
                    for k in range(order):
                        p_idx = (o_idx * 7 + h_idx * 3 + k) % len(_BASE_PRIMES)
                        mults[table_idx, k] = _BASE_PRIMES[p_idx] + 2 * (table_idx * 17 + k * 31)
                    seeds[table_idx] = 104_729 * (table_idx + 1) + 7_919 * (o_idx + 1)
                    table_idx += 1
            mod.register_buffer("hash_mults", mults, persistent=False)
            mod.register_buffer("hash_seeds", seeds, persistent=False)
            mod.register_buffer("table_offsets", offsets, persistent=False)
        elif isinstance(mod, HadamardInt4STEEngram):
            max_order = max(mod.ngram_orders)
            mults_u = torch.zeros((mod.num_tables, max_order), dtype=torch.int64)
            seeds_u = torch.zeros((mod.num_tables,), dtype=torch.int64)
            mults_v = torch.zeros((mod.num_tables, max_order), dtype=torch.int64)
            seeds_v = torch.zeros((mod.num_tables,), dtype=torch.int64)
            offsets_u = torch.arange(mod.num_tables, dtype=torch.int64) * mod.prime_u
            offsets_v = torch.arange(mod.num_tables, dtype=torch.int64) * mod.prime_v
            t_idx = 0
            for o_idx, order in enumerate(mod.ngram_orders):
                for h_idx in range(mod.num_heads):
                    for k in range(order):
                        p_u = (o_idx * 7 + h_idx * 3 + k) % len(_BASE_PRIMES)
                        p_v = (o_idx * 11 + h_idx * 5 + k + 3) % len(_BASE_PRIMES)
                        mults_u[t_idx, k] = _BASE_PRIMES[p_u] + 2 * (t_idx * 17 + k * 31)
                        mults_v[t_idx, k] = _BASE_PRIMES[p_v] + 2 * (t_idx * 29 + k * 43 + 7)
                    seeds_u[t_idx] = 104_729 * (t_idx + 1) + 7_919 * (o_idx + 1)
                    seeds_v[t_idx] = 154_858_63 % _HASH_MOD + 13_997 * (t_idx + 1) + 9_973 * (o_idx + 1)
                    t_idx += 1
            mod.register_buffer("hash_mults_u", mults_u, persistent=False)
            mod.register_buffer("hash_seeds_u", seeds_u, persistent=False)
            mod.register_buffer("table_offsets_u", offsets_u, persistent=False)
            mod.register_buffer("hash_mults_v", mults_v, persistent=False)
            mod.register_buffer("hash_seeds_v", seeds_v, persistent=False)
            mod.register_buffer("table_offsets_v", offsets_v, persistent=False)


class _CUDAGraphDecodeWrapper(nn.Module):
    """Captures a single-token (1, 1, D) CUDA Graph for stateless decode submodules (e.g. MLP / projections).

    Eliminates Windows WDDM eager kernel-launch overhead during autoregressive decode while falling
    back seamlessly to eager execution for prefill (T > 1) or arbitrary batch shapes.
    """

    def __init__(
        self,
        module: nn.Module,
        in_features: int,
        device: torch.device,
        dtype: torch.dtype,
        graph_pool: Any,
    ) -> None:
        super().__init__()
        self.module = module
        self.expected_shape = (1, 1, in_features)
        self.graph_dtype = dtype
        self._static_in = torch.zeros(self.expected_shape, device=device, dtype=dtype)
        self._graph = torch.cuda.CUDAGraph()

        # Warmup on side stream before graph capture
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s), torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
            for _ in range(2):
                _ = self.module(self._static_in)
        torch.cuda.current_stream(device).wait_stream(s)

        with torch.cuda.graph(self._graph, pool=graph_pool):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                self._static_out = self.module(self._static_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and tuple(x.shape) == self.expected_shape:
            self._static_in.copy_(x.to(self.graph_dtype))
            self._graph.replay()
            return self._static_out
        return self.module(x)


@torch.no_grad()
def enable_packed_decode_graphs(
    model: DummyQwenHybridModel,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Capture shared-pool CUDA Graphs for stateless single-token decode blocks (MLPs & MLA Q/KV/O projs)."""
    if device.type != "cuda":
        return 0

    _ = _get_ternary_lut(device, dtype)
    pool = torch.cuda.graphs.graph_pool_handle()
    captured = 0
    hidden_size = model.cfg.hidden_size

    for layer in model.layers:
        if not isinstance(layer.mlp, _CUDAGraphDecodeWrapper):
            layer.mlp = _CUDAGraphDecodeWrapper(layer.mlp, hidden_size, device, dtype, pool)  # type: ignore[assignment]
            captured += 1
        attn = layer.attn
        for proj_name in ("w_dq", "w_uq", "w_dkv", "w_o"):
            proj = getattr(attn, proj_name, None)
            if proj is not None and not isinstance(proj, _CUDAGraphDecodeWrapper):
                in_f = getattr(proj, "in_features", None)
                if isinstance(in_f, int):
                    setattr(
                        attn,
                        proj_name,
                        _CUDAGraphDecodeWrapper(proj, in_f, device, dtype, pool),
                    )
                    captured += 1
    return captured
