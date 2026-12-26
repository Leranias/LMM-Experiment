"""Fast & Torch-Compiled Hybrid 8-Bit NorMuon-QAT Optimizer for Sub-1-Bit Models.

Promoted from `exp/knowledge-density-lab` (verified Round-1 `b2_normuon_int8_sr` 1.755x TVM,
Round-2 `r2_super_vnext` 2.084x TVM, and Round-3 `r3_prod_core` 2.084x TVM / 1.56x Windows
eager wall-clock efficiency at 5.42–5.67 B/param static memory — leaner than 8-bit AdamW):

- Applies 5-step quintic Newton-Schulz orthogonalized momentum (``a=3.4445, b=-4.7750, c=2.0315``)
  with Moonlight RMS-matched scaling (``0.2 * sqrt(max(m, n))``), block-wise int8+SR momentum
  (``block_size=256``), long-axis neuron-wise NorMuon second-moment adaptation (preserving exact
  Frobenius norm on rectangular LowRankBitLinear factors), decoupled weight decay, and exact
  IEEE-754 BF16 Stochastic Rounding strictly to 2D ``LowRankBitLinear`` and ``BitLinear`` weights.
- Delegates all remaining trainable parameters (embeddings, tied ``lm_head``, ``embed_in_proj``/
  ``embed_out_proj``, ``EngramTable``, ``mla.w_kr``, ``RMSNorm``, biases, optional training-only
  auxiliary heads) directly to ``BF16MasterAdamW``.
- Memory-lean streaming sub-bucket execution (zero persistent staging buffers during fwd/bwd;
  <= 32M-element bounded transient sub-buckets -> < 0.7 GiB peak during step() even on 1B+ models
  running alongside 60+ GiB regional CUDAGraphs!) with mult-16 Tensor-Core zero-padding, fused
  ``torch.baddbmm`` NS5 epilogues, and symbolic ``torch.compile(fullgraph=True, dynamic=True)``
  (1 graph per phase -> immune to Dynamo ``recompile_limit=8`` regardless of bucket count).
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn

from src.model.bitlinear import BitLinear
from src.model.sub1bit import LowRankBitLinear
from src.training.low_precision_optim import (
    BF16MasterAdamW,
    estimate_static_bytes_per_param,
    stochastic_round_fp32_to_bf16,
)

# Canonical Keller Jordan / Moonlight 5-step quintic Newton-Schulz coefficients
NS_COEFF_A: float = 3.4445
NS_COEFF_B: float = -4.7750
NS_COEFF_C: float = 2.0315

ALLOWED_MUON_MOMENTUM_DTYPES: frozenset[str] = frozenset({"fp32", "bf16", "int8"})

# Cap each streaming NS5 sub-bucket to <= 32M elements (~128 MiB FP32) so 1B+ models never spike VRAM
_DEFAULT_MAX_BUCKET_ELEMS: int = 33_554_432


def muon_rms_scale(rows: int, cols: int, rms_target: float = 0.2) -> float:
    """Return Moonlight RMS-matched scale ``0.2 * sqrt(max(m, n))``."""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"rows and cols must be positive, got ({rows}, {cols}).")
    return float(rms_target) * math.sqrt(float(max(rows, cols)))


@torch.no_grad()
def newton_schulz_5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    ns_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization for 2D or shape-batched 3D matrices."""
    if grad.ndim not in (2, 3):
        raise ValueError(
            f"newton_schulz_5 expects a 2D or 3D tensor, got shape {tuple(grad.shape)}."
        )
    if steps < 1:
        raise ValueError(f"newton_schulz_5 steps must be >= 1, got {steps}.")

    squeeze_batch = grad.ndim == 2
    x = grad.detach().float()
    if squeeze_batch:
        x = x.unsqueeze(0)

    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.transpose(-2, -1)

    frob_norm = x.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = x / (frob_norm + eps)

    work_dtype = (
        ns_dtype
        if ns_dtype is not None
        else (torch.bfloat16 if grad.is_cuda else torch.float32)
    )
    x = x.to(dtype=work_dtype).contiguous()

    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=NS_COEFF_B, alpha=NS_COEFF_C)
        x = torch.baddbmm(x, b_mat, x, beta=NS_COEFF_A, alpha=1.0)

    if tall:
        x = x.transpose(-2, -1)
    out = x.float()
    return out.squeeze(0) if squeeze_batch else out


@torch.no_grad()
def quantize_momentum_int8_batched(
    m_fp32: torch.Tensor,
    *,
    block_size: int = 256,
    stochastic_rounding: bool = True,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric block-wise int8 quantization [-127, 127] with FP32 scales for ``(K, m, n)``."""
    if m_fp32.ndim < 2:
        raise ValueError(f"Expected batched tensor (K, ...), got shape {tuple(m_fp32.shape)}.")
    k = m_fp32.shape[0]
    flat = m_fp32.reshape(k, -1).float()
    numel = flat.shape[1]
    padded_n = ((numel + block_size - 1) // block_size) * block_size
    num_blocks = padded_n // block_size

    if padded_n != numel:
        buf = torch.zeros((k, padded_n), device=flat.device, dtype=torch.float32)
        buf[:, :numel].copy_(flat)
    else:
        buf = flat

    blk = buf.view(k, num_blocks, block_size)
    scale = blk.abs().amax(dim=-1).clamp_(min=1e-12).div_(127.0)
    scaled = blk / scale.unsqueeze(-1)
    if stochastic_rounding:
        noise = torch.rand(
            scaled.shape, device=scaled.device, dtype=torch.float32, generator=generator
        )
        q_f = torch.floor(scaled + noise)
    else:
        q_f = torch.round(scaled)
    q_int8 = q_f.clamp_(-127.0, 127.0).to(torch.int8).view(k, padded_n)
    return q_int8, scale


@torch.no_grad()
def dequantize_momentum_int8_batched(
    q_int8: torch.Tensor,
    scale: torch.Tensor,
    *,
    matrix_shape: tuple[int, int],
    block_size: int = 256,
) -> torch.Tensor:
    """Dequantize batched ``(K, padded_n)`` int8 momentum + ``(K, num_blocks)`` FP32 scale."""
    k = q_int8.shape[0]
    rows, cols = matrix_shape
    numel = rows * cols
    num_blocks = scale.shape[1]
    m_padded = (q_int8.view(k, num_blocks, block_size).float() * scale.unsqueeze(-1)).view(k, -1)
    return m_padded[:, :numel].view(k, rows, cols)


def partition_muon_parameters(
    model: nn.Module,
    *,
    extra_adamw_params: list[nn.Parameter] | None = None,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Strictly partition parameters into Muon (2D LowRankBitLinear/BitLinear) vs AdamW (all else)."""
    muon_params: list[nn.Parameter] = []
    muon_ids: set[int] = set()

    for mod in model.modules():
        if isinstance(mod, LowRankBitLinear):
            for w in (mod.weight_a, mod.weight_b):
                if w.requires_grad and w.ndim == 2 and id(w) not in muon_ids:
                    muon_ids.add(id(w))
                    muon_params.append(w)
        elif isinstance(mod, BitLinear):
            w = mod.weight
            if w.requires_grad and w.ndim == 2 and id(w) not in muon_ids:
                muon_ids.add(id(w))
                muon_params.append(w)

    adamw_params: list[nn.Parameter] = []
    adamw_ids: set[int] = set()
    total_trainable = 0
    for p in model.parameters():
        if not p.requires_grad:
            continue
        total_trainable += 1
        pid = id(p)
        if pid not in muon_ids and pid not in adamw_ids:
            adamw_ids.add(pid)
            adamw_params.append(p)

    if extra_adamw_params:
        for p in extra_adamw_params:
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in muon_ids:
                raise AssertionError("Extra AdamW parameter collides with Muon parameter set.")
            if pid not in adamw_ids:
                adamw_ids.add(pid)
                adamw_params.append(p)
                total_trainable += 1

    if not muon_ids.isdisjoint(adamw_ids):
        raise AssertionError("Muon/AdamW parameter partition overlap detected.")
    if len(muon_params) + len(adamw_params) != total_trainable:
        raise AssertionError(
            f"Muon/AdamW partition count mismatch: {len(muon_params)} + {len(adamw_params)} != {total_trainable}."
        )
    return muon_params, adamw_params


def estimate_hybrid_muon_bytes_per_param(
    model: nn.Module,
    *,
    momentum_dtype: Literal["fp32", "bf16", "int8"] = "int8",
    normuon: bool = True,
    adamw_state_dtype: str = "int8",
    block_size: int = 256,
    extra_adamw_params: list[nn.Parameter] | None = None,
) -> dict[str, float]:
    """Compute exact static training Bytes/Parameter for Muon subset, AdamW subset, and full model."""
    muon_params, adamw_params = partition_muon_parameters(
        model, extra_adamw_params=extra_adamw_params
    )

    muon_elems = sum(p.numel() for p in muon_params)
    adamw_elems = sum(p.numel() for p in adamw_params)
    total_elems = muon_elems + adamw_elems

    muon_total_bytes = 0.0
    for p in muon_params:
        n = p.numel()
        w_and_g = 4.0 * n
        if momentum_dtype == "fp32":
            m_bytes = 4.0 * n
        elif momentum_dtype == "bf16":
            m_bytes = 2.0 * n
        elif momentum_dtype == "int8":
            padded_n = ((n + block_size - 1) // block_size) * block_size
            num_blocks = padded_n // block_size
            m_bytes = float(padded_n) + 4.0 * float(num_blocks)
        else:
            raise ValueError(f"Unsupported momentum_dtype '{momentum_dtype}'.")
        v_bytes = 4.0 * float(max(p.shape[0], p.shape[1])) if normuon else 0.0
        muon_total_bytes += w_and_g + m_bytes + v_bytes

    adamw_bpp = estimate_static_bytes_per_param(
        master_dtype="bf16",
        optimizer="adamw_fused",
        optimizer_state_dtype=adamw_state_dtype,
        optimizer_state_block_size=block_size,
    )
    adamw_total_bytes = adamw_bpp * float(adamw_elems)

    muon_bpp = muon_total_bytes / float(max(1, muon_elems)) if muon_elems > 0 else 0.0
    overall_bpp = (
        (muon_total_bytes + adamw_total_bytes) / float(max(1, total_elems))
        if total_elems > 0
        else 0.0
    )
    return {
        "muon_params": float(muon_elems),
        "adamw_params": float(adamw_elems),
        "muon_bytes_per_param": float(muon_bpp),
        "adamw_bytes_per_param": float(adamw_bpp),
        "overall_bytes_per_param": float(overall_bpp),
        "muon_static_mb": float(muon_total_bytes / (1024.0 * 1024.0)),
        "total_static_mb": float((muon_total_bytes + adamw_total_bytes) / (1024.0 * 1024.0)),
    }


def _triton_is_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def _align_dim(dim: int, align: int = 16) -> int:
    if align <= 1:
        return int(dim)
    return ((int(dim) + align - 1) // align) * align


def _ns5_bucket_flops(r: int, c: int, k: int, steps: int = 5) -> int:
    return int(steps) * int(k) * (4 * int(r) * int(r) * int(c) + 2 * int(r) * int(r) * int(r))


# NOTE: Intentionally NOT decorated with `@torch.no_grad()`!
# Decorating multiple torch.compile targets with `@torch.no_grad()` routes ALL of them through
# the shared `torch.utils._contextlib.decorate_context` code object, causing TorchDynamo to hit
# `config.recompile_limit (8)` when compiling several functions/shapes. All callers already run
# strictly inside `@torch.no_grad() def step()`.


def _fast_int8_momentum_nesterov_kernel(
    g_flat_bf16: torch.Tensor,
    q_flat: torch.Tensor,
    sc_flat: torch.Tensor,
    *,
    block_size: int,
    mu: float,
    nesterov: bool,
    use_state_sr: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-functional, Dynamo-fullgraph-safe flat int8+SR momentum + Nesterov kernel."""
    n_blk = sc_flat.shape[0]
    g_fp = g_flat_bf16.float()
    m_fp = (q_flat.view(n_blk, block_size).float() * sc_flat.unsqueeze(1)).view(-1)
    m_fp = m_fp * mu + g_fp * (1.0 - mu)

    m_blk = m_fp.view(n_blk, block_size)
    new_sc = m_blk.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    scaled = m_blk / new_sc.unsqueeze(1)
    if use_state_sr:
        q_f = torch.floor(scaled + torch.rand_like(scaled))
    else:
        q_f = torch.round(scaled)
    new_q = q_f.clamp(-127.0, 127.0).to(torch.int8).view(-1)

    u_fp = g_fp * (1.0 - mu) + m_fp * mu if nesterov else m_fp
    return u_fp, new_q, new_sc


def _fast_float_momentum_nesterov_kernel(
    g_flat_bf16: torch.Tensor,
    m_flat: torch.Tensor,
    *,
    mu: float,
    nesterov: bool,
    momentum_is_bf16: bool,
    use_state_sr: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-functional, Dynamo-fullgraph-safe flat FP32/BF16 momentum + Nesterov kernel."""
    g_fp = g_flat_bf16.float()
    m_fp = m_flat.float() * mu + g_fp * (1.0 - mu)
    if momentum_is_bf16:
        if use_state_sr:
            bits = m_fp.contiguous().view(torch.int32)
            rand_16 = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32)
            m_new = ((bits + rand_16) & -65536).view(torch.float32).to(torch.bfloat16)
        else:
            m_new = m_fp.to(torch.bfloat16)
    else:
        m_new = m_fp
    u_fp = g_fp * (1.0 - mu) + m_fp * mu if nesterov else m_fp
    return u_fp, m_new


def _fast_ns5_normuon_bucket_kernel(
    x_fp32: torch.Tensor,
    v_buf: torch.Tensor,
    inv_r_vec: torch.Tensor,
    rms_scale_vec: torch.Tensor,
    inv_bc2_t: torch.Tensor,
    *,
    ns_steps: int,
    ns_eps: float,
    use_bf16_ns: bool,
    normuon: bool,
    beta2: float,
    normuon_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-functional, Dynamo-fullgraph-safe TensorCore-aligned baddbmm NS5 + NorMuon kernel."""
    frob = x_fp32.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = x_fp32 / (frob + ns_eps)
    if use_bf16_ns:
        x = x.to(torch.bfloat16)

    for _ in range(ns_steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=NS_COEFF_B, alpha=NS_COEFF_C)
        x = torch.baddbmm(x, b_mat, x, beta=NS_COEFF_A, alpha=1.0)

    ortho = x.float()
    if normuon:
        s = ortho.square().sum(dim=-2, keepdim=True) * inv_r_vec
        v_new = v_buf * beta2 + s * (1.0 - beta2)
        v_hat = v_new * inv_bc2_t
        orig_norm = ortho.flatten(1).norm(dim=1).view(-1, 1, 1)
        scaled_o = ortho / (v_hat.sqrt() + normuon_eps)
        new_norm = scaled_o.flatten(1).norm(dim=1).view(-1, 1, 1)
        ortho = scaled_o * (orig_norm / new_norm.clamp(min=1e-12))
    else:
        v_new = v_buf

    return ortho * rms_scale_vec, v_new


def _fast_wd_sr_update_kernel(
    w_flat_bf16: torch.Tensor,
    delta_flat_fp32: torch.Tensor,
    decay_t: torch.Tensor,
    lr_t: torch.Tensor,
    *,
    apply_wd: bool,
    use_sr: bool,
) -> torch.Tensor:
    """Pure-functional, Dynamo-fullgraph-safe decoupled WD + step + exact IEEE-754 BF16 SR kernel."""
    w_fp = w_flat_bf16.float()
    if apply_wd:
        w_fp = w_fp * decay_t
    w_fp = w_fp - delta_flat_fp32 * lr_t
    if use_sr:
        bits = w_fp.contiguous().view(torch.int32)
        rand_16 = torch.randint(0, 65536, bits.shape, device=bits.device, dtype=torch.int32)
        return ((bits + rand_16) & -65536).view(torch.float32).to(torch.bfloat16)
    return w_fp.to(torch.bfloat16)


@dataclass
class _FastSubBucket:
    """Memory-lean streaming sub-bucket (`K * R * C <= max_bucket_elems`).

    Stores ONLY real optimizer states permanently (zero persistent staging tensors!).
    All staging buffers (`w_bf16`, `g_bf16`, `x_fp32`, `u_fp32`) are transiently allocated
    per sub-bucket inside ``step()`` and freed immediately after writeback (~128 MiB peak).
    """

    padded_r: int
    padded_c: int
    k_batch: int
    sub_padded_elems: int
    q_off: int
    sc_off: int
    n_blocks: int
    params: list[torch.Tensor]
    v_buf: torch.Tensor
    inv_r_vec: torch.Tensor
    rms_scale_vec: torch.Tensor
    # (local_off, numel, rows, cols, true_r, true_c, transposed)
    member_specs: list[tuple[int, int, int, int, int, int, bool]]


@dataclass
class _FastMuonPlan:
    """Zero-staging-VRAM plan storing ONLY true optimizer state buffers & sub-bucket topology."""

    device: torch.device
    param_ids: tuple[int, ...]
    num_params: int
    num_exact_shapes: int
    tc_align: int
    total_padded_elems: int
    max_bucket_elems: int
    # Pre-allocated tiny 0-D scalar tensors (0 bytes VRAM overhead)
    scalar_inv_bc2: torch.Tensor
    scalar_decay: torch.Tensor
    scalar_lr: torch.Tensor
    # ONLY true persistent optimizer states (zero-copy backing self.state[p])
    q_flat: torch.Tensor | None
    sc_flat: torch.Tensor | None
    m_flat: torch.Tensor | None
    sub_buckets: list[_FastSubBucket]

    def summary(self) -> dict[str, Any]:
        return {
            "num_params": self.num_params,
            "num_exact_shapes": self.num_exact_shapes,
            "num_super_buckets": len(self.sub_buckets),
            "bucket_shapes": [
                (sb.k_batch, sb.padded_r, sb.padded_c) for sb in self.sub_buckets
            ],
            "total_padded_elems": self.total_padded_elems,
            "tc_align": self.tc_align,
            "max_bucket_elems": self.max_bucket_elems,
        }


def _plan_super_bucket_groups(
    params: list[torch.Tensor],
    *,
    align_tc: int = 16,
    ns_steps: int = 5,
    max_flop_overhead: float = 1.35,
    max_elem_overhead: float = 1.50,
    max_bucket_elems: int = _DEFAULT_MAX_BUCKET_ELEMS,
) -> list[tuple[int, int, list[int]]]:
    """Group 2D parameter indices into FLOP-aware, VRAM-bounded Tensor-Core ``(R, C)`` sub-buckets."""
    by_canon: dict[tuple[int, int], list[int]] = {}
    for idx, p in enumerate(params):
        m, n = int(p.shape[0]), int(p.shape[1])
        csh = (min(m, n), max(m, n))
        by_canon.setdefault(csh, []).append(idx)

    ordered = sorted(by_canon.items(), key=lambda kv: (-kv[0][0], -kv[0][1]))
    buckets: list[list[Any]] = []
    for (r, c), idxs in ordered:
        k = len(idxs)
        rf = _ns5_bucket_flops(r, c, k, steps=ns_steps)
        re = r * c * k
        r_al = _align_dim(r, align_tc)
        c_al = _align_dim(c, align_tc)

        best_b = -1
        best_extra = float("inf")
        for b_idx, b in enumerate(buckets):
            new_r = max(b[0], r_al)
            new_c = max(b[1], c_al)
            new_k = len(b[2]) + k
            new_raw_f = b[3] + rf
            new_raw_e = b[4] + re
            pad_f = _ns5_bucket_flops(new_r, new_c, new_k, steps=ns_steps)
            pad_e = new_r * new_c * new_k

            tiny_ok = (
                pad_f < 6_000_000_000
                and (pad_f / float(max(new_raw_f, 1)) <= 2.5)
                and (pad_e / float(max(new_raw_e, 1)) <= 2.2)
            )
            tight_ok = (
                (pad_f / float(max(new_raw_f, 1)) <= max_flop_overhead)
                and (pad_e / float(max(new_raw_e, 1)) <= max_elem_overhead)
            )
            if tiny_ok or tight_ok:
                extra = float(pad_f - new_raw_f)
                if extra < best_extra:
                    best_extra = extra
                    best_b = b_idx

        if best_b >= 0:
            b = buckets[best_b]
            b[0] = max(b[0], r_al)
            b[1] = max(b[1], c_al)
            b[2].extend(idxs)
            b[3] += rf
            b[4] += re
        else:
            buckets.append([r_al, c_al, list(idxs), rf, re])

    # Split any oversized super-bucket into bounded sub-buckets (<= max_bucket_elems each)
    bounded: list[tuple[int, int, list[int]]] = []
    for b in buckets:
        pad_r, pad_c, idxs = int(b[0]), int(b[1]), list(b[2])
        elems_per_mat = max(1, pad_r * pad_c)
        max_k = max(1, int(max_bucket_elems) // elems_per_mat)
        for start in range(0, len(idxs), max_k):
            bounded.append((pad_r, pad_c, idxs[start : start + max_k]))
    return bounded


class NorMuonInt8SR(torch.optim.Optimizer):
    """Hybrid 8-Bit NorMuon-QAT + BF16MasterAdamW optimizer with exact IEEE-754 BF16 SR.

    Compatible with ``LambdaLR``, ``zero_grad(set_to_none=...)``, CUDAGraph regional compile,
    FP8/INT8 ternary weight caching, and dtype-preserving checkpoint save/load.
    """

    def __init__(
        self,
        muon_params: list[nn.Parameter],
        adamw_params: list[nn.Parameter],
        *,
        lr: float = 8e-4,
        weight_decay: float = 0.05,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        muon_momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_eps: float = 1e-7,
        ns_dtype: Literal["auto", "bf16", "fp32"] = "auto",
        rms_scale: float = 0.2,
        stochastic_rounding: bool = True,
        momentum_dtype: Literal["fp32", "bf16", "int8"] = "int8",
        momentum_block_size: int = 256,
        momentum_stochastic_rounding: bool = True,
        normuon: bool = True,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-7,
        adamw_state_dtype: Literal["fp32", "bf16", "int8", "int4"] = "int8",
        adamw_state_block_size: int = 256,
        adamw_state_stochastic_rounding: bool = True,
        adamw_compile_step: bool = False,
        fast_muon_step: bool = True,
        compile_muon_step: bool = True,
        compile_backend: Any | None = None,
        max_bucket_elems: int = _DEFAULT_MAX_BUCKET_ELEMS,
        sr_seed: int | None = None,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay}")
        if not (0.0 <= muon_momentum < 1.0):
            raise ValueError(f"Invalid muon_momentum: {muon_momentum}")
        if ns_steps < 1:
            raise ValueError(f"Invalid ns_steps: {ns_steps}")
        if ns_dtype not in ("auto", "bf16", "fp32"):
            raise ValueError(f"Invalid ns_dtype='{ns_dtype}'.")
        if momentum_dtype not in ALLOWED_MUON_MOMENTUM_DTYPES:
            raise ValueError(
                f"Invalid momentum_dtype='{momentum_dtype}'. Allowed: {sorted(ALLOWED_MUON_MOMENTUM_DTYPES)}"
            )
        if momentum_block_size < 16 or (momentum_block_size & (momentum_block_size - 1)) != 0:
            raise ValueError(
                f"momentum_block_size ({momentum_block_size}) must be a power of 2 >= 16."
            )
        if normuon and not (0.0 <= normuon_beta2 < 1.0):
            raise ValueError(f"Invalid normuon_beta2: {normuon_beta2}")

        for p in muon_params:
            if p.ndim != 2:
                raise ValueError(f"Muon parameter must be 2D, got shape {tuple(p.shape)}.")

        self.stochastic_rounding = bool(stochastic_rounding)
        self.muon_momentum = float(muon_momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.ns_eps = float(ns_eps)
        self.ns_dtype_mode = ns_dtype
        self.rms_scale = float(rms_scale)
        self.momentum_dtype = momentum_dtype
        self.momentum_block_size = int(momentum_block_size)
        self.momentum_stochastic_rounding = bool(momentum_stochastic_rounding)
        self.normuon = bool(normuon)
        self.normuon_beta2 = float(normuon_beta2)
        self.normuon_eps = float(normuon_eps)
        self.max_bucket_elems = max(16_384, int(max_bucket_elems))
        self._sr_seed = sr_seed
        self._generators: dict[torch.device, torch.Generator] = {}

        self.compile_muon_step_requested = bool(compile_muon_step)
        self.fast_muon_step = bool(fast_muon_step or compile_muon_step)
        self.compile_muon_step_active: bool = False
        self.compile_muon_step_backend: str | None = (
            str(compile_backend) if compile_backend is not None else None
        )
        self.compile_muon_step_fallback_reason: str | None = None
        self._fast_plan: _FastMuonPlan | None = None
        self._compiled_int8_mom_fn: Any | None = None
        self._compiled_float_mom_fn: Any | None = None
        self._compiled_ns5_fn: Any | None = None
        self._compiled_wd_sr_fn: Any | None = None

        if self.compile_muon_step_requested:
            if self._sr_seed is not None:
                self.compile_muon_step_fallback_reason = "deterministic_sr_seed_generator"
            elif compile_backend is not None or _triton_is_available():
                # dynamic=True + undecorated pure kernels -> strictly 1 compiled graph per kernel
                # regardless of how many sub-bucket shapes exist (zero recompile_limit=8 risk!).
                ckwargs: dict[str, Any] = {"fullgraph": True, "dynamic": True}
                if compile_backend is not None:
                    ckwargs["backend"] = compile_backend
                try:
                    self._compiled_int8_mom_fn = torch.compile(
                        _fast_int8_momentum_nesterov_kernel, **ckwargs
                    )
                    self._compiled_float_mom_fn = torch.compile(
                        _fast_float_momentum_nesterov_kernel, **ckwargs
                    )
                    self._compiled_ns5_fn = torch.compile(
                        _fast_ns5_normuon_bucket_kernel, **ckwargs
                    )
                    self._compiled_wd_sr_fn = torch.compile(
                        _fast_wd_sr_update_kernel, **ckwargs
                    )
                    self.compile_muon_step_active = True
                    if self.compile_muon_step_backend is None:
                        self.compile_muon_step_backend = "inductor"
                except Exception as exc:
                    self.compile_muon_step_active = False
                    self.compile_muon_step_fallback_reason = f"{type(exc).__name__}: {exc}"
            else:
                self.compile_muon_step_fallback_reason = "triton_unavailable"

        param_groups: list[dict[str, Any]] = []
        if muon_params:
            param_groups.append(
                {
                    "params": list(muon_params),
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                    "use_muon": True,
                }
            )
        if adamw_params:
            param_groups.append(
                {
                    "params": list(adamw_params),
                    "lr": float(lr),
                    "betas": betas,
                    "eps": float(eps),
                    "weight_decay": float(weight_decay),
                    "use_muon": False,
                }
            )
        if not param_groups:
            raise ValueError("NorMuonInt8SR received zero trainable parameters.")

        defaults = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "betas": betas,
            "eps": float(eps),
            "use_muon": False,
        }
        super().__init__(param_groups, defaults)

        if adamw_params:
            self._adamw: BF16MasterAdamW | None = BF16MasterAdamW(
                list(adamw_params),
                lr=float(lr),
                betas=betas,
                eps=float(eps),
                weight_decay=float(weight_decay),
                stochastic_rounding=self.stochastic_rounding,
                state_dtype=adamw_state_dtype,
                state_block_size=adamw_state_block_size,
                state_stochastic_rounding=adamw_state_stochastic_rounding,
                sr_seed=sr_seed,
                compile_step=adamw_compile_step,
            )
        else:
            self._adamw = None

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

    def state_dict(self) -> dict[str, Any]:
        sd = super().state_dict()
        sd["optimizer_class"] = "NorMuonInt8SR"
        sd["adamw_state_dict"] = self._adamw.state_dict() if self._adamw is not None else None
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore Muon & delegated BF16MasterAdamW state preserving exact state dtypes."""
        if "adamw_state_dict" not in state_dict:
            raise ValueError(
                "Incompatible optimizer_state_dict for NorMuonInt8SR (missing 'adamw_state_dict'). "
                "If intentionally switching from AdamW mid-run, set checkpoint.allow_optimizer_switch=true."
            )
        sd_copy = dict(state_dict)
        sd_copy.pop("optimizer_class", None)
        adamw_sd = sd_copy.pop("adamw_state_dict", None)

        orig_states: dict[Any, dict[str, Any]] = {}
        for k, v in sd_copy.get("state", {}).items():
            if isinstance(v, dict):
                orig_states[k] = {
                    sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }

        super().load_state_dict(sd_copy)

        expected_dtypes: dict[str, torch.dtype] = {
            "exp_avg": torch.float32 if self.momentum_dtype == "fp32" else torch.bfloat16,
            "exp_avg_q": torch.int8,
            "exp_avg_scale": torch.float32,
            "normuon_v": torch.float32,
        }
        saved_groups = sd_copy.get("param_groups", [])
        for group, saved_group in zip(self.param_groups, saved_groups):
            if not group.get("use_muon", False):
                continue
            for p, p_id in zip(group["params"], saved_group["params"]):
                if p_id not in orig_states or p not in self.state:
                    continue
                for sk, sv in orig_states[p_id].items():
                    if not isinstance(sv, torch.Tensor):
                        continue
                    target_dt = expected_dtypes.get(sk, sv.dtype)
                    self.state[p][sk] = sv.to(device=p.device, dtype=target_dt).contiguous()

        if self._adamw is not None and adamw_sd is not None:
            self._adamw.load_state_dict(adamw_sd)
        self._fast_plan = None

    def fast_plan_summary(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "fast_muon_step": self.fast_muon_step,
            "compile_muon_step_requested": self.compile_muon_step_requested,
            "compile_muon_step_active": self.compile_muon_step_active,
            "compile_muon_step_backend": self.compile_muon_step_backend,
            "compile_muon_step_fallback_reason": self.compile_muon_step_fallback_reason,
        }
        if self._fast_plan is not None:
            base.update(self._fast_plan.summary())
        return base

    @staticmethod
    def _normuon_v_shape(rows: int, cols: int) -> tuple[int, int]:
        return (rows, 1) if rows >= cols else (1, cols)

    def _init_muon_state(self, p: torch.Tensor) -> dict[str, Any]:
        state = self.state[p]
        if len(state) > 0:
            return state
        rows, cols = int(p.shape[0]), int(p.shape[1])
        state["step"] = 0
        if self.momentum_dtype == "int8":
            bs = self.momentum_block_size
            numel = rows * cols
            padded_n = ((numel + bs - 1) // bs) * bs
            num_blocks = padded_n // bs
            state["exp_avg_q"] = torch.zeros(padded_n, device=p.device, dtype=torch.int8)
            state["exp_avg_scale"] = torch.zeros(num_blocks, device=p.device, dtype=torch.float32)
        elif self.momentum_dtype == "bf16":
            state["exp_avg"] = torch.zeros((rows, cols), device=p.device, dtype=torch.bfloat16)
        else:
            state["exp_avg"] = torch.zeros((rows, cols), device=p.device, dtype=torch.float32)

        if self.normuon:
            state["normuon_v"] = torch.zeros(
                self._normuon_v_shape(rows, cols), device=p.device, dtype=torch.float32
            )
        return state

    def _build_fast_plan(self, params: list[torch.Tensor]) -> _FastMuonPlan:
        """Build zero-staging-VRAM sub-bucket plan with contiguous per-bucket state slices."""
        device = params[0].device
        bs = self.momentum_block_size
        tc_align = 16
        exact_shapes = {(int(p.shape[0]), int(p.shape[1])) for p in params}

        bucket_groups = _plan_super_bucket_groups(
            params,
            align_tc=tc_align,
            ns_steps=self.ns_steps,
            max_bucket_elems=self.max_bucket_elems,
        )

        # Compute exact total padded elements ordered contiguously by sub-bucket
        total_padded = 0
        per_bucket_layouts: list[tuple[int, int, list[int], int, int, list[tuple[int, int, int, int, int, int, bool]]]] = []
        for pad_r, pad_c, member_idxs in bucket_groups:
            q_off = total_padded
            local_off = 0
            specs: list[tuple[int, int, int, int, int, int, bool]] = []
            for p_idx in member_idxs:
                p = params[p_idx]
                rows, cols = int(p.shape[0]), int(p.shape[1])
                numel = rows * cols
                padded_n = ((numel + bs - 1) // bs) * bs if self.momentum_dtype == "int8" else numel
                transposed = rows >= cols
                true_r = cols if transposed else rows
                true_c = rows if transposed else cols
                specs.append((local_off, numel, rows, cols, true_r, true_c, transposed))
                local_off += padded_n
            total_padded += local_off
            per_bucket_layouts.append((pad_r, pad_c, member_idxs, q_off, local_off, specs))

        scalar_inv_bc2 = torch.ones((), device=device, dtype=torch.float32)
        scalar_decay = torch.ones((), device=device, dtype=torch.float32)
        scalar_lr = torch.zeros((), device=device, dtype=torch.float32)

        # Allocate ONLY real optimizer states (0 B permanent staging buffers!)
        q_flat: torch.Tensor | None = None
        sc_flat: torch.Tensor | None = None
        m_flat: torch.Tensor | None = None
        if self.momentum_dtype == "int8":
            q_flat = torch.zeros(total_padded, device=device, dtype=torch.int8)
            sc_flat = torch.zeros(total_padded // bs, device=device, dtype=torch.float32)
        elif self.momentum_dtype == "bf16":
            m_flat = torch.zeros(total_padded, device=device, dtype=torch.bfloat16)
        else:
            m_flat = torch.zeros(total_padded, device=device, dtype=torch.float32)

        sub_buckets: list[_FastSubBucket] = []
        for pad_r, pad_c, member_idxs, q_off, sub_padded_elems, specs in per_bucket_layouts:
            k_b = len(member_idxs)
            v_buf = (
                torch.zeros((k_b, 1, pad_c), device=device, dtype=torch.float32)
                if self.normuon
                else torch.zeros((1, 1, 1), device=device, dtype=torch.float32)
            )
            sb_params: list[torch.Tensor] = []
            inv_r_vals: list[float] = []
            rms_vals: list[float] = []

            for k_local, (p_idx, spec) in enumerate(zip(member_idxs, specs)):
                p = params[p_idx]
                sb_params.append(p)
                local_off, numel, rows, cols, true_r, true_c, _transposed = spec
                padded_n = ((numel + bs - 1) // bs) * bs if self.momentum_dtype == "int8" else numel
                abs_off = q_off + local_off

                st = self._init_muon_state(p)
                if self.momentum_dtype == "int8":
                    assert q_flat is not None and sc_flat is not None
                    b_off = abs_off // bs
                    n_blk = padded_n // bs
                    q_view = q_flat[abs_off : abs_off + padded_n]
                    sc_view = sc_flat[b_off : b_off + n_blk]
                    q_view.copy_(st["exp_avg_q"])
                    sc_view.copy_(st["exp_avg_scale"])
                    st["exp_avg_q"] = q_view
                    st["exp_avg_scale"] = sc_view
                else:
                    assert m_flat is not None
                    m_view = m_flat[abs_off : abs_off + numel].view(rows, cols)
                    m_view.copy_(st["exp_avg"])
                    st["exp_avg"] = m_view

                if self.normuon:
                    v_shape = self._normuon_v_shape(rows, cols)
                    v_view = v_buf[k_local, 0, :true_c].view(v_shape)
                    v_view.copy_(st["normuon_v"])
                    st["normuon_v"] = v_view

                inv_r_vals.append(1.0 / float(true_r))
                rms_vals.append(muon_rms_scale(rows, cols, rms_target=self.rms_scale))

            inv_r_vec = torch.tensor(inv_r_vals, device=device, dtype=torch.float32).view(k_b, 1, 1)
            rms_scale_vec = torch.tensor(rms_vals, device=device, dtype=torch.float32).view(
                k_b, 1, 1
            )
            sub_buckets.append(
                _FastSubBucket(
                    padded_r=pad_r,
                    padded_c=pad_c,
                    k_batch=k_b,
                    sub_padded_elems=sub_padded_elems,
                    q_off=q_off,
                    sc_off=q_off // bs if self.momentum_dtype == "int8" else 0,
                    n_blocks=sub_padded_elems // bs if self.momentum_dtype == "int8" else 0,
                    params=sb_params,
                    v_buf=v_buf,
                    inv_r_vec=inv_r_vec,
                    rms_scale_vec=rms_scale_vec,
                    member_specs=specs,
                )
            )

        return _FastMuonPlan(
            device=device,
            param_ids=tuple(id(p) for p in params),
            num_params=len(params),
            num_exact_shapes=len(exact_shapes),
            tc_align=tc_align,
            total_padded_elems=total_padded,
            max_bucket_elems=self.max_bucket_elems,
            scalar_inv_bc2=scalar_inv_bc2,
            scalar_decay=scalar_decay,
            scalar_lr=scalar_lr,
            q_flat=q_flat,
            sc_flat=sc_flat,
            m_flat=m_flat,
            sub_buckets=sub_buckets,
        )

    def _try_step_muon_group_fast(self, group: dict[str, Any]) -> bool:
        if not self.fast_muon_step:
            return False
        params: list[torch.Tensor] = group["params"]
        if not params:
            return True

        first_dev = params[0].device
        step_val_ref: int | None = None
        for p in params:
            if p.grad is None:
                return False
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"NorMuonInt8SR requires torch.bfloat16 parameters, got {p.dtype}. "
                    "Refusing silent dtype conversion per AGENTS.md."
                )
            if p.grad.is_sparse:
                raise RuntimeError("NorMuonInt8SR does not support sparse gradients.")
            if p.ndim != 2:
                raise ValueError(f"Muon parameter must be 2D, got shape {tuple(p.shape)}.")
            if p.device != first_dev:
                return False
            st = self._init_muon_state(p)
            cur_s = int(st["step"])
            if step_val_ref is None:
                step_val_ref = cur_s
            elif cur_s != step_val_ref:
                return False

        assert step_val_ref is not None
        step_val = step_val_ref + 1
        for p in params:
            self.state[p]["step"] = step_val

        cur_ids = tuple(id(p) for p in params)
        if (
            self._fast_plan is None
            or self._fast_plan.device != first_dev
            or self._fast_plan.param_ids != cur_ids
        ):
            self._fast_plan = self._build_fast_plan(params)
        plan = self._fast_plan

        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        decay_factor = 1.0 - lr * weight_decay
        apply_wd = weight_decay != 0.0
        mu = self.muon_momentum
        use_sr = self.stochastic_rounding
        bs = self.momentum_block_size
        ns_dtype = self._resolve_ns_dtype(first_dev)
        use_bf16_ns = ns_dtype == torch.bfloat16
        gen = (
            self._get_generator(first_dev)
            if (use_sr or self.momentum_stochastic_rounding)
            else None
        )
        use_compiled = self.compile_muon_step_active and gen is None

        bc2 = 1.0 - (self.normuon_beta2**step_val)
        inv_bc2_t = plan.scalar_inv_bc2.fill_(1.0 / bc2)
        decay_t = plan.scalar_decay.fill_(decay_factor)
        lr_t = plan.scalar_lr.fill_(lr)

        # Stream one bounded sub-bucket at a time (<= 32M elems = ~128 MiB FP32 transient peak!)
        for sb in plan.sub_buckets:
            n_sub = sb.sub_padded_elems
            g_buf = torch.zeros(n_sub, device=first_dev, dtype=torch.bfloat16)
            g_dsts = [
                g_buf[loc_off : loc_off + numel].view(rows, cols)
                for loc_off, numel, rows, cols, _, _, _ in sb.member_specs
            ]
            sb_grads = [
                p.grad.detach() if p.grad.dtype == torch.bfloat16 else p.grad.detach().to(torch.bfloat16)  # type: ignore[union-attr]
                for p in sb.params
            ]
            torch._foreach_copy_(g_dsts, sb_grads)
            del sb_grads, g_dsts

            # Phase 1: Sub-bucket momentum EMA + int8/bf16/fp32 state update + Nesterov
            def _run_phase1(compiled: bool) -> torch.Tensor:
                if self.momentum_dtype == "int8":
                    assert plan.q_flat is not None and plan.sc_flat is not None
                    q_slice = plan.q_flat[sb.q_off : sb.q_off + n_sub]
                    sc_slice = plan.sc_flat[sb.sc_off : sb.sc_off + sb.n_blocks]
                    if compiled and self._compiled_int8_mom_fn is not None:
                        u_fp, new_q, new_sc = self._compiled_int8_mom_fn(
                            g_buf,
                            q_slice,
                            sc_slice,
                            block_size=bs,
                            mu=mu,
                            nesterov=self.nesterov,
                            use_state_sr=self.momentum_stochastic_rounding,
                        )
                        q_slice.copy_(new_q)
                        sc_slice.copy_(new_sc)
                        return u_fp
                    if gen is None:
                        u_fp, new_q, new_sc = _fast_int8_momentum_nesterov_kernel(
                            g_buf,
                            q_slice,
                            sc_slice,
                            block_size=bs,
                            mu=mu,
                            nesterov=self.nesterov,
                            use_state_sr=self.momentum_stochastic_rounding,
                        )
                        q_slice.copy_(new_q)
                        sc_slice.copy_(new_sc)
                        return u_fp
                    n_blk = sc_slice.shape[0]
                    g_fp = g_buf.float()
                    m_fp = (q_slice.view(n_blk, bs).float() * sc_slice.unsqueeze(1)).view(-1)
                    m_fp.mul_(mu).add_(g_fp, alpha=1.0 - mu)
                    m_blk = m_fp.view(n_blk, bs)
                    new_sc = m_blk.abs().amax(dim=1).clamp_(min=1e-12).div_(127.0)
                    scaled = m_blk / new_sc.unsqueeze(1)
                    if self.momentum_stochastic_rounding:
                        noise = torch.rand(
                            scaled.shape, device=scaled.device, dtype=torch.float32, generator=gen
                        )
                        q_f = torch.floor(scaled + noise)
                    else:
                        q_f = torch.round(scaled)
                    q_slice.copy_(q_f.clamp_(-127.0, 127.0).to(torch.int8).view(-1))
                    sc_slice.copy_(new_sc)
                    return g_fp.mul(1.0 - mu).add_(m_fp, alpha=mu) if self.nesterov else m_fp

                assert plan.m_flat is not None
                m_slice = plan.m_flat[sb.q_off : sb.q_off + n_sub]
                is_bf16 = self.momentum_dtype == "bf16"
                if compiled and self._compiled_float_mom_fn is not None:
                    u_fp, m_new = self._compiled_float_mom_fn(
                        g_buf,
                        m_slice,
                        mu=mu,
                        nesterov=self.nesterov,
                        momentum_is_bf16=is_bf16,
                        use_state_sr=self.momentum_stochastic_rounding,
                    )
                    m_slice.copy_(m_new)
                    return u_fp
                if gen is None:
                    u_fp, m_new = _fast_float_momentum_nesterov_kernel(
                        g_buf,
                        m_slice,
                        mu=mu,
                        nesterov=self.nesterov,
                        momentum_is_bf16=is_bf16,
                        use_state_sr=self.momentum_stochastic_rounding,
                    )
                    m_slice.copy_(m_new)
                    return u_fp
                g_fp = g_buf.float()
                m_fp = m_slice.float().mul_(mu).add_(g_fp, alpha=1.0 - mu)
                if is_bf16:
                    m_store = (
                        stochastic_round_fp32_to_bf16(m_fp, generator=gen)
                        if self.momentum_stochastic_rounding
                        else m_fp.to(torch.bfloat16)
                    )
                    m_slice.copy_(m_store)
                else:
                    m_slice.copy_(m_fp)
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
            del g_buf

            # Phase 2: Pack canonical-oriented matrices into transient zero-padded (K, R, C) NS5 buffer
            x_buf = torch.zeros(
                (sb.k_batch, sb.padded_r, sb.padded_c), device=first_dev, dtype=torch.float32
            )
            ns_dsts = [
                x_buf[k_loc, :true_r, :true_c]
                for k_loc, (_, _, _, _, true_r, true_c, _) in enumerate(sb.member_specs)
            ]
            ns_srcs = [
                u_fp32[loc_off : loc_off + numel].view(rows, cols).t()
                if transposed
                else u_fp32[loc_off : loc_off + numel].view(rows, cols)
                for loc_off, numel, rows, cols, _, _, transposed in sb.member_specs
            ]
            torch._foreach_copy_(ns_dsts, ns_srcs)
            del ns_dsts, ns_srcs

            ns_fn = (
                self._compiled_ns5_fn
                if (use_compiled and self._compiled_ns5_fn is not None)
                else _fast_ns5_normuon_bucket_kernel
            )
            try:
                scaled_ortho, v_new = ns_fn(
                    x_buf,
                    sb.v_buf,
                    sb.inv_r_vec,
                    sb.rms_scale_vec,
                    inv_bc2_t,
                    ns_steps=self.ns_steps,
                    ns_eps=self.ns_eps,
                    use_bf16_ns=use_bf16_ns,
                    normuon=self.normuon,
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
                    x_buf,
                    sb.v_buf,
                    sb.inv_r_vec,
                    sb.rms_scale_vec,
                    inv_bc2_t,
                    ns_steps=self.ns_steps,
                    ns_eps=self.ns_eps,
                    use_bf16_ns=use_bf16_ns,
                    normuon=self.normuon,
                    beta2=self.normuon_beta2,
                    normuon_eps=self.normuon_eps,
                )
            del x_buf
            if self.normuon:
                sb.v_buf.copy_(v_new)
            del v_new

            # Reuse u_fp32 in-place to hold the unpacked scaled orthogonal updates
            u_dsts = [
                u_fp32[loc_off : loc_off + numel].view(rows, cols)
                for loc_off, numel, rows, cols, _, _, _ in sb.member_specs
            ]
            u_srcs = [
                scaled_ortho[k_loc, :true_r, :true_c].t()
                if transposed
                else scaled_ortho[k_loc, :true_r, :true_c]
                for k_loc, (_, _, _, _, true_r, true_c, transposed) in enumerate(sb.member_specs)
            ]
            torch._foreach_copy_(u_dsts, u_srcs)
            del scaled_ortho, u_dsts, u_srcs

            # Phase 3: Gather BF16 weights -> Decoupled WD + exact IEEE-754 BF16 SR -> writeback
            w_buf = torch.zeros(n_sub, device=first_dev, dtype=torch.bfloat16)
            w_dsts = [
                w_buf[loc_off : loc_off + numel].view(rows, cols)
                for loc_off, numel, rows, cols, _, _, _ in sb.member_specs
            ]
            torch._foreach_copy_(w_dsts, sb.params)
            del w_dsts

            if use_compiled and self._compiled_wd_sr_fn is not None:
                try:
                    w_new_bf16 = self._compiled_wd_sr_fn(
                        w_buf,
                        u_fp32,
                        decay_t,
                        lr_t,
                        apply_wd=apply_wd,
                        use_sr=use_sr,
                    )
                except Exception as exc:
                    self.compile_muon_step_active = False
                    self.compile_muon_step_fallback_reason = f"{type(exc).__name__}: {exc}"
                    use_compiled = False
                    w_new_bf16 = _fast_wd_sr_update_kernel(
                        w_buf,
                        u_fp32,
                        decay_t,
                        lr_t,
                        apply_wd=apply_wd,
                        use_sr=use_sr,
                    )
            elif gen is None:
                w_new_bf16 = _fast_wd_sr_update_kernel(
                    w_buf,
                    u_fp32,
                    decay_t,
                    lr_t,
                    apply_wd=apply_wd,
                    use_sr=use_sr,
                )
            else:
                w_fp = w_buf.float()
                if apply_wd:
                    w_fp.mul_(decay_factor)
                w_fp.add_(u_fp32, alpha=-lr)
                w_new_bf16 = (
                    stochastic_round_fp32_to_bf16(w_fp, generator=gen)
                    if use_sr
                    else w_fp.to(torch.bfloat16)
                )
            del w_buf, u_fp32

            w_out_views = [
                w_new_bf16[loc_off : loc_off + numel].view(rows, cols)
                for loc_off, numel, rows, cols, _, _, _ in sb.member_specs
            ]
            torch._foreach_copy_(sb.params, w_out_views)
            del w_new_bf16, w_out_views

        return True

    def _step_muon_group(self, group: dict[str, Any]) -> None:
        if self._try_step_muon_group_fast(group):
            return
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        decay_factor = 1.0 - lr * weight_decay
        mu = self.muon_momentum
        one_minus_mu = 1.0 - mu
        use_sr = self.stochastic_rounding
        bs = self.momentum_block_size

        buckets: dict[tuple[torch.device, tuple[int, int], int], list[torch.Tensor]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"NorMuonInt8SR requires torch.bfloat16 parameters, got {p.dtype}. "
                    "Refusing silent dtype conversion per AGENTS.md."
                )
            if p.grad.is_sparse:
                raise RuntimeError("NorMuonInt8SR does not support sparse gradients.")
            if p.ndim != 2:
                raise ValueError(f"Muon parameter must be 2D, got shape {tuple(p.shape)}.")
            state = self._init_muon_state(p)
            state["step"] += 1
            step_val = int(state["step"])
            shape_key = (int(p.shape[0]), int(p.shape[1]))
            buckets.setdefault((p.device, shape_key, step_val), []).append(p)

        for (device, (rows, cols), step_val), plist in buckets.items():
            gen = (
                self._get_generator(device)
                if (use_sr or self.momentum_stochastic_rounding)
                else None
            )
            ns_dtype = self._resolve_ns_dtype(device)

            g_batch = torch.stack([p.grad.detach().float() for p in plist], dim=0)
            w_batch = torch.stack([p.detach().float() for p in plist], dim=0)
            states = [self.state[p] for p in plist]

            if self.momentum_dtype == "int8":
                q_in = torch.stack([st["exp_avg_q"] for st in states], dim=0)
                sc_in = torch.stack([st["exp_avg_scale"] for st in states], dim=0)
                m_fp32 = dequantize_momentum_int8_batched(
                    q_in, sc_in, matrix_shape=(rows, cols), block_size=bs
                )
                m_fp32.mul_(mu).add_(g_batch, alpha=one_minus_mu)
                q_out, sc_out = quantize_momentum_int8_batched(
                    m_fp32,
                    block_size=bs,
                    stochastic_rounding=self.momentum_stochastic_rounding,
                    generator=gen,
                )
                torch._foreach_copy_([st["exp_avg_q"] for st in states], list(q_out.unbind(0)))
                torch._foreach_copy_(
                    [st["exp_avg_scale"] for st in states], list(sc_out.unbind(0))
                )
            elif self.momentum_dtype == "bf16":
                m_fp32 = torch.stack([st["exp_avg"].float() for st in states], dim=0)
                m_fp32.mul_(mu).add_(g_batch, alpha=one_minus_mu)
                m_bf16 = (
                    stochastic_round_fp32_to_bf16(m_fp32, generator=gen)
                    if self.momentum_stochastic_rounding
                    else m_fp32.to(torch.bfloat16)
                )
                torch._foreach_copy_([st["exp_avg"] for st in states], list(m_bf16.unbind(0)))
            else:
                m_fp32 = torch.stack([st["exp_avg"] for st in states], dim=0)
                m_fp32.mul_(mu).add_(g_batch, alpha=one_minus_mu)
                torch._foreach_copy_([st["exp_avg"] for st in states], list(m_fp32.unbind(0)))

            u_fp32 = g_batch.mul(one_minus_mu).add_(m_fp32, alpha=mu) if self.nesterov else m_fp32
            ortho_fp32 = newton_schulz_5(
                u_fp32, steps=self.ns_steps, eps=self.ns_eps, ns_dtype=ns_dtype
            )

            if self.normuon:
                reduce_dim = -1 if rows >= cols else -2
                s_batch = ortho_fp32.square().mean(dim=reduce_dim, keepdim=True)
                v_batch = torch.stack([st["normuon_v"] for st in states], dim=0)
                v_batch.mul_(self.normuon_beta2).add_(s_batch, alpha=1.0 - self.normuon_beta2)
                torch._foreach_copy_([st["normuon_v"] for st in states], list(v_batch.unbind(0)))

                bc2 = 1.0 - (self.normuon_beta2**step_val)
                v_hat = v_batch / bc2
                orig_norm = ortho_fp32.flatten(1).norm(dim=1).view(-1, 1, 1)
                scaled_o = ortho_fp32 / (v_hat.sqrt() + self.normuon_eps)
                new_norm = scaled_o.flatten(1).norm(dim=1).view(-1, 1, 1)
                ortho_fp32 = scaled_o * (orig_norm / new_norm.clamp(min=1e-12))

            step_scale = lr * muon_rms_scale(rows, cols, rms_target=self.rms_scale)
            if weight_decay != 0.0:
                w_batch.mul_(decay_factor)
            w_batch.add_(ortho_fp32, alpha=-step_scale)

            w_bf16 = (
                stochastic_round_fp32_to_bf16(w_batch, generator=gen)
                if use_sr
                else w_batch.to(torch.bfloat16)
            )
            torch._foreach_copy_(plist, list(w_bf16.unbind(0)))

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        """Perform a single hybrid NorMuon + BF16MasterAdamW optimization step."""
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("use_muon", False):
                self._step_muon_group(group)
            elif self._adamw is not None:
                ag = self._adamw.param_groups[0]
                ag["lr"] = float(group["lr"])
                ag["weight_decay"] = float(group["weight_decay"])
                ag["betas"] = group["betas"]
                ag["eps"] = float(group["eps"])
                self._adamw.step()

        return loss
