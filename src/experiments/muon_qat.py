"""Spur B Research Track: Muon-QAT on LowRankBitLinear (0.64-Bit) + Exact IEEE-754 BF16 SR.

Investigates whether orthogonalized momentum (Muon / 5-step quintic Newton-Schulz) rescues
Low-Rank Collapse in factorized ternary ``LowRankBitLinear`` (``weight_a``, ``weight_b``) and
``BitLinear`` (``weight``) layers under BF16 master weights + exact IEEE-754 Stochastic Rounding
at strictly zero extra inference bytes.

Strictly isolated ablations exposed via ``get_experiments()`` and ``EXPERIMENTS``:
1. ``b1_muon_bf16_sr``:
   Canonical hybrid Muon-QAT (Nesterov momentum + 5-step quintic Newton-Schulz with
   ``a=3.4445, b=-4.7750, c=2.0315`` + Moonlight RMS-matched scaling ``0.2 * sqrt(max(m, n))``
   + decoupled weight decay + exact IEEE-754 BF16 Stochastic Rounding) applied ONLY to 2D
   ``LowRankBitLinear`` (``weight_a``, ``weight_b``) and ``BitLinear`` (``weight``) weights.
   All other parameters (embeddings, tied ``lm_head``, ``embed_in_proj``/``embed_out_proj``,
   ``EngramTable``, ``mla.w_kr``, ``RMSNorm``, biases) remain on exact baseline
   ``BF16MasterAdamW`` (int8 + SR + m_sr).
2. ``b2_normuon_int8_sr``:
   Quantized 8-bit NorMuon-QAT combining Newton-Schulz orthogonalization with block-wise
   int8+SR momentum (``block_size=256``) and long-axis neuron-wise second-moment adaptation
   (NorMuon) with exact Frobenius-norm preservation -> ~5.04 B/param static memory on Muon
   parameters (lower than 8-bit AdamW's 6.03 B/param!).
   Crucial rectangular-matrix insight: for tall matrices (``m >= n``, e.g. ``weight_b``),
   columns are already orthonormal (``O^T O ~ I_n``), so NorMuon adapts across the ``m`` rows;
   for wide matrices (``m < n``, e.g. ``weight_a``), rows are already orthonormal
   (``O O^T ~ I_m``), so NorMuon adapts across the ``n`` columns (non-orthonormal leverage axis).
3. ``b3_muon_spectral_balance``:
   Isolated LowRankBitLinear-specific twist on top of ``b1_muon_bf16_sr``: Balanced-Factor Muon.
   Exploits ``mid_norm``'s exact gauge invariance on ``weight_a`` to pull ``absmean(weight_a)``
   into lockstep with ``absmean(weight_b)`` (equalizing ternary flip thresholds ``0.5 * s_W``
   without output-variance shock) and gently equalizes per-rank bottleneck channel RMS across
   all ``r`` dimensions so no rank channel collapses into the per-tensor ternary dead-zone.
"""

from __future__ import annotations

import importlib.util
import inspect
import math
from collections.abc import Callable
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


@dataclass
class _FallbackExperimentSpec:
    """Local ExperimentSpec fallback matching harness src/experiments/__init__.py."""

    name: str
    track: str
    description: str
    patch_model: Callable[..., dict[str, Any]] | None = None
    build_optimizer: Callable[..., torch.optim.Optimizer] | None = None
    compute_loss: Callable[..., torch.Tensor] | None = None
    collect_diagnostics: Callable[..., dict[str, float]] | None = None
    transform_batch: Callable[..., Any] | None = None
    after_step: Callable[..., None] | None = None
    needs_logits: bool | None = None


def _make_experiment_spec(
    *,
    name: str,
    track: str,
    description: str,
    patch_model: Callable[..., dict[str, Any]] | None = None,
    build_optimizer: Callable[..., torch.optim.Optimizer] | None = None,
    compute_loss: Callable[..., torch.Tensor] | None = None,
    collect_diagnostics: Callable[..., dict[str, float]] | None = None,
    needs_logits: bool = False,
) -> Any:
    """Construct harness ExperimentSpec if available, else local fallback dataclass."""
    spec_cls: Any = _FallbackExperimentSpec
    try:
        import src.experiments as exp_pkg

        candidate = getattr(exp_pkg, "ExperimentSpec", None)
        if candidate is not None:
            spec_cls = candidate
    except ImportError:
        pass

    kwargs: dict[str, Any] = {
        "name": name,
        "track": track,
        "description": description,
        "patch_model": patch_model,
        "build_optimizer": build_optimizer,
        "compute_loss": compute_loss,
        "collect_diagnostics": collect_diagnostics,
        "needs_logits": needs_logits,
    }
    try:
        sig = inspect.signature(spec_cls)
        valid_params = set(sig.parameters.keys())
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if not has_var_kw:
            kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    except (TypeError, ValueError):
        pass
    return spec_cls(**kwargs)


def muon_rms_scale(rows: int, cols: int, rms_target: float = 0.2) -> float:
    """Return Moonlight RMS-matched scale ``0.2 * sqrt(max(m, n))``.

    For an approximate polar factor ``O = U V^T`` of shape ``(m, n)`` with ``r = min(m, n)``
    singular values near 1, ``||O||_F ~ sqrt(min(m, n))``, so per-entry RMS is
    ``sqrt(min(m, n) / (m * n)) = 1 / sqrt(max(m, n))``. Multiplying by
    ``0.2 * sqrt(max(m, n))`` makes per-entry update RMS invariant across arbitrary
    aspect ratios (from 1:1 square up to 29:1 LowRankBitLinear matrices) and directly
    matches AdamW's learning-rate scale.
    """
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
    """5-step quintic Newton-Schulz orthogonalization for 2D or shape-batched 3D matrices.

    Always transposes tall matrices (``rows > cols``) before iterating so the symmetric Gram
    matrix ``A = X @ X^T`` has minimal dimension ``min(m, n) x min(m, n)`` (up to 29x fewer
    FLOPs on narrow ``LowRankBitLinear.weight_b`` factors such as ``(896, 31)``).

    Args:
        grad: Tensor of shape ``(m, n)`` or ``(K, m, n)``.
        steps: Number of quintic NS iterations (default 5).
        eps: Denominator stabilizer added to FP32 Frobenius norm (safe for exact zero inputs).
        ns_dtype: Compute dtype inside NS GEMMs; defaults to BF16 on CUDA and FP32 on CPU.

    Returns:
        FP32 tensor of the same shape as ``grad`` approximating the polar factor ``U V^T``.
    """
    if grad.ndim not in (2, 3):
        raise ValueError(f"newton_schulz_5 expects a 2D or 3D tensor, got shape {tuple(grad.shape)}.")
    if steps < 1:
        raise ValueError(f"newton_schulz_5 steps must be >= 1, got {steps}.")

    squeeze_batch = grad.ndim == 2
    x = grad.detach().float()
    if squeeze_batch:
        x = x.unsqueeze(0)

    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.transpose(-2, -1)

    # Normalize each matrix in FP32 so BF16 matmuls never underflow/overflow on small/large grads
    frob_norm = x.flatten(1).norm(dim=1).view(-1, 1, 1)
    x = x / (frob_norm + eps)

    work_dtype = ns_dtype if ns_dtype is not None else (
        torch.bfloat16 if grad.is_cuda else torch.float32
    )
    x = x.to(dtype=work_dtype).contiguous()

    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(1, 2))
        b_mat = NS_COEFF_B * a_mat + NS_COEFF_C * torch.bmm(a_mat, a_mat)
        x = NS_COEFF_A * x + torch.bmm(b_mat, x)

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
    """Symmetric block-wise int8 quantization [-127, 127] with FP32 scales for a batch ``(K, m, n)``.

    Matches ``src.training.low_precision_optim.quantize_first_moment_int8`` mathematically while
    executing all ``K`` same-shape matrices in a single vectorized GPU/CPU pass.
    """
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
    scale = blk.abs().amax(dim=-1).clamp_(min=1e-12).div_(127.0)  # (K, num_blocks)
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
    """Dequantize batched ``(K, padded_n)`` int8 momentum + ``(K, num_blocks)`` FP32 scale to ``(K, m, n)``."""
    k = q_int8.shape[0]
    rows, cols = matrix_shape
    numel = rows * cols
    num_blocks = scale.shape[1]
    m_padded = (q_int8.view(k, num_blocks, block_size).float() * scale.unsqueeze(-1)).view(k, -1)
    return m_padded[:, :numel].view(k, rows, cols)


def partition_muon_parameters(
    model: nn.Module,
) -> tuple[
    list[nn.Parameter],
    list[nn.Parameter],
    list[tuple[nn.Parameter, nn.Parameter]],
]:
    """Strictly partition model parameters into Muon (2D ternary projections) vs AdamW (all else).

    Muon receives ONLY:
    - ``LowRankBitLinear.weight_a`` (2D) and ``LowRankBitLinear.weight_b`` (2D)
    - ``BitLinear.weight`` (2D)

    AdamW receives EVERY other trainable parameter (embeddings, tied ``lm_head``,
    ``embed_in_proj``/``embed_out_proj``, ``EngramTable``, ``mla.w_kr``, ``RMSNorm``, biases).

    Returns:
        ``(muon_params, adamw_params, lowrank_pairs)`` with strict disjoint completeness verified.
    """
    muon_params: list[nn.Parameter] = []
    muon_ids: set[int] = set()
    lowrank_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    for mod in model.modules():
        if isinstance(mod, LowRankBitLinear):
            wa = mod.weight_a
            wb = mod.weight_b
            wa_ok = wa.requires_grad and wa.ndim == 2
            wb_ok = wb.requires_grad and wb.ndim == 2
            if wa_ok and id(wa) not in muon_ids:
                muon_ids.add(id(wa))
                muon_params.append(wa)
            if wb_ok and id(wb) not in muon_ids:
                muon_ids.add(id(wb))
                muon_params.append(wb)
            if wa_ok and wb_ok:
                lowrank_pairs.append((wa, wb))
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

    if not muon_ids.isdisjoint(adamw_ids):
        raise AssertionError("Muon/AdamW parameter partition overlap detected.")
    if len(muon_params) + len(adamw_params) != total_trainable:
        raise AssertionError(
            f"Muon/AdamW partition count mismatch: {len(muon_params)} + {len(adamw_params)} != {total_trainable}."
        )
    return muon_params, adamw_params, lowrank_pairs


def estimate_hybrid_muon_bytes_per_param(
    model: nn.Module,
    *,
    momentum_dtype: Literal["fp32", "bf16", "int8"] = "fp32",
    normuon: bool = False,
    adamw_state_dtype: str = "int8",
    block_size: int = 256,
) -> dict[str, float]:
    """Compute exact static training Bytes/Parameter for Muon subset, AdamW subset, and full model."""
    muon_params, adamw_params, _ = partition_muon_parameters(model)

    muon_elems = sum(p.numel() for p in muon_params)
    adamw_elems = sum(p.numel() for p in adamw_params)
    total_elems = muon_elems + adamw_elems

    # Static bytes for BF16 weight (2B) + BF16 grad (2B) + Muon momentum + optional NorMuon v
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
    """Return True if Triton is installed (available on Linux/Colab/Blackwell CUDA)."""
    return importlib.util.find_spec("triton") is not None


def _align_dim(dim: int, align: int = 16) -> int:
    """Round a positive matrix dimension up to a Tensor-Core-friendly multiple (e.g. 16)."""
    if align <= 1:
        return int(dim)
    return ((int(dim) + align - 1) // align) * align


def _ns5_bucket_flops(r: int, c: int, k: int, steps: int = 5) -> int:
    """Exact FLOP count for ``k`` batched quintic NS iterations on ``(r, c)`` with ``r <= c``."""
    return int(steps) * int(k) * (4 * int(r) * int(r) * int(c) + 2 * int(r) * int(r) * int(r))


@torch.no_grad()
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
    """Pure-functional, Dynamo-fullgraph-safe flat int8+SR momentum + Nesterov kernel.

    Operates on ALL Muon parameters packed into one contiguous block-aligned buffer so
    176 matrices execute in a single vectorized pass (~12 ops total vs 176+ launches).
    """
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

    if nesterov:
        u_fp = g_fp * (1.0 - mu) + m_fp * mu
    else:
        u_fp = m_fp
    return u_fp, new_q, new_sc


@torch.no_grad()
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


@torch.no_grad()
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
    """Pure-functional, Dynamo-fullgraph-safe TensorCore-aligned NS5 + NorMuon super-bucket kernel.

    Key mathematical & hardware properties:
    - Zero-padding ``(r_i, c_i) -> (R_b, C_b)`` (multiple-of-16 Tensor Core tiles) is 100% exact
      for quintic Newton-Schulz (``p(0) = 0``) AND NorMuon (``sum(dim=-2) * (1 / r_i)``).
    - Uses ``torch.baddbmm`` to fuse ``b*A + c*(A@A)`` and ``a*X + B@X`` inside cuBLAS epilogues:
      2.67x fewer kernel launches, zero intermediate ``A^2`` / ``B@X`` buffers, and ~2x higher BF16
      accuracy vs separate multiply-add ops due to FP32 epilogue accumulation.
    - Accepts ``inv_bc2_t`` as a 0-D tensor so ``torch.compile`` triggers ZERO recompilations
      across steps 1..max_steps.
    """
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
        # Exact mean over true_r_i rows (zero-padded rows contribute 0.0)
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


@torch.no_grad()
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
class _FastSuperBucket:
    """Pre-allocated Tensor-Core-aligned super-bucket holding ``K`` canonical-oriented matrices."""

    padded_r: int
    padded_c: int
    x_buf: torch.Tensor                                 # (K, R, C) fp32, padded borders == 0.0
    v_buf: torch.Tensor                                 # (K, 1, C) fp32 (or dummy (1,1,1))
    inv_r_vec: torch.Tensor                             # (K, 1, 1) fp32 = 1.0 / true_r_k
    rms_scale_vec: torch.Tensor                         # (K, 1, 1) fp32 = rms_scale * sqrt(true_c_k)
    unpack_specs: list[tuple[int, int, int, bool]]      # (k_idx, true_r, true_c, transposed)
    member_shapes: list[tuple[int, int]]                # original (m, n) shapes


@dataclass
class _FastMuonPlan:
    """Persistent zero-copy packed buffers & precomputed views for ``fast_muon_step=True``."""

    device: torch.device
    param_ids: tuple[int, ...]
    params: list[torch.Tensor]
    num_exact_shapes: int
    tc_align: int
    total_padded_elems: int
    # Persistent flat staging buffers (tail padding permanently 0.0)
    w_flat_bf16: torch.Tensor
    g_flat_bf16: torch.Tensor
    u_flat_fp32: torch.Tensor
    # Pre-allocated 0-D scalar tensors (prevents Dynamo recompilations & GPU alloc churn)
    scalar_inv_bc2: torch.Tensor
    scalar_decay: torch.Tensor
    scalar_lr: torch.Tensor
    # Persistent flat momentum state buffers (zero-copy backing self.state[p])
    q_flat: torch.Tensor | None
    sc_flat: torch.Tensor | None
    m_flat: torch.Tensor | None
    # Precomputed view lists for 1-launch _foreach_copy_ gather/scatter
    param_slices: list[tuple[int, int, int, int]]       # (off, numel, rows, cols) in params order
    w_dst_views: list[torch.Tensor]
    g_dst_views: list[torch.Tensor]
    ns_dst_views: list[torch.Tensor]
    ns_src_specs: list[tuple[int, int, int, int, bool]]  # (off, numel, rows, cols, transposed)
    u_scatter_dst_views: list[torch.Tensor]
    super_buckets: list[_FastSuperBucket]

    def summary(self) -> dict[str, Any]:
        return {
            "num_params": len(self.params),
            "num_exact_shapes": self.num_exact_shapes,
            "num_super_buckets": len(self.super_buckets),
            "bucket_shapes": [
                (sb.x_buf.shape[0], sb.padded_r, sb.padded_c) for sb in self.super_buckets
            ],
            "total_padded_elems": self.total_padded_elems,
            "tc_align": self.tc_align,
        }


def _plan_super_bucket_groups(
    params: list[torch.Tensor],
    *,
    align_tc: int = 16,
    ns_steps: int = 5,
    max_flop_overhead: float = 1.35,
    max_elem_overhead: float = 1.50,
) -> list[tuple[int, int, list[int]]]:
    """Group 2D parameter indices into FLOP-aware, Tensor-Core-aligned ``(R, C)`` super-buckets.

    Every matrix ``(m, n)`` is canonicalized to ``(r, c) = (min(m, n), max(m, n))``. Merging
    nearby canonical shapes via exact zero-padding cuts 21 per-shape buckets down to ~5-7
    mult-16 Tensor Core ``torch.bmm`` super-buckets while bounding FLOP padding overhead.
    """
    by_canon: dict[tuple[int, int], list[int]] = {}
    for idx, p in enumerate(params):
        m, n = int(p.shape[0]), int(p.shape[1])
        csh = (min(m, n), max(m, n))
        by_canon.setdefault(csh, []).append(idx)

    # Sort descending by r then c so large-r shapes anchor tight buckets and tiny shapes pack cleanly
    ordered = sorted(by_canon.items(), key=lambda kv: (-kv[0][0], -kv[0][1]))
    # Each bucket: [R_pad, C_pad, [param_indices], raw_flops, raw_elems]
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

    return [(int(b[0]), int(b[1]), list(b[2])) for b in buckets]


class HybridMuonBF16Optimizer(torch.optim.Optimizer):
    """Hybrid Muon + BF16MasterAdamW optimizer with exact IEEE-754 BF16 Stochastic Rounding.

    - Applies shape-batched Newton-Schulz orthogonalized Muon (with optional 8-bit int8+SR
      momentum, long-axis NorMuon second-moment scaling, and Balanced-Factor LowRankBitLinear
      coupling) strictly to 2D ``LowRankBitLinear`` and ``BitLinear`` parameters.
    - Delegates all remaining parameters directly to exact baseline ``BF16MasterAdamW`` so
      every ablation isolates the Muon hypothesis with zero confounders.
    - Full ``torch.optim.Optimizer`` subclass: compatible with ``LambdaLR`` / cosine schedulers,
      ``zero_grad(set_to_none=True)``, and dtype-preserving ``state_dict`` / ``load_state_dict``.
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
        momentum_dtype: Literal["fp32", "bf16", "int8"] = "fp32",
        momentum_block_size: int = 256,
        momentum_stochastic_rounding: bool = True,
        normuon: bool = False,
        normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-7,
        spectral_balance: bool = False,
        lowrank_pairs: list[tuple[nn.Parameter, nn.Parameter]] | None = None,
        balance_scale_alpha: float = 0.25,
        balance_rank_alpha: float = 0.05,
        adamw_state_dtype: Literal["fp32", "bf16", "int8", "int4"] = "int8",
        adamw_state_block_size: int = 256,
        adamw_state_stochastic_rounding: bool = True,
        adamw_compile_step: bool = False,
        fast_muon_step: bool = False,
        compile_muon_step: bool = False,
        compile_backend: Any | None = None,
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
            raise ValueError(f"Invalid ns_dtype='{ns_dtype}'. Expected 'auto', 'bf16', or 'fp32'.")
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
        if not (0.0 <= balance_scale_alpha <= 1.0):
            raise ValueError(f"Invalid balance_scale_alpha: {balance_scale_alpha}")
        if not (0.0 <= balance_rank_alpha <= 1.0):
            raise ValueError(f"Invalid balance_rank_alpha: {balance_rank_alpha}")

        for p in muon_params:
            if p.ndim != 2:
                raise ValueError(
                    f"Muon parameter must be 2D, got shape {tuple(p.shape)}."
                )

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
        self.spectral_balance = bool(spectral_balance)
        self.balance_scale_alpha = float(balance_scale_alpha)
        self.balance_rank_alpha = float(balance_rank_alpha)
        self._lowrank_pairs: list[tuple[nn.Parameter, nn.Parameter]] = list(lowrank_pairs or [])
        self._sr_seed = sr_seed
        self._generators: dict[torch.device, torch.Generator] = {}

        # Opt-in Round-3 fast super-bucketed & torch.compile Muon execution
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
                ckwargs: dict[str, Any] = {"fullgraph": True, "dynamic": False}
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
            raise ValueError("HybridMuonBF16Optimizer received zero trainable parameters.")

        defaults = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "betas": betas,
            "eps": float(eps),
            "use_muon": False,
        }
        super().__init__(param_groups, defaults)

        # Delegate all non-Muon parameters directly to exact baseline BF16MasterAdamW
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
        sd["adamw_state_dict"] = self._adamw.state_dict() if self._adamw is not None else None
        return sd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore Muon & delegated BF16MasterAdamW state preserving exact state dtypes."""
        sd_copy = dict(state_dict)
        adamw_sd = sd_copy.pop("adamw_state_dict", None)

        orig_states: dict[Any, dict[str, Any]] = {}
        for k, v in sd_copy.get("state", {}).items():
            if isinstance(v, dict):
                orig_states[k] = {
                    sk: (sv.clone() if isinstance(sv, torch.Tensor) else sv)
                    for sk, sv in v.items()
                }

        super().load_state_dict(sd_copy)

        # Preserve exact FP32 / BF16 / int8 dtypes on Muon states (prevent base Optimizer cast to BF16)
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
        # Invalidate persistent fast plan so next step re-binds restored states cleanly
        self._fast_plan = None

    def fast_plan_summary(self) -> dict[str, Any]:
        """Return runtime telemetry on fast/compiled Muon execution for diagnostics."""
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
        """Track NorMuon second moment along the non-orthonormal longer axis.

        - Tall/square (``m >= n``, e.g. ``weight_b``): columns are orthonormal -> track ``(m, 1)``.
        - Wide (``m < n``, e.g. ``weight_a``): rows are orthonormal -> track ``(1, n)``.
        """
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
            v_shape = self._normuon_v_shape(rows, cols)
            state["normuon_v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
        return state

    def _apply_spectral_balance_pairs(
        self,
        deferred_fp32: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Apply Balanced-Factor coupling to paired LowRankBitLinear (weight_a, weight_b) in FP32.

        1. Gauge-invariant absmean alignment: because ``LowRankBitLinear`` applies ``mid_norm``
           immediately after ``weight_a``, pulling ``absmean(W_a)`` smoothly toward ``absmean(W_b)``
           leaves the forward pass invariant while equalizing ternary flip thresholds ``0.5 * s_W``
           and relative Muon update speed between both factors.
        2. Per-rank channel RMS balancing: gently nudges each rank row of ``W_a`` and rank column
           of ``W_b`` toward uniform channel RMS (strictly preserving global absmean scale) so no
           bottleneck dimension falls below the per-tensor ternary dead-zone ``0.5 * s_W``.
        """
        scale_alpha = self.balance_scale_alpha
        rank_alpha = self.balance_rank_alpha

        for p_a, p_b in self._lowrank_pairs:
            id_a = id(p_a)
            id_b = id(p_b)
            if id_a not in deferred_fp32 or id_b not in deferred_fp32:
                continue

            _, wa = deferred_fp32[id_a]
            _, wb = deferred_fp32[id_b]

            sa = wa.abs().mean().clamp(min=1e-8)
            sb = wb.abs().mean().clamp(min=1e-8)

            if scale_alpha > 0.0:
                ratio = (sb / sa).pow(scale_alpha).clamp(0.5, 2.0)
                wa = wa * ratio
                sa_target = sa * ratio
            else:
                sa_target = sa

            if rank_alpha > 0.0:
                row_rms_a = wa.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
                gain_a = (row_rms_a.mean() / row_rms_a).pow(rank_alpha).clamp(0.9, 1.1)
                wa_bal = wa * gain_a
                wa = wa_bal * (sa_target / wa_bal.abs().mean().clamp(min=1e-8))

                col_rms_b = wb.square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-8)
                gain_b = (col_rms_b.mean() / col_rms_b).pow(rank_alpha).clamp(0.9, 1.1)
                wb_bal = wb * gain_b
                wb = wb_bal * (sb / wb_bal.abs().mean().clamp(min=1e-8))

            deferred_fp32[id_a] = (p_a, wa)
            deferred_fp32[id_b] = (p_b, wb)

    def _build_fast_plan(self, params: list[torch.Tensor]) -> _FastMuonPlan:
        """Build persistent flat staging + zero-copy state buffers & TensorCore super-buckets."""
        device = params[0].device
        bs = self.momentum_block_size
        tc_align = 16

        offsets: list[tuple[int, int, int, int, int]] = []  # (off, padded_n, numel, rows, cols)
        total_padded = 0
        exact_shapes: set[tuple[int, int]] = set()
        for p in params:
            rows, cols = int(p.shape[0]), int(p.shape[1])
            exact_shapes.add((rows, cols))
            numel = rows * cols
            padded_n = ((numel + bs - 1) // bs) * bs if self.momentum_dtype == "int8" else numel
            offsets.append((total_padded, padded_n, numel, rows, cols))
            total_padded += padded_n

        # Persistent flat staging buffers (padded tails permanently 0.0)
        w_flat_bf16 = torch.zeros(total_padded, device=device, dtype=torch.bfloat16)
        g_flat_bf16 = torch.zeros(total_padded, device=device, dtype=torch.bfloat16)
        u_flat_fp32 = torch.zeros(total_padded, device=device, dtype=torch.float32)
        scalar_inv_bc2 = torch.ones((), device=device, dtype=torch.float32)
        scalar_decay = torch.ones((), device=device, dtype=torch.float32)
        scalar_lr = torch.zeros((), device=device, dtype=torch.float32)

        # Persistent flat momentum state buffers zero-copy bound into self.state[p]
        q_flat: torch.Tensor | None = None
        sc_flat: torch.Tensor | None = None
        m_flat: torch.Tensor | None = None
        if self.momentum_dtype == "int8":
            total_blocks = total_padded // bs
            q_flat = torch.zeros(total_padded, device=device, dtype=torch.int8)
            sc_flat = torch.zeros(total_blocks, device=device, dtype=torch.float32)
        elif self.momentum_dtype == "bf16":
            m_flat = torch.zeros(total_padded, device=device, dtype=torch.bfloat16)
        else:
            m_flat = torch.zeros(total_padded, device=device, dtype=torch.float32)

        param_slices: list[tuple[int, int, int, int]] = []
        w_dst_views: list[torch.Tensor] = []
        g_dst_views: list[torch.Tensor] = []
        for idx, p in enumerate(params):
            off, padded_n, numel, rows, cols = offsets[idx]
            param_slices.append((off, numel, rows, cols))
            w_dst_views.append(w_flat_bf16[off : off + numel].view(rows, cols))
            g_dst_views.append(g_flat_bf16[off : off + numel].view(rows, cols))

            st = self._init_muon_state(p)
            if self.momentum_dtype == "int8":
                assert q_flat is not None and sc_flat is not None
                b_off = off // bs
                n_blk = padded_n // bs
                q_view = q_flat[off : off + padded_n]
                sc_view = sc_flat[b_off : b_off + n_blk]
                q_view.copy_(st["exp_avg_q"])
                sc_view.copy_(st["exp_avg_scale"])
                st["exp_avg_q"] = q_view
                st["exp_avg_scale"] = sc_view
            else:
                assert m_flat is not None
                m_view = m_flat[off : off + numel].view(rows, cols)
                m_view.copy_(st["exp_avg"])
                st["exp_avg"] = m_view

        # Build FLOP-aware Tensor-Core-aligned super-buckets
        bucket_groups = _plan_super_bucket_groups(
            params,
            align_tc=tc_align,
            ns_steps=self.ns_steps,
        )
        super_buckets: list[_FastSuperBucket] = []
        ns_dst_views: list[torch.Tensor] = []
        ns_src_specs: list[tuple[int, int, int, int, bool]] = []
        u_scatter_dst_views: list[torch.Tensor] = []

        for pad_r, pad_c, member_idxs in bucket_groups:
            k_b = len(member_idxs)
            x_buf = torch.zeros((k_b, pad_r, pad_c), device=device, dtype=torch.float32)
            v_buf = (
                torch.zeros((k_b, 1, pad_c), device=device, dtype=torch.float32)
                if self.normuon
                else torch.zeros((1, 1, 1), device=device, dtype=torch.float32)
            )
            inv_r_vals: list[float] = []
            rms_vals: list[float] = []
            unpack_specs: list[tuple[int, int, int, bool]] = []
            member_shapes: list[tuple[int, int]] = []

            for k_local, p_idx in enumerate(member_idxs):
                p = params[p_idx]
                off, _padded_n, numel, rows, cols = offsets[p_idx]
                # Wide (rows < cols): canonical as-is; Tall/Square (rows >= cols): transpose so
                # reduce_dim=-2 always matches original reduce_dim=(-1 if rows >= cols else -2)!
                transposed = rows >= cols
                true_r = cols if transposed else rows
                true_c = rows if transposed else cols

                inv_r_vals.append(1.0 / float(true_r))
                rms_vals.append(muon_rms_scale(rows, cols, rms_target=self.rms_scale))
                unpack_specs.append((k_local, true_r, true_c, transposed))
                member_shapes.append((rows, cols))

                ns_dst_views.append(x_buf[k_local, :true_r, :true_c])
                ns_src_specs.append((off, numel, rows, cols, transposed))
                u_scatter_dst_views.append(u_flat_fp32[off : off + numel].view(rows, cols))

                if self.normuon:
                    st = self.state[p]
                    v_shape = self._normuon_v_shape(rows, cols)
                    v_view = v_buf[k_local, 0, :true_c].view(v_shape)
                    v_view.copy_(st["normuon_v"])
                    st["normuon_v"] = v_view

            inv_r_vec = torch.tensor(inv_r_vals, device=device, dtype=torch.float32).view(k_b, 1, 1)
            rms_scale_vec = torch.tensor(rms_vals, device=device, dtype=torch.float32).view(k_b, 1, 1)
            super_buckets.append(
                _FastSuperBucket(
                    padded_r=pad_r,
                    padded_c=pad_c,
                    x_buf=x_buf,
                    v_buf=v_buf,
                    inv_r_vec=inv_r_vec,
                    rms_scale_vec=rms_scale_vec,
                    unpack_specs=unpack_specs,
                    member_shapes=member_shapes,
                )
            )

        return _FastMuonPlan(
            device=device,
            param_ids=tuple(id(p) for p in params),
            params=list(params),
            num_exact_shapes=len(exact_shapes),
            tc_align=tc_align,
            total_padded_elems=total_padded,
            w_flat_bf16=w_flat_bf16,
            g_flat_bf16=g_flat_bf16,
            u_flat_fp32=u_flat_fp32,
            scalar_inv_bc2=scalar_inv_bc2,
            scalar_decay=scalar_decay,
            scalar_lr=scalar_lr,
            q_flat=q_flat,
            sc_flat=sc_flat,
            m_flat=m_flat,
            param_slices=param_slices,
            w_dst_views=w_dst_views,
            g_dst_views=g_dst_views,
            ns_dst_views=ns_dst_views,
            ns_src_specs=ns_src_specs,
            u_scatter_dst_views=u_scatter_dst_views,
            super_buckets=super_buckets,
        )

    def _try_step_muon_group_fast(self, group: dict[str, Any]) -> bool:
        """Execute shape-super-bucketed (and optionally torch.compile'd) Muon step.

        Returns False if the group cannot use the fast plan (e.g. spectral_balance, partial grads,
        mixed devices, or heterogeneous step counts), falling back cleanly to the eager path.
        """
        if not self.fast_muon_step or self.spectral_balance:
            return False
        params: list[torch.Tensor] = group["params"]
        if not params:
            return True

        first_dev = params[0].device
        grads: list[torch.Tensor] = []
        step_val_ref: int | None = None
        for p in params:
            if p.grad is None:
                return False
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"HybridMuonBF16Optimizer requires torch.bfloat16 parameters, got {p.dtype}. "
                    "Refusing silent dtype conversion per AGENTS.md."
                )
            if p.grad.is_sparse:
                raise RuntimeError("HybridMuonBF16Optimizer does not support sparse gradients.")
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
            g = p.grad.detach()
            grads.append(g if g.dtype == torch.bfloat16 else g.to(torch.bfloat16))

        assert step_val_ref is not None
        step_val = step_val_ref + 1
        for p in params:
            self.state[p]["step"] = step_val

        # Build or reuse persistent zero-copy plan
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
        gen = self._get_generator(first_dev) if (use_sr or self.momentum_stochastic_rounding) else None
        use_compiled = self.compile_muon_step_active and gen is None

        # 1. Single multi-tensor gather of ALL BF16 weights & gradients (2 launches total!)
        torch._foreach_copy_(plan.w_dst_views, plan.params)
        torch._foreach_copy_(plan.g_dst_views, grads)

        # 2. Single global vectorized momentum EMA + int8/bf16/fp32 state update + Nesterov
        def _run_phase1(compiled: bool) -> torch.Tensor:
            if self.momentum_dtype == "int8":
                assert plan.q_flat is not None and plan.sc_flat is not None
                if compiled and self._compiled_int8_mom_fn is not None:
                    u_fp, new_q, new_sc = self._compiled_int8_mom_fn(
                        plan.g_flat_bf16,
                        plan.q_flat,
                        plan.sc_flat,
                        block_size=bs,
                        mu=mu,
                        nesterov=self.nesterov,
                        use_state_sr=self.momentum_stochastic_rounding,
                    )
                    plan.q_flat.copy_(new_q)
                    plan.sc_flat.copy_(new_sc)
                    return u_fp
                if gen is None:
                    u_fp, new_q, new_sc = _fast_int8_momentum_nesterov_kernel(
                        plan.g_flat_bf16,
                        plan.q_flat,
                        plan.sc_flat,
                        block_size=bs,
                        mu=mu,
                        nesterov=self.nesterov,
                        use_state_sr=self.momentum_stochastic_rounding,
                    )
                    plan.q_flat.copy_(new_q)
                    plan.sc_flat.copy_(new_sc)
                    return u_fp
                # Generator-seeded eager path (unit tests with sr_seed)
                n_blk = plan.sc_flat.shape[0]
                g_fp = plan.g_flat_bf16.float()
                m_fp = (plan.q_flat.view(n_blk, bs).float() * plan.sc_flat.unsqueeze(1)).view(-1)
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
                plan.q_flat.copy_(q_f.clamp_(-127.0, 127.0).to(torch.int8).view(-1))
                plan.sc_flat.copy_(new_sc)
                return g_fp.mul(1.0 - mu).add_(m_fp, alpha=mu) if self.nesterov else m_fp

            assert plan.m_flat is not None
            is_bf16 = self.momentum_dtype == "bf16"
            if compiled and self._compiled_float_mom_fn is not None:
                u_fp, m_new = self._compiled_float_mom_fn(
                    plan.g_flat_bf16,
                    plan.m_flat,
                    mu=mu,
                    nesterov=self.nesterov,
                    momentum_is_bf16=is_bf16,
                    use_state_sr=self.momentum_stochastic_rounding,
                )
                plan.m_flat.copy_(m_new)
                return u_fp
            if gen is None:
                u_fp, m_new = _fast_float_momentum_nesterov_kernel(
                    plan.g_flat_bf16,
                    plan.m_flat,
                    mu=mu,
                    nesterov=self.nesterov,
                    momentum_is_bf16=is_bf16,
                    use_state_sr=self.momentum_stochastic_rounding,
                )
                plan.m_flat.copy_(m_new)
                return u_fp
            g_fp = plan.g_flat_bf16.float()
            m_fp = plan.m_flat.float().mul_(mu).add_(g_fp, alpha=1.0 - mu)
            if is_bf16:
                m_store = (
                    stochastic_round_fp32_to_bf16(m_fp, generator=gen)
                    if self.momentum_stochastic_rounding
                    else m_fp.to(torch.bfloat16)
                )
                plan.m_flat.copy_(m_store)
            else:
                plan.m_flat.copy_(m_fp)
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

        # 3. Gather canonical-oriented Nesterov slices into zero-padded super-buckets (1 _foreach_copy_)
        ns_src_views = [
            u_fp32[off : off + numel].view(rows, cols).t()
            if transposed
            else u_fp32[off : off + numel].view(rows, cols)
            for off, numel, rows, cols, transposed in plan.ns_src_specs
        ]
        torch._foreach_copy_(plan.ns_dst_views, ns_src_views)

        # 4. Run TensorCore-aligned baddbmm NS5 + NorMuon across ONLY ~5-7 super-buckets
        bc2 = 1.0 - (self.normuon_beta2 ** step_val)
        inv_bc2_t = plan.scalar_inv_bc2.fill_(1.0 / bc2)
        scatter_srcs: list[torch.Tensor] = []

        for sb in plan.super_buckets:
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
                    sb.x_buf,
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
            if self.normuon:
                sb.v_buf.copy_(v_new)
            for k_local, true_r, true_c, transposed in sb.unpack_specs:
                sl = scaled_ortho[k_local, :true_r, :true_c]
                scatter_srcs.append(sl.t() if transposed else sl)

        # 5. Scatter scaled orthogonal updates back into flat buffer (1 _foreach_copy_)
        torch._foreach_copy_(plan.u_scatter_dst_views, scatter_srcs)

        # 6. Single global decoupled WD + update + exact IEEE-754 BF16 SR + 1 _foreach_copy_ writeback
        decay_t = plan.scalar_decay.fill_(decay_factor)
        lr_t = plan.scalar_lr.fill_(lr)
        if use_compiled and self._compiled_wd_sr_fn is not None:
            try:
                w_new_bf16 = self._compiled_wd_sr_fn(
                    plan.w_flat_bf16,
                    plan.u_flat_fp32,
                    decay_t,
                    lr_t,
                    apply_wd=apply_wd,
                    use_sr=use_sr,
                )
            except Exception as exc:
                self.compile_muon_step_active = False
                self.compile_muon_step_fallback_reason = f"{type(exc).__name__}: {exc}"
                w_new_bf16 = _fast_wd_sr_update_kernel(
                    plan.w_flat_bf16,
                    plan.u_flat_fp32,
                    decay_t,
                    lr_t,
                    apply_wd=apply_wd,
                    use_sr=use_sr,
                )
        elif gen is None:
            w_new_bf16 = _fast_wd_sr_update_kernel(
                plan.w_flat_bf16,
                plan.u_flat_fp32,
                decay_t,
                lr_t,
                apply_wd=apply_wd,
                use_sr=use_sr,
            )
        else:
            w_fp = plan.w_flat_bf16.float()
            if apply_wd:
                w_fp.mul_(decay_factor)
            w_fp.add_(plan.u_flat_fp32, alpha=-lr)
            w_new_bf16 = (
                stochastic_round_fp32_to_bf16(w_fp, generator=gen)
                if use_sr
                else w_fp.to(torch.bfloat16)
            )

        w_out_views = [
            w_new_bf16[off : off + numel].view(rows, cols)
            for off, numel, rows, cols in plan.param_slices
        ]
        torch._foreach_copy_(plan.params, w_out_views)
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

        # Group active 2D matrices by (device, shape, step_val) for shape-batched torch.bmm NS5
        buckets: dict[tuple[torch.device, tuple[int, int], int], list[torch.Tensor]] = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.dtype != torch.bfloat16:
                raise TypeError(
                    f"HybridMuonBF16Optimizer requires torch.bfloat16 parameters, got {p.dtype}. "
                    "Refusing silent dtype conversion per AGENTS.md."
                )
            if p.grad.is_sparse:
                raise RuntimeError("HybridMuonBF16Optimizer does not support sparse gradients.")
            if p.ndim != 2:
                raise ValueError(
                    f"Muon parameter must be 2D, got shape {tuple(p.shape)}."
                )
            state = self._init_muon_state(p)
            state["step"] += 1
            step_val = int(state["step"])
            shape_key = (int(p.shape[0]), int(p.shape[1]))
            buckets.setdefault((p.device, shape_key, step_val), []).append(p)

        paired_ids: set[int] = set()
        if self.spectral_balance and self._lowrank_pairs:
            for p_a, p_b in self._lowrank_pairs:
                paired_ids.add(id(p_a))
                paired_ids.add(id(p_b))
        deferred_fp32: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for (device, (rows, cols), step_val), plist in buckets.items():
            gen = self._get_generator(device) if (use_sr or self.momentum_stochastic_rounding) else None
            ns_dtype = self._resolve_ns_dtype(device)

            # Stack gradients & weights for shape-batched execution (zero CPU-GPU syncs!)
            g_batch = torch.stack([p.grad.detach().float() for p in plist], dim=0)  # (K, m, n)
            w_batch = torch.stack([p.detach().float() for p in plist], dim=0)       # (K, m, n)
            states = [self.state[p] for p in plist]

            # 1. Momentum EMA update (+ optional int8/bf16 state quant with SR)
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
                torch._foreach_copy_([st["exp_avg_scale"] for st in states], list(sc_out.unbind(0)))
            elif self.momentum_dtype == "bf16":
                m_fp32 = torch.stack([st["exp_avg"].float() for st in states], dim=0)
                m_fp32.mul_(mu).add_(g_batch, alpha=one_minus_mu)
                if self.momentum_stochastic_rounding:
                    m_bf16 = stochastic_round_fp32_to_bf16(m_fp32, generator=gen)
                else:
                    m_bf16 = m_fp32.to(torch.bfloat16)
                torch._foreach_copy_([st["exp_avg"] for st in states], list(m_bf16.unbind(0)))
            else:
                m_fp32 = torch.stack([st["exp_avg"] for st in states], dim=0)
                m_fp32.mul_(mu).add_(g_batch, alpha=one_minus_mu)
                torch._foreach_copy_([st["exp_avg"] for st in states], list(m_fp32.unbind(0)))

            # 2. Nesterov lookahead direction (exact (1-mu)*g + mu*M_t, invariant under NS norm)
            if self.nesterov:
                u_fp32 = g_batch.mul(one_minus_mu).add_(m_fp32, alpha=mu)
            else:
                u_fp32 = m_fp32

            # 3. Batched 5-step quintic Newton-Schulz orthogonalization
            ortho_fp32 = newton_schulz_5(
                u_fp32,
                steps=self.ns_steps,
                eps=self.ns_eps,
                ns_dtype=ns_dtype,
            )

            # 4. Optional NorMuon long-axis neuron-wise second-moment adaptation
            if self.normuon:
                reduce_dim = -1 if rows >= cols else -2
                s_batch = ortho_fp32.square().mean(dim=reduce_dim, keepdim=True)
                v_batch = torch.stack([st["normuon_v"] for st in states], dim=0)
                v_batch.mul_(self.normuon_beta2).add_(s_batch, alpha=1.0 - self.normuon_beta2)
                torch._foreach_copy_([st["normuon_v"] for st in states], list(v_batch.unbind(0)))

                bc2 = 1.0 - (self.normuon_beta2 ** step_val)
                v_hat = v_batch / bc2
                orig_norm = ortho_fp32.flatten(1).norm(dim=1).view(-1, 1, 1)
                scaled_o = ortho_fp32 / (v_hat.sqrt() + self.normuon_eps)
                new_norm = scaled_o.flatten(1).norm(dim=1).view(-1, 1, 1)
                ortho_fp32 = scaled_o * (orig_norm / new_norm.clamp(min=1e-12))

            # 5. Moonlight RMS-matched scaling + decoupled weight decay in FP32
            step_scale = lr * muon_rms_scale(rows, cols, rms_target=self.rms_scale)
            if weight_decay != 0.0:
                w_batch.mul_(decay_factor)
            w_batch.add_(ortho_fp32, alpha=-step_scale)

            # 6. Write back to BF16 master weights via exact IEEE-754 SR (or defer paired LowRank)
            if self.spectral_balance and paired_ids:
                imm_params: list[torch.Tensor] = []
                imm_vals: list[torch.Tensor] = []
                for p, w_i in zip(plist, w_batch.unbind(0)):
                    if id(p) in paired_ids:
                        deferred_fp32[id(p)] = (p, w_i)
                    else:
                        imm_params.append(p)
                        imm_vals.append(w_i)
                if imm_params:
                    imm_stack = torch.stack(imm_vals, dim=0)
                    w_bf16 = (
                        stochastic_round_fp32_to_bf16(imm_stack, generator=gen)
                        if use_sr
                        else imm_stack.to(torch.bfloat16)
                    )
                    torch._foreach_copy_(imm_params, list(w_bf16.unbind(0)))
            else:
                w_bf16 = (
                    stochastic_round_fp32_to_bf16(w_batch, generator=gen)
                    if use_sr
                    else w_batch.to(torch.bfloat16)
                )
                torch._foreach_copy_(plist, list(w_bf16.unbind(0)))

        # Finalize Balanced-Factor LowRankBitLinear pairs with a single IEEE-754 SR writeback
        if deferred_fp32:
            if lr > 0.0:
                self._apply_spectral_balance_pairs(deferred_fp32)
            # Group by device for deterministic generator & batched copy
            by_dev: dict[torch.device, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            for p, w_fp32 in deferred_fp32.values():
                by_dev.setdefault(p.device, []).append((p, w_fp32))
            for device, items in by_dev.items():
                gen = self._get_generator(device) if use_sr else None
                dsts: list[torch.Tensor] = []
                srcs: list[torch.Tensor] = []
                for p, w_fp32 in items:
                    dsts.append(p)
                    srcs.append(
                        stochastic_round_fp32_to_bf16(w_fp32, generator=gen)
                        if use_sr
                        else w_fp32.to(torch.bfloat16)
                    )
                torch._foreach_copy_(dsts, srcs)

    @torch.no_grad()
    def step(self, closure: Any | None = None) -> torch.Tensor | None:
        """Perform a single hybrid Muon + BF16MasterAdamW optimization step."""
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("use_muon", False):
                self._step_muon_group(group)
            elif self._adamw is not None:
                # Sync LR / hyperparameters modified by external schedulers (e.g. LambdaLR)
                ag = self._adamw.param_groups[0]
                ag["lr"] = float(group["lr"])
                ag["weight_decay"] = float(group["weight_decay"])
                ag["betas"] = group["betas"]
                ag["eps"] = float(group["eps"])
                self._adamw.step()

        return loss


# ---------------------------------------------------------------------------
# Scientific Diagnostics: Effective Singular-Value Rank, Ternary Sparsity & Balance
# ---------------------------------------------------------------------------

@torch.no_grad()
def _ternary_codes_and_scale(
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    is_binary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize master weights to exact ternary {-1, 0, +1} (or binary) codes + absmean scale."""
    w_fp32 = weight.detach().float()
    scale = w_fp32.abs().mean().clamp(min=eps)
    if is_binary:
        codes = torch.where(w_fp32 >= 0.0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32))
    else:
        codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)
    return codes, scale


@torch.no_grad()
def effective_singular_rank(matrix: torch.Tensor) -> tuple[float, float, float]:
    """Compute exact Shannon entropy effective rank ``exp(H(sigma))`` and condition number.

    Args:
        matrix: 2D tensor of shape ``(m, n)``.

    Returns:
        ``(erank, rank_utilization, condition_number)`` where:
        - ``erank = exp(-sum_i p_i ln p_i)`` with ``p_i = sigma_i / sum_j sigma_j``, in ``[0, min(m, n)]``.
        - ``rank_utilization = erank / min(m, n)`` in ``[0, 1]``.
        - ``condition_number = sigma_max / (sigma_min + 1e-12)``.
    """
    if matrix.ndim != 2:
        raise ValueError(f"effective_singular_rank expects 2D tensor, got {tuple(matrix.shape)}.")
    r_max = min(int(matrix.shape[0]), int(matrix.shape[1]))
    if r_max == 0:
        return 0.0, 0.0, 0.0

    sv = torch.linalg.svdvals(matrix.detach().float())
    sv_sum = float(sv.sum().item())
    if not math.isfinite(sv_sum) or sv_sum <= 1e-12:
        return 0.0, 0.0, float("inf")

    p = sv / sv_sum
    p_pos = p[p > 1e-12]
    entropy = float(-(p_pos * p_pos.log()).sum().item())
    erank = math.exp(max(0.0, entropy))
    util = min(1.0, erank / float(r_max))
    cond = float(sv[0].item()) / max(float(sv[-1].item()), 1e-12)
    return erank, util, cond


@torch.no_grad()
def _composed_lowrank_product_util(codes_a: torch.Tensor, codes_b: torch.Tensor) -> float:
    """Compute normalized effective rank of composed ternary product ``codes_b @ codes_a`` via thin QR.

    Because ``codes_b`` is ``(out, r)`` and ``codes_a`` is ``(r, in)``, letting
    ``Q_b, R_b = qr(codes_b)`` and ``Q_a, R_a = qr(codes_a.T)`` yields the exact singular values
    of ``codes_b @ codes_a`` from the tiny ``(r, r)`` matrix ``R_b @ R_a.T``.
    """
    r = int(codes_a.shape[0])
    if r == 0:
        return 0.0
    _, r_b = torch.linalg.qr(codes_b.float(), mode="reduced")
    _, r_a = torch.linalg.qr(codes_a.float().transpose(0, 1), mode="reduced")
    core = r_b @ r_a.transpose(0, 1)  # (r, r)
    _, util, _ = effective_singular_rank(core)
    return util


@torch.no_grad()
def collect_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect Low-Rank Collapse, ternary sparsity, and factor-balance diagnostics on ``model``.

    Strictly read-only (never mutates parameters, caches, or ``state_dict``).
    """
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
    log_absmean_ratios: list[float] = []
    channel_rms_cvs: list[float] = []
    dead_ranks = 0
    total_ranks = 0

    bl_erank_list: list[float] = []
    bl_util_list: list[float] = []
    bl_frac_zero_list: list[float] = []

    for mod in model.modules():
        if isinstance(mod, LowRankBitLinear):
            wa = mod.weight_a.detach().float()
            wb = mod.weight_b.detach().float()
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

            # Dead rank channels: rows of ternary W_a or cols of ternary W_b that collapse to all 0
            row_dead_a = (codes_a.abs().sum(dim=1) == 0.0)
            col_dead_b = (codes_b.abs().sum(dim=0) == 0.0)
            dead_ranks += int((row_dead_a | col_dead_b).sum().item())
            total_ranks += int(wa.shape[0])

            # Frobenius & absmean balance ratios
            frob_a = float(wa.norm().item())
            frob_b = float(wb.norm().item())
            frob_ratios.append(frob_a / max(frob_b, 1e-12))

            sa_val = float(sa.item())
            sb_val = float(sb.item())
            ratio_ab = sa_val / max(sb_val, 1e-12)
            absmean_ratios.append(ratio_ab)
            log_absmean_ratios.append(math.log(max(ratio_ab, 1e-12)))

            # Per-rank bottleneck channel RMS coefficient of variation (std / mean)
            row_rms_a = wa.square().mean(dim=1).sqrt()
            col_rms_b = wb.square().mean(dim=0).sqrt()
            cv_a = float((row_rms_a.std(unbiased=False) / row_rms_a.mean().clamp(min=1e-12)).item())
            cv_b = float((col_rms_b.std(unbiased=False) / col_rms_b.mean().clamp(min=1e-12)).item())
            channel_rms_cvs.append(0.5 * (cv_a + cv_b))

        elif isinstance(mod, BitLinear):
            is_bin = mod.mode == "1bit"
            codes, _ = _ternary_codes_and_scale(mod.weight, eps=mod.eps, is_binary=is_bin)
            ew, uw, _ = effective_singular_rank(codes)
            bl_erank_list.append(ew)
            bl_util_list.append(uw)
            bl_frac_zero_list.append(float((codes == 0.0).float().mean().item()))

    def _mean(vals: list[float]) -> float:
        return float(sum(vals) / len(vals)) if vals else 0.0

    def _std(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        m = sum(vals) / len(vals)
        return float(math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals)))

    def _median(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        mid = len(s) // 2
        if len(s) % 2 == 1:
            return float(s[mid])
        return float(0.5 * (s[mid - 1] + s[mid]))

    all_utils = util_a_list + util_b_list
    all_frac_zero = frac_zero_a_list + frac_zero_b_list + bl_frac_zero_list

    return {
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
        "lowrank_frob_ratio_std": _std(frob_ratios),
        "lowrank_absmean_ratio_mean": _mean(absmean_ratios),
        "lowrank_absmean_ratio_log_std": _std(log_absmean_ratios),
        "lowrank_channel_rms_cv_mean": _mean(channel_rms_cvs),
        "lowrank_cond_a_median": _median(cond_a_list),
        "lowrank_cond_b_median": _median(cond_b_list),
    }


# ---------------------------------------------------------------------------
# Strictly Isolated Experiment Builders (ExperimentSpec Contract)
# ---------------------------------------------------------------------------

def _noop_patch_model(
    model: nn.Module,
    cfg: Any | None = None,
    *,
    mode_tag: str,
    momentum_dtype: Literal["fp32", "bf16", "int8"],
    normuon: bool,
) -> dict[str, Any]:
    """Read-only model metadata report (zero mutations, zero state_dict changes, 0 inference bytes)."""
    muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
    adamw_state_dtype = (
        str(cfg.precision.optimizer_state_dtype)
        if (cfg is not None and hasattr(cfg, "precision"))
        else "int8"
    )
    block_size = (
        int(cfg.precision.optimizer_state_block_size)
        if (cfg is not None and hasattr(cfg, "precision"))
        else 256
    )
    mem = estimate_hybrid_muon_bytes_per_param(
        model,
        momentum_dtype=momentum_dtype,
        normuon=normuon,
        adamw_state_dtype=adamw_state_dtype,
        block_size=block_size,
    )
    return {
        "muon_variant": mode_tag,
        "muon_param_tensors": len(muon_params),
        "adamw_param_tensors": len(adamw_params),
        "lowrank_pairs": len(lowrank_pairs),
        "extra_inference_bytes": 0,
        **mem,
    }


def _build_muon_optimizer_from_cfg(
    model: nn.Module,
    cfg: Any,
    *,
    momentum_dtype: Literal["fp32", "bf16", "int8"],
    momentum_stochastic_rounding: bool,
    normuon: bool,
    spectral_balance: bool,
    fast_muon_step: bool = False,
    compile_muon_step: bool = False,
    compile_backend: Any | None = None,
    sr_seed: int | None = None,
) -> HybridMuonBF16Optimizer:
    """Build HybridMuonBF16Optimizer reading exact hyperparameters from TrainExperimentConfig."""
    master_dtype = str(cfg.precision.master_dtype)
    if master_dtype != "bf16":
        raise RuntimeError(
            f"Spur B Muon-QAT requires precision.master_dtype='bf16', got '{master_dtype}'. "
            "Refusing silent precision fallback per AGENTS.md."
        )

    muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
    return HybridMuonBF16Optimizer(
        muon_params=muon_params,
        adamw_params=adamw_params,
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
        betas=tuple(float(b) for b in cfg.training.betas),  # type: ignore[arg-type]
        muon_momentum=0.95,
        nesterov=True,
        ns_steps=5,
        ns_eps=1e-7,
        ns_dtype="auto",
        rms_scale=0.2,
        stochastic_rounding=bool(cfg.precision.stochastic_rounding),
        momentum_dtype=momentum_dtype,
        momentum_block_size=int(cfg.precision.optimizer_state_block_size),
        momentum_stochastic_rounding=momentum_stochastic_rounding,
        normuon=normuon,
        normuon_beta2=0.95,
        normuon_eps=1e-7,
        spectral_balance=spectral_balance,
        lowrank_pairs=lowrank_pairs,
        balance_scale_alpha=0.25,
        balance_rank_alpha=0.05,
        adamw_state_dtype=str(cfg.precision.optimizer_state_dtype),  # type: ignore[arg-type]
        adamw_state_block_size=int(cfg.precision.optimizer_state_block_size),
        adamw_state_stochastic_rounding=bool(cfg.precision.optimizer_state_stochastic_rounding),
        adamw_compile_step=bool(getattr(cfg.training, "torch_compile", False)),
        fast_muon_step=fast_muon_step,
        compile_muon_step=compile_muon_step,
        compile_backend=compile_backend,
        sr_seed=sr_seed,
    )


def build_b2_normuon_optimizer(
    model: nn.Module,
    cfg: Any,
    *,
    fast_muon_step: bool = True,
    compile_muon_step: bool = False,
    compile_backend: Any | None = None,
    sr_seed: int | None = None,
) -> HybridMuonBF16Optimizer:
    """Build Round-3 fast/compiled ``b2_normuon_int8_sr`` optimizer with exact b2 hyperparameters."""
    return _build_muon_optimizer_from_cfg(
        model,
        cfg,
        momentum_dtype="int8",
        momentum_stochastic_rounding=True,
        normuon=True,
        spectral_balance=False,
        fast_muon_step=fast_muon_step,
        compile_muon_step=compile_muon_step,
        compile_backend=compile_backend,
        sr_seed=sr_seed,
    )


def get_experiments() -> dict[str, Any]:
    """Return all strictly isolated Spur B (Muon-QAT) ExperimentSpecs keyed by experiment name."""
    specs = [
        _make_experiment_spec(
            name="b1_muon_bf16_sr",
            track="B",
            description=(
                "Core Muon-QAT (ISOLATED): Nesterov Muon + 5-step quintic NS + Moonlight "
                "0.2*sqrt(max(m,n)) scaling + decoupled WD + exact IEEE-754 BF16 SR strictly "
                "on 2D LowRankBitLinear/BitLinear weights; exact baseline BF16MasterAdamW "
                "(int8+SR+m_sr) on all other params (0 extra inference bytes)."
            ),
            patch_model=lambda model, cfg=None: _noop_patch_model(
                model, cfg, mode_tag="b1_muon_bf16_sr", momentum_dtype="fp32", normuon=False
            ),
            build_optimizer=lambda model, cfg: _build_muon_optimizer_from_cfg(
                model,
                cfg,
                momentum_dtype="fp32",
                momentum_stochastic_rounding=False,
                normuon=False,
                spectral_balance=False,
            ),
            compute_loss=None,
            collect_diagnostics=collect_diagnostics,
        ),
        _make_experiment_spec(
            name="b2_normuon_int8_sr",
            track="B",
            description=(
                "Quantized 8-Bit NorMuon-QAT (ISOLATED): Muon NS5 + long-axis neuron-wise "
                "second-moment scaling (NorMuon) + block-wise int8+SR momentum (~5.04 B/param "
                "static on Muon weights, lower than 8-bit AdamW) + exact IEEE-754 BF16 SR "
                "(0 extra inference bytes)."
            ),
            patch_model=lambda model, cfg=None: _noop_patch_model(
                model, cfg, mode_tag="b2_normuon_int8_sr", momentum_dtype="int8", normuon=True
            ),
            build_optimizer=lambda model, cfg: _build_muon_optimizer_from_cfg(
                model,
                cfg,
                momentum_dtype="int8",
                momentum_stochastic_rounding=True,
                normuon=True,
                spectral_balance=False,
            ),
            compute_loss=None,
            collect_diagnostics=collect_diagnostics,
        ),
        _make_experiment_spec(
            name="b3_muon_spectral_balance",
            track="B",
            description=(
                "Balanced-Factor Muon-QAT (ISOLATED delta vs b1): Core Muon-QAT plus "
                "gauge-invariant absmean scale alignment (W_a -> W_b via mid_norm invariance) "
                "and soft per-rank bottleneck channel RMS balancing to keep all r dimensions "
                "above the per-tensor ternary dead-zone (0 extra inference bytes)."
            ),
            patch_model=lambda model, cfg=None: _noop_patch_model(
                model,
                cfg,
                mode_tag="b3_muon_spectral_balance",
                momentum_dtype="fp32",
                normuon=False,
            ),
            build_optimizer=lambda model, cfg: _build_muon_optimizer_from_cfg(
                model,
                cfg,
                momentum_dtype="fp32",
                momentum_stochastic_rounding=False,
                normuon=False,
                spectral_balance=True,
            ),
            compute_loss=None,
            collect_diagnostics=collect_diagnostics,
        ),
    ]
    return {spec.name: spec for spec in specs}


EXPERIMENTS: dict[str, Any] = get_experiments()
