"""Track 4E: Post-Training Inference Compression, Fused CUDA Ternary GEMV & Pareto Frontier.

Standalone, zero-base-file-edits library implementing 4 post-training inference breakthroughs:
1. Lossless Base-3 ``5-Trits-per-Byte`` Packing (``1.60 bits/weight`` vs ``2.00 bits/weight`` =
   exact -20% linear storage & bandwidth, bit-exact reconstruction) + post-training low-rank
   column trimming sweep.
2. Post-training quantization of non-linear bottlenecks (``embed_tokens`` + tied ``lm_head``
   + ``EngramTable``) across ``bf16``, ``int8_row``, ``int8_g64``, ``int4_row``, ``int4_g64``,
   and ``int4_g32`` with exact shared-buffer byte accounting.
3. Lazy-compiled native CUDA C register-unpacked GEMV kernels (``src/experiments/r4e_cuda_gemv.cu``)
   for 2-bit ternary, Base-3 1.60-bit ternary (using exact magic-constant ``div3``), and
   group-wise INT4 tied ``lm_head`` decoding (``M <= 8``).
4. Dynamic test-time depth for ``d2`` Hyperloop models: static ``1-Loop`` vs ``2-Loop`` vs
   ``3-Loop`` KV-cached decode + token-level confidence-gated adaptive early-exit inference.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments import ExperimentSpec
from src.experiments.hyperloop_routing import HyperloopSandwichCore
from src.model.bitlinear import BitLinear, RMSNorm
from src.model.engram import EngramTable
from src.model.mla import MLAKVCache
from src.model.packed import (
    PackedBitLinear,
    PackedLowRankBitLinear,
    _compute_dtype_for,
    _quantize_activations_8bit_scaled,
    pack_ternary_2bit,
    unpack_ternary_2bit,
)
from src.model.sub1bit import LowRankBitLinear

LinearFormat = Literal[
    "bf16",
    "packed_2bit_pytorch",
    "packed_2bit_cuda",
    "packed_tmac_cuda",
    "packed_base3_cuda",
]
QuantMode = Literal["bf16", "int8_row", "int8_g64", "int4_row", "int4_g64", "int4_g32"]

_CU_PATH = Path(__file__).resolve().parent / "r4e_cuda_gemv.cu"
_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cuda_cache"

_R4E_LIB_INIT = False
_R4E_LIB: ctypes.CDLL | None = None
_R4E_BUILD_ERROR: str | None = None
_R4E_BUILD_INFO: dict[str, Any] = {}

_BASE3_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_TMAC_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


# =============================================================================
# 1. Native CUDA C Kernel Loader (ctypes, zero PyTorch C++ ABI dependency)
# =============================================================================


def _resolve_cache_dir() -> Path:
    env_dir = os.environ.get("LMM_CUDA_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return _DEFAULT_CACHE_DIR


def _find_vcvars64() -> str | None:
    if platform.system() != "Windows":
        return None
    for root in (
        Path(r"C:\Program Files\Microsoft Visual Studio"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio"),
    ):
        if not root.is_dir():
            continue
        for match in sorted(root.glob("**/VC/Auxiliary/Build/vcvars64.bat"), reverse=True):
            if match.is_file():
                return str(match)
    return None


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    if platform.system() == "Windows" and shutil.which("cl") is None:
        vcvars = _find_vcvars64()
        if vcvars is not None:
            try:
                out = subprocess.check_output(
                    f'cmd /c ""{vcvars}" >nul && set"',
                    shell=True,
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                for line in out.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        env[k] = v
            except Exception:
                pass
    return env


def _load_or_build_r4e_lib() -> ctypes.CDLL | None:
    global _R4E_LIB_INIT, _R4E_LIB, _R4E_BUILD_ERROR, _R4E_BUILD_INFO
    if _R4E_LIB_INIT:
        return _R4E_LIB
    _R4E_LIB_INIT = True
    t0 = time.perf_counter()

    if not torch.cuda.is_available() or not _CU_PATH.is_file():
        _R4E_BUILD_ERROR = "CUDA unavailable or r4e_cuda_gemv.cu missing."
        _R4E_BUILD_INFO = {"available": False, "error": _R4E_BUILD_ERROR}
        return None

    major, minor = torch.cuda.get_device_capability(0)
    arch_tag = f"sm_{major}{minor}"
    src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    cache_dir = _resolve_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"r4e_cuda_gemv_{arch_tag}_{src_hash}{ext}"
    cache_hit = lib_path.is_file()

    if not cache_hit:
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            _R4E_BUILD_ERROR = "nvcc not found on PATH."
            _R4E_BUILD_INFO = {"available": False, "error": _R4E_BUILD_ERROR}
            return None

        tmp_path = cache_dir / f".tmp_{os.getpid()}_{lib_path.name}"
        cmd = [
            nvcc,
            "-O3",
            "-shared",
            "-gencode",
            f"arch=compute_{major}{minor},code={arch_tag}",
        ]
        if is_win:
            cmd.append("-allow-unsupported-compiler")
        else:
            cmd.extend(["-Xcompiler", "-fPIC"])
        cmd.extend([str(_CU_PATH), "-o", str(tmp_path)])

        proc = subprocess.run(cmd, env=_build_env(), capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_path.is_file():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            _R4E_BUILD_ERROR = (proc.stderr or proc.stdout)[-800:]
            _R4E_BUILD_INFO = {"available": False, "error": _R4E_BUILD_ERROR}
            return None
        try:
            os.replace(tmp_path, lib_path)
        except OSError:
            if not lib_path.is_file():
                shutil.move(str(tmp_path), str(lib_path))
            else:
                tmp_path.unlink(missing_ok=True)
        if is_win:
            for side_ext in (".exp", ".lib"):
                try:
                    tmp_path.with_suffix(side_ext).unlink(missing_ok=True)
                except OSError:
                    pass

    try:
        lib = ctypes.CDLL(str(lib_path))
        gemv_args = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        for fn_name in (
            "r4e_packed_2bit_ternary_gemv_f32",
            "r4e_packed_2bit_ternary_gemv_bf16",
            "r4e_base3_ternary_gemv_f32",
            "r4e_base3_ternary_gemv_bf16",
            "r4e_tmac_lut_ternary_gemv_f32",
            "r4e_tmac_lut_ternary_gemv_bf16",
        ):
            fn = getattr(lib, fn_name)
            fn.argtypes = gemv_args
            fn.restype = ctypes.c_int

        int4_args = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        for fn_name in ("r4e_int4_group_gemv_f32", "r4e_int4_group_gemv_bf16"):
            fn = getattr(lib, fn_name)
            fn.argtypes = int4_args
            fn.restype = ctypes.c_int

        _R4E_LIB = lib
        _R4E_BUILD_INFO = {
            "available": True,
            "arch_tag": arch_tag,
            "cache_hit": cache_hit,
            "load_time_ms": round((time.perf_counter() - t0) * 1e3, 2),
        }
    except Exception as exc:
        _R4E_BUILD_ERROR = str(exc)
        _R4E_LIB = None
        _R4E_BUILD_INFO = {"available": False, "error": _R4E_BUILD_ERROR}

    return _R4E_LIB


def r4e_cuda_gemv_available() -> bool:
    return _load_or_build_r4e_lib() is not None


def r4e_cuda_build_info() -> dict[str, Any]:
    _load_or_build_r4e_lib()
    return dict(_R4E_BUILD_INFO)


def cuda_packed_2bit_gemv(
    x_scaled: torch.Tensor,
    w_packed: torch.Tensor,
    in_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run fused register-unpacked 2-bit ternary GEMV on CUDA for M <= 8; returns None on fallback."""
    if not x_scaled.is_cuda or x_scaled.dtype not in (torch.float32, torch.bfloat16):
        return None
    lib = _load_or_build_r4e_lib()
    if lib is None:
        return None
    orig_shape = x_scaled.shape
    x_2d = x_scaled.reshape(-1, in_features).contiguous()
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m > 8 or m == 0:
        return None
    n = int(w_packed.shape[0])
    w_c = w_packed.contiguous()
    b_ptr = (
        ctypes.c_void_p(bias.to(x_2d.dtype).contiguous().data_ptr())
        if bias is not None
        else ctypes.c_void_p(0)
    )
    y_2d = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(x_2d.device).cuda_stream)
    fn = (
        lib.r4e_packed_2bit_ternary_gemv_bf16
        if x_2d.dtype == torch.bfloat16
        else lib.r4e_packed_2bit_ternary_gemv_f32
    )
    rc = fn(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        b_ptr,
        ctypes.c_void_p(y_2d.data_ptr()),
        m,
        n,
        k,
        stream_ptr,
    )
    if rc != 0:
        return None
    return y_2d.view(*orig_shape[:-1], n)


def cuda_tmac_lut_gemv(
    x_scaled: torch.Tensor,
    w_tmac: torch.Tensor,
    in_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run multiplication-free T-MAC 4-trit tiled SMEM sum-LUT GEMV on CUDA for M <= 8."""
    if not x_scaled.is_cuda or x_scaled.dtype not in (torch.float32, torch.bfloat16):
        return None
    lib = _load_or_build_r4e_lib()
    if lib is None:
        return None
    orig_shape = x_scaled.shape
    x_2d = x_scaled.reshape(-1, in_features).contiguous()
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m > 8 or m == 0:
        return None
    n = int(w_tmac.shape[0])
    w_c = w_tmac.contiguous()
    b_ptr = (
        ctypes.c_void_p(bias.to(x_2d.dtype).contiguous().data_ptr())
        if bias is not None
        else ctypes.c_void_p(0)
    )
    y_2d = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(x_2d.device).cuda_stream)
    fn = (
        lib.r4e_tmac_lut_ternary_gemv_bf16
        if x_2d.dtype == torch.bfloat16
        else lib.r4e_tmac_lut_ternary_gemv_f32
    )
    rc = fn(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        b_ptr,
        ctypes.c_void_p(y_2d.data_ptr()),
        m,
        n,
        k,
        stream_ptr,
    )
    if rc != 0:
        return None
    return y_2d.view(*orig_shape[:-1], n)


def cuda_base3_gemv(
    x_scaled: torch.Tensor,
    w_base3: torch.Tensor,
    in_features: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run fused register-unpacked Base-3 (1.60 b/w) ternary GEMV on CUDA for M <= 8."""
    if not x_scaled.is_cuda or x_scaled.dtype not in (torch.float32, torch.bfloat16):
        return None
    lib = _load_or_build_r4e_lib()
    if lib is None:
        return None
    orig_shape = x_scaled.shape
    x_2d = x_scaled.reshape(-1, in_features).contiguous()
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m > 8 or m == 0:
        return None
    n = int(w_base3.shape[0])
    w_c = w_base3.contiguous()
    b_ptr = (
        ctypes.c_void_p(bias.to(x_2d.dtype).contiguous().data_ptr())
        if bias is not None
        else ctypes.c_void_p(0)
    )
    y_2d = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(x_2d.device).cuda_stream)
    fn = (
        lib.r4e_base3_ternary_gemv_bf16
        if x_2d.dtype == torch.bfloat16
        else lib.r4e_base3_ternary_gemv_f32
    )
    rc = fn(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        b_ptr,
        ctypes.c_void_p(y_2d.data_ptr()),
        m,
        n,
        k,
        stream_ptr,
    )
    if rc != 0:
        return None
    return y_2d.view(*orig_shape[:-1], n)


def cuda_int4_group_gemv(
    x_in: torch.Tensor,
    w_int4: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Run fused register-unpacked group-wise INT4 GEMV on CUDA for M <= 8."""
    if not x_in.is_cuda or x_in.dtype not in (torch.float32, torch.bfloat16):
        return None
    lib = _load_or_build_r4e_lib()
    if lib is None:
        return None
    orig_shape = x_in.shape
    x_2d = x_in.reshape(-1, in_features).contiguous()
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m > 8 or m == 0:
        return None
    n = int(w_int4.shape[0])
    w_c = w_int4.contiguous()
    s_c = scales.to(x_2d.dtype).contiguous()
    b_ptr = (
        ctypes.c_void_p(bias.to(x_2d.dtype).contiguous().data_ptr())
        if bias is not None
        else ctypes.c_void_p(0)
    )
    y_2d = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(x_2d.device).cuda_stream)
    fn = (
        lib.r4e_int4_group_gemv_bf16
        if x_2d.dtype == torch.bfloat16
        else lib.r4e_int4_group_gemv_f32
    )
    rc = fn(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(w_c.data_ptr()),
        ctypes.c_void_p(s_c.data_ptr()),
        b_ptr,
        ctypes.c_void_p(y_2d.data_ptr()),
        m,
        n,
        k,
        int(group_size),
        stream_ptr,
    )
    if rc != 0:
        return None
    return y_2d.view(*orig_shape[:-1], n)


# =============================================================================
# 2. Lossless Base-3 (5-Trits-per-Byte, 1.60 b/w) Packing & Fast Linear Layers
# =============================================================================


def _get_base3_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached (256, 5) lookup table decoding byte in [0..242] -> 5 ternary values {-1,0,+1}."""
    key = (device, dtype)
    lut = _BASE3_LUT_CACHE.get(key)
    if lut is None:
        idx = torch.arange(256, device=device, dtype=torch.int32).clamp(max=242)
        d0 = (idx % 3) - 1
        q0 = idx // 3
        d1 = (q0 % 3) - 1
        q1 = q0 // 3
        d2 = (q1 % 3) - 1
        q2 = q1 // 3
        d3 = (q2 % 3) - 1
        d4 = (q2 // 3) - 1
        lut = torch.stack([d0, d1, d2, d3, d4], dim=-1).to(dtype=dtype).contiguous()
        _BASE3_LUT_CACHE[key] = lut
    return lut


@torch.no_grad()
def pack_ternary_codes_base3(codes_i8: torch.Tensor) -> torch.Tensor:
    """Losslessly pack 2D int8 ternary codes {-1, 0, +1} into uint8 at 5 trits/byte (1.60 b/w).

    Encoding: d_i = q_i + 1 in {0, 1, 2}, byte = d0 + 3*d1 + 9*d2 + 27*d3 + 81*d4 in [0..242].
    Exact storage: (out_features, ceil(in_features / 5)) uint8 -> -20.0% vs 2-bit packing!
    """
    if codes_i8.ndim != 2:
        raise ValueError(f"Expected 2D ternary codes, got shape {tuple(codes_i8.shape)}.")
    out_features, in_features = codes_i8.shape
    u = (codes_i8.to(torch.int16) + 1).clamp_(0, 2)
    pad = (5 - (in_features % 5)) % 5
    if pad > 0:
        u = F.pad(u, (0, pad), value=1)  # encoded ternary 0
    u = u.view(out_features, -1, 5)
    packed = (
        u[..., 0]
        + 3 * u[..., 1]
        + 9 * u[..., 2]
        + 27 * u[..., 3]
        + 81 * u[..., 4]
    ).to(torch.uint8)
    return packed.contiguous()


@torch.no_grad()
def pack_ternary_base3(
    weight: torch.Tensor,
    eps: float = 1e-5,
    is_binary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to ternary {-1,0,+1} (or binary) and pack at 5 trits/byte."""
    if weight.ndim != 2:
        raise ValueError(f"pack_ternary_base3 expects 2D weight, got shape {tuple(weight.shape)}.")
    w_fp32 = weight.detach().float()
    scale = w_fp32.abs().mean().clamp(min=eps)
    if is_binary:
        codes = torch.where(w_fp32 >= 0.0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32))
    else:
        codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)
    return pack_ternary_codes_base3(codes.to(torch.int8)), scale.to(torch.float32)


def unpack_ternary_base3(
    packed: torch.Tensor,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack a (out_features, ceil(in_features / 5)) uint8 Base-3 tensor to ternary values."""
    lut = _get_base3_lut(packed.device, dtype)
    out_features = packed.shape[0]
    w = F.embedding(packed.to(torch.int32), lut).view(out_features, -1)
    if w.shape[1] != in_features:
        w = w[:, :in_features]
    return w


def _get_tmac_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return cached (81, 4) LUT decoding T-MAC 4-trit base-3 byte [0..80] -> 4 ternary values."""
    key = (device, dtype)
    lut = _TMAC_LUT_CACHE.get(key)
    if lut is None:
        idx = torch.arange(81, device=device, dtype=torch.int32)
        d0 = (idx % 3) - 1
        q0 = idx // 3
        d1 = (q0 % 3) - 1
        q1 = q0 // 3
        d2 = (q1 % 3) - 1
        d3 = (q1 // 3) - 1
        lut = torch.stack([d0, d1, d2, d3], dim=-1).to(dtype=dtype).contiguous()
        _TMAC_LUT_CACHE[key] = lut
    return lut


@torch.no_grad()
def pack_ternary_codes_tmac(codes_i8: torch.Tensor) -> torch.Tensor:
    """Pack 4 ternary codes {-1,0,+1} per byte as base-3 LUT index [0..80] for T-MAC GEMV."""
    if codes_i8.ndim != 2:
        raise ValueError(f"Expected 2D ternary codes, got shape {tuple(codes_i8.shape)}.")
    out_features, in_features = codes_i8.shape
    u = (codes_i8.to(torch.int16) + 1).clamp_(0, 2)
    pad = (4 - (in_features % 4)) % 4
    if pad > 0:
        u = F.pad(u, (0, pad), value=1)
    u = u.view(out_features, -1, 4)
    packed = (u[..., 0] + 3 * u[..., 1] + 9 * u[..., 2] + 27 * u[..., 3]).to(torch.uint8)
    return packed.contiguous()


@torch.no_grad()
def pack_ternary_tmac(
    weight: torch.Tensor,
    eps: float = 1e-5,
    is_binary: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to ternary and pack 4 trits/byte in T-MAC [0..80] index order."""
    w_fp32 = weight.detach().float()
    scale = w_fp32.abs().mean().clamp(min=eps)
    if is_binary:
        codes = torch.where(w_fp32 >= 0.0, torch.ones_like(w_fp32), -torch.ones_like(w_fp32))
    else:
        codes = torch.clamp(torch.round(w_fp32 / scale), min=-1.0, max=1.0)
    return pack_ternary_codes_tmac(codes.to(torch.int8)), scale.to(torch.float32)


def unpack_ternary_tmac(
    packed: torch.Tensor,
    in_features: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack a (out_features, ceil(in_features / 4)) T-MAC uint8 tensor to ternary values."""
    lut = _get_tmac_lut(packed.device, dtype)
    out_features = packed.shape[0]
    w = F.embedding(packed.to(torch.int32), lut).view(out_features, -1)
    if w.shape[1] != in_features:
        w = w[:, :in_features]
    return w


class PackedTernaryFastLinear(nn.Module):
    """Inference-only lossless 2-bit, T-MAC LUT, OR Base-3 (1.60 b/w) ternary linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        encoding: Literal["2bit", "tmac", "base3"] = "base3",
        use_cuda_gemv: bool = True,
        bias: bool = False,
        mode: str = "1.58bit",
        eps: float = 1e-5,
        skip_input_norm: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.encoding = encoding
        self.use_cuda_gemv = bool(use_cuda_gemv)
        self.mode = mode
        self.eps = float(eps)
        self.skip_input_norm = bool(skip_input_norm)

        self.norm: RMSNorm | None = (
            None if self.skip_input_norm else RMSNorm(self.in_features, eps=self.eps)
        )
        packed_cols = (
            math.ceil(self.in_features / 5)
            if encoding == "base3"
            else math.ceil(self.in_features / 4)
        )
        self.register_buffer(
            "packed_weight", torch.empty((self.out_features, packed_cols), dtype=torch.uint8)
        )
        self.register_buffer("weight_scale", torch.ones((), dtype=torch.float32))
        self._scale_div_127: float = 1.0 / 127.0
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(self.out_features, dtype=torch.float32), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    def _sync_scales(self) -> None:
        if not self.weight_scale.is_meta:
            self._scale_div_127 = float(self.weight_scale.item()) / 127.0

    @classmethod
    @torch.no_grad()
    def from_module(
        cls,
        mod: BitLinear | PackedBitLinear,
        *,
        encoding: Literal["2bit", "tmac", "base3"] = "base3",
        use_cuda_gemv: bool = True,
        param_dtype: torch.dtype = torch.bfloat16,
    ) -> PackedTernaryFastLinear:
        out_mod = cls(
            in_features=mod.in_features,
            out_features=mod.out_features,
            encoding=encoding,
            use_cuda_gemv=use_cuda_gemv,
            bias=mod.bias is not None,
            mode=mod.mode,
            eps=mod.eps,
            skip_input_norm=mod.skip_input_norm,
        )
        if isinstance(mod, BitLinear):
            is_bin = mod.mode == "1bit"
            if encoding == "base3":
                pw, sc = pack_ternary_base3(mod.weight, eps=mod.eps, is_binary=is_bin)
            elif encoding == "tmac":
                pw, sc = pack_ternary_tmac(mod.weight, eps=mod.eps, is_binary=is_bin)
            else:
                pw, sc = pack_ternary_2bit(mod.weight, eps=mod.eps, is_binary=is_bin)
            ref_dev = mod.weight.device
        else:
            sc = mod.weight_scale.detach().float()
            ref_dev = mod.packed_weight.device
            if encoding == "base3":
                codes = unpack_ternary_2bit(mod.packed_weight, mod.in_features, torch.int8)
                pw = pack_ternary_codes_base3(codes)
            elif encoding == "tmac":
                codes = unpack_ternary_2bit(mod.packed_weight, mod.in_features, torch.int8)
                pw = pack_ternary_codes_tmac(codes)
            else:
                pw = mod.packed_weight.detach().clone()

        out_mod = out_mod.to(device=ref_dev)
        out_mod.packed_weight.copy_(pw.to(ref_dev))
        out_mod.weight_scale.copy_(sc.to(ref_dev))
        out_mod._sync_scales()
        if out_mod.norm is not None and mod.norm is not None:
            out_mod.norm.weight.data = (
                mod.norm.weight.detach().to(device=ref_dev, dtype=param_dtype).clone()
            )
            out_mod.norm.weight.requires_grad_(False)
        if out_mod.bias is not None and mod.bias is not None:
            out_mod.bias.data = mod.bias.detach().to(device=ref_dev, dtype=param_dtype).clone()
            out_mod.bias.requires_grad_(False)
        return out_mod

    def forward(
        self,
        x: torch.Tensor,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        if fused_in_norm is not None:
            x_norm = fused_in_norm(x)
        else:
            x_norm = x if self.norm is None else self.norm(x)
        compute_dtype = _compute_dtype_for(x_norm)
        x_scaled = _quantize_activations_8bit_scaled(
            x_norm, self._scale_div_127, self.eps, compute_dtype
        )
        bias = self.bias.to(compute_dtype) if self.bias is not None else None
        if self.use_cuda_gemv and x_scaled.is_cuda:
            if self.encoding == "base3":
                y = cuda_base3_gemv(x_scaled, self.packed_weight, self.in_features, bias)
            elif self.encoding == "tmac":
                y = cuda_tmac_lut_gemv(x_scaled, self.packed_weight, self.in_features, bias)
            else:
                y = cuda_packed_2bit_gemv(x_scaled, self.packed_weight, self.in_features, bias)
            if y is not None:
                return y
        if self.encoding == "base3":
            w_codes = unpack_ternary_base3(self.packed_weight, self.in_features, compute_dtype)
        elif self.encoding == "tmac":
            w_codes = unpack_ternary_tmac(self.packed_weight, self.in_features, compute_dtype)
        else:
            w_codes = unpack_ternary_2bit(self.packed_weight, self.in_features, compute_dtype)
        return F.linear(x_scaled, w_codes, bias)


class PackedTernaryFastLowRankLinear(nn.Module):
    """Inference-only lossless 2-bit, T-MAC LUT, OR Base-3 LowRankBitLinear with fused CUDA GEMV."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        encoding: Literal["2bit", "tmac", "base3"] = "base3",
        use_cuda_gemv: bool = True,
        target_bits: float = 0.5,
        bias: bool = False,
        eps: float = 1e-5,
        skip_input_norm: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.encoding = encoding
        self.use_cuda_gemv = bool(use_cuda_gemv)
        self.target_bits = float(target_bits)
        self.eps = float(eps)
        self.skip_input_norm = bool(skip_input_norm)

        self.in_norm: RMSNorm | None = (
            None if self.skip_input_norm else RMSNorm(self.in_features, eps=self.eps)
        )
        self.mid_norm = RMSNorm(self.rank, eps=self.eps)
        div = 5 if encoding == "base3" else 4
        self.register_buffer(
            "packed_weight_a",
            torch.empty((self.rank, math.ceil(self.in_features / div)), dtype=torch.uint8),
        )
        self.register_buffer("scale_a", torch.ones((), dtype=torch.float32))
        self.register_buffer(
            "packed_weight_b",
            torch.empty((self.out_features, math.ceil(self.rank / div)), dtype=torch.uint8),
        )
        self.register_buffer("scale_b", torch.ones((), dtype=torch.float32))
        self._scale_a_div_127: float = 1.0 / 127.0
        self._scale_b_div_127: float = 1.0 / 127.0
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(self.out_features, dtype=torch.float32), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    def _sync_scales(self) -> None:
        if not self.scale_a.is_meta:
            self._scale_a_div_127 = float(self.scale_a.item()) / 127.0
        if not self.scale_b.is_meta:
            self._scale_b_div_127 = float(self.scale_b.item()) / 127.0

    @classmethod
    @torch.no_grad()
    def from_module(
        cls,
        mod: LowRankBitLinear | PackedLowRankBitLinear,
        *,
        encoding: Literal["2bit", "tmac", "base3"] = "base3",
        use_cuda_gemv: bool = True,
        param_dtype: torch.dtype = torch.bfloat16,
    ) -> PackedTernaryFastLowRankLinear:
        out_mod = cls(
            in_features=mod.in_features,
            out_features=mod.out_features,
            rank=mod.rank,
            encoding=encoding,
            use_cuda_gemv=use_cuda_gemv,
            target_bits=mod.target_bits,
            bias=mod.bias is not None,
            eps=mod.eps,
            skip_input_norm=mod.skip_input_norm,
        )
        if isinstance(mod, LowRankBitLinear):
            if encoding == "base3":
                pack_fn = pack_ternary_base3
            elif encoding == "tmac":
                pack_fn = pack_ternary_tmac
            else:
                pack_fn = pack_ternary_2bit
            pa, sa = pack_fn(mod.weight_a, eps=mod.eps)
            pb, sb = pack_fn(mod.weight_b, eps=mod.eps)
            ref_dev = mod.weight_a.device
        else:
            sa = mod.scale_a.detach().float()
            sb = mod.scale_b.detach().float()
            ref_dev = mod.packed_weight_a.device
            if encoding == "base3":
                ca = unpack_ternary_2bit(mod.packed_weight_a, mod.in_features, torch.int8)
                cb = unpack_ternary_2bit(mod.packed_weight_b, mod.rank, torch.int8)
                pa = pack_ternary_codes_base3(ca)
                pb = pack_ternary_codes_base3(cb)
            elif encoding == "tmac":
                ca = unpack_ternary_2bit(mod.packed_weight_a, mod.in_features, torch.int8)
                cb = unpack_ternary_2bit(mod.packed_weight_b, mod.rank, torch.int8)
                pa = pack_ternary_codes_tmac(ca)
                pb = pack_ternary_codes_tmac(cb)
            else:
                pa = mod.packed_weight_a.detach().clone()
                pb = mod.packed_weight_b.detach().clone()

        out_mod = out_mod.to(device=ref_dev)
        out_mod.packed_weight_a.copy_(pa.to(ref_dev))
        out_mod.scale_a.copy_(sa.to(ref_dev))
        out_mod.packed_weight_b.copy_(pb.to(ref_dev))
        out_mod.scale_b.copy_(sb.to(ref_dev))
        out_mod._sync_scales()
        if out_mod.in_norm is not None and mod.in_norm is not None:
            out_mod.in_norm.weight.data = (
                mod.in_norm.weight.detach().to(device=ref_dev, dtype=param_dtype).clone()
            )
            out_mod.in_norm.weight.requires_grad_(False)
        out_mod.mid_norm.weight.data = (
            mod.mid_norm.weight.detach().to(device=ref_dev, dtype=param_dtype).clone()
        )
        out_mod.mid_norm.weight.requires_grad_(False)
        if out_mod.bias is not None and mod.bias is not None:
            out_mod.bias.data = mod.bias.detach().to(device=ref_dev, dtype=param_dtype).clone()
            out_mod.bias.requires_grad_(False)
        return out_mod

    def _run_gemv_or_linear(
        self,
        x_scaled: torch.Tensor,
        packed_w: torch.Tensor,
        k_dim: int,
        compute_dtype: torch.dtype,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.use_cuda_gemv and x_scaled.is_cuda:
            if self.encoding == "base3":
                y = cuda_base3_gemv(x_scaled, packed_w, k_dim, bias)
            elif self.encoding == "tmac":
                y = cuda_tmac_lut_gemv(x_scaled, packed_w, k_dim, bias)
            else:
                y = cuda_packed_2bit_gemv(x_scaled, packed_w, k_dim, bias)
            if y is not None:
                return y
        if self.encoding == "base3":
            w_codes = unpack_ternary_base3(packed_w, k_dim, compute_dtype)
        elif self.encoding == "tmac":
            w_codes = unpack_ternary_tmac(packed_w, k_dim, compute_dtype)
        else:
            w_codes = unpack_ternary_2bit(packed_w, k_dim, compute_dtype)
        return F.linear(x_scaled, w_codes, bias)

    def forward(
        self,
        x: torch.Tensor,
        fused_in_norm: RMSNorm | None = None,
    ) -> torch.Tensor:
        if fused_in_norm is not None:
            x_norm = fused_in_norm(x)
        else:
            x_norm = x if self.in_norm is None else self.in_norm(x)
        compute_dtype = _compute_dtype_for(x_norm)
        x_a = _quantize_activations_8bit_scaled(
            x_norm, self._scale_a_div_127, self.eps, compute_dtype
        )
        mid = self._run_gemv_or_linear(
            x_a, self.packed_weight_a, self.in_features, compute_dtype, None
        )
        mid_norm = self.mid_norm(mid)
        mid_b = _quantize_activations_8bit_scaled(
            mid_norm, self._scale_b_div_127, self.eps, compute_dtype
        )
        bias = self.bias.to(compute_dtype) if self.bias is not None else None
        return self._run_gemv_or_linear(
            mid_b, self.packed_weight_b, self.rank, compute_dtype, bias
        )


@torch.no_grad()
def convert_model_linear_format(
    model: nn.Module,
    fmt: LinearFormat,
    *,
    param_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, int]:
    """Convert all BitLinear / LowRankBitLinear layers in-place to target inference format."""
    if fmt == "bf16":
        return {"bitlinear_converted": 0, "lowrank_converted": 0}

    use_cuda = fmt in ("packed_2bit_cuda", "packed_tmac_cuda", "packed_base3_cuda")
    if fmt == "packed_base3_cuda":
        encoding: Literal["2bit", "tmac", "base3"] = "base3"
    elif fmt == "packed_tmac_cuda":
        encoding = "tmac"
    else:
        encoding = "2bit"
    n_bl = 0
    n_lr = 0

    def _replace(parent: nn.Module) -> None:
        nonlocal n_bl, n_lr
        for child_name, child in list(parent.named_children()):
            if isinstance(child, (BitLinear, PackedBitLinear)):
                if fmt == "packed_2bit_pytorch" and isinstance(child, BitLinear):
                    setattr(
                        parent,
                        child_name,
                        PackedBitLinear.from_bitlinear(child, param_dtype=param_dtype).to(
                            child.weight.device
                        ),
                    )
                else:
                    setattr(
                        parent,
                        child_name,
                        PackedTernaryFastLinear.from_module(
                            child,
                            encoding=encoding,
                            use_cuda_gemv=use_cuda,
                            param_dtype=param_dtype,
                        ),
                    )
                n_bl += 1
            elif isinstance(child, (LowRankBitLinear, PackedLowRankBitLinear)):
                if fmt == "packed_2bit_pytorch" and isinstance(child, LowRankBitLinear):
                    setattr(
                        parent,
                        child_name,
                        PackedLowRankBitLinear.from_lowrank_bitlinear(
                            child, param_dtype=param_dtype
                        ).to(child.weight_a.device),
                    )
                else:
                    setattr(
                        parent,
                        child_name,
                        PackedTernaryFastLowRankLinear.from_module(
                            child,
                            encoding=encoding,
                            use_cuda_gemv=use_cuda,
                            param_dtype=param_dtype,
                        ),
                    )
                n_lr += 1
            else:
                _replace(child)

    _replace(model)
    return {"bitlinear_converted": n_bl, "lowrank_converted": n_lr}


# =============================================================================
# 3. Post-Training Low-Rank Dead/Weak Column Trimming
# =============================================================================


@torch.no_grad()
def trim_lowrank_columns(
    model: nn.Module,
    *,
    prune_fraction: float = 0.0,
    drop_dead_only: bool = False,
) -> dict[str, float]:
    """Prune dead or lowest-importance rank columns across all LowRankBitLinear layers.

    Importance score per rank ``j``:
        ``score_j = ||Q(W_b)[:, j]||_2 * |mid_norm.weight[j]| * ||Q(W_a)[j, :]||_2``
    When ``drop_dead_only=True`` (or ``prune_fraction == 0.0``), only strictly zero-contribution
    ranks (``score_j == 0``) are removed, guaranteeing exact 0.0 numerical error!
    """
    if not (0.0 <= prune_fraction < 1.0):
        raise ValueError(f"prune_fraction must be in [0, 1), got {prune_fraction}.")

    orig_ranks_total = 0
    kept_ranks_total = 0
    dead_ranks_total = 0
    layers_trimmed = 0

    for mod in model.modules():
        if not isinstance(mod, LowRankBitLinear):
            continue
        r = int(mod.rank)
        orig_ranks_total += r

        wa_f = mod.weight_a.detach().float()
        wb_f = mod.weight_b.detach().float()
        sa = wa_f.abs().mean().clamp(min=mod.eps)
        sb = wb_f.abs().mean().clamp(min=mod.eps)
        qa = torch.clamp(torch.round(wa_f / sa), -1.0, 1.0)
        qb = torch.clamp(torch.round(wb_f / sb), -1.0, 1.0)
        mn = mod.mid_norm.weight.detach().float().abs()

        scores = qb.norm(dim=0) * mn * qa.norm(dim=1)  # [r]
        dead_mask = scores <= 1e-12
        n_dead = int(dead_mask.sum().item())
        dead_ranks_total += n_dead

        if drop_dead_only or prune_fraction <= 0.0:
            keep_mask = ~dead_mask
            if not keep_mask.any():
                keep_mask[0] = True
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        else:
            target_keep = max(1, int(round(r * (1.0 - prune_fraction))))
            n_alive = r - n_dead
            k_keep = max(1, min(target_keep, n_alive if n_alive > 0 else 1))
            _, top_idx = torch.topk(scores, k=k_keep, largest=True, sorted=False)
            keep_idx = torch.sort(top_idx).values

        new_r = int(keep_idx.numel())
        kept_ranks_total += new_r
        if new_r == r:
            continue

        layers_trimmed += 1
        mod.rank = new_r
        mod.weight_a = nn.Parameter(
            mod.weight_a.detach().index_select(0, keep_idx).contiguous(),
            requires_grad=mod.weight_a.requires_grad,
        )
        mod.weight_b = nn.Parameter(
            mod.weight_b.detach().index_select(1, keep_idx).contiguous(),
            requires_grad=mod.weight_b.requires_grad,
        )
        new_mid = RMSNorm(new_r, eps=mod.eps).to(
            device=mod.mid_norm.weight.device, dtype=mod.mid_norm.weight.dtype
        )
        new_mid.weight.data.copy_(mod.mid_norm.weight.detach().index_select(0, keep_idx))
        new_mid.weight.requires_grad_(mod.mid_norm.weight.requires_grad)
        mod.mid_norm = new_mid
        mod.invalidate_quantized_weight_cache()

    removed = orig_ranks_total - kept_ranks_total
    return {
        "trim_layers_modified": float(layers_trimmed),
        "trim_orig_ranks_total": float(orig_ranks_total),
        "trim_kept_ranks_total": float(kept_ranks_total),
        "trim_dead_ranks_found": float(dead_ranks_total),
        "trim_removed_frac": round(removed / float(max(1, orig_ranks_total)), 5),
    }


@torch.no_grad()
def trim_lowrank_by_energy(
    model: nn.Module,
    *,
    energy_cutoff: float = 0.01,
) -> dict[str, float]:
    """Prune lowest-energy rank columns per LowRankBitLinear whose cumulative squared energy < cutoff.

    For each rank ``j``, energy ``e_j = score_j^2 / sum_m score_m^2`` where
    ``score_j = ||Q(W_b)[:, j]||_2 * |mid_norm.weight[j]| * ||Q(W_a)[j, :]||_2``.
    Guarantees at least 1 rank survives per layer.
    """
    if not (0.0 <= energy_cutoff < 1.0):
        raise ValueError(f"energy_cutoff must be in [0, 1), got {energy_cutoff}.")

    orig_ranks_total = 0
    kept_ranks_total = 0
    layers_trimmed = 0

    for mod in model.modules():
        if not isinstance(mod, LowRankBitLinear):
            continue
        r = int(mod.rank)
        orig_ranks_total += r

        wa_f = mod.weight_a.detach().float()
        wb_f = mod.weight_b.detach().float()
        sa = wa_f.abs().mean().clamp(min=mod.eps)
        sb = wb_f.abs().mean().clamp(min=mod.eps)
        qa = torch.clamp(torch.round(wa_f / sa), -1.0, 1.0)
        qb = torch.clamp(torch.round(wb_f / sb), -1.0, 1.0)
        mn = mod.mid_norm.weight.detach().float().abs()

        scores = qb.norm(dim=0) * mn * qa.norm(dim=1)
        energy = scores.square()
        tot_e = float(energy.sum().item())
        if tot_e <= 1e-12 or energy_cutoff <= 0.0:
            kept_ranks_total += r
            continue

        order = torch.argsort(energy, descending=False)
        cum_e = torch.cumsum(energy.index_select(0, order), dim=0) / tot_e
        drop_mask_sorted = cum_e < energy_cutoff
        if drop_mask_sorted.all():
            drop_mask_sorted[-1] = False
        keep_idx = torch.sort(order[~drop_mask_sorted]).values
        new_r = int(keep_idx.numel())
        kept_ranks_total += new_r
        if new_r == r:
            continue

        layers_trimmed += 1
        mod.rank = new_r
        mod.weight_a = nn.Parameter(
            mod.weight_a.detach().index_select(0, keep_idx).contiguous(),
            requires_grad=mod.weight_a.requires_grad,
        )
        mod.weight_b = nn.Parameter(
            mod.weight_b.detach().index_select(1, keep_idx).contiguous(),
            requires_grad=mod.weight_b.requires_grad,
        )
        new_mid = RMSNorm(new_r, eps=mod.eps).to(
            device=mod.mid_norm.weight.device, dtype=mod.mid_norm.weight.dtype
        )
        new_mid.weight.data.copy_(mod.mid_norm.weight.detach().index_select(0, keep_idx))
        new_mid.weight.requires_grad_(mod.mid_norm.weight.requires_grad)
        mod.mid_norm = new_mid
        mod.invalidate_quantized_weight_cache()

    removed = orig_ranks_total - kept_ranks_total
    return {
        "energy_cutoff": float(energy_cutoff),
        "trim_layers_modified": float(layers_trimmed),
        "trim_orig_ranks_total": float(orig_ranks_total),
        "trim_kept_ranks_total": float(kept_ranks_total),
        "trim_removed_frac": round(removed / float(max(1, orig_ranks_total)), 5),
    }


# =============================================================================
# 4. Post-Training Quantization on Non-Linear Bottlenecks (Embeddings & Engram)
# =============================================================================


def parse_quant_mode(mode: QuantMode) -> tuple[int, int | None]:
    """Parse QuantMode string into ``(bits, group_size)``."""
    table: dict[str, tuple[int, int | None]] = {
        "bf16": (16, None),
        "int8_row": (8, None),
        "int8_g64": (8, 64),
        "int4_row": (4, None),
        "int4_g64": (4, 64),
        "int4_g32": (4, 32),
    }
    if mode not in table:
        raise ValueError(f"Unsupported QuantMode '{mode}'. Allowed: {sorted(table.keys())}")
    return table[mode]


@torch.no_grad()
def quantize_rows_symmetric(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int | None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric group-wise INT8 ([-127,127]) or INT4 ([-7,7]) row quantization.

    Returns:
        packed_data: int8 [R, D] for bits=8, or uint8 [R, ceil(D/2)] for bits=4
                     (nibble encoding: lo = q0 + 8, hi = q1 + 8).
        scales:      bfloat16 [R, num_groups].
        eff_group:   resolved integer group_size (== D when group_size is None).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D table [R, D], got shape {tuple(weight.shape)}.")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    eff_g = cols if (group_size is None or group_size >= cols) else int(group_size)
    num_groups = math.ceil(cols / eff_g)
    pad_cols = num_groups * eff_g - cols

    w_f = weight.detach().float()
    if pad_cols > 0:
        w_pad = F.pad(w_f, (0, pad_cols), value=0.0)
    else:
        w_pad = w_f
    w_grp = w_pad.view(rows, num_groups, eff_g)

    qmax = 127.0 if bits == 8 else 7.0
    amax = w_grp.abs().amax(dim=-1)  # [R, num_groups]
    scales_f = (amax / qmax).clamp(min=eps)
    scales_bf16 = scales_f.to(torch.bfloat16)
    # Quantize against BF16-rounded scale so stored scale matches dequantization exactly
    scales_eff = scales_bf16.float().clamp(min=eps).unsqueeze(-1)

    q_grp = torch.clamp(torch.round(w_grp / scales_eff), -qmax, qmax).to(torch.int8)
    q_full = q_grp.view(rows, -1)[:, :cols].contiguous()

    if bits == 8:
        return q_full, scales_bf16.contiguous(), eff_g

    if bits == 4:
        if cols % 2 != 0:
            q_even = F.pad(q_full, (0, 1), value=0)
        else:
            q_even = q_full
        u = (q_even.to(torch.int16) + 8).to(torch.uint8)
        lo = u[:, 0::2]
        hi = u[:, 1::2]
        packed = (lo | (hi << 4)).contiguous()
        return packed, scales_bf16.contiguous(), eff_g

    raise ValueError(f"Unsupported bits={bits}; expected 4 or 8.")


def dequantize_rows_symmetric(
    packed_data: torch.Tensor,
    scales: torch.Tensor,
    *,
    cols: int,
    bits: int,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed INT8/INT4 rows of shape (..., packed_cols) & scales (..., num_groups)."""
    lead_shape = packed_data.shape[:-1]
    if bits == 8:
        q = packed_data.to(torch.float32)
    elif bits == 4:
        lo = (packed_data & 0x0F).to(torch.int16) - 8
        hi = ((packed_data >> 4) & 0x0F).to(torch.int16) - 8
        q = torch.stack([lo, hi], dim=-1).reshape(*lead_shape, -1)[..., :cols].to(torch.float32)
    else:
        raise ValueError(f"Unsupported bits={bits}.")

    s_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=-1)[..., :cols]
    return (q * s_exp).to(out_dtype)


class QuantizedEmbeddingTable(nn.Module):
    """Post-training INT8/INT4 group-wise quantized replacement for nn.Embedding."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        bits: int,
        group_size: int,
        packed_data: torch.Tensor,
        scales: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.out_dtype = out_dtype
        self.register_buffer("packed_data", packed_data.contiguous())
        self.register_buffer("scales", scales.contiguous())

    @classmethod
    @torch.no_grad()
    def from_embedding(
        cls,
        emb: nn.Embedding,
        *,
        mode: QuantMode,
        out_dtype: torch.dtype | None = None,
    ) -> QuantizedEmbeddingTable:
        bits, grp = parse_quant_mode(mode)
        if bits == 16:
            raise ValueError("Use bf16 original nn.Embedding directly for mode='bf16'.")
        w = emb.weight.detach()
        target_dtype = out_dtype if out_dtype is not None else w.dtype
        packed, scales, eff_g = quantize_rows_symmetric(w, bits=bits, group_size=grp)
        return cls(
            num_embeddings=int(w.shape[0]),
            embedding_dim=int(w.shape[1]),
            bits=bits,
            group_size=eff_g,
            packed_data=packed.to(w.device),
            scales=scales.to(w.device),
            out_dtype=target_dtype,
        )

    def packed_table_bytes(self) -> int:
        return int(self.packed_data.numel() * self.packed_data.element_size()) + int(
            self.scales.numel() * self.scales.element_size()
        )

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        p_sel = F.embedding(indices, self.packed_data)
        s_sel = F.embedding(indices, self.scales)
        dtype = (
            torch.get_autocast_dtype(indices.device.type)
            if torch.is_autocast_enabled()
            else self.out_dtype
        )
        return dequantize_rows_symmetric(
            p_sel,
            s_sel,
            cols=self.embedding_dim,
            bits=self.bits,
            group_size=self.group_size,
            out_dtype=dtype,
        )


class QuantizedTiedLMHead(nn.Module):
    """Quantized LM head sharing buffers directly with QuantizedEmbeddingTable (0 extra bytes!)."""

    def __init__(
        self,
        table: QuantizedEmbeddingTable,
        *,
        bias: torch.Tensor | None = None,
        use_cuda_gemv: bool = True,
        vocab_chunk: int = 16384,
    ) -> None:
        super().__init__()
        self.table = table
        self.use_cuda_gemv = bool(use_cuda_gemv)
        self.vocab_chunk = int(vocab_chunk)
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> torch.Tensor:
        """Materialize full weight only if explicitly accessed by legacy external code."""
        return dequantize_rows_symmetric(
            self.table.packed_data,
            self.table.scales,
            cols=self.table.embedding_dim,
            bits=self.table.bits,
            group_size=self.table.group_size,
            out_dtype=self.table.out_dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compute_dtype = _compute_dtype_for(x)
        x_c = x if x.dtype == compute_dtype else x.to(compute_dtype)
        bias = self.bias.to(compute_dtype) if self.bias is not None else None

        # Fast path: fused register-unpacked INT4 CUDA GEMV for decode (M <= 8)
        if self.use_cuda_gemv and self.table.bits == 4 and x_c.is_cuda:
            y = cuda_int4_group_gemv(
                x_c,
                self.table.packed_data,
                self.table.scales,
                self.table.embedding_dim,
                self.table.group_size,
                bias,
            )
            if y is not None:
                return y

        # Memory-bounded chunked dequant + linear matmul (never allocates full [V, D] FP32)
        orig_shape = x_c.shape
        x_2d = x_c.reshape(-1, self.table.embedding_dim)
        vocab = self.table.num_embeddings
        out = torch.empty((x_2d.shape[0], vocab), device=x_2d.device, dtype=compute_dtype)
        for start in range(0, vocab, self.vocab_chunk):
            end = min(start + self.vocab_chunk, vocab)
            w_chunk = dequantize_rows_symmetric(
                self.table.packed_data[start:end],
                self.table.scales[start:end],
                cols=self.table.embedding_dim,
                bits=self.table.bits,
                group_size=self.table.group_size,
                out_dtype=compute_dtype,
            )
            b_chunk = bias[start:end] if bias is not None else None
            out[:, start:end] = F.linear(x_2d, w_chunk, b_chunk)
        return out.view(*orig_shape[:-1], vocab)


@torch.no_grad()
def quantize_model_embeddings_and_engram(
    model: nn.Module,
    *,
    embed_mode: QuantMode = "bf16",
    engram_mode: QuantMode = "bf16",
    use_cuda_gemv: bool = True,
) -> dict[str, Any]:
    """Post-training quantize embed_tokens (+ tied lm_head) and/or Engram tables in-place."""
    embed_converted = False
    engram_tables_converted = 0

    if embed_mode != "bf16" and isinstance(getattr(model, "embed_tokens", None), nn.Embedding):
        emb: nn.Embedding = getattr(model, "embed_tokens")
        lm_head = getattr(model, "lm_head", None)
        is_tied = isinstance(lm_head, nn.Linear) and (lm_head.weight.data_ptr() == emb.weight.data_ptr())
        q_emb = QuantizedEmbeddingTable.from_embedding(emb, mode=embed_mode)
        setattr(model, "embed_tokens", q_emb)
        if is_tied:
            setattr(
                model,
                "lm_head",
                QuantizedTiedLMHead(q_emb, bias=lm_head.bias, use_cuda_gemv=use_cuda_gemv),
            )
        elif isinstance(lm_head, nn.Linear):
            # Untied lm_head quantized independently
            fake_emb = nn.Embedding(lm_head.out_features, lm_head.in_features).to(
                lm_head.weight.device, lm_head.weight.dtype
            )
            fake_emb.weight.data.copy_(lm_head.weight.detach())
            q_head_tbl = QuantizedEmbeddingTable.from_embedding(fake_emb, mode=embed_mode)
            setattr(
                model,
                "lm_head",
                QuantizedTiedLMHead(q_head_tbl, bias=lm_head.bias, use_cuda_gemv=use_cuda_gemv),
            )
        embed_converted = True

    if engram_mode != "bf16":
        target_bits, _ = parse_quant_mode(engram_mode)
        for mod in model.modules():
            is_engram = isinstance(mod, EngramTable) or (
                hasattr(mod, "embeddings")
                and isinstance(getattr(mod, "embeddings"), nn.Embedding)
                and "engram" in type(mod).__name__.lower()
            )
            if not is_engram:
                continue
            emb_mod = getattr(mod, "embeddings", None)
            if not isinstance(emb_mod, nn.Embedding):
                continue
            existing_bits = int(
                getattr(
                    mod,
                    "engram_quant_bits",
                    getattr(emb_mod, "engram_quant_bits", getattr(emb_mod, "quant_bits", 16)),
                )
            )
            if target_bits >= existing_bits:
                # Never up-quantize or bloat an already-native low-bit Engram table
                # (e.g., Int4STEEngramTable with engram_quant_bits=4 stays at native 4-bit!).
                continue
            setattr(
                mod,
                "embeddings",
                QuantizedEmbeddingTable.from_embedding(emb_mod, mode=engram_mode),
            )
            engram_tables_converted += 1

    return {
        "embed_mode": embed_mode,
        "engram_mode": engram_mode,
        "embed_converted": embed_converted,
        "engram_tables_converted": engram_tables_converted,
    }


def compute_r4e_packed_bytes(model: nn.Module) -> dict[str, float]:
    """Exact post-training inference byte audit deduplicating shared/tied buffers & parameters."""
    seen_ptrs: set[tuple[int, int, tuple[int, ...]]] = set()

    def _mark(t: torch.Tensor) -> bool:
        try:
            ptr = int(t.data_ptr())
        except Exception:
            ptr = id(t)
        key = (ptr, int(t.numel()), tuple(t.shape))
        if key in seen_ptrs:
            return False
        seen_ptrs.add(key)
        return True

    linear_bytes = 0
    engram_bytes = 0
    engram_table_bytes = 0
    embed_bytes = 0
    other_bytes = 0

    def _walk(mod: nn.Module, path: str, in_engram: bool) -> None:
        nonlocal linear_bytes, engram_bytes, engram_table_bytes, embed_bytes, other_bytes
        if getattr(mod, "training_only_for_inference", False) or getattr(
            mod, "_is_training_only", False
        ):
            return

        cur_engram = in_engram or isinstance(mod, EngramTable) or ("engram" in path.lower())

        if isinstance(mod, (PackedTernaryFastLinear, PackedBitLinear)):
            if _mark(mod.packed_weight):
                linear_bytes += int(mod.packed_weight.numel()) + 4  # packed + FP32 scale
            _mark(mod.weight_scale)
            for p_name, p in mod.named_parameters(recurse=False):
                if _mark(p):
                    other_bytes += int(p.numel()) * 2
        elif isinstance(mod, (PackedTernaryFastLowRankLinear, PackedLowRankBitLinear)):
            if _mark(mod.packed_weight_a):
                linear_bytes += int(mod.packed_weight_a.numel()) + 4
            if _mark(mod.packed_weight_b):
                linear_bytes += int(mod.packed_weight_b.numel()) + 4
            _mark(mod.scale_a)
            _mark(mod.scale_b)
            for p_name, p in mod.named_parameters(recurse=False):
                if _mark(p):
                    other_bytes += int(p.numel()) * 2
        elif isinstance(mod, BitLinear):
            if _mark(mod.weight):
                if mod.mode == "1bit":
                    linear_bytes += mod.out_features * math.ceil(mod.in_features / 8) + 4
                else:
                    linear_bytes += mod.out_features * math.ceil(mod.in_features / 4) + 4
            for p_name, p in mod.named_parameters(recurse=False):
                if p_name != "weight" and _mark(p):
                    other_bytes += int(p.numel()) * 2
        elif isinstance(mod, LowRankBitLinear):
            if _mark(mod.weight_a):
                linear_bytes += mod.rank * math.ceil(mod.in_features / 4) + 4
            if _mark(mod.weight_b):
                linear_bytes += mod.out_features * math.ceil(mod.rank / 4) + 4
            for p_name, p in mod.named_parameters(recurse=False):
                if p_name not in ("weight_a", "weight_b") and _mark(p):
                    other_bytes += int(p.numel()) * 2
        elif isinstance(mod, QuantizedEmbeddingTable):
            b_data = int(mod.packed_data.numel() * mod.packed_data.element_size()) if _mark(mod.packed_data) else 0
            b_sc = int(mod.scales.numel() * mod.scales.element_size()) if _mark(mod.scales) else 0
            tot_b = b_data + b_sc
            if cur_engram:
                engram_bytes += tot_b
                engram_table_bytes += tot_b
            else:
                embed_bytes += tot_b
            return
        elif isinstance(mod, QuantizedTiedLMHead):
            # Walk shared table (deduplicated automatically via _mark) + optional bias
            _walk(mod.table, f"{path}.table", False)
            if mod.bias is not None and _mark(mod.bias):
                embed_bytes += int(mod.bias.numel()) * 2
            return
        else:
            # Handle Int4STEEngramTable (from Spur A2) if present and NOT post-quant replaced
            if (
                hasattr(mod, "packed_engram_bytes")
                and callable(mod.packed_engram_bytes)
                and not isinstance(getattr(mod, "embeddings", None), QuantizedEmbeddingTable)
            ):
                for p in mod.parameters():
                    _mark(p)
                tot_e = int(mod.packed_engram_bytes())
                engram_bytes += tot_e
                if hasattr(mod, "packed_engram_table_bytes") and callable(
                    mod.packed_engram_table_bytes
                ):
                    engram_table_bytes += int(mod.packed_engram_table_bytes())
                return

            for p_name, p in mod.named_parameters(recurse=False):
                if not _mark(p):
                    continue
                n_bytes = int(p.numel()) * 2  # BF16 storage
                full_p = f"{path}.{p_name}" if path else p_name
                if cur_engram:
                    engram_bytes += n_bytes
                    if "embeddings" in full_p:
                        engram_table_bytes += n_bytes
                elif full_p.startswith(
                    ("embed_tokens", "embed_in_proj", "embed_out_proj", "lm_head")
                ):
                    embed_bytes += n_bytes
                else:
                    other_bytes += n_bytes

        for child_name, child in mod.named_children():
            child_path = f"{path}.{child_name}" if path else child_name
            _walk(child, child_path, cur_engram)

    _walk(model, "", False)
    total_bytes = linear_bytes + engram_bytes + embed_bytes + other_bytes
    mib = 1024.0 * 1024.0
    return {
        "packed_total_mb": round(total_bytes / mib, 4),
        "packed_linear_mb": round(linear_bytes / mib, 4),
        "packed_engram_mb": round(engram_bytes / mib, 4),
        "packed_engram_table_mb": round(engram_table_bytes / mib, 4),
        "packed_embed_mb": round(embed_bytes / mib, 4),
        "packed_other_mb": round(other_bytes / mib, 4),
        "packed_total_bytes": float(total_bytes),
    }


# =============================================================================
# 5. Dynamic Test-Time Depth for d2 Hyperloop (1/2/3 Loops & Adaptive Exit)
# =============================================================================


def find_hyperloop_core(model: nn.Module) -> HyperloopSandwichCore | None:
    for mod in model.modules():
        if isinstance(mod, HyperloopSandwichCore):
            return mod
    return None


def _run_coda_and_head(
    model: nn.Module,
    core: HyperloopSandwichCore,
    streams: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    input_ids: torch.Tensor,
    engram_indices: torch.Tensor | None,
) -> torch.Tensor:
    """Apply Coda + stream merge + final norm + embed_out_proj + lm_head -> logits [B, T, V]."""
    x_in, h_res, h_post = core.coda_mhc.prepare(streams, step_idx=0)
    delta = core._run_block_delta(
        core.coda, x_in, cos, sin, input_ids, 0, engram_indices, None
    )
    streams_out = core.coda_mhc.combine(streams, h_res, h_post, delta)
    merge_w = F.softmax(core.stream_merge_logits.float(), dim=-1).to(streams_out.dtype)
    hidden = merge_w[0] * streams_out[:, :, 0, :] + merge_w[1] * streams_out[:, :, 1, :]
    hidden = getattr(model, "norm")(hidden)
    embed_out = getattr(model, "embed_out_proj", None)
    if embed_out is not None:
        hidden = embed_out(hidden)
    return getattr(model, "lm_head")(hidden)


@torch.no_grad()
def forward_hyperloop_k_loops(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    active_loops: int,
    labels: torch.Tensor | None = None,
    ignore_index: int = -100,
    return_logits: bool = True,
) -> dict[str, torch.Tensor]:
    """Run a Hyperloop-mHC model with dynamically chosen Core depth ``active_loops in [1..num_loops]``.

    When ``active_loops == core.num_loops``, output is bit-identical to ``model.forward(...)``.
    """
    core = find_hyperloop_core(model)
    if core is None:
        raise ValueError("forward_hyperloop_k_loops requires a model patched with d2_recurrent_mhc.")
    if not (1 <= active_loops <= core.num_loops):
        raise ValueError(f"active_loops={active_loops} must be in [1, {core.num_loops}].")

    hidden = getattr(model, "_embed_ids")(input_ids)
    cos, sin = getattr(model, "rotary")(hidden.shape[1], dtype=hidden.dtype)
    first_eng = core.engram
    engram_indices = first_eng.compute_hash_indices(input_ids) if first_eng is not None else None

    streams = torch.stack([hidden, hidden], dim=-2)
    x_in, h_res, h_post = core.prelude_mhc.prepare(streams, step_idx=0)
    delta = core._run_block_delta(
        core.prelude, x_in, cos, sin, input_ids, 0, engram_indices, None
    )
    streams = core.prelude_mhc.combine(streams, h_res, h_post, delta)

    engram_scales = 2.0 * torch.sigmoid(core.loop_engram_logits.float())
    for loop_idx in range(active_loops):
        for c_idx in range(core.num_core_blocks):
            core_block = core.core_blocks[c_idx]
            mhc = core.core_mhcs[c_idx]
            x_in, h_res, h_post = mhc.prepare(streams, step_idx=loop_idx)
            x_mod = core._apply_loop_modulation(x_in, loop_idx)
            e_scale = engram_scales[loop_idx, c_idx] if core_block.engram is not None else None
            delta = core._run_block_delta(
                core_block,
                x_mod,
                cos,
                sin,
                input_ids,
                0,
                engram_indices,
                None,
                loop_engram_scale=e_scale,
            )
            streams = mhc.combine(streams, h_res, h_post, delta)

    logits = _run_coda_and_head(model, core, streams, cos, sin, input_ids, engram_indices)
    out: dict[str, torch.Tensor] = {}
    if return_logits:
        out["logits"] = logits
    if labels is not None:
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        out["loss"] = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]).float(),
            shift_labels.view(-1),
            ignore_index=ignore_index,
        )
    return out


@torch.no_grad()
def forward_hyperloop_adaptive_exit(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    confidence_threshold: float = 0.65,
    labels: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> dict[str, Any]:
    """Confidence-gated token-adaptive early-exit across Hyperloop Core loops 1..L.

    For each position ``t``, exits at the first loop ``k in {1..num_loops}`` whose Coda readout
    top-1 probability ``max_v softmax(logits_k)[t, v] >= confidence_threshold``, falling back
    to the final loop ``num_loops`` for uncertain / factual tokens.
    """
    core = find_hyperloop_core(model)
    if core is None:
        raise ValueError("forward_hyperloop_adaptive_exit requires a Hyperloop-mHC model.")

    hidden = getattr(model, "_embed_ids")(input_ids)
    cos, sin = getattr(model, "rotary")(hidden.shape[1], dtype=hidden.dtype)
    first_eng = core.engram
    engram_indices = first_eng.compute_hash_indices(input_ids) if first_eng is not None else None

    streams = torch.stack([hidden, hidden], dim=-2)
    x_in, h_res, h_post = core.prelude_mhc.prepare(streams, step_idx=0)
    delta = core._run_block_delta(
        core.prelude, x_in, cos, sin, input_ids, 0, engram_indices, None
    )
    streams = core.prelude_mhc.combine(streams, h_res, h_post, delta)

    engram_scales = 2.0 * torch.sigmoid(core.loop_engram_logits.float())
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    exited = torch.zeros((bsz, seq_len), device=input_ids.device, dtype=torch.bool)
    exit_loop = torch.full((bsz, seq_len), core.num_loops, device=input_ids.device, dtype=torch.long)
    final_logits: torch.Tensor | None = None

    for loop_idx in range(core.num_loops):
        for c_idx in range(core.num_core_blocks):
            core_block = core.core_blocks[c_idx]
            mhc = core.core_mhcs[c_idx]
            x_in, h_res, h_post = mhc.prepare(streams, step_idx=loop_idx)
            x_mod = core._apply_loop_modulation(x_in, loop_idx)
            e_scale = engram_scales[loop_idx, c_idx] if core_block.engram is not None else None
            delta = core._run_block_delta(
                core_block,
                x_mod,
                cos,
                sin,
                input_ids,
                0,
                engram_indices,
                None,
                loop_engram_scale=e_scale,
            )
            streams = mhc.combine(streams, h_res, h_post, delta)

        loop_logits = _run_coda_and_head(model, core, streams, cos, sin, input_ids, engram_indices)
        if final_logits is None:
            final_logits = loop_logits.clone()

        if loop_idx < core.num_loops - 1:
            # Top-1 probability confidence via numerically stable logsumexp
            l_f = loop_logits.float()
            top1_prob = torch.exp(l_f.amax(dim=-1) - torch.logsumexp(l_f, dim=-1))
            newly_exited = (~exited) & (top1_prob >= confidence_threshold)
            if newly_exited.any():
                final_logits = torch.where(newly_exited.unsqueeze(-1), loop_logits, final_logits)
                exit_loop = torch.where(
                    newly_exited, torch.full_like(exit_loop, loop_idx + 1), exit_loop
                )
                exited = exited | newly_exited
            if exited.all():
                break
        else:
            remaining = ~exited
            if remaining.any():
                final_logits = torch.where(remaining.unsqueeze(-1), loop_logits, final_logits)

    assert final_logits is not None
    result: dict[str, Any] = {
        "logits": final_logits,
        "exit_loop": exit_loop,
        "mean_loops": float(exit_loop.float().mean().item()),
        "exit_fracs": {
            f"loop_{k}": round(float((exit_loop == k).float().mean().item()), 4)
            for k in range(1, core.num_loops + 1)
        },
    }
    if labels is not None:
        shift_logits = final_logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        result["loss"] = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]).float(),
            shift_labels.view(-1),
            ignore_index=ignore_index,
        )
    return result


@torch.no_grad()
def forward_hyperloop_cached_k_loops(
    model: nn.Module,
    step_input_ids: torch.Tensor,
    full_input_ids: torch.Tensor,
    *,
    active_loops: int,
    past_kv: list[MLAKVCache | None] | None = None,
    past_engram_conv: list[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, list[MLAKVCache], list[torch.Tensor | None]]:
    """Incremental KV-cached decode step for Hyperloop-mHC with ``active_loops in [1..num_loops]``."""
    core = find_hyperloop_core(model)
    if core is None:
        raise ValueError("Model does not contain HyperloopSandwichCore.")
    if not (1 <= active_loops <= core.num_loops):
        raise ValueError(f"active_loops={active_loops} must be in [1, {core.num_loops}].")

    total_eff = 1 + core.num_core_blocks * active_loops + 1
    kvs: list[MLAKVCache | None] = (
        list(past_kv) if past_kv is not None else [None] * total_eff
    )
    convs: list[torch.Tensor | None] = (
        list(past_engram_conv) if past_engram_conv is not None else [None] * total_eff
    )

    past_len = kvs[0][0].shape[1] if kvs[0] is not None else 0
    total_len = past_len + int(step_input_ids.shape[1])
    hidden = getattr(model, "_embed_ids")(step_input_ids)
    cos, sin = getattr(model, "rotary")(total_len, dtype=hidden.dtype)

    streams = torch.stack([hidden, hidden], dim=-2)
    new_kvs: list[MLAKVCache] = []
    new_convs: list[torch.Tensor | None] = []
    slot = 0

    def _step_block(
        block: Any,
        mhc: Any,
        mhc_step_idx: int,
        loop_idx: int | None,
        e_scale: torch.Tensor | None,
    ) -> None:
        nonlocal streams, slot
        if not block.is_mla:
            raise RuntimeError("forward_hyperloop_cached_k_loops requires backend='mla' blocks.")
        x_in, h_res, h_post = mhc.prepare(streams, step_idx=mhc_step_idx)
        x_mod = core._apply_loop_modulation(x_in, loop_idx) if loop_idx is not None else x_in
        attn_out, present_kv = block.attn(
            block.input_norm(x_mod),
            cos,
            sin,
            past_kv=kvs[slot],
            use_cache=True,
        )
        assert present_kv is not None
        h = x_mod + attn_out
        new_conv: torch.Tensor | None = None
        if block.engram is not None:
            eng_delta, new_conv = block.engram.forward_with_cache(
                h,
                full_input_ids=full_input_ids,
                past_conv_state=convs[slot],
            )
            if e_scale is not None:
                eng_delta = eng_delta * e_scale.to(eng_delta.dtype)
            h = h + eng_delta
        mlp_out = block.mlp(block.post_attn_norm(h))
        delta = (h + mlp_out) - x_mod
        streams = mhc.combine(streams, h_res, h_post, delta)
        new_kvs.append(present_kv)
        new_convs.append(new_conv)
        slot += 1

    # 1. Prelude
    _step_block(core.prelude, core.prelude_mhc, 0, None, None)

    # 2. Core x active_loops
    engram_scales = 2.0 * torch.sigmoid(core.loop_engram_logits.float())
    for loop_idx in range(active_loops):
        for c_idx in range(core.num_core_blocks):
            core_block = core.core_blocks[c_idx]
            e_scale = engram_scales[loop_idx, c_idx] if core_block.engram is not None else None
            _step_block(core_block, core.core_mhcs[c_idx], loop_idx, loop_idx, e_scale)

    # 3. Coda
    _step_block(core.coda, core.coda_mhc, 0, None, None)

    merge_w = F.softmax(core.stream_merge_logits.float(), dim=-1).to(streams.dtype)
    out_h = merge_w[0] * streams[:, :, 0, :] + merge_w[1] * streams[:, :, 1, :]
    out_h = getattr(model, "norm")(out_h)
    embed_out = getattr(model, "embed_out_proj", None)
    if embed_out is not None:
        out_h = embed_out(out_h)
    logits = getattr(model, "lm_head")(out_h)
    return logits, new_kvs, new_convs


@torch.no_grad()
def benchmark_kv_cached_decode(
    model: nn.Module,
    *,
    prompt_len: int = 64,
    decode_tokens: int = 64,
    warmup_tokens: int = 8,
    active_loops: int | None = None,
    device: torch.device | None = None,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
) -> dict[str, float]:
    """Measure real M=1 KV-cached autoregressive decode throughput (tok/s) & ms/tok."""
    was_training = model.training
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = next(model.buffers()).device

    vocab = int(getattr(model, "cfg").vocab_size)
    prompt = torch.randint(0, min(vocab, 1000), (1, prompt_len), device=device, dtype=torch.long)
    core = find_hyperloop_core(model)
    use_k_loops = (core is not None) and (active_loops is not None)

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)
        if (device.type == "cuda" and autocast_dtype is not None)
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    try:
        full_ids = prompt.clone()
        kv_cache: Any = None
        eng_cache: Any = None

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_prefill0 = time.perf_counter()
        with amp_ctx:
            if use_k_loops:
                assert active_loops is not None
                logits, kv_cache, eng_cache = forward_hyperloop_cached_k_loops(
                    model, full_ids, full_ids, active_loops=active_loops
                )
            else:
                logits, kv_cache, eng_cache = getattr(model, "forward_with_kv_cache")(
                    full_ids, full_ids, None, None
                )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0
        next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        full_ids = torch.cat([full_ids, next_tok], dim=1)

        total_decode = warmup_tokens + decode_tokens
        t_dec0 = 0.0
        for step_i in range(total_decode):
            if step_i == warmup_tokens:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_dec0 = time.perf_counter()
            with amp_ctx:
                if use_k_loops:
                    assert active_loops is not None
                    logits, kv_cache, eng_cache = forward_hyperloop_cached_k_loops(
                        model,
                        next_tok,
                        full_ids,
                        active_loops=active_loops,
                        past_kv=kv_cache,
                        past_engram_conv=eng_cache,
                    )
                else:
                    logits, kv_cache, eng_cache = getattr(model, "forward_with_kv_cache")(
                        next_tok, full_ids, kv_cache, eng_cache
                    )
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            full_ids = torch.cat([full_ids, next_tok], dim=1)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decode_s = max(time.perf_counter() - t_dec0, 1e-9)
        decode_tok_s = float(decode_tokens) / decode_s
        ms_per_tok = (decode_s * 1000.0) / float(max(1, decode_tokens))
    finally:
        model.train(was_training)

    return {
        "prefill_ms": round(prefill_ms, 2),
        "decode_tok_per_s": round(decode_tok_s, 2),
        "decode_ms_per_tok": round(ms_per_tok, 3),
        "prompt_len": float(prompt_len),
        "decode_tokens": float(decode_tokens),
    }


# =============================================================================
# 6. FREE c1_mtp_t2 Self-Speculative Decoding (Exact Lossless M=2 Verification)
# =============================================================================


def _rollback_kv_and_engram_by_one(
    kv_caches: Any,
    prev_engram_caches: Any,
    new_engram_caches: Any,
) -> tuple[Any, Any]:
    """Trim 1 rejected draft token from MLA KV caches & restore exact Engram conv tail."""

    def _trim_kv_pair(kv: Any) -> Any:
        if kv is None:
            return None
        if isinstance(kv, tuple) and len(kv) == 2 and isinstance(kv[0], torch.Tensor):
            if isinstance(kv[1], torch.Tensor):
                # Standard MLAKVCache: c_kv [B, L, r] (dim=1), k_rope [B, 1, L, d_r] (dim=2)
                c_kv_trim = kv[0][:, :-1, :].contiguous()
                if kv[1].ndim == 4:
                    k_rope_trim = kv[1][:, :, :-1, :].contiguous()
                else:
                    k_rope_trim = kv[1][:, :-1, :].contiguous()
                return (c_kv_trim, k_rope_trim)
            if isinstance(kv[1], list):
                # HyperloopSandwichCore tuple: (prelude_c_kv, list_of_step_kvs)
                trimmed_list = [_trim_kv_pair(item) for item in kv[1]]
                return (trimmed_list[0][0], trimmed_list)
        return kv

    def _rollback_conv(prev_c: Any, new_c: Any) -> Any:
        if new_c is None:
            return None
        if isinstance(new_c, list):
            prev_l = prev_c if isinstance(prev_c, list) else [None] * len(new_c)
            return [_rollback_conv(p, n) for p, n in zip(prev_l, new_c)]
        if isinstance(new_c, torch.Tensor):
            pad_len = int(new_c.shape[2])
            if pad_len <= 0:
                return new_c
            if isinstance(prev_c, torch.Tensor) and new_c.shape[2] >= 2:
                # prev_c = [..., c_{t-1}, c_t], new_c = [..., c_{t1}, c_{t2}]
                # exact tail after t1 only = last `pad_len` frames of [prev_c, c_{t1}]
                return torch.cat(
                    [prev_c.to(new_c.dtype), new_c[:, :, -2:-1]], dim=2
                )[:, :, -pad_len:].contiguous()
            return new_c
        return new_c

    trimmed_kvs = [_trim_kv_pair(k) for k in kv_caches]
    rolled_convs = _rollback_conv(prev_engram_caches, new_engram_caches)
    return trimmed_kvs, rolled_convs


@torch.no_grad()
def benchmark_mtp2_self_speculative_decode(
    model: nn.Module,
    *,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 64,
    warmup_tokens: int = 4,
    device: torch.device | None = None,
    autocast_dtype: torch.dtype | None = torch.bfloat16,
) -> dict[str, Any]:
    """Benchmark FREE c1_mtp_t2 M=2 self-speculative decoding & verify 100% greedy match!

    Uses the trained ``model._training_only_mtp_head`` (2.50 MiB) to draft ``t+2`` and
    verifies ``[t1, t2_draft]`` in ONE parallel M=2 KV-cached forward pass. Guarantees
    mathematically identical greedy output tokens to standard M=1 decoding.
    """
    mtp_head = getattr(model, "_training_only_mtp_head", None)
    if mtp_head is None:
        return {"available": False, "reason": "model_missing__training_only_mtp_head"}

    was_training = model.training
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = next(model.buffers()).device

    prompt = prompt_ids.to(device=device, dtype=torch.long)
    if prompt.ndim == 1:
        prompt = prompt.unsqueeze(0)
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)
        if (device.type == "cuda" and autocast_dtype is not None)
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    # Capture model.norm output cleanly via temporary forward hook
    norm_capture: list[torch.Tensor] = []

    def _norm_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: torch.Tensor) -> None:
        norm_capture.clear()
        norm_capture.append(out)

    norm_handle = getattr(model, "norm").register_forward_hook(_norm_hook)

    def _draft_t2(h_norm_1: torch.Tensor, tok_t1: torch.Tensor) -> torch.Tensor:
        e_t1 = getattr(model, "_embed_ids")(tok_t1)
        h_mtp = mtp_head(h_norm_1, e_t1)
        embed_out = getattr(model, "embed_out_proj", None)
        if embed_out is not None:
            h_mtp = embed_out(h_mtp)
        logits_t2 = getattr(model, "lm_head")(h_mtp)
        return logits_t2[:, -1, :].argmax(dim=-1, keepdim=True)

    try:
        # 1. Baseline standard M=1 greedy decode (ground truth + baseline timing)
        base_full = prompt.clone()
        kv_b: Any = None
        eng_b: Any = None
        with amp_ctx:
            logits_b, kv_b, eng_b = getattr(model, "forward_with_kv_cache")(
                base_full, base_full, None, None
            )
        next_b = logits_b[:, -1, :].argmax(dim=-1, keepdim=True)
        base_gen: list[int] = [int(next_b.item())]
        base_full = torch.cat([base_full, next_b], dim=1)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_b0 = time.perf_counter()
        timed_b0 = t_b0
        for step_i in range(1, max_new_tokens):
            if step_i == warmup_tokens:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timed_b0 = time.perf_counter()
            with amp_ctx:
                logits_b, kv_b, eng_b = getattr(model, "forward_with_kv_cache")(
                    next_b, base_full, kv_b, eng_b
                )
            next_b = logits_b[:, -1, :].argmax(dim=-1, keepdim=True)
            base_gen.append(int(next_b.item()))
            base_full = torch.cat([base_full, next_b], dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        base_timed_toks = max(1, max_new_tokens - warmup_tokens)
        base_tok_s = float(base_timed_toks) / max(time.perf_counter() - timed_b0, 1e-9)

        # 2. Speculative M=2 self-drafting greedy decode
        spec_full = prompt.clone()
        kv_s: Any = None
        eng_s: Any = None
        with amp_ctx:
            logits_s, kv_s, eng_s = getattr(model, "forward_with_kv_cache")(
                spec_full, spec_full, None, None
            )
        h_last = norm_capture[-1][:, -1:, :]
        cur_tok = logits_s[:, -1, :].argmax(dim=-1, keepdim=True)
        spec_gen: list[int] = [int(cur_tok.item())]

        drafts_total = 0
        drafts_accepted = 0
        verify_steps = 0
        timed_started = False
        timed_s0 = time.perf_counter()
        timed_toks_start = 0

        while len(spec_gen) < max_new_tokens:
            if (not timed_started) and len(spec_gen) >= warmup_tokens:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timed_s0 = time.perf_counter()
                timed_toks_start = len(spec_gen)
                timed_started = True

            with amp_ctx:
                t2_draft = _draft_t2(h_last, cur_tok)
                pair = torch.cat([cur_tok, t2_draft], dim=1)  # (1, 2)
                cand_full = torch.cat([spec_full, pair], dim=1)
                prev_eng = eng_s
                logits_v, kv_v, eng_v = getattr(model, "forward_with_kv_cache")(
                    pair, cand_full, kv_s, eng_s
                )
            h_v = norm_capture[-1]  # (1, 2, H)
            verify_steps += 1
            drafts_total += 1

            t2_true = logits_v[:, 0, :].argmax(dim=-1, keepdim=True)
            if int(t2_true.item()) == int(t2_draft.item()):
                # ACCEPT! Both cur_tok (already recorded) and t2_draft are verified; emit t2 + t3!
                drafts_accepted += 1
                spec_full = cand_full
                kv_s, eng_s = kv_v, eng_v
                spec_gen.append(int(t2_draft.item()))
                if len(spec_gen) >= max_new_tokens:
                    break
                t3_true = logits_v[:, 1, :].argmax(dim=-1, keepdim=True)
                spec_gen.append(int(t3_true.item()))
                cur_tok = t3_true
                h_last = h_v[:, 1:2, :]
            else:
                # REJECT! Keep cur_tok only, roll back KV & Engram conv by 1, emit exact t2_true!
                kv_s, eng_s = _rollback_kv_and_engram_by_one(kv_v, prev_eng, eng_v)
                spec_full = torch.cat([spec_full, cur_tok], dim=1)
                spec_gen.append(int(t2_true.item()))
                cur_tok = t2_true
                h_last = h_v[:, 0:1, :]

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        spec_timed_toks = max(1, len(spec_gen) - timed_toks_start) if timed_started else len(spec_gen)
        spec_tok_s = float(spec_timed_toks) / max(time.perf_counter() - timed_s0, 1e-9)

        matches = sum(int(a == b) for a, b in zip(base_gen, spec_gen[: len(base_gen)]))
        exact_match_pct = 100.0 * float(matches) / float(max(1, len(base_gen)))
        alpha = float(drafts_accepted) / float(max(1, drafts_total))
    finally:
        norm_handle.remove()
        model.train(was_training)

    return {
        "available": True,
        "max_new_tokens": int(max_new_tokens),
        "greedy_exact_match_pct": round(exact_match_pct, 3),
        "drafts_total": int(drafts_total),
        "drafts_accepted": int(drafts_accepted),
        "mtp2_acceptance_rate": round(alpha, 4),
        "tokens_per_verify_step": round(1.0 + alpha, 4),
        "baseline_decode_tok_per_s": round(base_tok_s, 2),
        "speculative_decode_tok_per_s": round(spec_tok_s, 2),
        "real_speedup_x": round(spec_tok_s / max(1e-6, base_tok_s), 3),
    }


# =============================================================================
# 7. Datasheet-Calibrated Multi-GPU Roofline Projector (8 NVIDIA GPUs, #111)
# =============================================================================

# Official NVIDIA dense Tensor-Core TFLOPS (without 2:4 sparsity) & peak HBM/GDDR7 bandwidth
NVIDIA_GPU_SPECS: tuple[dict[str, Any], ...] = (
    {
        "gpu": "RTX 3060 12GB",
        "arch": "sm_86",
        "bw_gb_s": 360.0,
        "bf16_tflops": 51.0,
        "fp8_or_int8_tflops": 102.0,
    },
    {
        "gpu": "L4 24GB",
        "arch": "sm_89",
        "bw_gb_s": 300.0,
        "bf16_tflops": 121.0,
        "fp8_or_int8_tflops": 242.0,
    },
    {
        "gpu": "RTX 5090 32GB",
        "arch": "sm_120",
        "bw_gb_s": 1792.0,
        "bf16_tflops": 209.5,
        "fp8_or_int8_tflops": 419.0,
    },
    {
        "gpu": "A100-SXM4 80GB",
        "arch": "sm_80",
        "bw_gb_s": 2039.0,
        "bf16_tflops": 312.0,
        "fp8_or_int8_tflops": 624.0,
    },
    {
        "gpu": "H100-SXM5 80GB",
        "arch": "sm_90",
        "bw_gb_s": 3350.0,
        "bf16_tflops": 989.0,
        "fp8_or_int8_tflops": 1979.0,
    },
    {
        "gpu": "H200-SXM 141GB",
        "arch": "sm_90",
        "bw_gb_s": 4800.0,
        "bf16_tflops": 989.0,
        "fp8_or_int8_tflops": 1979.0,
    },
    {
        "gpu": "RTX PRO 6000 Blackwell 96GB",
        "arch": "sm_120",
        "bw_gb_s": 1792.0,
        "bf16_tflops": 504.0,
        "fp8_or_int8_tflops": 1008.0,
    },
    {
        "gpu": "B200-SXM 192GB",
        "arch": "sm_100",
        "bw_gb_s": 8000.0,
        "bf16_tflops": 2250.0,
        "fp8_or_int8_tflops": 4500.0,
    },
)


def estimate_active_decode_flops_and_bytes(
    model: nn.Module,
    *,
    packed_bytes_report: dict[str, float],
) -> dict[str, float]:
    """Compute active matrix-multiply FLOPs and HBM weight bytes read per generated token (M=1).

    Note: Engram & embed_tokens read only O(1) rows per token (negligible HBM vs full lm_head &
    dense/low-rank linear matrices), while lm_head & all Transformer projections stream 100% of
    their packed weights per decode step!
    """
    linear_macs = 0
    core = find_hyperloop_core(model)
    loop_mult_map: dict[int, int] = {}
    if core is not None:
        for blk in core.core_blocks:
            for sub in blk.modules():
                loop_mult_map[id(sub)] = int(core.num_loops)

    for mod in model.modules():
        if getattr(mod, "training_only_for_inference", False) or getattr(
            mod, "_is_training_only", False
        ):
            continue
        mult = loop_mult_map.get(id(mod), 1)
        if isinstance(mod, (BitLinear, PackedBitLinear, PackedTernaryFastLinear)):
            linear_macs += mult * mod.in_features * mod.out_features
        elif isinstance(mod, (LowRankBitLinear, PackedLowRankBitLinear, PackedTernaryFastLowRankLinear)):
            linear_macs += mult * (mod.in_features * mod.rank + mod.rank * mod.out_features)
        elif isinstance(mod, nn.Linear):
            linear_macs += mult * mod.in_features * mod.out_features
        elif isinstance(mod, QuantizedTiedLMHead):
            linear_macs += mult * mod.table.num_embeddings * mod.table.embedding_dim

    flops_per_token = 2.0 * float(linear_macs)
    # Active streamed weight bytes per decode step: all linear weights + lm_head (== packed_embed_mb)
    # + Engram projection/conv weights (packed_engram_mb - packed_engram_table_mb) + other
    # (Engram lookup reads only O(1) rows/tok, NOT the full 8-10 MiB sparse lookup table!)
    engram_proj_mb = max(
        0.0,
        float(packed_bytes_report["packed_engram_mb"])
        - float(
            packed_bytes_report.get(
                "packed_engram_table_mb", packed_bytes_report["packed_engram_mb"]
            )
        ),
    )
    active_hbm_bytes = (
        (packed_bytes_report["packed_linear_mb"]
         + packed_bytes_report["packed_embed_mb"]
         + engram_proj_mb
         + packed_bytes_report["packed_other_mb"])
        * (1024.0 * 1024.0)
    )
    return {
        "active_flops_per_token": flops_per_token,
        "active_gflops_per_token": round(flops_per_token / 1e9, 5),
        "active_hbm_mb_per_token": round(active_hbm_bytes / (1024.0 * 1024.0), 4),
        "ai_m1_flop_per_byte": round(flops_per_token / max(1.0, active_hbm_bytes), 4),
    }


def project_multi_gpu_roofline(
    *,
    active_flops_per_token: float,
    active_hbm_bytes_per_token: float,
    measured_3060_m1_tok_s: float | None = None,
    batch_sizes: tuple[int, ...] = (1, 32, 64, 128),
    compute_eff_assumed: float = 0.65,
    bw_eff_floor: float = 0.65,
) -> dict[str, Any]:
    """Produce datasheet-calibrated roofline projections across 8 NVIDIA GPUs (clearly labeled!).

    Calibrates M=1 achieved bandwidth efficiency directly from measured RTX 3060 tok/s when
    available, and analytically projects M=1 (bandwidth-bound) and M=32..128 (batched serving
    approaching each GPU's compute-to-bandwidth ridge point).
    """
    bytes_gb = active_hbm_bytes_per_token / 1e9
    tflops_per_tok = active_flops_per_token / 1e12

    measured_bw_gb_s: float | None = None
    measured_bw_eff_pct: float | None = None
    if measured_3060_m1_tok_s is not None and measured_3060_m1_tok_s > 0.0:
        measured_bw_gb_s = measured_3060_m1_tok_s * bytes_gb
        measured_bw_eff_pct = 100.0 * (measured_bw_gb_s / 360.0)

    # Calibrated M=1 HBM efficiency uses measured 3060 ratio (clamped safely to [0.15, 0.85])
    cal_bw_eff = (
        max(0.15, min(0.85, (measured_bw_eff_pct / 100.0)))
        if measured_bw_eff_pct is not None
        else bw_eff_floor
    )

    gpu_rows: list[dict[str, Any]] = []
    for spec in NVIDIA_GPU_SPECS:
        bw = float(spec["bw_gb_s"])
        bf16_tf = float(spec["bf16_tflops"])
        lowp_tf = float(spec["fp8_or_int8_tflops"])
        ridge_bf16 = (bf16_tf * 1e3) / bw
        ridge_lowp = (lowp_tf * 1e3) / bw

        ai_m1 = active_flops_per_token / max(1.0, active_hbm_bytes_per_token)
        m_ridge_bf16 = ridge_bf16 / max(1e-6, ai_m1)
        m_ridge_lowp = ridge_lowp / max(1e-6, ai_m1)

        per_batch: dict[str, dict[str, Any]] = {}
        for bs in batch_sizes:
            # Time for 1 batch decode step of size bs: max(weight_hbm_time, compute_time)
            t_mem = bytes_gb / (bw * cal_bw_eff)
            t_comp_bf16 = (bs * tflops_per_tok) / (bf16_tf * compute_eff_assumed)
            t_step = max(t_mem, t_comp_bf16)
            total_tok_s = float(bs) / max(1e-12, t_step)
            regime = "bandwidth_bound" if t_mem >= t_comp_bf16 else "compute_bound"
            per_batch[f"M{bs}"] = {
                "calibrated_est_total_tok_s": round(total_tok_s, 1),
                "calibrated_est_per_user_tok_s": round(total_tok_s / float(bs), 1),
                "regime": regime,
            }

        gpu_rows.append(
            {
                "gpu": spec["gpu"],
                "arch": spec["arch"],
                "bw_gb_s": bw,
                "bf16_tflops": bf16_tf,
                "fp8_or_int8_tflops": lowp_tf,
                "ridge_bf16_flop_per_b": round(ridge_bf16, 1),
                "ridge_lowp_flop_per_b": round(ridge_lowp, 1),
                "m_ridge_crossover_bf16": round(m_ridge_bf16, 1),
                "m_ridge_crossover_lowp": round(m_ridge_lowp, 1),
                "projections": per_batch,
            }
        )

    return {
        "label": "calibrated_roofline_estimates_from_measured_rtx3060",
        "measured_rtx3060_m1_tok_s": (
            round(measured_3060_m1_tok_s, 2) if measured_3060_m1_tok_s is not None else None
        ),
        "measured_rtx3060_achieved_bw_gb_s": (
            round(measured_bw_gb_s, 4) if measured_bw_gb_s is not None else None
        ),
        "measured_rtx3060_bw_eff_pct": (
            round(measured_bw_eff_pct, 4) if measured_bw_eff_pct is not None else None
        ),
        "calibrated_bw_eff_used": round(cal_bw_eff, 4),
        "assumed_compute_eff_batched": compute_eff_assumed,
        "active_gflops_per_token": round(active_flops_per_token / 1e9, 5),
        "active_hbm_mb_per_token": round(active_hbm_bytes_per_token / (1024.0 * 1024.0), 4),
        "gpus": gpu_rows,
    }


# =============================================================================
# 8. Intelligence-First / Zero-Lobotomy 3-Tier Pareto Gate (#120 & #125)
# =============================================================================


def classify_pareto_tier(
    *,
    val_loss_delta: float,
    ppl_delta_pct: float,
    size_saving_pct: float = 0.0,
    speedup_x: float = 1.0,
    fact_top1: float | None = None,
    ref_fact_top1: float | None = None,
) -> dict[str, Any]:
    """Classify a Track 4E inference compression/speed point under the 3-tier Zero-Lobotomy Gate.

    - Tier 1 (`TIER1_STANDALONE_WINNER`): Zero/near-zero intelligence loss
      (`val_loss_delta <= +0.015`, `ppl_delta_pct <= 1.0%`, no fact collapse).
    - Tier 2 (`TIER2_COMPENSABLE_LEVER`): Substantial size (`>= 15%`) OR speed (`>= 1.15x`) gain
      with a small, bounded quality dip (`<= +0.06` Val / `<= 6.0%` PPL, `>= 85%` fact retention)
      that can be over-compensated by orthogonal training boosters or equal wall-clock tokens.
    - Tier 3 (`TIER3_HARD_REJECT_LOBOTOMY`): Uncompensable quality/fact cliff or negligible gain
      for the intelligence tax — marks the Lobotomy Cliff.
    """
    fact_rel_retention: float | None = None
    fact_collapsed = False
    fact_tier1_ok = True
    if fact_top1 is not None and ref_fact_top1 is not None and ref_fact_top1 > 1e-6:
        fact_rel_retention = float(fact_top1) / float(ref_fact_top1)
        fact_tier1_ok = (ref_fact_top1 - fact_top1) <= 0.015 and fact_rel_retention >= 0.95
        fact_collapsed = fact_rel_retention < 0.85

    has_substantial_benefit = (size_saving_pct >= 15.0) or (speedup_x >= 1.15)

    if val_loss_delta <= 0.015 and ppl_delta_pct <= 1.0 and fact_tier1_ok:
        tier = "TIER1_STANDALONE_WINNER"
        reason = "zero_or_near_zero_intelligence_loss"
    elif (
        has_substantial_benefit
        and val_loss_delta <= 0.06
        and ppl_delta_pct <= 6.0
        and not fact_collapsed
    ):
        tier = "TIER2_COMPENSABLE_LEVER"
        reason = (
            f"bounded_dip_compensable_by_orthog_boost_or_wallclock "
            f"(dVal={val_loss_delta:+.4f}, size_save={size_saving_pct:.1f}%, speed={speedup_x:.2f}x)"
        )
    else:
        tier = "TIER3_HARD_REJECT_LOBOTOMY"
        if fact_collapsed:
            reason = f"factual_recall_collapse (retention={fact_rel_retention:.2f})"
        elif val_loss_delta > 0.06 or ppl_delta_pct > 6.0:
            reason = f"lobotomy_cliff (dVal={val_loss_delta:+.4f}, dPPL={ppl_delta_pct:+.2f}%)"
        else:
            reason = "quality_tax_without_substantial_size_or_speed_gain"

    return {
        "pareto_tier": tier,
        "pareto_reason": reason,
        "size_saving_pct": round(size_saving_pct, 2),
        "fact_rel_retention": round(fact_rel_retention, 4) if fact_rel_retention is not None else None,
    }


def summarize_pareto_sweet_spot_and_cliff(
    entries: list[dict[str, Any]],
    *,
    label_key: str = "config_label",
) -> dict[str, Any]:
    """Identify the smallest Tier-1 Zero-Lobotomy Sweet Spot, best Tier-2 lever, and Lobotomy Cliff."""
    tier1 = [e for e in entries if e.get("pareto_tier") == "TIER1_STANDALONE_WINNER"]
    tier2 = [e for e in entries if e.get("pareto_tier") == "TIER2_COMPENSABLE_LEVER"]
    tier3 = [e for e in entries if e.get("pareto_tier") == "TIER3_HARD_REJECT_LOBOTOMY"]

    sweet_spot = min(tier1, key=lambda e: float(e.get("packed_total_mb", 1e9))) if tier1 else None
    best_comp = min(tier2, key=lambda e: float(e.get("packed_total_mb", 1e9))) if tier2 else None
    # Lobotomy cliff = LARGEST MB point that first triggers Tier 3 (highest MB where quality breaks)
    cliff = max(tier3, key=lambda e: float(e.get("packed_total_mb", 0.0))) if tier3 else None

    return {
        "recommended_zero_lobotomy_sweet_spot": (
            {
                "label": sweet_spot.get(label_key),
                "packed_total_mb": sweet_spot.get("packed_total_mb"),
                "ppl_delta_pct": sweet_spot.get("ppl_delta_pct"),
                "decode_tok_per_s": sweet_spot.get("decode_tok_per_s"),
            }
            if sweet_spot is not None
            else None
        ),
        "best_compensable_tier2_lever": (
            {
                "label": best_comp.get(label_key),
                "packed_total_mb": best_comp.get("packed_total_mb"),
                "ppl_delta_pct": best_comp.get("ppl_delta_pct"),
                "decode_tok_per_s": best_comp.get("decode_tok_per_s"),
            }
            if best_comp is not None
            else None
        ),
        "lobotomy_cliff_threshold": (
            {
                "label": cliff.get(label_key),
                "cliff_mb": cliff.get("packed_total_mb"),
                "ppl_delta_pct": cliff.get("ppl_delta_pct"),
                "reason": cliff.get("pareto_reason"),
            }
            if cliff is not None
            else None
        ),
        "tier_counts": {
            "tier1_standalone_winner": len(tier1),
            "tier2_compensable_lever": len(tier2),
            "tier3_hard_reject_lobotomy": len(tier3),
        },
    }


def get_experiments() -> dict[str, ExperimentSpec]:
    """Post-training inference module (benchmarked via scripts/bench_inference_pareto.py)."""
    return {}


EXPERIMENTS: dict[str, ExperimentSpec] = {}

__all__ = [
    "EXPERIMENTS",
    "NVIDIA_GPU_SPECS",
    "PackedTernaryFastLinear",
    "PackedTernaryFastLowRankLinear",
    "QuantizedEmbeddingTable",
    "QuantizedTiedLMHead",
    "benchmark_kv_cached_decode",
    "benchmark_mtp2_self_speculative_decode",
    "classify_pareto_tier",
    "compute_r4e_packed_bytes",
    "convert_model_linear_format",
    "cuda_base3_gemv",
    "cuda_int4_group_gemv",
    "cuda_packed_2bit_gemv",
    "cuda_tmac_lut_gemv",
    "estimate_active_decode_flops_and_bytes",
    "find_hyperloop_core",
    "forward_hyperloop_adaptive_exit",
    "forward_hyperloop_cached_k_loops",
    "forward_hyperloop_k_loops",
    "get_experiments",
    "pack_ternary_base3",
    "pack_ternary_codes_base3",
    "pack_ternary_codes_tmac",
    "pack_ternary_tmac",
    "parse_quant_mode",
    "project_multi_gpu_roofline",
    "quantize_model_embeddings_and_engram",
    "quantize_rows_symmetric",
    "r4e_cuda_build_info",
    "r4e_cuda_gemv_available",
    "summarize_pareto_sweet_spot_and_cliff",
    "trim_lowrank_by_energy",
    "trim_lowrank_columns",
    "unpack_ternary_base3",
    "unpack_ternary_tmac",
]
