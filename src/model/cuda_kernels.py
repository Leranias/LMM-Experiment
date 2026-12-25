"""Lazy JIT builder & ctypes loader for pure-C native CUDA kernels (src/model/cuda_kernels.cu).

Builds a tiny shared library (.dll on Windows, .so on Linux) inside `.cuda_cache/` keyed by
(source SHA-256, GPU sm_XY). Requires zero PyTorch C++ headers (no ABI mismatch across CUDA
12.x / 13.x or MSVC versions) and gracefully falls back to False if `nvcc` is unavailable.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Any

import torch

_CU_PATH = Path(__file__).resolve().parent / "cuda_kernels.cu"
_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cuda_cache"

_LIB_INITIALIZED = False
_LIB: ctypes.CDLL | None = None
_BUILD_ERROR: str | None = None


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


def _load_or_build_lib() -> ctypes.CDLL | None:
    global _LIB_INITIALIZED, _LIB, _BUILD_ERROR
    if _LIB_INITIALIZED:
        return _LIB
    _LIB_INITIALIZED = True

    if not torch.cuda.is_available() or not _CU_PATH.is_file():
        _BUILD_ERROR = "CUDA unavailable or cuda_kernels.cu missing."
        return None
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        _BUILD_ERROR = "nvcc not found on PATH."
        return None

    major, minor = torch.cuda.get_device_capability(0)
    arch_tag = f"sm_{major}{minor}"
    src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lib_path = _CACHE_DIR / f"lmm_cuda_kernels_{arch_tag}_{src_hash}{ext}"

    if not lib_path.is_file():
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
        cmd.extend([str(_CU_PATH), "-o", str(lib_path)])

        proc = subprocess.run(cmd, env=_build_env(), capture_output=True, text=True)
        if proc.returncode != 0 or not lib_path.is_file():
            _BUILD_ERROR = (proc.stderr or proc.stdout)[-800:]
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        adam_args = [
            ctypes.c_void_p,   # w_ptr
            ctypes.c_void_p,   # g_ptr
            ctypes.c_void_p,   # mq_ptr
            ctypes.c_void_p,   # msc_ptr
            ctypes.c_void_p,   # vq_ptr
            ctypes.c_void_p,   # vsc_ptr
            ctypes.c_int64,    # n_elems
            ctypes.c_int,      # block_size
            ctypes.c_float,    # beta1
            ctypes.c_float,    # beta2
            ctypes.c_float,    # eps
            ctypes.c_float,    # decay_factor
            ctypes.c_float,    # step_size
            ctypes.c_float,    # inv_sqrt_bc2
            ctypes.c_uint32,   # rng_seed
            ctypes.c_int,      # use_sr
            ctypes.c_int,      # use_state_sr
            ctypes.c_void_p,   # stream_ptr
        ]
        lib.launch_bf16_sr_int8_adamw.argtypes = adam_args
        lib.launch_bf16_sr_int8_adamw.restype = ctypes.c_int

        lib.launch_bf16_sr_int4_adamw.argtypes = adam_args
        lib.launch_bf16_sr_int4_adamw.restype = ctypes.c_int

        lib.launch_quant_act_int8_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_quant_act_int8_bf16.restype = ctypes.c_int

        lib.launch_quant_ternary_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_quant_ternary_bf16.restype = ctypes.c_int

        lib.launch_pack_ternary_2bit_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_pack_ternary_2bit_bf16.restype = ctypes.c_int

        unpack_args = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_unpack_ternary_2bit_to_int8.argtypes = unpack_args
        lib.launch_unpack_ternary_2bit_to_int8.restype = ctypes.c_int
        lib.launch_unpack_ternary_2bit_to_bf16.argtypes = unpack_args
        lib.launch_unpack_ternary_2bit_to_bf16.restype = ctypes.c_int

        lib.launch_fp8_e4m3_sr_int4_adamw.argtypes = [
            ctypes.c_void_p,   # w_fp8
            ctypes.c_void_p,   # g
            ctypes.c_void_p,   # mq
            ctypes.c_void_p,   # msc
            ctypes.c_void_p,   # vq
            ctypes.c_void_p,   # vsc
            ctypes.c_int64,    # n_elems
            ctypes.c_int,      # block_size
            ctypes.c_float,    # beta1
            ctypes.c_float,    # beta2
            ctypes.c_float,    # eps
            ctypes.c_float,    # decay_factor
            ctypes.c_float,    # step_size
            ctypes.c_float,    # inv_sqrt_bc2
            ctypes.c_float,    # w_scale
            ctypes.c_uint32,   # rng_seed
            ctypes.c_int,      # use_sr
            ctypes.c_int,      # use_state_sr
            ctypes.c_void_p,   # stream
        ]
        lib.launch_fp8_e4m3_sr_int4_adamw.restype = ctypes.c_int

        lib.launch_int8_master_sr_int4_adamw.argtypes = [
            ctypes.c_void_p,   # w_q
            ctypes.c_void_p,   # w_sc
            ctypes.c_void_p,   # g
            ctypes.c_void_p,   # mq
            ctypes.c_void_p,   # msc
            ctypes.c_void_p,   # vq
            ctypes.c_void_p,   # vsc
            ctypes.c_int64,    # n_elems
            ctypes.c_int,      # block_size
            ctypes.c_float,    # beta1
            ctypes.c_float,    # beta2
            ctypes.c_float,    # eps
            ctypes.c_float,    # decay_factor
            ctypes.c_float,    # step_size
            ctypes.c_float,    # inv_sqrt_bc2
            ctypes.c_uint32,   # rng_seed
            ctypes.c_int,      # use_sr
            ctypes.c_int,      # use_state_sr
            ctypes.c_void_p,   # stream
        ]
        lib.launch_int8_master_sr_int4_adamw.restype = ctypes.c_int

        lib.launch_dequant_fp8_e4m3_to_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_dequant_fp8_e4m3_to_bf16.restype = ctypes.c_int

        lib.launch_dequant_int8_block_to_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_dequant_int8_block_to_bf16.restype = ctypes.c_int

        _LIB = lib
    except Exception as exc:
        _BUILD_ERROR = f"Failed to load compiled CUDA kernel DLL: {exc}"
        _LIB = None
    return _LIB


def cuda_kernels_available() -> bool:
    return _load_or_build_lib() is not None


def cuda_kernels_build_error() -> str | None:
    _load_or_build_lib()
    return _BUILD_ERROR


def _bump_tensor_version(t: torch.Tensor) -> None:
    """Increment PyTorch's TensorImpl version counter after external in-place CUDA writes.

    Required so autograd and `(data_ptr, _version)` weight caches (e.g. BitLinear/LowRankBitLinear
    `cache_quantized_weights=True`) invalidate immediately after every optimizer step.
    """
    inc = getattr(torch._C, "_increment_version", None)
    if inc is not None:
        inc([t])
    else:
        t.detach().reshape(-1)[:0].zero_()


def cuda_bf16_sr_int8_adamw_inplace(
    w: torch.Tensor,
    g: torch.Tensor,
    m_q: torch.Tensor,
    m_sc: torch.Tensor,
    v_q: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    rng_seed: int,
    use_sr: bool,
    use_state_sr: bool,
) -> bool:
    """Launch 1-pass native CUDA BF16+SR+int8 AdamW directly in-place on `w`. Returns False if unavailable."""
    if (
        not w.is_cuda
        or w.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or not w.is_contiguous()
        or not g.is_contiguous()
        or block_size < 32
        or block_size > 512
        or torch.compiler.is_compiling()
    ):
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False
    stream = torch.cuda.current_stream(w.device).cuda_stream
    err = lib.launch_bf16_sr_int8_adamw(
        w.data_ptr(),
        g.data_ptr(),
        m_q.data_ptr(),
        m_sc.data_ptr(),
        v_q.data_ptr(),
        v_sc.data_ptr(),
        int(w.numel()),
        int(block_size),
        float(beta1),
        float(beta2),
        float(eps),
        float(decay_factor),
        float(step_size),
        float(inv_sqrt_bc2),
        int(rng_seed) & 0xFFFFFFFF,
        1 if use_sr else 0,
        1 if use_state_sr else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_bf16_sr_int8_adamw failed with CUDA error {err}")
    _bump_tensor_version(w)
    return True


def cuda_bf16_sr_int4_adamw_inplace(
    w: torch.Tensor,
    g: torch.Tensor,
    m_q_packed: torch.Tensor,
    m_sc: torch.Tensor,
    v_q_packed: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    rng_seed: int,
    use_sr: bool,
    use_state_sr: bool,
) -> bool:
    """Launch 1-pass native CUDA BF16+SR+int4 AdamW directly in-place on `w`. Returns False if unavailable."""
    if (
        not w.is_cuda
        or w.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or not w.is_contiguous()
        or not g.is_contiguous()
        or block_size < 64
        or block_size > 1024
        or (block_size % 2 != 0)
        or torch.compiler.is_compiling()
    ):
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False
    stream = torch.cuda.current_stream(w.device).cuda_stream
    err = lib.launch_bf16_sr_int4_adamw(
        w.data_ptr(),
        g.data_ptr(),
        m_q_packed.data_ptr(),
        m_sc.data_ptr(),
        v_q_packed.data_ptr(),
        v_sc.data_ptr(),
        int(w.numel()),
        int(block_size),
        float(beta1),
        float(beta2),
        float(eps),
        float(decay_factor),
        float(step_size),
        float(inv_sqrt_bc2),
        int(rng_seed) & 0xFFFFFFFF,
        1 if use_sr else 0,
        1 if use_state_sr else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_bf16_sr_int4_adamw failed with CUDA error {err}")
    _bump_tensor_version(w)
    return True


def cuda_quant_act_int8_bf16(
    x_2d: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """1-pass native CUDA per-token absmax + int8 activation quant for contiguous BF16 [M, K]."""
    if (
        not x_2d.is_cuda
        or x_2d.dtype != torch.bfloat16
        or x_2d.ndim != 2
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    x_c = x_2d.contiguous()
    m, k = x_c.shape
    y_i8 = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
    sx = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    err = lib.launch_quant_act_int8_bf16(
        x_c.data_ptr(), y_i8.data_ptr(), sx.data_ptr(), int(m), int(k), float(eps), stream
    )
    if err != 0:
        raise RuntimeError(f"launch_quant_act_int8_bf16 failed with CUDA error {err}")
    return y_i8, sx


def cuda_quant_ternary_bf16(
    w: torch.Tensor,
    sw: torch.Tensor,
    is_binary: bool = False,
) -> torch.Tensor | None:
    """1-pass native CUDA ternary/binary weight quant for contiguous BF16 weights."""
    if not w.is_cuda or w.dtype != torch.bfloat16 or torch.compiler.is_compiling():
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    w_c = w.contiguous()
    sw_c = sw.contiguous()
    out = torch.empty(w_c.shape, device=w_c.device, dtype=torch.int8)
    stream = torch.cuda.current_stream(w_c.device).cuda_stream
    err = lib.launch_quant_ternary_bf16(
        w_c.data_ptr(),
        out.data_ptr(),
        sw_c.data_ptr(),
        int(w_c.numel()),
        1 if is_binary else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_quant_ternary_bf16 failed with CUDA error {err}")
    return out


def cuda_pack_ternary_2bit_bf16(
    w: torch.Tensor,
    sw: torch.Tensor,
    *,
    out_packed: torch.Tensor | None = None,
    is_binary: bool = False,
) -> torch.Tensor | None:
    """1-pass native CUDA BF16 -> 2-bit packed uint8 (4 ternary weights/byte)."""
    if not w.is_cuda or w.dtype != torch.bfloat16 or w.ndim != 2 or torch.compiler.is_compiling():
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    w_c = w.contiguous()
    sw_c = sw.contiguous()
    rows, cols = w_c.shape
    packed_cols = (cols + 3) // 4
    if out_packed is None:
        packed = torch.empty((rows, packed_cols), device=w_c.device, dtype=torch.uint8)
    else:
        packed = out_packed
    stream = torch.cuda.current_stream(w_c.device).cuda_stream
    err = lib.launch_pack_ternary_2bit_bf16(
        w_c.data_ptr(),
        packed.data_ptr(),
        sw_c.data_ptr(),
        int(rows),
        int(cols),
        1 if is_binary else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_pack_ternary_2bit_bf16 failed with CUDA error {err}")
    return packed


def cuda_unpack_ternary_2bit(
    packed: torch.Tensor,
    cols: int,
    *,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """1-pass native CUDA 2-bit uint8 -> int8 or bfloat16 ternary matrix."""
    if not packed.is_cuda or packed.dtype != torch.uint8 or packed.ndim != 2 or torch.compiler.is_compiling():
        return None
    if dtype not in (torch.int8, torch.bfloat16):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    p_c = packed.contiguous()
    rows = p_c.shape[0]
    res = torch.empty((rows, cols), device=p_c.device, dtype=dtype) if out is None else out
    stream = torch.cuda.current_stream(p_c.device).cuda_stream
    fn = (
        lib.launch_unpack_ternary_2bit_to_int8
        if dtype == torch.int8
        else lib.launch_unpack_ternary_2bit_to_bf16
    )
    err = fn(p_c.data_ptr(), res.data_ptr(), int(rows), int(cols), stream)
    if err != 0:
        raise RuntimeError(f"launch_unpack_ternary_2bit ({dtype}) failed with CUDA error {err}")
    return res


def cuda_fp8_e4m3_sr_int4_adamw_inplace(
    w_fp8_u8: torch.Tensor,
    g: torch.Tensor,
    m_q_packed: torch.Tensor,
    m_sc: torch.Tensor,
    v_q_packed: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    w_scale: float = 1.0,
    rng_seed: int,
    use_sr: bool,
    use_state_sr: bool,
) -> bool:
    """1-pass native CUDA FP8 E4M3FN master weight + SR + INT4 optimizer states (2.03 B/param)."""
    if (
        not w_fp8_u8.is_cuda
        or w_fp8_u8.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or g.dtype != torch.bfloat16
        or not w_fp8_u8.is_contiguous()
        or not g.is_contiguous()
        or block_size < 64
        or block_size > 1024
        or (block_size % 2 != 0)
        or torch.compiler.is_compiling()
    ):
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False
    stream = torch.cuda.current_stream(w_fp8_u8.device).cuda_stream
    err = lib.launch_fp8_e4m3_sr_int4_adamw(
        w_fp8_u8.data_ptr(),
        g.data_ptr(),
        m_q_packed.data_ptr(),
        m_sc.data_ptr(),
        v_q_packed.data_ptr(),
        v_sc.data_ptr(),
        int(w_fp8_u8.numel()),
        int(block_size),
        float(beta1),
        float(beta2),
        float(eps),
        float(decay_factor),
        float(step_size),
        float(inv_sqrt_bc2),
        float(w_scale),
        int(rng_seed) & 0xFFFFFFFF,
        1 if use_sr else 0,
        1 if use_state_sr else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_fp8_e4m3_sr_int4_adamw failed with CUDA error {err}")
    _bump_tensor_version(w_fp8_u8)
    return True


def cuda_int8_master_sr_int4_adamw_inplace(
    w_q: torch.Tensor,
    w_sc: torch.Tensor,
    g: torch.Tensor,
    m_q_packed: torch.Tensor,
    m_sc: torch.Tensor,
    v_q_packed: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    rng_seed: int,
    use_sr: bool,
    use_state_sr: bool,
) -> bool:
    """1-pass native CUDA Block-Scaled INT8 master weight + SR + INT4 optimizer states (2.05 B/param)."""
    if (
        not w_q.is_cuda
        or w_q.dtype != torch.int8
        or g.dtype != torch.bfloat16
        or not w_q.is_contiguous()
        or not g.is_contiguous()
        or block_size < 64
        or block_size > 1024
        or (block_size % 2 != 0)
        or torch.compiler.is_compiling()
    ):
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False
    stream = torch.cuda.current_stream(w_q.device).cuda_stream
    err = lib.launch_int8_master_sr_int4_adamw(
        w_q.data_ptr(),
        w_sc.data_ptr(),
        g.data_ptr(),
        m_q_packed.data_ptr(),
        m_sc.data_ptr(),
        v_q_packed.data_ptr(),
        v_sc.data_ptr(),
        int(w_q.numel()),
        int(block_size),
        float(beta1),
        float(beta2),
        float(eps),
        float(decay_factor),
        float(step_size),
        float(inv_sqrt_bc2),
        int(rng_seed) & 0xFFFFFFFF,
        1 if use_sr else 0,
        1 if use_state_sr else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_int8_master_sr_int4_adamw failed with CUDA error {err}")
    _bump_tensor_version(w_q)
    return True


def cuda_dequant_fp8_e4m3_to_bf16(
    w_fp8_u8: torch.Tensor,
    w_scale: float = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """1-pass native CUDA FP8 E4M3FN uint8 -> BF16 dequantization (works on sm_86 Ampere!)."""
    if not w_fp8_u8.is_cuda or w_fp8_u8.dtype not in (torch.uint8, torch.float8_e4m3fn) or torch.compiler.is_compiling():
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    w_c = w_fp8_u8.contiguous()
    res = torch.empty(w_c.shape, device=w_c.device, dtype=torch.bfloat16) if out is None else out
    stream = torch.cuda.current_stream(w_c.device).cuda_stream
    err = lib.launch_dequant_fp8_e4m3_to_bf16(
        w_c.data_ptr(), res.data_ptr(), int(w_c.numel()), float(w_scale), stream
    )
    if err != 0:
        raise RuntimeError(f"launch_dequant_fp8_e4m3_to_bf16 failed with CUDA error {err}")
    return res


def cuda_dequant_int8_block_to_bf16(
    w_q: torch.Tensor,
    w_sc: torch.Tensor,
    block_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """1-pass native CUDA block-scaled INT8 -> BF16 dequantization."""
    if not w_q.is_cuda or w_q.dtype != torch.int8 or torch.compiler.is_compiling():
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    w_c = w_q.contiguous()
    s_c = w_sc.contiguous()
    res = torch.empty(w_c.shape, device=w_c.device, dtype=torch.bfloat16) if out is None else out
    stream = torch.cuda.current_stream(w_c.device).cuda_stream
    err = lib.launch_dequant_int8_block_to_bf16(
        w_c.data_ptr(), s_c.data_ptr(), res.data_ptr(), int(w_c.numel()), int(block_size), stream
    )
    if err != 0:
        raise RuntimeError(f"launch_dequant_int8_block_to_bf16 failed with CUDA error {err}")
    return res
