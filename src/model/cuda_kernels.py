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
import struct
import subprocess
import time
from typing import Any, Optional

import torch

_CU_PATH = Path(__file__).resolve().parent / "cuda_kernels.cu"
_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cuda_cache"

_LIB_INITIALIZED = False
_LIB: ctypes.CDLL | None = None
_BUILD_ERROR: str | None = None
_CACHE_INFO: dict[str, Any] = {}


def _resolve_cuda_cache_dir() -> Path:
    """Resolve persistent compiled kernel cache dir (supports LMM_CUDA_CACHE_DIR on Google Drive)."""
    env_dir = os.environ.get("LMM_CUDA_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return _DEFAULT_CACHE_DIR


def _detect_cutlass_include_dir() -> str | None:
    """Detect optional CUTLASS headers if installed via LMM_CUTLASS_INCLUDE_DIR or standard paths."""
    env_inc = os.environ.get("LMM_CUTLASS_INCLUDE_DIR", "").strip()
    if env_inc:
        p = Path(env_inc).expanduser()
        if (p / "cutlass" / "cutlass.h").is_file():
            return str(p)
    for cand in (
        Path("/usr/local/include"),
        Path("/usr/include"),
        Path("/opt/cutlass/include"),
    ):
        if (cand / "cutlass" / "cutlass.h").is_file():
            return str(cand)
    return None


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
    global _LIB_INITIALIZED, _LIB, _BUILD_ERROR, _CACHE_INFO
    if _LIB_INITIALIZED:
        return _LIB
    _LIB_INITIALIZED = True
    t_load0 = time.perf_counter()

    if not torch.cuda.is_available() or not _CU_PATH.is_file():
        _BUILD_ERROR = "CUDA unavailable or cuda_kernels.cu missing."
        _CACHE_INFO = {
            "cache_dir": str(_resolve_cuda_cache_dir()),
            "lib_path": None,
            "cache_hit": False,
            "load_time_ms": round((time.perf_counter() - t_load0) * 1e3, 2),
            "arch_tag": None,
            "sm80_available": False,
            "cutlass_include_dir": _detect_cutlass_include_dir(),
        }
        return None

    major, minor = torch.cuda.get_device_capability(0)
    arch_tag = f"sm_{major}{minor}"
    src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    cache_dir = _resolve_cuda_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"lmm_cuda_kernels_{arch_tag}_{src_hash}{ext}"
    cache_hit = lib_path.is_file()

    if not cache_hit:
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            _BUILD_ERROR = "nvcc not found on PATH."
            _CACHE_INFO = {
                "cache_dir": str(cache_dir),
                "lib_path": str(lib_path),
                "cache_hit": False,
                "load_time_ms": round((time.perf_counter() - t_load0) * 1e3, 2),
                "arch_tag": arch_tag,
                "sm80_available": False,
                "cutlass_include_dir": _detect_cutlass_include_dir(),
            }
            return None

        tmp_lib_path = cache_dir / f".tmp_{os.getpid()}_{lib_path.name}"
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
        cmd.extend([str(_CU_PATH), "-o", str(tmp_lib_path)])

        proc = subprocess.run(cmd, env=_build_env(), capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_lib_path.is_file():
            try:
                tmp_lib_path.unlink(missing_ok=True)
            except OSError:
                pass
            _BUILD_ERROR = (proc.stderr or proc.stdout)[-800:]
            return None
        try:
            os.replace(tmp_lib_path, lib_path)
        except OSError:
            if not lib_path.is_file():
                shutil.move(str(tmp_lib_path), str(lib_path))
            else:
                try:
                    tmp_lib_path.unlink(missing_ok=True)
                except OSError:
                    pass
        # Clean up MSVC sidecar .exp/.lib temp files if created alongside tmp_lib_path
        if is_win:
            for side_ext in (".exp", ".lib"):
                try:
                    tmp_lib_path.with_suffix(side_ext).unlink(missing_ok=True)
                except OSError:
                    pass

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

        adam_multi_args = [
            ctypes.c_void_p,   # static_dev_ptr
            ctypes.c_void_p,   # static_host_ptr (optional, NULL when cached)
            ctypes.c_void_p,   # dyn_dev_ptr
            ctypes.c_void_p,   # dyn_host_ptr (optional pinned H2D)
            ctypes.c_int,      # num_tensors
            ctypes.c_int64,    # total_blocks
            ctypes.c_int,      # block_size
            ctypes.c_float,    # beta1
            ctypes.c_float,    # beta2
            ctypes.c_float,    # eps
            ctypes.c_float,    # decay_factor
            ctypes.c_float,    # step_size
            ctypes.c_float,    # inv_sqrt_bc2
            ctypes.c_int,      # use_sr
            ctypes.c_int,      # use_state_sr
            ctypes.c_void_p,   # stream_ptr
        ]
        lib.launch_bf16_sr_int8_adamw_multi.argtypes = adam_multi_args
        lib.launch_bf16_sr_int8_adamw_multi.restype = ctypes.c_int

        lib.launch_bf16_sr_int4_adamw_multi.argtypes = adam_multi_args
        lib.launch_bf16_sr_int4_adamw_multi.restype = ctypes.c_int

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

        lib.launch_dequant_fp8_e4m3_to_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_dequant_fp8_e4m3_to_bf16.restype = ctypes.c_int

        lib.launch_quant_ternary_scaled_bf16.argtypes = [
            ctypes.c_void_p,   # w
            ctypes.c_void_p,   # out_i8 (or NULL)
            ctypes.c_void_p,   # out_w_scaled
            ctypes.c_void_p,   # out_fp8 (or NULL)
            ctypes.c_void_p,   # scale_ptr
            ctypes.c_int64,    # n_elems
            ctypes.c_int,      # is_binary
            ctypes.c_void_p,   # stream
        ]
        lib.launch_quant_ternary_scaled_bf16.restype = ctypes.c_int

        lib.launch_quant_act_int8_dequant_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_quant_act_int8_dequant_bf16.restype = ctypes.c_int

        lib.launch_dequant_act_int8_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_dequant_act_int8_bf16.restype = ctypes.c_int

        lib.launch_int32_dequant_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_int32_dequant_bf16.restype = ctypes.c_int

        lib.launch_rope_single_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_rope_single_bf16.restype = ctypes.c_int

        lib.launch_mla_q_rope_transpose_fwd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_mla_q_rope_transpose_fwd_bf16.restype = ctypes.c_int

        lib.launch_mla_q_rope_transpose_bwd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.launch_mla_q_rope_transpose_bwd_bf16.restype = ctypes.c_int

        lib.launch_mla_kv_assemble_fwd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.launch_mla_kv_assemble_fwd_bf16.restype = ctypes.c_int

        lib.launch_mla_kv_assemble_bwd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.launch_mla_kv_assemble_bwd_bf16.restype = ctypes.c_int

        lib.launch_fused_ce_logits_bwd_bf16.argtypes = [
            ctypes.c_void_p,   # logits_ptr ([C, V] BF16, modified in-place -> dlogits)
            ctypes.c_void_p,   # labels_ptr ([C] int64)
            ctypes.c_void_p,   # row_losses_ptr ([C] float32)
            ctypes.c_void_p,   # inv_valid_ptr (scalar float32 device ptr)
            ctypes.c_int,      # C
            ctypes.c_int,      # V
            ctypes.c_int64,    # ignore_index
            ctypes.c_int,      # need_grad
            ctypes.c_void_p,   # stream_ptr
        ]
        lib.launch_fused_ce_logits_bwd_bf16.restype = ctypes.c_int

        lib.launch_swiglu_fwd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.launch_swiglu_fwd_bf16.restype = ctypes.c_int

        lib.launch_swiglu_bwd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.launch_swiglu_bwd_bf16.restype = ctypes.c_int

        lib.launch_rmsnorm_quant_int8_rstd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.launch_rmsnorm_quant_int8_rstd_bf16.restype = ctypes.c_int

        lib.launch_rmsnorm_bwd_scaled_bf16.argtypes = [
            ctypes.c_void_p,   # dx_raw
            ctypes.c_void_p,   # sw_ptr
            ctypes.c_void_p,   # x
            ctypes.c_void_p,   # w
            ctypes.c_void_p,   # rstd
            ctypes.c_void_p,   # dx_out
            ctypes.c_void_p,   # partial_dw
            ctypes.c_void_p,   # dw_out
            ctypes.c_int,      # M
            ctypes.c_int,      # K
            ctypes.c_int,      # num_groups
            ctypes.c_int,      # need_dx
            ctypes.c_int,      # need_dw
            ctypes.c_int,      # dw_is_fp32
            ctypes.c_void_p,   # stream
        ]
        lib.launch_rmsnorm_bwd_scaled_bf16.restype = ctypes.c_int

        lib.launch_swiglu_rmsnorm_quant_int8_rstd_bf16.argtypes = [
            ctypes.c_void_p,   # gate
            ctypes.c_void_p,   # up
            ctypes.c_void_p,   # w
            ctypes.c_void_p,   # y_i8
            ctypes.c_void_p,   # scales
            ctypes.c_void_p,   # rstd
            ctypes.c_int,      # M
            ctypes.c_int,      # K
            ctypes.c_float,    # norm_eps
            ctypes.c_float,    # quant_eps
            ctypes.c_void_p,   # stream
        ]
        lib.launch_swiglu_rmsnorm_quant_int8_rstd_bf16.restype = ctypes.c_int

        lib.launch_swiglu_rmsnorm_bwd_scaled_bf16.argtypes = [
            ctypes.c_void_p,   # dx_raw
            ctypes.c_void_p,   # sw_ptr
            ctypes.c_void_p,   # gate
            ctypes.c_void_p,   # up
            ctypes.c_void_p,   # w
            ctypes.c_void_p,   # rstd
            ctypes.c_void_p,   # dgate_out
            ctypes.c_void_p,   # dup_out
            ctypes.c_void_p,   # partial_dw
            ctypes.c_void_p,   # dw_out
            ctypes.c_int,      # M
            ctypes.c_int,      # K
            ctypes.c_int,      # num_groups
            ctypes.c_int,      # need_dg
            ctypes.c_int,      # need_du
            ctypes.c_int,      # need_dw
            ctypes.c_int,      # dw_is_fp32
            ctypes.c_void_p,   # stream
        ]
        lib.launch_swiglu_rmsnorm_bwd_scaled_bf16.restype = ctypes.c_int

        lib.launch_sm80_int8_gemm_epilogue_bf16.argtypes = [
            ctypes.c_void_p,   # A_i8 [M, K]
            ctypes.c_void_p,   # B_i8 [N, K]
            ctypes.c_void_p,   # sx [M] FP32 (or NULL)
            ctypes.c_void_p,   # sw scalar FP32
            ctypes.c_void_p,   # bias [N] BF16 (or NULL)
            ctypes.c_void_p,   # C_bf16 [M, N]
            ctypes.c_int,      # M
            ctypes.c_int,      # N
            ctypes.c_int,      # K
            ctypes.c_float,    # inv_qmax (1/127.0)
            ctypes.c_void_p,   # stream
        ]
        lib.launch_sm80_int8_gemm_epilogue_bf16.restype = ctypes.c_int

        lib.launch_transpose_i8_2d.argtypes = [
            ctypes.c_void_p,   # src [R, C]
            ctypes.c_void_p,   # dst [C, R]
            ctypes.c_int,      # R
            ctypes.c_int,      # C
            ctypes.c_void_p,   # stream
        ]
        lib.launch_transpose_i8_2d.restype = ctypes.c_int

        lib.launch_fp8_quant_bf16.argtypes = [
            ctypes.c_void_p,   # src [R, C] BF16
            ctypes.c_void_p,   # out_row [R, C] FP8
            ctypes.c_void_p,   # out_t [C, R] FP8 (or NULL)
            ctypes.c_void_p,   # scale_out () FP32
            ctypes.c_void_p,   # partial_amax [max_partial] FP32
            ctypes.c_int,      # max_partial
            ctypes.c_int,      # R
            ctypes.c_int,      # C
            ctypes.c_float,    # eps
            ctypes.c_int,      # is_e5m2
            ctypes.c_int,      # sm_count
            ctypes.c_void_p,   # stream
        ]
        lib.launch_fp8_quant_bf16.restype = ctypes.c_int

        lib.launch_rmsnorm_fp8_rstd_bf16.argtypes = [
            ctypes.c_void_p,   # x [M, K] BF16
            ctypes.c_void_p,   # w [K] BF16
            ctypes.c_void_p,   # xn_tmp [M, K] BF16
            ctypes.c_void_p,   # out_fp8 [M, K] E4M3
            ctypes.c_void_p,   # scale_out () FP32
            ctypes.c_void_p,   # rstd [M, 1] FP32
            ctypes.c_void_p,   # partial_amax [max_partial] FP32
            ctypes.c_int,      # max_partial
            ctypes.c_int,      # M
            ctypes.c_int,      # K
            ctypes.c_float,    # norm_eps
            ctypes.c_float,    # quant_eps
            ctypes.c_int,      # sm_count
            ctypes.c_void_p,   # stream
        ]
        lib.launch_rmsnorm_fp8_rstd_bf16.restype = ctypes.c_int

        lib.launch_swiglu_rmsnorm_fp8_rstd_bf16.argtypes = [
            ctypes.c_void_p,   # gate [M, K] BF16
            ctypes.c_void_p,   # up [M, K] BF16
            ctypes.c_void_p,   # w [K] BF16
            ctypes.c_void_p,   # hn_tmp [M, K] BF16
            ctypes.c_void_p,   # out_fp8 [M, K] E4M3
            ctypes.c_void_p,   # scale_out () FP32
            ctypes.c_void_p,   # rstd [M, 1] FP32
            ctypes.c_void_p,   # partial_amax [max_partial] FP32
            ctypes.c_int,      # max_partial
            ctypes.c_int,      # M
            ctypes.c_int,      # K
            ctypes.c_float,    # norm_eps
            ctypes.c_float,    # quant_eps
            ctypes.c_int,      # sm_count
            ctypes.c_void_p,   # stream
        ]
        lib.launch_swiglu_rmsnorm_fp8_rstd_bf16.restype = ctypes.c_int

        _LIB = lib
        _CACHE_INFO = {
            "cache_dir": str(cache_dir),
            "lib_path": str(lib_path),
            "cache_hit": bool(cache_hit),
            "load_time_ms": round((time.perf_counter() - t_load0) * 1e3, 2),
            "arch_tag": arch_tag,
            "sm80_available": bool(major >= 8),
            "cutlass_include_dir": _detect_cutlass_include_dir(),
        }
    except Exception as exc:
        _BUILD_ERROR = f"Failed to load compiled CUDA kernel DLL: {exc}"
        _LIB = None
    return _LIB


def cuda_kernels_available() -> bool:
    return _load_or_build_lib() is not None


def cuda_kernels_build_error() -> str | None:
    _load_or_build_lib()
    return _BUILD_ERROR


def cuda_kernels_cache_info() -> dict[str, Any]:
    """Return compiled kernel cache telemetry (cache_dir, cache_hit, load_time_ms, arch_tag)."""
    _load_or_build_lib()
    return dict(_CACHE_INFO)


def _reset_cuda_cache_for_tests() -> None:
    """Reset module-level DLL initialization state so tests can exercise LMM_CUDA_CACHE_DIR."""
    global _LIB_INITIALIZED, _LIB, _BUILD_ERROR, _CACHE_INFO
    _LIB_INITIALIZED = False
    _LIB = None
    _BUILD_ERROR = None
    _CACHE_INFO = {}


def sm80_int8_gemm_available(device: torch.device | None = None) -> bool:
    """Return True iff device is sm_80+ (Ampere/Ada/Hopper/Blackwell) and fused INT8 GEMM is ready."""
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    major, _ = torch.cuda.get_device_capability(idx)
    if major < 8:
        return False
    return _load_or_build_lib() is not None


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


def _bump_tensor_versions(tensors: list[torch.Tensor]) -> None:
    """Increment PyTorch's TensorImpl version counters for a batch of tensors in ONE C++ call."""
    if not tensors:
        return
    inc = getattr(torch._C, "_increment_version", None)
    if inc is not None:
        inc(tensors)
    else:
        for t in tensors:
            t.detach().reshape(-1)[:0].zero_()


class MultiTensorAdamWWorkspace:
    """Reusable pinned-host + GPU descriptor table cache for 1-launch multi-tensor CUDA AdamW.

    Caches static per-tensor metadata (`block_offsets`, `w_ptrs`, `mq_ptrs`, `msc_ptrs`, `vq_ptrs`,
    `vsc_ptrs`, `n_elems`) on GPU so steady-state optimizer steps upload ONLY dynamic `g_ptrs` and
    `rng_seeds` (~12 B/tensor -> ~4-7 KB total) via a single async pinned H2D `cudaMemcpyAsync`.
    Uses a small ring of pinned host buffers guarded by lightweight `torch.cuda.Event`s so back-to-back
    async launches never overwrite in-flight DMA staging memory and never stall normal training steps.
    """

    def __init__(self, device: torch.device, ring_size: int = 4) -> None:
        self.device = device
        self._ring_size = max(2, int(ring_size))
        self._ring_idx = 0
        self._cap = 0

        self._static_dev: torch.Tensor | None = None
        self._static_host: torch.Tensor | None = None
        self._static_mv: memoryview | None = None
        self._static_event: torch.cuda.Event | None = None
        self._static_recorded = False
        self._static_sig: tuple[Any, ...] | None = None
        self._total_blocks = 0

        self._dyn_dev: torch.Tensor | None = None
        self._dyn_hosts: list[torch.Tensor] = []
        self._dyn_mvs: list[memoryview] = []
        self._dyn_events: list[torch.cuda.Event] = []
        self._dyn_recorded: list[bool] = []

        self._pack_n = 0
        self._pack_q: struct.Struct | None = None
        self._pack_s64: struct.Struct | None = None
        self._pack_s64_plus1: struct.Struct | None = None
        self._pack_u32: struct.Struct | None = None

    def _ensure_capacity(self, n: int) -> None:
        if n <= self._cap:
            return
        if (
            self._static_recorded
            and self._static_event is not None
            and not self._static_event.query()
        ):
            self._static_event.synchronize()
        for rec, ev in zip(self._dyn_recorded, self._dyn_events):
            if rec and not ev.query():
                ev.synchronize()

        new_cap = max(n, self._cap * 2, 64)
        static_bytes = (7 * new_cap + 1) * 8
        dyn_bytes = new_cap * 12

        self._static_dev = torch.empty(static_bytes, device=self.device, dtype=torch.uint8)
        self._static_host = torch.empty(
            static_bytes, device="cpu", dtype=torch.uint8, pin_memory=True
        )
        self._static_mv = memoryview(
            (ctypes.c_char * static_bytes).from_address(self._static_host.data_ptr())
        )
        self._static_event = torch.cuda.Event(enable_timing=False)
        self._static_recorded = False
        self._static_sig = None

        self._dyn_dev = torch.empty(dyn_bytes, device=self.device, dtype=torch.uint8)
        self._dyn_hosts = []
        self._dyn_mvs = []
        self._dyn_events = []
        self._dyn_recorded = []
        for _ in range(self._ring_size):
            h = torch.empty(dyn_bytes, device="cpu", dtype=torch.uint8, pin_memory=True)
            mv = memoryview((ctypes.c_char * dyn_bytes).from_address(h.data_ptr()))
            self._dyn_hosts.append(h)
            self._dyn_mvs.append(mv)
            self._dyn_events.append(torch.cuda.Event(enable_timing=False))
            self._dyn_recorded.append(False)

        self._cap = new_cap
        self._ring_idx = 0

    def prepare(
        self,
        params: list[torch.Tensor],
        grads: list[torch.Tensor],
        m_qs: list[torch.Tensor],
        m_scs: list[torch.Tensor],
        v_qs: list[torch.Tensor],
        v_scs: list[torch.Tensor],
        rng_seeds: list[int],
        block_size: int,
    ) -> tuple[int, int, int, int, int, int]:
        """Pack descriptor buffers and return `(static_dev, static_host, dyn_dev, dyn_host, total_blocks, slot)`."""
        n = len(params)
        self._ensure_capacity(n)
        if n != self._pack_n:
            self._pack_q = struct.Struct(f"<{n}Q")
            self._pack_s64 = struct.Struct(f"<{n}q")
            self._pack_s64_plus1 = struct.Struct(f"<{n + 1}q")
            self._pack_u32 = struct.Struct(f"<{n}I")
            self._pack_n = n

        assert self._static_dev is not None
        assert self._static_host is not None
        assert self._static_mv is not None
        assert self._dyn_dev is not None
        assert self._pack_q is not None
        assert self._pack_s64 is not None
        assert self._pack_s64_plus1 is not None
        assert self._pack_u32 is not None

        w_ptrs = [t.data_ptr() for t in params]
        mq_ptrs = [t.data_ptr() for t in m_qs]
        msc_ptrs = [t.data_ptr() for t in m_scs]
        vq_ptrs = [t.data_ptr() for t in v_qs]
        vsc_ptrs = [t.data_ptr() for t in v_scs]
        n_elems = [t.numel() for t in params]
        sig = (block_size, w_ptrs, mq_ptrs, msc_ptrs, vq_ptrs, vsc_ptrs, n_elems)

        if sig != self._static_sig:
            if (
                self._static_recorded
                and self._static_event is not None
                and not self._static_event.query()
            ):
                self._static_event.synchronize()
            block_offsets = [0]
            total = 0
            bs_m1 = block_size - 1
            for ne in n_elems:
                total += (ne + bs_m1) // block_size
                block_offsets.append(total)

            mv = self._static_mv
            off = 0
            self._pack_s64_plus1.pack_into(mv, off, *block_offsets)
            off += (n + 1) * 8
            self._pack_q.pack_into(mv, off, *w_ptrs)
            off += n * 8
            self._pack_q.pack_into(mv, off, *mq_ptrs)
            off += n * 8
            self._pack_q.pack_into(mv, off, *msc_ptrs)
            off += n * 8
            self._pack_q.pack_into(mv, off, *vq_ptrs)
            off += n * 8
            self._pack_q.pack_into(mv, off, *vsc_ptrs)
            off += n * 8
            self._pack_s64.pack_into(mv, off, *n_elems)

            self._total_blocks = total
            self._static_sig = sig
            static_host_ptr = self._static_host.data_ptr()
        else:
            static_host_ptr = 0

        slot = self._ring_idx
        self._ring_idx = (slot + 1) % self._ring_size
        if self._dyn_recorded[slot] and not self._dyn_events[slot].query():
            self._dyn_events[slot].synchronize()

        g_ptrs = [g.data_ptr() for g in grads]
        dyn_mv = self._dyn_mvs[slot]
        self._pack_q.pack_into(dyn_mv, 0, *g_ptrs)
        self._pack_u32.pack_into(dyn_mv, n * 8, *rng_seeds)

        return (
            self._static_dev.data_ptr(),
            static_host_ptr,
            self._dyn_dev.data_ptr(),
            self._dyn_hosts[slot].data_ptr(),
            self._total_blocks,
            slot,
        )

    def mark_launched(self, stream: torch.cuda.Stream, slot: int, uploaded_static: bool) -> None:
        self._dyn_events[slot].record(stream)
        self._dyn_recorded[slot] = True
        if uploaded_static and self._static_event is not None:
            self._static_event.record(stream)
            self._static_recorded = True


_DEFAULT_MULTI_WORKSPACES: dict[torch.device, MultiTensorAdamWWorkspace] = {}


def _get_default_multi_workspace(device: torch.device) -> MultiTensorAdamWWorkspace:
    ws = _DEFAULT_MULTI_WORKSPACES.get(device)
    if ws is None:
        ws = MultiTensorAdamWWorkspace(device)
        _DEFAULT_MULTI_WORKSPACES[device] = ws
    return ws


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


def cuda_bf16_sr_int8_adamw_multi_inplace(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    m_qs: list[torch.Tensor],
    m_scs: list[torch.Tensor],
    v_qs: list[torch.Tensor],
    v_scs: list[torch.Tensor],
    rng_seeds: list[int],
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    use_sr: bool,
    use_state_sr: bool,
    workspace: MultiTensorAdamWWorkspace | None = None,
) -> bool:
    """Launch 1-pass batched multi-tensor native CUDA BF16+SR+int8 AdamW in ONE kernel launch."""
    if (
        not params
        or block_size < 32
        or block_size > 1024
        or (block_size & (block_size - 1)) != 0
        or torch.compiler.is_compiling()
    ):
        return False
    device = params[0].device
    if device.type != "cuda":
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False

    ws = workspace if workspace is not None else _get_default_multi_workspace(device)
    static_dev_ptr, static_host_ptr, dyn_dev_ptr, dyn_host_ptr, total_blocks, slot = ws.prepare(
        params, grads, m_qs, m_scs, v_qs, v_scs, rng_seeds, block_size
    )
    if total_blocks <= 0:
        return True

    stream_obj = torch.cuda.current_stream(device)
    if device.index is not None and torch.cuda.current_device() != device.index:
        with torch.cuda.device(device):
            err = lib.launch_bf16_sr_int8_adamw_multi(
                static_dev_ptr,
                static_host_ptr,
                dyn_dev_ptr,
                dyn_host_ptr,
                len(params),
                total_blocks,
                int(block_size),
                float(beta1),
                float(beta2),
                float(eps),
                float(decay_factor),
                float(step_size),
                float(inv_sqrt_bc2),
                1 if use_sr else 0,
                1 if use_state_sr else 0,
                stream_obj.cuda_stream,
            )
    else:
        err = lib.launch_bf16_sr_int8_adamw_multi(
            static_dev_ptr,
            static_host_ptr,
            dyn_dev_ptr,
            dyn_host_ptr,
            len(params),
            total_blocks,
            int(block_size),
            float(beta1),
            float(beta2),
            float(eps),
            float(decay_factor),
            float(step_size),
            float(inv_sqrt_bc2),
            1 if use_sr else 0,
            1 if use_state_sr else 0,
            stream_obj.cuda_stream,
        )
    if err != 0:
        raise RuntimeError(f"launch_bf16_sr_int8_adamw_multi failed with CUDA error {err}")
    ws.mark_launched(stream_obj, slot, uploaded_static=(static_host_ptr != 0))
    _bump_tensor_versions(params)
    return True


def cuda_bf16_sr_int4_adamw_multi_inplace(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    m_qs: list[torch.Tensor],
    m_scs: list[torch.Tensor],
    v_qs: list[torch.Tensor],
    v_scs: list[torch.Tensor],
    rng_seeds: list[int],
    *,
    block_size: int,
    beta1: float,
    beta2: float,
    eps: float,
    decay_factor: float,
    step_size: float,
    inv_sqrt_bc2: float,
    use_sr: bool,
    use_state_sr: bool,
    workspace: MultiTensorAdamWWorkspace | None = None,
) -> bool:
    """Launch 1-pass batched multi-tensor native CUDA BF16+SR+int4 AdamW in ONE kernel launch."""
    if (
        not params
        or block_size < 64
        or block_size > 2048
        or (block_size & (block_size - 1)) != 0
        or torch.compiler.is_compiling()
    ):
        return False
    device = params[0].device
    if device.type != "cuda":
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False

    ws = workspace if workspace is not None else _get_default_multi_workspace(device)
    static_dev_ptr, static_host_ptr, dyn_dev_ptr, dyn_host_ptr, total_blocks, slot = ws.prepare(
        params, grads, m_qs, m_scs, v_qs, v_scs, rng_seeds, block_size
    )
    if total_blocks <= 0:
        return True

    stream_obj = torch.cuda.current_stream(device)
    if device.index is not None and torch.cuda.current_device() != device.index:
        with torch.cuda.device(device):
            err = lib.launch_bf16_sr_int4_adamw_multi(
                static_dev_ptr,
                static_host_ptr,
                dyn_dev_ptr,
                dyn_host_ptr,
                len(params),
                total_blocks,
                int(block_size),
                float(beta1),
                float(beta2),
                float(eps),
                float(decay_factor),
                float(step_size),
                float(inv_sqrt_bc2),
                1 if use_sr else 0,
                1 if use_state_sr else 0,
                stream_obj.cuda_stream,
            )
    else:
        err = lib.launch_bf16_sr_int4_adamw_multi(
            static_dev_ptr,
            static_host_ptr,
            dyn_dev_ptr,
            dyn_host_ptr,
            len(params),
            total_blocks,
            int(block_size),
            float(beta1),
            float(beta2),
            float(eps),
            float(decay_factor),
            float(step_size),
            float(inv_sqrt_bc2),
            1 if use_sr else 0,
            1 if use_state_sr else 0,
            stream_obj.cuda_stream,
        )
    if err != 0:
        raise RuntimeError(f"launch_bf16_sr_int4_adamw_multi failed with CUDA error {err}")
    ws.mark_launched(stream_obj, slot, uploaded_static=(static_host_ptr != 0))
    _bump_tensor_versions(params)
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
    rng_seed: int,
    use_sr: bool = True,
    use_state_sr: bool = True,
    w_scale: float = 1.0,
) -> bool:
    """1-pass native CUDA FP8 E4M3FN master weight + IEEE-754 SR + INT4 states (2.03 B/param)."""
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


def cuda_dequant_fp8_e4m3_to_bf16(
    w_fp8_u8: torch.Tensor,
    w_scale: float = 1.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """1-pass native CUDA FP8 E4M3FN uint8 -> BF16 dequantization (works on sm_86 Ampere+)."""
    if (
        not w_fp8_u8.is_cuda
        or w_fp8_u8.dtype not in (torch.uint8, torch.float8_e4m3fn)
        or torch.compiler.is_compiling()
    ):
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



def cuda_quant_ternary_scaled_bf16_inplace(
    w: torch.Tensor,
    sw: torch.Tensor,
    out_w_scaled: torch.Tensor,
    *,
    out_w_i8: torch.Tensor | None = None,
    out_w_fp8: torch.Tensor | None = None,
    is_binary: bool = False,
) -> bool:
    """1-pass native CUDA ternary/binary quant writing scaled BF16 (+ optional int8 & fp8) in-place."""
    if (
        not w.is_cuda
        or w.dtype != torch.bfloat16
        or out_w_scaled.dtype != torch.bfloat16
        or not out_w_scaled.is_contiguous()
        or (out_w_i8 is not None and (out_w_i8.dtype != torch.int8 or not out_w_i8.is_contiguous()))
        or (
            out_w_fp8 is not None
            and (out_w_fp8.dtype != torch.float8_e4m3fn or not out_w_fp8.is_contiguous())
        )
        or torch.compiler.is_compiling()
    ):
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False
    w_c = w if w.is_contiguous() else w.contiguous()
    sw_c = sw if sw.is_contiguous() else sw.contiguous()
    stream = torch.cuda.current_stream(w_c.device).cuda_stream
    err = lib.launch_quant_ternary_scaled_bf16(
        w_c.data_ptr(),
        out_w_i8.data_ptr() if out_w_i8 is not None else 0,
        out_w_scaled.data_ptr(),
        out_w_fp8.data_ptr() if out_w_fp8 is not None else 0,
        sw_c.data_ptr(),
        int(w_c.numel()),
        1 if is_binary else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_quant_ternary_scaled_bf16 failed with CUDA error {err}")
    return True


def cuda_quant_act_int8_dequant_bf16(
    x_2d: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """1-pass native CUDA per-token absmax + int8 quant + BF16 dequant for [M, K] BF16."""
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
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    m, k = x_c.shape
    y_i8 = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
    sx = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
    x_q = torch.empty((m, k), device=x_c.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    err = lib.launch_quant_act_int8_dequant_bf16(
        x_c.data_ptr(), y_i8.data_ptr(), sx.data_ptr(), x_q.data_ptr(), int(m), int(k), float(eps), stream
    )
    if err != 0:
        raise RuntimeError(f"launch_quant_act_int8_dequant_bf16 failed with CUDA error {err}")
    return y_i8, sx, x_q


def cuda_dequant_act_int8_bf16(
    x_i8: torch.Tensor,
    sx: torch.Tensor,
) -> torch.Tensor | None:
    """1-pass native CUDA per-token int8 + FP32 scale -> BF16 dequantization."""
    if (
        not x_i8.is_cuda
        or x_i8.dtype != torch.int8
        or x_i8.ndim != 2
        or sx.dtype != torch.float32
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    x_c = x_i8 if x_i8.is_contiguous() else x_i8.contiguous()
    sx_c = sx if sx.is_contiguous() else sx.contiguous()
    m, k = x_c.shape
    out = torch.empty((m, k), device=x_c.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    err = lib.launch_dequant_act_int8_bf16(
        x_c.data_ptr(), sx_c.data_ptr(), out.data_ptr(), int(m), int(k), stream
    )
    if err != 0:
        raise RuntimeError(f"launch_dequant_act_int8_bf16 failed with CUDA error {err}")
    return out


def cuda_int32_dequant_bf16(
    y_i32: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """1-pass native CUDA int32 GEMM epilogue: (y_i32 * sx * sw / 127.0 + opt_bias) -> BF16."""
    if (
        not y_i32.is_cuda
        or y_i32.dtype != torch.int32
        or y_i32.ndim != 2
        or sx.dtype != torch.float32
        or sw.dtype != torch.float32
        or (bias is not None and bias.dtype != torch.bfloat16)
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    y_c = y_i32 if y_i32.is_contiguous() else y_i32.contiguous()
    sx_c = sx if sx.is_contiguous() else sx.contiguous()
    sw_c = sw if sw.is_contiguous() else sw.contiguous()
    b_c = None if bias is None else (bias if bias.is_contiguous() else bias.contiguous())
    m, n = y_c.shape
    out = torch.empty((m, n), device=y_c.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(y_c.device).cuda_stream
    err = lib.launch_int32_dequant_bf16(
        y_c.data_ptr(),
        sx_c.data_ptr(),
        sw_c.data_ptr(),
        b_c.data_ptr() if b_c is not None else 0,
        out.data_ptr(),
        int(m),
        int(n),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_int32_dequant_bf16 failed with CUDA error {err}")
    return out


def cuda_rope_single_bf16(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_backward: bool = False,
) -> torch.Tensor | None:
    """1-pass native CUDA RoPE on strided 4D (B, H, T, D) BF16 tensor (stride[-1] == 1)."""
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 4
        or x.stride(3) != 1
        or (x.shape[3] & 1) != 0
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    cos_c = cos if (cos.dtype == torch.bfloat16 and cos.is_contiguous()) else cos.to(torch.bfloat16).contiguous()
    sin_c = sin if (sin.dtype == torch.bfloat16 and sin.is_contiguous()) else sin.to(torch.bfloat16).contiguous()
    b, h, t, d = x.shape
    out = torch.empty((b, h, t, d), device=x.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    err = lib.launch_rope_single_bf16(
        x.data_ptr(),
        cos_c.data_ptr(),
        sin_c.data_ptr(),
        out.data_ptr(),
        int(b),
        int(h),
        int(t),
        int(d),
        int(x.stride(0)),
        int(x.stride(1)),
        int(x.stride(2)),
        1 if is_backward else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_rope_single_bf16 failed with CUDA error {err}")
    return out


def cuda_mla_q_rope_transpose_fwd_bf16(
    q_raw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_nope: int,
    d_rope: int,
) -> torch.Tensor | None:
    """1-pass native CUDA MLA Q RoPE + transpose (B, T, H, d_nope+d_rope) -> (B, H, T, d_nope+d_rope)."""
    if (
        not q_raw.is_cuda
        or q_raw.dtype != torch.bfloat16
        or q_raw.ndim != 4
        or not q_raw.is_contiguous()
        or (d_rope & 1) != 0
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    cos_c = cos if (cos.dtype == torch.bfloat16 and cos.is_contiguous()) else cos.to(torch.bfloat16).contiguous()
    sin_c = sin if (sin.dtype == torch.bfloat16 and sin.is_contiguous()) else sin.to(torch.bfloat16).contiguous()
    b, t, h, d = q_raw.shape
    out = torch.empty((b, h, t, d), device=q_raw.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(q_raw.device).cuda_stream
    err = lib.launch_mla_q_rope_transpose_fwd_bf16(
        q_raw.data_ptr(),
        cos_c.data_ptr(),
        sin_c.data_ptr(),
        out.data_ptr(),
        int(b),
        int(h),
        int(t),
        int(d_nope),
        int(d_rope),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_mla_q_rope_transpose_fwd_bf16 failed with CUDA error {err}")
    return out


def cuda_mla_q_rope_transpose_bwd_bf16(
    dq: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    d_nope: int,
    d_rope: int,
) -> torch.Tensor | None:
    """1-pass native CUDA MLA Q inverse-RoPE + transpose (B, H, T, D) -> (B, T, H, D) contiguous."""
    if (
        not dq.is_cuda
        or dq.dtype != torch.bfloat16
        or dq.ndim != 4
        or dq.stride(3) != 1
        or (d_rope & 1) != 0
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    cos_c = cos if (cos.dtype == torch.bfloat16 and cos.is_contiguous()) else cos.to(torch.bfloat16).contiguous()
    sin_c = sin if (sin.dtype == torch.bfloat16 and sin.is_contiguous()) else sin.to(torch.bfloat16).contiguous()
    b, h, t, d = dq.shape
    out = torch.empty((b, t, h, d), device=dq.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(dq.device).cuda_stream
    err = lib.launch_mla_q_rope_transpose_bwd_bf16(
        dq.data_ptr(),
        cos_c.data_ptr(),
        sin_c.data_ptr(),
        out.data_ptr(),
        int(b),
        int(h),
        int(t),
        int(d_nope),
        int(d_rope),
        int(dq.stride(0)),
        int(dq.stride(1)),
        int(dq.stride(2)),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_mla_q_rope_transpose_bwd_bf16 failed with CUDA error {err}")
    return out


def cuda_mla_kv_assemble_fwd_bf16(
    kv_raw: torch.Tensor,
    k_rope: torch.Tensor,
    d_nope: int,
    d_rope: int,
    d_v: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """1-pass native CUDA MLA KV assemble (B, L, H, d_nope+d_v) + (B, 1, L, d_rope) -> (k, v)."""
    if (
        not kv_raw.is_cuda
        or kv_raw.dtype != torch.bfloat16
        or k_rope.dtype != torch.bfloat16
        or kv_raw.ndim != 4
        or k_rope.ndim != 4
        or not kv_raw.is_contiguous()
        or k_rope.stride(3) != 1
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    b, l_kv, h, _ = kv_raw.shape
    k_out = torch.empty((b, h, l_kv, d_nope + d_rope), device=kv_raw.device, dtype=torch.bfloat16)
    v_out = torch.empty((b, h, l_kv, d_v), device=kv_raw.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(kv_raw.device).cuda_stream
    err = lib.launch_mla_kv_assemble_fwd_bf16(
        kv_raw.data_ptr(),
        k_rope.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
        int(b),
        int(h),
        int(l_kv),
        int(d_nope),
        int(d_rope),
        int(d_v),
        int(k_rope.stride(0)),
        int(k_rope.stride(2)),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_mla_kv_assemble_fwd_bf16 failed with CUDA error {err}")
    return k_out, v_out


def cuda_mla_kv_assemble_bwd_bf16(
    dk: torch.Tensor,
    dv: torch.Tensor,
    d_nope: int,
    d_v: int,
) -> torch.Tensor | None:
    """1-pass native CUDA MLA KV backward: (dk, dv) [strided 4D] -> dkv_raw (B, L, H, d_nope+d_v)."""
    if (
        not dk.is_cuda
        or dk.dtype != torch.bfloat16
        or dv.dtype != torch.bfloat16
        or dk.ndim != 4
        or dv.ndim != 4
        or dk.stride(3) != 1
        or dv.stride(3) != 1
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    b, h, l_kv, _ = dk.shape
    dkv_raw = torch.empty((b, l_kv, h, d_nope + d_v), device=dk.device, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(dk.device).cuda_stream
    err = lib.launch_mla_kv_assemble_bwd_bf16(
        dk.data_ptr(),
        dv.data_ptr(),
        dkv_raw.data_ptr(),
        int(b),
        int(h),
        int(l_kv),
        int(d_nope),
        int(d_v),
        int(dk.stride(0)),
        int(dk.stride(1)),
        int(dk.stride(2)),
        int(dv.stride(0)),
        int(dv.stride(1)),
        int(dv.stride(2)),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_mla_kv_assemble_bwd_bf16 failed with CUDA error {err}")
    return dkv_raw



def cuda_fused_ce_logits_bwd_bf16(
    logits: torch.Tensor,
    labels: torch.Tensor,
    row_losses: torch.Tensor,
    inv_valid: torch.Tensor,
    *,
    ignore_index: int = -100,
    need_grad: bool = True,
) -> bool:
    """1-pass native CUDA online-LSE CE fwd + in-place BF16 dlogits bwd on contiguous `[C, V]` BF16 logits.

    Computes exact FP32 per-row NLL into `row_losses` (`[C]` float32; 0.0 for ignored rows) and,
    when `need_grad=True`, overwrites `logits` IN-PLACE with BF16 `(softmax - one_hot) * inv_valid`
    (or 0.0 for ignored rows), eliminating the `[C, V]` FP32 allocation and all 6 eager HBM passes.
    Returns False if native CUDA kernel is unavailable or inputs are ineligible.
    """
    if (
        not logits.is_cuda
        or logits.dtype != torch.bfloat16
        or logits.ndim != 2
        or not logits.is_contiguous()
        or not labels.is_cuda
        or labels.dtype != torch.long
        or not labels.is_contiguous()
        or not row_losses.is_cuda
        or row_losses.dtype != torch.float32
        or not row_losses.is_contiguous()
        or not inv_valid.is_cuda
        or inv_valid.dtype != torch.float32
        or not inv_valid.is_contiguous()
        or torch.compiler.is_compiling()
    ):
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False
    c_rows, vocab_size = int(logits.shape[0]), int(logits.shape[1])
    if c_rows == 0 or vocab_size == 0:
        return True
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    err = lib.launch_fused_ce_logits_bwd_bf16(
        logits.data_ptr(),
        labels.data_ptr(),
        row_losses.data_ptr(),
        inv_valid.data_ptr(),
        c_rows,
        vocab_size,
        int(ignore_index),
        1 if need_grad else 0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_fused_ce_logits_bwd_bf16 failed with CUDA error {err}")
    return True



_SM_COUNT_CACHE: dict[int, int] = {}


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def cuda_swiglu_fwd_bf16(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> torch.Tensor | None:
    """128-bit vectorized native CUDA SwiGLU forward `silu(gate) * up` for BF16 CUDA tensors."""
    if (
        not gate.is_cuda
        or not up.is_cuda
        or gate.dtype != torch.bfloat16
        or up.dtype != torch.bfloat16
        or gate.shape != up.shape
        or gate.numel() == 0
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    stream = torch.cuda.current_stream(g_c.device).cuda_stream
    err = lib.launch_swiglu_fwd_bf16(
        g_c.data_ptr(), u_c.data_ptr(), out.data_ptr(), int(g_c.numel()), stream
    )
    if err != 0:
        raise RuntimeError(f"launch_swiglu_fwd_bf16 failed with CUDA error {err}")
    return out


def cuda_swiglu_bwd_bf16(
    dy: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """128-bit vectorized native CUDA SwiGLU backward for BF16 CUDA tensors."""
    if (
        not dy.is_cuda
        or not gate.is_cuda
        or not up.is_cuda
        or gate.dtype != torch.bfloat16
        or up.dtype != torch.bfloat16
        or gate.shape != up.shape
        or dy.shape != gate.shape
        or gate.numel() == 0
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    dy_c = (dy if dy.dtype == torch.bfloat16 else dy.to(torch.bfloat16)).contiguous()
    g_c = gate.contiguous()
    u_c = up.contiguous()
    dgate = torch.empty_like(g_c)
    dup = torch.empty_like(u_c)
    stream = torch.cuda.current_stream(g_c.device).cuda_stream
    err = lib.launch_swiglu_bwd_bf16(
        dy_c.data_ptr(),
        g_c.data_ptr(),
        u_c.data_ptr(),
        dgate.data_ptr(),
        dup.data_ptr(),
        int(g_c.numel()),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_swiglu_bwd_bf16 failed with CUDA error {err}")
    return dgate, dup


def cuda_rmsnorm_quant_int8_rstd_bf16(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-5,
    quant_eps: float = 1e-5,
    *,
    return_rstd: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """1-pass vectorized native CUDA RMSNorm + symmetric INT8 activation quant (+ optional rstd)."""
    if (
        not x_2d.is_cuda
        or not norm_weight.is_cuda
        or x_2d.dtype != torch.bfloat16
        or x_2d.ndim != 2
        or torch.compiler.is_compiling()
    ):
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    x_c = x_2d.contiguous()
    w_c = (norm_weight if norm_weight.dtype == torch.bfloat16 else norm_weight.to(torch.bfloat16)).contiguous()
    m, k = x_c.shape
    y_i8 = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
    sx = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
    rstd = torch.empty((m, 1), device=x_c.device, dtype=torch.float32) if return_rstd else None
    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    err = lib.launch_rmsnorm_quant_int8_rstd_bf16(
        x_c.data_ptr(),
        w_c.data_ptr(),
        y_i8.data_ptr(),
        sx.data_ptr(),
        rstd.data_ptr() if rstd is not None else 0,
        int(m),
        int(k),
        float(norm_eps),
        float(quant_eps),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_rmsnorm_quant_int8_rstd_bf16 failed with CUDA error {err}")
    return y_i8, sx, rstd


def _persistent_bwd_groups(m: int, k: int, sm_count: int) -> int:
    """Choose SM-aligned persistent CTA count so every GPU (28..188+ SMs) runs exact full waves."""
    if k <= 512:
        mult = 4 if sm_count >= 96 else 8
    elif k <= 2048:
        mult = 2 if sm_count >= 96 else 4
    elif k <= 4096:
        mult = 2
    else:
        # K > 4096 launches 1024 threads/block (MAX_VECS=1): 1 block/SM = 1024 threads/SM (1.00 exact wave!)
        mult = 1
    target = max(sm_count * mult, sm_count)
    if target > 1024:
        target = (1024 // max(sm_count, 1)) * max(sm_count, 1)
    return min(m, max(target, sm_count, 1))


def _persistent_amax_blocks(sm_count: int, *, high_reg: bool = False) -> int:
    """Choose SM-aligned partial-amax block count (<= 1024 floats = <= 4 KB, 100% L1/L2 hit)."""
    mult = 2 if high_reg else 4
    target = sm_count * mult
    if target > 1024:
        target = (1024 // max(sm_count, 1)) * max(sm_count, 1)
    return max(target, sm_count, 1)


def _run_rmsnorm_bwd_scaled_bf16_impl(
    dx_raw_2d: torch.Tensor,
    sw: torch.Tensor | None,
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    rstd: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
    dw_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    dw_dtype = torch.float32 if dw_fp32 else torch.bfloat16
    empty_dx = torch.empty((0,), device=x_2d.device, dtype=torch.bfloat16)
    empty_dw = torch.empty((0,), device=x_2d.device, dtype=dw_dtype)
    if m == 0 or k == 0:
        return (
            torch.empty_like(x_2d) if need_dx else empty_dx,
            torch.zeros((k,), device=x_2d.device, dtype=dw_dtype) if need_dw else empty_dw,
        )
    lib = _load_or_build_lib()
    dx_raw_c = dx_raw_2d.contiguous()
    x_c = x_2d.contiguous()
    w_c = (
        norm_weight if norm_weight.dtype == torch.bfloat16 else norm_weight.to(torch.bfloat16)
    ).contiguous()
    rstd_c = (rstd if rstd.dtype == torch.float32 else rstd.to(torch.float32)).contiguous()
    sw_c = (
        (sw if sw.dtype == torch.float32 else sw.to(torch.float32)).contiguous()
        if sw is not None
        else None
    )
    if (
        lib is not None
        and (k & 7) == 0
        and k <= 8192
        and (dx_raw_c.data_ptr() & 15) == 0
        and (x_c.data_ptr() & 15) == 0
        and (w_c.data_ptr() & 15) == 0
    ):
        sm_count = _get_sm_count(x_c.device)
        target_groups = _persistent_bwd_groups(m, k, sm_count)

        dx_out = torch.empty_like(x_c) if need_dx else empty_dx
        partial_dw = (
            torch.empty((target_groups, k), device=x_c.device, dtype=torch.float32)
            if need_dw
            else None
        )
        dw_out = torch.empty((k,), device=x_c.device, dtype=dw_dtype) if need_dw else empty_dw
        stream = torch.cuda.current_stream(x_c.device).cuda_stream

        err = lib.launch_rmsnorm_bwd_scaled_bf16(
            dx_raw_c.data_ptr(),
            sw_c.data_ptr() if sw_c is not None else 0,
            x_c.data_ptr(),
            w_c.data_ptr(),
            rstd_c.data_ptr(),
            dx_out.data_ptr() if need_dx else 0,
            partial_dw.data_ptr() if partial_dw is not None else 0,
            dw_out.data_ptr() if need_dw else 0,
            m,
            k,
            int(target_groups),
            1 if need_dx else 0,
            1 if need_dw else 0,
            1 if dw_fp32 else 0,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"launch_rmsnorm_bwd_scaled_bf16 failed with CUDA error {err}")
        return dx_out, dw_out

    # Graceful exact eager PyTorch fallback (no nvcc / odd K / unaligned)
    dx_norm = dx_raw_c if sw_c is None else (dx_raw_c.float() * sw_c).to(torch.bfloat16)
    dx_fb, dw_fb = torch.ops.aten._fused_rms_norm_backward(
        dx_norm, x_c, [k], rstd_c, w_c, [need_dx, need_dw]
    )
    return (
        dx_fb.to(torch.bfloat16) if (need_dx and dx_fb is not None) else empty_dx,
        dw_fb.to(dw_dtype) if (need_dw and dw_fb is not None) else empty_dw,
    )


def cuda_rmsnorm_bwd_scaled_bf16(
    dx_raw_2d: torch.Tensor,
    sw: torch.Tensor | None,
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dx: bool = True,
    need_dw: bool = True,
    dw_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor | None, torch.Tensor | None] | None:
    """1-pass persistent-CTA vectorized CUDA RMSNorm backward with fused scalar `* sw` (compile & CUDAGraph safe)."""
    if (
        not dx_raw_2d.is_cuda
        or not x_2d.is_cuda
        or dx_raw_2d.dtype != torch.bfloat16
        or x_2d.dtype != torch.bfloat16
        or dx_raw_2d.ndim != 2
        or x_2d.shape != dx_raw_2d.shape
        or dw_dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    if m == 0 or k == 0 or (k & 7) != 0 or k > 8192:
        return None
    if _load_or_build_lib() is None:
        return None
    dw_fp32 = dw_dtype == torch.float32
    if torch.compiler.is_compiling():
        if not _HAS_TORCH_CUSTOM_OP:
            return None
        dx_out, dw_out = _rmsnorm_bwd_scaled_bf16_op(
            dx_raw_2d, sw, x_2d, norm_weight, rstd, bool(need_dx), bool(need_dw), bool(dw_fp32)
        )
        return (dx_out if need_dx else None), (dw_out if need_dw else None)
    dx_out, dw_out = _run_rmsnorm_bwd_scaled_bf16_impl(
        dx_raw_2d, sw, x_2d, norm_weight, rstd, bool(need_dx), bool(need_dw), bool(dw_fp32)
    )
    return (dx_out if need_dx else None), (dw_out if need_dw else None)


def cuda_swiglu_rmsnorm_quant_int8_rstd_bf16(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-5,
    quant_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """1-pass vectorized native CUDA SwiGLU + RMSNorm + INT8 activation quant + rstd."""
    if (
        not gate_2d.is_cuda
        or not up_2d.is_cuda
        or not norm_weight.is_cuda
        or gate_2d.dtype != torch.bfloat16
        or up_2d.dtype != torch.bfloat16
        or gate_2d.ndim != 2
        or up_2d.shape != gate_2d.shape
        or torch.compiler.is_compiling()
    ):
        return None
    m, k = gate_2d.shape
    if m == 0 or k == 0 or (k & 7) != 0 or k > 8192:
        return None
    lib = _load_or_build_lib()
    if lib is None:
        return None
    g_c = gate_2d.contiguous()
    u_c = up_2d.contiguous()
    w_c = (norm_weight if norm_weight.dtype == torch.bfloat16 else norm_weight.to(torch.bfloat16)).contiguous()
    if (g_c.data_ptr() & 15) != 0 or (u_c.data_ptr() & 15) != 0 or (w_c.data_ptr() & 15) != 0:
        return None
    y_i8 = torch.empty((m, k), device=g_c.device, dtype=torch.int8)
    sx = torch.empty((m, 1), device=g_c.device, dtype=torch.float32)
    rstd = torch.empty((m, 1), device=g_c.device, dtype=torch.float32)
    stream = torch.cuda.current_stream(g_c.device).cuda_stream
    err = lib.launch_swiglu_rmsnorm_quant_int8_rstd_bf16(
        g_c.data_ptr(),
        u_c.data_ptr(),
        w_c.data_ptr(),
        y_i8.data_ptr(),
        sx.data_ptr(),
        rstd.data_ptr(),
        int(m),
        int(k),
        float(norm_eps),
        float(quant_eps),
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_swiglu_rmsnorm_quant_int8_rstd_bf16 failed with CUDA error {err}")
    return y_i8, sx, rstd


def _run_swiglu_rmsnorm_bwd_scaled_bf16_impl(
    dx_raw_2d: torch.Tensor,
    sw: torch.Tensor | None,
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    rstd: torch.Tensor,
    need_dg: bool,
    need_du: bool,
    need_dw: bool,
    dw_fp32: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = int(gate_2d.shape[0]), int(gate_2d.shape[1])
    dw_dtype = torch.float32 if dw_fp32 else torch.bfloat16
    empty_bf = torch.empty((0,), device=gate_2d.device, dtype=torch.bfloat16)
    empty_dw = torch.empty((0,), device=gate_2d.device, dtype=dw_dtype)
    if m == 0 or k == 0:
        return (
            torch.empty_like(gate_2d) if need_dg else empty_bf,
            torch.empty_like(up_2d) if need_du else empty_bf,
            torch.zeros((k,), device=gate_2d.device, dtype=dw_dtype) if need_dw else empty_dw,
        )
    lib = _load_or_build_lib()
    gr_c = dx_raw_2d.contiguous()
    g_c = gate_2d.contiguous()
    u_c = up_2d.contiguous()
    w_c = (
        norm_weight if norm_weight.dtype == torch.bfloat16 else norm_weight.to(torch.bfloat16)
    ).contiguous()
    rstd_c = (rstd if rstd.dtype == torch.float32 else rstd.to(torch.float32)).contiguous()
    sw_c = (
        (sw if sw.dtype == torch.float32 else sw.to(torch.float32)).contiguous()
        if sw is not None
        else None
    )
    if (
        lib is not None
        and (k & 7) == 0
        and k <= 8192
        and (gr_c.data_ptr() & 15) == 0
        and (g_c.data_ptr() & 15) == 0
        and (u_c.data_ptr() & 15) == 0
        and (w_c.data_ptr() & 15) == 0
    ):
        sm_count = _get_sm_count(g_c.device)
        target_groups = _persistent_bwd_groups(m, k, sm_count)

        dg_out = torch.empty_like(g_c) if need_dg else empty_bf
        du_out = torch.empty_like(u_c) if need_du else empty_bf
        partial_dw = (
            torch.empty((target_groups, k), device=g_c.device, dtype=torch.float32)
            if need_dw
            else None
        )
        dw_out = torch.empty((k,), device=g_c.device, dtype=dw_dtype) if need_dw else empty_dw
        stream = torch.cuda.current_stream(g_c.device).cuda_stream

        err = lib.launch_swiglu_rmsnorm_bwd_scaled_bf16(
            gr_c.data_ptr(),
            sw_c.data_ptr() if sw_c is not None else 0,
            g_c.data_ptr(),
            u_c.data_ptr(),
            w_c.data_ptr(),
            rstd_c.data_ptr(),
            dg_out.data_ptr() if need_dg else 0,
            du_out.data_ptr() if need_du else 0,
            partial_dw.data_ptr() if partial_dw is not None else 0,
            dw_out.data_ptr() if need_dw else 0,
            m,
            k,
            int(target_groups),
            1 if need_dg else 0,
            1 if need_du else 0,
            1 if need_dw else 0,
            1 if dw_fp32 else 0,
            stream,
        )
        if err != 0:
            raise RuntimeError(f"launch_swiglu_rmsnorm_bwd_scaled_bf16 failed with CUDA error {err}")
        return dg_out, du_out, dw_out

    # Graceful exact eager PyTorch fallback
    gf = g_c.float()
    uf = u_c.float()
    sig = torch.sigmoid(gf)
    silu_g = gf * sig
    hf = silu_g * uf
    dx_norm = gr_c if sw_c is None else (gr_c.float() * sw_c).to(torch.bfloat16)
    dh, dw_fb = torch.ops.aten._fused_rms_norm_backward(
        dx_norm, hf.to(torch.bfloat16), [k], rstd_c, w_c, [need_dg or need_du, need_dw]
    )
    dh_f = dh.float() if dh is not None else None
    dg_fb = (dh_f * uf * (sig * (1.0 + gf * (1.0 - sig)))).to(torch.bfloat16) if (need_dg and dh_f is not None) else empty_bf
    du_fb = (dh_f * silu_g).to(torch.bfloat16) if (need_du and dh_f is not None) else empty_bf
    return dg_fb, du_fb, (dw_fb.to(dw_dtype) if (need_dw and dw_fb is not None) else empty_dw)


def cuda_swiglu_rmsnorm_bwd_scaled_bf16(
    dx_raw_2d: torch.Tensor,
    sw: torch.Tensor | None,
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    rstd: torch.Tensor,
    *,
    need_dg: bool = True,
    need_du: bool = True,
    need_dw: bool = True,
    dw_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
    """1-pass persistent-CTA vectorized CUDA fused Scaled-RMSNorm + SwiGLU backward (compile & CUDAGraph safe)."""
    if (
        not dx_raw_2d.is_cuda
        or not gate_2d.is_cuda
        or not up_2d.is_cuda
        or dx_raw_2d.dtype != torch.bfloat16
        or gate_2d.dtype != torch.bfloat16
        or up_2d.dtype != torch.bfloat16
        or dx_raw_2d.ndim != 2
        or gate_2d.shape != dx_raw_2d.shape
        or up_2d.shape != dx_raw_2d.shape
        or dw_dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    m, k = int(gate_2d.shape[0]), int(gate_2d.shape[1])
    if m == 0 or k == 0 or (k & 7) != 0 or k > 8192:
        return None
    if _load_or_build_lib() is None:
        return None
    dw_fp32 = dw_dtype == torch.float32
    if torch.compiler.is_compiling():
        if not _HAS_TORCH_CUSTOM_OP:
            return None
        dg_out, du_out, dw_out = _swiglu_rmsnorm_bwd_scaled_bf16_op(
            dx_raw_2d,
            sw,
            gate_2d,
            up_2d,
            norm_weight,
            rstd,
            bool(need_dg),
            bool(need_du),
            bool(need_dw),
            bool(dw_fp32),
        )
        return (dg_out if need_dg else None), (du_out if need_du else None), (dw_out if need_dw else None)
    dg_out, du_out, dw_out = _run_swiglu_rmsnorm_bwd_scaled_bf16_impl(
        dx_raw_2d,
        sw,
        gate_2d,
        up_2d,
        norm_weight,
        rstd,
        bool(need_dg),
        bool(need_du),
        bool(need_dw),
        bool(dw_fp32),
    )
    return (dg_out if need_dg else None), (du_out if need_du else None), (dw_out if need_dw else None)


def cuda_transpose_i8_2d_inplace(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """Fast 32x32 shared-memory 1-byte transpose `src [R, C] -> dst [C, R]` in-place (preserves data_ptr)."""
    if (
        not src.is_cuda
        or not dst.is_cuda
        or src.element_size() != 1
        or dst.dtype != src.dtype
        or src.ndim != 2
        or dst.ndim != 2
        or not src.is_contiguous()
        or not dst.is_contiguous()
        or dst.shape != (src.shape[1], src.shape[0])
        or torch.compiler.is_compiling()
    ):
        return False
    lib = _load_or_build_lib()
    if lib is None:
        return False
    r, c = int(src.shape[0]), int(src.shape[1])
    if r == 0 or c == 0:
        return True
    stream = torch.cuda.current_stream(src.device).cuda_stream
    err = lib.launch_transpose_i8_2d(src.data_ptr(), dst.data_ptr(), r, c, stream)
    if err != 0:
        raise RuntimeError(f"launch_transpose_i8_2d failed with CUDA error {err}")
    _bump_tensor_version(dst)
    return True


def _run_transpose_1byte_2d_impl(src: torch.Tensor) -> torch.Tensor:
    """Pure 1-byte bit-exact 2D transpose `[R, C] -> [C, R]` contiguous (int8/uint8/fp8).

    Prefers the bank-conflict-free 32x32 shared-memory CUDA C kernel (`launch_transpose_i8_2d`)
    and falls back to eager `uint8` transpose when `nvcc` is unavailable or on CPU.
    """
    src_c = src if src.is_contiguous() else src.contiguous()
    r, c = int(src_c.shape[0]), int(src_c.shape[1])
    if r == 0 or c == 0:
        return torch.empty((c, r), device=src_c.device, dtype=src_c.dtype)
    if src_c.is_cuda:
        lib = _load_or_build_lib()
        if lib is not None:
            out = torch.empty((c, r), device=src_c.device, dtype=src_c.dtype)
            stream = torch.cuda.current_stream(src_c.device).cuda_stream
            err = lib.launch_transpose_i8_2d(src_c.data_ptr(), out.data_ptr(), r, c, stream)
            if err != 0:
                raise RuntimeError(f"launch_transpose_i8_2d failed with CUDA error {err}")
            return out
    return src_c.view(torch.uint8).t().contiguous().view(src_c.dtype)


def _run_sm80_int8_gemm_epilogue_bf16_impl(
    a_i8: torch.Tensor,
    b_i8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    a_c = a_i8 if a_i8.is_contiguous() else a_i8.contiguous()
    b_c = b_i8 if b_i8.is_contiguous() else b_i8.contiguous()
    sx_c = (sx if (sx.dtype == torch.float32 and sx.is_contiguous()) else sx.to(torch.float32).contiguous())
    sw_c = (sw if (sw.dtype == torch.float32 and sw.is_contiguous()) else sw.to(torch.float32).contiguous())
    b_bf: torch.Tensor | None = None
    if bias is not None:
        b_bf = (
            bias
            if (bias.dtype == torch.bfloat16 and bias.is_contiguous())
            else bias.to(torch.bfloat16).contiguous()
        )
    m, k = int(a_c.shape[0]), int(a_c.shape[1])
    n = int(b_c.shape[0])
    out = torch.empty((m, n), device=a_c.device, dtype=torch.bfloat16)
    lib = _load_or_build_lib()
    if lib is None:
        raise RuntimeError("sm80_int8_gemm_bf16 called without compiled CUDA kernel library.")
    stream = torch.cuda.current_stream(a_c.device).cuda_stream
    err = lib.launch_sm80_int8_gemm_epilogue_bf16(
        a_c.data_ptr(),
        b_c.data_ptr(),
        sx_c.data_ptr(),
        sw_c.data_ptr(),
        b_bf.data_ptr() if b_bf is not None else 0,
        out.data_ptr(),
        m,
        n,
        k,
        1.0 / 127.0,
        stream,
    )
    if err != 0:
        raise RuntimeError(f"launch_sm80_int8_gemm_epilogue_bf16 failed with CUDA error {err}")
    return out


_HAS_TORCH_CUSTOM_OP = hasattr(torch, "library") and hasattr(torch.library, "custom_op")
if _HAS_TORCH_CUSTOM_OP:

    @torch.library.custom_op(
        "lmm::sm80_int8_gemm_bf16",
        mutates_args=(),
        schema="(Tensor a_i8, Tensor b_i8, Tensor sx, Tensor sw, Tensor? bias=None) -> Tensor",
    )
    def _sm80_int8_gemm_bf16_op(
        a_i8: torch.Tensor,
        b_i8: torch.Tensor,
        sx: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _run_sm80_int8_gemm_epilogue_bf16_impl(a_i8, b_i8, sx, sw, bias)

    @_sm80_int8_gemm_bf16_op.register_fake
    def _sm80_int8_gemm_bf16_fake(
        a_i8: torch.Tensor,
        b_i8: torch.Tensor,
        sx: torch.Tensor,
        sw: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.empty((a_i8.shape[0], b_i8.shape[0]), device=a_i8.device, dtype=torch.bfloat16)

def _run_fp8_quant_bf16_impl(
    src_2d: torch.Tensor,
    is_e5m2: bool,
    eps: float,
    need_t: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact dynamic per-tensor FP8 quantizer (+ optional fused 1-pass dual-output transpose)."""
    fp8_dtype = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
    src_c = (
        src_2d
        if (src_2d.dtype == torch.bfloat16 and src_2d.is_contiguous())
        else src_2d.to(torch.bfloat16).contiguous()
    )
    r, c = int(src_c.shape[0]), int(src_c.shape[1])
    empty_t = torch.empty((0,), device=src_c.device, dtype=fp8_dtype)
    if r == 0 or c == 0:
        return (
            torch.empty((r, c), device=src_c.device, dtype=fp8_dtype),
            torch.empty((c, r), device=src_c.device, dtype=fp8_dtype) if need_t else empty_t,
            torch.full((), eps / (57344.0 if is_e5m2 else 448.0), device=src_c.device, dtype=torch.float32),
        )
    if src_c.is_cuda:
        lib = _load_or_build_lib()
        if lib is not None:
            sm_count = _get_sm_count(src_c.device)
            max_partial = _persistent_amax_blocks(sm_count, high_reg=False)
            out_row = torch.empty((r, c), device=src_c.device, dtype=fp8_dtype)
            out_t = torch.empty((c, r), device=src_c.device, dtype=fp8_dtype) if need_t else empty_t
            scale_out = torch.empty((), device=src_c.device, dtype=torch.float32)
            partial_amax = torch.empty((max_partial,), device=src_c.device, dtype=torch.float32)
            stream = torch.cuda.current_stream(src_c.device).cuda_stream
            err = lib.launch_fp8_quant_bf16(
                src_c.data_ptr(),
                out_row.data_ptr(),
                out_t.data_ptr() if need_t else 0,
                scale_out.data_ptr(),
                partial_amax.data_ptr(),
                int(max_partial),
                r,
                c,
                float(eps),
                1 if is_e5m2 else 0,
                int(sm_count),
                stream,
            )
            if err != 0:
                raise RuntimeError(f"launch_fp8_quant_bf16 failed with CUDA error {err}")
            return out_row, out_t, scale_out

    # Graceful exact eager PyTorch fallback (CPU or no nvcc; still opaque to Inductor!)
    fp8_max = 57344.0 if is_e5m2 else 448.0
    xf = src_c.float()
    amax = xf.abs().amax().clamp(min=eps)
    scale_out = (amax / fp8_max).reshape(())
    inv_scale = fp8_max / amax
    out_row = (xf * inv_scale).clamp(-fp8_max, fp8_max).to(fp8_dtype).contiguous()
    out_t = (
        out_row.view(torch.uint8).t().contiguous().view(fp8_dtype) if need_t else empty_t
    )
    return out_row, out_t, scale_out


def _run_rmsnorm_fp8_rstd_bf16_impl(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    quant_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass RMSNorm + RSTD + Global-Amax -> FP8 E4M3 (exact dynamic per-tensor scaling)."""
    x_c = (
        x_2d
        if (x_2d.dtype == torch.bfloat16 and x_2d.is_contiguous())
        else x_2d.to(torch.bfloat16).contiguous()
    )
    w_c = (
        norm_weight
        if (norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous())
        else norm_weight.to(torch.bfloat16).contiguous()
    )
    m, k = int(x_c.shape[0]), int(x_c.shape[1])
    if x_c.is_cuda and m > 0 and k > 0 and (k & 7) == 0 and k <= 8192:
        lib = _load_or_build_lib()
        if lib is not None and (x_c.data_ptr() & 15) == 0 and (w_c.data_ptr() & 15) == 0:
            sm_count = _get_sm_count(x_c.device)
            max_partial = _persistent_amax_blocks(sm_count, high_reg=(k > 2048))
            xn_tmp = torch.empty((m, k), device=x_c.device, dtype=torch.bfloat16)
            out_fp8 = torch.empty((m, k), device=x_c.device, dtype=torch.float8_e4m3fn)
            scale_out = torch.empty((), device=x_c.device, dtype=torch.float32)
            rstd = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
            partial_amax = torch.empty((max_partial,), device=x_c.device, dtype=torch.float32)
            stream = torch.cuda.current_stream(x_c.device).cuda_stream
            err = lib.launch_rmsnorm_fp8_rstd_bf16(
                x_c.data_ptr(),
                w_c.data_ptr(),
                xn_tmp.data_ptr(),
                out_fp8.data_ptr(),
                scale_out.data_ptr(),
                rstd.data_ptr(),
                partial_amax.data_ptr(),
                int(max_partial),
                m,
                k,
                float(norm_eps),
                float(quant_eps),
                int(sm_count),
                stream,
            )
            if err != 0:
                raise RuntimeError(f"launch_rmsnorm_fp8_rstd_bf16 failed with CUDA error {err}")
            return out_fp8, scale_out, rstd

    # Graceful exact PyTorch fallback
    xf = x_c.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    xn = xf * rstd * w_c.float()
    amax = xn.abs().amax().clamp(min=quant_eps)
    scale_out = (amax / 448.0).reshape(())
    out_fp8 = (xn * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return out_fp8, scale_out, rstd


def _run_swiglu_rmsnorm_fp8_rstd_bf16_impl(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    quant_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass SwiGLU + RMSNorm + RSTD + Global-Amax -> FP8 E4M3 (zero intermediate `h`)."""
    g_c = (
        gate_2d
        if (gate_2d.dtype == torch.bfloat16 and gate_2d.is_contiguous())
        else gate_2d.to(torch.bfloat16).contiguous()
    )
    u_c = (
        up_2d
        if (up_2d.dtype == torch.bfloat16 and up_2d.is_contiguous())
        else up_2d.to(torch.bfloat16).contiguous()
    )
    w_c = (
        norm_weight
        if (norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous())
        else norm_weight.to(torch.bfloat16).contiguous()
    )
    m, k = int(g_c.shape[0]), int(g_c.shape[1])
    if g_c.is_cuda and m > 0 and k > 0 and (k & 7) == 0 and k <= 8192:
        lib = _load_or_build_lib()
        if (
            lib is not None
            and (g_c.data_ptr() & 15) == 0
            and (u_c.data_ptr() & 15) == 0
            and (w_c.data_ptr() & 15) == 0
        ):
            sm_count = _get_sm_count(g_c.device)
            max_partial = _persistent_amax_blocks(sm_count, high_reg=True)
            hn_tmp = torch.empty((m, k), device=g_c.device, dtype=torch.bfloat16)
            out_fp8 = torch.empty((m, k), device=g_c.device, dtype=torch.float8_e4m3fn)
            scale_out = torch.empty((), device=g_c.device, dtype=torch.float32)
            rstd = torch.empty((m, 1), device=g_c.device, dtype=torch.float32)
            partial_amax = torch.empty((max_partial,), device=g_c.device, dtype=torch.float32)
            stream = torch.cuda.current_stream(g_c.device).cuda_stream
            err = lib.launch_swiglu_rmsnorm_fp8_rstd_bf16(
                g_c.data_ptr(),
                u_c.data_ptr(),
                w_c.data_ptr(),
                hn_tmp.data_ptr(),
                out_fp8.data_ptr(),
                scale_out.data_ptr(),
                rstd.data_ptr(),
                partial_amax.data_ptr(),
                int(max_partial),
                m,
                k,
                float(norm_eps),
                float(quant_eps),
                int(sm_count),
                stream,
            )
            if err != 0:
                raise RuntimeError(
                    f"launch_swiglu_rmsnorm_fp8_rstd_bf16 failed with CUDA error {err}"
                )
            return out_fp8, scale_out, rstd

    # Graceful exact PyTorch fallback
    gf = g_c.float()
    hf = (gf * torch.sigmoid(gf)) * u_c.float()
    rstd = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    hn = hf * rstd * w_c.float()
    amax = hn.abs().amax().clamp(min=quant_eps)
    scale_out = (amax / 448.0).reshape(())
    out_fp8 = (hn * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return out_fp8, scale_out, rstd


if _HAS_TORCH_CUSTOM_OP:

    @torch.library.custom_op(
        "lmm::transpose_1byte_2d",
        mutates_args=(),
        schema="(Tensor src) -> Tensor",
    )
    def _transpose_1byte_2d_op(src: torch.Tensor) -> torch.Tensor:
        return _run_transpose_1byte_2d_impl(src)

    @_transpose_1byte_2d_op.register_fake
    def _transpose_1byte_2d_fake(src: torch.Tensor) -> torch.Tensor:
        return torch.empty((src.shape[1], src.shape[0]), device=src.device, dtype=src.dtype)

    @torch.library.custom_op(
        "lmm::fp8_quant_bf16",
        mutates_args=(),
        schema="(Tensor src, bool is_e5m2, float eps, bool need_t) -> (Tensor, Tensor, Tensor)",
    )
    def _fp8_quant_bf16_op(
        src: torch.Tensor, is_e5m2: bool, eps: float, need_t: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _run_fp8_quant_bf16_impl(src, is_e5m2, eps, need_t)

    @_fp8_quant_bf16_op.register_fake
    def _fp8_quant_bf16_fake(
        src: torch.Tensor, is_e5m2: bool, eps: float, need_t: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = torch.float8_e5m2 if is_e5m2 else torch.float8_e4m3fn
        out_row = torch.empty((src.shape[0], src.shape[1]), device=src.device, dtype=dt)
        out_t = (
            torch.empty((src.shape[1], src.shape[0]), device=src.device, dtype=dt)
            if need_t
            else torch.empty((0,), device=src.device, dtype=dt)
        )
        scale = torch.empty((), device=src.device, dtype=torch.float32)
        return out_row, out_t, scale

    @torch.library.custom_op(
        "lmm::rmsnorm_fp8_rstd_bf16",
        mutates_args=(),
        schema="(Tensor x, Tensor norm_w, float norm_eps, float quant_eps) -> (Tensor, Tensor, Tensor)",
    )
    def _rmsnorm_fp8_rstd_bf16_op(
        x: torch.Tensor, norm_w: torch.Tensor, norm_eps: float, quant_eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _run_rmsnorm_fp8_rstd_bf16_impl(x, norm_w, norm_eps, quant_eps)

    @_rmsnorm_fp8_rstd_bf16_op.register_fake
    def _rmsnorm_fp8_rstd_bf16_fake(
        x: torch.Tensor, norm_w: torch.Tensor, norm_eps: float, quant_eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((), device=x.device, dtype=torch.float32),
            torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32),
        )

    @torch.library.custom_op(
        "lmm::swiglu_rmsnorm_fp8_rstd_bf16",
        mutates_args=(),
        schema="(Tensor gate, Tensor up, Tensor norm_w, float norm_eps, float quant_eps) -> (Tensor, Tensor, Tensor)",
    )
    def _swiglu_rmsnorm_fp8_rstd_bf16_op(
        gate: torch.Tensor,
        up: torch.Tensor,
        norm_w: torch.Tensor,
        norm_eps: float,
        quant_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _run_swiglu_rmsnorm_fp8_rstd_bf16_impl(gate, up, norm_w, norm_eps, quant_eps)

    @_swiglu_rmsnorm_fp8_rstd_bf16_op.register_fake
    def _swiglu_rmsnorm_fp8_rstd_bf16_fake(
        gate: torch.Tensor,
        up: torch.Tensor,
        norm_w: torch.Tensor,
        norm_eps: float,
        quant_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty((gate.shape[0], gate.shape[1]), device=gate.device, dtype=torch.float8_e4m3fn),
            torch.empty((), device=gate.device, dtype=torch.float32),
            torch.empty((gate.shape[0], 1), device=gate.device, dtype=torch.float32),
        )

    @torch.library.custom_op(
        "lmm::rmsnorm_bwd_scaled_bf16",
        mutates_args=(),
        schema="(Tensor dx_raw, Tensor? sw, Tensor x, Tensor norm_w, Tensor rstd, bool need_dx, bool need_dw, bool dw_fp32) -> (Tensor, Tensor)",
    )
    def _rmsnorm_bwd_scaled_bf16_op(
        dx_raw: torch.Tensor,
        sw: Optional[torch.Tensor],
        x: torch.Tensor,
        norm_w: torch.Tensor,
        rstd: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
        dw_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _run_rmsnorm_bwd_scaled_bf16_impl(
            dx_raw, sw, x, norm_w, rstd, need_dx, need_dw, dw_fp32
        )

    @_rmsnorm_bwd_scaled_bf16_op.register_fake
    def _rmsnorm_bwd_scaled_bf16_fake(
        dx_raw: torch.Tensor,
        sw: Optional[torch.Tensor],
        x: torch.Tensor,
        norm_w: torch.Tensor,
        rstd: torch.Tensor,
        need_dx: bool,
        need_dw: bool,
        dw_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dw_dt = torch.float32 if dw_fp32 else torch.bfloat16
        return (
            torch.empty_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=torch.bfloat16),
            torch.empty((x.shape[1],), device=x.device, dtype=dw_dt) if need_dw else torch.empty((0,), device=x.device, dtype=dw_dt),
        )

    @torch.library.custom_op(
        "lmm::swiglu_rmsnorm_bwd_scaled_bf16",
        mutates_args=(),
        schema="(Tensor dx_raw, Tensor? sw, Tensor gate, Tensor up, Tensor norm_w, Tensor rstd, bool need_dg, bool need_du, bool need_dw, bool dw_fp32) -> (Tensor, Tensor, Tensor)",
    )
    def _swiglu_rmsnorm_bwd_scaled_bf16_op(
        dx_raw: torch.Tensor,
        sw: Optional[torch.Tensor],
        gate: torch.Tensor,
        up: torch.Tensor,
        norm_w: torch.Tensor,
        rstd: torch.Tensor,
        need_dg: bool,
        need_du: bool,
        need_dw: bool,
        dw_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _run_swiglu_rmsnorm_bwd_scaled_bf16_impl(
            dx_raw, sw, gate, up, norm_w, rstd, need_dg, need_du, need_dw, dw_fp32
        )

    @_swiglu_rmsnorm_bwd_scaled_bf16_op.register_fake
    def _swiglu_rmsnorm_bwd_scaled_bf16_fake(
        dx_raw: torch.Tensor,
        sw: Optional[torch.Tensor],
        gate: torch.Tensor,
        up: torch.Tensor,
        norm_w: torch.Tensor,
        rstd: torch.Tensor,
        need_dg: bool,
        need_du: bool,
        need_dw: bool,
        dw_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dw_dt = torch.float32 if dw_fp32 else torch.bfloat16
        return (
            torch.empty_like(gate) if need_dg else torch.empty((0,), device=gate.device, dtype=torch.bfloat16),
            torch.empty_like(up) if need_du else torch.empty((0,), device=up.device, dtype=torch.bfloat16),
            torch.empty((gate.shape[1],), device=gate.device, dtype=dw_dt) if need_dw else torch.empty((0,), device=gate.device, dtype=dw_dt),
        )


def cuda_fp8_quant_bf16(
    src_2d: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    eps: float = 1e-12,
    *,
    need_t: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Opaque, compile- & CUDAGraph-safe exact dynamic FP8 quantizer (+ optional fused 1-pass transpose).

    Returns `(out_row [R, C], out_t [C, R] or None, scale_fp32 ())`.
    """
    is_e5m2 = fp8_dtype == torch.float8_e5m2
    if torch.compiler.is_compiling() and _HAS_TORCH_CUSTOM_OP:
        out_row, out_t, scale = _fp8_quant_bf16_op(src_2d, bool(is_e5m2), float(eps), bool(need_t))
        return out_row, (out_t if need_t else None), scale
    out_row, out_t, scale = _run_fp8_quant_bf16_impl(src_2d, bool(is_e5m2), float(eps), bool(need_t))
    return out_row, (out_t if need_t else None), scale


def cuda_rmsnorm_fp8_rstd_bf16(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-5,
    quant_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque, compile- & CUDAGraph-safe 1-pass RMSNorm + RSTD + Global-Amax -> FP8 E4M3."""
    if torch.compiler.is_compiling() and _HAS_TORCH_CUSTOM_OP:
        return _rmsnorm_fp8_rstd_bf16_op(x_2d, norm_weight, float(norm_eps), float(quant_eps))
    return _run_rmsnorm_fp8_rstd_bf16_impl(x_2d, norm_weight, float(norm_eps), float(quant_eps))


def cuda_swiglu_rmsnorm_fp8_rstd_bf16(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-5,
    quant_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Opaque, compile- & CUDAGraph-safe 1-pass SwiGLU + RMSNorm + RSTD + Global-Amax -> FP8 E4M3."""
    if torch.compiler.is_compiling() and _HAS_TORCH_CUSTOM_OP:
        return _swiglu_rmsnorm_fp8_rstd_bf16_op(
            gate_2d, up_2d, norm_weight, float(norm_eps), float(quant_eps)
        )
    return _run_swiglu_rmsnorm_fp8_rstd_bf16_impl(
        gate_2d, up_2d, norm_weight, float(norm_eps), float(quant_eps)
    )


def cuda_transpose_1byte_2d(src: torch.Tensor) -> torch.Tensor:
    """Opaque, compile-safe, CUDAGraph-safe 1-byte 2D transpose `[R, C] -> [C, R]` contiguous.

    Supports `float8_e4m3fn`, `float8_e5m2`, `int8`, and `uint8`. Under `torch.compile`, dispatches
    through `@torch.library.custom_op("lmm::transpose_1byte_2d")` so TorchInductor cannot
    horizontally fuse row-major FP8 stores with transposed FP8 stores into a single Triton kernel
    (avoiding the sm_89 CUDA 12.x `ptxas` miscompilation — PyTorch #210854 / Triton #13052 —
    while keeping 0 Dynamo graph breaks and full `regional_cudagraphs` compatibility).
    """
    if src.ndim != 2 or src.element_size() != 1:
        raise ValueError(
            f"cuda_transpose_1byte_2d requires a 2D 1-byte tensor, got shape={tuple(src.shape)} dtype={src.dtype}."
        )
    if torch.compiler.is_compiling() and _HAS_TORCH_CUSTOM_OP:
        return _transpose_1byte_2d_op(src)
    return _run_transpose_1byte_2d_impl(src)


def cuda_sm80_int8_gemm_epilogue_bf16(
    a_i8: torch.Tensor,
    b_i8: torch.Tensor,
    sx: torch.Tensor,
    sw: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """sm_80+ Fused-Epilogue INT8 Tensor Core GEMM -> BF16 (0 INT32 HBM, 0 Dynamo breaks, CUDAGraph-safe).

    Computes `bf16((a_i8 @ b_i8.T) * sx * (sw / 127.0) + opt_bias)` in a single kernel launch.
    Automatically returns None for automatic fallback on GPUs < sm_80, unsupported shapes, or missing nvcc.
    """
    if (
        not a_i8.is_cuda
        or not b_i8.is_cuda
        or a_i8.dtype != torch.int8
        or b_i8.dtype != torch.int8
        or a_i8.ndim != 2
        or b_i8.ndim != 2
        or a_i8.shape[1] != b_i8.shape[1]
    ):
        return None
    m, k = int(a_i8.shape[0]), int(a_i8.shape[1])
    n = int(b_i8.shape[0])
    if m <= 0 or n <= 0 or k <= 0 or (k & 31) != 0 or (n & 7) != 0:
        return None
    if not sm80_int8_gemm_available(a_i8.device):
        return None
    if torch.compiler.is_compiling():
        if _HAS_TORCH_CUSTOM_OP:
            return _sm80_int8_gemm_bf16_op(a_i8, b_i8, sx, sw, bias)
        return None
    return _run_sm80_int8_gemm_epilogue_bf16_impl(a_i8, b_i8, sx, sw, bias)
