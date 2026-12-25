"""Self-contained L4 / CUDA roofline & phase profiler for Phase 3B (zero side effects).

Measures exact per-phase GPU timings with zero intra-step syncs:
- Data / Prefetch / H2D (CPU wait + GPU H2D)
- Forward Body (Transformer blocks + MLA + Engram)
- Forward LM-Head + Cross-Entropy (isolated without perturbing torch.compile)
- Backward + Recompute
- Grad-Check / Clip
- Optimizer Step (BF16MasterAdamW int8+SR or AdamW)
- Static / Steady / Peak Allocated / Peak Reserved VRAM & GPU headroom
- Live achieved MFU (%) & HFU (%) from exact module-walk FLOPs
- Unaligned LowRankBitLinear rank audit, active SDPA backend (+ optional --sdpa-ab),
  isolated LM-Head+CE comparison (--ce-ab), 6 Colab Drive Inductor cache env vars audit,
  optional Dynamo graph-break explain, and optional last-step torch.profiler Top-15 table.

Zero side effects: never writes checkpoints, metrics CSVs, or modifies YAML files.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TrainExperimentConfig, load_train_config
from src.data.streaming import (
    PackedWindowStream,
    PrefetchWindowStream,
    load_qwen_tokenizer,
    open_streaming_text_source,
)
from src.model.bitlinear import BitLinear
from src.model.chunked_ce import chunked_linear_cross_entropy
from src.model.dummy_model import DummyQwenHybridModel
from src.model.mla import MultiHeadLatentAttention
from src.model.sub1bit import LowRankBitLinear
from src.training.trainer import (
    _build_optimizer,
    _build_scheduler,
    _check_and_clip_grads,
    _resolve_device,
)

# Known dense BF16 Tensor Core peak TFLOPS (without 2:4 sparsity) for live MFU/HFU reporting
_GPU_PEAK_BF16_TFLOPS: tuple[tuple[str, float], ...] = (
    ("H100", 989.0),
    ("H200", 989.0),
    ("A100", 312.0),
    ("L40S", 362.0),
    ("L40", 181.0),
    ("L4", 121.0),
    ("RTX 4090", 330.0),
    ("RTX 4080", 195.0),
    ("RTX 3090", 142.0),
    ("RTX 3080", 119.0),
    ("RTX 3060", 51.0),
    ("T4", 65.0),
)

_CACHE_ENV_VARS: tuple[tuple[str, str], ...] = (
    ("TORCHINDUCTOR_CACHE_DIR", "Persist Inductor cache on Google Drive"),
    ("TRITON_CACHE_DIR", "Persist Triton cubins on Google Drive"),
    ("TORCHINDUCTOR_FX_GRAPH_CACHE", "Set to 1 for cross-session FX graph cache"),
    ("TORCHINDUCTOR_AUTOGRAD_CACHE", "Set to 1 for AOTAutograd cache"),
    (
        "TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD",
        "Set to 1 so custom autograd.Function (ChunkedCE / Int8MM) hits disk cache",
    ),
    (
        "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING",
        "Optional 1 on 58-SM L4 to tune Triton reduction/pointwise kernels",
    ),
)


def _lookup_peak_bf16_tflops(device_name: str) -> float | None:
    upper = device_name.upper()
    for token, tflops in _GPU_PEAK_BF16_TFLOPS:
        if token in upper:
            return tflops
    return None


def _sdp_backend_name_map() -> dict[int, str]:
    """Safely map SDPBackend pybind11 enum values to readable names."""
    try:
        from torch.nn.attention import SDPBackend
    except ImportError:
        return {}
    mapping: dict[int, str] = {}
    for attr in dir(SDPBackend):
        if attr.startswith("_"):
            continue
        val = getattr(SDPBackend, attr)
        if isinstance(val, SDPBackend):
            mapping[int(val)] = attr
    return mapping


class _SyntheticWindowStream:
    """Zero-network deterministic token batch generator using pinned host memory."""

    def __init__(
        self,
        *,
        vocab_size: int,
        batch_size: int,
        context_len: int,
        target_len: int,
        pin_memory: bool,
        seed: int = 42,
        pool_batches: int = 8,
    ) -> None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self._batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(max(1, pool_batches)):
            ctx = torch.randint(0, vocab_size, (batch_size, context_len), dtype=torch.long, generator=gen)
            tgt = torch.randint(0, vocab_size, (batch_size, target_len), dtype=torch.long, generator=gen)
            if pin_memory and torch.cuda.is_available():
                ctx = ctx.pin_memory()
                tgt = tgt.pin_memory()
            self._batches.append((ctx, tgt))
        self._pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._idx = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ctx_cpu, tgt_cpu = self._batches[self._idx % len(self._batches)]
        self._idx += 1
        non_blocking = self._pin_memory and device.type == "cuda"
        return (
            ctx_cpu.to(device, non_blocking=non_blocking),
            tgt_cpu.to(device, non_blocking=non_blocking),
        )

    def close(self) -> None:
        return None


def compute_exact_model_flops(
    model: DummyQwenHybridModel,
    cfg: TrainExperimentConfig,
    ckpt_fraction: float,
) -> dict[str, Any]:
    """Walk instantiated modules to compute exact Model FLOPs (3x) and HW FLOPs ((3+ckpt)*body+3*head)."""
    bsz = cfg.training.batch_size
    accum = cfg.training.grad_accum_steps
    s_ctx = cfg.data.context_len
    s_tgt = cfg.data.target_len
    if cfg.model.backend == "mla":
        seq_len = s_ctx + s_tgt
    else:
        mem = cfg.model.mamba_adapter.num_memory_tokens if cfg.model.mamba_adapter.enabled else 0
        seq_len = s_tgt + mem

    n_tok = bsz * seq_len
    n_loss = bsz * (s_tgt - 1)
    n_tgt = bsz * s_tgt

    fwd_body_linear = 0.0
    fwd_body_sdpa = 0.0
    fwd_body_engram = 0.0
    unaligned_shapes: dict[tuple[str, int, int, int], int] = {}

    for layer in model.layers:
        # Attention projections
        attn = layer.attn
        if isinstance(attn, MultiHeadLatentAttention):
            proj_names = ("w_dq", "w_uq", "w_dkv", "w_ukv", "w_kr", "w_o")
            num_heads = attn.num_heads
            d_qk = attn.qk_head_dim
            d_v = attn.v_head_dim
        else:
            proj_names = ("q_proj", "k_proj", "v_proj", "o_proj")
            num_heads = cfg.model.num_heads
            d_qk = cfg.model.hidden_size // cfg.model.num_heads
            d_v = d_qk

        for pname in proj_names:
            mod = getattr(attn, pname)
            if isinstance(mod, LowRankBitLinear):
                fwd_body_linear += 2.0 * n_tok * (mod.in_features * mod.rank + mod.rank * mod.out_features)
                if mod.rank % 64 != 0:
                    key = (pname, mod.in_features, mod.rank, mod.out_features)
                    unaligned_shapes[key] = unaligned_shapes.get(key, 0) + 1
            else:
                fwd_body_linear += 2.0 * n_tok * mod.in_features * mod.out_features

        # Causal SDPA FLOPs = 0.5 * 2 * B * H * S^2 * (d_qk + d_v)
        fwd_body_sdpa += float(bsz * num_heads * seq_len * seq_len * (d_qk + d_v))

        # MLP projections
        for pname in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(layer.mlp, pname)
            if isinstance(mod, LowRankBitLinear):
                fwd_body_linear += 2.0 * n_tok * (mod.in_features * mod.rank + mod.rank * mod.out_features)
                if mod.rank % 64 != 0:
                    key = (pname, mod.in_features, mod.rank, mod.out_features)
                    unaligned_shapes[key] = unaligned_shapes.get(key, 0) + 1
            else:
                fwd_body_linear += 2.0 * n_tok * mod.in_features * mod.out_features

        # Engram
        if layer.engram is not None:
            eg = layer.engram
            fwd_body_engram += 2.0 * 2.0 * n_tok * eg.engram_dim * eg.hidden_size
            fwd_body_engram += 2.0 * bsz * eg.hidden_size * seq_len * eg.conv_kernel_size

    fwd_body = fwd_body_linear + fwd_body_sdpa + fwd_body_engram

    fwd_emb_proj = 0.0
    if model.embed_in_proj is not None:
        fwd_emb_proj += 2.0 * n_tok * model.embed_dim * cfg.model.hidden_size
    if model.embed_out_proj is not None:
        fwd_emb_proj += 2.0 * n_tgt * cfg.model.hidden_size * model.embed_dim

    lm_tokens = n_loss if (cfg.training.use_liger_cross_entropy or cfg.training.use_chunked_cross_entropy) else n_loss
    fwd_lm_head = 2.0 * lm_tokens * model.embed_dim * cfg.model.vocab_size
    fwd_head_emb = fwd_emb_proj + fwd_lm_head

    model_flops_step = float(accum) * 3.0 * (fwd_body + fwd_head_emb)
    hw_flops_step = float(accum) * ((3.0 + ckpt_fraction) * fwd_body + 3.0 * fwd_head_emb)

    return {
        "fwd_body_gflops_micro": fwd_body / 1e9,
        "fwd_head_emb_gflops_micro": fwd_head_emb / 1e9,
        "fwd_total_gflops_micro": (fwd_body + fwd_head_emb) / 1e9,
        "model_tflops_step": model_flops_step / 1e12,
        "hw_tflops_step": hw_flops_step / 1e12,
        "unaligned_lowrank_shapes": [
            {
                "proj": k[0],
                "in": k[1],
                "rank": k[2],
                "out": k[3],
                "count": cnt,
                "mod8": k[2] % 8,
                "mod16": k[2] % 16,
                "mod64": k[2] % 64,
            }
            for k, cnt in sorted(unaligned_shapes.items())
        ],
    }


def probe_sdpa(
    cfg: TrainExperimentConfig,
    device: torch.device,
    *,
    run_ab: bool = False,
) -> dict[str, Any]:
    """Inspect active SDPA backend and optionally benchmark Flash vs cuDNN vs Efficient."""
    if device.type != "cuda":
        return {"device": "cpu", "active_backend": "cpu_sdpa", "ab_ms": {}}

    bsz = cfg.training.batch_size
    seq_len = cfg.data.context_len + cfg.data.target_len if cfg.model.backend == "mla" else cfg.data.target_len
    if cfg.model.backend == "mla" and cfg.model.mla is not None:
        num_heads = cfg.model.mla.num_heads
        d_qk = cfg.model.mla.qk_nope_head_dim + cfg.model.mla.qk_rope_head_dim
        d_v = cfg.model.mla.v_head_dim
    else:
        num_heads = cfg.model.num_heads
        d_qk = cfg.model.hidden_size // cfg.model.num_heads
        d_v = d_qk

    dtype = cfg.precision.torch_autocast_dtype() if cfg.precision.use_autocast else torch.float32
    q = torch.randn((bsz, num_heads, seq_len, d_qk), device=device, dtype=dtype)
    k = torch.randn((bsz, num_heads, seq_len, d_qk), device=device, dtype=dtype)
    v = torch.randn((bsz, num_heads, seq_len, d_v), device=device, dtype=dtype)

    sdp_map = _sdp_backend_name_map()
    choice_id = int(torch._fused_sdp_choice(q, k, v, is_causal=True))
    active_name = sdp_map.get(choice_id, str(choice_id))

    flags = {
        "flash_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "cudnn_enabled": bool(getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)()),
        "math_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
    }

    ab_results: dict[str, float | str] = {}
    if run_ab:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        candidates = [
            ("FLASH_ATTENTION", SDPBackend.FLASH_ATTENTION),
            ("CUDNN_ATTENTION", SDPBackend.CUDNN_ATTENTION),
            ("EFFICIENT_ATTENTION", SDPBackend.EFFICIENT_ATTENTION),
        ]
        for label, backend in candidates:
            try:
                q_b = q.detach().clone().requires_grad_(True)
                k_b = k.detach().clone().requires_grad_(True)
                v_b = v.detach().clone().requires_grad_(True)
                with sdpa_kernel([backend]):
                    for _ in range(2):
                        out = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)
                        out.sum().backward()
                        q_b.grad = k_b.grad = v_b.grad = None
                    torch.cuda.synchronize(device)
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    iters = 5
                    ev_s.record()
                    for _ in range(iters):
                        out = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)
                        out.sum().backward()
                        q_b.grad = k_b.grad = v_b.grad = None
                    ev_e.record()
                    torch.cuda.synchronize(device)
                    ab_results[label] = round(ev_s.elapsed_time(ev_e) / float(iters), 3)
            except RuntimeError as exc:
                ab_results[label] = f"unavailable ({str(exc).splitlines()[0][:80]})"

    del q, k, v
    torch.cuda.empty_cache()
    return {
        "shape": [bsz, num_heads, seq_len, d_qk, d_v],
        "dtype": str(dtype),
        "active_backend": active_name,
        "flags": flags,
        "ab_ms_fwd_bwd_1layer": ab_results,
    }


def probe_ce_ab(
    raw_model: DummyQwenHybridModel,
    cfg: TrainExperimentConfig,
    device: torch.device,
    chunk_size: int,
) -> dict[str, Any]:
    """Isolated LM-Head + CE A/B benchmark on detached [B, S_tgt, embed_dim] hidden states."""
    if device.type != "cuda":
        return {"skipped": "CUDA required for CE VRAM/timing A/B"}

    bsz = cfg.training.batch_size
    s_tgt = cfg.data.target_len
    embed_dim = raw_model.embed_dim
    vocab_size = cfg.model.vocab_size
    amp_enabled = cfg.precision.use_autocast
    amp_dtype = cfg.precision.torch_autocast_dtype()
    w_orig = raw_model.lm_head.weight
    b_orig = raw_model.lm_head.bias

    h_base = torch.randn((bsz, s_tgt, embed_dim), device=device, dtype=amp_dtype if amp_enabled else w_orig.dtype)
    labels = torch.randint(0, vocab_size, (bsz, s_tgt), device=device, dtype=torch.long)

    def _bench(fn_name: str, runner: Any) -> dict[str, Any]:
        w_orig.grad = None
        if b_orig is not None:
            b_orig.grad = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            for _ in range(1):
                runner()
                w_orig.grad = None
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            iters = 3
            ev_s.record()
            for _ in range(iters):
                runner()
                w_orig.grad = None
            ev_e.record()
            torch.cuda.synchronize(device)
            ms = ev_s.elapsed_time(ev_e) / float(iters)
            peak_delta_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - base_alloc) / (1024.0**2))
            return {
                "ms_per_micro": round(ms, 2),
                "est_ms_per_step": round(ms * cfg.training.grad_accum_steps, 1),
                "peak_vram_delta_mb": round(peak_delta_mb, 1),
            }
        except RuntimeError as exc:
            w_orig.grad = None
            torch.cuda.empty_cache()
            return {"error": str(exc).splitlines()[0][:100]}

    def _run_legacy_leak() -> None:
        h = h_base.detach().clone().requires_grad_(True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            logits = raw_model.lm_head(h)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, vocab_size).float(), shift_labels.view(-1))
        loss.backward()
        # Keep `logits` alive across backward to mirror return_logits=None retention
        _ = logits.shape

    def _run_clean_slice_first() -> None:
        h = h_base.detach().clone().requires_grad_(True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            shift_logits = raw_model.lm_head(h[:, :-1, :])
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.reshape(-1, vocab_size).float(), shift_labels.reshape(-1))
        loss.backward()

    def _run_chunked_ce() -> None:
        h = h_base.detach().clone().requires_grad_(True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
            loss = chunked_linear_cross_entropy(
                h[:, :-1, :],
                w_orig,
                labels[:, 1:],
                chunk_size=chunk_size,
                ignore_index=-100,
                bias=b_orig,
            )
        loss.backward()

    results: dict[str, Any] = {
        "legacy_return_logits_leak": _bench("legacy", _run_legacy_leak),
        "clean_slice_first_fp32_ce": _bench("clean", _run_clean_slice_first),
        f"chunked_ce_{chunk_size}": _bench("chunked", _run_chunked_ce),
    }

    # Include LigerCE if installed in environment
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore[import-not-found]

        liger_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="mean")

        def _run_liger() -> None:
            h = h_base.detach().clone().requires_grad_(True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                cdtype = amp_dtype if amp_enabled else h.dtype
                inp = h[:, :-1, :].to(cdtype).contiguous().view(-1, embed_dim)
                tgt = labels[:, 1:].contiguous().view(-1)
                loss = liger_fn(w_orig.to(cdtype), inp, tgt)
            loss.backward()

        results["liger_fused_ce"] = _bench("liger", _run_liger)
    except ImportError:
        results["liger_fused_ce"] = {"skipped": "liger_kernel not installed"}

    del h_base, labels
    torch.cuda.empty_cache()
    return results


def probe_isolated_head_ce(
    raw_model: DummyQwenHybridModel,
    cfg: TrainExperimentConfig,
    device: torch.device,
) -> dict[str, float]:
    """Measure isolated LM-Head+CE fwd & bwd times (ms per microbatch) without perturbing compiled graphs."""
    bsz = cfg.training.batch_size
    s_tgt = cfg.data.target_len
    embed_dim = raw_model.embed_dim
    vocab_size = cfg.model.vocab_size
    amp_enabled = cfg.precision.use_autocast
    amp_dtype = cfg.precision.torch_autocast_dtype()
    w = raw_model.lm_head.weight
    b = raw_model.lm_head.bias
    h_dtype = amp_dtype if (amp_enabled and device.type == "cuda") else w.dtype

    h_base = torch.randn((bsz, s_tgt, embed_dim), device=device, dtype=h_dtype)
    labels = torch.randint(0, vocab_size, (bsz, s_tgt), device=device, dtype=torch.long)

    def _fwd(h: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            if raw_model.use_chunked_cross_entropy:
                return chunked_linear_cross_entropy(
                    h[:, :-1, :],
                    w,
                    labels[:, 1:],
                    chunk_size=raw_model.chunked_ce_chunk_size,
                    ignore_index=-100,
                    bias=b,
                )
            if raw_model.use_liger_cross_entropy and device.type == "cuda":
                sh = h[:, :-1, :].contiguous().view(-1, embed_dim)
                sl = labels[:, 1:].contiguous().view(-1)
                return raw_model._compute_liger_fused_ce(sh, sl, ignore_index=-100)
            shift_logits = raw_model.lm_head(h[:, :-1, :])
            return F.cross_entropy(
                shift_logits.reshape(-1, vocab_size).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )

    # Warmup 1 pass
    h0 = h_base.detach().clone().requires_grad_(True)
    _fwd(h0).backward()
    w.grad = None
    if b is not None:
        b.grad = None

    iters = 3
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        fwd_ms_total = 0.0
        bwd_ms_total = 0.0
        for _ in range(iters):
            h = h_base.detach().clone().requires_grad_(True)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e0.record()
            loss = _fwd(h)
            e1.record()
            loss.backward()
            e2.record()
            torch.cuda.synchronize(device)
            fwd_ms_total += e0.elapsed_time(e1)
            bwd_ms_total += e1.elapsed_time(e2)
            w.grad = None
            if b is not None:
                b.grad = None
        fwd_ms = fwd_ms_total / float(iters)
        bwd_ms = bwd_ms_total / float(iters)
    else:
        t0 = time.perf_counter()
        loss = _fwd(h_base.detach().clone().requires_grad_(True))
        t1 = time.perf_counter()
        loss.backward()
        t2 = time.perf_counter()
        w.grad = None
        fwd_ms = (t1 - t0) * 1000.0
        bwd_ms = (t2 - t1) * 1000.0

    del h_base, labels
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"fwd_ms_micro": fwd_ms, "bwd_ms_micro": bwd_ms}


def run_dynamo_explain(
    raw_model: DummyQwenHybridModel,
    cfg: TrainExperimentConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Run 1-shot torch._dynamo.explain at batch_size=1 under torch.no_grad() and reset Dynamo afterward."""
    bsz = 1
    ctx = torch.randint(0, cfg.model.vocab_size, (bsz, cfg.data.context_len), device=device, dtype=torch.long)
    tgt = torch.randint(0, cfg.model.vocab_size, (bsz, cfg.data.target_len), device=device, dtype=torch.long)
    use_ctx = ctx if (cfg.model.backend == "mla" or cfg.model.mamba_adapter.enabled) else None
    amp_enabled = cfg.precision.use_autocast
    amp_dtype = cfg.precision.torch_autocast_dtype()

    def _call(t_ids: torch.Tensor, c_ids: torch.Tensor | None) -> torch.Tensor:
        out = raw_model(input_ids=t_ids, context_ids=c_ids, labels=t_ids, return_logits=False)
        return out["loss"]

    raw_model.train()
    torch._dynamo.reset()
    try:
        with torch.no_grad(), torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            explanation = torch._dynamo.explain(_call)(tgt, use_ctx)

        reasons: list[str] = []
        seen: set[str] = set()
        for br in explanation.break_reasons:
            txt = f"{getattr(br, 'reason', str(br))}"
            user_stack = getattr(br, "user_stack", None)
            if user_stack:
                top = user_stack[-1]
                txt = f"{Path(top.filename).name}:{top.lineno} -> {txt}"
            if txt not in seen:
                seen.add(txt)
                reasons.append(txt)

        result: dict[str, Any] = {
            "graph_count": int(explanation.graph_count),
            "graph_break_count": int(explanation.graph_break_count),
            "op_count": int(explanation.op_count),
            "break_reasons": reasons[:10],
        }
    except torch.cuda.OutOfMemoryError as exc:
        result = {
            "graph_count": -1,
            "graph_break_count": -1,
            "op_count": -1,
            "break_reasons": [f"skipped_oom (bsz=1, no_grad): {exc}"],
        }
    finally:
        torch._dynamo.reset()
        del ctx, tgt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


def _apply_cli_overrides(
    cfg: TrainExperimentConfig, args: argparse.Namespace
) -> tuple[TrainExperimentConfig, list[str]]:
    """Apply explicit user-supplied CLI overrides in-memory (never silently, never mutates YAML)."""
    overrides: list[str] = []
    tr = cfg.training

    # Compile mode
    compile_mode_req = args.compile_mode
    if args.no_compile:
        compile_mode_req = "off"
    elif args.compile and compile_mode_req is None:
        compile_mode_req = tr.compile_mode

    if compile_mode_req == "off":
        if tr.torch_compile:
            tr = replace(tr, torch_compile=False)
            overrides.append("torch_compile=False")
    elif compile_mode_req in (
        "default",
        "regional",
        "reduce_overhead",
        "regional_cudagraphs",
        "max_autotune_no_cudagraphs",
    ):
        if (not tr.torch_compile) or (tr.compile_mode != compile_mode_req):
            tr = replace(tr, torch_compile=True, compile_mode=compile_mode_req)
            overrides.append(f"torch_compile=True, compile_mode={compile_mode_req}")

    # Checkpointing
    if args.no_grad_ckpt:
        tr = replace(tr, gradient_checkpointing=False, gradient_checkpointing_ratio=1.0)
        overrides.append("gradient_checkpointing=False")
    elif args.grad_ckpt:
        tr = replace(tr, gradient_checkpointing=True)
        overrides.append("gradient_checkpointing=True")

    if args.ckpt_ratio is not None:
        ratio = float(args.ckpt_ratio)
        if ratio <= 0.0:
            tr = replace(tr, gradient_checkpointing=False, gradient_checkpointing_ratio=1.0)
            overrides.append("gradient_checkpointing=False (ckpt_ratio=0)")
        else:
            tr = replace(tr, gradient_checkpointing=True, gradient_checkpointing_ratio=ratio)
            overrides.append(f"gradient_checkpointing=True, gradient_checkpointing_ratio={ratio}")

    # CE mode
    if args.liger and args.chunked_ce:
        raise ValueError("Cannot pass both --liger and --chunked-ce simultaneously.")
    if args.liger:
        tr = replace(tr, use_liger_cross_entropy=True, use_chunked_cross_entropy=False)
        overrides.append("use_liger_cross_entropy=True, use_chunked_cross_entropy=False")
    elif args.no_liger:
        tr = replace(tr, use_liger_cross_entropy=False)
        overrides.append("use_liger_cross_entropy=False")

    if args.chunked_ce:
        tr = replace(tr, use_chunked_cross_entropy=True, use_liger_cross_entropy=False)
        overrides.append("use_chunked_cross_entropy=True, use_liger_cross_entropy=False")
    elif args.no_chunked_ce:
        tr = replace(tr, use_chunked_cross_entropy=False)
        overrides.append("use_chunked_cross_entropy=False")

    if args.chunk_size is not None:
        tr = replace(tr, chunked_ce_chunk_size=int(args.chunk_size))
        overrides.append(f"chunked_ce_chunk_size={int(args.chunk_size)}")

    # Batch / grad_accum
    if args.batch_size is not None:
        tr = replace(tr, batch_size=int(args.batch_size))
        overrides.append(f"batch_size={int(args.batch_size)}")
    if args.grad_accum is not None:
        tr = replace(tr, grad_accum_steps=int(args.grad_accum))
        overrides.append(f"grad_accum_steps={int(args.grad_accum)}")

    return replace(cfg, training=tr), overrides


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast <2-min L4/CUDA phase profiler & roofline verifier (zero side effects)."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to YAML training config.")
    parser.add_argument("--steps", type=int, default=6, help="Measured steps after warmup (default: 6).")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup steps before measuring (default: 2).")
    parser.add_argument(
        "--data-mode",
        type=str,
        choices=("synthetic", "streaming"),
        default="synthetic",
        help="Use pinned synthetic batches (default, zero network) or live HF streaming.",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        choices=(
            "off",
            "regional",
            "default",
            "reduce_overhead",
            "regional_cudagraphs",
            "max_autotune_no_cudagraphs",
        ),
        default=None,
        help="Override compile mode (off | regional | default | reduce_overhead | regional_cudagraphs | max_autotune_no_cudagraphs).",
    )
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile (respects config compile_mode).")
    parser.add_argument("--no-compile", action="store_true", help="Alias for --compile-mode off.")
    parser.add_argument(
        "--ckpt-ratio",
        type=float,
        default=None,
        help="Override Engram-priority selective checkpointing ratio (e.g. 1.0, 0.5, 0.33, 0.25, or 0.0 for off).",
    )
    parser.add_argument("--grad-ckpt", action="store_true", help="Force gradient_checkpointing=True.")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Force gradient_checkpointing=False.")
    parser.add_argument("--liger", action="store_true", help="Force LigerCE on (disables chunked CE).")
    parser.add_argument("--no-liger", action="store_true", help="Force LigerCE off.")
    parser.add_argument("--chunked-ce", action="store_true", help="Force 0-recompute ChunkedLinearCE on.")
    parser.add_argument("--no-chunked-ce", action="store_true", help="Force ChunkedLinearCE off.")
    parser.add_argument("--chunk-size", type=int, default=None, help="Chunk size for ChunkedLinearCE (default: config/512).")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override grad_accum_steps.")
    parser.add_argument("--sdpa-ab", action="store_true", help="Run Flash vs cuDNN vs Efficient SDPA fwd+bwd micro-benchmark.")
    parser.add_argument("--ce-ab", action="store_true", help="Run isolated LM-Head+CE A/B (leak vs clean vs Liger vs ChunkedCE).")
    parser.add_argument("--explain-dynamo", dest="explain_dynamo", action="store_true", default=None, help="Run 1-shot torch._dynamo.explain audit.")
    parser.add_argument("--no-explain-dynamo", dest="explain_dynamo", action="store_false", help="Skip torch._dynamo.explain audit.")
    parser.add_argument("--torch-profiler", action="store_true", help="Run torch.profiler on the final measured step and print Top-15 ops.")
    parser.add_argument("--trace-out", type=str, default=None, help="Optional path to export Chrome trace JSON (requires --torch-profiler).")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write machine-readable summary JSON.")
    return parser


def run_profile(args: argparse.Namespace) -> dict[str, Any]:
    cfg_raw = load_train_config(args.config)
    cfg, overrides = _apply_cli_overrides(cfg_raw, args)

    torch.manual_seed(cfg.seed)
    device, device_name = _resolve_device(cfg.training.device)
    is_cuda = device.type == "cuda"
    gpu_total_mb = 0.0
    sm_count = 0
    if is_cuda:
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        props = torch.cuda.get_device_properties(device)
        gpu_total_mb = props.total_memory / (1024.0**2)
        sm_count = int(props.multi_processor_count)

    print(f"\n================ L4 / Phase 3B Profiler: {args.config} ================")
    print(f"[Hardware] Device={device_name} | SMs={sm_count} | Total VRAM={gpu_total_mb:.0f} MiB | PyTorch={torch.__version__}")
    if overrides:
        print(f"[Overrides] {'; '.join(overrides)}")
    else:
        print("[Overrides] None (exact YAML settings)")

    # 1. Colab Drive Inductor Cache Env Audit
    cache_env = {k: os.environ.get(k) for k, _ in _CACHE_ENV_VARS}
    missing_cache_vars = [k for k, v in cache_env.items() if not v]
    print("[Inductor Cache Env Audit]")
    for key, desc in _CACHE_ENV_VARS:
        val = cache_env[key]
        status = val if val is not None else "<UNSET>"
        print(f"  {key}={status}  ({desc})")
    if cfg.training.torch_compile and cfg.training.compile_mode == "default" and not cache_env["TORCHINDUCTOR_CACHE_DIR"]:
        print(
            "  [Warning] Monolithic compile_mode='default' without warm TORCHINDUCTOR_CACHE_DIR "
            "can take ~590s on Step 1 on Colab L4. Use --compile-mode regional or --compile-mode off for <2-min profiling."
        )

    # 2. Build Model, Precision, Checkpointing, CE, Optimizer (zero CheckpointManager / zero disk logs)
    expected_master = cfg.precision.torch_master_dtype()
    raw_model = DummyQwenHybridModel(cfg.model).to(device=device)
    if expected_master != torch.float32:
        for param in raw_model.parameters():
            param.data = param.data.to(dtype=expected_master)

    ckpt_indices = raw_model.set_gradient_checkpointing(
        cfg.training.gradient_checkpointing,
        ratio=cfg.training.gradient_checkpointing_ratio,
    )
    ckpt_frac = float(len(ckpt_indices)) / float(max(1, len(raw_model.layers)))
    liger_active = raw_model.set_liger_cross_entropy(cfg.training.use_liger_cross_entropy)
    raw_model.set_chunked_cross_entropy(
        cfg.training.use_chunked_cross_entropy,
        chunk_size=cfg.training.chunked_ce_chunk_size,
    )
    optimizer = _build_optimizer(raw_model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    param_counts = raw_model.parameter_breakdown()
    q_stats = raw_model.quantization_stats()
    roofline = compute_exact_model_flops(raw_model, cfg, ckpt_fraction=ckpt_frac)
    peak_bf16_tflops = _lookup_peak_bf16_tflops(device_name)

    print(
        f"[Model] Real={param_counts['total']:,} | Virtual={q_stats['virtual_total_params']:,} | "
        f"EffBits={q_stats['effective_bits_per_param']:.4f} | "
        f"Ckpt={len(ckpt_indices)}/{len(raw_model.layers)} ({ckpt_frac*100:.0f}%) | "
        f"ChunkedCE={raw_model.use_chunked_cross_entropy}(sz={raw_model.chunked_ce_chunk_size}) | "
        f"LigerCE={liger_active} | Compile={cfg.training.torch_compile}({cfg.training.compile_mode})"
    )
    print(
        f"[Roofline] Model FLOPs (3x)={roofline['model_tflops_step']:.3f} TF/step | "
        f"HW FLOPs (w/ {ckpt_frac*100:.0f}% ckpt)={roofline['hw_tflops_step']:.3f} TF/step | "
        f"Peak BF16 Spec={f'{peak_bf16_tflops:.0f} TFLOPS' if peak_bf16_tflops else 'unknown'}"
    )
    if roofline["unaligned_lowrank_shapes"]:
        print(f"[Rank Audit] Found {len(roofline['unaligned_lowrank_shapes'])} LowRank shape groups NOT 64-aligned:")
        for item in roofline["unaligned_lowrank_shapes"]:
            print(
                f"  {item['proj']:10s} ({item['in']}->{item['rank']}->{item['out']}) x{item['count']:2d} "
                f"| mod8={item['mod8']} mod16={item['mod16']} mod64={item['mod64']}"
            )
    else:
        print("[Rank Audit] All LowRankBitLinear ranks are 64-aligned (optimal Tensor Core tiles).")

    # 3. Pre-Loop Probes (SDPA, CE A/B, Dynamo Explain)
    sdpa_info = probe_sdpa(cfg, device, run_ab=bool(args.sdpa_ab))
    print(f"[SDPA] Active={sdpa_info['active_backend']} | Flags={sdpa_info.get('flags', {})}")
    if sdpa_info.get("ab_ms_fwd_bwd_1layer"):
        print(f"[SDPA A/B 1-layer fwd+bwd ms] {sdpa_info['ab_ms_fwd_bwd_1layer']}")

    ce_ab_info: dict[str, Any] = {}
    if args.ce_ab:
        ce_ab_info = probe_ce_ab(raw_model, cfg, device, chunk_size=cfg.training.chunked_ce_chunk_size)
        print("[CE A/B Isolated Probe]")
        for k, v in ce_ab_info.items():
            print(f"  {k:28s}: {v}")

    run_explain = args.explain_dynamo if args.explain_dynamo is not None else bool(cfg.training.torch_compile)
    dynamo_info: dict[str, Any] = {}
    if run_explain:
        dynamo_info = run_dynamo_explain(raw_model, cfg, device)
        print(
            f"[Dynamo Explain] graphs={dynamo_info['graph_count']} | "
            f"breaks={dynamo_info['graph_break_count']} | ops={dynamo_info['op_count']}"
        )
        for reason in dynamo_info["break_reasons"]:
            print(f"  Break: {reason}")

    # 4. Activate Compile Mode (exact match with trainer.py)
    uses_cudagraphs = False
    if cfg.training.torch_compile:
        cmode = cfg.training.compile_mode
        if cmode == "regional":
            raw_model.enable_regional_compile(dynamic=False)
            model: nn.Module = raw_model
        elif cmode == "regional_cudagraphs":
            raw_model.enable_regional_compile(dynamic=False, mode="reduce-overhead")
            uses_cudagraphs = is_cuda
            model = raw_model
        elif cmode == "max_autotune_no_cudagraphs":
            raw_model.enable_regional_compile(dynamic=False, mode="max-autotune-no-cudagraphs")
            model = raw_model
        elif cmode == "reduce_overhead" and cfg.model.backend == "mla":
            model = torch.compile(raw_model, fullgraph=False, dynamic=False, mode="reduce-overhead")  # type: ignore[assignment]
            uses_cudagraphs = is_cuda
        elif cfg.model.backend == "mla":
            model = torch.compile(raw_model, fullgraph=False, dynamic=False)  # type: ignore[assignment]
        else:
            raw_model.compile_quantized_modules(dynamic=False)
            model = raw_model
    else:
        model = raw_model

    if uses_cudagraphs:
        for param in raw_model.parameters():
            if param.requires_grad and param.grad is None:
                param.grad = torch.zeros_like(param)

    # 5. Data Stream (zero side effects)
    if args.data_mode == "streaming":
        tokenizer = load_qwen_tokenizer(cfg.data.tokenizer_name, expected_min_vocab=cfg.model.vocab_size)
        records = open_streaming_text_source(cfg.data, seed=cfg.seed, skip_docs=0)
        raw_stream = PackedWindowStream(
            records=records,
            tokenizer=tokenizer,
            text_column=cfg.data.text_column,
            context_len=cfg.data.context_len,
            target_len=cfg.data.target_len,
            batch_size=cfg.training.batch_size,
        )
        stream: Any = PrefetchWindowStream(raw_stream, prefetch_batches=4, pin_memory=is_cuda)
    else:
        stream = _SyntheticWindowStream(
            vocab_size=cfg.model.vocab_size,
            batch_size=cfg.training.batch_size,
            context_len=cfg.data.context_len,
            target_len=cfg.data.target_len,
            pin_memory=is_cuda,
            seed=cfg.seed,
        )

    # Zero-sync hook for eager mode body vs head+CE split (NEVER attached when compiled!)
    active_body_event: list[torch.cuda.Event | None] = [None]
    hook_handle = None
    use_eager_hook = is_cuda and (not cfg.training.torch_compile)
    if use_eager_hook:
        boundary_mod: nn.Module = raw_model.embed_out_proj if raw_model.embed_out_proj is not None else raw_model.norm

        def _record_body_end(_mod: nn.Module, _inp: Any, _out: Any) -> None:
            ev = active_body_event[0]
            if ev is not None:
                ev.record()

        hook_handle = boundary_mod.register_forward_hook(_record_body_end)

    use_amp = cfg.precision.use_autocast
    autocast_dtype = cfg.precision.torch_autocast_dtype()
    accum_steps = cfg.training.grad_accum_steps
    tokens_per_step = cfg.training.batch_size * (cfg.data.context_len + cfg.data.target_len) * accum_steps
    target_tokens_per_step = cfg.training.batch_size * (cfg.data.target_len - 1) * accum_steps
    total_steps = max(0, int(args.warmup)) + max(1, int(args.steps))

    warmup_step_ms: list[float] = []
    measured_records: list[dict[str, float]] = []
    static_vram_mb = 0.0
    steady_vram_mb = 0.0
    peak_alloc_mb = 0.0
    peak_reserved_mb = 0.0
    profiler_table: str | None = None

    model.train()
    try:
        for step_idx in range(1, total_steps + 1):
            is_warmup = step_idx <= int(args.warmup)
            is_final_step = step_idx == total_steps
            run_prof_this_step = bool(args.torch_profiler) and is_final_step

            if step_idx == int(args.warmup) + 1 and is_cuda:
                torch.cuda.synchronize(device)
                static_vram_mb = torch.cuda.memory_allocated(device) / (1024.0**2)
                torch.cuda.reset_peak_memory_stats(device)

            prof_ctx: Any = nullcontext()
            if run_prof_this_step:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if is_cuda:
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                prof_ctx = torch.profiler.profile(
                    activities=activities,
                    record_shapes=True,
                    profile_memory=False,
                    with_stack=False,
                )

            with prof_ctx as prof:
                t_wall_start = time.perf_counter()
                optimizer.zero_grad(set_to_none=not uses_cudagraphs)
                if cfg.model.bitlinear.cache_quantized_weights:
                    raw_model.refresh_quantized_weight_cache(
                        compute_dtype=autocast_dtype if use_amp else expected_master,
                        enable_compiled_cache=True,
                    )

                if is_cuda:
                    ev_step_s = torch.cuda.Event(enable_timing=True)
                    ev_clip_s = torch.cuda.Event(enable_timing=True)
                    ev_clip_e = torch.cuda.Event(enable_timing=True)
                    ev_opt_s = torch.cuda.Event(enable_timing=True)
                    ev_opt_e = torch.cuda.Event(enable_timing=True)
                    ev_step_e = torch.cuda.Event(enable_timing=True)
                    micro_events = [
                        (
                            torch.cuda.Event(enable_timing=True),  # h2d_s
                            torch.cuda.Event(enable_timing=True),  # h2d_e
                            torch.cuda.Event(enable_timing=True),  # fwd_s
                            torch.cuda.Event(enable_timing=True),  # body_e
                            torch.cuda.Event(enable_timing=True),  # fwd_e
                            torch.cuda.Event(enable_timing=True),  # bwd_s
                            torch.cuda.Event(enable_timing=True),  # bwd_e
                        )
                        for _ in range(accum_steps)
                    ]
                    ev_step_s.record()
                else:
                    micro_events = []

                cpu_data_ms = 0.0
                cpu_fwd_ms = 0.0
                cpu_bwd_ms = 0.0
                loss_accum_t = torch.zeros((), device=device, dtype=torch.float32)

                for m_idx in range(accum_steps):
                    if uses_cudagraphs:
                        torch.compiler.cudagraph_mark_step_begin()
                    t_d0 = time.perf_counter()
                    if is_cuda:
                        micro_events[m_idx][0].record()
                    context_ids, target_ids = stream.next_batch(device)
                    if is_cuda:
                        micro_events[m_idx][1].record()
                    cpu_data_ms += (time.perf_counter() - t_d0) * 1000.0

                    amp_ctx = (
                        torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
                        if use_amp
                        else nullcontext()
                    )
                    use_ctx = (
                        context_ids
                        if (cfg.model.backend == "mla" or cfg.model.mamba_adapter.enabled)
                        else None
                    )

                    t_f0 = time.perf_counter()
                    if is_cuda:
                        micro_events[m_idx][2].record()
                        active_body_event[0] = micro_events[m_idx][3] if use_eager_hook else None
                    with amp_ctx:
                        out = model(
                            input_ids=target_ids,
                            context_ids=use_ctx,
                            labels=target_ids,
                            return_logits=False,
                        )
                        raw_loss = out["loss"]
                        aux_loss = out.get("aux_loss")
                    if is_cuda:
                        active_body_event[0] = None
                        micro_events[m_idx][4].record()
                    cpu_fwd_ms += (time.perf_counter() - t_f0) * 1000.0

                    total_loss = raw_loss + aux_loss if aux_loss is not None else raw_loss
                    scaled_loss = total_loss / float(accum_steps)
                    loss_accum_t = loss_accum_t + raw_loss.detach().float() / float(accum_steps)

                    t_b0 = time.perf_counter()
                    if is_cuda:
                        micro_events[m_idx][5].record()
                    scaled_loss.backward()
                    if is_cuda:
                        micro_events[m_idx][6].record()
                    cpu_bwd_ms += (time.perf_counter() - t_b0) * 1000.0

                if not torch.isfinite(loss_accum_t):
                    raise RuntimeError(f"Non-finite loss ({float(loss_accum_t.item())}) at profile step {step_idx}.")

                t_c0 = time.perf_counter()
                if is_cuda:
                    ev_clip_s.record()
                _check_and_clip_grads(raw_model, cfg.training.grad_clip_norm, compute_module_breakdown=False)
                if is_cuda:
                    ev_clip_e.record()
                cpu_clip_ms = (time.perf_counter() - t_c0) * 1000.0

                t_o0 = time.perf_counter()
                if is_cuda:
                    ev_opt_s.record()
                optimizer.step()
                scheduler.step()
                if is_cuda:
                    ev_opt_e.record()
                    ev_step_e.record()
                    torch.cuda.synchronize(device)
                cpu_opt_ms = (time.perf_counter() - t_o0) * 1000.0
                wall_step_ms = (time.perf_counter() - t_wall_start) * 1000.0

            if run_prof_this_step and prof is not None:
                sort_key = "self_cuda_time_total" if is_cuda else "self_cpu_time_total"
                profiler_table = prof.key_averages().table(sort_by=sort_key, row_limit=15)
                if args.trace_out:
                    prof.export_chrome_trace(args.trace_out)

            if is_warmup:
                warmup_step_ms.append(wall_step_ms)
                tag = "Warmup Step 1 (Compile/Init)" if step_idx == 1 else f"Warmup Step {step_idx}"
                print(f"[{tag}] {wall_step_ms / 1000.0:.3f} s ({wall_step_ms:.1f} ms)")
            else:
                if is_cuda:
                    h2d_ms = sum(e[0].elapsed_time(e[1]) for e in micro_events)
                    fwd_tot_ms = sum(e[2].elapsed_time(e[4]) for e in micro_events)
                    if use_eager_hook:
                        fwd_body_ms = sum(e[2].elapsed_time(e[3]) for e in micro_events)
                        fwd_head_ms = sum(e[3].elapsed_time(e[4]) for e in micro_events)
                    else:
                        fwd_body_ms = fwd_tot_ms
                        fwd_head_ms = 0.0
                    bwd_tot_ms = sum(e[5].elapsed_time(e[6]) for e in micro_events)
                    clip_ms = ev_clip_s.elapsed_time(ev_clip_e)
                    opt_ms = ev_opt_s.elapsed_time(ev_opt_e)
                    gpu_step_ms = ev_step_s.elapsed_time(ev_step_e)
                else:
                    h2d_ms = cpu_data_ms
                    fwd_tot_ms = cpu_fwd_ms
                    fwd_body_ms = cpu_fwd_ms
                    fwd_head_ms = 0.0
                    bwd_tot_ms = cpu_bwd_ms
                    clip_ms = cpu_clip_ms
                    opt_ms = cpu_opt_ms
                    gpu_step_ms = wall_step_ms

                measured_records.append(
                    {
                        "wall_step_ms": wall_step_ms,
                        "gpu_step_ms": gpu_step_ms,
                        "data_cpu_ms": cpu_data_ms,
                        "data_h2d_ms": h2d_ms,
                        "fwd_total_ms": fwd_tot_ms,
                        "fwd_body_ms": fwd_body_ms,
                        "fwd_head_ce_ms": fwd_head_ms,
                        "bwd_recompute_total_ms": bwd_tot_ms,
                        "grad_clip_ms": clip_ms,
                        "optimizer_ms": opt_ms,
                    }
                )

        if is_cuda:
            torch.cuda.synchronize(device)
            steady_vram_mb = torch.cuda.memory_allocated(device) / (1024.0**2)
            peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
            peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024.0**2)
            if static_vram_mb == 0.0:
                static_vram_mb = steady_vram_mb
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        stream.close()

    # 6. Isolated LM-Head + CE split for compiled (or CPU) runs without perturbing compiled graphs
    head_probe = probe_isolated_head_ce(raw_model, cfg, device)
    isolated_head_fwd_step_ms = head_probe["fwd_ms_micro"] * float(accum_steps)
    isolated_head_bwd_step_ms = head_probe["bwd_ms_micro"] * float(accum_steps)

    def _med(key: str) -> float:
        return float(statistics.median(r[key] for r in measured_records))

    med_step_ms = _med("wall_step_ms")
    mean_step_ms = float(statistics.mean(r["wall_step_ms"] for r in measured_records))
    med_fwd_tot = _med("fwd_total_ms")
    med_bwd_tot = _med("bwd_recompute_total_ms")

    if use_eager_hook:
        med_fwd_body = _med("fwd_body_ms")
        med_fwd_head = _med("fwd_head_ce_ms")
    else:
        med_fwd_head = min(isolated_head_fwd_step_ms, med_fwd_tot)
        med_fwd_body = max(0.0, med_fwd_tot - med_fwd_head)

    med_bwd_head = min(isolated_head_bwd_step_ms, med_bwd_tot)
    med_bwd_body = max(0.0, med_bwd_tot - med_bwd_head)
    med_data_cpu = _med("data_cpu_ms")
    med_data_h2d = _med("data_h2d_ms")
    med_clip = _med("grad_clip_ms")
    med_opt = _med("optimizer_ms")

    step_sec = max(med_step_ms / 1000.0, 1e-6)
    tok_per_sec = tokens_per_step / step_sec
    tgt_tok_per_sec = target_tokens_per_step / step_sec
    mfu_pct = (
        (roofline["model_tflops_step"] / (peak_bf16_tflops * step_sec)) * 100.0
        if peak_bf16_tflops
        else None
    )
    hfu_pct = (
        (roofline["hw_tflops_step"] / (peak_bf16_tflops * step_sec)) * 100.0
        if peak_bf16_tflops
        else None
    )

    print("\n================ Measured Steady-State Breakdown ================")
    print(
        f"Step Time (median / mean): {med_step_ms:.1f} ms / {mean_step_ms:.1f} ms "
        f"({step_sec:.3f} s/step)"
    )
    print(f"Throughput:                {tok_per_sec:,.0f} tok/s (target: {tgt_tok_per_sec:,.0f} tok/s)")
    if mfu_pct is not None and hfu_pct is not None:
        print(f"Achieved MFU / HFU:        {mfu_pct:.2f}% / {hfu_pct:.2f}% (vs {peak_bf16_tflops:.0f} TF BF16 spec)")

    def _pct(val: float) -> float:
        return 100.0 * val / max(med_step_ms, 1e-6)

    print("\nPhase Breakdown (median ms/step):")
    print(f"  Data/H2D (CPU wait / GPU H2D) : {med_data_cpu:7.1f} ms / {med_data_h2d:7.1f} ms ({_pct(med_data_cpu):5.1f}%)")
    print(f"  Forward Body                  : {med_fwd_body:7.1f} ms ({_pct(med_fwd_body):5.1f}%)")
    print(f"  Forward LM-Head + CE          : {med_fwd_head:7.1f} ms ({_pct(med_fwd_head):5.1f}%)")
    print(f"  Backward + Recompute (Total)  : {med_bwd_tot:7.1f} ms ({_pct(med_bwd_tot):5.1f}%)")
    print(f"    -> Body Bwd + Recompute     : {med_bwd_body:7.1f} ms ({_pct(med_bwd_body):5.1f}%)")
    print(f"    -> LM-Head + CE Bwd (est)   : {med_bwd_head:7.1f} ms ({_pct(med_bwd_head):5.1f}%)")
    print(f"  Grad-Check / Clip             : {med_clip:7.1f} ms ({_pct(med_clip):5.1f}%)")
    print(f"  Optimizer Step                : {med_opt:7.1f} ms ({_pct(med_opt):5.1f}%)")

    if is_cuda:
        headroom_mb = max(0.0, gpu_total_mb - peak_alloc_mb)
        print(
            f"\nVRAM (MiB): Static={static_vram_mb:.0f} | Steady={steady_vram_mb:.0f} | "
            f"PeakAlloc={peak_alloc_mb:.0f} | PeakReserved={peak_reserved_mb:.0f} | "
            f"Headroom={headroom_mb:.0f} ({100.0 * headroom_mb / max(gpu_total_mb, 1.0):.1f}%)"
        )

    if profiler_table is not None:
        print("\n================ torch.profiler Top-15 Ops (Final Step) ================")
        print(profiler_table)

    summary: dict[str, Any] = {
        "config": str(args.config),
        "overrides": overrides,
        "device_name": device_name,
        "sm_count": sm_count,
        "gpu_total_mb": round(gpu_total_mb, 1),
        "cache_env": cache_env,
        "missing_cache_vars": missing_cache_vars,
        "params": param_counts,
        "quant_stats": q_stats,
        "roofline": roofline,
        "sdpa": sdpa_info,
        "ce_ab": ce_ab_info,
        "dynamo_explain": dynamo_info,
        "warmup_step_ms": [round(x, 2) for x in warmup_step_ms],
        "steady_median_ms": round(med_step_ms, 2),
        "steady_mean_ms": round(mean_step_ms, 2),
        "tokens_per_sec": round(tok_per_sec, 1),
        "target_tokens_per_sec": round(tgt_tok_per_sec, 1),
        "mfu_pct": round(mfu_pct, 2) if mfu_pct is not None else None,
        "hfu_pct": round(hfu_pct, 2) if hfu_pct is not None else None,
        "phases_ms": {
            "data_cpu": round(med_data_cpu, 2),
            "data_h2d": round(med_data_h2d, 2),
            "forward_body": round(med_fwd_body, 2),
            "forward_lm_head_ce": round(med_fwd_head, 2),
            "backward_recompute_total": round(med_bwd_tot, 2),
            "backward_body_recompute": round(med_bwd_body, 2),
            "backward_lm_head_ce": round(med_bwd_head, 2),
            "grad_clip": round(med_clip, 2),
            "optimizer": round(med_opt, 2),
        },
        "vram_mb": {
            "static": round(static_vram_mb, 1),
            "steady": round(steady_vram_mb, 1),
            "peak_allocated": round(peak_alloc_mb, 1),
            "peak_reserved": round(peak_reserved_mb, 1),
            "headroom": round(max(0.0, gpu_total_mb - peak_alloc_mb), 1) if is_cuda else 0.0,
        },
    }

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[JSON] Saved summary to {out_path}")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_profile(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
