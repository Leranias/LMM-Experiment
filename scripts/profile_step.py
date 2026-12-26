"""Standalone step-level training profiler (CUDA-Event Phase Breakdown + torch.profiler).

Builds the EXACT same model, optimizer, scheduler, compile, and streaming DataLoader pipeline
as `scripts/train.py`, saves NOTHING to disk (no checkpoints, no logs), runs warmup steps,
then measures:
  1. Phase Breakdown (ms/Step & % of Wall-Clock) across 5 real training steps (incl. grad_accum)
     using CUDA Events: Data / H2D, Forward + Loss, Backward, Optimizer Step (incl. Grad-Clip),
     and Rest / Python-Overhead, plus tok/s, loss_tok/s, and Peak VRAM.
  2. `torch.profiler` Top-20 CUDA Kernels (`self_cuda_time_total`) and Top-10 CPU Ops
     (`self_cpu_time_total`) over 2 additional steps after warmup.

Usage:
    python scripts/profile_step.py --config configs/p4_1b_v2_maxspeed.yaml
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TrainExperimentConfig, load_train_config
from src.data.streaming import (
    PackedWindowStream,
    PrefetchWindowStream,
    build_doc_causal_attn_mask,
    build_packed_pretrain_labels,
    load_qwen_tokenizer,
    open_streaming_text_source,
)
from src.model.chunked_ce import resolve_chunked_ce_chunk_size
from src.model.cuda_kernels import cuda_kernels_cache_info, sm80_int8_gemm_available
from src.model.triton_kernels import supports_fp8_matmul
from src.model.dummy_model import DummyQwenHybridModel
from src.training.low_precision_optim import BF16MasterAdamW, estimate_static_bytes_per_param
from src.training.low_vram_modes import (
    FP8E4M3MasterEngine,
    PureGPULOMOOptimizer,
    TrainableCPUOffloadEngram,
    offload_engram_tables_to_cpu,
)
from src.training.trainer import (
    _build_optimizer,
    _build_scheduler,
    _check_and_clip_grads,
    _resolve_device,
)


class _SyntheticBatchStream:
    """In-memory synthetic batch generator (used ONLY when --synthetic is explicitly passed)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        batch_size: int,
        context_len: int,
        target_len: int,
        pin_memory: bool,
        seed: int,
    ) -> None:
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.context_len = context_len
        self.target_len = target_len
        self.pin_memory = pin_memory
        self._gen = torch.Generator(device="cpu").manual_seed(seed)

    def _make_cpu_tokens(self, seq_len: int) -> torch.Tensor:
        t = torch.randint(
            2, max(4, self.vocab_size), (self.batch_size, seq_len), dtype=torch.long, generator=self._gen
        )
        return t.pin_memory() if self.pin_memory else t

    def next_packed_window(self, device: torch.device) -> torch.Tensor:
        t = self._make_cpu_tokens(self.context_len + self.target_len)
        return t.to(device=device, non_blocking=self.pin_memory)

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = self._make_cpu_tokens(self.context_len)
        tgt = self._make_cpu_tokens(self.target_len)
        return (
            ctx.to(device=device, non_blocking=self.pin_memory),
            tgt.to(device=device, non_blocking=self.pin_memory),
        )


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _run_one_training_step(
    *,
    cfg: TrainExperimentConfig,
    model: nn.Module,
    raw_model: DummyQwenHybridModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    cpu_engrams: list[TrainableCPUOffloadEngram],
    stream: Any,
    device: torch.device,
    eos_id_int: int,
    record_events: bool,
    uses_cudagraphs: bool = False,
    cache_compute_dtype: torch.dtype | None = None,
) -> dict[str, float]:
    """Execute one full training step (incl. grad_accum, clipping, optimizer & scheduler).

    When `record_events=True`, returns exact per-phase timings in milliseconds.
    """
    use_amp = cfg.precision.use_autocast
    autocast_dtype = cfg.precision.torch_autocast_dtype()
    train_on_ctx = bool(cfg.data.train_on_context)
    inv_accum = 1.0 / float(cfg.training.grad_accum_steps)
    is_cuda = device.type == "cuda"

    if record_events:
        _sync_device(device)
    t_wall_start = time.perf_counter()

    if isinstance(optimizer, (PureGPULOMOOptimizer, FP8E4M3MasterEngine)):
        optimizer.begin_step()
    if not cfg.training.in_backward_step:
        optimizer.zero_grad(set_to_none=not uses_cudagraphs)
    for eng in cpu_engrams:
        eng.clear_pending_grads()

    loss_accum_t = torch.zeros((), device=device, dtype=torch.float32)
    aux_accum_t: torch.Tensor | None = None

    data_pairs: list[tuple[Any, Any]] = []
    fwd_pairs: list[tuple[Any, Any]] = []
    bwd_pairs: list[tuple[Any, Any]] = []
    data_cpu_ms = 0.0
    fwd_cpu_ms = 0.0
    bwd_cpu_ms = 0.0

    if cfg.model.bitlinear.cache_quantized_weights:
        if record_events and is_cuda:
            ev_r0 = torch.cuda.Event(enable_timing=True)
            ev_r1 = torch.cuda.Event(enable_timing=True)
            ev_r0.record()
        t_r0 = time.perf_counter()
        raw_model.refresh_quantized_weight_cache(
            compute_dtype=cache_compute_dtype,
            enable_compiled_cache=True,
        )
        if record_events and is_cuda:
            ev_r1.record()
            fwd_pairs.append((ev_r0, ev_r1))
        elif record_events:
            fwd_cpu_ms += (time.perf_counter() - t_r0) * 1e3

    for _ in range(cfg.training.grad_accum_steps):
        if uses_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()
        # 1. Data / H2D
        if record_events and is_cuda:
            ev_d0 = torch.cuda.Event(enable_timing=True)
            ev_d1 = torch.cuda.Event(enable_timing=True)
            ev_d0.record()
        t_d0 = time.perf_counter()

        if train_on_ctx:
            full_ids = stream.next_packed_window(device)
            context_ids = None
            target_ids = None
        else:
            context_ids, target_ids = stream.next_batch(device)
            full_ids = None

        if record_events and is_cuda:
            ev_d1.record()
            data_pairs.append((ev_d0, ev_d1))
        elif record_events:
            data_cpu_ms += (time.perf_counter() - t_d0) * 1e3

        # 2. Forward + Loss
        if record_events and is_cuda:
            ev_f0 = torch.cuda.Event(enable_timing=True)
            ev_f1 = torch.cuda.Event(enable_timing=True)
            ev_f0.record()
        t_f0 = time.perf_counter()

        amp_ctx = (
            torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
            if use_amp
            else nullcontext()
        )
        if train_on_ctx:
            assert full_ids is not None
            with amp_ctx:
                full_labels = build_packed_pretrain_labels(
                    full_ids,
                    eos_id_int,
                    mask_doc_boundaries=cfg.data.mask_doc_boundaries,
                )
                doc_mask = (
                    build_doc_causal_attn_mask(full_ids, eos_id_int)
                    if cfg.data.reset_attention_at_eos
                    else None
                )
                out = model(
                    input_ids=full_ids,
                    context_ids=None,
                    labels=full_labels,
                    return_logits=False,
                    attn_mask=doc_mask,
                )
        else:
            assert target_ids is not None
            with amp_ctx:
                use_ctx = (
                    context_ids
                    if (cfg.model.backend == "mla" or cfg.model.mamba_adapter.enabled)
                    else None
                )
                out = model(
                    input_ids=target_ids,
                    context_ids=use_ctx,
                    labels=target_ids,
                    return_logits=False,
                )

        raw_loss = out["loss"]
        aux_loss = out.get("aux_loss")
        total_loss = raw_loss + aux_loss if aux_loss is not None else raw_loss
        scaled_loss = total_loss * inv_accum

        if record_events and is_cuda:
            ev_f1.record()
            fwd_pairs.append((ev_f0, ev_f1))
        elif record_events:
            fwd_cpu_ms += (time.perf_counter() - t_f0) * 1e3

        # 3. Backward
        if record_events and is_cuda:
            ev_b0 = torch.cuda.Event(enable_timing=True)
            ev_b1 = torch.cuda.Event(enable_timing=True)
            ev_b0.record()
        t_b0 = time.perf_counter()

        scaled_loss.backward()

        if record_events and is_cuda:
            ev_b1.record()
            bwd_pairs.append((ev_b0, ev_b1))
        elif record_events:
            bwd_cpu_ms += (time.perf_counter() - t_b0) * 1e3

        loss_accum_t = loss_accum_t + raw_loss.detach().float() * inv_accum
        if aux_loss is not None:
            aux_term = aux_loss.detach().float() * inv_accum
            aux_accum_t = aux_term if aux_accum_t is None else aux_accum_t + aux_term

    # 4. Optimizer Step (incl. Grad-Clipping + Scheduler)
    if record_events and is_cuda:
        ev_o0 = torch.cuda.Event(enable_timing=True)
        ev_o1 = torch.cuda.Event(enable_timing=True)
        ev_o0.record()
    t_o0 = time.perf_counter()

    current_lr = float(optimizer.param_groups[0]["lr"])
    scalars_to_sync = [loss_accum_t] + ([aux_accum_t] if aux_accum_t is not None else [])

    if cfg.training.in_backward_step:
        assert isinstance(optimizer, (PureGPULOMOOptimizer, FP8E4M3MasterEngine))
        synced_scalars = (
            torch.stack([t.to(torch.float32).reshape(()) for t in scalars_to_sync]).cpu().tolist()
        )
        accum_loss = float(synced_scalars[0])
        if not math.isfinite(accum_loss):
            raise RuntimeError(f"Non-finite loss ({accum_loss}) during profiling.")
        optimizer.pop_step_gnorm_info()
        for eng in cpu_engrams:
            eng.step_sparse_cpu(
                lr=current_lr,
                betas=cfg.training.betas,
                eps=1e-8,
                weight_decay=cfg.training.weight_decay,
                max_norm=cfg.training.lomo_per_param_clip,
            )
        optimizer.step()
        scheduler.step()
    else:
        prepared_engrams = (
            [(eng, eng.prepare_pending_grad()) for eng in cpu_engrams] if cpu_engrams else []
        )
        cpu_eng_sq = sum(prep[2] for _, prep in prepared_engrams)

        if isinstance(optimizer, FP8E4M3MasterEngine):
            grad_norms = optimizer.check_and_clip_grads(
                cfg.training.grad_clip_norm,
                compute_module_breakdown=False,
                extra_scalars=scalars_to_sync,
                extra_sq_norm=cpu_eng_sq,
            )
        else:
            grad_norms = _check_and_clip_grads(
                raw_model,
                cfg.training.grad_clip_norm,
                compute_module_breakdown=False,
                extra_scalars=scalars_to_sync,
                extra_sq_norm=cpu_eng_sq,
            )
        accum_loss = float(grad_norms["extra_scalars"][0])
        if not math.isfinite(accum_loss):
            raise RuntimeError(f"Non-finite loss ({accum_loss}) during profiling.")
        optimizer.step()
        if prepared_engrams:
            clip_coef = float(grad_norms.get("clip_coef", 1.0))
            for eng, prep in prepared_engrams:
                eng.step_sparse_cpu(
                    lr=current_lr,
                    betas=cfg.training.betas,
                    eps=1e-8,
                    weight_decay=cfg.training.weight_decay,
                    grad_scale=clip_coef,
                    prepared=prep,
                )
        scheduler.step()

    if record_events and is_cuda:
        ev_o1.record()
        _sync_device(device)
        wall_ms = (time.perf_counter() - t_wall_start) * 1e3
        data_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in data_pairs)
        fwd_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in fwd_pairs)
        bwd_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in bwd_pairs)
        opt_ms = float(ev_o0.elapsed_time(ev_o1))
    elif record_events:
        opt_ms = (time.perf_counter() - t_o0) * 1e3
        wall_ms = (time.perf_counter() - t_wall_start) * 1e3
        data_ms = data_cpu_ms
        fwd_ms = fwd_cpu_ms
        bwd_ms = bwd_cpu_ms
    else:
        return {"loss": accum_loss}

    gpu_sum_ms = data_ms + fwd_ms + bwd_ms + opt_ms
    rest_ms = max(0.0, wall_ms - gpu_sum_ms)
    return {
        "loss": accum_loss,
        "wall_ms": wall_ms,
        "data_ms": data_ms,
        "fwd_ms": fwd_ms,
        "bwd_ms": bwd_ms,
        "opt_ms": opt_ms,
        "rest_ms": rest_ms,
    }


def _print_phase_table(
    step_records: list[dict[str, float]],
    *,
    tokens_per_step_total: int,
    tokens_per_step_loss: int,
    peak_vram_mb: float,
    alloc_vram_mb: float,
    is_cuda: bool,
) -> None:
    n = max(1, len(step_records))
    mean_wall = sum(r["wall_ms"] for r in step_records) / n
    mean_data = sum(r["data_ms"] for r in step_records) / n
    mean_fwd = sum(r["fwd_ms"] for r in step_records) / n
    mean_bwd = sum(r["bwd_ms"] for r in step_records) / n
    mean_opt = sum(r["opt_ms"] for r in step_records) / n
    mean_rest = sum(r["rest_ms"] for r in step_records) / n
    mean_loss = sum(r["loss"] for r in step_records) / n

    denom = max(mean_wall, 1e-9)
    rows = [
        ("Data / H2D", mean_data, 100.0 * mean_data / denom),
        ("Forward + Loss", mean_fwd, 100.0 * mean_fwd / denom),
        ("Backward", mean_bwd, 100.0 * mean_bwd / denom),
        ("Optimizer Step (inkl. Clip)", mean_opt, 100.0 * mean_opt / denom),
        ("Rest / Python-Overhead", mean_rest, 100.0 * mean_rest / denom),
    ]

    total_tps = tokens_per_step_total / (mean_wall / 1000.0)
    loss_tps = tokens_per_step_loss / (mean_wall / 1000.0)
    timing_src = "CUDA Events" if is_cuda else "CPU Wall-Clock"

    print(f"\n=== 1. Phasen-Breakdown ({n} Steps nach Warmup, gemessen via {timing_src}) ===")
    print(f"+{'-' * 31}+{'-' * 12}+{'-' * 10}+")
    print(f"| {'Phase':<29} | {'ms / Step':>10} | {'Anteil':>8} |")
    print(f"+{'-' * 31}+{'-' * 12}+{'-' * 10}+")
    for label, ms_val, pct in rows:
        print(f"| {label:<29} | {ms_val:>10.2f} | {pct:>7.1f}% |")
    print(f"+{'-' * 31}+{'-' * 12}+{'-' * 10}+")
    print(f"| {'TOTAL (Wall-Clock)':<29} | {mean_wall:>10.2f} | {'100.0%':>8} |")
    print(f"+{'-' * 31}+{'-' * 12}+{'-' * 10}+")
    print(
        f"Durchsatz: {total_tps:,.1f} tok/s (total) | {loss_tps:,.1f} loss_tok/s | "
        f"Mean Loss: {mean_loss:.4f}"
    )
    if is_cuda:
        print(f"VRAM:      {alloc_vram_mb:.1f} MiB Steady Allocated | {peak_vram_mb:.1f} MiB Peak")


def _print_profiler_tables(prof: Any, *, is_cuda: bool, profile_steps: int) -> None:
    ka = prof.key_averages()
    print(f"\n=== 2. torch.profiler ({profile_steps} Steps nach Warmup) ===")
    if is_cuda:
        print("\n--- Top-20 CUDA-Kernels (sort_by='self_cuda_time_total') ---")
        try:
            print(ka.table(sort_by="self_cuda_time_total", row_limit=20))
        except Exception:
            print(ka.table(sort_by="self_device_time_total", row_limit=20))
    else:
        print("\n--- Top-20 CUDA-Kernels (CUDA inaktiv -> uebersprungen) ---")

    print("\n--- Top-10 CPU-Ops (sort_by='self_cpu_time_total') ---")
    print(ka.table(sort_by="self_cpu_time_total", row_limit=10))


def run_profile(
    cfg: TrainExperimentConfig,
    *,
    warmup_steps: int = 5,
    measure_steps: int = 5,
    profile_steps: int = 2,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Build exact train.py pipeline (zero disk writes) and run warmup + event timing + profiler."""
    torch.manual_seed(cfg.seed)
    device, device_name = _resolve_device(cfg.training.device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    expected_master = cfg.precision.torch_master_dtype()
    cpu_engrams: list[TrainableCPUOffloadEngram] = []
    if cfg.model.engram.offload_to_cpu:
        raw_model = DummyQwenHybridModel(cfg.model)
        if expected_master != torch.float32:
            for param in raw_model.parameters():
                param.data = param.data.to(dtype=expected_master)
        cpu_engrams = offload_engram_tables_to_cpu(raw_model)
        raw_model = raw_model.to(device=device)
    else:
        raw_model = DummyQwenHybridModel(cfg.model).to(device=device)
        if expected_master != torch.float32:
            for param in raw_model.parameters():
                param.data = param.data.to(dtype=expected_master)

    ckpt_layers = raw_model.set_gradient_checkpointing(
        cfg.training.gradient_checkpointing,
        ratio=cfg.training.gradient_checkpointing_ratio,
        mode=cfg.training.gradient_checkpointing_mode,
    )
    liger_active = raw_model.set_liger_cross_entropy(cfg.training.use_liger_cross_entropy)
    raw_model.set_chunked_cross_entropy(
        cfg.training.use_chunked_cross_entropy,
        chunk_size=cfg.training.chunked_ce_chunk_size,
    )

    optimizer = _build_optimizer(raw_model, cfg, device=device)
    scheduler = _build_scheduler(optimizer, cfg)

    compile_desc = "off"
    uses_cudagraphs = False
    if cfg.training.torch_compile:
        cmode = cfg.training.compile_mode
        if cmode == "regional":
            n_blks = raw_model.enable_regional_compile(dynamic=False)
            compile_desc = f"regional(blocks={n_blks}, dynamic=False)"
            model: nn.Module = raw_model
        elif cmode == "regional_cudagraphs":
            n_blks = raw_model.enable_regional_compile(dynamic=False, mode="reduce-overhead")
            uses_cudagraphs = n_blks > 0 and is_cuda
            compile_desc = f"regional_cudagraphs(blocks={n_blks}, mode=reduce-overhead, dynamic=False)"
            model = raw_model
        elif cmode == "max_autotune_no_cudagraphs":
            n_blks = raw_model.enable_regional_compile(
                dynamic=False, mode="max-autotune-no-cudagraphs"
            )
            compile_desc = f"max_autotune_no_cudagraphs(blocks={n_blks}, dynamic=False)"
            model = raw_model
        elif cmode == "reduce_overhead":
            if cfg.model.backend == "mla":
                model = torch.compile(
                    raw_model, fullgraph=False, dynamic=False, mode="reduce-overhead"
                )  # type: ignore[assignment]
                uses_cudagraphs = is_cuda
                compile_desc = "full_model_mla(mode=reduce-overhead, dynamic=False)"
            else:
                n_blks = raw_model.enable_regional_compile(dynamic=False, mode="reduce-overhead")
                uses_cudagraphs = n_blks > 0 and is_cuda
                compile_desc = f"regional_reduce_overhead(blocks={n_blks}, dynamic=False)"
                model = raw_model
        elif cfg.model.backend == "mla":
            model = torch.compile(raw_model, fullgraph=False, dynamic=False)  # type: ignore[assignment]
            compile_desc = "full_model_mla(dynamic=False)"
        else:
            n_sub = raw_model.compile_quantized_modules(dynamic=False)
            compile_desc = f"submodules={n_sub}(dynamic=False)"
            model = raw_model
    else:
        model = raw_model

    if uses_cudagraphs and not cfg.training.in_backward_step:
        for param in raw_model.parameters():
            if param.requires_grad and param.grad is None:
                param.grad = torch.zeros_like(param)

    cache_compute_dtype = (
        cfg.precision.torch_autocast_dtype() if cfg.precision.use_autocast else expected_master
    )

    prefetch_stream: PrefetchWindowStream | None = None
    if synthetic:
        eos_id_int = 1
        stream: Any = _SyntheticBatchStream(
            vocab_size=cfg.model.vocab_size,
            batch_size=cfg.training.batch_size,
            context_len=cfg.data.context_len,
            target_len=cfg.data.target_len,
            pin_memory=is_cuda,
            seed=cfg.seed,
        )
        data_desc = "synthetic (in-memory, --synthetic)"
    else:
        tokenizer = load_qwen_tokenizer(
            cfg.data.tokenizer_name, expected_min_vocab=cfg.model.vocab_size
        )
        eos_id_int = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else -1
        records = open_streaming_text_source(cfg.data, seed=cfg.seed, skip_docs=0)
        raw_stream = PackedWindowStream(
            records=records,
            tokenizer=tokenizer,
            text_column=cfg.data.text_column,
            context_len=cfg.data.context_len,
            target_len=cfg.data.target_len,
            batch_size=cfg.training.batch_size,
            already_skipped_docs=0,
        )
        prefetch_stream = PrefetchWindowStream(
            raw_stream,
            prefetch_batches=4,
            pin_memory=is_cuda,
        )
        stream = prefetch_stream
        data_desc = f"{cfg.data.dataset_name} (streaming=True, PrefetchWindowStream)"

    param_counts = raw_model.parameter_breakdown()
    q_stats = raw_model.quantization_stats()
    static_bpp = estimate_static_bytes_per_param(
        master_dtype=cfg.precision.master_dtype,
        optimizer=cfg.training.optimizer,
        optimizer_state_dtype=cfg.precision.optimizer_state_dtype,
        optimizer_state_block_size=cfg.precision.optimizer_state_block_size,
        in_backward_step=cfg.training.in_backward_step,
    )
    opt_tag = (
        type(optimizer).__name__
        if isinstance(optimizer, (BF16MasterAdamW, PureGPULOMOOptimizer, FP8E4M3MasterEngine))
        else cfg.training.optimizer
    )
    print(
        f"[Profile] Device={device_name} | Params={param_counts['total']:,} "
        f"(Virtual={q_stats['virtual_total_params']:,}, EffBits={q_stats['effective_bits_per_param']:.4f})"
    )
    print(
        f"[Profile] Arch={cfg.model.backend} | Master={cfg.precision.master_dtype} "
        f"(SR={cfg.precision.stochastic_rounding}, state={cfg.precision.optimizer_state_dtype}, "
        f"{static_bpp:.2f} B/P) | Opt={opt_tag} | LOMO={cfg.training.in_backward_step} | "
        f"CPUEngram={cfg.model.engram.offload_to_cpu}"
    )
    if cfg.training.use_chunked_cross_entropy and cfg.training.chunked_ce_chunk_size == "auto":
        ce_tokens = cfg.training.batch_size * (
            (cfg.data.context_len + cfg.data.target_len - 1)
            if cfg.data.train_on_context
            else (cfg.data.target_len - 1)
        )
        resolved_ce_csz = resolve_chunked_ce_chunk_size(
            "auto",
            n_tokens=ce_tokens,
            vocab_size=cfg.model.vocab_size,
            device=device,
            dtype=cache_compute_dtype,
        )
        chunked_ce_csz_label = f"auto->{resolved_ce_csz}"
    else:
        chunked_ce_csz_label = str(cfg.training.chunked_ce_chunk_size)
    print(
        f"[Profile] BS={cfg.training.batch_size} x GA={cfg.training.grad_accum_steps} | "
        f"Window={cfg.data.context_len}+{cfg.data.target_len} "
        f"(train_on_ctx={cfg.data.train_on_context}) | "
        f"GradCkpt={cfg.training.gradient_checkpointing}({len(ckpt_layers)}/{cfg.model.num_layers}) | "
        f"LigerCE={liger_active} | ChunkedCE={cfg.training.use_chunked_cross_entropy}(csz={chunked_ce_csz_label}) | "
        f"SM80FusedINT8(fwd={cfg.model.bitlinear.cutlass_int8_epilogue_fwd}, "
        f"bwd_dx={cfg.model.bitlinear.cutlass_int8_backward_dx}, "
        f"ready={sm80_int8_gemm_available(device)}) | "
        f"FP8(backend={cfg.model.bitlinear.matmul_backend}, "
        f"bwd={cfg.model.bitlinear.fp8_backward}, "
        f"grad={cfg.model.bitlinear.fp8_grad_dtype}, "
        f"fast_accum={cfg.model.bitlinear.fp8_fast_accum}, "
        f"hw_ready={supports_fp8_matmul(device)}) | "
        f"Compile={compile_desc}"
    )
    if is_cuda:
        cinfo = cuda_kernels_cache_info()
        if cinfo.get("lib_path"):
            print(
                f"[Profile] CudaCache: arch={cinfo.get('arch_tag')} | hit={cinfo.get('cache_hit')} | "
                f"load_ms={cinfo.get('load_time_ms')} | dir={cinfo.get('cache_dir')}"
            )
    print(
        f"[Profile] Data={data_desc} | Warmup={warmup_steps} | Measure={measure_steps} | "
        f"Profiler={profile_steps} | DiskWrites=NONE"
    )

    tokens_per_step_total = (
        cfg.training.batch_size
        * (cfg.data.context_len + cfg.data.target_len)
        * cfg.training.grad_accum_steps
    )
    tokens_per_step_loss = (
        cfg.training.batch_size
        * (
            (cfg.data.context_len + cfg.data.target_len - 1)
            if cfg.data.train_on_context
            else (cfg.data.target_len - 1)
        )
        * cfg.training.grad_accum_steps
    )

    step_records: list[dict[str, float]] = []
    peak_vram_mb = 0.0
    alloc_vram_mb = 0.0

    model.train()
    try:
        # Phase 0: Warmup (includes torch.compile compilation & allocator warmup)
        print(f"\n[Warmup] Running {warmup_steps} warmup steps...", flush=True)
        t_w0 = time.perf_counter()
        for w_idx in range(1, warmup_steps + 1):
            w_out = _run_one_training_step(
                cfg=cfg,
                model=model,
                raw_model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                cpu_engrams=cpu_engrams,
                stream=stream,
                device=device,
                eos_id_int=eos_id_int,
                record_events=False,
                uses_cudagraphs=uses_cudagraphs,
                cache_compute_dtype=cache_compute_dtype,
            )
            if w_idx == 1 or w_idx == warmup_steps:
                _sync_device(device)
                print(
                    f"  warmup {w_idx}/{warmup_steps}: loss={w_out['loss']:.4f} "
                    f"(elapsed={time.perf_counter() - t_w0:.1f}s)",
                    flush=True,
                )

        # Phase 1: Clean CUDA-Event phase timing (zero profiler overhead)
        _sync_device(device)
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        print(f"[Measure] Timing {measure_steps} steps via CUDA Events...", flush=True)
        for m_idx in range(1, measure_steps + 1):
            rec = _run_one_training_step(
                cfg=cfg,
                model=model,
                raw_model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                cpu_engrams=cpu_engrams,
                stream=stream,
                device=device,
                eos_id_int=eos_id_int,
                record_events=True,
                uses_cudagraphs=uses_cudagraphs,
                cache_compute_dtype=cache_compute_dtype,
            )
            step_records.append(rec)
            print(
                f"  step {m_idx}/{measure_steps}: wall={rec['wall_ms']:.1f}ms | "
                f"data={rec['data_ms']:.1f} | fwd={rec['fwd_ms']:.1f} | "
                f"bwd={rec['bwd_ms']:.1f} | opt={rec['opt_ms']:.1f} | "
                f"rest={rec['rest_ms']:.1f} | loss={rec['loss']:.4f}",
                flush=True,
            )

        if is_cuda:
            _sync_device(device)
            alloc_vram_mb = torch.cuda.memory_allocated(device) / (1024.0**2)
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)

        _print_phase_table(
            step_records,
            tokens_per_step_total=tokens_per_step_total,
            tokens_per_step_loss=tokens_per_step_loss,
            peak_vram_mb=peak_vram_mb,
            alloc_vram_mb=alloc_vram_mb,
            is_cuda=is_cuda,
        )

        # Phase 2: torch.profiler (Top-20 CUDA Kernels + Top-10 CPU Ops)
        if profile_steps > 0:
            activities = [ProfilerActivity.CPU]
            if is_cuda:
                activities.append(ProfilerActivity.CUDA)
            _sync_device(device)
            with profile(
                activities=activities,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            ) as prof:
                for _ in range(profile_steps):
                    _run_one_training_step(
                        cfg=cfg,
                        model=model,
                        raw_model=raw_model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        cpu_engrams=cpu_engrams,
                        stream=stream,
                        device=device,
                        eos_id_int=eos_id_int,
                        record_events=False,
                        uses_cudagraphs=uses_cudagraphs,
                        cache_compute_dtype=cache_compute_dtype,
                    )
                _sync_device(device)

            _print_profiler_tables(prof, is_cuda=is_cuda, profile_steps=profile_steps)
    finally:
        if isinstance(optimizer, (PureGPULOMOOptimizer, FP8E4M3MasterEngine)):
            optimizer.remove_hooks()
        if prefetch_stream is not None:
            prefetch_stream.close()

    return {
        "steps": step_records,
        "peak_vram_mb": peak_vram_mb,
        "alloc_vram_mb": alloc_vram_mb,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Profile exact train.py step breakdown (CUDA Events + torch.profiler, zero disk writes)."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML training config (same schema as scripts/train.py).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=5,
        help="Number of warmup steps before measurement (default: 5).",
    )
    parser.add_argument(
        "--measure-steps",
        type=int,
        default=5,
        help="Number of timed steps for CUDA-Event phase breakdown (default: 5).",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=2,
        help="Number of steps captured by torch.profiler after measurement (default: 2).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use in-memory synthetic batches instead of streaming HF data (for offline smoke checks).",
    )
    args = parser.parse_args()

    if args.warmup_steps < 0 or args.measure_steps < 1 or args.profile_steps < 0:
        raise ValueError("--warmup-steps >= 0, --measure-steps >= 1, --profile-steps >= 0 required.")

    cfg = load_train_config(args.config)
    run_profile(
        cfg,
        warmup_steps=args.warmup_steps,
        measure_steps=args.measure_steps,
        profile_steps=args.profile_steps,
        synthetic=args.synthetic,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
