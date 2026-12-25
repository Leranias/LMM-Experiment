"""Feasibility probe runner for 4B-8B+ Ultra-Low-VRAM training on a single 12 GB GPU + 32 GB RAM.

Uses streaming zero-FP32-spike initialization (`build_offloaded_2bit_model_streaming`) combined with:
- Experiment 1: 2-Bit packed linear weights on GPU (0.25 B/param) + BF16 master & INT4 states in CPU RAM
- Experiment 2: In-Backward LOMO layerwise update (0 persistent gradient VRAM & 0 gradient RAM at GA=1)
- Sparse CPU-offloaded Engram tables (0 MiB GPU VRAM for 383M+ Engram parameters)
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_train_config
from src.data.streaming import (
    PackedWindowStream,
    build_packed_pretrain_labels,
    load_qwen_tokenizer,
    open_streaming_text_source,
)
from src.training.ultra_low_vram import build_offloaded_2bit_model_streaming


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_rss_gb() -> tuple[float, float]:
    if sys.platform != "win32":
        return 0.0, 0.0
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    h = k32.GetCurrentProcess()
    if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024.0**3), pmc.PeakWorkingSetSize / (1024.0**3)
    return 0.0, 0.0


def _cosine_lr(step: int, max_steps: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if step <= warmup:
        return lr_max * (step / max(1, warmup))
    prog = (step - warmup) / max(1, max_steps - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def run_probe(
    config_path: str | Path,
    *,
    steps_override: int | None = None,
    records_jsonl: str | Path | None = None,
    in_backward_step: bool = True,
    per_layer_clip: float = 0.35,
    save_json: str | Path | None = None,
) -> dict[str, Any]:
    cfg = load_train_config(config_path)
    steps = steps_override if steps_override is not None else cfg.training.max_steps

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_init = time.perf_counter()
    model, engine = build_offloaded_2bit_model_streaming(
        cfg.model,
        device=device,
        lr=cfg.training.learning_rate,
        betas=cfg.training.betas,
        weight_decay=cfg.training.weight_decay,
        block_size=cfg.precision.optimizer_state_block_size,
        grad_clip_norm=cfg.training.grad_clip_norm,
        per_layer_clip=per_layer_clip,
        grad_accum_steps=cfg.training.grad_accum_steps,
        pin_master=False,
        offload_grads_to_cpu=True,
        in_backward_step=in_backward_step,
        offload_engram_to_cpu=True,
        sr_seed=cfg.seed,
    )
    model.set_gradient_checkpointing(
        cfg.training.gradient_checkpointing,
        ratio=cfg.training.gradient_checkpointing_ratio,
        mode=cfg.training.gradient_checkpointing_mode,
    )
    model.set_chunked_cross_entropy(
        cfg.training.use_chunked_cross_entropy,
        chunk_size=cfg.training.chunked_ce_chunk_size,
    )
    init_sec = time.perf_counter() - t_init

    mem = engine.memory_summary_mb()
    # Compute virtual parameter count via linear slots + remaining params
    virt_lin = sum(
        (m.virtual_weight_count for m in model.modules() if hasattr(m, "virtual_weight_count"))
    )
    non_lin = int(mem["total_params_m"] * 1e6 - mem["linear_params_m"] * 1e6)
    virt_total_b = (virt_lin + non_lin) / 1e9
    rss_now, rss_peak = _get_rss_gb()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        init_vram_mb = torch.cuda.memory_allocated(device) / (1024**2)
    else:
        init_vram_mb = 0.0

    print(
        f"[Probe Init] {config_path} | Real={mem['total_params_m']/1e3:.2f}B "
        f"(Lin={mem['linear_params_m']/1e3:.2f}B, EngCPU={mem['engram_cpu_params_m']:.0f}M) | "
        f"Virtual={virt_total_b:.2f}B | Init={init_sec:.1f}s\n"
        f"             GPU Static={init_vram_mb:.0f} MiB ({mem['gpu_static_bytes_per_param']:.3f} B/param, "
        f"2-bit packed={mem['gpu_packed_2bit_mb']:.0f} MiB) | "
        f"CPU Offload={mem['cpu_total_mb']/1024:.2f} GiB | RSS={rss_now:.2f} GiB",
        flush=True,
    )

    tok = load_qwen_tokenizer(cfg.data.tokenizer_name, expected_min_vocab=cfg.model.vocab_size)
    if records_jsonl is not None:
        recs = [
            json.loads(line)
            for line in Path(records_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ] * 20
    else:
        recs = open_streaming_text_source(cfg.data, seed=cfg.seed)

    stream = PackedWindowStream(
        recs,
        tok,
        cfg.data.text_column,
        cfg.data.context_len,
        cfg.data.target_len,
        cfg.training.batch_size,
    )
    eos = tok.eos_token_id
    losses: list[float] = []
    step_ms_list: list[float] = []
    loss_tps_list: list[float] = []
    pcie_ms_list: list[float] = []

    model.train()
    for step in range(1, steps + 1):
        lr = _cosine_lr(
            step, steps, cfg.training.warmup_steps, cfg.training.learning_rate, cfg.training.min_learning_rate
        )
        engine.set_lr(lr)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        engine.begin_step()
        acc_loss = 0.0
        sup_toks = 0
        for mb in range(cfg.training.grad_accum_steps):
            engine.is_last_microbatch = (mb == cfg.training.grad_accum_steps - 1)
            full_ids = stream.next_packed_window(device)
            lbl = build_packed_pretrain_labels(
                full_ids, eos, mask_doc_boundaries=cfg.data.mask_doc_boundaries
            )
            sup_toks += int((lbl[:, 1:] != -100).sum().item())
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(input_ids=full_ids, labels=lbl, return_logits=False)["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            (loss / cfg.training.grad_accum_steps).backward()
            acc_loss += float(loss.detach().item()) / cfg.training.grad_accum_steps

        engine.finish_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            cur_vram = torch.cuda.memory_allocated(device) / (1024**2)
            peak_vram = torch.cuda.max_memory_allocated(device) / (1024**2)
        else:
            cur_vram = peak_vram = 0.0

        dt = time.perf_counter() - t0
        rss_now, rss_peak = _get_rss_gb()
        losses.append(acc_loss)
        if step >= 2 or steps == 1:
            step_ms_list.append(dt * 1e3)
            loss_tps_list.append(sup_toks / dt)
            pcie_ms_list.append(engine.last_step_pcie_ms)

        print(
            f"[Step {step:2d}/{steps}] loss={acc_loss:.4f} | step={dt:.2f}s "
            f"(PCIe={engine.last_step_pcie_ms/1e3:.2f}s, opt={engine.last_step_opt_kernel_ms/1e3:.2f}s, "
            f"repack={engine.last_step_repack_ms/1e3:.2f}s) | loss_tok/s={sup_toks/dt:,.1f} | "
            f"VRAM={cur_vram:.0f}/{peak_vram:.0f} MiB | RAM={rss_now:.2f}/{rss_peak:.2f} GiB",
            flush=True,
        )

    out = {
        "config": str(config_path),
        "real_params_b": round(mem["total_params_m"] / 1e3, 3),
        "virtual_params_b": round(virt_total_b, 3),
        "linear_params_b": round(mem["linear_params_m"] / 1e3, 3),
        "engram_cpu_params_m": round(mem["engram_cpu_params_m"], 1),
        "gpu_packed_2bit_mb": round(mem["gpu_packed_2bit_mb"], 1),
        "gpu_static_bpp": round(mem["gpu_static_bytes_per_param"], 3),
        "init_vram_mb": round(init_vram_mb, 1),
        "peak_vram_mb": round(peak_vram, 1),
        "cpu_offload_gb": round(mem["cpu_total_mb"] / 1024.0, 2),
        "rss_peak_gb": round(rss_peak, 2),
        "steps": steps,
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "mean_step_sec": round(sum(step_ms_list) / len(step_ms_list) / 1e3, 2),
        "mean_pcie_sec": round(sum(pcie_ms_list) / len(pcie_ms_list) / 1e3, 2),
        "mean_loss_tok_s": round(sum(loss_tps_list) / len(loss_tps_list), 1),
    }
    if save_json is not None:
        Path(save_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    del model, engine
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Ultra-Low-VRAM 4B-8B+ feasibility probe.")
    parser.add_argument("--config", type=str, default="configs/exp_8b_virtual_12gb.yaml")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--records-jsonl", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()
    run_probe(
        args.config,
        steps_override=args.steps,
        records_jsonl=args.records_jsonl,
        save_json=args.save_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
