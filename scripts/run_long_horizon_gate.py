"""Long-Horizon Stability & Loss-Floor Gate (Option A: 2,500 Steps, Full Cosine-Decay).

Runs a 100% apples-to-apples 3-way comparison on our 40M MLA + 0.64-Bit + Engram proxy model
using a single streamed, non-repeating real FineWeb-Edu corpus (5.12M train tokens + 51.2K
held-out validation tokens, identical batch order, Seed 42, Cosine LR 8e-4 -> 3e-5):

  1. Gate_A_BF16_SR_INT4       (5.03 B/Param linear+grad+opt | Control)
  2. Gate_B_FP8_E4M3_SR_INT4   (2.03 B/Param linear static   | Pure-GPU FP8 E4M3 + IEEE-754 SR)
  3. Gate_C_INT8_Block_SR_INT4 (2.05 B/Param linear static   | Pure-GPU Block-INT8 + Exact SR)

Logs exhaustive per-step & per-layer telemetry into chronological timestamped directories:
  - `<run_id>_metrics.csv` & `<run_id>_metrics.jsonl` (35 columns every single step)
  - `<run_id>_eval.jsonl` (held-out validation loss & ppl every 250 steps)
  - `<run_id>_layer_diagnostics.jsonl` (per-layer flip_rate, gnorm, absmean, sparsity every 250 steps)
  - `<run_id>_summary.json` (phase buckets, gnorm percentiles, flip curves, greedy + T=0.8 samples)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import parse_train_config
from src.data.streaming import (
    PackedWindowStream,
    build_packed_pretrain_labels,
    load_qwen_tokenizer,
    open_streaming_text_source,
)
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.sub1bit import LowRankBitLinear
from src.model.triton_kernels import fused_quant_ternary_int8
from src.training.low_precision_optim import BF16MasterAdamW
from src.training.metrics import build_timestamped_run_id, get_git_commit_hash
from src.training.ultra_low_vram import (
    Master1ByteMode,
    PureGPU1ByteMasterEngine,
    PureGPU1ByteWeightSlot,
)

STEP_CSV_FIELDS = [
    "step",
    "phase",
    "loss",
    "ppl",
    "ema_loss_20",
    "min_loss_so_far",
    "lr",
    "step_time_sec",
    "fwd_bwd_ms",
    "opt_ms",
    "tokens_per_sec",
    "loss_tokens_per_sec",
    "total_tokens_seen",
    "total_loss_tokens_seen",
    "grad_norm_total",
    "grad_norm_linear",
    "grad_norm_edge",
    "grad_norm_inner",
    "grad_norm_embed",
    "grad_norm_engram",
    "grad_norm_other",
    "grad_norm_max_layer",
    "grad_clipped",
    "grad_clip_ratio",
    "flip_rate_total_pct",
    "flip_rate_edge_pct",
    "flip_rate_inner_pct",
    "ternary_frac_zero",
    "ternary_frac_pos",
    "ternary_frac_neg",
    "weight_absmean_mean",
    "weight_absmean_min",
    "weight_absmean_max",
    "weight_max_abs",
    "block_scale_mean",
    "vram_allocated_mb",
    "vram_peak_mb",
    "gpu_temp_c",
    "gpu_power_w",
]


def _query_gpu_telemetry() -> tuple[float, float]:
    """Read live GPU temperature (C) and power draw (W) via nvidia-smi (fast, non-fatal)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        first = out.splitlines()[0].split(",")
        return float(first[0].strip()), float(first[1].strip())
    except Exception:
        return 0.0, 0.0


def _cosine_lr(step: int, max_steps: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if step <= warmup:
        return lr_max * (step / max(1, warmup))
    prog = (step - warmup) / max(1, max_steps - warmup)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _phase_label(step: int, max_steps: int, warmup: int) -> str:
    if step <= warmup:
        return "warmup"
    frac = step / max(1, max_steps)
    if frac <= 0.35:
        return "high_lr"
    if frac <= 0.70:
        return "mid_decay"
    return "late_decay"


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _make_40m_gate_cfg(steps: int, lr_max: float, lr_min: float, warmup: int) -> Any:
    raw = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml").read_text(encoding="utf-8")
    )
    raw["precision"]["optimizer_state_dtype"] = "int4"
    raw["precision"]["optimizer_state_block_size"] = 256
    raw["precision"]["optimizer_state_stochastic_rounding"] = True
    raw["model"]["bitlinear"]["rank_align"] = 16
    raw["model"]["bitlinear"]["skip_redundant_double_norm"] = True
    raw["model"]["bitlinear"]["selective_int8_mm"] = True
    raw["model"]["bitlinear"]["fast_ternary_autograd"] = True
    raw["model"]["bitlinear"]["cache_quantized_weights"] = True
    raw["model"]["bitlinear"]["matmul_backend"] = "auto"
    raw["data"]["train_on_context"] = True
    raw["data"]["mask_doc_boundaries"] = True
    raw["data"]["reset_attention_at_eos"] = False
    raw["training"]["use_chunked_cross_entropy"] = True
    raw["training"]["chunked_ce_chunk_size"] = 512
    raw["training"]["torch_compile"] = False
    raw["training"]["gradient_checkpointing"] = False
    raw["training"]["learning_rate"] = lr_max
    raw["training"]["min_learning_rate"] = lr_min
    raw["training"]["max_steps"] = steps
    raw["training"]["warmup_steps"] = warmup
    raw["training"]["batch_size"] = 8
    raw["training"]["grad_accum_steps"] = 1
    return parse_train_config(raw)


def _stream_exact_windows(
    cfg: Any,
    tok: Any,
    *,
    num_train_steps: int,
    num_val_batches: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stream non-repeating real FineWeb-Edu once into compact int32 train/val window tensors in RAM.

    Guarantees 100.000% bit-identical token batches across all 3 runs with zero HF network jitter
    during timing and zero local dataset download clutter (`streaming=True`).
    """
    t0 = time.perf_counter()
    records = open_streaming_text_source(cfg.data, seed=cfg.seed, skip_docs=0)
    stream = PackedWindowStream(
        records=records,
        tokenizer=tok,
        text_column=cfg.data.text_column,
        context_len=cfg.data.context_len,
        target_len=cfg.data.target_len,
        batch_size=cfg.training.batch_size,
    )
    bsz = cfg.training.batch_size
    seq_len = cfg.data.context_len + cfg.data.target_len

    # Stream held-out validation windows FIRST (never seen in train!)
    val_buf = torch.empty((num_val_batches, bsz, seq_len), dtype=torch.int32)
    for i in range(num_val_batches):
        val_buf[i] = stream.next_packed_window(torch.device("cpu")).to(torch.int32)

    train_buf = torch.empty((num_train_steps, bsz, seq_len), dtype=torch.int32)
    for i in range(num_train_steps):
        train_buf[i] = stream.next_packed_window(torch.device("cpu")).to(torch.int32)
        if (i + 1) % 500 == 0 or (i + 1) == num_train_steps:
            print(
                f"[Stream] Prepared {i+1}/{num_train_steps} train batches "
                f"({(i+1)*bsz*seq_len/1e6:.2f}M tokens, {stream.docs_consumed:,} docs) "
                f"in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
    return train_buf, val_buf


@torch.no_grad()
def _evaluate_val(
    model: torch.nn.Module,
    val_buf: torch.Tensor,
    eos_id: int,
    device: torch.device,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n = val_buf.shape[0]
    for i in range(n):
        full_ids = val_buf[i].to(device=device, dtype=torch.long)
        lbl = build_packed_pretrain_labels(full_ids, eos_id, mask_doc_boundaries=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=full_ids, labels=lbl, return_logits=False)["loss"]
        total_loss += float(loss.item())
    if was_training:
        model.train()
    mean_loss = total_loss / max(1, n)
    return mean_loss, math.exp(min(mean_loss, 20.0))


@torch.no_grad()
def _generate_samples(
    model: DummyQwenHybridModel,
    tok: Any,
    device: torch.device,
    prompt: str = "The history of science shows that",
    max_new_tokens: int = 60,
    seed: int = 42,
) -> dict[str, str]:
    was_training = model.training
    model.eval()
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    greedy_ids = model.generate(
        prompt_ids=p_tensor,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_k=0,
        eos_token_id=tok.eos_token_id,
        autocast_dtype=torch.bfloat16,
    )[0].tolist()
    sampled_ids = model.generate(
        prompt_ids=p_tensor,
        max_new_tokens=max_new_tokens,
        temperature=0.8,
        top_k=40,
        eos_token_id=tok.eos_token_id,
        autocast_dtype=torch.bfloat16,
        seed=seed,
    )[0].tolist()
    if was_training:
        model.train()
    return {
        "prompt": prompt,
        "greedy": tok.decode(greedy_ids, skip_special_tokens=True),
        "sampled_T0.8": tok.decode(sampled_ids, skip_special_tokens=True),
    }


def _classify_non_linear(name: str) -> str:
    if "embed_tokens" in name or "lm_head" in name or "embed_in_proj" in name or "embed_out_proj" in name:
        return "embed"
    if "engram" in name:
        return "engram"
    return "other"


def _is_edge_layer(name: str, num_layers: int) -> bool:
    return (
        "layers.0." in name
        or f"layers.{num_layers - 1}." in name
        or "blocks.0." in name
        or f"blocks.{num_layers - 1}." in name
    )


def run_single_gate(
    *,
    run_label: str,
    prec_tag: str,
    mode: str,  # "bf16_sr_int4" | "fp8_e4m3_sr" | "int8_block_sr"
    cfg: Any,
    tok: Any,
    train_buf: torch.Tensor,
    val_buf: torch.Tensor,
    output_root: Path,
    eval_every: int = 250,
    layer_diag_every: int = 250,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    num_layers = cfg.model.num_layers
    steps = cfg.training.max_steps
    eos = tok.eos_token_id

    run_id = build_timestamped_run_id(run_label, device_name, prec_tag)
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / f"{run_id}_metrics.csv"
    jsonl_path = run_dir / f"{run_id}_metrics.jsonl"
    eval_path = run_dir / f"{run_id}_eval.jsonl"
    layer_diag_path = run_dir / f"{run_id}_layer_diagnostics.jsonl"
    summary_path = run_dir / f"{run_id}_summary.json"

    model = DummyQwenHybridModel(cfg.model).to(device)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    if cfg.model.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    model.set_chunked_cross_entropy(True, chunk_size=512)
    param_counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()

    is_bf16 = (mode == "bf16_sr_int4")
    bf16_opt: BF16MasterAdamW | None = None
    engine_1b: PureGPU1ByteMasterEngine | None = None
    bf16_linear_entries: list[dict[str, Any]] = []

    if is_bf16:
        bf16_opt = BF16MasterAdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            stochastic_rounding=True,
            state_dtype="int4",
            state_block_size=256,
            state_stochastic_rounding=True,
            sr_seed=cfg.seed,
        )
        for mod_name, mod in model.named_modules():
            if isinstance(mod, BitLinear):
                q, sw = fused_quant_ternary_int8(mod.weight, eps=mod.eps, is_binary=(mod.mode == "1bit"), use_triton=False)
                bf16_linear_entries.append(
                    {
                        "name": f"{mod_name}.weight",
                        "param": mod.weight,
                        "is_binary": (mod.mode == "1bit"),
                        "eps": mod.eps,
                        "is_edge": _is_edge_layer(mod_name, num_layers),
                        "prev_q": q.clone(),
                    }
                )
            elif isinstance(mod, LowRankBitLinear):
                qa, _ = fused_quant_ternary_int8(mod.weight_a, eps=mod.eps, is_binary=False, use_triton=False)
                qb, _ = fused_quant_ternary_int8(mod.weight_b, eps=mod.eps, is_binary=False, use_triton=False)
                bf16_linear_entries.append(
                    {
                        "name": f"{mod_name}.weight_a",
                        "param": mod.weight_a,
                        "is_binary": False,
                        "eps": mod.eps,
                        "is_edge": _is_edge_layer(mod_name, num_layers),
                        "prev_q": qa.clone(),
                    }
                )
                bf16_linear_entries.append(
                    {
                        "name": f"{mod_name}.weight_b",
                        "param": mod.weight_b,
                        "is_binary": False,
                        "eps": mod.eps,
                        "is_edge": _is_edge_layer(mod_name, num_layers),
                        "prev_q": qb.clone(),
                    }
                )
        linear_static_bpp = 3.031
    else:
        engine_1b = PureGPU1ByteMasterEngine(
            model,
            mode=mode,  # type: ignore[arg-type]
            device=device,
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            block_size=256,
            grad_clip_norm=cfg.training.grad_clip_norm,
            sr_seed=cfg.seed,
        )
        for s in engine_1b.slots:
            q0, _ = s.get_ternary_w_and_scale()
            s.prev_w_i8 = q0.clone()
        linear_static_bpp = round(engine_1b.static_bytes_per_linear_param(), 3)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Step 0 held-out validation baseline
    val_records: list[dict[str, Any]] = []
    v0_loss, v0_ppl = _evaluate_val(model, val_buf, eos, device)
    val_records.append({"step": 0, "val_loss": round(v0_loss, 6), "val_ppl": round(v0_ppl, 4)})
    eval_path.write_text(json.dumps(val_records[0]) + "\n", encoding="utf-8")

    csv_f = csv_path.open("w", encoding="utf-8", newline="")
    csv_writer = csv.DictWriter(csv_f, fieldnames=STEP_CSV_FIELDS)
    csv_writer.writeheader()
    jsonl_f = jsonl_path.open("w", encoding="utf-8")
    layer_f = layer_diag_path.open("w", encoding="utf-8")

    print(
        f"\n================ [{run_id}] ================\n"
        f"Mode={mode} | LinearStatic={linear_static_bpp:.3f} B/P | Params={param_counts['total']/1e6:.2f}M "
        f"(EffBits={q_stats['effective_bits_per_param']:.4f}) | Step0 ValLoss={v0_loss:.4f} (PPL={v0_ppl:.1f})",
        flush=True,
    )

    losses: list[float] = []
    gnorms: list[float] = []
    flips_all: list[float] = []
    flips_edge: list[float] = []
    flips_inner: list[float] = []
    loss_tps_list: list[float] = []
    clipped_count = 0
    ema_loss: float | None = None
    min_loss = float("inf")
    total_tokens_seen = 0
    total_loss_tokens_seen = 0
    gpu_temp, gpu_power = _query_gpu_telemetry()

    named_param_ids = {n: id(p) for n, p in model.named_parameters()}
    linear_param_ids = {id(e["param"]): e for e in bf16_linear_entries}

    model.train()
    t_run_start = time.perf_counter()

    try:
        for step in range(1, steps + 1):
            lr = _cosine_lr(
                step, steps, cfg.training.warmup_steps, cfg.training.learning_rate, cfg.training.min_learning_rate
            )
            if is_bf16:
                assert bf16_opt is not None
                for pg in bf16_opt.param_groups:
                    pg["lr"] = lr
                bf16_opt.zero_grad(set_to_none=True)
            else:
                assert engine_1b is not None
                engine_1b.set_lr(lr)
                engine_1b.begin_step()

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            full_ids = train_buf[step - 1].to(device=device, dtype=torch.long)
            lbl = build_packed_pretrain_labels(full_ids, eos, mask_doc_boundaries=True)
            step_tokens = int(full_ids.numel())
            step_loss_tokens = int((lbl[:, 1:] != -100).sum().item())

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=full_ids, labels=lbl, return_logits=False)["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step} in {run_id}: {loss.item()}")
            loss.backward()
            loss_val = float(loss.detach().item())

            torch.cuda.synchronize()
            t_bwd = time.perf_counter()

            # Compute detailed gradient norms & clip cleanly BEFORE optimizer step
            sq_edge = sq_inner = sq_embed = sq_engram = sq_other = 0.0
            max_layer_gn = 0.0
            layer_gn_map: dict[str, float] = {}

            if is_bf16:
                assert bf16_opt is not None
                named_grads = [
                    (n, p.grad) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
                ]
                g_tensors = [g for _, g in named_grads]
                per_norms = [float(x) for x in torch.stack(torch._foreach_norm(g_tensors, 2.0, dtype=torch.float32)).cpu().tolist()]
                for (pname, _), nval in zip(named_grads, per_norms):
                    if not math.isfinite(nval):
                        raise RuntimeError(f"Non-finite gradient in {pname} at step {step}")
                    max_layer_gn = max(max_layer_gn, nval)
                    layer_gn_map[pname] = nval
                    if named_param_ids[pname] in linear_param_ids:
                        if _is_edge_layer(pname, num_layers):
                            sq_edge += nval * nval
                        else:
                            sq_inner += nval * nval
                    else:
                        cat = _classify_non_linear(pname)
                        if cat == "embed":
                            sq_embed += nval * nval
                        elif cat == "engram":
                            sq_engram += nval * nval
                        else:
                            sq_other += nval * nval
                total_gn = math.sqrt(sq_edge + sq_inner + sq_embed + sq_engram + sq_other)
                clip_ratio = (
                    cfg.training.grad_clip_norm / (total_gn + 1e-6)
                    if total_gn > cfg.training.grad_clip_norm
                    else 1.0
                )
                if clip_ratio < 1.0:
                    torch._foreach_mul_(g_tensors, clip_ratio)
                bf16_opt.step()
            else:
                assert engine_1b is not None
                # Collect non-linear GPU parameter grads + 1-byte linear slot grads
                nl_named = [
                    (n, p.grad) for n, p in model.named_parameters() if p.requires_grad and p.grad is not None
                ]
                slot_named = [(s.name, s.grad_gpu) for s in engine_1b.slots if s.grad_gpu is not None]
                all_g = [g for _, g in nl_named] + [g for _, g in slot_named]
                per_norms = [float(x) for x in torch.stack(torch._foreach_norm(all_g, 2.0, dtype=torch.float32)).cpu().tolist()]
                for (pname, _), nval in zip(nl_named, per_norms[: len(nl_named)]):
                    if not math.isfinite(nval):
                        raise RuntimeError(f"Non-finite gradient in {pname} at step {step}")
                    max_layer_gn = max(max_layer_gn, nval)
                    layer_gn_map[pname] = nval
                    cat = _classify_non_linear(pname)
                    if cat == "embed":
                        sq_embed += nval * nval
                    elif cat == "engram":
                        sq_engram += nval * nval
                    else:
                        sq_other += nval * nval
                for (sname, _), nval in zip(slot_named, per_norms[len(nl_named) :]):
                    if not math.isfinite(nval):
                        raise RuntimeError(f"Non-finite gradient in {sname} at step {step}")
                    max_layer_gn = max(max_layer_gn, nval)
                    layer_gn_map[sname] = nval
                    if _is_edge_layer(sname, num_layers):
                        sq_edge += nval * nval
                    else:
                        sq_inner += nval * nval
                total_gn = math.sqrt(sq_edge + sq_inner + sq_embed + sq_engram + sq_other)
                clip_ratio = (
                    cfg.training.grad_clip_norm / (total_gn + 1e-6)
                    if total_gn > cfg.training.grad_clip_norm
                    else 1.0
                )
                # finish_step performs exact global clip + 1-pass CUDA update!
                _, _ = engine_1b.finish_step(track_flips=False)

            torch.cuda.synchronize()
            t_end = time.perf_counter()

            # Compute EXACT weight dynamics & ternary flip rates (outside core timed step!)
            f_edge = n_edge = f_inner = n_inner = 0
            c_zero = c_pos = c_neg = 0
            absmeans: list[float] = []
            max_abs_w = 0.0
            block_scales: list[float] = []
            dump_layers = (step == 1 or step % layer_diag_every == 0 or step == steps)
            layer_snap: list[dict[str, Any]] = []

            with torch.no_grad():
                if is_bf16:
                    for e in bf16_linear_entries:
                        w = e["param"]
                        q, sw = fused_quant_ternary_int8(w, eps=e["eps"], is_binary=e["is_binary"], use_triton=False)
                        fl = int((q != e["prev_q"]).sum().item())
                        n_el = w.numel()
                        if e["is_edge"]:
                            f_edge += fl
                            n_edge += n_el
                        else:
                            f_inner += fl
                            n_inner += n_el
                        z = int((q == 0).sum().item())
                        pos = int((q > 0).sum().item())
                        c_zero += z
                        c_pos += pos
                        c_neg += (n_el - z - pos)
                        sw_f = float(sw.item())
                        absmeans.append(sw_f)
                        if dump_layers:
                            ma = float(w.abs().amax().item())
                            max_abs_w = max(max_abs_w, ma)
                            layer_snap.append(
                                {
                                    "name": e["name"],
                                    "is_edge": e["is_edge"],
                                    "flip_pct": round(100.0 * fl / max(1, n_el), 5),
                                    "absmean": round(sw_f, 6),
                                    "max_abs": round(ma, 5),
                                    "frac_zero": round(z / max(1, n_el), 4),
                                    "gnorm": round(layer_gn_map.get(e["name"], 0.0), 5),
                                }
                            )
                        e["prev_q"] = q.clone()
                    if not dump_layers:
                        max_abs_w = max(float(e["param"].abs().amax().item()) for e in bf16_linear_entries[::8])
                else:
                    assert engine_1b is not None
                    for s in engine_1b.slots:
                        q, sw = s.get_ternary_w_and_scale()
                        assert s.prev_w_i8 is not None
                        fl = int((q != s.prev_w_i8).sum().item())
                        n_el = s.n_elems
                        is_edge = _is_edge_layer(s.name, num_layers)
                        if is_edge:
                            f_edge += fl
                            n_edge += n_el
                        else:
                            f_inner += fl
                            n_inner += n_el
                        z = int((q == 0).sum().item())
                        pos = int((q > 0).sum().item())
                        c_zero += z
                        c_pos += pos
                        c_neg += (n_el - z - pos)
                        sw_f = float(sw.item())
                        absmeans.append(sw_f)
                        if s.w_block_scale is not None:
                            bs_mean = float(s.w_block_scale.mean().item())
                            block_scales.append(bs_mean)
                            ma = float(s.w_block_scale.amax().item()) * 127.0
                        else:
                            # FP8 max abs via raw byte dequant peak
                            ma = float(s.w_storage.view(torch.float8_e4m3fn).float().abs().amax().item()) * s.w_scale
                        max_abs_w = max(max_abs_w, ma)
                        if dump_layers:
                            layer_snap.append(
                                {
                                    "name": s.name,
                                    "is_edge": is_edge,
                                    "flip_pct": round(100.0 * fl / max(1, n_el), 5),
                                    "absmean": round(sw_f, 6),
                                    "max_abs": round(ma, 5),
                                    "frac_zero": round(z / max(1, n_el), 4),
                                    "gnorm": round(layer_gn_map.get(s.name, 0.0), 5),
                                }
                            )
                        s.prev_w_i8 = q.clone()

            if dump_layers:
                layer_f.write(json.dumps({"step": step, "lr": lr, "layers": layer_snap}) + "\n")
                layer_f.flush()

            if step % 100 == 0:
                gpu_temp, gpu_power = _query_gpu_telemetry()

            n_tot_lin = max(1, n_edge + n_inner)
            fr_tot = 100.0 * (f_edge + f_inner) / n_tot_lin
            fr_edge = 100.0 * f_edge / max(1, n_edge)
            fr_inner = 100.0 * f_inner / max(1, n_inner)

            dt = max(t_end - t0, 1e-6)
            fwd_bwd_ms = (t_bwd - t0) * 1e3
            opt_ms = (t_end - t_bwd) * 1e3
            tps = step_tokens / dt
            loss_tps = step_loss_tokens / dt
            total_tokens_seen += step_tokens
            total_loss_tokens_seen += step_loss_tokens

            ema_loss = loss_val if ema_loss is None else (0.95 * ema_loss + 0.05 * loss_val)
            min_loss = min(min_loss, loss_val)
            was_clipped = 1 if clip_ratio < 1.0 else 0
            clipped_count += was_clipped
            vram_alloc = torch.cuda.memory_allocated(device) / (1024.0**2)
            vram_peak = torch.cuda.max_memory_allocated(device) / (1024.0**2)

            losses.append(loss_val)
            gnorms.append(total_gn)
            flips_all.append(fr_tot)
            flips_edge.append(fr_edge)
            flips_inner.append(fr_inner)
            if step > 10:
                loss_tps_list.append(loss_tps)

            row = {
                "step": step,
                "phase": _phase_label(step, steps, cfg.training.warmup_steps),
                "loss": round(loss_val, 6),
                "ppl": round(math.exp(min(loss_val, 20.0)), 4),
                "ema_loss_20": round(ema_loss, 6),
                "min_loss_so_far": round(min_loss, 6),
                "lr": lr,
                "step_time_sec": round(dt, 5),
                "fwd_bwd_ms": round(fwd_bwd_ms, 2),
                "opt_ms": round(opt_ms, 2),
                "tokens_per_sec": round(tps, 1),
                "loss_tokens_per_sec": round(loss_tps, 1),
                "total_tokens_seen": total_tokens_seen,
                "total_loss_tokens_seen": total_loss_tokens_seen,
                "grad_norm_total": round(total_gn, 5),
                "grad_norm_linear": round(math.sqrt(sq_edge + sq_inner), 5),
                "grad_norm_edge": round(math.sqrt(sq_edge), 5),
                "grad_norm_inner": round(math.sqrt(sq_inner), 5),
                "grad_norm_embed": round(math.sqrt(sq_embed), 5),
                "grad_norm_engram": round(math.sqrt(sq_engram), 5),
                "grad_norm_other": round(math.sqrt(sq_other), 5),
                "grad_norm_max_layer": round(max_layer_gn, 5),
                "grad_clipped": was_clipped,
                "grad_clip_ratio": round(clip_ratio, 5),
                "flip_rate_total_pct": round(fr_tot, 5),
                "flip_rate_edge_pct": round(fr_edge, 5),
                "flip_rate_inner_pct": round(fr_inner, 5),
                "ternary_frac_zero": round(c_zero / n_tot_lin, 5),
                "ternary_frac_pos": round(c_pos / n_tot_lin, 5),
                "ternary_frac_neg": round(c_neg / n_tot_lin, 5),
                "weight_absmean_mean": round(sum(absmeans) / max(1, len(absmeans)), 6),
                "weight_absmean_min": round(min(absmeans), 6),
                "weight_absmean_max": round(max(absmeans), 6),
                "weight_max_abs": round(max_abs_w, 5),
                "block_scale_mean": round(sum(block_scales) / len(block_scales), 6) if block_scales else 0.0,
                "vram_allocated_mb": round(vram_alloc, 1),
                "vram_peak_mb": round(vram_peak, 1),
                "gpu_temp_c": round(gpu_temp, 1),
                "gpu_power_w": round(gpu_power, 1),
            }
            csv_writer.writerow(row)
            jsonl_f.write(json.dumps(row) + "\n")

            if step % eval_every == 0 or step == steps:
                v_loss, v_ppl = _evaluate_val(model, val_buf, eos, device)
                v_rec = {
                    "step": step,
                    "lr": lr,
                    "val_loss": round(v_loss, 6),
                    "val_ppl": round(v_ppl, 4),
                    "train_ema_loss": round(ema_loss, 6),
                    "flip_rate_last50_pct": round(sum(flips_all[-50:]) / len(flips_all[-50:]), 5),
                    "gnorm_last50_mean": round(sum(gnorms[-50:]) / len(gnorms[-50:]), 4),
                }
                val_records.append(v_rec)
                with eval_path.open("a", encoding="utf-8") as ef:
                    ef.write(json.dumps(v_rec) + "\n")
                csv_f.flush()
                jsonl_f.flush()
                print(
                    f"[{run_label:<22s} {step:4d}/{steps}] val={v_loss:.4f} (ppl={v_ppl:.1f}) | "
                    f"ema={ema_loss:.4f} | lr={lr:.2e} | gn={v_rec['gnorm_last50_mean']:.2f} | "
                    f"flip={v_rec['flip_rate_last50_pct']:.4f}% (E={fr_edge:.4f}%, I={fr_inner:.4f}%) | "
                    f"z={row['ternary_frac_zero']:.3f} | maxW={max_abs_w:.3f} | "
                    f"loss_tok/s={loss_tps:,.0f} | VRAM={vram_alloc:.0f}/{vram_peak:.0f}MiB",
                    flush=True,
                )
    finally:
        csv_f.close()
        jsonl_f.close()
        layer_f.close()

    samples = _generate_samples(model, tok, device, seed=cfg.seed)
    wall_sec = time.perf_counter() - t_run_start
    steady_vram = torch.cuda.memory_allocated(device) / (1024.0**2)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0**2)

    def _bucket(a: int, b: int) -> float:
        sl = losses[a:b]
        return round(sum(sl) / max(1, len(sl)), 4)

    summary = {
        "run_name": run_id,
        "run_id": run_id,
        "base_run_name": run_label,
        "mode": mode,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit_hash(),
        "device_name": device_name,
        "linear_static_bpp": linear_static_bpp,
        "steps": steps,
        "wall_sec": round(wall_sec, 1),
        "total_tokens_seen": total_tokens_seen,
        "total_loss_tokens_seen": total_loss_tokens_seen,
        "mean_loss_tok_s": round(sum(loss_tps_list) / max(1, len(loss_tps_list)), 1),
        "steady_vram_mb": round(steady_vram, 1),
        "peak_vram_mb": round(peak_vram, 1),
        "final_val_loss": val_records[-1]["val_loss"],
        "final_val_ppl": val_records[-1]["val_ppl"],
        "min_val_loss": min(r["val_loss"] for r in val_records),
        "val_curve": val_records,
        "train_loss_buckets": {
            "steps_0001_0100": _bucket(0, 100),
            "steps_0401_0500": _bucket(400, 500),
            "steps_0901_1000": _bucket(900, 1000),
            "steps_1401_1500": _bucket(1400, 1500),
            "steps_1901_2000": _bucket(1900, 2000),
            "steps_2401_2500": _bucket(2400, 2500) if steps >= 2500 else _bucket(max(0, steps - 100), steps),
            "last_50": _bucket(max(0, steps - 50), steps),
            "last_10": _bucket(max(0, steps - 10), steps),
        },
        "gnorm_stats": {
            "mean": round(sum(gnorms) / len(gnorms), 4),
            "p50": round(_percentile(gnorms, 50), 4),
            "p95": round(_percentile(gnorms, 95), 4),
            "p99": round(_percentile(gnorms, 99), 4),
            "max": round(max(gnorms), 4),
            "pct_clipped": round(100.0 * clipped_count / max(1, steps), 2),
            "late_decay_mean": round(sum(gnorms[int(steps * 0.7) :]) / max(1, len(gnorms[int(steps * 0.7) :])), 4),
        },
        "flip_rate_stats": {
            "overall_mean_pct": round(sum(flips_all) / len(flips_all), 5),
            "high_lr_mean_pct": round(sum(flips_all[100 : int(steps * 0.35)]) / max(1, len(flips_all[100 : int(steps * 0.35)])), 5),
            "mid_decay_mean_pct": round(sum(flips_all[int(steps * 0.35) : int(steps * 0.7)]) / max(1, len(flips_all[int(steps * 0.35) : int(steps * 0.7)])), 5),
            "late_decay_mean_pct": round(sum(flips_all[int(steps * 0.7) :]) / max(1, len(flips_all[int(steps * 0.7) :])), 5),
            "last_50_mean_pct": round(sum(flips_all[-50:]) / len(flips_all[-50:]), 5),
            "last_50_edge_pct": round(sum(flips_edge[-50:]) / len(flips_edge[-50:]), 5),
            "last_50_inner_pct": round(sum(flips_inner[-50:]) / len(flips_inner[-50:]), 5),
            "min_pct": round(min(flips_all), 5),
        },
        "param_counts": param_counts,
        "quantization_stats": q_stats,
        "generated_samples": samples,
        "files": {
            "metrics_csv": csv_path.relative_to(PROJECT_ROOT).as_posix(),
            "metrics_jsonl": jsonl_path.relative_to(PROJECT_ROOT).as_posix(),
            "eval_jsonl": eval_path.relative_to(PROJECT_ROOT).as_posix(),
            "layer_diagnostics_jsonl": layer_diag_path.relative_to(PROJECT_ROOT).as_posix(),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE {run_label}] Val={summary['final_val_loss']:.4f} (PPL={summary['final_val_ppl']:.1f}) | "
        f"TrainL50={summary['train_loss_buckets']['last_50']:.4f} | "
        f"gn(mean/p95/max)={summary['gnorm_stats']['mean']:.2f}/{summary['gnorm_stats']['p95']:.2f}/{summary['gnorm_stats']['max']:.2f} "
        f"(clip={summary['gnorm_stats']['pct_clipped']:.1f}%) | "
        f"Flip(late/L50)={summary['flip_rate_stats']['late_decay_mean_pct']:.4f}%/{summary['flip_rate_stats']['last_50_mean_pct']:.4f}% | "
        f"Wall={wall_sec:.0f}s",
        flush=True,
    )
    print(f"  [Greedy]   {samples['greedy'][:160]}", flush=True)
    print(f"  [T=0.8]    {samples['sampled_T0.8'][:160]}", flush=True)

    del model, bf16_opt, engine_1b
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Long-Horizon 2,500-Step Gate for 1-Byte Master Weights.")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--val-batches", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--lr-max", type=float, default=8.0e-4)
    parser.add_argument("--lr-min", type=float, default=3.0e-5)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--output-dir", type=str, default="runs/exp_gate_2k")
    args = parser.parse_args()

    cfg = _make_40m_gate_cfg(args.steps, args.lr_max, args.lr_min, args.warmup)
    tok = load_qwen_tokenizer(cfg.data.tokenizer_name, expected_min_vocab=cfg.model.vocab_size)
    train_buf, val_buf = _stream_exact_windows(
        cfg, tok, num_train_steps=args.steps, num_val_batches=args.val_batches
    )
    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    summaries = [
        run_single_gate(
            run_label="gate2500_bf16_sr_int4",
            prec_tag="bf16-int4-sr",
            mode="bf16_sr_int4",
            cfg=cfg,
            tok=tok,
            train_buf=train_buf,
            val_buf=val_buf,
            output_root=out_root,
            eval_every=args.eval_every,
        ),
        run_single_gate(
            run_label="gate2500_fp8_e4m3_sr_int4",
            prec_tag="fp8e4m3-int4-sr",
            mode="fp8_e4m3_sr",
            cfg=cfg,
            tok=tok,
            train_buf=train_buf,
            val_buf=val_buf,
            output_root=out_root,
            eval_every=args.eval_every,
        ),
        run_single_gate(
            run_label="gate2500_int8_block_sr_int4",
            prec_tag="int8blk-int4-sr",
            mode="int8_block_sr",
            cfg=cfg,
            tok=tok,
            train_buf=train_buf,
            val_buf=val_buf,
            output_root=out_root,
            eval_every=args.eval_every,
        ),
    ]

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
    comp_path = out_root / f"{ts}_gate2500_comparison_summary.json"
    comp_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL 3 LONG-HORIZON GATE RUNS COMPLETE] Saved comparison: {comp_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
