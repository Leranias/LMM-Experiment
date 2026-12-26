"""Track 4E Post-Training Inference Compression & Size-Speed-Intelligence Pareto Benchmark.

Evaluates 4 post-training inference levers (zero retraining required) on real trained
checkpoints (40M Knowledge-Density Lab checkpoints and/or an optional 1B checkpoint passed
via CLI, read-only, never committing any checkpoint or personal path):
  1. Lossless Base-3 (5-trits/byte = 1.60 b/w) vs 2-bit PyTorch vs Fused CUDA GEMV decode.
  2. Post-training Low-Rank column trimming sweep (0% dead-only, 5%, 10%, 20%, 30%).
  3. Non-linear bottleneck quantization sweep (embed_tokens + tied lm_head + Engram:
     BF16 -> INT8 -> INT4 group-wise) measuring Size (MiB) x Val PPL x Fact Recall x tok/s.
  4. Dynamic test-time depth for Hyperloop-mHC models (Loop 1 vs Loop 2 vs Loop 3 +
     confidence-gated adaptive early-exit inference).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_knowledge_lab import (
    DEFAULT_CACHE_PATH,
    DEFAULT_CONFIG_PATH,
    build_fact_probe_suite,
    build_packed_pretrain_labels,
    evaluate_fact_probe,
    evaluate_heldout_val,
    load_or_build_stream_cache,
)
from src.config import TrainExperimentConfig, load_train_config, parse_train_config
from src.data.streaming import load_qwen_tokenizer
from src.experiments import discover_experiments
from src.experiments.r4e_inference_pareto import (
    QuantMode,
    benchmark_kv_cached_decode,
    benchmark_mtp2_self_speculative_decode,
    classify_pareto_tier,
    compute_r4e_packed_bytes,
    convert_model_linear_format,
    estimate_active_decode_flops_and_bytes,
    find_hyperloop_core,
    forward_hyperloop_adaptive_exit,
    forward_hyperloop_k_loops,
    project_multi_gpu_roofline,
    quantize_model_embeddings_and_engram,
    r4e_cuda_build_info,
    summarize_pareto_sweet_spot_and_cliff,
    trim_lowrank_by_energy,
    trim_lowrank_columns,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.training.checkpoint import _strip_compiled_prefix


def _repo_relative_label(path: Path) -> str:
    """Return a repo-relative path if inside PROJECT_ROOT, else basename only (Zero-Leak rule)."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _load_model_from_checkpoint(
    ckpt_path: Path,
    cfg: TrainExperimentConfig,
    *,
    exp_name_override: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Reconstruct and load a trained model strictly read-only on CPU."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload)!r}")

    raw_sd = payload.get("model_state_dict", payload.get("state_dict", payload))
    if not isinstance(raw_sd, dict):
        raise ValueError("Checkpoint missing state_dict / model_state_dict mapping.")
    sd = _strip_compiled_prefix(raw_sd)

    # Check if checkpoint embeds its own config dict (e.g. 1B training checkpoints)
    effective_cfg = cfg
    extra = payload.get("extra_state")
    if isinstance(extra, dict) and isinstance(extra.get("config"), dict):
        try:
            effective_cfg = parse_train_config(extra["config"])
        except Exception:
            effective_cfg = cfg

    exp_name = exp_name_override or payload.get("exp_name")
    model: nn.Module = DummyQwenHybridModel(effective_cfg.model)
    if isinstance(exp_name, str) and exp_name and exp_name != "baseline_40m":
        registry = discover_experiments()
        if exp_name in registry and registry[exp_name].patch_model is not None:
            registry[exp_name].patch_model(model, effective_cfg)  # type: ignore[misc]

    # Strip any training-only keys that may not exist or aren't needed for inference
    incompatible = model.load_state_dict(sd, strict=False)
    model.eval()
    meta = {
        "ckpt_label": _repo_relative_label(ckpt_path),
        "exp_name": str(exp_name or "unknown"),
        "steps": int(payload.get("steps", payload.get("step", 0))),
        "missing_keys_count": len(incompatible.missing_keys),
        "unexpected_keys_count": len(incompatible.unexpected_keys),
        "has_hyperloop": find_hyperloop_core(model) is not None,
    }
    return model, meta


@torch.no_grad()
def _eval_hyperloop_val_and_facts(
    model: nn.Module,
    val_windows: torch.Tensor,
    fact_suite: Any,
    *,
    active_loops: int | None,
    confidence_threshold: float | None,
    eos_id: int,
    batch_size: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Evaluate Held-out Val + Literal Fact NLL/Top1/Span under static k-loop or adaptive exit."""
    model.eval()
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)
        if (device.type == "cuda" and autocast_dtype is not None)
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )

    total_nll = 0.0
    total_toks = 0
    exit_loop_sum = 0.0
    exit_loop_cnt = 0
    exit_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}

    for start in range(0, int(val_windows.shape[0]), batch_size):
        b_ids = val_windows[start : start + batch_size].to(device=device, dtype=torch.long)
        labels = build_packed_pretrain_labels(b_ids, eos_id, mask_doc_boundaries=True)
        valid_n = int((labels[:, 1:] != -100).sum().item())
        if valid_n <= 0:
            continue
        with amp_ctx:
            if confidence_threshold is not None:
                res = forward_hyperloop_adaptive_exit(
                    model,
                    b_ids,
                    confidence_threshold=confidence_threshold,
                    labels=labels,
                )
                ex_l = res["exit_loop"]
                exit_loop_sum += float(ex_l.float().sum().item())
                exit_loop_cnt += int(ex_l.numel())
                for k in (1, 2, 3):
                    exit_counts[k] += int((ex_l == k).sum().item())
            else:
                assert active_loops is not None
                res = forward_hyperloop_k_loops(
                    model,
                    b_ids,
                    active_loops=active_loops,
                    labels=labels,
                    return_logits=False,
                )
        total_nll += float(res["loss"].detach().float().item()) * valid_n
        total_toks += valid_n

    val_loss = total_nll / float(max(1, total_toks))
    val_ppl = math.exp(min(val_loss, 20.0))

    # Fact literal probe scoring
    f_nll = 0.0
    f_corr = 0
    f_toks = 0
    f_spans = 0
    f_exact = 0
    examples = fact_suite.literal_examples
    for start in range(0, len(examples), 16):
        chunk = examples[start : start + 16]
        max_len = max(len(ex.token_ids) for ex in chunk)
        inp = torch.full((len(chunk), max_len), eos_id, dtype=torch.long, device=device)
        for ri, ex in enumerate(chunk):
            inp[ri, : len(ex.token_ids)] = torch.tensor(ex.token_ids, dtype=torch.long, device=device)
        with amp_ctx:
            if confidence_threshold is not None:
                logits = forward_hyperloop_adaptive_exit(
                    model, inp, confidence_threshold=confidence_threshold
                )["logits"].float()
            else:
                assert active_loops is not None
                logits = forward_hyperloop_k_loops(
                    model, inp, active_loops=active_loops, return_logits=True
                )["logits"].float()
        shift_logits = logits[:, :-1, :]
        shift_targets = inp[:, 1:]
        per_tok = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_targets.reshape(-1),
            reduction="none",
        ).view(len(chunk), max_len - 1).cpu()
        preds = shift_logits.argmax(dim=-1).cpu()
        tgts = shift_targets.cpu()
        for ri, ex in enumerate(chunk):
            for span in ex.target_spans:
                f_spans += 1
                all_ok = True
                for pos in span:
                    si = pos - 1
                    f_nll += float(per_tok[ri, si].item())
                    ok = int(preds[ri, si].item()) == int(tgts[ri, si].item())
                    f_corr += int(ok)
                    f_toks += 1
                    if not ok:
                        all_ok = False
                if all_ok:
                    f_exact += 1

    out: dict[str, float] = {
        "val_loss": round(val_loss, 5),
        "val_ppl": round(val_ppl, 3),
        "fact_nll": round(f_nll / float(max(1, f_toks)), 5),
        "fact_top1_acc": round(f_corr / float(max(1, f_toks)), 5),
        "fact_exact_span_acc": round(f_exact / float(max(1, f_spans)), 5),
    }
    if exit_loop_cnt > 0:
        out["mean_loops"] = round(exit_loop_sum / float(exit_loop_cnt), 4)
        for k in (1, 2, 3):
            out[f"exit_frac_loop_{k}"] = round(exit_counts[k] / float(exit_loop_cnt), 4)
    return out


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_40m_pareto_suite(
    base_model_cpu: nn.Module,
    val_windows: torch.Tensor,
    fact_suite: Any,
    *,
    vocab_size: int,
    eos_id: int,
    device: torch.device,
    decode_tokens: int,
    prompt_len: int,
    eval_batch_size: int = 8,
    run_trim_sweep: bool = True,
    run_quant_sweep: bool = True,
    run_depth_sweep: bool = True,
) -> dict[str, Any]:
    """Execute all 4 Track 4E post-training sweeps on a 40M model cleanly."""
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else None
    param_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    results: dict[str, Any] = {
        "cuda_kernel_build": r4e_cuda_build_info(),
        "linear_format_sweep": [],
        "lowrank_trim_sweep": [],
        "lowrank_energy_trim_sweep": [],
        "nonlinear_quant_sweep": [],
        "mtp2_self_speculative_decode": {},
        "dynamic_depth_sweep": [],
        "multi_gpu_roofline_40m": {},
    }

    # --- Sweep 1: Linear Packing & Fused CUDA Ternary GEMV (incl. Multiplication-Free T-MAC!) ---
    ref_val_loss: float | None = None
    ref_val_ppl: float | None = None
    ref_total_mb: float | None = None
    ref_decode_tok_s: float | None = None
    best_base3_m1_tok_s: float | None = None
    best_base3_pbytes: dict[str, float] | None = None

    for fmt in (
        "bf16",
        "packed_2bit_pytorch",
        "packed_2bit_cuda",
        "packed_tmac_cuda",
        "packed_base3_cuda",
    ):
        m = copy.deepcopy(base_model_cpu).to(device=device, dtype=param_dtype).eval()
        convert_model_linear_format(m, fmt, param_dtype=param_dtype)  # type: ignore[arg-type]
        m.eval()
        pbytes = compute_r4e_packed_bytes(m)
        val_m = evaluate_heldout_val(
            m,
            val_windows,
            batch_size=eval_batch_size,
            eos_id=eos_id,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        dec_m = benchmark_kv_cached_decode(
            m,
            prompt_len=prompt_len,
            decode_tokens=decode_tokens,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        if fmt == "bf16":
            ref_val_loss = val_m["val_loss"]
            ref_val_ppl = val_m["val_ppl"]
            ref_total_mb = pbytes["packed_total_mb"]
            ref_decode_tok_s = dec_m["decode_tok_per_s"]
        if fmt == "packed_base3_cuda":
            best_base3_m1_tok_s = dec_m["decode_tok_per_s"]
            best_base3_pbytes = pbytes
        entry = {
            "format": fmt,
            **pbytes,
            **val_m,
            **dec_m,
            "val_loss_delta": round(val_m["val_loss"] - (ref_val_loss or val_m["val_loss"]), 5),
            "decode_speedup_vs_bf16": round(
                dec_m["decode_tok_per_s"] / max(1e-6, ref_decode_tok_s or dec_m["decode_tok_per_s"]),
                3,
            ),
        }
        results["linear_format_sweep"].append(entry)
        print(
            f"  [Linear {fmt:20s}] total={pbytes['packed_total_mb']:.3f} MiB "
            f"(lin={pbytes['packed_linear_mb']:.3f}) | val={val_m['val_loss']:.4f} "
            f"(ppl={val_m['val_ppl']:.2f}) | decode={dec_m['decode_tok_per_s']:.1f} tok/s",
            flush=True,
        )
        del m
        _cleanup_gpu()

    # --- Sweep 2A: Energy-Cutoff SVD/Low-Rank Trimming (<1%, <2%, <5% singular energy) ---
    if run_trim_sweep:
        for e_cut in (0.01, 0.02, 0.05):
            m = copy.deepcopy(base_model_cpu).to(device=device, dtype=param_dtype).eval()
            e_meta = trim_lowrank_by_energy(m, energy_cutoff=e_cut)
            convert_model_linear_format(m, "packed_base3_cuda", param_dtype=param_dtype)
            pbytes = compute_r4e_packed_bytes(m)
            val_m = evaluate_heldout_val(
                m,
                val_windows,
                batch_size=eval_batch_size,
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            dec_m = benchmark_kv_cached_decode(
                m,
                prompt_len=prompt_len,
                decode_tokens=decode_tokens,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            ppl_pct = (
                100.0 * (val_m["val_ppl"] - (ref_val_ppl or val_m["val_ppl"]))
                / max(1e-6, ref_val_ppl or val_m["val_ppl"])
            )
            entry = {
                **e_meta,
                **pbytes,
                **val_m,
                "ppl_delta_pct": round(ppl_pct, 3),
                **dec_m,
            }
            results["lowrank_energy_trim_sweep"].append(entry)
            print(
                f"  [EnergyTrim <{int(e_cut*100):2d}%] removed={e_meta['trim_removed_frac']*100:.1f}% "
                f"| total={pbytes['packed_total_mb']:.3f} MiB | val={val_m['val_loss']:.4f} "
                f"({ppl_pct:+.2f}% PPL) | decode={dec_m['decode_tok_per_s']:.1f} tok/s",
                flush=True,
            )
            del m
            _cleanup_gpu()

    # --- Sweep 2: Post-Training Low-Rank Column Trimming ---
    if run_trim_sweep:
        for frac in (0.0, 0.05, 0.10, 0.20, 0.30):
            m = copy.deepcopy(base_model_cpu).to(device=device, dtype=param_dtype).eval()
            trim_meta = trim_lowrank_columns(
                m, prune_fraction=frac, drop_dead_only=(frac == 0.0)
            )
            convert_model_linear_format(m, "packed_base3_cuda", param_dtype=param_dtype)
            pbytes = compute_r4e_packed_bytes(m)
            val_m = evaluate_heldout_val(
                m,
                val_windows,
                batch_size=eval_batch_size,
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            fact_m = evaluate_fact_probe(
                m,
                fact_suite,
                vocab_size=vocab_size,
                packed_total_mb=pbytes["packed_total_mb"],
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            ppl_pct = (
                100.0 * (val_m["val_ppl"] - (ref_val_ppl or val_m["val_ppl"]))
                / max(1e-6, ref_val_ppl or val_m["val_ppl"])
            )
            entry = {
                "prune_fraction": frac,
                **trim_meta,
                **pbytes,
                **val_m,
                "ppl_delta_pct": round(ppl_pct, 3),
                "fact_nll": fact_m["fact_nll"],
                "fact_top1_acc": fact_m["fact_top1_acc"],
                "fact_exact_span_acc": fact_m["fact_exact_span_acc"],
                "entity_binding_bits_per_mb": fact_m["entity_binding_bits_per_mb"],
            }
            results["lowrank_trim_sweep"].append(entry)
            print(
                f"  [Trim {int(frac*100):2d}%] total={pbytes['packed_total_mb']:.3f} MiB "
                f"(lin={pbytes['packed_linear_mb']:.3f}) | val={val_m['val_loss']:.4f} "
                f"({ppl_pct:+.2f}% PPL) | fact_top1={fact_m['fact_top1_acc']*100:.1f}%",
                flush=True,
            )
            del m
            _cleanup_gpu()

    # --- Sweep 3: Non-Linear Bottleneck Quantization (Embeddings + Engram) + Base-3 Linear ---
    if run_quant_sweep:
        quant_configs: list[tuple[str, QuantMode, QuantMode]] = [
            ("base3_bf16_bf16", "bf16", "bf16"),
            ("base3_int8row_int8row", "int8_row", "int8_row"),
            ("base3_int8g64_int8g64", "int8_g64", "int8_g64"),
            ("base3_int8g64_int4g32", "int8_g64", "int4_g32"),
            ("base3_int4g64_int4g64", "int4_g64", "int4_g64"),
            ("base3_int4g32_int4g32", "int4_g32", "int4_g32"),
            ("base3_int4g32_int4row", "int4_g32", "int4_row"),
        ]
        ref_fact_top1: float | None = None
        for label, emb_mode, eng_mode in quant_configs:
            m = copy.deepcopy(base_model_cpu).to(device=device, dtype=param_dtype).eval()
            convert_model_linear_format(m, "packed_base3_cuda", param_dtype=param_dtype)
            quantize_model_embeddings_and_engram(
                m, embed_mode=emb_mode, engram_mode=eng_mode, use_cuda_gemv=True
            )
            pbytes = compute_r4e_packed_bytes(m)
            val_m = evaluate_heldout_val(
                m,
                val_windows,
                batch_size=eval_batch_size,
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            fact_m = evaluate_fact_probe(
                m,
                fact_suite,
                vocab_size=vocab_size,
                packed_total_mb=pbytes["packed_total_mb"],
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            dec_m = benchmark_kv_cached_decode(
                m,
                prompt_len=prompt_len,
                decode_tokens=decode_tokens,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            if label == "base3_bf16_bf16":
                ref_fact_top1 = fact_m["fact_top1_acc"]
            val_delta = val_m["val_loss"] - (ref_val_loss or val_m["val_loss"])
            ppl_pct = (
                100.0 * (val_m["val_ppl"] - (ref_val_ppl or val_m["val_ppl"]))
                / max(1e-6, ref_val_ppl or val_m["val_ppl"])
            )
            size_save_pct = (
                100.0 * (1.0 - pbytes["packed_total_mb"] / max(1e-6, ref_total_mb or pbytes["packed_total_mb"]))
            )
            spd_x = dec_m["decode_tok_per_s"] / max(1e-6, ref_decode_tok_s or dec_m["decode_tok_per_s"])
            tier_info = classify_pareto_tier(
                val_loss_delta=val_delta,
                ppl_delta_pct=ppl_pct,
                size_saving_pct=size_save_pct,
                speedup_x=spd_x,
                fact_top1=fact_m["fact_top1_acc"],
                ref_fact_top1=ref_fact_top1,
            )
            entry = {
                "config_label": label,
                "embed_mode": emb_mode,
                "engram_mode": eng_mode,
                **pbytes,
                **val_m,
                "val_loss_delta": round(val_delta, 5),
                "ppl_delta_pct": round(ppl_pct, 3),
                "fact_nll": fact_m["fact_nll"],
                "fact_top1_acc": fact_m["fact_top1_acc"],
                "fact_exact_span_acc": fact_m["fact_exact_span_acc"],
                "fact_paraphrase_acc": fact_m["fact_paraphrase_acc"],
                "knowledge_bits_per_mb": fact_m["knowledge_bits_per_mb"],
                "entity_binding_bits_per_mb": fact_m["entity_binding_bits_per_mb"],
                **dec_m,
                "decode_speedup_vs_bf16": round(spd_x, 3),
                **tier_info,
            }
            results["nonlinear_quant_sweep"].append(entry)
            print(
                f"  [Quant {label:22s}] total={pbytes['packed_total_mb']:.3f} MiB "
                f"(emb={pbytes['packed_embed_mb']:.2f}, eng={pbytes['packed_engram_mb']:.2f}) | "
                f"val={val_m['val_loss']:.4f} ({ppl_pct:+.2f}% PPL) | "
                f"top1={fact_m['fact_top1_acc']*100:.1f}% span={fact_m['fact_exact_span_acc']*100:.1f}% | "
                f"bind={fact_m['entity_binding_bits_per_mb']:.2f} | "
                f"decode={dec_m['decode_tok_per_s']:.1f} tok/s | {tier_info['pareto_tier']}",
                flush=True,
            )
            del m
            _cleanup_gpu()
        results["pareto_gate_summary_40m"] = summarize_pareto_sweet_spot_and_cliff(
            results["nonlinear_quant_sweep"], label_key="config_label"
        )

    # --- Sweep 4: Dynamic Test-Time Depth (d2 Hyperloop 1/2/3 Loops + Adaptive Exit) ---
    if run_depth_sweep and find_hyperloop_core(base_model_cpu) is not None:
        m_depth = copy.deepcopy(base_model_cpu).to(device=device, dtype=param_dtype).eval()
        convert_model_linear_format(m_depth, "packed_base3_cuda", param_dtype=param_dtype)
        core = find_hyperloop_core(m_depth)
        assert core is not None
        pbytes_d = compute_r4e_packed_bytes(m_depth)

        for k_loops in range(1, core.num_loops + 1):
            ev_m = _eval_hyperloop_val_and_facts(
                m_depth,
                val_windows,
                fact_suite,
                active_loops=k_loops,
                confidence_threshold=None,
                eos_id=eos_id,
                batch_size=eval_batch_size,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            dec_m = benchmark_kv_cached_decode(
                m_depth,
                prompt_len=prompt_len,
                decode_tokens=decode_tokens,
                active_loops=k_loops,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            entry = {
                "mode": f"static_loop_{k_loops}",
                "active_loops": k_loops,
                "effective_layers": 1 + core.num_core_blocks * k_loops + 1,
                "packed_total_mb": pbytes_d["packed_total_mb"],
                **ev_m,
                **dec_m,
            }
            results["dynamic_depth_sweep"].append(entry)
            print(
                f"  [Depth Loop {k_loops}] eff_layers={entry['effective_layers']:2d} | "
                f"val={ev_m['val_loss']:.4f} (ppl={ev_m['val_ppl']:.2f}) | "
                f"top1={ev_m['fact_top1_acc']*100:.1f}% span={ev_m['fact_exact_span_acc']*100:.1f}% | "
                f"decode={dec_m['decode_tok_per_s']:.1f} tok/s",
                flush=True,
            )

        for tau in (0.40, 0.60, 0.80):
            ev_m = _eval_hyperloop_val_and_facts(
                m_depth,
                val_windows,
                fact_suite,
                active_loops=None,
                confidence_threshold=tau,
                eos_id=eos_id,
                batch_size=eval_batch_size,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            entry = {
                "mode": f"adaptive_tau_{tau:.2f}",
                "confidence_threshold": tau,
                "packed_total_mb": pbytes_d["packed_total_mb"],
                **ev_m,
            }
            results["dynamic_depth_sweep"].append(entry)
            print(
                f"  [Adaptive tau={tau:.2f}] mean_loops={ev_m.get('mean_loops', 3.0):.2f} | "
                f"val={ev_m['val_loss']:.4f} (ppl={ev_m['val_ppl']:.2f}) | "
                f"top1={ev_m['fact_top1_acc']*100:.1f}% span={ev_m['fact_exact_span_acc']*100:.1f}%",
                flush=True,
            )

        del m_depth
        _cleanup_gpu()

    # --- Sweep 5: FREE c1_mtp_t2 Self-Speculative Decoding (M=2 Parallel Verification!) ---
    if getattr(base_model_cpu, "_training_only_mtp_head", None) is not None:
        m_spec = copy.deepcopy(base_model_cpu).to(device=device, dtype=param_dtype).eval()
        convert_model_linear_format(m_spec, "packed_base3_cuda", param_dtype=param_dtype)
        # Use a real FineWeb-Edu validation prompt (first prompt_len tokens)
        spec_prompt = val_windows[0:1, :prompt_len].to(device=device, dtype=torch.long)
        spec_res = benchmark_mtp2_self_speculative_decode(
            m_spec,
            prompt_ids=spec_prompt,
            max_new_tokens=decode_tokens,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        results["mtp2_self_speculative_decode"] = spec_res
        print(
            f"  [MTP-2 Self-Spec] exact_match={spec_res.get('greedy_exact_match_pct', 0):.1f}% | "
            f"alpha={spec_res.get('mtp2_acceptance_rate', 0)*100:.1f}% "
            f"({spec_res.get('tokens_per_verify_step', 1):.2f} tok/step) | "
            f"base={spec_res.get('baseline_decode_tok_per_s', 0):.1f} -> "
            f"spec={spec_res.get('speculative_decode_tok_per_s', 0):.1f} tok/s "
            f"({spec_res.get('real_speedup_x', 1):.2f}x)",
            flush=True,
        )
        del m_spec
        _cleanup_gpu()

    # --- Sweep 6: Datasheet-Calibrated 8-GPU Roofline Projections (40M Base-3 & INT4 Sweet Spot) ---
    if best_base3_pbytes is not None:
        m_rf = copy.deepcopy(base_model_cpu).eval()
        convert_model_linear_format(m_rf, "packed_base3_cuda", param_dtype=torch.float32)
        fl_base3 = estimate_active_decode_flops_and_bytes(
            m_rf, packed_bytes_report=best_base3_pbytes
        )
        results["multi_gpu_roofline_40m"]["base3_bf16_emb"] = project_multi_gpu_roofline(
            active_flops_per_token=fl_base3["active_flops_per_token"],
            active_hbm_bytes_per_token=fl_base3["active_hbm_mb_per_token"] * (1024.0 * 1024.0),
            measured_3060_m1_tok_s=best_base3_m1_tok_s,
        )
        # Also project the INT4-g32 compressed 40M sweet spot if measured in Sweep 3
        for q_row in results["nonlinear_quant_sweep"]:
            if q_row.get("config_label") == "base3_int4g32_int4g32":
                quantize_model_embeddings_and_engram(
                    m_rf, embed_mode="int4_g32", engram_mode="int4_g32", use_cuda_gemv=False
                )
                fl_q = estimate_active_decode_flops_and_bytes(m_rf, packed_bytes_report=q_row)
                results["multi_gpu_roofline_40m"]["base3_int4g32_emb_eng"] = (
                    project_multi_gpu_roofline(
                        active_flops_per_token=fl_q["active_flops_per_token"],
                        active_hbm_bytes_per_token=fl_q["active_hbm_mb_per_token"]
                        * (1024.0 * 1024.0),
                        measured_3060_m1_tok_s=q_row["decode_tok_per_s"],
                    )
                )
                break
        del m_rf

    return results


def run_1b_decode_and_size_suite(
    ckpt_1b_path: Path,
    cfg_1b: TrainExperimentConfig,
    val_windows: torch.Tensor | None,
    *,
    eos_id: int,
    device: torch.device,
    decode_tokens: int,
    prompt_len: int,
    eval_val: bool = True,
) -> dict[str, Any]:
    """Read-only post-training size + decode tok/s (+ optional val PPL) sweep on a 1B checkpoint."""
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else None
    param_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model_cpu, meta = _load_model_from_checkpoint(ckpt_1b_path, cfg_1b)
    entries: list[dict[str, Any]] = []

    configs_1b: list[tuple[str, Any, QuantMode, QuantMode]] = [
        ("1b_bf16", "bf16", "bf16", "bf16"),
        ("1b_packed_2bit_pytorch", "packed_2bit_pytorch", "bf16", "bf16"),
        ("1b_packed_2bit_cuda", "packed_2bit_cuda", "bf16", "bf16"),
        ("1b_packed_tmac_cuda", "packed_tmac_cuda", "bf16", "bf16"),
        ("1b_base3_cuda", "packed_base3_cuda", "bf16", "bf16"),
        ("1b_base3_int8_emb_eng", "packed_base3_cuda", "int8_row", "int8_row"),
        ("1b_base3_int8g64_int4g32", "packed_base3_cuda", "int8_g64", "int4_g32"),
        ("1b_base3_int4g64_emb_eng", "packed_base3_cuda", "int4_g64", "int4_g64"),
        ("1b_base3_int4g32_emb_eng", "packed_base3_cuda", "int4_g32", "int4_g32"),
    ]
    roofline_1b: dict[str, Any] = {}
    ref_1b_val_loss: float | None = None
    ref_1b_val_ppl: float | None = None
    ref_1b_total_mb: float | None = None
    ref_1b_decode: float | None = None

    for label, lin_fmt, emb_m, eng_m in configs_1b:
        m = copy.deepcopy(model_cpu).to(device=device, dtype=param_dtype).eval()
        convert_model_linear_format(m, lin_fmt, param_dtype=param_dtype)
        quantize_model_embeddings_and_engram(
            m, embed_mode=emb_m, engram_mode=eng_m, use_cuda_gemv=True
        )
        pbytes = compute_r4e_packed_bytes(m)
        dec_m = benchmark_kv_cached_decode(
            m,
            prompt_len=prompt_len,
            decode_tokens=decode_tokens,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        val_m: dict[str, float] = {}
        if eval_val and val_windows is not None and int(val_windows.shape[0]) > 0:
            val_m = evaluate_heldout_val(
                m,
                val_windows[:16],
                batch_size=4,
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
        if label == "1b_bf16":
            ref_1b_total_mb = pbytes["packed_total_mb"]
            ref_1b_decode = dec_m["decode_tok_per_s"]
            if val_m:
                ref_1b_val_loss = val_m["val_loss"]
                ref_1b_val_ppl = val_m["val_ppl"]

        extra_gate: dict[str, Any] = {}
        if val_m and ref_1b_val_loss is not None and ref_1b_val_ppl is not None:
            v_delta = val_m["val_loss"] - ref_1b_val_loss
            p_pct = 100.0 * (val_m["val_ppl"] - ref_1b_val_ppl) / max(1e-6, ref_1b_val_ppl)
            sz_save = 100.0 * (1.0 - pbytes["packed_total_mb"] / max(1e-6, ref_1b_total_mb or pbytes["packed_total_mb"]))
            spd_x = dec_m["decode_tok_per_s"] / max(1e-6, ref_1b_decode or dec_m["decode_tok_per_s"])
            extra_gate = {
                "val_loss_delta": round(v_delta, 5),
                "ppl_delta_pct": round(p_pct, 3),
                "decode_speedup_vs_bf16": round(spd_x, 3),
                **classify_pareto_tier(
                    val_loss_delta=v_delta,
                    ppl_delta_pct=p_pct,
                    size_saving_pct=sz_save,
                    speedup_x=spd_x,
                ),
            }
        entry = {
            "label": label,
            "linear_format": lin_fmt,
            "embed_mode": emb_m,
            "engram_mode": eng_m,
            **pbytes,
            **dec_m,
            **val_m,
            **extra_gate,
        }
        entries.append(entry)
        print(
            f"  [1B {label:25s}] total={pbytes['packed_total_mb']:.2f} MiB "
            f"(lin={pbytes['packed_linear_mb']:.2f}, emb={pbytes['packed_embed_mb']:.2f}, eng={pbytes['packed_engram_mb']:.2f}) | "
            f"decode={dec_m['decode_tok_per_s']:.1f} tok/s"
            + (f" | val={val_m['val_loss']:.4f} ({extra_gate.get('pareto_tier', '')})" if val_m else ""),
            flush=True,
        )
        if label in ("1b_base3_cuda", "1b_base3_int8g64_int4g32", "1b_base3_int4g32_emb_eng"):
            fl_1b = estimate_active_decode_flops_and_bytes(m, packed_bytes_report=pbytes)
            roofline_1b[label] = project_multi_gpu_roofline(
                active_flops_per_token=fl_1b["active_flops_per_token"],
                active_hbm_bytes_per_token=fl_1b["active_hbm_mb_per_token"] * (1024.0 * 1024.0),
                measured_3060_m1_tok_s=dec_m["decode_tok_per_s"],
            )
        del m
        _cleanup_gpu()

    gate_1b = (
        summarize_pareto_sweet_spot_and_cliff(entries, label_key="label")
        if any("pareto_tier" in e for e in entries)
        else {}
    )
    return {
        "checkpoint_meta": meta,
        "sweep": entries,
        "pareto_gate_summary_1b": gate_1b,
        "multi_gpu_roofline_1b": roofline_1b,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Track 4E Post-Training Inference Compression & Size-Speed-Intelligence Pareto Benchmark."
    )
    parser.add_argument("--ckpt-40m", type=str, default=None, help="Path to saved 40M .cache/*.pt checkpoint.")
    parser.add_argument("--exp-40m", type=str, default=None, help="Optional exp_name override for 40M checkpoint.")
    parser.add_argument("--config-40m", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--ckpt-1b", type=str, default=None, help="Optional read-only path to 1B .pt checkpoint.")
    parser.add_argument(
        "--config-1b",
        type=str,
        default="configs/p3_1b_l4_fast.yaml",
        help="Fallback YAML config for 1B checkpoint if config not embedded.",
    )
    parser.add_argument("--cache-path", type=str, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--val-windows", type=int, default=64, help="Held-out val windows to evaluate (max 800).")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--json-out", type=str, default="runs/knowledge_lab_r4/r4e_inference_pareto.json")
    parser.add_argument("--skip-1b-val", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; refusing silent CPU fallback.")

    t_start = time.perf_counter()
    report: dict[str, Any] = {
        "track": "4E_inference_pareto",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }

    cfg_40m = load_train_config(PROJECT_ROOT / args.config_40m)
    tokenizer = load_qwen_tokenizer(cfg_40m.data.tokenizer_name, expected_min_vocab=cfg_40m.model.vocab_size)
    eos_id = int(tokenizer.eos_token_id)
    fact_suite = build_fact_probe_suite(tokenizer, num_probe=512, num_bridge=128, seed=20260401)
    stream_data = load_or_build_stream_cache(
        cfg_40m,
        tokenizer,
        val_tokens=204800,
        max_train_steps=1000,
        cache_path=PROJECT_ROOT / args.cache_path,
        verbose=False,
    )
    val_windows = stream_data["val_windows"][: max(1, int(args.val_windows))]

    if args.ckpt_40m is not None:
        ckpt_40m_path = Path(args.ckpt_40m)
        if not ckpt_40m_path.is_absolute():
            ckpt_40m_path = PROJECT_ROOT / ckpt_40m_path
        print(f"\n=== Track 4E: 40M Pareto Suite ({_repo_relative_label(ckpt_40m_path)}) ===", flush=True)
        model_40m, meta_40m = _load_model_from_checkpoint(
            ckpt_40m_path, cfg_40m, exp_name_override=args.exp_40m
        )
        report["model_40m_meta"] = meta_40m
        report["model_40m_pareto"] = run_40m_pareto_suite(
            model_40m,
            val_windows,
            fact_suite,
            vocab_size=cfg_40m.model.vocab_size,
            eos_id=eos_id,
            device=device,
            decode_tokens=int(args.decode_tokens),
            prompt_len=int(args.prompt_len),
        )
        del model_40m
        _cleanup_gpu()

    if args.ckpt_1b is not None:
        ckpt_1b_path = Path(args.ckpt_1b)
        if ckpt_1b_path.is_file():
            print(f"\n=== Track 4E: 1B Inference Suite ({ckpt_1b_path.name}) ===", flush=True)
            cfg_1b = load_train_config(PROJECT_ROOT / args.config_1b)
            report["model_1b_pareto"] = run_1b_decode_and_size_suite(
                ckpt_1b_path,
                cfg_1b,
                val_windows,
                eos_id=eos_id,
                device=device,
                decode_tokens=int(args.decode_tokens),
                prompt_len=int(args.prompt_len),
                eval_val=not args.skip_1b_val,
            )
        else:
            report["model_1b_pareto"] = {"skipped": True, "reason": "checkpoint_not_found"}

    report["total_wall_time_s"] = round(time.perf_counter() - t_start, 2)
    out_path = PROJECT_ROOT / args.json_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Track 4E] Saved Pareto report -> {_repo_relative_label(out_path)} ({report['total_wall_time_s']:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
