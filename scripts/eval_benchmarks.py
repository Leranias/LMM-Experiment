"""Reproducible downstream benchmark & perplexity harness for LMM (v2/v3) & HuggingFace baselines.

Evaluates unpacked training checkpoints (`.pt`), packed inference checkpoints (`.pt`/`.safetensors`),
or reference HuggingFace causal LMs (`--hf-model` / `--compare-baseline`) under identical scoring:
  - Perplexity (exact sliding-window NLL, every token scored once):
      * `wikitext2`   (`Salesforce/wikitext`, `wikitext-2-raw-v1`, `test`)
      * `fineweb_val` (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, `streaming=True`)
  - Zero-shot Multiple-Choice Log-Likelihood (`acc` & byte-length-normalized `acc_norm`):
      * `hellaswag`     (`Rowan/hellaswag`, `validation`)
      * `arc_easy`      (`allenai/ai2_arc`, `ARC-Easy`, `test`)
      * `arc_challenge` (`allenai/ai2_arc`, `ARC-Challenge`, `test`)
      * `piqa`          (`baber/piqa` / `ybisk/piqa`, `validation`)
      * `winogrande`    (`allenai/winogrande`, `winogrande_xl`, `validation`)

Zero-Leak Policy (`AGENTS.md` §6): JSON reports store only checkpoint basenames and repo-relative
config paths (never absolute local user paths or secrets).

Examples:
  # Fast 2-minute sanity eval on a 1B checkpoint (RTX 3060 / Blackwell):
  python scripts/eval_benchmarks.py \
      --checkpoint checkpoints/p4_1b_v2_colab/step_00126000/checkpoint.pt \
      --config configs/p4_1b_v2_maxspeed.yaml \
      --tasks wikitext2,hellaswag,arc_easy,piqa,winogrande \
      --limit 200 --output runs/evals/v2_1b_step126k_quick.json

  # Full official eval + Iso-MB comparison against a HuggingFace baseline:
  python scripts/eval_benchmarks.py \
      --checkpoint checkpoints/p4_1b_v2_colab/step_00126000/checkpoint.pt \
      --config configs/p4_1b_v2_maxspeed.yaml \
      --compare-baseline Qwen/Qwen2.5-0.5B \
      --output runs/evals/v2_1b_vs_qwen05b.json
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.infer_local import _build_primer_ids, _load_tokenizer, load_model_for_inference


AVAILABLE_TASKS = (
    "wikitext2",
    "fineweb_val",
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "winogrande",
)


@dataclass(frozen=True)
class MultipleChoiceExample:
    context: str
    choices: tuple[str, ...]
    label: int


def _safe_rel_or_basename(path_str: str | Path | None) -> str | None:
    """Return a repo-relative POSIX path when inside PROJECT_ROOT, else only the basename (zero-leak)."""
    if path_str is None:
        return None
    p = Path(path_str)
    try:
        rel = p.resolve().relative_to(PROJECT_ROOT.resolve())
        return rel.as_posix()
    except Exception:
        return p.name


def _clean_hellaswag_text(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


class EvalModelAdapter:
    """Uniform log-likelihood and sliding-window PPL interface for LMM and HF CausalLM models."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        device: torch.device,
        max_seq_len: int,
        is_hf_model: bool = False,
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        primer_ids: Sequence[int] = (),
        label: str = "model",
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_seq_len = int(max_seq_len)
        self.is_hf_model = bool(is_hf_model)
        self.autocast_dtype = autocast_dtype if device.type == "cuda" else None
        self.primer_ids = list(primer_ids)
        self.label = label
        self.meta = dict(meta or {})
        self.model.eval()

    def _forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        amp_ctx = (
            torch.amp.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
            if self.autocast_dtype is not None
            else nullcontext()
        )
        with torch.no_grad(), amp_ctx:
            if self.is_hf_model:
                out = self.model(input_ids=input_ids, use_cache=False)
                return out.logits
            out = self.model(input_ids=input_ids, return_logits=True)
            return out["logits"]

    def score_continuation(
        self,
        context_text: str,
        continuation_text: str,
    ) -> tuple[float, int]:
        """Compute exact FP32 sum of log-probabilities over continuation tokens given context."""
        ctx_ids = list(self.tokenizer.encode(context_text, add_special_tokens=False))
        full_ids = list(
            self.tokenizer.encode(context_text + continuation_text, add_special_tokens=False)
        )
        # Fallback if BPE merges the boundary token between context and continuation
        if len(full_ids) <= len(ctx_ids):
            cont_ids = list(self.tokenizer.encode(continuation_text, add_special_tokens=False))
            if not cont_ids:
                return 0.0, 0
            full_ids = ctx_ids + cont_ids
            cont_len = len(cont_ids)
        else:
            cont_len = len(full_ids) - len(ctx_ids)

        if self.primer_ids:
            full_ids = self.primer_ids + full_ids

        # Keep at least 1 prefix token + all continuation tokens within max_seq_len
        if len(full_ids) > self.max_seq_len:
            keep_cont = min(cont_len, self.max_seq_len - 1)
            full_ids = full_ids[-self.max_seq_len :]
            cont_len = keep_cont

        if len(full_ids) < 2 or cont_len < 1:
            return 0.0, 0

        inp = torch.tensor([full_ids], dtype=torch.long, device=self.device)
        logits = self._forward_logits(inp)[0]  # (T, V)
        # Position t predicts token t+1; continuation tokens occupy indices [T - cont_len, T)
        start_pred = len(full_ids) - cont_len - 1
        end_pred = len(full_ids) - 1
        pred_logits = logits[start_pred:end_pred, :].float()
        targets = inp[0, start_pred + 1 : end_pred + 1]
        log_probs = F.log_softmax(pred_logits, dim=-1)
        token_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return float(token_lps.sum().item()), int(targets.numel())

    def evaluate_sliding_window_ppl(
        self,
        token_ids: Sequence[int],
        *,
        stride: int | None = None,
    ) -> dict[str, float | int]:
        """Standard sliding-window perplexity scoring every target token exactly once."""
        ids = list(token_ids)
        if len(ids) < 2:
            raise ValueError("Need at least 2 tokens to compute sliding-window perplexity.")

        effective_window = max(2, self.max_seq_len - len(self.primer_ids))
        step_stride = effective_window // 2 if stride is None else max(1, min(int(stride), effective_window - 1))

        total_nll = 0.0
        total_tokens = 0
        prev_end = 0
        n_tokens = len(ids)

        for begin in range(0, n_tokens - 1, step_stride):
            end = min(begin + effective_window, n_tokens)
            trg_len = end - prev_end
            window_ids = ids[begin:end]
            if len(window_ids) < 2:
                break

            full_window = self.primer_ids + window_ids if self.primer_ids else window_ids
            inp = torch.tensor([full_window], dtype=torch.long, device=self.device)
            logits = self._forward_logits(inp)[0]  # (L, V)

            shift_logits = logits[:-1, :].float()
            shift_labels = inp[0, 1:].clone()
            # Mask primer and already-scored overlap tokens so every target is scored once
            mask_prefix = shift_labels.numel() - trg_len
            if begin == 0:
                # At begin==0, we can score all (len(window_ids) - 1) transitions
                mask_prefix = len(self.primer_ids)
            if mask_prefix > 0:
                shift_labels[:mask_prefix] = -100

            valid_mask = shift_labels != -100
            valid_count = int(valid_mask.sum().item())
            if valid_count > 0:
                nll_sum = float(
                    F.cross_entropy(
                        shift_logits,
                        shift_labels,
                        ignore_index=-100,
                        reduction="sum",
                    ).item()
                )
                total_nll += nll_sum
                total_tokens += valid_count

            prev_end = end
            if end >= n_tokens:
                break

        mean_nll = total_nll / max(1, total_tokens)
        ppl = math.exp(min(mean_nll, 80.0))
        return {
            "nll": round(mean_nll, 5),
            "ppl": round(ppl, 3),
            "tokens_scored": int(total_tokens),
            "window_len": int(effective_window),
            "stride": int(step_stride),
        }

    def evaluate_multiple_choice(
        self,
        examples: Sequence[MultipleChoiceExample],
        *,
        task_name: str = "mc",
    ) -> dict[str, Any]:
        """Score multiple-choice examples with both raw `acc` and byte-normalized `acc_norm`."""
        correct_raw = 0
        correct_norm = 0
        total = 0
        t0 = time.perf_counter()

        for ex in examples:
            raw_scores: list[float] = []
            norm_scores: list[float] = []
            for choice in ex.choices:
                lp_sum, _n_tok = self.score_continuation(ex.context, choice)
                byte_len = max(1, len(choice.strip().encode("utf-8")))
                raw_scores.append(lp_sum)
                norm_scores.append(lp_sum / float(byte_len))

            pred_raw = max(range(len(raw_scores)), key=lambda i: raw_scores[i])
            pred_norm = max(range(len(norm_scores)), key=lambda i: norm_scores[i])
            if pred_raw == ex.label:
                correct_raw += 1
            if pred_norm == ex.label:
                correct_norm += 1
            total += 1

        elapsed = time.perf_counter() - t0
        acc = correct_raw / max(1, total)
        acc_norm = correct_norm / max(1, total)
        stderr = math.sqrt(max(0.0, acc_norm * (1.0 - acc_norm)) / max(1, total))
        return {
            "task": task_name,
            "num_examples": int(total),
            "acc": round(acc * 100.0, 2),
            "acc_norm": round(acc_norm * 100.0, 2),
            "stderr_pct": round(stderr * 100.0, 2),
            "elapsed_s": round(elapsed, 2),
        }


def _load_wikitext2_tokens(tokenizer: Any, max_tokens: int = 0) -> list[int]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(row["text"] for row in ds if row.get("text", "").strip())
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if max_tokens > 0:
        ids = ids[:max_tokens]
    return ids


def _load_fineweb_val_tokens(tokenizer: Any, target_tokens: int = 204800) -> list[int]:
    from datasets import load_dataset

    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        split="train",
        streaming=True,
    )
    eos_id = int(tokenizer.eos_token_id)
    ids: list[int] = []
    for row in ds:
        txt = row.get("text", "")
        if not isinstance(txt, str) or not txt.strip():
            continue
        ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        ids.append(eos_id)
        if len(ids) >= target_tokens:
            break
    return ids[:target_tokens]


def _load_hellaswag(limit: int = 0) -> list[MultipleChoiceExample]:
    from datasets import load_dataset

    ds = load_dataset("Rowan/hellaswag", split="validation")
    out: list[MultipleChoiceExample] = []
    for row in ds:
        label_raw = row.get("label", "")
        if label_raw == "" or label_raw is None:
            continue
        ctx = _clean_hellaswag_text(f"{row['activity_label']}: {row['ctx_a']} {row['ctx_b'].capitalize()}")
        choices = tuple(" " + _clean_hellaswag_text(e) for e in row["endings"])
        out.append(MultipleChoiceExample(context=ctx, choices=choices, label=int(label_raw)))
        if limit > 0 and len(out) >= limit:
            break
    return out


def _load_arc(subset: str, limit: int = 0) -> list[MultipleChoiceExample]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", subset, split="test")
    out: list[MultipleChoiceExample] = []
    for row in ds:
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        ans = str(row["answerKey"])
        if ans not in labels:
            continue
        ctx = f"Question: {row['question'].strip()}\nAnswer:"
        choices = tuple(" " + t.strip() for t in texts)
        out.append(MultipleChoiceExample(context=ctx, choices=choices, label=labels.index(ans)))
        if limit > 0 and len(out) >= limit:
            break
    return out


def _load_piqa(limit: int = 0) -> list[MultipleChoiceExample]:
    from datasets import load_dataset

    ds = None
    last_exc: Exception | None = None
    for repo_name in ("baber/piqa", "ybisk/piqa"):
        try:
            ds = load_dataset(repo_name, split="validation")
            break
        except Exception as exc:
            last_exc = exc
    if ds is None:
        raise RuntimeError(f"Failed to load PIQA dataset: {last_exc}")
    out: list[MultipleChoiceExample] = []
    for row in ds:
        label = int(row["label"])
        if label not in (0, 1):
            continue
        ctx = f"Question: {row['goal'].strip()}\nAnswer:"
        choices = (" " + row["sol1"].strip(), " " + row["sol2"].strip())
        out.append(MultipleChoiceExample(context=ctx, choices=choices, label=label))
        if limit > 0 and len(out) >= limit:
            break
    return out


def _load_winogrande(limit: int = 0) -> list[MultipleChoiceExample]:
    from datasets import load_dataset

    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    out: list[MultipleChoiceExample] = []
    for row in ds:
        ans = str(row["answer"])
        if ans not in ("1", "2"):
            continue
        sentence = str(row["sentence"])
        idx = sentence.find("_")
        if idx < 0:
            continue
        prefix = sentence[:idx].rstrip()
        suffix = sentence[idx + 1 :]
        # Standard WinoGrande scoring: condition on prefix + candidate, score shared suffix!
        # Encoded as 2 choices by using the full continuation from the blank onward.
        c1 = (" " if prefix else "") + str(row["option1"]).strip() + suffix
        c2 = (" " if prefix else "") + str(row["option2"]).strip() + suffix
        out.append(MultipleChoiceExample(context=prefix, choices=(c1, c2), label=int(ans) - 1))
        if limit > 0 and len(out) >= limit:
            break
    return out


def _build_lmm_adapter(
    checkpoint_path: str,
    config_path: str | None,
    device: torch.device,
    *,
    primer_len: int = 0,
    max_seq_len_override: int | None = None,
) -> EvalModelAdapter:
    model, cfg, meta = load_model_for_inference(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        device=device,
        weight_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    tok = _load_tokenizer(cfg.data.tokenizer_name, expected_vocab=cfg.model.vocab_size)
    primer_ids = _build_primer_ids(tok, primer_len) if primer_len > 0 else []
    max_seq = int(max_seq_len_override) if max_seq_len_override else int(cfg.model.max_seq_len)
    param_info = model.parameter_breakdown() if hasattr(model, "parameter_breakdown") else {}
    q_stats = model.quantization_stats() if hasattr(model, "quantization_stats") else {}
    clean_meta = {
        "checkpoint": _safe_rel_or_basename(checkpoint_path),
        "config": _safe_rel_or_basename(config_path),
        "step": meta.get("step"),
        "tokens_seen": meta.get("tokens_seen"),
        "file_size_mb": meta.get("file_size_mb"),
        "packed": bool(meta.get("packed", False)),
        "total_params": param_info.get("total"),
        "virtual_total_params": q_stats.get("virtual_total_params"),
        "effective_bits_per_param": q_stats.get("effective_bits_per_param"),
        "primer_len": int(len(primer_ids)),
    }
    return EvalModelAdapter(
        model,
        tok,
        device=device,
        max_seq_len=max_seq,
        is_hf_model=False,
        autocast_dtype=torch.bfloat16 if device.type == "cuda" else None,
        primer_ids=primer_ids,
        label=f"LMM({clean_meta['checkpoint']})",
        meta=clean_meta,
    )


def _build_hf_adapter(
    hf_model_id: str,
    device: torch.device,
    *,
    max_seq_len: int = 1024,
) -> EvalModelAdapter:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_model_id, use_fast=True)
    tok.model_max_length = 10**9
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(hf_model_id, torch_dtype=dtype).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    est_bf16_mb = round(n_params * 2.0 / (1024.0**2), 2)
    est_q4_mb = round(n_params * 0.62 / (1024.0**2), 2)
    return EvalModelAdapter(
        model,
        tok,
        device=device,
        max_seq_len=max_seq_len,
        is_hf_model=True,
        autocast_dtype=torch.bfloat16 if device.type == "cuda" else None,
        label=f"HF({hf_model_id})",
        meta={
            "hf_model_id": hf_model_id,
            "total_params": int(n_params),
            "est_bf16_mb": est_bf16_mb,
            "est_q4_km_mb": est_q4_mb,
        },
    )


def run_task_suite(
    adapter: EvalModelAdapter,
    tasks: Sequence[str],
    *,
    limit: int = 0,
    ppl_tokens: int = 204800,
    stride: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for task in tasks:
        t0 = time.perf_counter()
        if task == "wikitext2":
            ids = _load_wikitext2_tokens(adapter.tokenizer, max_tokens=(limit * 512 if limit > 0 else 0))
            res = adapter.evaluate_sliding_window_ppl(ids, stride=stride)
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            results[task] = res
            if verbose:
                print(
                    f"  [{adapter.label}] {task:14s} | PPL={res['ppl']:8.3f} | "
                    f"NLL={res['nll']:.4f} | tok={res['tokens_scored']:,} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
        elif task == "fineweb_val":
            ids = _load_fineweb_val_tokens(
                adapter.tokenizer,
                target_tokens=min(ppl_tokens, limit * 512) if limit > 0 else ppl_tokens,
            )
            res = adapter.evaluate_sliding_window_ppl(ids, stride=stride)
            res["elapsed_s"] = round(time.perf_counter() - t0, 2)
            results[task] = res
            if verbose:
                print(
                    f"  [{adapter.label}] {task:14s} | PPL={res['ppl']:8.3f} | "
                    f"NLL={res['nll']:.4f} | tok={res['tokens_scored']:,} ({res['elapsed_s']:.1f}s)",
                    flush=True,
                )
        else:
            loader_map: dict[str, Callable[[], list[MultipleChoiceExample]]] = {
                "hellaswag": lambda: _load_hellaswag(limit=limit),
                "arc_easy": lambda: _load_arc("ARC-Easy", limit=limit),
                "arc_challenge": lambda: _load_arc("ARC-Challenge", limit=limit),
                "piqa": lambda: _load_piqa(limit=limit),
                "winogrande": lambda: _load_winogrande(limit=limit),
            }
            if task not in loader_map:
                raise ValueError(f"Unknown benchmark task '{task}'. Available: {AVAILABLE_TASKS}")
            examples = loader_map[task]()
            res = adapter.evaluate_multiple_choice(examples, task_name=task)
            results[task] = res
            if verbose:
                print(
                    f"  [{adapter.label}] {task:14s} | acc={res['acc']:5.2f}% | "
                    f"acc_norm={res['acc_norm']:5.2f}% ± {res['stderr_pct']:.2f}% "
                    f"(n={res['num_examples']}, {res['elapsed_s']:.1f}s)",
                    flush=True,
                )
    return results


def _print_summary_table(
    primary_label: str,
    primary_res: dict[str, Any],
    baseline_label: str | None = None,
    baseline_res: dict[str, Any] | None = None,
) -> None:
    print("\n=== Downstream Benchmark Summary ===")
    if baseline_res is not None and baseline_label is not None:
        print(f"| Task | {primary_label} | {baseline_label} | Delta |")
        print("|---|---:|---:|---:|")
    else:
        print(f"| Task | Metric | {primary_label} |")
        print("|---|---|---:|")

    for task, res in primary_res.items():
        if "ppl" in res:
            p_str = f"PPL {res['ppl']:.2f}"
            if baseline_res is not None and task in baseline_res:
                b_ppl = baseline_res[task]["ppl"]
                delta = res["ppl"] - b_ppl
                print(f"| `{task}` | {p_str} | PPL {b_ppl:.2f} | {delta:+.2f} |")
            else:
                print(f"| `{task}` | PPL | {res['ppl']:.2f} |")
        else:
            p_val = res["acc_norm"]
            if baseline_res is not None and task in baseline_res:
                b_val = baseline_res[task]["acc_norm"]
                delta = p_val - b_val
                print(f"| `{task}` | {p_val:.2f}% | {b_val:.2f}% | {delta:+.2f}% |")
            else:
                print(f"| `{task}` | acc_norm (acc) | {p_val:.2f}% ({res['acc']:.2f}%) |")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate LMM (v2/v3) checkpoints and optional HuggingFace baselines on standard benchmarks."
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to LMM checkpoint (.pt or .safetensors).")
    parser.add_argument("--config", type=str, default=None, help="YAML config path (required for unpacked .pt checkpoints).")
    parser.add_argument("--hf-model", type=str, default=None, help="Evaluate a HuggingFace causal LM directly instead of --checkpoint.")
    parser.add_argument("--compare-baseline", type=str, default=None, help="Optional HF baseline model ID to score identically alongside --checkpoint.")
    parser.add_argument(
        "--tasks",
        type=str,
        default="wikitext2,hellaswag,arc_easy,piqa,winogrande",
        help=f"Comma-separated tasks from {','.join(AVAILABLE_TASKS)}.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional per-task example cap (0 = full official split).")
    parser.add_argument("--ppl-tokens", type=int, default=204800, help="Held-out tokens for fineweb_val PPL.")
    parser.add_argument("--stride", type=int, default=None, help="Sliding-window stride for PPL tasks (default: max_seq_len // 2).")
    parser.add_argument("--max-seq-len", type=int, default=None, help="Optional max_seq_len override.")
    parser.add_argument("--primer-len", type=int, default=0, help="Optional MLA context primer length (0 for train_on_context=True / v3).")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path (e.g. runs/evals/v2_1b.json).")
    args = parser.parse_args()

    if args.checkpoint is None and args.hf_model is None:
        parser.error("Provide either --checkpoint or --hf-model.")

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in AVAILABLE_TASKS:
            parser.error(f"Unknown task '{t}'. Allowed: {AVAILABLE_TASKS}")

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"[Eval] Device={device_name} | Tasks={tasks} | Limit={args.limit or 'FULL'}", flush=True)

    if args.checkpoint is not None:
        primary = _build_lmm_adapter(
            args.checkpoint,
            args.config,
            device,
            primer_len=args.primer_len,
            max_seq_len_override=args.max_seq_len,
        )
    else:
        primary = _build_hf_adapter(
            args.hf_model,
            device,
            max_seq_len=args.max_seq_len or 1024,
        )

    primary_results = run_task_suite(
        primary,
        tasks,
        limit=args.limit,
        ppl_tokens=args.ppl_tokens,
        stride=args.stride,
    )

    baseline_meta: dict[str, Any] | None = None
    baseline_results: dict[str, Any] | None = None
    baseline_label: str | None = None
    if args.compare_baseline:
        # Free primary model VRAM before loading baseline on 12 GB GPUs
        del primary.model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        baseline = _build_hf_adapter(
            args.compare_baseline,
            device,
            max_seq_len=args.max_seq_len or primary.max_seq_len,
        )
        baseline_label = baseline.label
        baseline_meta = baseline.meta
        baseline_results = run_task_suite(
            baseline,
            tasks,
            limit=args.limit,
            ppl_tokens=args.ppl_tokens,
            stride=args.stride,
        )

    _print_summary_table(primary.label, primary_results, baseline_label, baseline_results)

    report = {
        "device": device_name,
        "tasks": tasks,
        "limit": int(args.limit),
        "primary": {
            "label": primary.label,
            "meta": primary.meta,
            "results": primary_results,
        },
    }
    if baseline_results is not None:
        report["baseline"] = {
            "label": baseline_label,
            "meta": baseline_meta,
            "results": baseline_results,
        }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[Saved] {_safe_rel_or_basename(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
