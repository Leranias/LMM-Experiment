"""Compact baseline metrics logger (CSV, JSONL, and summary.json).

Produces small, versionable benchmark logs (< 50 KB) capturing Loss, Perplexity,
Tokens/sec, per-module gradient norms, VRAM, effective bitrate, and codebook utilization
for direct 1:1 comparisons across Milestone 2A and Milestone 2B experiments.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CSV_FIELDNAMES = [
    "step",
    "loss",
    "ppl",
    "lr",
    "grad_norm_total",
    "grad_norm_bitlinear",
    "grad_norm_engram",
    "grad_norm_mamba",
    "step_time_sec",
    "tokens_per_sec",
    "target_tokens_per_sec",
    "total_tokens_seen",
    "vram_allocated_mb",
    "vram_peak_mb",
    "aux_loss",
    "codebook_active_mean",
    "codebook_utilization_pct",
    "codebook_dead_resets",
]


@dataclass(frozen=True)
class StepMetrics:
    step: int
    loss: float
    ppl: float
    lr: float
    grad_norm_total: float
    grad_norm_bitlinear: float
    grad_norm_engram: float
    grad_norm_mamba: float
    step_time_sec: float
    tokens_per_sec: float
    target_tokens_per_sec: float
    total_tokens_seen: int
    vram_allocated_mb: float
    vram_peak_mb: float
    aux_loss: float | None = None
    codebook_active_mean: float | None = None
    codebook_utilization_pct: float | None = None
    codebook_dead_resets: int | None = None


def get_git_commit_hash() -> str:
    """Return short HEAD commit hash if available, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _sanitize_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip())
    return cleaned.strip("-") or "run"


def short_gpu_tag(device_name: str) -> str:
    """Convert verbose CUDA/CPU device strings into concise, filesystem-safe GPU tags."""
    raw = device_name.strip()
    upper = raw.upper()
    if not raw or upper == "CPU":
        return "CPU"
    # Known accelerators in exact priority order
    patterns: tuple[tuple[str, str], ...] = (
        (r"RTX\s*PRO\s*6000", "RTXPRO6000"),
        (r"RTX\s*5090", "RTX5090"),
        (r"RTX\s*4090", "RTX4090"),
        (r"RTX\s*3090", "RTX3090"),
        (r"RTX\s*3060\s*TI", "RTX3060Ti"),
        (r"RTX\s*3060", "RTX3060"),
        (r"\bB200\b", "B200"),
        (r"\bH200\b", "H200"),
        (r"\bH100\b", "H100"),
        (r"\bA100\b", "A100"),
        (r"\bL40S\b", "L40S"),
        (r"\bL40\b", "L40"),
        (r"\bL4\b", "L4"),
        (r"\bT4\b", "T4"),
        (r"\bV100\b", "V100"),
    )
    for pat, tag in patterns:
        if re.search(pat, upper):
            return tag
    # General fallback: strip vendor/edition boilerplate and keep compact alphanumeric token
    stripped = re.sub(
        r"\b(NVIDIA|GEFORCE|TESLA|QUADRO|LAPTOP|GPU|SERVER|WORKSTATION|EDITION|PCIE|SXM\d*|HBM\d*|MAX-Q|BLACKWELL)\b",
        "",
        upper,
    )
    compact = re.sub(r"[^A-Z0-9]+", "", stripped)
    return compact[:16] if compact else "GPU"


def build_precision_tag(
    *,
    master_dtype: str,
    optimizer_state_dtype: str = "fp32",
    matmul_backend: str | None = None,
    optimizer: str | None = None,
    in_backward_step: bool = False,
    engram_cpu_offload: bool = False,
) -> str:
    """Build a compact precision/optimizer/backend slug (e.g. 'bf16-int8-auto')."""
    parts = [master_dtype.lower()]
    if master_dtype.lower() in ("bf16", "fp8_e4m3"):
        parts.append(optimizer_state_dtype.lower())
    elif optimizer:
        parts.append(optimizer.lower())
    if matmul_backend:
        parts.append(matmul_backend.lower())
    if in_backward_step:
        parts.append("lomo")
    if engram_cpu_offload:
        parts.append("cpueng")
    return _sanitize_slug("-".join(parts))


def build_timestamped_run_id(
    run_name: str,
    device_name: str,
    precision_tag: str | None = None,
    *,
    now: datetime | None = None,
) -> str:
    """Build a chronologically sortable, self-describing run ID for folders and metric files.

    Example: `2026-12-25_10-30_p4_1b_v2_maxspeed_L4_bf16-int8-auto`
    """
    ts = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M")
    parts = [ts, _sanitize_slug(run_name), short_gpu_tag(device_name)]
    if precision_tag:
        parts.append(_sanitize_slug(precision_tag))
    return "_".join(parts)


class BaselineMetricsLogger:
    """Writes per-step metrics to CSV/JSONL and a final run summary.json."""

    def __init__(
        self,
        output_dir: str | Path,
        run_name: str,
        write_csv: bool = True,
        write_jsonl: bool = True,
        append: bool = False,
        file_prefix: str | None = None,
    ) -> None:
        self.run_dir = Path(output_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{_sanitize_slug(file_prefix)}_" if file_prefix else ""
        self.csv_path = self.run_dir / f"{prefix}metrics.csv"
        self.jsonl_path = self.run_dir / f"{prefix}metrics.jsonl"
        self.summary_path = self.run_dir / f"{prefix}summary.json"
        self.write_csv = write_csv
        self.write_jsonl = write_jsonl
        self._records: list[StepMetrics] = []

        if self.write_csv:
            if not append or not self.csv_path.exists():
                with self.csv_path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
                    writer.writeheader()

        if self.write_jsonl and not append:
            self.jsonl_path.write_text("", encoding="utf-8")

    def log_step(self, metrics: StepMetrics) -> None:
        """Append one step's metrics to disk immediately (crash-safe)."""
        self._records.append(metrics)
        row = asdict(metrics)

        if self.write_csv:
            with self.csv_path.open("a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
                writer.writerow(row)

        if self.write_jsonl:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    def write_summary(
        self,
        *,
        run_name: str,
        device_name: str,
        config_dict: dict[str, Any],
        param_counts: dict[str, int],
        total_tokens_seen: int,
        peak_vram_mb: float,
        quantization_stats: dict[str, Any] | None = None,
        generated_samples: dict[str, Any] | None = None,
        run_id: str | None = None,
        base_run_name: str | None = None,
    ) -> Path:
        """Write final benchmark summary JSON for cross-run comparison."""
        losses = [r.loss for r in self._records]
        tps_list = [r.tokens_per_sec for r in self._records]
        # Exclude step 1 warmup spike when computing steady-state throughput if >= 3 steps logged
        steady_tps = tps_list[1:] if len(tps_list) >= 3 else tps_list

        summary: dict[str, Any] = {
            "run_name": run_name,
            "run_id": run_id or run_name,
            "base_run_name": base_run_name or run_name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit_hash(),
            "device_name": device_name,
            "steps_logged": len(self._records),
            "last_step": self._records[-1].step if self._records else 0,
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "min_loss": min(losses) if losses else None,
            "mean_loss_last_10": (
                sum(losses[-10:]) / len(losses[-10:]) if losses else None
            ),
            "mean_tokens_per_sec": (
                sum(steady_tps) / len(steady_tps) if steady_tps else None
            ),
            "peak_vram_mb": peak_vram_mb,
            "total_tokens_seen": total_tokens_seen,
            "param_counts": param_counts,
            "quantization_stats": quantization_stats,
            "generated_samples": generated_samples,
            "config": config_dict,
        }
        self.summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        return self.summary_path
