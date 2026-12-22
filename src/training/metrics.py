"""Compact baseline metrics logger (CSV, JSONL, and summary.json).

Produces small, versionable benchmark logs (< 50 KB) capturing Loss, Perplexity,
Tokens/sec, per-module gradient norms, VRAM, effective bitrate, and codebook utilization
for direct 1:1 comparisons across Milestone 2A and Milestone 2B experiments.
"""

from __future__ import annotations

import csv
import json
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


class BaselineMetricsLogger:
    """Writes per-step metrics to CSV/JSONL and a final run summary.json."""

    def __init__(
        self,
        output_dir: str | Path,
        run_name: str,
        write_csv: bool = True,
        write_jsonl: bool = True,
        append: bool = False,
    ) -> None:
        self.run_dir = Path(output_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.run_dir / "metrics.csv"
        self.jsonl_path = self.run_dir / "metrics.jsonl"
        self.summary_path = self.run_dir / "summary.json"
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
    ) -> Path:
        """Write final benchmark summary JSON for cross-run comparison."""
        losses = [r.loss for r in self._records]
        tps_list = [r.tokens_per_sec for r in self._records]
        # Exclude step 1 warmup spike when computing steady-state throughput if >= 3 steps logged
        steady_tps = tps_list[1:] if len(tps_list) >= 3 else tps_list

        summary: dict[str, Any] = {
            "run_name": run_name,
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
