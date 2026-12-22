"""Unit tests for BaselineMetricsLogger (CSV, JSONL, summary.json, and resume append)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.training.metrics import BaselineMetricsLogger, CSV_FIELDNAMES, StepMetrics


def _sample_metric(step: int, loss: float) -> StepMetrics:
    return StepMetrics(
        step=step,
        loss=loss,
        ppl=100.0 / step,
        lr=1e-3,
        grad_norm_total=1.5,
        grad_norm_bitlinear=1.0,
        grad_norm_engram=0.3,
        grad_norm_mamba=0.2,
        step_time_sec=0.5,
        tokens_per_sec=3000.0,
        target_tokens_per_sec=2000.0,
        total_tokens_seen=step * 1500,
        vram_allocated_mb=512.0,
        vram_peak_mb=640.0,
    )


def test_metrics_logger_writes_csv_jsonl_and_summary(tmp_path: Path) -> None:
    logger = BaselineMetricsLogger(tmp_path, run_name="test_run", write_csv=True, write_jsonl=True)
    logger.log_step(_sample_metric(1, 9.5))
    logger.log_step(_sample_metric(2, 8.2))
    logger.log_step(_sample_metric(3, 7.1))

    summary_path = logger.write_summary(
        run_name="test_run",
        device_name="MockGPU",
        config_dict={"seed": 42},
        param_counts={"total": 1000},
        total_tokens_seen=4500,
        peak_vram_mb=640.0,
    )

    with logger.csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert list(rows[0].keys()) == CSV_FIELDNAMES
    assert float(rows[-1]["loss"]) == 7.1

    jsonl_lines = logger.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 3
    assert json.loads(jsonl_lines[0])["step"] == 1

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["initial_loss"] == 9.5
    assert summary["final_loss"] == 7.1
    assert summary["min_loss"] == 7.1
    assert summary["total_tokens_seen"] == 4500
    assert summary["peak_vram_mb"] == 640.0


def test_metrics_logger_append_preserves_previous_rows(tmp_path: Path) -> None:
    logger1 = BaselineMetricsLogger(tmp_path, run_name="resumed_run", append=False)
    logger1.log_step(_sample_metric(1, 9.0))
    logger1.log_step(_sample_metric(2, 8.0))

    logger2 = BaselineMetricsLogger(tmp_path, run_name="resumed_run", append=True)
    logger2.log_step(_sample_metric(3, 7.0))

    with logger2.csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step"]) for r in rows] == [1, 2, 3]
