"""CLI entry point for Milestone 1 local CUDA smoke test."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly via `python scripts/run_smoke_test.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.training.smoke_test import run_smoke_test


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Milestone 1 10M Hybrid Smoke Test.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/smoke_test.yaml",
        help="Path to versioned YAML config file.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"[Config] Loaded {args.config}")
    print(
        f"[Config] Precision: master={cfg.precision.master_dtype}, "
        f"autocast={cfg.precision.autocast_dtype} (enabled={cfg.precision.use_autocast})"
    )
    print(
        f"[Config] Modules: BitLinear={cfg.model.bitlinear.mode}, "
        f"Engram layers={list(cfg.model.engram.layer_indices)} (ngrams={list(cfg.model.engram.ngram_orders)}), "
        f"Mamba backend={cfg.model.mamba_adapter.backend}, Optimizer={cfg.training.optimizer}"
    )

    report = run_smoke_test(cfg)

    print("\n=== Milestone 1 Smoke Test PASSED ===")
    print(f"Device:                  {report.device}")
    print(f"Total Parameters:        {report.param_counts['total']:,} (~{report.param_counts['total']/1e6:.2f}M)")
    print(f"  - BitLinear:           {report.param_counts['bitlinear']:,}")
    print(f"  - EngramTable:         {report.param_counts['engram']:,}")
    print(f"  - MambaContextAdapter: {report.param_counts['mamba_adapter']:,}")
    print(f"  - Embeddings + Head:   {report.param_counts['embeddings_and_head']:,}")
    print(
        f"Overfit Loss Drop:       {report.initial_loss:.4f} -> {report.final_loss:.4f} "
        f"(delta = -{report.loss_drop:.4f})"
    )
    print("Final Step Grad Norms:  ", {k: round(v, 5) for k, v in report.module_grad_norms.items()})
    print("Master Weight Deltas:   ", {k: round(v, 5) for k, v in report.module_param_deltas.items()})
    print(f"Peak Allocated VRAM:     {report.peak_vram_mb:.2f} MiB")
    print(f"Steady-State VRAM Drift: {report.steady_vram_drift_mb:+.2f} MiB")
    print(f"Max Checkpoints on Disk: {report.max_checkpoints_on_disk} (limit={cfg.checkpoint.save_total_limit})")
    print(f"Checkpoint Resume Check: {report.resume_verified}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
