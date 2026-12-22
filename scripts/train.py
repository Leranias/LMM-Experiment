"""CLI entry point for Milestone 2+ streaming training (Local & Colab)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_train_config
from src.training.trainer import train_streaming


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run streaming training (Qwen 1-Bit + Mamba + Engram)."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to versioned YAML training config (e.g. configs/m2_local_stream.yaml).",
    )
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    print(f"[Config] Loaded {args.config}")
    print(
        f"[Config] Precision: master={cfg.precision.master_dtype}, "
        f"autocast={cfg.precision.autocast_dtype} (enabled={cfg.precision.use_autocast})"
    )
    print(
        f"[Config] Backend={cfg.model.mamba_adapter.backend} | "
        f"Optimizer={cfg.training.optimizer} | BitLinear={cfg.model.bitlinear.mode} | "
        f"save_total_limit={cfg.checkpoint.save_total_limit}"
    )

    result = train_streaming(cfg, verbose=True)

    print("\n=== Training Run Complete ===")
    print(f"Device:                  {result.device_name}")
    print(f"Steps:                   {result.start_step} -> {result.end_step}")
    if result.initial_loss is not None and result.final_loss is not None:
        print(
            f"Loss:                    {result.initial_loss:.4f} -> {result.final_loss:.4f} "
            f"(delta = {result.final_loss - result.initial_loss:+.4f})"
        )
    if result.mean_tokens_per_sec is not None:
        print(f"Steady Tokens/sec:       {result.mean_tokens_per_sec:,.1f}")
    print(f"Total Tokens Seen:       {result.total_tokens_seen:,}")
    print(f"Peak Allocated VRAM:     {result.peak_vram_mb:.2f} MiB")
    print(f"Max Checkpoints on Disk: {result.max_checkpoints_on_disk} (limit={cfg.checkpoint.save_total_limit})")
    print(f"Metrics CSV:             {result.metrics_csv_path}")
    print(f"Summary JSON:            {result.summary_json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
