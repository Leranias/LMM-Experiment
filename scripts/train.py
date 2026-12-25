"""CLI entry point for Milestone 2+ & Milestone 3 streaming training (Local, Colab, RunPod)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_train_config
from src.training.trainer import train_streaming


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run streaming training (LowRankBitLinear/BitLinear + Mamba + Engram)."
    )
    parser.add_argument(
        "--config",
        type=str,
        nargs="+",
        required=True,
        help="One or more paths to versioned YAML training configs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint in checkpoint.dir (Model, Optimizer, Scheduler, Stream, RNG).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional override for checkpoint directory (e.g. Google Drive or RunPod volume).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional override for baseline metrics output directory.",
    )
    parser.add_argument(
        "--timestamped",
        action="store_true",
        help="Enable chronological run folder & metric filenames (YYYY-MM-DD_HH-MM_<run>_<GPU>_<prec>).",
    )
    parser.add_argument(
        "--stop-at-step",
        type=int,
        default=None,
        help="Optional step to stop early while preserving the full config LR schedule (for resume testing).",
    )
    args = parser.parse_args()

    for idx, config_path in enumerate(args.config, start=1):
        if len(args.config) > 1:
            print(f"\n================ [{idx}/{len(args.config)}] {config_path} ================")

        cfg = load_train_config(config_path)

        # Apply explicit user-supplied operational CLI flags (never silent hyperparameter changes)
        if args.resume or args.checkpoint_dir is not None:
            cfg = replace(
                cfg,
                checkpoint=replace(
                    cfg.checkpoint,
                    resume_from_checkpoint=(
                        True if args.resume else cfg.checkpoint.resume_from_checkpoint
                    ),
                    dir=(
                        args.checkpoint_dir
                        if args.checkpoint_dir is not None
                        else cfg.checkpoint.dir
                    ),
                ),
            )
        if args.output_dir is not None or args.timestamped:
            cfg = replace(
                cfg,
                logging=replace(
                    cfg.logging,
                    output_dir=(
                        args.output_dir
                        if args.output_dir is not None
                        else cfg.logging.output_dir
                    ),
                    timestamped_naming=(
                        True if args.timestamped else cfg.logging.timestamped_naming
                    ),
                ),
            )

        print(f"[Config] Loaded {config_path}")
        print(
            f"[Config] Precision: master={cfg.precision.master_dtype} "
            f"(SR={cfg.precision.stochastic_rounding}, opt_state={cfg.precision.optimizer_state_dtype}, "
            f"block_size={cfg.precision.optimizer_state_block_size}, "
            f"m_sr={cfg.precision.optimizer_state_stochastic_rounding}), "
            f"autocast={cfg.precision.autocast_dtype} (enabled={cfg.precision.use_autocast})"
        )
        print(
            f"[Config] Arch={cfg.model.backend} | Mamba={cfg.model.mamba_adapter.backend} | "
            f"Optimizer={cfg.training.optimizer} | BitLinear={cfg.model.bitlinear.mode} "
            f"(RankAlign={cfg.model.bitlinear.rank_align}, "
            f"NoDoubleNorm={cfg.model.bitlinear.skip_redundant_double_norm}, "
            f"Int8MM={cfg.model.bitlinear.selective_int8_mm}) | "
            f"Engram={cfg.model.engram.enabled} | GradCkpt={cfg.training.gradient_checkpointing} "
            f"(CkptRatio={cfg.training.gradient_checkpointing_ratio:.2f}) | "
            f"ChunkedCE={cfg.training.use_chunked_cross_entropy} "
            f"(csz={cfg.training.chunked_ce_chunk_size}) | "
            f"CompileMode={cfg.training.compile_mode} | "
            f"Resume={cfg.checkpoint.resume_from_checkpoint} | save_total_limit={cfg.checkpoint.save_total_limit}"
        )

        result = train_streaming(cfg, stop_at_step=args.stop_at_step, verbose=True)

        print("\n=== Training Run Complete ===")
        print(f"Device:                  {result.device_name}")
        print(f"Steps:                   {result.start_step} -> {result.end_step} (target max_steps={cfg.training.max_steps})")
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

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
