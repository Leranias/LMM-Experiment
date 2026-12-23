"""Dry-run model size & parameter breakdown inspector (no training, no dataset download).

Reports exact stored parameters, virtual capacity, BF16 size (2 bytes/param), and packed
inference weight size (accounting for 1.58-bit / 0.25-bit ternary packing where enabled).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_train_config
from src.model import HybridBitMambaEngramModel


def inspect_config(config_path: str, local_ssm_dryrun: bool = False) -> None:
    cfg = load_train_config(config_path)
    model_cfg = cfg.model

    if local_ssm_dryrun and model_cfg.mamba_adapter.enabled and model_cfg.mamba_adapter.backend == "mamba_ssm":
        # PurePyTorchMambaBlock has identical parameter shapes/counts to mamba_ssm.Mamba
        model_cfg = replace(
            model_cfg,
            mamba_adapter=replace(model_cfg.mamba_adapter, backend="pytorch_ssm"),
        )
        print(f"[Dry-Run Note] Using pytorch_ssm parameter-equivalent shapes locally for {config_path}")

    model = HybridBitMambaEngramModel(model_cfg)
    counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()

    total_params = counts["total"]
    bf16_mb_decimal = (total_params * 2) / 1e6
    bf16_mib_binary = (total_params * 2) / (1024**2)

    # Packed inference weight size: quantized linear weights at 2-bit/ternary-weight (or theoretical eff_bits),
    # all non-quantized weights (embeddings, engram, mamba, norms) in BF16 (2 bytes/param).
    non_linear_params = total_params - counts["bitlinear"]
    if model_cfg.bitlinear.enabled:
        packed_linear_bytes_2bit = counts["bitlinear"] * 2 / 8.0
        packed_linear_bytes_exact = int(q_stats["virtual_linear_params"]) * float(q_stats["effective_bits_per_param"]) / 8.0
        packed_mb_2bit = (non_linear_params * 2 + packed_linear_bytes_2bit) / 1e6
        packed_mb_exact = (non_linear_params * 2 + packed_linear_bytes_exact) / 1e6
    else:
        packed_mb_2bit = bf16_mb_decimal
        packed_mb_exact = bf16_mb_decimal

    print(f"\n=== Dry-Run Inspection: {config_path} ===")
    print(f"Run Name:                {cfg.logging.run_name}")
    print(f"Architecture Backend:    {model_cfg.backend}")
    print(f"Linear Mode:             {q_stats['mode']} (bitlinear.enabled={model_cfg.bitlinear.enabled})")
    print(f"Engram Enabled:          {model_cfg.engram.enabled}")
    print(f"Mamba Enabled:           {model_cfg.mamba_adapter.enabled} (config backend={cfg.model.mamba_adapter.backend})")
    if q_stats.get("mla_kv_cache_reduction_pct") is not None:
        print(f"MLA KV-Cache Savings:    {q_stats['mla_kv_cache_reduction_pct']:.2f}% vs. full MHA")
    print(f"Grad Checkpointing:      {cfg.training.gradient_checkpointing}")
    print(f"Total Stored Params:     {total_params:,} ({total_params / 1e6:.3f}M)")
    print(f"  - Embeddings & Head:   {counts['embeddings_and_head']:,} ({counts['embeddings_and_head'] / 1e6:.3f}M)")
    print(f"  - Transformer Linear:  {counts['bitlinear']:,} ({counts['bitlinear'] / 1e6:.3f}M)")
    print(f"  - Engram Table:        {counts['engram']:,} ({counts['engram'] / 1e6:.3f}M)")
    print(f"  - Mamba Adapter:       {counts['mamba_adapter']:,} ({counts['mamba_adapter'] / 1e6:.3f}M)")
    print(f"  - Norms / Other:       {counts['other']:,}")
    print(f"Virtual Total Capacity:  {int(q_stats['virtual_total_params']):,} ({int(q_stats['virtual_total_params']) / 1e6:.3f}M)")
    print(f"Effective Bit/Param:     {q_stats['effective_bits_per_param']:.4f}")
    print(f"Pure BF16 Size (2 B/p):  {bf16_mb_decimal:.2f} MB ({bf16_mib_binary:.2f} MiB)")
    if model_cfg.bitlinear.enabled:
        print(f"Packed Size (2b/tern):   {packed_mb_2bit:.2f} MB (theoretical 1.585b: {packed_mb_exact:.2f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect exact parameter counts and BF16/packed MB sizes.")
    parser.add_argument("--config", type=str, nargs="+", required=True, help="YAML config path(s).")
    parser.add_argument(
        "--local-ssm-dryrun",
        action="store_true",
        help="Use parameter-equivalent pytorch_ssm shapes on Windows when inspecting mamba_ssm configs.",
    )
    args = parser.parse_args()

    for path in args.config:
        inspect_config(path, local_ssm_dryrun=args.local_ssm_dryrun)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
