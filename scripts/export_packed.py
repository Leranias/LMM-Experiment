"""Export a trained MLA + LowRankBitLinear + Engram checkpoint to a lossless 2-bit packed inference file.

Packs all BitLinear (1.58-bit / 1-bit) and LowRankBitLinear weights into true 2-bit uint8 tensors
(4 ternary weights {-1, 0, +1} per byte) plus FP32 absmean scales, strips optimizer/scheduler states,
and optionally quantizes (bf16 / int8 / int4) or CPU-offloads the Engram embedding tables.

Examples:
  # Default lossless 2-bit linear + BF16 Engram (.safetensors)
  python scripts/export_packed.py ^
    --checkpoint checkpoints/checkpoint.pt ^
    --config configs/p3b_1b_l4_tier2.yaml ^
    --output checkpoints/1b_40k_packed_bf16.safetensors

  # Ultra-low VRAM: 2-bit linear + int8 Engram + CPU offload (.pt)
  python scripts/export_packed.py ^
    --checkpoint checkpoints/checkpoint.pt ^
    --config configs/p3b_1b_l4_tier2.yaml ^
    --engram-dtype int8 --engram-device cpu ^
    --output checkpoints/1b_40k_packed_engram_int8_cpu.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TrainExperimentConfig, load_train_config, parse_train_config
from src.model import HybridBitMambaEngramModel
from src.model.packed import (
    EmbedDtype,
    EngramDevice,
    EngramDtype,
    LinearPackMode,
    pack_model_for_inference,
    save_packed_checkpoint,
)
from src.training.checkpoint import _strip_compiled_prefix

DEFAULT_CHECKPOINT = "checkpoints/checkpoint.pt"
DEFAULT_CONFIG = "configs/p3b_1b_l4_tier2.yaml"


def _resolve_non_packed_dtype(name: str) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported non-packed dtype '{name}'. Choose from bf16, fp16, fp32.")
    return mapping[name]


def export_packed_checkpoint(
    checkpoint_path: str | Path,
    config_path: str | Path,
    output_path: str | Path,
    *,
    linear_pack_mode: LinearPackMode = "2bit",
    embed_dtype: EmbedDtype = "bf16",
    engram_dtype: EngramDtype = "bf16",
    engram_device: EngramDevice = "cuda",
    non_packed_dtype: str = "bf16",
    include_mtp: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    ckpt_file = Path(checkpoint_path)
    if ckpt_file.is_dir():
        ckpt_file = ckpt_file / "checkpoint.pt"
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {ckpt_file}")

    src_size_mb = ckpt_file.stat().st_size / (1024.0**2)
    t0 = time.perf_counter()

    import yaml

    raw_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if isinstance(raw_cfg, dict) and "data" not in raw_cfg and "sft" in raw_cfg:
        sft = raw_cfg["sft"]
        src0 = (sft.get("sources") or [{}])[0]
        raw_cfg = dict(raw_cfg)
        raw_cfg["data"] = {
            "dataset_name": src0.get("dataset_name", "HuggingFaceTB/smoltalk2"),
            "dataset_config": src0.get("dataset_config"),
            "split": src0.get("split", "train"),
            "text_column": "messages",
            "tokenizer_name": sft["tokenizer_name"],
            "streaming": True,
            "shuffle_buffer_size": int(sft.get("shuffle_buffer_size", 1000)),
            "context_len": 1,
            "target_len": max(2, int(sft.get("seq_len", 1024)) - 1),
        }
        cfg: TrainExperimentConfig = parse_train_config(raw_cfg)
    else:
        cfg = load_train_config(config_path)
    payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    state_dict = _strip_compiled_prefix(payload["model_state_dict"])

    # Instantiate on meta -> empty CPU so we don't pay redundant random init time on 1B params
    with torch.device("meta"):
        model = HybridBitMambaEngramModel(cfg.model)
    model = model.to_empty(device="cpu")
    from src.model.packed import _reinit_non_persistent_buffers

    _reinit_non_persistent_buffers(model)

    # Align model param dtypes with checkpoint tensors before loading (avoids 2x FP32 RAM spike)
    for name, param in model.named_parameters():
        if name in state_dict:
            param.data = torch.empty_like(state_dict[name], device="cpu")
    model.load_state_dict(state_dict, strict=True)
    del state_dict

    if cfg.model.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight

    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()

    dtype_obj = _resolve_non_packed_dtype(non_packed_dtype)
    pack_meta = pack_model_for_inference(
        model,
        linear_pack_mode=linear_pack_mode,
        embed_dtype=embed_dtype,
        engram_dtype=engram_dtype,
        engram_device=engram_device,
        non_packed_dtype=dtype_obj,
    )
    t_pack = time.perf_counter() - t1

    mtp_head_sd: dict[str, torch.Tensor] | None = None
    if include_mtp:
        aux_sd = payload.get("aux_modules_state_dict")
        if isinstance(aux_sd, dict) and isinstance(aux_sd.get("mtp_t2_head"), dict):
            mtp_head_sd = {
                k: (v.detach().to(device="cpu", dtype=dtype_obj) if v.is_floating_point() else v.detach().cpu())
                for k, v in _strip_compiled_prefix(aux_sd["mtp_t2_head"]).items()
            }
        else:
            raise ValueError(
                "--include-mtp was requested, but checkpoint has no aux_modules_state_dict['mtp_t2_head']."
            )

    source_meta = {
        "step": payload.get("step"),
        "extra_state": payload.get("extra_state", {}),
        "source_file": ckpt_file.name,
        "source_size_mb": round(src_size_mb, 2),
    }
    del payload

    t2 = time.perf_counter()
    saved_path = save_packed_checkpoint(
        model,
        cfg,
        output_path,
        pack_meta=pack_meta,
        source_meta=source_meta,
        mtp_head_state_dict=mtp_head_sd,
    )
    t_save = time.perf_counter() - t2
    dst_size_mb = saved_path.stat().st_size / (1024.0**2)
    compression_ratio = src_size_mb / max(dst_size_mb, 1e-6)

    result = {
        "output_path": str(saved_path),
        "source_size_mb": round(src_size_mb, 2),
        "packed_size_mb": round(dst_size_mb, 2),
        "compression_ratio": round(compression_ratio, 2),
        "pack_meta": pack_meta,
        "source_meta": source_meta,
        "timing_sec": {
            "load": round(t_load, 2),
            "pack": round(t_pack, 2),
            "save": round(t_save, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
    }

    if verbose:
        print(f"[Export] Source: {ckpt_file} ({src_size_mb:,.1f} MiB, step={source_meta['step']})")
        print(f"[Export] Output: {saved_path} ({dst_size_mb:,.1f} MiB, {compression_ratio:.2f}x smaller)")
        print(
            f"[Packed] BitLinear={pack_meta['bitlinear_packed']} | "
            f"LowRankBitLinear={pack_meta['lowrank_packed']} | "
            f"EngramTables={pack_meta['engram_tables_packed']} "
            f"(dtype={pack_meta['engram_dtype']}, device={pack_meta['engram_device']})"
        )
        print(
            f"[Sizes]  Linear 2-bit: {pack_meta['packed_linear_mb']:.1f} MiB | "
            f"Engram emb: {pack_meta['engram_emb_mb']:.1f} MiB | "
            f"Other ({pack_meta['non_packed_dtype']}): {pack_meta['other_params_mb']:.1f} MiB | "
            f"Est. RAM/VRAM: {pack_meta['total_estimated_mb']:.1f} MiB"
        )
        print(
            f"[Time]   load={t_load:.1f}s | pack={t_pack:.1f}s | save={t_save:.1f}s | "
            f"total={result['timing_sec']['total']:.1f}s"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a trained checkpoint to a lossless 2-bit packed inference file (.safetensors or .pt)."
    )
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="Input training checkpoint .pt.")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="Matching YAML model config.")
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/1b_40k_packed_2bit.safetensors",
        help="Destination path (.safetensors or .pt).",
    )
    parser.add_argument(
        "--linear-pack-mode",
        type=str,
        choices=("2bit", "base3"),
        default="2bit",
        help="Ternary linear packing: '2bit' (4 trits/B) or lossless 'base3' (5 trits/B = 1.60 b/w, -20%% linear size).",
    )
    parser.add_argument(
        "--embed-dtype",
        type=str,
        choices=("bf16", "int8_g64"),
        default="bf16",
        help="Tied embed_tokens/lm_head storage: 'bf16' or Track 4E Tier-1 sweet spot 'int8_g64' (-47%% size, +0.14%% PPL).",
    )
    parser.add_argument(
        "--include-mtp",
        action="store_true",
        help="Opt-in: embed trained aux_modules_state_dict['mtp_t2_head'] for lossless --speculative-mtp decoding (omitted = 0 B overhead).",
    )
    parser.add_argument(
        "--engram-dtype",
        type=str,
        choices=("bf16", "int8", "int4"),
        default="bf16",
        help="Storage dtype for the Engram embedding tables.",
    )
    parser.add_argument(
        "--engram-device",
        type=str,
        choices=("cuda", "cpu"),
        default="cuda",
        help="Default runtime device for Engram embedding tables (cpu = zero-VRAM offload).",
    )
    parser.add_argument(
        "--non-packed-dtype",
        type=str,
        choices=("bf16", "fp16", "fp32"),
        default="bf16",
        help="Storage dtype for embeddings, norms, k_rope, and Engram projections.",
    )
    args = parser.parse_args()

    export_packed_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        output_path=args.output,
        linear_pack_mode=args.linear_pack_mode,
        embed_dtype=args.embed_dtype,
        engram_dtype=args.engram_dtype,
        engram_device=args.engram_device,
        non_packed_dtype=args.non_packed_dtype,
        include_mtp=args.include_mtp,
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
