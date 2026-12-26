"""Streaming training loop for Milestone 2A (Local RTX 3060 & Colab GPU).

Enforces all AGENTS.md invariants:
- FP32 master weights + BF16 autocast (verified before and after steps).
- Zero silent fallbacks (missing CUDA, mamba_ssm, or bitsandbytes fails hard).
- Streaming dataset only (streaming=True).
- Hard checkpoint limit save_total_limit <= 2 with seamless resume_from_checkpoint.
- Clean baseline logging (Loss, PPL, Tokens/sec, VRAM) for Milestone 2B comparisons.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.config import TrainExperimentConfig
from src.data.streaming import (
    PackedWindowStream,
    PrefetchWindowStream,
    TokenizerLike,
    build_doc_causal_attn_mask,
    build_packed_pretrain_labels,
    load_qwen_tokenizer,
    open_streaming_text_source,
)
from src.model.chunked_ce import resolve_chunked_ce_chunk_size
from src.model.cuda_kernels import cuda_kernels_cache_info, sm80_int8_gemm_available
from src.model.triton_kernels import supports_fp8_matmul
from src.model.hybrid_model import (
    HybridMLATransformer,
    QUANTIZED_LINEAR_PROJ_NAMES,
    build_mla_context_primer_ids,
)
from src.training.aux_losses import (
    LightweightMTPHead,
    compute_entity_contrastive_nce_loss,
    compute_mtp_t2_loss,
)
from src.training.checkpoint import CheckpointManager, unwrap_model
from src.training.low_precision_optim import BF16MasterAdamW, estimate_static_bytes_per_param
from src.training.low_vram_modes import (
    FP8E4M3MasterEngine,
    PureGPULOMOOptimizer,
    TrainableCPUOffloadEngram,
    offload_engram_tables_to_cpu,
)
from src.training.metrics import (
    BaselineMetricsLogger,
    StepMetrics,
    build_precision_tag,
    build_timestamped_run_id,
)
from src.training.normuon_optim import (
    NorMuonInt8SR,
    estimate_hybrid_muon_bytes_per_param,
    partition_muon_parameters,
)


@dataclass
class TrainRunResult:
    device_name: str
    start_step: int
    end_step: int
    initial_loss: float | None
    final_loss: float | None
    mean_tokens_per_sec: float | None
    peak_vram_mb: float
    total_tokens_seen: int
    max_checkpoints_on_disk: int
    metrics_csv_path: Path
    summary_json_path: Path


def _resolve_device(requested_device: str) -> tuple[torch.device, str]:
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Config requested training.device='{requested_device}', but CUDA is not available. "
            "Refusing silent fallback to CPU per AGENTS.md."
        )
    device = torch.device(requested_device)
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        return device, torch.cuda.get_device_name(idx)
    return device, "cpu"


def _build_optimizer(
    model: nn.Module,
    cfg: TrainExperimentConfig,
    *,
    device: torch.device | None = None,
    extra_adamw_params: list[nn.Parameter] | None = None,
) -> torch.optim.Optimizer:
    opt_name = cfg.training.optimizer
    in_backward_step = bool(getattr(cfg.training, "in_backward_step", False))
    lomo_per_param_clip = float(getattr(cfg.training, "lomo_per_param_clip", 0.35))

    if opt_name == "normuon_int8_sr":
        if cfg.precision.master_dtype != "bf16":
            raise RuntimeError(
                f"NorMuonInt8SR requires BF16 master weights, got '{cfg.precision.master_dtype}'."
            )
        muon_params, adamw_params = partition_muon_parameters(
            model, extra_adamw_params=extra_adamw_params
        )
        return NorMuonInt8SR(
            muon_params,
            adamw_params,
            lr=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            betas=cfg.training.betas,
            stochastic_rounding=cfg.precision.stochastic_rounding,
            momentum_dtype="int8",
            momentum_block_size=cfg.precision.optimizer_state_block_size,
            momentum_stochastic_rounding=cfg.precision.optimizer_state_stochastic_rounding,
            normuon=True,
            adamw_state_dtype=cfg.precision.optimizer_state_dtype,  # type: ignore[arg-type]
            adamw_state_block_size=cfg.precision.optimizer_state_block_size,
            adamw_state_stochastic_rounding=cfg.precision.optimizer_state_stochastic_rounding,
            adamw_compile_step=cfg.training.torch_compile,
            fast_muon_step=True,
            compile_muon_step=cfg.training.compile_muon_step,
            sr_seed=None,
        )

    all_params = list(model.parameters()) + (list(extra_adamw_params) if extra_adamw_params else [])

    if cfg.precision.master_dtype == "fp8_e4m3":
        if opt_name not in ("adamw", "adamw_fused"):
            raise RuntimeError(
                f"FP8 E4M3 master weights require optimizer 'adamw' or 'adamw_fused', got '{opt_name}'."
            )
        target_dev = device if device is not None else next(model.parameters()).device
        return FP8E4M3MasterEngine(
            model,
            device=target_dev,
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            block_size=cfg.precision.optimizer_state_block_size,
            in_backward_step=in_backward_step,
            per_param_clip=lomo_per_param_clip,
            sr_seed=cfg.seed,
        )

    if in_backward_step:
        if cfg.precision.master_dtype != "bf16":
            raise RuntimeError(
                f"PureGPULOMOOptimizer requires BF16 master weights, got '{cfg.precision.master_dtype}'."
            )
        if opt_name not in ("adamw", "adamw_fused"):
            raise RuntimeError(
                f"PureGPULOMOOptimizer requires optimizer 'adamw' or 'adamw_fused', got '{opt_name}'."
            )
        return PureGPULOMOOptimizer(
            model.named_parameters(),
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            state_dtype=cfg.precision.optimizer_state_dtype,  # type: ignore[arg-type]
            block_size=cfg.precision.optimizer_state_block_size,
            per_param_clip=lomo_per_param_clip,
            stochastic_rounding=cfg.precision.stochastic_rounding,
            state_stochastic_rounding=cfg.precision.optimizer_state_stochastic_rounding,
            sr_seed=cfg.seed,
        )

    if cfg.precision.master_dtype == "bf16":
        if opt_name not in ("adamw", "adamw_fused"):
            raise RuntimeError(
                f"BF16 master weights require optimizer 'adamw' or 'adamw_fused', got '{opt_name}'."
            )
        return BF16MasterAdamW(
            all_params,
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            stochastic_rounding=cfg.precision.stochastic_rounding,
            state_dtype=cfg.precision.optimizer_state_dtype,  # type: ignore[arg-type]
            state_block_size=cfg.precision.optimizer_state_block_size,
            state_stochastic_rounding=cfg.precision.optimizer_state_stochastic_rounding,
            compile_step=cfg.training.torch_compile,
        )

    if opt_name == "adamw":
        return torch.optim.AdamW(
            all_params,
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
        )
    if opt_name == "adamw_fused":
        first_param = next(iter(all_params), None)
        if first_param is None or not first_param.is_cuda:
            raise RuntimeError(
                "Config requested training.optimizer='adamw_fused', which requires CUDA tensors. "
                "Refusing silent fallback per AGENTS.md."
            )
        return torch.optim.AdamW(
            all_params,
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            fused=True,
        )
    if opt_name == "adamw8bit":
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Config requested training.optimizer='adamw8bit', but 'bitsandbytes' is not "
                "installed in this environment. Refusing silent fallback per AGENTS.md."
            ) from exc
        return bnb.optim.AdamW8bit(
            all_params,
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer '{opt_name}'.")


def _build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: TrainExperimentConfig
) -> torch.optim.lr_scheduler.LambdaLR:
    max_steps = cfg.training.max_steps
    warmup = cfg.training.warmup_steps
    min_ratio = cfg.training.min_learning_rate / max(cfg.training.learning_rate, 1e-12)
    schedule = cfg.training.lr_schedule

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if schedule == "constant" or max_steps <= warmup:
            return 1.0
        progress = min(1.0, max(0.0, (step - warmup) / float(max(1, max_steps - warmup))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _classify_param(name: str) -> str:
    if "engram" in name:
        return "engram"
    if "mamba_adapter" in name:
        return "mamba_adapter"
    if any(k in name for k in QUANTIZED_LINEAR_PROJ_NAMES):
        return "bitlinear"
    return "other"


def _check_and_clip_grads(
    model: nn.Module,
    max_norm: float,
    *,
    compute_module_breakdown: bool = False,
    extra_scalars: list[torch.Tensor] | None = None,
    extra_sq_norm: float = 0.0,
    extra_named_params: list[tuple[str, nn.Parameter]] | None = None,
) -> dict[str, Any]:
    """Fused 1-sync gradient finiteness check, norm measurement, extra scalar readout, and clipping.

    Packs gradient total norm + optional loss/aux scalars (+ per-tensor norms on logging steps)
    into a SINGLE CPU-GPU sync per step (1 `.tolist()` call instead of 2-3 separate stalls),
    leaving `torch._foreach_mul_` fully asynchronous and falling back to per-layer inspection
    ONLY if total_norm is non-finite (NaN/Inf).
    """
    names: list[str] | None = [] if compute_module_breakdown else None
    grads: list[torch.Tensor] = []
    if names is not None:
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                names.append(name)
                grads.append(param.grad)
        if extra_named_params:
            for name, param in extra_named_params:
                if param.requires_grad and param.grad is not None:
                    names.append(name)
                    grads.append(param.grad)
    else:
        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                grads.append(param.grad)
        if extra_named_params:
            for _name, param in extra_named_params:
                if param.requires_grad and param.grad is not None:
                    grads.append(param.grad)

    if not grads:
        if extra_scalars:
            extra_vals = [
                float(v)
                for v in torch.stack([t.to(torch.float32).reshape(()) for t in extra_scalars])
                .cpu()
                .tolist()
            ]
        else:
            extra_vals = []
        total_norm = math.sqrt(max(0.0, extra_sq_norm))
        clip_coef = (
            max_norm / (total_norm + 1e-6)
            if (max_norm > 0.0 and total_norm > max_norm)
            else 1.0
        )
        return {
            "total": total_norm,
            "bitlinear": 0.0,
            "engram": 0.0,
            "mamba_adapter": 0.0,
            "extra_scalars": extra_vals,
            "clip_coef": clip_coef,
        }

    # Single fused multi-tensor CUDA kernel computing exact FP32 L2 norm for every gradient tensor
    per_tensor_norms = torch._foreach_norm(grads, 2.0, dtype=torch.float32)
    norms_fp32 = torch.stack(per_tensor_norms)
    total_norm_t = torch.linalg.vector_norm(norms_fp32, ord=2.0)

    # Single CPU-GPU sync per step combining total_norm + extra_scalars + optional breakdown norms
    n_extra = len(extra_scalars) if extra_scalars else 0
    if compute_module_breakdown:
        parts = [total_norm_t.reshape(1)]
        if extra_scalars:
            parts.append(torch.stack([t.to(torch.float32).reshape(()) for t in extra_scalars]))
        parts.append(norms_fp32)
        synced = torch.cat(parts, dim=0).cpu().tolist()
        gpu_norm = float(synced[0])
        extra_vals = [float(v) for v in synced[1 : 1 + n_extra]]
        per_tensor_norm_vals = synced[1 + n_extra :]
    elif extra_scalars:
        sync_vec = torch.stack([total_norm_t] + [t.to(torch.float32).reshape(()) for t in extra_scalars])
        synced = sync_vec.cpu().tolist()
        gpu_norm = float(synced[0])
        extra_vals = [float(v) for v in synced[1:]]
        per_tensor_norm_vals = []
    else:
        gpu_norm = float(total_norm_t.item())
        extra_vals = []
        per_tensor_norm_vals = []

    total_norm = (
        math.sqrt(gpu_norm * gpu_norm + extra_sq_norm)
        if (extra_sq_norm > 0.0 and math.isfinite(gpu_norm))
        else gpu_norm
    )

    if not math.isfinite(total_norm):
        bad = [
            name
            for name, param in model.named_parameters()
            if param.requires_grad and param.grad is not None and not torch.isfinite(param.grad).all()
        ]
        if extra_named_params:
            bad.extend(
                name
                for name, param in extra_named_params
                if param.requires_grad
                and param.grad is not None
                and not torch.isfinite(param.grad).all()
            )
        raise RuntimeError(
            f"Non-finite (NaN/Inf) gradients detected in {len(bad)} layers: {bad[:10]}. "
            "Aborting without modifying config per AGENTS.md."
        )

    clip_coef = 1.0
    if max_norm > 0.0:
        cand_coef = max_norm / (total_norm + 1e-6)
        if cand_coef < 1.0:
            clip_coef = cand_coef
            torch._foreach_mul_(grads, clip_coef)

    if not compute_module_breakdown:
        return {
            "total": total_norm,
            "bitlinear": 0.0,
            "engram": 0.0,
            "mamba_adapter": 0.0,
            "extra_scalars": extra_vals,
            "clip_coef": clip_coef,
        }

    assert names is not None
    sq: dict[str, float] = {"bitlinear": 0.0, "engram": 0.0, "mamba_adapter": 0.0, "other": 0.0}
    for name, n_val in zip(names, per_tensor_norm_vals):
        sq[_classify_param(name)] += n_val * n_val
    return {
        "total": total_norm,
        "bitlinear": sq["bitlinear"] ** 0.5,
        "engram": sq["engram"] ** 0.5,
        "mamba_adapter": sq["mamba_adapter"] ** 0.5,
        "extra_scalars": extra_vals,
        "clip_coef": clip_coef,
    }


def train_streaming(
    cfg: TrainExperimentConfig,
    *,
    tokenizer_override: TokenizerLike | None = None,
    records_override: Iterable[dict[str, Any]] | None = None,
    stop_at_step: int | None = None,
    verbose: bool = True,
) -> TrainRunResult:
    """Run streaming training with checkpoint rotation and structured baseline logging."""
    torch.manual_seed(cfg.seed)
    device, device_name = _resolve_device(cfg.training.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    expected_master = cfg.precision.torch_master_dtype()
    cpu_engrams: list[TrainableCPUOffloadEngram] = []
    if cfg.model.engram.offload_to_cpu:
        # Build on CPU first so large Engram tables stay strictly in host RAM and never spike GPU VRAM.
        raw_model = HybridMLATransformer(cfg.model)
        if expected_master != torch.float32:
            for param in raw_model.parameters():
                param.data = param.data.to(dtype=expected_master)
        cpu_engrams = offload_engram_tables_to_cpu(raw_model)
        raw_model = raw_model.to(device=device)
    else:
        raw_model = HybridMLATransformer(cfg.model).to(device=device)
        if expected_master != torch.float32:
            # Cast trainable master weights to expected_master while preserving int64 hash tables,
            # FP32 RoPE tables, FP32 EMA accumulators, and tied embedding/LM-head parameter identity.
            for param in raw_model.parameters():
                param.data = param.data.to(dtype=expected_master)
    ckpt_layers = raw_model.set_gradient_checkpointing(
        cfg.training.gradient_checkpointing,
        ratio=cfg.training.gradient_checkpointing_ratio,
        mode=cfg.training.gradient_checkpointing_mode,
    )
    liger_active = raw_model.set_liger_cross_entropy(cfg.training.use_liger_cross_entropy)
    raw_model.set_chunked_cross_entropy(
        cfg.training.use_chunked_cross_entropy,
        chunk_size=cfg.training.chunked_ce_chunk_size,
    )
    mtp_head: LightweightMTPHead | None = None
    aux_modules: dict[str, nn.Module] = {}
    extra_named_params: list[tuple[str, nn.Parameter]] = []
    if cfg.training.mtp_t2_weight > 0.0:
        mtp_head = LightweightMTPHead(
            hidden_size=cfg.model.hidden_size, rms_norm_eps=cfg.model.rms_norm_eps
        ).to(device=device)
        if expected_master != torch.float32:
            for param in mtp_head.parameters():
                param.data = param.data.to(dtype=expected_master)
        aux_modules["mtp_t2_head"] = mtp_head
        extra_named_params.extend(
            (f"mtp_t2_head.{n}", p) for n, p in mtp_head.named_parameters()
        )

    for name, param in raw_model.named_parameters():
        if param.dtype != expected_master:
            raise AssertionError(
                f"Master weight dtype violation on '{name}': {param.dtype} != {expected_master}"
            )
    for name, param in extra_named_params:
        if param.dtype != expected_master:
            raise AssertionError(
                f"Master weight dtype violation on '{name}': {param.dtype} != {expected_master}"
            )

    optimizer = _build_optimizer(
        raw_model,
        cfg,
        device=device,
        extra_adamw_params=[p for _, p in extra_named_params] if extra_named_params else None,
    )
    if isinstance(optimizer, FP8E4M3MasterEngine):
        optimizer.verify_fp8_invariants()
    scheduler = _build_scheduler(optimizer, cfg)
    ckpt_mgr = CheckpointManager(
        checkpoint_dir=cfg.checkpoint.dir,
        save_total_limit=cfg.checkpoint.save_total_limit,
    )

    start_step = 0
    total_tokens_seen = 0
    windows_consumed = 0
    docs_consumed = 0
    resumed_log_run_id: str | None = None
    resumed_stream_state: dict[str, Any] | None = None
    optimizer_switched_on_resume = False

    if cfg.checkpoint.resume_from_checkpoint:
        latest = ckpt_mgr.latest_checkpoint()
        if latest is not None:
            load_map_location: str | torch.device = (
                "cpu" if cfg.model.engram.offload_to_cpu else device
            )
            payload = ckpt_mgr.load(
                model=raw_model,
                optimizer=optimizer,
                scheduler=scheduler,
                checkpoint_path=latest,
                map_location=load_map_location,
                aux_modules=aux_modules if aux_modules else None,
                allow_optimizer_switch=cfg.checkpoint.allow_optimizer_switch,
                allow_new_aux_modules=cfg.checkpoint.allow_new_aux_modules,
            )
            start_step = int(payload["step"])
            optimizer_switched_on_resume = bool(payload.get("_optimizer_switched", False))
            extra = payload.get("extra_state", {})
            total_tokens_seen = int(extra.get("total_tokens_seen", 0))
            windows_consumed = int(extra.get("windows_consumed", 0))
            docs_consumed = int(extra.get("docs_consumed", 0))
            raw_ss = extra.get("stream_state_dict")
            if isinstance(raw_ss, dict):
                resumed_stream_state = raw_ss
            if extra.get("log_run_id"):
                resumed_log_run_id = str(extra["log_run_id"])
            if verbose:
                switch_msg = (
                    f" | OPT_SWITCH=True (fresh momentum + "
                    f"{cfg.checkpoint.optimizer_switch_warmup_steps}-step LR micro-ramp)"
                    if optimizer_switched_on_resume
                    else ""
                )
                stream_msg = (
                    " | stream=shard_state_dict"
                    if resumed_stream_state is not None
                    else " | stream=legacy_skip_docs"
                )
                print(
                    f"[Resume] Loaded checkpoint {latest} (step={start_step}, "
                    f"tokens_seen={total_tokens_seen:,}, docs_consumed={docs_consumed:,})"
                    f"{switch_msg}{stream_msg}"
                )
        elif verbose:
            print(f"[Resume] No checkpoint found in {cfg.checkpoint.dir}; starting fresh at step 0.")

    compiled_submodules = 0
    compile_mode_desc = "off"
    uses_cudagraphs = False
    if cfg.training.torch_compile:
        cmode = cfg.training.compile_mode
        if cmode == "regional":
            compiled_blocks = raw_model.enable_regional_compile(dynamic=False)
            compile_active = compiled_blocks > 0
            compile_mode_desc = f"regional(blocks={compiled_blocks}), dynamic=False"
            model: nn.Module = raw_model
        elif cmode == "regional_cudagraphs":
            compiled_blocks = raw_model.enable_regional_compile(
                dynamic=False, mode="reduce-overhead"
            )
            compile_active = compiled_blocks > 0
            uses_cudagraphs = compile_active and device.type == "cuda"
            compile_mode_desc = (
                f"regional_cudagraphs(blocks={compiled_blocks}, mode=reduce-overhead), dynamic=False"
            )
            model = raw_model
        elif cmode == "max_autotune_no_cudagraphs":
            compiled_blocks = raw_model.enable_regional_compile(
                dynamic=False, mode="max-autotune-no-cudagraphs"
            )
            compile_active = compiled_blocks > 0
            compile_mode_desc = (
                f"max_autotune_no_cudagraphs(blocks={compiled_blocks}), dynamic=False"
            )
            model = raw_model
        elif cmode == "reduce_overhead":
            if cfg.model.backend == "mla":
                model = torch.compile(
                    raw_model, fullgraph=False, dynamic=False, mode="reduce-overhead"
                )  # type: ignore[assignment]
                compile_active = True
                uses_cudagraphs = device.type == "cuda"
                compile_mode_desc = "full_model_mla(mode=reduce-overhead), dynamic=False"
            else:
                compiled_blocks = raw_model.enable_regional_compile(
                    dynamic=False, mode="reduce-overhead"
                )
                compile_active = compiled_blocks > 0
                uses_cudagraphs = compile_active and device.type == "cuda"
                compile_mode_desc = (
                    f"regional_reduce_overhead(blocks={compiled_blocks}), dynamic=False"
                )
                model = raw_model
        elif cfg.model.backend == "mla":
            # MLA has zero mamba_ssm custom C++ kernel graph breaks, so full-model static compile works cleanly
            model = torch.compile(raw_model, fullgraph=False, dynamic=False)  # type: ignore[assignment]
            compile_active = True
            compile_mode_desc = "full_model_mla, dynamic=False"
        else:
            compiled_submodules = raw_model.compile_quantized_modules(dynamic=False)
            compile_active = compiled_submodules > 0
            compile_mode_desc = f"submodules={compiled_submodules}, dynamic=False"
            model = raw_model
    else:
        compile_active = False
        model = raw_model

    # Load tokenizer & streaming source (injectable for offline unit tests)
    tokenizer = (
        tokenizer_override
        if tokenizer_override is not None
        else load_qwen_tokenizer(cfg.data.tokenizer_name, expected_min_vocab=cfg.model.vocab_size)
    )
    prefetch_stream: PrefetchWindowStream | None = None
    if records_override is not None:
        records = records_override
        raw_stream = PackedWindowStream(
            records=records,
            tokenizer=tokenizer,
            text_column=cfg.data.text_column,
            context_len=cfg.data.context_len,
            target_len=cfg.data.target_len,
            batch_size=cfg.training.batch_size,
            skip_docs=0 if resumed_stream_state is not None else docs_consumed,
            skip_windows=(
                0
                if (resumed_stream_state is not None or docs_consumed > 0)
                else windows_consumed
            ),
            stream_state=resumed_stream_state,
        )
        stream: PackedWindowStream | PrefetchWindowStream = raw_stream
    else:
        records = open_streaming_text_source(
            cfg.data,
            seed=cfg.seed,
            skip_docs=docs_consumed,
            stream_state=resumed_stream_state,
        )
        raw_stream = PackedWindowStream(
            records=records,
            tokenizer=tokenizer,
            text_column=cfg.data.text_column,
            context_len=cfg.data.context_len,
            target_len=cfg.data.target_len,
            batch_size=cfg.training.batch_size,
            already_skipped_docs=docs_consumed,
            stream_state=resumed_stream_state,
            records_already_restored=(resumed_stream_state is not None),
        )
        prefetch_stream = PrefetchWindowStream(
            raw_stream,
            prefetch_batches=4,
            pin_memory=(device.type == "cuda"),
        )
        stream = prefetch_stream

    effective_end_step = (
        min(cfg.training.max_steps, stop_at_step)
        if stop_at_step is not None
        else cfg.training.max_steps
    )

    if cfg.logging.timestamped_naming:
        if resumed_log_run_id:
            active_run_id = resumed_log_run_id
        else:
            prec_tag = build_precision_tag(
                master_dtype=cfg.precision.master_dtype,
                optimizer_state_dtype=cfg.precision.optimizer_state_dtype,
                matmul_backend=cfg.model.bitlinear.matmul_backend,
                optimizer=cfg.training.optimizer,
                in_backward_step=cfg.training.in_backward_step,
                engram_cpu_offload=cfg.model.engram.offload_to_cpu,
            )
            active_run_id = build_timestamped_run_id(
                cfg.logging.run_name, device_name, prec_tag
            )
        log_file_prefix: str | None = active_run_id
    else:
        active_run_id = cfg.logging.run_name
        log_file_prefix = None

    logger = BaselineMetricsLogger(
        output_dir=cfg.logging.output_dir,
        run_name=active_run_id,
        write_csv=cfg.logging.write_csv,
        write_jsonl=cfg.logging.write_jsonl,
        append=(start_step > 0),
        file_prefix=log_file_prefix,
    )
    if verbose and cfg.logging.timestamped_naming:
        print(f"[Log] RunID={active_run_id} | Metrics={logger.csv_path}")

    param_counts = raw_model.parameter_breakdown()
    init_q_stats = raw_model.quantization_stats()
    if verbose:
        print(
            f"[Model] Device={device_name} | Total Params={param_counts['total']:,} "
            f"(Linear={param_counts['bitlinear']:,}, Engram={param_counts['engram']:,}, "
            f"Mamba={param_counts['mamba_adapter']:,}, Emb/Head={param_counts['embeddings_and_head']:,})"
        )
        print(
            f"[Quant] Mode={init_q_stats['mode']} | EffBits={init_q_stats['effective_bits_per_param']:.4f} "
            f"| AmortBits={init_q_stats['amortized_bits_per_param']:.4f} "
            f"| VirtualTotal={init_q_stats['virtual_total_params']:,} "
            f"| GradCkpt={cfg.training.gradient_checkpointing} "
            f"| Engram={'ON' if cfg.model.engram.enabled else 'OFF'}"
        )
        if isinstance(optimizer, NorMuonInt8SR):
            muon_bpp_info = estimate_hybrid_muon_bytes_per_param(
                raw_model,
                momentum_dtype="int8",
                normuon=True,
                adamw_state_dtype=cfg.precision.optimizer_state_dtype,
                block_size=cfg.precision.optimizer_state_block_size,
                extra_adamw_params=[p for _, p in extra_named_params] if extra_named_params else None,
            )
            static_bpp = muon_bpp_info["overall_bytes_per_param"]
        else:
            static_bpp = estimate_static_bytes_per_param(
                master_dtype=cfg.precision.master_dtype,
                optimizer=cfg.training.optimizer,
                optimizer_state_dtype=cfg.precision.optimizer_state_dtype,
                optimizer_state_block_size=cfg.precision.optimizer_state_block_size,
                in_backward_step=cfg.training.in_backward_step,
            )
        if isinstance(optimizer, NorMuonInt8SR):
            opt_label = (
                f"NorMuonInt8SR(sr={cfg.precision.stochastic_rounding}, "
                f"state={cfg.precision.optimizer_state_dtype}+mSR, bs={cfg.precision.optimizer_state_block_size}, "
                f"fast=True, compile_muon={optimizer.compile_muon_step_active}"
                + (
                    f"[{optimizer.compile_muon_step_fallback_reason}]"
                    if not optimizer.compile_muon_step_active
                    and optimizer.compile_muon_step_fallback_reason
                    else ""
                )
                + ")"
            )
        elif isinstance(optimizer, FP8E4M3MasterEngine):
            opt_label = (
                f"FP8E4M3MasterEngine(sr=True, state=int4+mSR, bs={cfg.precision.optimizer_state_block_size}, "
                f"lomo={cfg.training.in_backward_step})"
            )
        elif isinstance(optimizer, PureGPULOMOOptimizer):
            opt_label = (
                f"PureGPULOMOOptimizer(sr={cfg.precision.stochastic_rounding}, "
                f"state={cfg.precision.optimizer_state_dtype}, bs={cfg.precision.optimizer_state_block_size}, "
                f"m_sr={cfg.precision.optimizer_state_stochastic_rounding}, clip={cfg.training.lomo_per_param_clip})"
            )
        elif isinstance(optimizer, BF16MasterAdamW):
            opt_label = (
                f"BF16MasterAdamW(sr={cfg.precision.stochastic_rounding}, "
                f"state={cfg.precision.optimizer_state_dtype}, bs={cfg.precision.optimizer_state_block_size}, "
                f"m_sr={cfg.precision.optimizer_state_stochastic_rounding}, compile={optimizer.compile_step_active})"
            )
        else:
            opt_label = cfg.training.optimizer
        if cfg.training.use_chunked_cross_entropy and cfg.training.chunked_ce_chunk_size == "auto":
            ce_tokens = cfg.training.batch_size * (
                (cfg.data.context_len + cfg.data.target_len - 1)
                if cfg.data.train_on_context
                else (cfg.data.target_len - 1)
            )
            ce_dtype = (
                cfg.precision.torch_autocast_dtype()
                if cfg.precision.use_autocast
                else expected_master
            )
            resolved_ce_csz = resolve_chunked_ce_chunk_size(
                "auto",
                n_tokens=ce_tokens,
                vocab_size=cfg.model.vocab_size,
                device=device,
                dtype=ce_dtype,
            )
            chunked_ce_csz_label = f"auto->{resolved_ce_csz}"
        else:
            chunked_ce_csz_label = str(cfg.training.chunked_ce_chunk_size)
        print(
            f"[Speed] Arch={cfg.model.backend} | Master={cfg.precision.master_dtype} "
            f"(SR={cfg.precision.stochastic_rounding}, {static_bpp:.2f} B/param static) | "
            f"Opt={opt_label} | InBackwardLOMO={cfg.training.in_backward_step} | "
            f"EngramCPUOffload={cfg.model.engram.offload_to_cpu} | "
            f"LigerCE={liger_active} (req={cfg.training.use_liger_cross_entropy}) | "
            f"ChunkedCE={cfg.training.use_chunked_cross_entropy}(csz={chunked_ce_csz_label}) | "
            f"CkptRatio={cfg.training.gradient_checkpointing_ratio:.2f}({len(ckpt_layers)}/{cfg.model.num_layers}) | "
            f"Compile={compile_active} (CompileMode={cfg.training.compile_mode}, {compile_mode_desc}) | "
            f"Prefetch={prefetch_stream is not None} | "
            f"SM80FusedINT8(fwd={cfg.model.bitlinear.cutlass_int8_epilogue_fwd}, "
            f"bwd_dx={cfg.model.bitlinear.cutlass_int8_backward_dx}, "
            f"ready={sm80_int8_gemm_available(device)}) | "
            f"FP8(backend={cfg.model.bitlinear.matmul_backend}, "
            f"bwd={cfg.model.bitlinear.fp8_backward}, "
            f"grad={cfg.model.bitlinear.fp8_grad_dtype}, "
            f"fast_accum={cfg.model.bitlinear.fp8_fast_accum}, "
            f"hw_ready={supports_fp8_matmul(device)}) | "
            f"MatmulPrec={torch.get_float32_matmul_precision()} | "
            f"MTP_t2={cfg.training.mtp_t2_weight} | "
            f"EntityNCE={cfg.training.entity_contrastive_weight} | "
            f"ValueRes={cfg.model.mla.value_residual if cfg.model.mla is not None else False}"
        )
        if device.type == "cuda":
            cinfo = cuda_kernels_cache_info()
            if cinfo.get("lib_path"):
                print(
                    f"[CudaCache] arch={cinfo.get('arch_tag')} | hit={cinfo.get('cache_hit')} | "
                    f"load_ms={cinfo.get('load_time_ms')} | dir={cinfo.get('cache_dir')}"
                )
        if cfg.data.dataset_mix:
            total_mix_w = sum(it.weight for it in cfg.data.dataset_mix)
            mix_desc = " + ".join(
                f"{100.0 * it.weight / total_mix_w:.0f}% {it.dataset_name}"
                + (f"({it.dataset_config})" if it.dataset_config else "")
                for it in cfg.data.dataset_mix
            )
            dataset_label = f"MIX[{mix_desc}]"
        else:
            dataset_label = cfg.data.dataset_name
        print(
            f"[Data] Dataset={dataset_label} (streaming={cfg.data.streaming}) | "
            f"Tokenizer={cfg.data.tokenizer_name} | window={cfg.data.context_len}+{cfg.data.target_len} | "
            f"train_on_context={cfg.data.train_on_context} | "
            f"mask_doc_boundaries={cfg.data.mask_doc_boundaries} | "
            f"reset_attn_at_eos={cfg.data.reset_attention_at_eos}"
        )

    use_amp = cfg.precision.use_autocast
    autocast_dtype = cfg.precision.torch_autocast_dtype()
    train_on_ctx = bool(cfg.data.train_on_context)
    eos_id_int = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else -1
    tokens_per_micro_total = cfg.training.batch_size * (cfg.data.context_len + cfg.data.target_len)
    tokens_per_micro_target = cfg.training.batch_size * (
        (cfg.data.context_len + cfg.data.target_len - 1)
        if train_on_ctx
        else (cfg.data.target_len - 1)
    )
    tokens_per_step_total = tokens_per_micro_total * cfg.training.grad_accum_steps
    tokens_per_step_target = tokens_per_micro_target * cfg.training.grad_accum_steps

    max_ckpts_seen = len(ckpt_mgr.list_checkpoints())
    step_losses: list[float] = []
    step_tps: list[float] = []
    peak_vram_mb = 0.0

    if uses_cudagraphs and not cfg.training.in_backward_step:
        # Pre-allocate persistent .grad buffers so AccumulateGrad never aliases CUDAGraph
        # static output pools across GA >= 2 microbatches.
        for param in raw_model.parameters():
            if param.requires_grad and param.grad is None:
                param.grad = torch.zeros_like(param)
        for _name, param in extra_named_params:
            if param.requires_grad and param.grad is None:
                param.grad = torch.zeros_like(param)

    cache_compute_dtype = autocast_dtype if use_amp else expected_master
    need_aux_hidden = (mtp_head is not None) or (cfg.training.entity_contrastive_weight > 0.0)
    switch_ramp_steps = int(cfg.checkpoint.optimizer_switch_warmup_steps)

    model.train()
    if mtp_head is not None:
        mtp_head.train()
    try:
        for step in range(start_step + 1, effective_end_step + 1):
            t0 = time.perf_counter()
            is_log_step = (
                step == 1
                or step == start_step + 1
                or step % cfg.logging.log_every_steps == 0
                or step == effective_end_step
            )
            if isinstance(optimizer, (PureGPULOMOOptimizer, FP8E4M3MasterEngine)):
                optimizer.begin_step()
            if not cfg.training.in_backward_step:
                optimizer.zero_grad(set_to_none=not uses_cudagraphs)
            for eng in cpu_engrams:
                eng.clear_pending_grads()

            if cfg.model.bitlinear.cache_quantized_weights:
                raw_model.refresh_quantized_weight_cache(
                    compute_dtype=cache_compute_dtype,
                    enable_compiled_cache=True,
                )

            loss_accum_t = torch.zeros((), device=device, dtype=torch.float32)
            aux_accum_t: torch.Tensor | None = None
            inv_accum = 1.0 / float(cfg.training.grad_accum_steps)

            for _ in range(cfg.training.grad_accum_steps):
                if uses_cudagraphs:
                    torch.compiler.cudagraph_mark_step_begin()
                amp_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
                    if use_amp
                    else nullcontext()
                )
                if train_on_ctx:
                    full_ids = stream.next_packed_window(device)
                    with amp_ctx:
                        full_labels = build_packed_pretrain_labels(
                            full_ids,
                            eos_id_int,
                            mask_doc_boundaries=cfg.data.mask_doc_boundaries,
                        )
                        doc_mask = (
                            build_doc_causal_attn_mask(full_ids, eos_id_int)
                            if cfg.data.reset_attention_at_eos
                            else None
                        )
                        out = model(
                            input_ids=full_ids,
                            context_ids=None,
                            labels=full_labels,
                            return_logits=False,
                            attn_mask=doc_mask,
                            return_aux_hidden=need_aux_hidden,
                        )
                        aux_input_ids = full_ids
                        aux_labels = full_labels
                else:
                    context_ids, target_ids = stream.next_batch(device)
                    with amp_ctx:
                        use_ctx = (
                            context_ids
                            if (cfg.model.backend == "mla" or cfg.model.mamba_adapter.enabled)
                            else None
                        )
                        out = model(
                            input_ids=target_ids,
                            context_ids=use_ctx,
                            labels=target_ids,
                            return_logits=False,
                            return_aux_hidden=need_aux_hidden,
                        )
                        aux_input_ids = target_ids
                        aux_labels = target_ids
                raw_loss = out["loss"]
                aux_loss = out.get("aux_loss")

                if need_aux_hidden:
                    with amp_ctx:
                        if cfg.training.entity_contrastive_weight > 0.0:
                            nce_term = compute_entity_contrastive_nce_loss(
                                out["bottleneck_hidden"],
                                aux_labels,
                                raw_model.lm_head.weight,
                                step=step,
                                lambda_nce=cfg.training.entity_contrastive_weight,
                            )
                            aux_loss = nce_term if aux_loss is None else aux_loss + nce_term
                        if mtp_head is not None and cfg.training.mtp_t2_weight > 0.0:
                            mtp_term = cfg.training.mtp_t2_weight * compute_mtp_t2_loss(
                                raw_model,
                                mtp_head,
                                out["norm_hidden"],
                                aux_input_ids,
                                aux_labels,
                                keep_frac=cfg.training.mtp_t2_keep_frac,
                                stride=cfg.training.mtp_t2_stride,
                            )
                            aux_loss = mtp_term if aux_loss is None else aux_loss + mtp_term

                total_loss = raw_loss + aux_loss if aux_loss is not None else raw_loss
                scaled_loss = total_loss * inv_accum
                scaled_loss.backward()
                loss_accum_t = loss_accum_t + raw_loss.detach().float() * inv_accum
                if aux_loss is not None:
                    aux_term = aux_loss.detach().float() * inv_accum
                    aux_accum_t = aux_term if aux_accum_t is None else aux_accum_t + aux_term

            current_lr = float(optimizer.param_groups[0]["lr"])
            scalars_to_sync = [loss_accum_t] + ([aux_accum_t] if aux_accum_t is not None else [])
            accum_aux_loss: float | None = None

            if cfg.training.in_backward_step:
                assert isinstance(optimizer, (PureGPULOMOOptimizer, FP8E4M3MasterEngine))
                synced_scalars = (
                    torch.stack([t.to(torch.float32).reshape(()) for t in scalars_to_sync])
                    .cpu()
                    .tolist()
                )
                accum_loss = float(synced_scalars[0])
                if not math.isfinite(accum_loss):
                    raise RuntimeError(
                        f"Non-finite loss ({accum_loss}) at step {step}. "
                        "Aborting without modifying config per AGENTS.md."
                    )
                if aux_accum_t is not None:
                    accum_aux_loss = float(synced_scalars[1])
                    if not math.isfinite(accum_aux_loss):
                        raise RuntimeError(
                            f"Non-finite auxiliary loss ({accum_aux_loss}) at step {step}. "
                            "Aborting without modifying config per AGENTS.md."
                        )
                grad_norms: dict[str, Any] = optimizer.pop_step_gnorm_info()
                if cpu_engrams:
                    cpu_eng_sq = 0.0
                    for eng in cpu_engrams:
                        cpu_eng_sq += eng.step_sparse_cpu(
                            lr=current_lr,
                            betas=cfg.training.betas,
                            eps=1e-8,
                            weight_decay=cfg.training.weight_decay,
                            max_norm=cfg.training.lomo_per_param_clip,
                        )
                    grad_norms["total"] = math.sqrt(grad_norms["total"] ** 2 + cpu_eng_sq)
                    grad_norms["engram"] = math.sqrt(grad_norms["engram"] ** 2 + cpu_eng_sq)
                optimizer.step()
                scheduler.step()
            else:
                prepared_engrams = (
                    [(eng, eng.prepare_pending_grad()) for eng in cpu_engrams]
                    if cpu_engrams
                    else []
                )
                cpu_eng_sq = sum(prep[2] for _, prep in prepared_engrams)

                # Fuse loss, optional aux_loss, and total grad_norm into ONE CPU-GPU sync per step
                if isinstance(optimizer, FP8E4M3MasterEngine):
                    grad_norms = optimizer.check_and_clip_grads(
                        cfg.training.grad_clip_norm,
                        compute_module_breakdown=is_log_step,
                        extra_scalars=scalars_to_sync,
                        extra_sq_norm=cpu_eng_sq,
                    )
                else:
                    grad_norms = _check_and_clip_grads(
                        raw_model,
                        cfg.training.grad_clip_norm,
                        compute_module_breakdown=is_log_step,
                        extra_scalars=scalars_to_sync,
                        extra_sq_norm=cpu_eng_sq,
                        extra_named_params=extra_named_params if extra_named_params else None,
                    )
                if cpu_eng_sq > 0.0 and is_log_step:
                    grad_norms["engram"] = math.sqrt(grad_norms["engram"] ** 2 + cpu_eng_sq)

                synced_scalars = grad_norms["extra_scalars"]
                accum_loss = float(synced_scalars[0])
                if not math.isfinite(accum_loss):
                    raise RuntimeError(
                        f"Non-finite loss ({accum_loss}) at step {step}. "
                        "Aborting without modifying config per AGENTS.md."
                    )
                if aux_accum_t is not None:
                    accum_aux_loss = float(synced_scalars[1])
                    if not math.isfinite(accum_aux_loss):
                        raise RuntimeError(
                            f"Non-finite auxiliary loss ({accum_aux_loss}) at step {step}. "
                            "Aborting without modifying config per AGENTS.md."
                        )

                # Smooth post-switch LR micro-ramp (0.1 -> 1.0 of scheduled LR) without mutating scheduler
                steps_since_resume = step - start_step
                saved_group_lrs: list[float] | None = None
                if (
                    optimizer_switched_on_resume
                    and switch_ramp_steps > 0
                    and steps_since_resume <= switch_ramp_steps
                ):
                    ramp_mult = 0.1 + 0.9 * (float(steps_since_resume) / float(switch_ramp_steps))
                    saved_group_lrs = [float(g["lr"]) for g in optimizer.param_groups]
                    for g, orig_lr in zip(optimizer.param_groups, saved_group_lrs):
                        g["lr"] = orig_lr * ramp_mult
                    current_lr = float(optimizer.param_groups[0]["lr"])

                optimizer.step()
                if saved_group_lrs is not None:
                    for g, orig_lr in zip(optimizer.param_groups, saved_group_lrs):
                        g["lr"] = orig_lr
                if prepared_engrams:
                    clip_coef = float(grad_norms.get("clip_coef", 1.0))
                    for eng, prep in prepared_engrams:
                        eng.step_sparse_cpu(
                            lr=current_lr,
                            betas=cfg.training.betas,
                            eps=1e-8,
                            weight_decay=cfg.training.weight_decay,
                            grad_scale=clip_coef,
                            prepared=prep,
                        )
                scheduler.step()

            # Verify master-weight dtype invariant on step 1, post-resume, and logging steps
            # (avoiding a full Python named_parameters() loop on every intermediate hot step)
            if step == 1 or step == start_step + 1 or is_log_step:
                for name, param in raw_model.named_parameters():
                    if param.dtype != expected_master:
                        raise AssertionError(
                            f"Post-step master weight dtype drift on '{name}': {param.dtype} != {expected_master}"
                        )
            for name, param in extra_named_params:
                if param.dtype != expected_master:
                    raise AssertionError(
                        f"Post-step master weight dtype drift on '{name}': {param.dtype} != {expected_master}"
                    )
            if isinstance(optimizer, FP8E4M3MasterEngine):
                optimizer.verify_fp8_invariants()

            if device.type == "cuda" and is_log_step:
                torch.cuda.synchronize(device)
                vram_alloc_mb = torch.cuda.memory_allocated(device) / (1024.0**2)
                peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
            else:
                vram_alloc_mb = 0.0

            dt = max(time.perf_counter() - t0, 1e-6)
            tps = tokens_per_step_total / dt
            target_tps = tokens_per_step_target / dt
            total_tokens_seen += tokens_per_step_total
            ppl = math.exp(min(accum_loss, 20.0))

            step_losses.append(accum_loss)
            step_tps.append(tps)

            if is_log_step:
                q_stats = raw_model.quantization_stats()
                metrics = StepMetrics(
                    step=step,
                    loss=round(accum_loss, 6),
                    ppl=round(ppl, 4),
                    lr=current_lr,
                    grad_norm_total=round(grad_norms["total"], 6),
                    grad_norm_bitlinear=round(grad_norms["bitlinear"], 6),
                    grad_norm_engram=round(grad_norms["engram"], 6),
                    grad_norm_mamba=round(grad_norms["mamba_adapter"], 6),
                    step_time_sec=round(dt, 4),
                    tokens_per_sec=round(tps, 2),
                    target_tokens_per_sec=round(target_tps, 2),
                    total_tokens_seen=total_tokens_seen,
                    vram_allocated_mb=round(vram_alloc_mb, 2),
                    vram_peak_mb=round(peak_vram_mb, 2),
                    aux_loss=round(accum_aux_loss, 6) if accum_aux_loss is not None else None,
                    codebook_active_mean=(
                        float(q_stats["codebook_active_mean"])
                        if q_stats["codebook_active_mean"] is not None
                        else None
                    ),
                    codebook_utilization_pct=(
                        float(q_stats["codebook_utilization_pct"])
                        if q_stats["codebook_utilization_pct"] is not None
                        else None
                    ),
                    codebook_dead_resets=(
                        int(q_stats["codebook_step_dead_resets"])
                        if q_stats["codebook_step_dead_resets"] is not None
                        else None
                    ),
                )
                logger.log_step(metrics)

                print_every = max(5, min(100, cfg.training.max_steps // 10 if cfg.training.max_steps <= 100 else cfg.training.max_steps // 30))
                if verbose and (
                    step == 1
                    or step == start_step + 1
                    or step % print_every == 0
                    or step == effective_end_step
                ):
                    cb_str = ""
                    if q_stats["codebook_active_mean"] is not None:
                        cb_str = (
                            f" | cb={q_stats['codebook_active_mean']:.1f}/"
                            f"{q_stats['codebook_size']} ({q_stats['codebook_utilization_pct']:.1f}%)"
                        )
                    print(
                        f"[Step {step:4d}/{cfg.training.max_steps}] "
                        f"loss={accum_loss:.4f} | ppl={ppl:.1f} | lr={current_lr:.2e} | "
                        f"tok/s={tps:,.0f} | vram={vram_alloc_mb:.0f}/{peak_vram_mb:.0f} MiB{cb_str}"
                    )

            if cfg.checkpoint.save_every_steps > 0 and (
                step % cfg.checkpoint.save_every_steps == 0 or step == effective_end_step
            ):
                saved_dir = ckpt_mgr.save(
                    step=step,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    aux_modules=aux_modules if aux_modules else None,
                    extra_state={
                        "loss": accum_loss,
                        "total_tokens_seen": total_tokens_seen,
                        "windows_consumed": stream.windows_consumed,
                        "docs_consumed": stream.docs_consumed,
                        "stream_state_dict": stream.state_dict(),
                        "log_run_id": active_run_id if cfg.logging.timestamped_naming else None,
                    },
                )
                on_disk = len(ckpt_mgr.list_checkpoints())
                max_ckpts_seen = max(max_ckpts_seen, on_disk)
                if verbose:
                    print(
                        f"[Checkpoint] Saved {saved_dir} "
                        f"({on_disk}/{cfg.checkpoint.save_total_limit} on disk)"
                    )
    finally:
        if isinstance(optimizer, (PureGPULOMOOptimizer, FP8E4M3MasterEngine)):
            optimizer.remove_hooks()
        if prefetch_stream is not None:
            prefetch_stream.close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(device) / (1024.0**2))

    generated_samples: dict[str, Any] | None = None
    if cfg.generation is not None:
        g_cfg = cfg.generation
        prompt_token_ids = tokenizer.encode(g_cfg.prompt, add_special_tokens=False)
        # MLA models trained with window prefix masking (`context_len >= 64`) never receive loss on
        # positions 0..context_len-1, so very short raw prompts (< 24 tokens) are OOD for causal
        # attention. Prepend a neutral EOS-terminated primer and strip it before decoding.
        primer_ids: list[int] = []
        if (
            cfg.model.backend == "mla"
            and not cfg.data.train_on_context
            and cfg.data.context_len >= 64
            and len(prompt_token_ids) < 24
            and cfg.data.context_len + len(prompt_token_ids) + g_cfg.max_new_tokens
            <= cfg.model.max_seq_len
        ):
            primer_ids = build_mla_context_primer_ids(tokenizer, cfg.data.context_len)

        full_prompt_ids = primer_ids + prompt_token_ids
        prompt_tensor = torch.tensor([full_prompt_ids], dtype=torch.long, device=device)
        decode_fn = getattr(tokenizer, "decode", None)
        amp_dtype = autocast_dtype if use_amp else None

        greedy_ids = unwrap_model(model).generate(
            prompt_ids=prompt_tensor,
            max_new_tokens=g_cfg.max_new_tokens,
            temperature=0.0,
            top_k=0,
            eos_token_id=tokenizer.eos_token_id,
            autocast_dtype=amp_dtype,
        )[0].tolist()[len(primer_ids) :]
        sampled_ids = unwrap_model(model).generate(
            prompt_ids=prompt_tensor,
            max_new_tokens=g_cfg.max_new_tokens,
            temperature=g_cfg.temperature,
            top_k=g_cfg.top_k,
            eos_token_id=tokenizer.eos_token_id,
            autocast_dtype=amp_dtype,
            seed=cfg.seed,
        )[0].tolist()[len(primer_ids) :]

        if callable(decode_fn):
            greedy_text = str(decode_fn(greedy_ids, skip_special_tokens=True))
            sampled_text = str(decode_fn(sampled_ids, skip_special_tokens=True))
        else:
            greedy_text = " ".join(str(t) for t in greedy_ids)
            sampled_text = " ".join(str(t) for t in sampled_ids)

        generated_samples = {
            "prompt": g_cfg.prompt,
            "max_new_tokens": g_cfg.max_new_tokens,
            "temperature": g_cfg.temperature,
            "top_k": g_cfg.top_k,
            "greedy": greedy_text,
            "sampled": sampled_text,
        }
        if primer_ids:
            generated_samples["primer_len"] = len(primer_ids)
        if verbose:
            print(f"[Sample | Greedy]    {greedy_text}")
            print(f"[Sample | T={g_cfg.temperature}]    {sampled_text}")

    summary_path = logger.write_summary(
        run_name=active_run_id,
        run_id=active_run_id,
        base_run_name=cfg.logging.run_name,
        device_name=device_name,
        config_dict=cfg.to_dict(),
        param_counts=param_counts,
        total_tokens_seen=total_tokens_seen,
        peak_vram_mb=round(peak_vram_mb, 2),
        quantization_stats=raw_model.quantization_stats(),
        generated_samples=generated_samples,
    )

    steady_tps = step_tps[1:] if len(step_tps) >= 3 else step_tps
    mean_tps = sum(steady_tps) / len(steady_tps) if steady_tps else None

    return TrainRunResult(
        device_name=device_name,
        start_step=start_step,
        end_step=max(start_step, effective_end_step),
        initial_loss=step_losses[0] if step_losses else None,
        final_loss=step_losses[-1] if step_losses else None,
        mean_tokens_per_sec=mean_tps,
        peak_vram_mb=peak_vram_mb,
        total_tokens_seen=total_tokens_seen,
        max_checkpoints_on_disk=max_ckpts_seen,
        metrics_csv_path=logger.csv_path,
        summary_json_path=summary_path,
    )
