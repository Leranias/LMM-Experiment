"""Supervised Fine-Tuning (SFT) pipeline for ChatML & position 0..255 healing (Paket 2).

Key properties:
- Loads pretrained base weights (model_state_dict only) with fresh optimizer & low cosine LR (2e-5).
- Full-sequence training starting at position 0 (context_ids=None, NO prefix masking).
- Strict assistant-only loss masking (-100 on system/user/role-header & padding tokens).
- Streaming HuggingFace datasets (streaming=True hard-enforced) with multi-source weighted mixing.
- Uses the 6.03 B/param BF16+SR+int8-AdamW stack + ChunkedLinearCE(512) + gradient checkpointing,
  fitting both Colab L4/Blackwell AND local 12 GB RTX 3060 smoke/SFT runs.
- Enforces save_total_limit <= 2 (AGENTS.md) and marks checkpoints with extra_state['sft'] = True
  so infer_local.py automatically uses primer_len=0 and ChatML stop tokens.

Examples:
  # Local 5-step smoke test on RTX 3060 (12 GB VRAM)
  python scripts/sft.py ^
    --config configs/sft_1b.yaml ^
    --init-checkpoint "C:\\Users\\danie\\Downloads\\1b First 40k TrainingsRun.pt" ^
    --max-steps 5 --batch-size 1 --grad-accum 4 --seq-len 512 ^
    --checkpoint-dir checkpoints/sft_smoke_local --output-dir runs

  # Full Colab L4 / Blackwell SFT run
  python scripts/sft.py --config configs/sft_1b.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CheckpointConfig,
    ConfigValidationError,
    GenerationConfig,
    LoggingConfig,
    ModelConfig,
    PrecisionConfig,
    _parse_checkpoint,
    _parse_model,
    _parse_precision,
    _require,
)
from src.data.sft_streaming import (
    IGNORE_INDEX,
    PrefetchSFTBatcher,
    SFTDatasetSource,
    StreamingSFTBatcher,
    format_chatml_prompt,
    open_sft_streaming_sources,
    resolve_chatml_stop_token_ids,
)
from src.data.streaming import load_qwen_tokenizer
from src.model.dummy_model import DummyQwenHybridModel
from src.training.checkpoint import CheckpointManager, _strip_compiled_prefix, unwrap_model
from src.training.metrics import (
    BaselineMetricsLogger,
    StepMetrics,
    build_precision_tag,
    build_timestamped_run_id,
)
from src.training.trainer import (
    _build_optimizer,
    _build_scheduler,
    _check_and_clip_grads,
)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_autocast_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported autocast_dtype '{name}'.")


@dataclass(frozen=True)
class SFTDataConfig:
    init_from_checkpoint: str | None
    tokenizer_name: str
    streaming: bool
    seq_len: int
    pack_sequences: bool
    strip_think_tags: bool
    shuffle_buffer_size: int
    chat_format: str
    system_prompt: str
    sources: tuple[SFTDatasetSource, ...]


@dataclass(frozen=True)
class SFTTrainingConfig:
    device: str
    optimizer: str
    gradient_checkpointing: bool
    gradient_checkpointing_ratio: float
    use_chunked_cross_entropy: bool
    chunked_ce_chunk_size: int
    torch_compile: bool
    compile_mode: str
    learning_rate: float
    min_learning_rate: float
    weight_decay: float
    betas: tuple[float, float]
    grad_clip_norm: float
    max_steps: int
    batch_size: int
    grad_accum_steps: int
    warmup_steps: int
    lr_schedule: str


@dataclass(frozen=True)
class SFTExperimentConfig:
    seed: int
    precision: PrecisionConfig
    model: ModelConfig
    sft: SFTDataConfig
    training: SFTTrainingConfig
    checkpoint: CheckpointConfig
    logging: LoggingConfig
    generation: GenerationConfig | None = None

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


@dataclass
class SFTRunResult:
    device_name: str
    start_step: int
    end_step: int
    initial_loss: float | None
    final_loss: float | None
    mean_tokens_per_sec: float | None
    peak_vram_mb: float
    total_tokens_seen: int
    supervised_tokens_seen: int
    max_checkpoints_on_disk: int
    metrics_csv_path: Path
    summary_json_path: Path
    generated_chat_reply: str | None = None


def parse_sft_config(raw: dict[str, Any]) -> SFTExperimentConfig:
    if not isinstance(raw, dict):
        raise ConfigValidationError("Top-level SFT YAML must be a mapping.")

    seed = int(_require(raw, "seed", "root"))
    precision = _parse_precision(raw)
    model = _parse_model(raw)
    checkpoint = _parse_checkpoint(raw, require_cleanup_flag=False)

    l_raw = _require(raw, "logging", "root")
    log_every = int(_require(l_raw, "log_every_steps", "logging"))
    if log_every < 1:
        raise ConfigValidationError("logging.log_every_steps must be >= 1.")
    logging_cfg = LoggingConfig(
        output_dir=str(_require(l_raw, "output_dir", "logging")),
        run_name=str(_require(l_raw, "run_name", "logging")),
        log_every_steps=log_every,
        write_csv=bool(_require(l_raw, "write_csv", "logging")),
        write_jsonl=bool(_require(l_raw, "write_jsonl", "logging")),
        timestamped_naming=bool(l_raw.get("timestamped_naming", False)),
    )

    generation: GenerationConfig | None = None
    if "generation" in raw and raw["generation"] is not None:
        g_raw = raw["generation"]
        generation = GenerationConfig(
            prompt=str(_require(g_raw, "prompt", "generation")),
            max_new_tokens=int(_require(g_raw, "max_new_tokens", "generation")),
            temperature=float(_require(g_raw, "temperature", "generation")),
            top_k=int(_require(g_raw, "top_k", "generation")),
        )

    s_raw = _require(raw, "sft", "root")
    streaming = bool(_require(s_raw, "streaming", "sft"))
    if not streaming:
        raise ConfigValidationError(
            "AGENTS.md violation: sft.streaming must be True (full downloads are forbidden)."
        )
    seq_len = int(_require(s_raw, "seq_len", "sft"))
    if seq_len < 8 or seq_len > model.max_seq_len:
        raise ConfigValidationError(
            f"sft.seq_len ({seq_len}) must be in [8, model.max_seq_len={model.max_seq_len}]."
        )
    raw_sources = _require(s_raw, "sources", "sft")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ConfigValidationError("sft.sources must be a non-empty list of dataset definitions.")
    sources: list[SFTDatasetSource] = []
    for idx, entry in enumerate(raw_sources):
        if not isinstance(entry, dict):
            raise ConfigValidationError(f"sft.sources[{idx}] must be a mapping.")
        sources.append(
            SFTDatasetSource(
                dataset_name=str(_require(entry, "dataset_name", f"sft.sources[{idx}]")),
                dataset_config=(
                    None
                    if entry.get("dataset_config") is None
                    else str(entry["dataset_config"])
                ),
                split=str(entry.get("split", "train")),
                weight=float(entry.get("weight", 1.0)),
            )
        )

    sft_cfg = SFTDataConfig(
        init_from_checkpoint=(
            None
            if s_raw.get("init_from_checkpoint") is None
            else str(s_raw["init_from_checkpoint"])
        ),
        tokenizer_name=str(_require(s_raw, "tokenizer_name", "sft")),
        streaming=streaming,
        seq_len=seq_len,
        pack_sequences=bool(s_raw.get("pack_sequences", True)),
        strip_think_tags=bool(s_raw.get("strip_think_tags", True)),
        shuffle_buffer_size=int(s_raw.get("shuffle_buffer_size", 1000)),
        chat_format=str(s_raw.get("chat_format", "chatml")),
        system_prompt=str(s_raw.get("system_prompt", "You are a helpful, concise assistant.")),
        sources=tuple(sources),
    )

    t_raw = _require(raw, "training", "root")
    betas_raw = _require(t_raw, "betas", "training")
    if not isinstance(betas_raw, list) or len(betas_raw) != 2:
        raise ConfigValidationError("training.betas must be a 2-element list.")
    gc_ratio = float(t_raw.get("gradient_checkpointing_ratio", 1.0))
    if not (0.0 <= gc_ratio <= 1.0):
        raise ConfigValidationError(f"training.gradient_checkpointing_ratio ({gc_ratio}) must be in [0, 1].")

    train_cfg = SFTTrainingConfig(
        device=str(_require(t_raw, "device", "training")),
        optimizer=str(_require(t_raw, "optimizer", "training")),
        gradient_checkpointing=bool(t_raw.get("gradient_checkpointing", True)),
        gradient_checkpointing_ratio=gc_ratio,
        use_chunked_cross_entropy=bool(t_raw.get("use_chunked_cross_entropy", True)),
        chunked_ce_chunk_size=int(t_raw.get("chunked_ce_chunk_size", 512)),
        torch_compile=bool(t_raw.get("torch_compile", False)),
        compile_mode=str(t_raw.get("compile_mode", "regional")),
        learning_rate=float(_require(t_raw, "learning_rate", "training")),
        min_learning_rate=float(t_raw.get("min_learning_rate", 1e-6)),
        weight_decay=float(_require(t_raw, "weight_decay", "training")),
        betas=(float(betas_raw[0]), float(betas_raw[1])),
        grad_clip_norm=float(_require(t_raw, "grad_clip_norm", "training")),
        max_steps=int(_require(t_raw, "max_steps", "training")),
        batch_size=int(_require(t_raw, "batch_size", "training")),
        grad_accum_steps=int(_require(t_raw, "grad_accum_steps", "training")),
        warmup_steps=int(_require(t_raw, "warmup_steps", "training")),
        lr_schedule=str(t_raw.get("lr_schedule", "cosine")),
    )
    if train_cfg.max_steps < 1 or train_cfg.batch_size < 1 or train_cfg.grad_accum_steps < 1:
        raise ConfigValidationError("max_steps, batch_size, and grad_accum_steps must be >= 1.")

    return SFTExperimentConfig(
        seed=seed,
        precision=precision,
        model=model,
        sft=sft_cfg,
        training=train_cfg,
        checkpoint=checkpoint,
        logging=logging_cfg,
        generation=generation,
    )


def load_sft_config(path: str | Path) -> SFTExperimentConfig:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"SFT config file not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return parse_sft_config(raw)


def _load_base_weights_into_model(model: DummyQwenHybridModel, ckpt_path: str | Path) -> dict[str, Any]:
    """Load ONLY model_state_dict from a pretrained base checkpoint (fresh optimizer/scheduler)."""
    p = Path(ckpt_path)
    if p.is_dir():
        p = p / "checkpoint.pt"
    if not p.is_file():
        raise FileNotFoundError(f"Base init checkpoint not found: {p}")
    payload = torch.load(p, map_location="cpu", weights_only=False)
    state_dict = _strip_compiled_prefix(payload["model_state_dict"])
    # Cast loaded tensors to model parameter dtype cleanly
    target_dtype = next(model.parameters()).dtype
    for k, v in list(state_dict.items()):
        if v.is_floating_point() and v.dtype != target_dtype:
            state_dict[k] = v.to(dtype=target_dtype)
    model.load_state_dict(state_dict, strict=True)
    if model.cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    return {
        "base_step": payload.get("step"),
        "base_extra_state": payload.get("extra_state", {}),
    }


def run_sft(
    cfg: SFTExperimentConfig,
    *,
    tokenizer_override: Any | None = None,
    records_override: Iterable[dict[str, Any]] | None = None,
    save_checkpoints: bool = True,
    verbose: bool = True,
) -> SFTRunResult:
    """Execute ChatML SFT with full position 0..seq_len-1 assistant-only supervision."""
    _set_seed(cfg.seed)
    random.seed(cfg.seed)

    if cfg.training.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Config requires device='cuda', but CUDA is not available.")
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)
    else:
        device = torch.device("cpu")
        device_name = "cpu"

    tokenizer = (
        tokenizer_override
        if tokenizer_override is not None
        else load_qwen_tokenizer(cfg.sft.tokenizer_name, expected_min_vocab=cfg.model.vocab_size)
    )

    # Build model directly in target master dtype on CPU -> move to device (avoids 2x FP32 spike on 1B)
    master_dtype = torch.bfloat16 if cfg.precision.master_dtype == "bf16" else torch.float32
    with torch.device("meta"):
        model = DummyQwenHybridModel(cfg.model)
    model = model.to_empty(device="cpu")
    from src.model.packed import _reinit_non_persistent_buffers

    _reinit_non_persistent_buffers(model)

    # Initialize parameters (needed when no init_from_checkpoint is given, e.g. unit tests)
    if cfg.sft.init_from_checkpoint is None:
        model = DummyQwenHybridModel(cfg.model)
        if master_dtype == torch.bfloat16:
            model.cast_master_weights_to_bf16()
    else:
        for param in model.parameters():
            param.data = torch.empty(param.shape, dtype=master_dtype, device="cpu")
        if cfg.model.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight

    ckpt_mgr = CheckpointManager(cfg.checkpoint.dir, save_total_limit=cfg.checkpoint.save_total_limit)
    has_sft_resume = cfg.checkpoint.resume_from_checkpoint and ckpt_mgr.latest_checkpoint() is not None

    base_info: dict[str, Any] = {}
    if not has_sft_resume and cfg.sft.init_from_checkpoint is not None:
        base_info = _load_base_weights_into_model(model, cfg.sft.init_from_checkpoint)
        if verbose:
            print(
                f"[SFT Init] Loaded base weights from {cfg.sft.init_from_checkpoint} "
                f"(base_step={base_info.get('base_step')})"
            )

    model = model.to(device)
    model.set_gradient_checkpointing(
        cfg.training.gradient_checkpointing,
        ratio=cfg.training.gradient_checkpointing_ratio,
    )
    model.set_chunked_cross_entropy(
        cfg.training.use_chunked_cross_entropy,
        chunk_size=cfg.training.chunked_ce_chunk_size,
    )

    if cfg.training.torch_compile and device.type == "cuda":
        if cfg.training.compile_mode == "regional":
            model.enable_regional_compile(dynamic=False)
        else:
            model = torch.compile(model, fullgraph=False, dynamic=False)  # type: ignore[assignment]

    # Reuse trainer's exact optimizer & cosine scheduler builders via a lightweight shim
    class _CfgProxy:
        precision = cfg.precision
        training = cfg.training

    optimizer = _build_optimizer(model, _CfgProxy())  # type: ignore[arg-type]
    scheduler = _build_scheduler(optimizer, _CfgProxy())  # type: ignore[arg-type]

    start_step = 0
    total_tokens_seen = 0
    supervised_tokens_seen = 0
    examples_consumed = 0
    resumed_log_run_id: str | None = None

    if has_sft_resume:
        ckpt_state = ckpt_mgr.load_latest(model=model, optimizer=optimizer, scheduler=scheduler, device=device)
        assert ckpt_state is not None
        start_step = int(ckpt_state["step"])
        extra = ckpt_state.get("extra_state") or {}
        total_tokens_seen = int(extra.get("total_tokens_seen", 0))
        supervised_tokens_seen = int(extra.get("supervised_tokens_seen", 0))
        examples_consumed = int(extra.get("examples_consumed", 0))
        if extra.get("log_run_id"):
            resumed_log_run_id = str(extra["log_run_id"])
        if verbose:
            print(f"[SFT Resume] Resumed from step {start_step} (examples_consumed={examples_consumed:,})")

    weighted_sources = open_sft_streaming_sources(
        cfg.sft.sources,
        streaming=cfg.sft.streaming,
        shuffle_buffer_size=cfg.sft.shuffle_buffer_size,
        seed=cfg.seed,
        records_override=records_override,
    )
    sft_stream = StreamingSFTBatcher(
        weighted_sources,
        tokenizer,
        seq_len=cfg.sft.seq_len,
        batch_size=cfg.training.batch_size,
        seed=cfg.seed,
        pack_sequences=cfg.sft.pack_sequences,
        strip_think_tags=cfg.sft.strip_think_tags,
        skip_examples=examples_consumed,
    )
    prefetch = PrefetchSFTBatcher(sft_stream, device=device, prefetch_batches=4) if device.type == "cuda" else None

    if cfg.logging.timestamped_naming:
        if resumed_log_run_id:
            active_run_id = resumed_log_run_id
        else:
            prec_tag = build_precision_tag(
                master_dtype=cfg.precision.master_dtype,
                optimizer_state_dtype=cfg.precision.optimizer_state_dtype,
                matmul_backend=cfg.model.bitlinear.matmul_backend,
                optimizer=cfg.training.optimizer,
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
        print(f"[SFT Log] RunID={active_run_id} | Metrics={logger.csv_path}")

    autocast_dtype = _resolve_autocast_dtype(cfg.precision.autocast_dtype)
    use_amp = cfg.precision.use_autocast and device.type == "cuda"
    raw_model = unwrap_model(model)
    param_counts = raw_model.parameter_breakdown()
    q_stats = raw_model.quantization_stats()

    if verbose:
        print(
            f"[SFT Start] Device={device_name} | Params={param_counts['total']/1e6:.2f}M "
            f"(EffBits={q_stats['effective_bits_per_param']:.4f}) | seq_len={cfg.sft.seq_len} (pos 0..{cfg.sft.seq_len-1}) | "
            f"BS={cfg.training.batch_size}xGA={cfg.training.grad_accum_steps} | "
            f"LR={cfg.training.learning_rate:.1e}->{cfg.training.min_learning_rate:.1e} | "
            f"Steps={start_step}->{cfg.training.max_steps}"
        )

    step_losses: list[float] = []
    step_tps: list[float] = []
    peak_vram_mb = 0.0
    max_ckpts_seen = len(ckpt_mgr.list_checkpoints())
    model.train()

    try:
        for step in range(start_step + 1, cfg.training.max_steps + 1):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_tokens = 0
            step_sup_tokens = 0

            for _ in range(cfg.training.grad_accum_steps):
                if prefetch is not None:
                    input_ids, labels, examples_consumed = prefetch.next_batch()
                else:
                    input_ids, labels = sft_stream.next_batch(device)
                    examples_consumed = sft_stream.examples_consumed

                step_tokens += int(input_ids.numel())
                # Count supervised shifted targets (labels[:, 1:] != -100)
                step_sup_tokens += int((labels[:, 1:] != IGNORE_INDEX).sum().item())

                amp_ctx = (
                    torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
                    if use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    # CRITICAL: context_ids=None -> full position 0..seq_len-1 supervision (NO prefix mask!)
                    out = model(
                        input_ids=input_ids,
                        context_ids=None,
                        labels=labels,
                        ignore_index=IGNORE_INDEX,
                        return_logits=False,
                    )
                    loss = out["loss"]
                    if "aux_loss" in out:
                        loss = loss + out["aux_loss"]

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite SFT loss detected at step {step}: {loss.item()}")

                scaled_loss = loss / float(cfg.training.grad_accum_steps)
                scaled_loss.backward()
                accum_loss += float(loss.detach().item()) / float(cfg.training.grad_accum_steps)

            grad_info = _check_and_clip_grads(model, cfg.training.grad_clip_norm)
            grad_norm = grad_info["total"]
            optimizer.step()
            scheduler.step()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                vram_alloc_mb = torch.cuda.memory_allocated(device) / (1024.0**2)
                peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(device) / (1024.0**2))
            else:
                vram_alloc_mb = 0.0

            dt = max(time.perf_counter() - t0, 1e-6)
            tps = step_tokens / dt
            total_tokens_seen += step_tokens
            supervised_tokens_seen += step_sup_tokens
            sup_pct = 100.0 * step_sup_tokens / max(step_tokens, 1)
            ppl = math.exp(min(accum_loss, 20.0))
            lr_now = float(optimizer.param_groups[0]["lr"])

            step_losses.append(accum_loss)
            step_tps.append(tps)

            if step == 1 or step % cfg.logging.log_every_steps == 0 or step == cfg.training.max_steps:
                logger.log_step(
                    StepMetrics(
                        step=step,
                        loss=round(accum_loss, 6),
                        ppl=round(ppl, 4),
                        lr=lr_now,
                        grad_norm_total=round(grad_norm, 6),
                        grad_norm_bitlinear=round(grad_info["bitlinear"], 6),
                        grad_norm_engram=round(grad_info["engram"], 6),
                        grad_norm_mamba=round(grad_info["mamba_adapter"], 6),
                        step_time_sec=round(dt, 4),
                        tokens_per_sec=round(tps, 2),
                        target_tokens_per_sec=round(step_sup_tokens / dt, 2),
                        total_tokens_seen=total_tokens_seen,
                        vram_allocated_mb=round(vram_alloc_mb, 2),
                        vram_peak_mb=round(peak_vram_mb, 2),
                    )
                )
                if verbose:
                    print(
                        f"[SFT {step:4d}/{cfg.training.max_steps}] loss={accum_loss:.4f} | ppl={ppl:.2f} | "
                        f"asst_tok={sup_pct:4.1f}% | lr={lr_now:.2e} | gnorm={grad_norm:.2f} | "
                        f"tok/s={tps:,.0f} | vram={vram_alloc_mb:.0f}/{peak_vram_mb:.0f} MiB"
                    )

            if save_checkpoints and cfg.checkpoint.save_every_steps > 0 and (
                step % cfg.checkpoint.save_every_steps == 0 or step == cfg.training.max_steps
            ):
                saved_dir = ckpt_mgr.save(
                    step=step,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    extra_state={
                        "sft": True,
                        "chat_format": cfg.sft.chat_format,
                        "loss": accum_loss,
                        "total_tokens_seen": total_tokens_seen,
                        "supervised_tokens_seen": supervised_tokens_seen,
                        "examples_consumed": examples_consumed,
                        "base_step": base_info.get("base_step"),
                        "log_run_id": active_run_id if cfg.logging.timestamped_naming else None,
                    },
                )
                on_disk = len(ckpt_mgr.list_checkpoints())
                max_ckpts_seen = max(max_ckpts_seen, on_disk)
                if verbose:
                    print(
                        f"[SFT Ckpt] Saved {saved_dir} ({on_disk}/{cfg.checkpoint.save_total_limit} on disk)"
                    )
    finally:
        if prefetch is not None:
            prefetch.close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(device) / (1024.0**2))

    # End-of-run ChatML probe (pos 0, NO primer!)
    generated_reply: str | None = None
    generated_samples: dict[str, Any] | None = None
    if cfg.generation is not None:
        g_cfg = cfg.generation
        probe_msgs = [
            {"role": "system", "content": cfg.sft.system_prompt},
            {"role": "user", "content": g_cfg.prompt},
        ]
        chat_prompt = format_chatml_prompt(probe_msgs, add_generation_prompt=True)
        prompt_ids = tokenizer.encode(chat_prompt, add_special_tokens=False)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        stop_ids = resolve_chatml_stop_token_ids(tokenizer)
        amp_dtype = autocast_dtype if use_amp else None

        out_ids = unwrap_model(model).generate(
            prompt_ids=prompt_tensor,
            max_new_tokens=g_cfg.max_new_tokens,
            temperature=g_cfg.temperature,
            top_k=g_cfg.top_k,
            top_p=0.9,
            repetition_penalty=1.1,
            stop_token_ids=stop_ids,
            autocast_dtype=amp_dtype,
            seed=cfg.seed,
        )[0].tolist()[len(prompt_ids) :]

        # Strip trailing stop token before decoding
        if out_ids and out_ids[-1] in stop_ids:
            out_ids = out_ids[:-1]
        decode_fn = getattr(tokenizer, "decode", None)
        generated_reply = (
            str(decode_fn(out_ids, skip_special_tokens=True)).strip()
            if callable(decode_fn)
            else " ".join(str(t) for t in out_ids)
        )
        generated_samples = {
            "prompt": g_cfg.prompt,
            "chat_format": cfg.sft.chat_format,
            "reply": generated_reply,
        }
        if verbose:
            print(f"\n[SFT Chat Probe | User]      {g_cfg.prompt}")
            print(f"[SFT Chat Probe | Assistant] {generated_reply}")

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

    return SFTRunResult(
        device_name=device_name,
        start_step=start_step,
        end_step=max(start_step, cfg.training.max_steps),
        initial_loss=step_losses[0] if step_losses else None,
        final_loss=step_losses[-1] if step_losses else None,
        mean_tokens_per_sec=mean_tps,
        peak_vram_mb=peak_vram_mb,
        total_tokens_seen=total_tokens_seen,
        supervised_tokens_seen=supervised_tokens_seen,
        max_checkpoints_on_disk=max_ckpts_seen,
        metrics_csv_path=logger.csv_path,
        summary_json_path=summary_path,
        generated_chat_reply=generated_reply,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Supervised Fine-Tuning (ChatML + position 0..255 healing) for 1B MLA+Engram."
    )
    parser.add_argument("--config", type=str, default="configs/sft_1b.yaml", help="Path to SFT YAML config.")
    parser.add_argument("--init-checkpoint", type=str, default=None, help="Override base checkpoint .pt path.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override SFT checkpoint directory.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override logging output directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Override logging run_name.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro batch_size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override grad_accum_steps.")
    parser.add_argument("--seq-len", type=int, default=None, help="Override sft.seq_len.")
    parser.add_argument("--grad-ckpt-ratio", type=float, default=None, help="Override gradient_checkpointing_ratio.")
    parser.add_argument("--save-every", type=int, default=None, help="Override checkpoint.save_every_steps.")
    parser.add_argument("--compile", action="store_true", help="Enable regional torch.compile.")
    parser.add_argument("--no-resume", action="store_true", help="Disable resuming from existing SFT checkpoint.")
    parser.add_argument("--no-save", action="store_true", help="Disable checkpoint saving (for dry/smoke tests).")
    args = parser.parse_args()

    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.init_checkpoint is not None:
        raw["sft"]["init_from_checkpoint"] = args.init_checkpoint
    if args.checkpoint_dir is not None:
        raw["checkpoint"]["dir"] = args.checkpoint_dir
    if args.output_dir is not None:
        raw["logging"]["output_dir"] = args.output_dir
    if args.run_name is not None:
        raw["logging"]["run_name"] = args.run_name
    if args.max_steps is not None:
        raw["training"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        raw["training"]["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        raw["training"]["grad_accum_steps"] = args.grad_accum
    if args.seq_len is not None:
        raw["sft"]["seq_len"] = args.seq_len
    if args.grad_ckpt_ratio is not None:
        raw["training"]["gradient_checkpointing_ratio"] = args.grad_ckpt_ratio
    if args.save_every is not None:
        raw["checkpoint"]["save_every_steps"] = args.save_every
    if args.compile:
        raw["training"]["torch_compile"] = True
    if args.no_resume:
        raw["checkpoint"]["resume_from_checkpoint"] = False

    cfg = parse_sft_config(raw)
    res = run_sft(cfg, save_checkpoints=(not args.no_save), verbose=True)
    print(
        f"\n[SFT Done] Steps {res.start_step}->{res.end_step} | "
        f"Loss: {res.initial_loss:.4f} -> {res.final_loss:.4f} | "
        f"Mean tok/s: {res.mean_tokens_per_sec or 0.0:,.0f} | Peak VRAM: {res.peak_vram_mb:.0f} MiB | "
        f"Summary: {res.summary_json_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
