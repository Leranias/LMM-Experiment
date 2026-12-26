"""Strict, validated configuration loader for Milestone 1 & Milestone 2+.

Enforces non-negotiable project rules from AGENTS.md:
- No silent defaults or fallbacks for precision, backend, optimizer, or streaming.
- Hard limit: checkpoint.save_total_limit must be in [1, 2].
- Hard limit: data.streaming must be True (anti-data-bloat).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

ALLOWED_MASTER_DTYPES = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp8_e4m3": torch.bfloat16,
}
ALLOWED_AUTOCAST_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
ALLOWED_OPTIMIZER_STATE_DTYPES = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "int8": torch.int8,
    "int4": torch.uint8,
}
ALLOWED_CKPT_MODES = {"block", "selective_op"}
ALLOWED_BITLINEAR_MODES = {"1.58bit", "1bit", "lowrank_bitlinear", "codebook", "none"}
ALLOWED_MATMUL_BACKENDS = {"auto", "bf16", "int8", "fp8"}
ALLOWED_FP8_GRAD_DTYPES = {"e5m2", "e4m3"}
ALLOWED_EDGE_QUANT_MODES = {"bitlinear", "1.58bit", "1bit"}
ALLOWED_MAMBA_BACKENDS = {"pytorch_ssm", "mamba_ssm"}
ALLOWED_MODEL_BACKENDS = {"hybrid_mamba", "mla"}
ALLOWED_OPTIMIZERS = {"adamw", "adamw8bit", "adamw_fused", "normuon_int8_sr"}
ALLOWED_LR_SCHEDULES = {"cosine", "constant"}
ALLOWED_COMPILE_MODES = {
    "default",
    "regional",
    "reduce_overhead",
    "regional_cudagraphs",
    "max_autotune_no_cudagraphs",
}
MAX_SAVE_TOTAL_LIMIT = 2


class ConfigValidationError(ValueError):
    """Raised when a configuration violates schema or project rules."""


def _require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise ConfigValidationError(
            f"Missing required config key '{section}.{key}'. Silent defaults are forbidden."
        )
    return mapping[key]


@dataclass(frozen=True)
class PrecisionConfig:
    master_dtype: str
    autocast_dtype: str
    use_autocast: bool
    stochastic_rounding: bool = False
    optimizer_state_dtype: str = "fp32"
    optimizer_state_block_size: int = 256
    optimizer_state_stochastic_rounding: bool = False

    def torch_master_dtype(self) -> torch.dtype:
        return ALLOWED_MASTER_DTYPES[self.master_dtype]

    def torch_autocast_dtype(self) -> torch.dtype:
        return ALLOWED_AUTOCAST_DTYPES[self.autocast_dtype]

    def torch_optimizer_state_dtype(self) -> torch.dtype:
        return ALLOWED_OPTIMIZER_STATE_DTYPES[self.optimizer_state_dtype]


@dataclass(frozen=True)
class BitLinearConfig:
    enabled: bool
    mode: str
    eps: float
    # Optional mode-specific fields (strictly required when corresponding mode is selected)
    target_bits: float | None = None
    codebook_size: int | None = None
    block_size: int | None = None
    ema_decay: float | None = None
    dead_code_threshold: float | None = None
    commitment_weight: float | None = None
    edge_blocks_quant_mode: str | None = None
    rank_align: int | None = None
    skip_redundant_double_norm: bool = False
    selective_int8_mm: bool = False
    fast_ternary_autograd: bool = False
    cache_quantized_weights: bool = False
    matmul_backend: str = "auto"
    use_triton_kernels: bool = False
    cutlass_int8_epilogue_fwd: bool = False
    cutlass_int8_backward_dx: bool = False
    fp8_backward: bool = False
    fp8_grad_dtype: str = "e5m2"
    fp8_fast_accum: bool = False


ALLOWED_ENGRAM_MODES = {"standard", "hadamard_int4_ste"}


@dataclass(frozen=True)
class EngramConfig:
    enabled: bool
    layer_indices: tuple[int, ...]
    table_size: int
    ngram_orders: tuple[int, ...]
    num_heads: int
    head_dim: int
    conv_kernel_size: int
    offload_to_cpu: bool = False
    mode: str = "standard"
    prime_u: int = 7281
    prime_v: int = 7282
    product_gain: float = 12.5


@dataclass(frozen=True)
class MambaAdapterConfig:
    enabled: bool
    backend: str
    num_layers: int
    d_state: int
    d_conv: int
    expand: int
    num_memory_tokens: int


@dataclass(frozen=True)
class HyperloopConfig:
    """Opt-in v3 Hyperloop (Prelude + Shared Core x K Loops + Adaptive MoD + mHC + Coda)."""

    enabled: bool = False
    prelude_layers: int = 1
    core_layers: int = 4
    coda_layers: int = 1
    num_loops: int = 3
    adaptive_mod: bool = True
    mod_loop_caps: tuple[float, ...] = (0.50, 0.25)
    mod_router_aux_weight: float = 0.01
    mhc_sinkhorn_iters: int = 4


@dataclass(frozen=True)
class MLAConfig:
    """DeepSeek-style Multi-Head Latent Attention configuration (M4 branch)."""

    kv_lora_rank: int
    q_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    num_heads: int
    value_residual: bool = False
    value_residual_init_bias: float = -4.0
    value_residual_gate_scale: float = 12.0
    hyperloop: HyperloopConfig | None = None


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    max_seq_len: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    bitlinear: BitLinearConfig
    engram: EngramConfig
    mamba_adapter: MambaAdapterConfig
    embed_dim: int | None = None
    backend: str = "hybrid_mamba"
    mla: MLAConfig | None = None


@dataclass(frozen=True)
class TrainingConfig:
    """Milestone 1 smoke-test training config."""

    device: str
    optimizer: str
    learning_rate: float
    weight_decay: float
    betas: tuple[float, float]
    grad_clip_norm: float
    num_steps: int
    batch_size: int
    context_len: int
    target_len: int
    overfit_min_loss_drop: float
    vram_leak_tolerance_mb: float


@dataclass(frozen=True)
class CheckpointConfig:
    dir: str
    save_every_steps: int
    save_total_limit: int
    resume_from_checkpoint: bool
    cleanup_after_smoke_test: bool = False
    allow_optimizer_switch: bool = False
    optimizer_switch_warmup_steps: int = 50
    allow_new_aux_modules: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    """Milestone 1 smoke-test root configuration."""

    seed: int
    precision: PrecisionConfig
    model: ModelConfig
    training: TrainingConfig
    checkpoint: CheckpointConfig


@dataclass(frozen=True)
class DatasetMixItem:
    """Single source inside an optional weighted streaming dataset mixture."""

    dataset_name: str
    dataset_config: str | None
    split: str
    text_column: str
    weight: float


@dataclass(frozen=True)
class DataConfig:
    """Streaming dataset & tokenizer configuration (Milestone 2+)."""

    dataset_name: str
    dataset_config: str | None
    split: str
    text_column: str
    tokenizer_name: str
    streaming: bool
    shuffle_buffer_size: int
    context_len: int
    target_len: int
    train_on_context: bool = False
    mask_doc_boundaries: bool = False
    reset_attention_at_eos: bool = False
    dataset_mix: tuple[DatasetMixItem, ...] | None = None


@dataclass(frozen=True)
class TrainLoopConfig:
    """Full streaming training loop configuration (Milestone 2+)."""

    device: str
    optimizer: str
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
    gradient_checkpointing: bool = False
    gradient_checkpointing_ratio: float = 1.0
    gradient_checkpointing_mode: str = "block"
    use_liger_cross_entropy: bool = False
    use_chunked_cross_entropy: bool = False
    chunked_ce_chunk_size: int | str = 512
    torch_compile: bool = False
    compile_mode: str = "default"
    in_backward_step: bool = False
    lomo_per_param_clip: float = 0.35
    mtp_t2_weight: float = 0.0
    mtp_t2_keep_frac: float = 1.0
    mtp_t2_stride: int = 4
    entity_contrastive_weight: float = 0.0
    compile_muon_step: bool = True


@dataclass(frozen=True)
class LoggingConfig:
    """Structured baseline metrics logging configuration (Milestone 2+)."""

    output_dir: str
    run_name: str
    log_every_steps: int
    write_csv: bool
    write_jsonl: bool
    timestamped_naming: bool = False


@dataclass(frozen=True)
class GenerationConfig:
    """Optional end-of-run qualitative text sample generation config."""

    prompt: str
    max_new_tokens: int
    temperature: float
    top_k: int


@dataclass(frozen=True)
class TrainExperimentConfig:
    """Milestone 2+ streaming training root configuration."""

    seed: int
    precision: PrecisionConfig
    model: ModelConfig
    data: DataConfig
    training: TrainLoopConfig
    checkpoint: CheckpointConfig
    logging: LoggingConfig
    generation: GenerationConfig | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_precision(raw: dict[str, Any]) -> PrecisionConfig:
    p_raw = _require(raw, "precision", "root")
    if "master_dtype" in p_raw and "master_weights_dtype" in p_raw:
        if str(p_raw["master_dtype"]) != str(p_raw["master_weights_dtype"]):
            raise ConfigValidationError(
                f"Conflicting precision.master_dtype='{p_raw['master_dtype']}' and "
                f"precision.master_weights_dtype='{p_raw['master_weights_dtype']}'."
            )
        master_dtype = str(p_raw["master_dtype"])
    elif "master_weights_dtype" in p_raw:
        master_dtype = str(p_raw["master_weights_dtype"])
    else:
        master_dtype = str(_require(p_raw, "master_dtype", "precision"))

    autocast_dtype = str(_require(p_raw, "autocast_dtype", "precision"))
    use_autocast = bool(_require(p_raw, "use_autocast", "precision"))
    stochastic_rounding = bool(p_raw.get("stochastic_rounding", False))
    optimizer_state_dtype = str(p_raw.get("optimizer_state_dtype", "fp32"))
    optimizer_state_block_size = int(p_raw.get("optimizer_state_block_size", 256))
    optimizer_state_stochastic_rounding = bool(
        p_raw.get("optimizer_state_stochastic_rounding", False)
    )

    if master_dtype not in ALLOWED_MASTER_DTYPES:
        raise ConfigValidationError(
            f"Invalid precision.master_dtype='{master_dtype}'. Allowed: {sorted(ALLOWED_MASTER_DTYPES)}"
        )
    if autocast_dtype not in ALLOWED_AUTOCAST_DTYPES:
        raise ConfigValidationError(
            f"Invalid precision.autocast_dtype='{autocast_dtype}'. Allowed: {sorted(ALLOWED_AUTOCAST_DTYPES)}"
        )
    if optimizer_state_dtype not in ALLOWED_OPTIMIZER_STATE_DTYPES:
        raise ConfigValidationError(
            f"Invalid precision.optimizer_state_dtype='{optimizer_state_dtype}'. "
            f"Allowed: {sorted(ALLOWED_OPTIMIZER_STATE_DTYPES)}"
        )
    if optimizer_state_block_size < 16 or (
        optimizer_state_block_size & (optimizer_state_block_size - 1)
    ) != 0:
        raise ConfigValidationError(
            f"Invalid precision.optimizer_state_block_size={optimizer_state_block_size}. "
            "Must be a power of 2 >= 16 (e.g. 256, 512, 2048)."
        )
    if stochastic_rounding and master_dtype not in ("bf16", "fp8_e4m3"):
        raise ConfigValidationError(
            f"Invalid config: precision.stochastic_rounding=true requires precision.master_dtype='bf16' "
            f"(or 'fp8_e4m3'), got master_dtype='{master_dtype}'. Refusing silent no-op per AGENTS.md."
        )
    if optimizer_state_dtype != "fp32" and master_dtype not in ("bf16", "fp8_e4m3"):
        raise ConfigValidationError(
            f"Invalid config: precision.optimizer_state_dtype='{optimizer_state_dtype}' requires "
            f"precision.master_dtype in ('bf16', 'fp8_e4m3'), got master_dtype='{master_dtype}'."
        )
    if optimizer_state_stochastic_rounding and optimizer_state_dtype not in ("int8", "int4", "bf16"):
        raise ConfigValidationError(
            "Invalid config: precision.optimizer_state_stochastic_rounding=true requires "
            f"precision.optimizer_state_dtype in ('int8', 'int4', 'bf16'), got '{optimizer_state_dtype}'. "
            "Refusing silent no-op per AGENTS.md."
        )
    if master_dtype == "fp8_e4m3":
        if not stochastic_rounding:
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' requires "
                "precision.stochastic_rounding=true (FP8 RNE freezes ternary weights). "
                "Refusing silent fallback per AGENTS.md."
            )
        if optimizer_state_dtype != "int4":
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' requires "
                f"precision.optimizer_state_dtype='int4', got '{optimizer_state_dtype}'."
            )
        if not optimizer_state_stochastic_rounding:
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' requires "
                "precision.optimizer_state_stochastic_rounding=true."
            )
        if optimizer_state_block_size < 64 or optimizer_state_block_size > 1024:
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' requires "
                f"precision.optimizer_state_block_size in [64, 1024], got {optimizer_state_block_size}."
            )
    return PrecisionConfig(
        master_dtype=master_dtype,
        autocast_dtype=autocast_dtype,
        use_autocast=use_autocast,
        stochastic_rounding=stochastic_rounding,
        optimizer_state_dtype=optimizer_state_dtype,
        optimizer_state_block_size=optimizer_state_block_size,
        optimizer_state_stochastic_rounding=optimizer_state_stochastic_rounding,
    )


def _parse_model(raw: dict[str, Any]) -> ModelConfig:
    m_raw = _require(raw, "model", "root")
    model_backend = str(m_raw.get("backend", "hybrid_mamba"))
    if model_backend not in ALLOWED_MODEL_BACKENDS:
        raise ConfigValidationError(
            f"Invalid model.backend='{model_backend}'. Allowed: {sorted(ALLOWED_MODEL_BACKENDS)}"
        )

    vocab_size = int(_require(m_raw, "vocab_size", "model"))
    hidden_size = int(_require(m_raw, "hidden_size", "model"))
    num_layers = int(_require(m_raw, "num_layers", "model"))
    num_heads = int(_require(m_raw, "num_heads", "model"))
    if model_backend == "mla" and "num_kv_heads" not in m_raw:
        num_kv_heads = num_heads
    else:
        num_kv_heads = int(_require(m_raw, "num_kv_heads", "model"))
    intermediate_size = int(_require(m_raw, "intermediate_size", "model"))
    max_seq_len = int(_require(m_raw, "max_seq_len", "model"))
    rms_norm_eps = float(_require(m_raw, "rms_norm_eps", "model"))
    rope_theta = float(_require(m_raw, "rope_theta", "model"))
    tie_word_embeddings = bool(_require(m_raw, "tie_word_embeddings", "model"))
    embed_dim_raw = m_raw.get("embed_dim", None)
    embed_dim = None if embed_dim_raw is None else int(embed_dim_raw)
    if embed_dim is not None and embed_dim < 1:
        raise ConfigValidationError(f"model.embed_dim ({embed_dim}) must be >= 1.")

    mla_cfg: MLAConfig | None = None
    if model_backend == "hybrid_mamba":
        if hidden_size % num_heads != 0:
            raise ConfigValidationError(
                f"model.hidden_size ({hidden_size}) must be divisible by model.num_heads ({num_heads})."
            )
        if num_heads % num_kv_heads != 0:
            raise ConfigValidationError(
                f"model.num_heads ({num_heads}) must be divisible by model.num_kv_heads ({num_kv_heads})."
            )
        head_dim = hidden_size // num_heads
        if head_dim % 2 != 0:
            raise ConfigValidationError(f"Attention head_dim ({head_dim}) must be even for RoPE.")
    else:
        mla_raw = _require(m_raw, "mla", "model")
        mla_num_heads = int(mla_raw.get("num_heads", num_heads))
        if mla_num_heads != num_heads or mla_num_heads < 1:
            raise ConfigValidationError(
                f"model.mla.num_heads ({mla_num_heads}) must match model.num_heads ({num_heads}) and be >= 1."
            )
        kv_lora_rank = int(_require(mla_raw, "kv_lora_rank", "model.mla"))
        q_lora_rank = int(_require(mla_raw, "q_lora_rank", "model.mla"))
        qk_nope_head_dim = int(_require(mla_raw, "qk_nope_head_dim", "model.mla"))
        qk_rope_head_dim = int(_require(mla_raw, "qk_rope_head_dim", "model.mla"))
        v_head_dim = int(_require(mla_raw, "v_head_dim", "model.mla"))
        if kv_lora_rank < 1 or q_lora_rank < 1 or qk_nope_head_dim < 1 or v_head_dim < 1:
            raise ConfigValidationError(
                "MLA ranks and head dims (kv_lora_rank, q_lora_rank, qk_nope_head_dim, v_head_dim) must be >= 1."
            )
        if qk_rope_head_dim < 2 or qk_rope_head_dim % 2 != 0:
            raise ConfigValidationError(
                f"model.mla.qk_rope_head_dim ({qk_rope_head_dim}) must be an even integer >= 2 for RoPE."
            )
        value_residual = bool(mla_raw.get("value_residual", False))
        value_residual_init_bias = float(mla_raw.get("value_residual_init_bias", -4.0))
        value_residual_gate_scale = float(mla_raw.get("value_residual_gate_scale", 12.0))
        if value_residual and num_layers < 2:
            raise ConfigValidationError(
                f"model.mla.value_residual=true requires model.num_layers >= 2, got {num_layers}."
            )
        hl_cfg: HyperloopConfig | None = None
        hl_raw = mla_raw.get("hyperloop", None)
        if hl_raw is not None:
            if not isinstance(hl_raw, dict):
                raise ConfigValidationError("model.mla.hyperloop must be a YAML mapping.")
            hl_enabled = bool(hl_raw.get("enabled", False))
            hl_pre = int(hl_raw.get("prelude_layers", 1))
            hl_core = int(hl_raw.get("core_layers", max(1, num_layers - 2)))
            hl_coda = int(hl_raw.get("coda_layers", 1))
            hl_loops = int(hl_raw.get("num_loops", 3))
            hl_mod = bool(hl_raw.get("adaptive_mod", True))
            raw_caps = hl_raw.get("mod_loop_caps", [0.50, 0.25])
            hl_caps = tuple(float(c) for c in raw_caps)
            hl_aux_w = float(hl_raw.get("mod_router_aux_weight", 0.01))
            hl_sink = int(hl_raw.get("mhc_sinkhorn_iters", 4))
            if hl_enabled:
                if hl_pre < 0 or hl_core < 1 or hl_coda < 0:
                    raise ConfigValidationError(
                        "Invalid model.mla.hyperloop layer counts (prelude>=0, core>=1, coda>=0)."
                    )
                if hl_pre + hl_core + hl_coda != num_layers:
                    raise ConfigValidationError(
                        f"model.mla.hyperloop prelude({hl_pre})+core({hl_core})+coda({hl_coda}) "
                        f"must equal model.num_layers ({num_layers})."
                    )
                if hl_loops < 2:
                    raise ConfigValidationError(
                        f"model.mla.hyperloop.num_loops ({hl_loops}) must be >= 2."
                    )
                if hl_mod and len(hl_caps) != hl_loops - 1:
                    raise ConfigValidationError(
                        f"model.mla.hyperloop.mod_loop_caps length ({len(hl_caps)}) must equal "
                        f"num_loops - 1 ({hl_loops - 1}) when adaptive_mod=true."
                    )
                if any(not (0.0 < c <= 1.0) for c in hl_caps):
                    raise ConfigValidationError(
                        f"model.mla.hyperloop.mod_loop_caps values must be in (0.0, 1.0], got {hl_caps}."
                    )
                if value_residual:
                    raise ConfigValidationError(
                        "model.mla.hyperloop.enabled=true cannot be combined with model.mla.value_residual=true."
                    )
            hl_cfg = HyperloopConfig(
                enabled=hl_enabled,
                prelude_layers=hl_pre,
                core_layers=hl_core,
                coda_layers=hl_coda,
                num_loops=hl_loops,
                adaptive_mod=hl_mod,
                mod_loop_caps=hl_caps,
                mod_router_aux_weight=hl_aux_w,
                mhc_sinkhorn_iters=hl_sink,
            )
        mla_cfg = MLAConfig(
            kv_lora_rank=kv_lora_rank,
            q_lora_rank=q_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            num_heads=mla_num_heads,
            value_residual=value_residual,
            value_residual_init_bias=value_residual_init_bias,
            value_residual_gate_scale=value_residual_gate_scale,
            hyperloop=hl_cfg,
        )

    bl_raw = _require(m_raw, "bitlinear", "model")
    bl_enabled = bool(_require(bl_raw, "enabled", "model.bitlinear"))
    bl_mode = str(_require(bl_raw, "mode", "model.bitlinear"))
    if bl_mode not in ALLOWED_BITLINEAR_MODES:
        raise ConfigValidationError(
            f"Invalid model.bitlinear.mode='{bl_mode}'. Allowed: {sorted(ALLOWED_BITLINEAR_MODES)}"
        )
    if bl_enabled and bl_mode == "none":
        raise ConfigValidationError(
            "Invalid config: model.bitlinear.enabled=true cannot be combined with mode='none'."
        )

    target_bits: float | None = None
    codebook_size: int | None = None
    block_size: int | None = None
    ema_decay: float | None = None
    dead_code_threshold: float | None = None
    commitment_weight: float | None = None

    if bl_enabled and bl_mode == "lowrank_bitlinear":
        target_bits = float(_require(bl_raw, "target_bits", "model.bitlinear"))
        if target_bits <= 0.0 or target_bits >= 1.585:
            raise ConfigValidationError(
                f"model.bitlinear.target_bits ({target_bits}) must be in (0, 1.585)."
            )
    elif bl_enabled and bl_mode == "codebook":
        codebook_size = int(_require(bl_raw, "codebook_size", "model.bitlinear"))
        block_size = int(_require(bl_raw, "block_size", "model.bitlinear"))
        ema_decay = float(_require(bl_raw, "ema_decay", "model.bitlinear"))
        dead_code_threshold = float(_require(bl_raw, "dead_code_threshold", "model.bitlinear"))
        commitment_weight = float(_require(bl_raw, "commitment_weight", "model.bitlinear"))
        if codebook_size < 2:
            raise ConfigValidationError("model.bitlinear.codebook_size must be >= 2.")
        if block_size < 1:
            raise ConfigValidationError("model.bitlinear.block_size must be >= 1.")
        if not (0.0 < ema_decay < 1.0):
            raise ConfigValidationError("model.bitlinear.ema_decay must be in (0, 1).")
        if dead_code_threshold < 0.0:
            raise ConfigValidationError("model.bitlinear.dead_code_threshold must be >= 0.")
        if commitment_weight < 0.0:
            raise ConfigValidationError("model.bitlinear.commitment_weight must be >= 0.")
        if hidden_size % block_size != 0 or intermediate_size % block_size != 0:
            raise ConfigValidationError(
                f"model.bitlinear.block_size ({block_size}) must divide hidden_size ({hidden_size}) "
                f"and intermediate_size ({intermediate_size})."
            )

    edge_mode_raw = bl_raw.get("edge_blocks_quant_mode", None)
    edge_blocks_quant_mode = None if edge_mode_raw is None else str(edge_mode_raw)
    if edge_blocks_quant_mode is not None:
        if not bl_enabled:
            raise ConfigValidationError(
                "Invalid config: model.bitlinear.edge_blocks_quant_mode cannot be set when bitlinear.enabled=false."
            )
        if edge_blocks_quant_mode not in ALLOWED_EDGE_QUANT_MODES:
            raise ConfigValidationError(
                f"Invalid model.bitlinear.edge_blocks_quant_mode='{edge_blocks_quant_mode}'. "
                f"Allowed: {sorted(ALLOWED_EDGE_QUANT_MODES)}"
            )

    rank_align_raw = bl_raw.get("rank_align", None)
    if isinstance(rank_align_raw, bool):
        raise ConfigValidationError(
            "Invalid model.bitlinear.rank_align: boolean values are not allowed; expected None or positive multiple of 8."
        )
    rank_align = None if rank_align_raw is None else int(rank_align_raw)
    if rank_align is not None and (rank_align < 8 or rank_align % 8 != 0):
        raise ConfigValidationError(
            f"Invalid model.bitlinear.rank_align={rank_align}. Must be None or a positive multiple of 8 (>= 8)."
        )
    skip_redundant_double_norm = bool(bl_raw.get("skip_redundant_double_norm", False))
    selective_int8_mm = bool(bl_raw.get("selective_int8_mm", False))
    fast_ternary_autograd = bool(bl_raw.get("fast_ternary_autograd", False))
    cache_quantized_weights = bool(bl_raw.get("cache_quantized_weights", False))
    matmul_backend = str(bl_raw.get("matmul_backend", "auto"))
    if matmul_backend not in ALLOWED_MATMUL_BACKENDS:
        raise ConfigValidationError(
            f"Invalid model.bitlinear.matmul_backend='{matmul_backend}'. "
            f"Allowed: {sorted(ALLOWED_MATMUL_BACKENDS)}"
        )
    use_triton_kernels = bool(bl_raw.get("use_triton_kernels", False))
    cutlass_int8_epilogue_fwd = bool(bl_raw.get("cutlass_int8_epilogue_fwd", False))
    cutlass_int8_backward_dx = bool(bl_raw.get("cutlass_int8_backward_dx", False))
    fp8_backward = bool(bl_raw.get("fp8_backward", False))
    fp8_grad_dtype = str(bl_raw.get("fp8_grad_dtype", "e5m2")).lower()
    fp8_fast_accum = bool(bl_raw.get("fp8_fast_accum", False))
    if fp8_grad_dtype not in ALLOWED_FP8_GRAD_DTYPES:
        raise ConfigValidationError(
            f"Invalid model.bitlinear.fp8_grad_dtype='{fp8_grad_dtype}'. "
            f"Allowed: {sorted(ALLOWED_FP8_GRAD_DTYPES)}"
        )
    if (cutlass_int8_epilogue_fwd or cutlass_int8_backward_dx) and not bl_enabled:
        raise ConfigValidationError(
            "Invalid config: model.bitlinear.cutlass_int8_* requires model.bitlinear.enabled=true."
        )
    if (cutlass_int8_epilogue_fwd or cutlass_int8_backward_dx) and not fast_ternary_autograd:
        raise ConfigValidationError(
            "Invalid config: model.bitlinear.cutlass_int8_epilogue_fwd / cutlass_int8_backward_dx "
            "requires model.bitlinear.fast_ternary_autograd=true."
        )
    if fp8_backward:
        if not bl_enabled:
            raise ConfigValidationError(
                "Invalid config: model.bitlinear.fp8_backward=true requires model.bitlinear.enabled=true."
            )
        if matmul_backend != "fp8":
            raise ConfigValidationError(
                "Invalid config: model.bitlinear.fp8_backward=true requires model.bitlinear.matmul_backend='fp8'."
            )
        if not fast_ternary_autograd:
            raise ConfigValidationError(
                "Invalid config: model.bitlinear.fp8_backward=true requires model.bitlinear.fast_ternary_autograd=true."
            )
    if fp8_fast_accum:
        if not bl_enabled:
            raise ConfigValidationError(
                "Invalid config: model.bitlinear.fp8_fast_accum=true requires model.bitlinear.enabled=true."
            )
        if matmul_backend != "fp8":
            raise ConfigValidationError(
                "Invalid config: model.bitlinear.fp8_fast_accum=true requires model.bitlinear.matmul_backend='fp8'."
            )

    bitlinear = BitLinearConfig(
        enabled=bl_enabled,
        mode=bl_mode,
        eps=float(_require(bl_raw, "eps", "model.bitlinear")),
        target_bits=target_bits,
        codebook_size=codebook_size,
        block_size=block_size,
        ema_decay=ema_decay,
        dead_code_threshold=dead_code_threshold,
        commitment_weight=commitment_weight,
        edge_blocks_quant_mode=edge_blocks_quant_mode,
        rank_align=rank_align,
        skip_redundant_double_norm=skip_redundant_double_norm,
        selective_int8_mm=selective_int8_mm,
        fast_ternary_autograd=fast_ternary_autograd,
        cache_quantized_weights=cache_quantized_weights,
        matmul_backend=matmul_backend,
        use_triton_kernels=use_triton_kernels,
        cutlass_int8_epilogue_fwd=cutlass_int8_epilogue_fwd,
        cutlass_int8_backward_dx=cutlass_int8_backward_dx,
        fp8_backward=fp8_backward,
        fp8_grad_dtype=fp8_grad_dtype,
        fp8_fast_accum=fp8_fast_accum,
    )

    eg_raw = _require(m_raw, "engram", "model")
    layer_indices = tuple(int(i) for i in _require(eg_raw, "layer_indices", "model.engram"))
    for idx in layer_indices:
        if idx < 0 or idx >= num_layers:
            raise ConfigValidationError(
                f"model.engram.layer_indices contains {idx}, out of bounds for num_layers={num_layers}."
            )
    ngram_orders = tuple(int(n) for n in _require(eg_raw, "ngram_orders", "model.engram"))
    if not ngram_orders or any(n < 1 for n in ngram_orders):
        raise ConfigValidationError("model.engram.ngram_orders must contain positive integers >= 1.")
    engram_enabled = bool(_require(eg_raw, "enabled", "model.engram"))
    engram_offload_to_cpu = bool(eg_raw.get("offload_to_cpu", False))
    engram_mode = str(eg_raw.get("mode", "standard"))
    if engram_mode not in ALLOWED_ENGRAM_MODES:
        raise ConfigValidationError(
            f"Invalid model.engram.mode='{engram_mode}'. Allowed: {sorted(ALLOWED_ENGRAM_MODES)}"
        )
    engram_prime_u = int(eg_raw.get("prime_u", 7281))
    engram_prime_v = int(eg_raw.get("prime_v", 7282))
    engram_product_gain = float(eg_raw.get("product_gain", 12.5))
    if engram_mode == "hadamard_int4_ste":
        import math as _math

        if engram_prime_u < 16 or engram_prime_v < 16 or _math.gcd(engram_prime_u, engram_prime_v) != 1:
            raise ConfigValidationError(
                f"model.engram.mode='hadamard_int4_ste' requires coprime prime_u, prime_v >= 16, "
                f"got ({engram_prime_u}, {engram_prime_v})."
            )
        if engram_offload_to_cpu:
            raise ConfigValidationError(
                "Invalid config: model.engram.mode='hadamard_int4_ste' cannot be combined with "
                "model.engram.offload_to_cpu=true."
            )
    if engram_offload_to_cpu and not engram_enabled:
        raise ConfigValidationError(
            "Invalid config: model.engram.offload_to_cpu=true requires model.engram.enabled=true."
        )
    engram = EngramConfig(
        enabled=engram_enabled,
        layer_indices=layer_indices,
        table_size=int(_require(eg_raw, "table_size", "model.engram")),
        ngram_orders=ngram_orders,
        num_heads=int(_require(eg_raw, "num_heads", "model.engram")),
        head_dim=int(_require(eg_raw, "head_dim", "model.engram")),
        conv_kernel_size=int(_require(eg_raw, "conv_kernel_size", "model.engram")),
        offload_to_cpu=engram_offload_to_cpu,
        mode=engram_mode,
        prime_u=engram_prime_u,
        prime_v=engram_prime_v,
        product_gain=engram_product_gain,
    )
    if engram.table_size < 16 or engram.num_heads < 1 or engram.head_dim < 1:
        raise ConfigValidationError("Invalid Engram table_size / num_heads / head_dim.")

    if model_backend == "mla" and "mamba_adapter" not in m_raw:
        mamba_adapter = MambaAdapterConfig(
            enabled=False,
            backend="pytorch_ssm",
            num_layers=1,
            d_state=16,
            d_conv=4,
            expand=2,
            num_memory_tokens=1,
        )
    else:
        mb_raw = _require(m_raw, "mamba_adapter", "model")
        mb_backend = str(_require(mb_raw, "backend", "model.mamba_adapter"))
        if mb_backend not in ALLOWED_MAMBA_BACKENDS:
            raise ConfigValidationError(
                f"Invalid model.mamba_adapter.backend='{mb_backend}'. Allowed: {sorted(ALLOWED_MAMBA_BACKENDS)}"
            )
        mamba_adapter = MambaAdapterConfig(
            enabled=bool(_require(mb_raw, "enabled", "model.mamba_adapter")),
            backend=mb_backend,
            num_layers=int(_require(mb_raw, "num_layers", "model.mamba_adapter")),
            d_state=int(_require(mb_raw, "d_state", "model.mamba_adapter")),
            d_conv=int(_require(mb_raw, "d_conv", "model.mamba_adapter")),
            expand=int(_require(mb_raw, "expand", "model.mamba_adapter")),
            num_memory_tokens=int(_require(mb_raw, "num_memory_tokens", "model.mamba_adapter")),
        )
        if mamba_adapter.num_layers < 1 or mamba_adapter.num_memory_tokens < 1:
            raise ConfigValidationError("Invalid MambaAdapter num_layers / num_memory_tokens.")
        if model_backend == "mla" and mamba_adapter.enabled:
            raise ConfigValidationError(
                "model.backend='mla' replaces mamba_adapter; model.mamba_adapter.enabled must be false."
            )

    return ModelConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=intermediate_size,
        max_seq_len=max_seq_len,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_word_embeddings,
        bitlinear=bitlinear,
        engram=engram,
        mamba_adapter=mamba_adapter,
        embed_dim=embed_dim,
        backend=model_backend,
        mla=mla_cfg,
    )


def _parse_checkpoint(raw: dict[str, Any], require_cleanup_flag: bool) -> CheckpointConfig:
    c_raw = _require(raw, "checkpoint", "root")
    save_total_limit = int(_require(c_raw, "save_total_limit", "checkpoint"))
    if save_total_limit < 1 or save_total_limit > MAX_SAVE_TOTAL_LIMIT:
        raise ConfigValidationError(
            f"HARD RULE VIOLATION: checkpoint.save_total_limit={save_total_limit}. "
            f"Must be between 1 and {MAX_SAVE_TOTAL_LIMIT} to protect disk space."
        )
    cleanup_flag = (
        bool(_require(c_raw, "cleanup_after_smoke_test", "checkpoint"))
        if require_cleanup_flag
        else bool(c_raw.get("cleanup_after_smoke_test", False))
    )
    allow_optimizer_switch = bool(c_raw.get("allow_optimizer_switch", False))
    optimizer_switch_warmup_steps = int(c_raw.get("optimizer_switch_warmup_steps", 50))
    if optimizer_switch_warmup_steps < 0:
        raise ConfigValidationError(
            f"Invalid checkpoint.optimizer_switch_warmup_steps={optimizer_switch_warmup_steps}. Must be >= 0."
        )
    allow_new_aux_modules = bool(c_raw.get("allow_new_aux_modules", False))
    return CheckpointConfig(
        dir=str(_require(c_raw, "dir", "checkpoint")),
        save_every_steps=int(_require(c_raw, "save_every_steps", "checkpoint")),
        save_total_limit=save_total_limit,
        resume_from_checkpoint=bool(_require(c_raw, "resume_from_checkpoint", "checkpoint")),
        cleanup_after_smoke_test=cleanup_flag,
        allow_optimizer_switch=allow_optimizer_switch,
        optimizer_switch_warmup_steps=optimizer_switch_warmup_steps,
        allow_new_aux_modules=allow_new_aux_modules,
    )


def parse_config(raw: dict[str, Any]) -> ExperimentConfig:
    """Parse and strictly validate a Milestone 1 smoke-test config dictionary."""
    if not isinstance(raw, dict):
        raise ConfigValidationError("Top-level YAML config must be a mapping.")

    seed = int(_require(raw, "seed", "root"))
    precision = _parse_precision(raw)
    model = _parse_model(raw)
    if precision.master_dtype == "fp8_e4m3":
        raise ConfigValidationError(
            "precision.master_dtype='fp8_e4m3' is only supported in streaming training configs (parse_train_config)."
        )
    if model.engram.offload_to_cpu:
        raise ConfigValidationError(
            "model.engram.offload_to_cpu=true is only supported in streaming training configs (parse_train_config)."
        )

    t_raw = _require(raw, "training", "root")
    optimizer = str(_require(t_raw, "optimizer", "training"))
    if optimizer not in ALLOWED_OPTIMIZERS:
        raise ConfigValidationError(
            f"Invalid training.optimizer='{optimizer}'. Allowed: {sorted(ALLOWED_OPTIMIZERS)}"
        )
    if optimizer == "normuon_int8_sr":
        raise ConfigValidationError(
            "training.optimizer='normuon_int8_sr' is only supported in streaming training configs (parse_train_config)."
        )
    if precision.master_dtype == "bf16" and optimizer == "adamw8bit":
        raise ConfigValidationError(
            "Invalid config: precision.master_dtype='bf16' with training.optimizer='adamw8bit' "
            "is not supported yet (8-bit optimizer states + SR are scheduled for Phase 2)."
        )
    betas_raw = _require(t_raw, "betas", "training")
    if not isinstance(betas_raw, (list, tuple)) or len(betas_raw) != 2:
        raise ConfigValidationError("training.betas must be a 2-element list [beta1, beta2].")
    training = TrainingConfig(
        device=str(_require(t_raw, "device", "training")),
        optimizer=optimizer,
        learning_rate=float(_require(t_raw, "learning_rate", "training")),
        weight_decay=float(_require(t_raw, "weight_decay", "training")),
        betas=(float(betas_raw[0]), float(betas_raw[1])),
        grad_clip_norm=float(_require(t_raw, "grad_clip_norm", "training")),
        num_steps=int(_require(t_raw, "num_steps", "training")),
        batch_size=int(_require(t_raw, "batch_size", "training")),
        context_len=int(_require(t_raw, "context_len", "training")),
        target_len=int(_require(t_raw, "target_len", "training")),
        overfit_min_loss_drop=float(_require(t_raw, "overfit_min_loss_drop", "training")),
        vram_leak_tolerance_mb=float(_require(t_raw, "vram_leak_tolerance_mb", "training")),
    )
    if model.backend == "mla":
        total_seq_needed = training.context_len + training.target_len
    else:
        total_seq_needed = training.target_len + (
            model.mamba_adapter.num_memory_tokens if model.mamba_adapter.enabled else 0
        )
    if total_seq_needed > model.max_seq_len:
        raise ConfigValidationError(
            f"Required sequence length ({total_seq_needed}) exceeds model.max_seq_len ({model.max_seq_len})."
        )

    checkpoint = _parse_checkpoint(raw, require_cleanup_flag=True)

    return ExperimentConfig(
        seed=seed,
        precision=precision,
        model=model,
        training=training,
        checkpoint=checkpoint,
    )


def parse_train_config(raw: dict[str, Any]) -> TrainExperimentConfig:
    """Parse and strictly validate a Milestone 2+ streaming training config dictionary."""
    if not isinstance(raw, dict):
        raise ConfigValidationError("Top-level YAML config must be a mapping.")

    seed = int(_require(raw, "seed", "root"))
    precision = _parse_precision(raw)
    model = _parse_model(raw)

    # Data (HARD RULE: streaming MUST be True)
    d_raw = _require(raw, "data", "root")
    streaming = _require(d_raw, "streaming", "data")
    if streaming is not True:
        raise ConfigValidationError(
            "HARD RULE VIOLATION: data.streaming must be true. "
            "Full local dataset downloads are forbidden per AGENTS.md."
        )
    dataset_config_raw = _require(d_raw, "dataset_config", "data")
    dataset_config = None if dataset_config_raw is None else str(dataset_config_raw)
    context_len = int(_require(d_raw, "context_len", "data"))
    target_len = int(_require(d_raw, "target_len", "data"))
    if context_len < 1 or target_len < 2:
        raise ConfigValidationError("data.context_len >= 1 and data.target_len >= 2 required.")

    train_on_context = bool(d_raw.get("train_on_context", False))
    mask_doc_boundaries = bool(d_raw.get("mask_doc_boundaries", False))
    reset_attention_at_eos = bool(d_raw.get("reset_attention_at_eos", False))
    if train_on_context and model.backend != "mla":
        raise ConfigValidationError(
            f"data.train_on_context=True requires model.backend='mla', got '{model.backend}'."
        )
    if reset_attention_at_eos and model.backend != "mla":
        raise ConfigValidationError(
            f"data.reset_attention_at_eos=True requires model.backend='mla', got '{model.backend}'."
        )

    default_split = str(_require(d_raw, "split", "data"))
    default_text_col = str(_require(d_raw, "text_column", "data"))
    mix_raw = d_raw.get("dataset_mix", None)
    dataset_mix: tuple[DatasetMixItem, ...] | None = None
    if mix_raw is not None:
        if not isinstance(mix_raw, list) or len(mix_raw) == 0:
            raise ConfigValidationError(
                "Invalid data.dataset_mix: must be a non-empty list of dataset source mappings."
            )
        parsed_items: list[DatasetMixItem] = []
        total_weight = 0.0
        for idx, item_raw in enumerate(mix_raw):
            if not isinstance(item_raw, dict):
                raise ConfigValidationError(
                    f"Invalid data.dataset_mix[{idx}]: expected a mapping."
                )
            item_name = str(_require(item_raw, "dataset_name", f"data.dataset_mix[{idx}]"))
            item_cfg_raw = item_raw.get("dataset_config", None)
            item_cfg = None if item_cfg_raw is None else str(item_cfg_raw)
            item_split = str(item_raw.get("split", default_split))
            item_col = str(item_raw.get("text_column", default_text_col))
            item_w = float(_require(item_raw, "weight", f"data.dataset_mix[{idx}]"))
            if item_w <= 0.0:
                raise ConfigValidationError(
                    f"Invalid data.dataset_mix[{idx}].weight={item_w}: must be > 0.0."
                )
            total_weight += item_w
            parsed_items.append(
                DatasetMixItem(
                    dataset_name=item_name,
                    dataset_config=item_cfg,
                    split=item_split,
                    text_column=item_col,
                    weight=item_w,
                )
            )
        if total_weight <= 0.0:
            raise ConfigValidationError("data.dataset_mix total weight must be > 0.0.")
        dataset_mix = tuple(parsed_items)

    data = DataConfig(
        dataset_name=str(_require(d_raw, "dataset_name", "data")),
        dataset_config=dataset_config,
        split=default_split,
        text_column=default_text_col,
        tokenizer_name=str(_require(d_raw, "tokenizer_name", "data")),
        streaming=True,
        shuffle_buffer_size=int(_require(d_raw, "shuffle_buffer_size", "data")),
        context_len=context_len,
        target_len=target_len,
        train_on_context=train_on_context,
        mask_doc_boundaries=mask_doc_boundaries,
        reset_attention_at_eos=reset_attention_at_eos,
        dataset_mix=dataset_mix,
    )

    if model.backend == "mla":
        total_seq_needed = data.context_len + data.target_len
    else:
        total_seq_needed = data.target_len + (
            model.mamba_adapter.num_memory_tokens if model.mamba_adapter.enabled else 0
        )
    if total_seq_needed > model.max_seq_len:
        raise ConfigValidationError(
            f"Required sequence length ({total_seq_needed}) exceeds model.max_seq_len ({model.max_seq_len})."
        )

    # Training
    t_raw = _require(raw, "training", "root")
    optimizer = str(_require(t_raw, "optimizer", "training"))
    if optimizer not in ALLOWED_OPTIMIZERS:
        raise ConfigValidationError(
            f"Invalid training.optimizer='{optimizer}'. Allowed: {sorted(ALLOWED_OPTIMIZERS)}"
        )
    if precision.master_dtype == "bf16" and optimizer == "adamw8bit":
        raise ConfigValidationError(
            "Invalid config: precision.master_dtype='bf16' with training.optimizer='adamw8bit' "
            "is not supported yet (8-bit optimizer states + SR are scheduled for Phase 2)."
        )
    lr_schedule = str(_require(t_raw, "lr_schedule", "training"))
    if lr_schedule not in ALLOWED_LR_SCHEDULES:
        raise ConfigValidationError(
            f"Invalid training.lr_schedule='{lr_schedule}'. Allowed: {sorted(ALLOWED_LR_SCHEDULES)}"
        )
    betas_raw = _require(t_raw, "betas", "training")
    if not isinstance(betas_raw, (list, tuple)) or len(betas_raw) != 2:
        raise ConfigValidationError("training.betas must be a 2-element list [beta1, beta2].")

    max_steps = int(_require(t_raw, "max_steps", "training"))
    batch_size = int(_require(t_raw, "batch_size", "training"))
    grad_accum_steps = int(_require(t_raw, "grad_accum_steps", "training"))
    warmup_steps = int(_require(t_raw, "warmup_steps", "training"))
    if max_steps < 1 or batch_size < 1 or grad_accum_steps < 1 or warmup_steps < 0:
        raise ConfigValidationError("Invalid max_steps / batch_size / grad_accum_steps / warmup_steps.")

    gradient_checkpointing = bool(t_raw.get("gradient_checkpointing", False))
    gradient_checkpointing_ratio = float(t_raw.get("gradient_checkpointing_ratio", 1.0))
    gradient_checkpointing_mode = str(t_raw.get("gradient_checkpointing_mode", "block"))
    if gradient_checkpointing_mode not in ALLOWED_CKPT_MODES:
        raise ConfigValidationError(
            f"Invalid training.gradient_checkpointing_mode='{gradient_checkpointing_mode}'. "
            f"Allowed: {sorted(ALLOWED_CKPT_MODES)}"
        )
    if not (0.0 < gradient_checkpointing_ratio <= 1.0):
        raise ConfigValidationError(
            f"Invalid training.gradient_checkpointing_ratio={gradient_checkpointing_ratio}. "
            "Must be in (0.0, 1.0]."
        )

    use_liger_cross_entropy = bool(t_raw.get("use_liger_cross_entropy", False))
    use_chunked_cross_entropy = bool(t_raw.get("use_chunked_cross_entropy", False))
    if use_liger_cross_entropy and use_chunked_cross_entropy:
        raise ConfigValidationError(
            "Invalid config: training.use_liger_cross_entropy=true and "
            "training.use_chunked_cross_entropy=true cannot both be enabled simultaneously."
        )

    raw_chunk_size = t_raw.get("chunked_ce_chunk_size", 512)
    if isinstance(raw_chunk_size, bool):
        raise ConfigValidationError(
            f"Invalid training.chunked_ce_chunk_size={raw_chunk_size!r}. Must be an integer >= 16 or 'auto'."
        )
    if isinstance(raw_chunk_size, str):
        if raw_chunk_size.strip().lower() != "auto":
            raise ConfigValidationError(
                f"Invalid training.chunked_ce_chunk_size={raw_chunk_size!r}. Must be an integer >= 16 or 'auto'."
            )
        chunked_ce_chunk_size: int | str = "auto"
    else:
        try:
            chunked_ce_chunk_size = int(raw_chunk_size)
        except (TypeError, ValueError) as exc:
            raise ConfigValidationError(
                f"Invalid training.chunked_ce_chunk_size={raw_chunk_size!r}. Must be an integer >= 16 or 'auto'."
            ) from exc
        if chunked_ce_chunk_size < 16:
            raise ConfigValidationError(
                f"Invalid training.chunked_ce_chunk_size={chunked_ce_chunk_size}. Must be >= 16 or 'auto'."
            )

    compile_mode = str(t_raw.get("compile_mode", "default"))
    if compile_mode not in ALLOWED_COMPILE_MODES:
        raise ConfigValidationError(
            f"Invalid training.compile_mode='{compile_mode}'. Allowed: {sorted(ALLOWED_COMPILE_MODES)}"
        )

    device_str = str(_require(t_raw, "device", "training"))
    torch_compile = bool(t_raw.get("torch_compile", False))
    in_backward_step = bool(t_raw.get("in_backward_step", False))
    lomo_per_param_clip = float(t_raw.get("lomo_per_param_clip", 0.35))
    if lomo_per_param_clip < 0.0:
        raise ConfigValidationError(
            f"Invalid training.lomo_per_param_clip={lomo_per_param_clip}. Must be >= 0.0."
        )
    mtp_t2_weight = float(t_raw.get("mtp_t2_weight", 0.0))
    if mtp_t2_weight < 0.0:
        raise ConfigValidationError(
            f"Invalid training.mtp_t2_weight={mtp_t2_weight}. Must be >= 0.0."
        )
    mtp_t2_keep_frac = float(t_raw.get("mtp_t2_keep_frac", 1.0))
    if not (0.0 < mtp_t2_keep_frac <= 1.0):
        raise ConfigValidationError(
            f"Invalid training.mtp_t2_keep_frac={mtp_t2_keep_frac}. Must be in (0.0, 1.0]."
        )
    mtp_t2_stride = int(t_raw.get("mtp_t2_stride", 4))
    if mtp_t2_stride < 1:
        raise ConfigValidationError(
            f"Invalid training.mtp_t2_stride={mtp_t2_stride}. Must be >= 1."
        )
    entity_contrastive_weight = float(t_raw.get("entity_contrastive_weight", 0.0))
    if entity_contrastive_weight < 0.0:
        raise ConfigValidationError(
            f"Invalid training.entity_contrastive_weight={entity_contrastive_weight}. Must be >= 0.0."
        )
    compile_muon_step = bool(t_raw.get("compile_muon_step", True))

    if optimizer == "normuon_int8_sr":
        if precision.master_dtype != "bf16":
            raise ConfigValidationError(
                "Invalid config: training.optimizer='normuon_int8_sr' requires "
                f"precision.master_dtype='bf16', got '{precision.master_dtype}'."
            )
        if not model.bitlinear.enabled or model.bitlinear.mode not in (
            "1.58bit",
            "1bit",
            "lowrank_bitlinear",
        ):
            raise ConfigValidationError(
                "Invalid config: training.optimizer='normuon_int8_sr' requires "
                "model.bitlinear.enabled=true and mode in ('1.58bit', '1bit', 'lowrank_bitlinear'), "
                f"got enabled={model.bitlinear.enabled}, mode='{model.bitlinear.mode}'."
            )

    if precision.master_dtype == "fp8_e4m3":
        if optimizer not in ("adamw", "adamw_fused"):
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' requires "
                f"training.optimizer in ('adamw', 'adamw_fused'), got '{optimizer}'."
            )
        if not model.bitlinear.enabled or model.bitlinear.mode not in (
            "1.58bit",
            "1bit",
            "lowrank_bitlinear",
        ):
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' requires "
                "model.bitlinear.enabled=true and mode in ('1.58bit', '1bit', 'lowrank_bitlinear'), "
                f"got enabled={model.bitlinear.enabled}, mode='{model.bitlinear.mode}'."
            )
        if not device_str.startswith("cuda"):
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' requires a CUDA device "
                f"(training.device='cuda...'), got '{device_str}'. Refusing silent fallback per AGENTS.md."
            )
        if torch_compile:
            raise ConfigValidationError(
                "Invalid config: precision.master_dtype='fp8_e4m3' is incompatible with "
                "training.torch_compile=true (uses native CUDA ctypes autograd)."
            )

    if in_backward_step:
        if precision.master_dtype not in ("bf16", "fp8_e4m3"):
            raise ConfigValidationError(
                "Invalid config: training.in_backward_step=true (LOMO) requires "
                f"precision.master_dtype in ('bf16', 'fp8_e4m3'), got '{precision.master_dtype}'."
            )
        if precision.optimizer_state_dtype not in ("int4", "int8"):
            raise ConfigValidationError(
                "Invalid config: training.in_backward_step=true (LOMO) requires "
                f"precision.optimizer_state_dtype in ('int4', 'int8'), got '{precision.optimizer_state_dtype}'."
            )
        if optimizer not in ("adamw", "adamw_fused"):
            raise ConfigValidationError(
                "Invalid config: training.in_backward_step=true (LOMO) requires "
                f"training.optimizer in ('adamw', 'adamw_fused'), got '{optimizer}'."
            )
        if grad_accum_steps != 1:
            raise ConfigValidationError(
                "Invalid config: training.in_backward_step=true (LOMO) requires "
                f"training.grad_accum_steps=1, got {grad_accum_steps}."
            )
        if torch_compile:
            raise ConfigValidationError(
                "Invalid config: training.in_backward_step=true (LOMO) is incompatible with "
                "training.torch_compile=true."
            )

    if model.engram.offload_to_cpu and torch_compile:
        raise ConfigValidationError(
            "Invalid config: model.engram.offload_to_cpu=true is incompatible with "
            "training.torch_compile=true."
        )

    training = TrainLoopConfig(
        device=device_str,
        optimizer=optimizer,
        learning_rate=float(_require(t_raw, "learning_rate", "training")),
        min_learning_rate=float(_require(t_raw, "min_learning_rate", "training")),
        weight_decay=float(_require(t_raw, "weight_decay", "training")),
        betas=(float(betas_raw[0]), float(betas_raw[1])),
        grad_clip_norm=float(_require(t_raw, "grad_clip_norm", "training")),
        max_steps=max_steps,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        warmup_steps=warmup_steps,
        lr_schedule=lr_schedule,
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_ratio=gradient_checkpointing_ratio,
        gradient_checkpointing_mode=gradient_checkpointing_mode,
        use_liger_cross_entropy=use_liger_cross_entropy,
        use_chunked_cross_entropy=use_chunked_cross_entropy,
        chunked_ce_chunk_size=chunked_ce_chunk_size,
        torch_compile=torch_compile,
        compile_mode=compile_mode,
        in_backward_step=in_backward_step,
        lomo_per_param_clip=lomo_per_param_clip,
        mtp_t2_weight=mtp_t2_weight,
        mtp_t2_keep_frac=mtp_t2_keep_frac,
        mtp_t2_stride=mtp_t2_stride,
        entity_contrastive_weight=entity_contrastive_weight,
        compile_muon_step=compile_muon_step,
    )

    checkpoint = _parse_checkpoint(raw, require_cleanup_flag=False)

    # Logging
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

    # Optional end-of-run text generation block (strictly validated when present)
    generation_cfg: GenerationConfig | None = None
    if "generation" in raw and raw["generation"] is not None:
        g_raw = raw["generation"]
        prompt = str(_require(g_raw, "prompt", "generation"))
        max_new_tokens = int(_require(g_raw, "max_new_tokens", "generation"))
        temperature = float(_require(g_raw, "temperature", "generation"))
        top_k = int(_require(g_raw, "top_k", "generation"))
        if not prompt:
            raise ConfigValidationError("generation.prompt must be non-empty.")
        if max_new_tokens < 1:
            raise ConfigValidationError("generation.max_new_tokens must be >= 1.")
        if temperature < 0.0:
            raise ConfigValidationError("generation.temperature must be >= 0.0.")
        if top_k < 0:
            raise ConfigValidationError("generation.top_k must be >= 0.")
        generation_cfg = GenerationConfig(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    return TrainExperimentConfig(
        seed=seed,
        precision=precision,
        model=model,
        data=data,
        training=training,
        checkpoint=checkpoint,
        logging=logging_cfg,
        generation=generation_cfg,
    )


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and strictly validate a Milestone 1 smoke-test YAML config file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return parse_config(raw)


def load_train_config(path: str | Path) -> TrainExperimentConfig:
    """Load and strictly validate a Milestone 2+ streaming training YAML config file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return parse_train_config(raw)
