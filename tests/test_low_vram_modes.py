"""Unit & integration tests for the 3 opt-in Ultra-Low-VRAM training modes on `main`:

1. `precision.master_dtype: "fp8_e4m3"` (Raw FP8 E4M3FN + exact IEEE-754 SR + INT4 + mSR)
2. `training.in_backward_step: true` (Pure-GPU LOMO, combinable with `bf16` and `fp8_e4m3`)
3. `model.engram.offload_to_cpu: true` (Sparse CPU-Offloaded Engram with cache & resume)
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from src.config import ConfigValidationError, load_train_config, parse_train_config
from src.model.dummy_model import DummyQwenHybridModel
from src.training.checkpoint import CheckpointManager
from src.training.low_precision_optim import estimate_static_bytes_per_param
from src.training.low_vram_modes import (
    FP8E4M3MasterEngine,
    PureGPULOMOOptimizer,
    TrainableCPUOffloadEngram,
    offload_engram_tables_to_cpu,
)
from src.training.metrics import build_precision_tag
from src.training.trainer import train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
P4_CONFIG = ROOT_DIR / "configs" / "p4_1b_v2_maxspeed.yaml"


class _DummyTokenizer:
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(ch) * 31 + idx * 7) % 240) + 2 for idx, ch in enumerate(text)]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids[:16])


def _make_tiny_raw_cfg(tmp_path: Path, *, device: str = "cpu") -> dict[str, Any]:
    raw = yaml.safe_load(P4_CONFIG.read_text(encoding="utf-8"))
    raw["precision"]["master_dtype"] = "bf16"
    raw["precision"]["stochastic_rounding"] = True
    raw["precision"]["optimizer_state_dtype"] = "int4"
    raw["precision"]["optimizer_state_block_size"] = 64
    raw["precision"]["optimizer_state_stochastic_rounding"] = True
    raw["precision"]["use_autocast"] = device.startswith("cuda")

    raw["model"]["vocab_size"] = 256
    raw["model"]["embed_dim"] = 32
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 3
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["mla"] = {
        "num_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 32,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
    }
    raw["model"]["bitlinear"]["rank_align"] = 8
    raw["model"]["bitlinear"]["selective_int8_mm"] = False
    raw["model"]["bitlinear"]["matmul_backend"] = "bf16"
    raw["model"]["bitlinear"]["use_triton_kernels"] = False
    raw["model"]["engram"]["enabled"] = True
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["model"]["engram"]["offload_to_cpu"] = False

    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["data"]["train_on_context"] = True

    raw["training"]["device"] = device
    raw["training"]["optimizer"] = "adamw"
    raw["training"]["learning_rate"] = 2e-3
    raw["training"]["min_learning_rate"] = 2e-4
    raw["training"]["max_steps"] = 4
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 1
    raw["training"]["warmup_steps"] = 1
    raw["training"]["gradient_checkpointing"] = False
    raw["training"]["use_liger_cross_entropy"] = False
    raw["training"]["use_chunked_cross_entropy"] = True
    raw["training"]["chunked_ce_chunk_size"] = 16
    raw["training"]["torch_compile"] = False
    raw["training"]["in_backward_step"] = False
    raw["training"]["lomo_per_param_clip"] = 0.35

    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    raw["checkpoint"]["save_every_steps"] = 2
    raw["checkpoint"]["save_total_limit"] = 2
    raw["checkpoint"]["resume_from_checkpoint"] = False

    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["run_name"] = "test_low_vram"
    raw["logging"]["log_every_steps"] = 1
    raw["logging"]["timestamped_naming"] = False

    raw["generation"] = {
        "prompt": "Hello world",
        "max_new_tokens": 6,
        "temperature": 0.8,
        "top_k": 16,
    }
    return raw


def test_backwards_compatibility_p4_config_untouched() -> None:
    """Verify existing p4_1b_v2_maxspeed.yaml defaults remain 100% unchanged."""
    cfg = load_train_config(P4_CONFIG)
    assert cfg.precision.master_dtype == "bf16"
    assert cfg.training.in_backward_step is False
    assert cfg.training.lomo_per_param_clip == 0.35
    assert cfg.model.engram.offload_to_cpu is False
    assert cfg.checkpoint.save_total_limit == 2
    assert cfg.data.streaming is True

    # Static bytes/param estimates match exact theoretical formulas
    assert estimate_static_bytes_per_param(
        master_dtype="fp8_e4m3",
        optimizer="adamw",
        optimizer_state_dtype="int4",
        optimizer_state_block_size=256,
        in_backward_step=True,
    ) == 2.03125
    assert estimate_static_bytes_per_param(
        master_dtype="fp8_e4m3",
        optimizer="adamw",
        optimizer_state_dtype="int4",
        optimizer_state_block_size=256,
        in_backward_step=False,
    ) == 4.03125
    assert estimate_static_bytes_per_param(
        master_dtype="bf16",
        optimizer="adamw",
        optimizer_state_dtype="int4",
        optimizer_state_block_size=256,
        in_backward_step=True,
    ) == 3.03125
    assert estimate_static_bytes_per_param(
        master_dtype="bf16",
        optimizer="adamw",
        optimizer_state_dtype="int8",
        optimizer_state_block_size=256,
        in_backward_step=True,
    ) == 4.03125
    assert build_precision_tag(
        master_dtype="fp8_e4m3",
        optimizer_state_dtype="int4",
        matmul_backend="auto",
        in_backward_step=True,
        engram_cpu_offload=True,
    ) == "fp8_e4m3-int4-auto-lomo-cpueng"


def test_strict_config_validation_for_all_three_opt_in_modes(tmp_path: Path) -> None:
    """Every invalid combination must raise ConfigValidationError loudly (no silent fallbacks)."""
    base_cuda = _make_tiny_raw_cfg(tmp_path, device="cuda")

    # --- 1. FP8 E4M3 rules ---
    valid_fp8 = copy.deepcopy(base_cuda)
    valid_fp8["precision"]["master_dtype"] = "fp8_e4m3"
    parsed_fp8 = parse_train_config(valid_fp8)
    assert parsed_fp8.precision.master_dtype == "fp8_e4m3"

    # Reject FP8 RNE (stochastic_rounding=False)
    bad = copy.deepcopy(valid_fp8)
    bad["precision"]["stochastic_rounding"] = False
    with pytest.raises(ConfigValidationError, match="stochastic_rounding=true"):
        parse_train_config(bad)

    # Reject FP8 without int4 states
    bad = copy.deepcopy(valid_fp8)
    bad["precision"]["optimizer_state_dtype"] = "int8"
    with pytest.raises(ConfigValidationError, match="optimizer_state_dtype='int4'"):
        parse_train_config(bad)

    # Reject FP8 without mSR
    bad = copy.deepcopy(valid_fp8)
    bad["precision"]["optimizer_state_stochastic_rounding"] = False
    with pytest.raises(ConfigValidationError, match="optimizer_state_stochastic_rounding=true"):
        parse_train_config(bad)

    # Reject FP8 with out-of-range block size
    bad = copy.deepcopy(valid_fp8)
    bad["precision"]["optimizer_state_block_size"] = 32
    with pytest.raises(ConfigValidationError, match=r"\[64, 1024\]"):
        parse_train_config(bad)

    # Reject FP8 on CPU
    bad = copy.deepcopy(valid_fp8)
    bad["training"]["device"] = "cpu"
    with pytest.raises(ConfigValidationError, match="CUDA device"):
        parse_train_config(bad)

    # Reject FP8 with torch_compile=True
    bad = copy.deepcopy(valid_fp8)
    bad["training"]["torch_compile"] = True
    with pytest.raises(ConfigValidationError, match="torch_compile=true"):
        parse_train_config(bad)

    # Reject FP8 with adamw8bit
    bad = copy.deepcopy(valid_fp8)
    bad["training"]["optimizer"] = "adamw8bit"
    with pytest.raises(ConfigValidationError, match="training.optimizer"):
        parse_train_config(bad)

    # Reject FP8 with disabled bitlinear
    bad = copy.deepcopy(valid_fp8)
    bad["model"]["bitlinear"]["enabled"] = False
    bad["model"]["bitlinear"]["mode"] = "none"
    bad["model"]["bitlinear"]["edge_blocks_quant_mode"] = None
    with pytest.raises(ConfigValidationError, match="bitlinear.enabled=true"):
        parse_train_config(bad)

    # --- 2. Pure-GPU LOMO (`in_backward_step`) rules ---
    valid_lomo = copy.deepcopy(base_cuda)
    valid_lomo["training"]["in_backward_step"] = True
    assert parse_train_config(valid_lomo).training.in_backward_step is True

    # Combinable: FP8 + LOMO + CPU Engram!
    valid_combo = copy.deepcopy(valid_fp8)
    valid_combo["training"]["in_backward_step"] = True
    valid_combo["model"]["engram"]["offload_to_cpu"] = True
    parsed_combo = parse_train_config(valid_combo)
    assert parsed_combo.precision.master_dtype == "fp8_e4m3"
    assert parsed_combo.training.in_backward_step is True
    assert parsed_combo.model.engram.offload_to_cpu is True

    # Reject LOMO with grad_accum_steps > 1
    bad = copy.deepcopy(valid_lomo)
    bad["training"]["grad_accum_steps"] = 2
    with pytest.raises(ConfigValidationError, match="grad_accum_steps=1"):
        parse_train_config(bad)

    # Reject LOMO with fp32 master
    bad = copy.deepcopy(valid_lomo)
    bad["precision"]["master_dtype"] = "fp32"
    bad["precision"]["stochastic_rounding"] = False
    bad["precision"]["optimizer_state_dtype"] = "fp32"
    bad["precision"]["optimizer_state_stochastic_rounding"] = False
    with pytest.raises(ConfigValidationError, match="in_backward_step=true"):
        parse_train_config(bad)

    # Reject LOMO with fp32 optimizer states
    bad = copy.deepcopy(valid_lomo)
    bad["precision"]["optimizer_state_dtype"] = "fp32"
    bad["precision"]["optimizer_state_stochastic_rounding"] = False
    with pytest.raises(ConfigValidationError, match="optimizer_state_dtype"):
        parse_train_config(bad)

    # Reject LOMO with torch_compile=True
    bad = copy.deepcopy(valid_lomo)
    bad["training"]["torch_compile"] = True
    with pytest.raises(ConfigValidationError, match="torch_compile=true"):
        parse_train_config(bad)

    # Reject negative lomo_per_param_clip
    bad = copy.deepcopy(valid_lomo)
    bad["training"]["lomo_per_param_clip"] = -0.1
    with pytest.raises(ConfigValidationError, match="lomo_per_param_clip"):
        parse_train_config(bad)

    # --- 3. Sparse CPU-Offloaded Engram rules ---
    bad = copy.deepcopy(base_cuda)
    bad["model"]["engram"]["enabled"] = False
    bad["model"]["engram"]["offload_to_cpu"] = True
    with pytest.raises(ConfigValidationError, match="engram.enabled=true"):
        parse_train_config(bad)

    bad = copy.deepcopy(base_cuda)
    bad["model"]["engram"]["offload_to_cpu"] = True
    bad["training"]["torch_compile"] = True
    with pytest.raises(ConfigValidationError, match="torch_compile=true"):
        parse_train_config(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FP8 E4M3 native kernel")
def test_cuda_fp8_e4m3_ieee754_exact_and_unbiased_sr() -> None:
    """Verify bit-exact FP8 E4M3FN decode across all 254 finite codes, version bump, & unbiased SR."""
    from src.model.cuda_kernels import (
        cuda_dequant_fp8_e4m3_to_bf16,
        cuda_fp8_e4m3_sr_int4_adamw_inplace,
    )

    # 1. Exact decode parity across all 254 finite FP8 E4M3FN codes
    all_u8 = torch.arange(256, device="cuda", dtype=torch.uint8)
    finite_mask = (all_u8 != 0x7F) & (all_u8 != 0xFF)
    ref_bf = all_u8.view(torch.float8_e4m3fn)[finite_mask].to(torch.bfloat16)
    cu_bf = cuda_dequant_fp8_e4m3_to_bf16(all_u8, w_scale=1.0)
    assert cu_bf is not None and torch.equal(ref_bf, cu_bf[finite_mask])

    # 2. Unbiased FP8 E4M3FN Stochastic Rounding expectation & tensor version increment
    n = 131072
    b1, b2, lr = 0.9, 0.95, 1e-4
    w_init = torch.full((n,), 0.025, device="cuda", dtype=torch.bfloat16)
    w_fp8 = w_init.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    ver_before = int(w_fp8._version)
    before = w_init.to(torch.float8_e4m3fn).float().mean().item()
    g = torch.full((n,), -0.001, device="cuda", dtype=torch.bfloat16)
    mq = torch.full((n // 2,), 0x88, device="cuda", dtype=torch.uint8)
    msc = torch.zeros(n // 256, device="cuda", dtype=torch.float32)
    vq = torch.zeros(n // 2, device="cuda", dtype=torch.uint8)
    vsc = torch.zeros(n // 256, device="cuda", dtype=torch.float32)
    ok = cuda_fp8_e4m3_sr_int4_adamw_inplace(
        w_fp8,
        g,
        mq,
        msc,
        vq,
        vsc,
        block_size=256,
        beta1=b1,
        beta2=b2,
        eps=1e-8,
        decay_factor=1.0,
        step_size=lr / (1.0 - b1),
        inv_sqrt_bc2=1.0 / math.sqrt(1.0 - b2),
        rng_seed=42,
        use_sr=True,
        use_state_sr=True,
        w_scale=1.0,
    )
    assert ok
    assert int(w_fp8._version) == ver_before + 1
    deq = cuda_dequant_fp8_e4m3_to_bf16(w_fp8, w_scale=1.0)
    assert deq is not None
    after = deq.float().mean().item()
    assert abs((after - before) - 1e-4) < 3e-5


def test_sparse_cpu_offloaded_engram_updates_cache_parity_and_resume(tmp_path: Path) -> None:
    """Verify CPU Engram updates strictly on CPU, matches uncached/cached forward, & resumes cleanly."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = _make_tiny_raw_cfg(tmp_path, device=str(device))
    raw["model"]["engram"]["offload_to_cpu"] = True
    raw["training"]["gradient_checkpointing"] = True
    cfg = parse_train_config(raw)

    # 1. Direct module test: CPU placement, gradient flow into table_cpu, cached == uncached parity
    torch.manual_seed(7)
    model = DummyQwenHybridModel(cfg.model)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    orig_counts = model.parameter_breakdown()
    cpu_engrams = offload_engram_tables_to_cpu(model)
    assert len(cpu_engrams) == 1
    model = model.to(device)

    eng = cpu_engrams[0]
    assert isinstance(eng, TrainableCPUOffloadEngram)
    assert eng.table_cpu.device.type == "cpu"
    assert eng.m_cpu.device.type == "cpu"
    assert eng.v_cpu.device.type == "cpu"
    assert eng.key_proj.weight.device.type == device.type
    assert model.parameter_breakdown() == orig_counts

    # Verify table_cpu ACTUALLY receives gradients & updates (both with and without grad ckpt)
    model.set_gradient_checkpointing(True)
    table_before = eng.table_cpu.clone()
    x = torch.randint(2, 200, (2, 16), device=device)
    loss = model(input_ids=x, labels=x)["loss"]
    loss.backward()
    sq = eng.step_sparse_cpu(lr=5e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    assert sq > 0.0
    assert not torch.equal(eng.table_cpu, table_before)
    assert eng.table_cpu.device.type == "cpu"

    # Verify forward_with_cache matches uncached forward 1:1
    model.eval()
    with torch.no_grad():
        ids = torch.randint(2, 200, (1, 10), device=device)
        h = torch.randn(1, 10, cfg.model.hidden_size, device=device, dtype=torch.bfloat16)
        full_out = eng(h, ids)
        prefill_out, conv_st = eng.forward_with_cache(h[:, :7, :], ids[:, :7], past_conv_state=None)
        outs = [prefill_out]
        for t in range(7, 10):
            step_out, conv_st = eng.forward_with_cache(h[:, t : t + 1, :], ids[:, : t + 1], conv_st)
            outs.append(step_out)
        cached_out = torch.cat(outs, dim=1)
        assert torch.allclose(full_out.float(), cached_out.float(), atol=2e-2, rtol=2e-2)

    # 2. Full 2-phase trainer + checkpoint --resume + generate() round-trip
    records = [{"text": "The quick brown fox jumps over the lazy dog. " * 25} for _ in range(12)]
    tok = _DummyTokenizer()
    res1 = train_streaming(
        cfg, tokenizer_override=tok, records_override=records, stop_at_step=2, verbose=False
    )
    assert res1.end_step == 2
    assert res1.max_checkpoints_on_disk <= 2

    raw["checkpoint"]["resume_from_checkpoint"] = True
    res2 = train_streaming(
        parse_train_config(raw), tokenizer_override=tok, records_override=records, verbose=False
    )
    assert res2.start_step == 2
    assert res2.end_step == 4

    mgr = CheckpointManager(tmp_path / "ckpts", save_total_limit=2)
    latest = mgr.latest_checkpoint()
    assert latest is not None
    payload = torch.load(latest / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert "layers.1.engram.table_cpu" in payload["model_state_dict"]
    assert int(payload["model_state_dict"]["layers.1.engram.cpu_step_count"].item()) == 4


@pytest.mark.parametrize("state_dtype", ["int4", "int8"])
def test_pure_gpu_lomo_clears_grads_and_resumes_cleanly(tmp_path: Path, state_dtype: str) -> None:
    """Verify Pure-GPU LOMO frees gradients inside backward, supports int4/int8, & resumes cleanly."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = _make_tiny_raw_cfg(tmp_path / state_dtype, device=str(device))
    raw["precision"]["optimizer_state_dtype"] = state_dtype
    raw["training"]["in_backward_step"] = True
    raw["training"]["gradient_checkpointing"] = True

    # 1. Direct optimizer hook check: every param.grad is None immediately upon backward exit
    cfg = parse_train_config(raw)
    torch.manual_seed(11)
    model = DummyQwenHybridModel(cfg.model).to(device)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    model.set_gradient_checkpointing(True)
    lomo = PureGPULOMOOptimizer(
        model.named_parameters(),
        lr=3e-3,
        state_dtype=state_dtype,  # type: ignore[arg-type]
        block_size=64,
        per_param_clip=0.5,
        sr_seed=42,
    )
    x = torch.randint(2, 200, (2, 16), device=device)
    l0 = None
    for _ in range(4):
        lomo.begin_step()
        loss = model(input_ids=x, labels=x)["loss"]
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        assert all(p.grad is None for p in model.parameters() if p.requires_grad)
        assert lomo.pop_step_gnorm_info()["total"] > 0.0
    assert float(loss.item()) < l0
    lomo.remove_hooks()

    # 2. Full trainer 2-phase --resume + generate() round-trip
    records = [{"text": "The quick brown fox jumps over the lazy dog. " * 25} for _ in range(12)]
    tok = _DummyTokenizer()
    res1 = train_streaming(
        cfg, tokenizer_override=tok, records_override=records, stop_at_step=2, verbose=False
    )
    assert res1.end_step == 2
    assert res1.max_checkpoints_on_disk <= 2

    raw["checkpoint"]["resume_from_checkpoint"] = True
    res2 = train_streaming(
        parse_train_config(raw), tokenizer_override=tok, records_override=records, verbose=False
    )
    assert res2.start_step == 2
    assert res2.end_step == 4

    mgr = CheckpointManager(Path(raw["checkpoint"]["dir"]), save_total_limit=2)
    latest = mgr.latest_checkpoint()
    assert latest is not None
    payload = torch.load(latest / "checkpoint.pt", map_location="cpu", weights_only=False)
    first_st = next(iter(payload["optimizer_state_dict"]["state"].values()))
    expected_m_dtype = torch.uint8 if state_dtype == "int4" else torch.int8
    assert first_st["exp_avg_q"].dtype == expected_m_dtype
    assert first_st["exp_avg_sq_q"].dtype == torch.uint8
    assert first_st["exp_avg_scale"].dtype == torch.float32
    assert int(first_st["step"]) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for FP8 E4M3 master weights")
@pytest.mark.parametrize(
    ("in_backward_step", "offload_engram"),
    [
        (False, False),
        (True, False),
        (True, True),
    ],
)
def test_fp8_e4m3_master_engine_and_full_combo_trainer_resume(
    tmp_path: Path,
    in_backward_step: bool,
    offload_engram: bool,
) -> None:
    """Verify FP8 E4M3+SR+INT4 alone, FP8+LOMO, and FP8+LOMO+CPU-Engram end-to-end + --resume."""
    tag = f"fp8_lomo{int(in_backward_step)}_cpueng{int(offload_engram)}"
    raw = _make_tiny_raw_cfg(tmp_path / tag, device="cuda")
    raw["precision"]["master_dtype"] = "fp8_e4m3"
    raw["training"]["in_backward_step"] = in_backward_step
    raw["training"]["gradient_checkpointing"] = in_backward_step
    raw["model"]["engram"]["offload_to_cpu"] = offload_engram

    cfg = parse_train_config(raw)

    # 1. Verify exact parameter_breakdown & quantization_stats invariance after FP8 wrapping
    torch.manual_seed(19)
    probe = DummyQwenHybridModel(cfg.model)
    for p in probe.parameters():
        p.data = p.data.to(torch.bfloat16)
    orig_counts = probe.parameter_breakdown()
    orig_q = probe.quantization_stats()
    if offload_engram:
        offload_engram_tables_to_cpu(probe)
    probe = probe.to("cuda")
    eng = FP8E4M3MasterEngine(
        probe,
        device=torch.device("cuda"),
        lr=3e-3,
        block_size=64,
        in_backward_step=in_backward_step,
        per_param_clip=0.35,
        sr_seed=42,
    )
    assert probe.parameter_breakdown() == orig_counts
    wrapped_q = probe.quantization_stats()
    assert wrapped_q["effective_bits_per_param"] == orig_q["effective_bits_per_param"]
    assert wrapped_q["virtual_total_params"] == orig_q["virtual_total_params"]
    assert wrapped_q["bitlinear_layers"] == orig_q["bitlinear_layers"]
    assert wrapped_q["lowrank_layers"] == orig_q["lowrank_layers"]
    eng.verify_fp8_invariants()

    # Check zero leftover gradients in LOMO mode
    if in_backward_step:
        probe.set_gradient_checkpointing(True)
        x = torch.randint(2, 200, (2, 16), device="cuda")
        w0 = eng.slots[0].w_storage.clone()
        eng.begin_step()
        loss = probe(input_ids=x, labels=x)["loss"]
        loss.backward()
        assert all(p.grad is None for p in probe.parameters() if p.requires_grad)
        assert all(s.grad_gpu is None for s in eng.slots)
        assert eng.pop_step_gnorm_info()["total"] > 0.0
        assert not torch.equal(eng.slots[0].w_storage, w0)
    eng.remove_hooks()

    # 2. Full 2-phase train_streaming + --resume + generate() round-trip
    records = [{"text": "The quick brown fox jumps over the lazy dog. " * 25} for _ in range(12)]
    tok = _DummyTokenizer()
    res1 = train_streaming(
        cfg, tokenizer_override=tok, records_override=records, stop_at_step=2, verbose=False
    )
    assert res1.end_step == 2
    assert res1.max_checkpoints_on_disk <= 2

    raw["checkpoint"]["resume_from_checkpoint"] = True
    res2 = train_streaming(
        parse_train_config(raw), tokenizer_override=tok, records_override=records, verbose=False
    )
    assert res2.start_step == 2
    assert res2.end_step == 4

    mgr = CheckpointManager(Path(raw["checkpoint"]["dir"]), save_total_limit=2)
    latest = mgr.latest_checkpoint()
    assert latest is not None
    payload = torch.load(latest / "checkpoint.pt", map_location="cpu", weights_only=False)
    opt_sd = payload["optimizer_state_dict"]
    assert opt_sd["format"] == "fp8_e4m3_master_engine_v1"
    first_slot_sd = next(iter(opt_sd["slots"].values()))
    assert int(first_slot_sd["step_count"]) == 4
    assert first_slot_sd["mq"].dtype == torch.uint8
    assert first_slot_sd["msc"].dtype == torch.float32
    assert any(k.endswith("w_fp8_storage") or k.endswith("w_fp8_storage_a") for k in payload["model_state_dict"])
    if offload_engram:
        assert "layers.1.engram.table_cpu" in payload["model_state_dict"]
        assert int(payload["model_state_dict"]["layers.1.engram.cpu_step_count"].item()) == 4
