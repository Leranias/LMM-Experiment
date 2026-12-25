"""Unit tests for Ultra-Low-VRAM Research Fork (Experiments 1, 2, 3 & 4B/10B probe config)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import yaml

from src.config import parse_train_config
from src.model.dummy_model import DummyQwenHybridModel
from src.training.ultra_low_vram import (
    Offload2BitEngine,
    PureGPU1ByteMasterEngine,
    PureGPULOMOOptimizer,
    build_offloaded_2bit_model_streaming,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_tiny_mla_cfg() -> object:
    raw = yaml.safe_load((ROOT_DIR / "configs" / "p4_1b_v2_maxspeed.yaml").read_text(encoding="utf-8"))
    raw["precision"]["optimizer_state_dtype"] = "int4"
    raw["model"]["vocab_size"] = 256
    raw["model"]["embed_dim"] = 32
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["mla"]["num_heads"] = 4
    raw["model"]["mla"]["q_lora_rank"] = 32
    raw["model"]["mla"]["kv_lora_rank"] = 16
    raw["model"]["mla"]["qk_nope_head_dim"] = 8
    raw["model"]["mla"]["qk_rope_head_dim"] = 8
    raw["model"]["mla"]["v_head_dim"] = 8
    raw["model"]["bitlinear"]["rank_align"] = 8
    raw["model"]["bitlinear"]["selective_int8_mm"] = False
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    return parse_train_config(raw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for native CUDA kernels")
def test_cuda_2bit_pack_unpack_and_fp8_e4m3_ieee754_exact() -> None:
    from src.model.cuda_kernels import (
        cuda_dequant_fp8_e4m3_to_bf16,
        cuda_fp8_e4m3_sr_int4_adamw_inplace,
        cuda_pack_ternary_2bit_bf16,
        cuda_unpack_ternary_2bit,
    )
    from src.model.packed import pack_ternary_2bit, unpack_ternary_2bit

    # 1. Exact 2-bit pack/unpack across aligned & unaligned shapes
    for rows, cols in [(64, 128), (37, 51)]:
        w = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
        sw = w.float().abs().mean().clamp(min=1e-5)
        p_ref, _ = pack_ternary_2bit(w, eps=1e-5)
        p_cu = cuda_pack_ternary_2bit_bf16(w, sw)
        assert p_cu is not None and torch.equal(p_ref, p_cu)
        u_bf = cuda_unpack_ternary_2bit(p_cu, cols, dtype=torch.bfloat16)
        u_i8 = cuda_unpack_ternary_2bit(p_cu, cols, dtype=torch.int8)
        u_ref = unpack_ternary_2bit(p_ref, cols, torch.bfloat16)
        assert u_bf is not None and u_i8 is not None
        assert torch.equal(u_bf, u_ref) and torch.equal(u_i8.to(torch.bfloat16), u_ref)

    # 2. Exact FP8 E4M3FN decode parity across all 254 finite codes
    all_u8 = torch.arange(256, device="cuda", dtype=torch.uint8)
    mask = (all_u8 != 0x7F) & (all_u8 != 0xFF)
    ref_bf = all_u8.view(torch.float8_e4m3fn)[mask].to(torch.bfloat16)
    cu_bf = cuda_dequant_fp8_e4m3_to_bf16(all_u8, 1.0)
    assert cu_bf is not None and torch.equal(ref_bf, cu_bf[mask])

    # 3. Unbiased FP8 E4M3FN Stochastic Rounding expectation
    n = 131072
    b1, b2, lr = 0.9, 0.95, 1e-4
    w_init = torch.full((n,), 0.025, device="cuda", dtype=torch.bfloat16)
    w_fp8 = w_init.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    before = w_init.to(torch.float8_e4m3fn).float().mean().item()
    g = torch.full((n,), -0.001, device="cuda", dtype=torch.bfloat16)
    mq = torch.full((n // 2,), 0x88, device="cuda", dtype=torch.uint8)
    msc = torch.zeros(n // 256, device="cuda")
    vq = torch.zeros(n // 2, device="cuda", dtype=torch.uint8)
    vsc = torch.zeros(n // 256, device="cuda")
    ok = cuda_fp8_e4m3_sr_int4_adamw_inplace(
        w_fp8, g, mq, msc, vq, vsc,
        block_size=256, beta1=b1, beta2=b2, eps=1e-8, decay_factor=1.0,
        step_size=lr / (1.0 - b1), inv_sqrt_bc2=1.0 / math.sqrt(1.0 - b2),
        w_scale=1.0, rng_seed=42, use_sr=True, use_state_sr=True,
    )
    assert ok
    after = cuda_dequant_fp8_e4m3_to_bf16(w_fp8, 1.0).float().mean().item()
    assert abs((after - before) - 1e-4) < 3e-5


def test_exp1_and_exp2_offload_2bit_lomo_and_streaming_init() -> None:
    cfg = _make_tiny_mla_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Exp 1 + Exp 2B (2-Bit GPU + RAM Master + CPU Engram + LOMO in-backward) via streaming init
    torch.manual_seed(0)
    model, engine = build_offloaded_2bit_model_streaming(
        cfg.model,
        device=device,
        lr=3e-3,
        block_size=64,
        grad_accum_steps=1,
        offload_grads_to_cpu=True,
        in_backward_step=True,
        offload_engram_to_cpu=True,
        sr_seed=42,
    )
    x = torch.randint(1, 200, (2, 16), device=device)
    losses = []
    for _ in range(5):
        engine.begin_step()
        engine.is_last_microbatch = True
        loss = model(input_ids=x, labels=x)["loss"]
        loss.backward()
        engine.finish_step()
        losses.append(float(loss.item()))
        # In pure LOMO GA=1, ZERO linear slots retain persistent gradient buffers!
        assert all(s.grad_buf is None for s in engine.slots)
    assert losses[-1] < losses[0]
    assert len(engine.cpu_engrams) == 1


def test_exp2a_pure_gpu_lomo_clears_gradients_in_backward() -> None:
    cfg = _make_tiny_mla_cfg()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1)
    model = DummyQwenHybridModel(cfg.model).to(device)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    if cfg.model.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight

    lomo = PureGPULOMOOptimizer(model, lr=3e-3, block_size=64, per_param_clip=0.5, sr_seed=42)
    x = torch.randint(1, 200, (2, 16), device=device)
    l0 = None
    for step in range(4):
        lomo.begin_step()
        lomo.enabled = True
        loss = model(input_ids=x, labels=x)["loss"]
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        # Every trainable param must have grad == None immediately upon backward completion!
        assert all(p.grad is None for p in model.parameters() if p.requires_grad)
    assert float(loss.item()) < l0
    lomo.remove_hooks()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for PureGPU1Byte kernels")
@pytest.mark.parametrize("mode", ["fp8_e4m3_sr", "fp8_e4m3_sr_scaled", "int8_block_sr"])
def test_exp3_pure_gpu_1byte_master_weights_and_flip_rate(mode: str) -> None:
    cfg = _make_tiny_mla_cfg()
    device = torch.device("cuda")
    torch.manual_seed(2)
    model = DummyQwenHybridModel(cfg.model).to(device)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    if cfg.model.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight

    engine = PureGPU1ByteMasterEngine(
        model, mode=mode, device=device, lr=3e-3, block_size=64, sr_seed=42  # type: ignore[arg-type]
    )
    assert 2.0 <= engine.static_bytes_per_linear_param() <= 2.25
    x = torch.randint(1, 200, (2, 16), device=device)
    losses = []
    flips = []
    for _ in range(5):
        engine.begin_step()
        loss = model(input_ids=x, labels=x)["loss"]
        loss.backward()
        gn, fr = engine.finish_step(track_flips=True)
        assert math.isfinite(gn) and fr >= 0.0
        losses.append(float(loss.item()))
        flips.append(fr)
    assert losses[-1] < losses[0]
    assert sum(flips) > 0.0


def test_exp_8b_virtual_12gb_config_meta_validation() -> None:
    cfg_path = ROOT_DIR / "configs" / "exp_8b_virtual_12gb.yaml"
    assert cfg_path.is_file()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = parse_train_config(raw)
    assert cfg.data.streaming is True
    assert cfg.checkpoint.save_total_limit == 2
    assert cfg.precision.optimizer_state_dtype == "int4"
    with torch.device("meta"):
        m = DummyQwenHybridModel(cfg.model)
    c = m.parameter_breakdown()
    q = m.quantization_stats()
    assert 4.0e9 <= c["total"] <= 4.4e9
    assert 9.5e9 <= q["virtual_total_params"] <= 10.6e9
    assert 0.59 <= q["effective_bits_per_param"] <= 0.63
