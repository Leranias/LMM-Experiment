"""CPU-only unit & integration tests for Round-4 Track 4C: FP8 E4M3FN + Long-Axis NorMuonInt8SR.

All tests run strictly on CPU to preserve exclusive RTX 3060 ownership by @harness.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MLAConfig,
    MambaAdapterConfig,
    ModelConfig,
    load_train_config,
)
from src.experiments import compute_packed_inference_bytes
from src.experiments.r4c_fp8_normuon import (
    DEFAULT_FP8_W_SCALE,
    EXPERIMENTS,
    FP8NorMuonBitLinear,
    FP8NorMuonLowRankBitLinear,
    FP8NorMuonOptimizer,
    build_r4c_fp8_normuon_optimizer,
    collect_r4c_fp8_diagnostics,
    fp32_to_fp8_e4m3_sr,
    fp8_e4m3_to_bf16,
    fp8_e4m3_to_fp32,
    get_experiments,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.training.trainer import _check_and_clip_grads


def _build_tiny_model(*, tie_word_embeddings: bool = True) -> DummyQwenHybridModel:
    cfg = ModelConfig(
        vocab_size=256,
        embed_dim=32,
        hidden_size=64,
        num_layers=4,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=128,
        max_seq_len=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=tie_word_embeddings,
        backend="mla",
        mla=MLAConfig(
            num_heads=4,
            kv_lora_rank=16,
            q_lora_rank=32,
            qk_nope_head_dim=12,
            qk_rope_head_dim=4,
            v_head_dim=16,
        ),
        bitlinear=BitLinearConfig(
            enabled=True,
            mode="lowrank_bitlinear",
            target_bits=0.45,
            edge_blocks_quant_mode="bitlinear",
            eps=1e-5,
        ),
        engram=EngramConfig(
            enabled=True,
            layer_indices=(1, 3),
            table_size=64,
            ngram_orders=(2, 3),
            num_heads=2,
            head_dim=16,
            conv_kernel_size=4,
        ),
        mamba_adapter=MambaAdapterConfig(
            enabled=False,
            backend="pytorch_ssm",
            num_layers=1,
            d_state=8,
            d_conv=4,
            expand=2,
            num_memory_tokens=1,
        ),
    )
    torch.manual_seed(42)
    return DummyQwenHybridModel(cfg)


def _build_dummy_cfg(*, master_dtype: str = "bf16", lr: float = 2e-3) -> SimpleNamespace:
    return SimpleNamespace(
        seed=42,
        precision=SimpleNamespace(
            master_dtype=master_dtype,
            autocast_dtype="bf16",
            use_autocast=True,
            stochastic_rounding=True,
            optimizer_state_dtype="int8",
            optimizer_state_block_size=256,
            optimizer_state_stochastic_rounding=True,
        ),
        training=SimpleNamespace(
            learning_rate=lr,
            min_learning_rate=8e-5,
            weight_decay=0.05,
            betas=(0.9, 0.95),
            grad_clip_norm=1.0,
            torch_compile=False,
        ),
    )


def test_fp8_e4m3_lut_all_256_bytes_grid_exactness_and_saturation() -> None:
    # 1. All 256 byte patterns match IEEE-754 torch.float8_e4m3fn bit-for-bit
    all_u8 = torch.arange(256, dtype=torch.uint8)
    lut_vals = fp8_e4m3_to_fp32(all_u8, w_scale=1.0)
    pt_vals = all_u8.view(torch.float8_e4m3fn).float()
    for b in range(256):
        if b in (0x7F, 0xFF):
            assert torch.isnan(lut_vals[b]) and torch.isnan(pt_vals[b])
        else:
            assert lut_vals[b].item() == pt_vals[b].item()

    # 2. Every finite FP8 grid point (254 bytes: normal + subnormal + +/-0) has ZERO SR perturbation
    finite_bytes = torch.tensor([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=torch.uint8)
    gen = torch.Generator(device="cpu").manual_seed(123)
    for w_scale in (1.0, DEFAULT_FP8_W_SCALE):
        grid_fp32 = fp8_e4m3_to_fp32(finite_bytes, w_scale=w_scale)
        for _ in range(15):
            re_sr = fp32_to_fp8_e4m3_sr(grid_fp32, w_scale=w_scale, use_sr=True, generator=gen)
            re_rne = fp32_to_fp8_e4m3_sr(grid_fp32, w_scale=w_scale, use_sr=False)
            assert torch.equal(re_sr, finite_bytes)
            assert torch.equal(re_rne, finite_bytes)

    # 3. Overflow / +/-Inf saturates cleanly to +/-448*w_scale (0x7E / 0xFE), NEVER 0x7F/0xFF NaN
    extremes = torch.tensor([448.0, 500.0, 1e9, float("inf"), -448.0, -500.0, float("-inf")])
    sat_sr = fp32_to_fp8_e4m3_sr(extremes, w_scale=1.0, use_sr=True, generator=gen)
    expected = torch.tensor([0x7E, 0x7E, 0x7E, 0x7E, 0xFE, 0xFE, 0xFE], dtype=torch.uint8)
    assert torch.equal(sat_sr, expected)
    assert torch.isfinite(fp8_e4m3_to_bf16(sat_sr, w_scale=DEFAULT_FP8_W_SCALE)).all()


def test_fp8_e4m3_sr_unbiasedness_normal_subnormal_boundaries_and_sub_ulp_rescue() -> None:
    gen = torch.Generator(device="cpu").manual_seed(2026)

    # 1. Exact unbiased expectation E[SR(x)] == x across normal, subnormal, & boundaries
    test_points = [
        (0.0413, 1.0),          # positive normal
        (-0.0731, 1.0),         # negative normal
        (0.0043, 1.0),          # positive subnormal
        (-0.0091, 1.0),         # negative subnormal
        (7.5 / 512.0, 1.0),     # exact subnormal-to-normal boundary (0x07 <-> 0x08)
        (0.0305, 1.0),          # power-of-2 exponent boundary below 2^-5
        (0.0128, 0.125),        # LowRankBitLinear down_proj.weight_a scale under w_scale=0.125
        (-0.0005, 0.125),       # subnormal under w_scale=0.125
    ]
    for target, w_scale in test_points:
        x = torch.full((4096,), target, dtype=torch.float32)
        u8 = fp32_to_fp8_e4m3_sr(x, w_scale=w_scale, use_sr=True, generator=gen)
        dec = fp8_e4m3_to_fp32(u8, w_scale=w_scale)
        # Standard error <= (ULP / 2) / sqrt(4096) = ULP / 128 -> 6-sigma tolerance easily passes
        tol = max(abs(target) * 0.015, 2.5e-4 * w_scale)
        assert abs(float(dec.mean().item()) - target) < tol, (
            f"Biased FP8 SR at target={target}, w_scale={w_scale}: got {dec.mean().item()}"
        )

    # 2. Repeated sub-ULP drift: RNE freezes completely while SR tracks continuous target!
    w_scale = DEFAULT_FP8_W_SCALE
    init_val = 0.0625  # exact grid point (0.5 / 8): ULP_eff = 0.0625 / 8 = 0.0078125
    delta = -1.5e-4    # 26x below half-ULP (0.00390625)!
    w_sr = fp32_to_fp8_e4m3_sr(torch.full((4096,), init_val), w_scale=w_scale, use_sr=False)
    w_rne = w_sr.clone()
    for _ in range(200):
        w_sr = fp32_to_fp8_e4m3_sr(
            fp8_e4m3_to_fp32(w_sr, w_scale=w_scale) + delta,
            w_scale=w_scale,
            use_sr=True,
            generator=gen,
        )
        w_rne = fp32_to_fp8_e4m3_sr(
            fp8_e4m3_to_fp32(w_rne, w_scale=w_scale) + delta,
            w_scale=w_scale,
            use_sr=False,
        )
    expected_final = init_val + 200 * delta  # 0.0325
    sr_mean = float(fp8_e4m3_to_fp32(w_sr, w_scale=w_scale).mean().item())
    rne_mean = float(fp8_e4m3_to_fp32(w_rne, w_scale=w_scale).mean().item())
    assert abs(rne_mean - init_val) < 1e-6  # RNE completely frozen!
    assert abs(sr_mean - expected_final) < 2.5e-3  # SR converged unbiasedly!


def test_r4c_fp8_normuon_40m_iso_byte_and_static_memory_budget() -> None:
    cfg_40m = load_train_config("configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    with torch.device("meta"):
        model = DummyQwenHybridModel(cfg_40m.model)

    base_packed = compute_packed_inference_bytes(model)
    exps = get_experiments()
    assert "r4c_fp8_normuon_int8" in exps
    assert set(EXPERIMENTS.keys()) == set(exps.keys())
    spec = exps["r4c_fp8_normuon_int8"]
    assert spec.compute_loss is None
    assert spec.needs_logits is False

    meta = spec.patch_model(model, cfg_40m)
    assert meta is not None
    assert meta["extra_inference_bytes"] == 0
    assert meta["r4c_linear_slots"] == 176
    assert meta["r4c_linear_static_bpp_peak"] < 3.10   # ~3.064 B/p linear peak (no LOMO!)
    assert meta["r4c_linear_static_bpp_steady"] < 2.10  # ~2.048 B/p steady-state
    assert meta["r4c_full_model_static_bpp_peak"] < 5.0  # strictly < b2 (5.666) & AdamW (6.031)

    # Exact iso-byte inference footprint (0 bytes added)
    after_packed = compute_packed_inference_bytes(model)
    assert math.isclose(
        after_packed["packed_total_mb"], base_packed["packed_total_mb"], abs_tol=1e-9
    )


def test_r4c_fp8_normuon_e2e_training_scheduler_diagnostics_and_guards() -> None:
    model = _build_tiny_model(tie_word_embeddings=True)
    cfg = _build_dummy_cfg(lr=2e-3)
    spec = get_experiments()["r4c_fp8_normuon_int8"]

    # Match exact scripts/run_knowledge_lab.py lifecycle
    spec.patch_model(model, cfg)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)
    packed = compute_packed_inference_bytes(model)
    assert packed["packed_total_mb"] > 0.0

    opt = spec.build_optimizer(model, cfg)
    assert isinstance(opt, FP8NorMuonOptimizer)
    assert isinstance(opt, torch.optim.Optimizer)
    opt.verify_fp8_invariants()

    # Verify all BitLinear/LowRankBitLinear modules converted to 1-byte uint8 FP8 masters
    n_fp8_bl = sum(1 for m in model.modules() if isinstance(m, FP8NorMuonBitLinear))
    n_fp8_lr = sum(1 for m in model.modules() if isinstance(m, FP8NorMuonLowRankBitLinear))
    assert n_fp8_bl > 0 and n_fp8_lr > 0
    for slot in opt.slots:
        assert slot.w_storage.dtype == torch.uint8
        assert slot.w_storage.element_size() == 1

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.92**s)
    torch.manual_seed(99)
    input_ids = torch.randint(0, 256, (2, 24), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :6] = -100

    losses: list[float] = []
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        loss = out["loss"]
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))
        loss.backward()
        grad_info = _check_and_clip_grads(model, cfg.training.grad_clip_norm)
        assert math.isfinite(grad_info["total"])
        lr_before = float(opt.param_groups[0]["lr"])
        opt.step()
        assert opt._adamw is not None
        assert math.isclose(opt._adamw.param_groups[0]["lr"], lr_before, rel_tol=1e-6)
        sched.step()
        # Transient 1B int8 linear grads must be freed immediately inside step()
        for slot in opt.slots:
            assert slot.grad_q is None and slot.grad_scale is None

    assert losses[-1] < losses[0]
    opt.verify_fp8_invariants()

    # Eval mode forward (including return_logits=True like fact probe) works cleanly
    model.eval()
    with torch.no_grad():
        ev_out = model(input_ids=input_ids, labels=labels, return_logits=True)
        assert torch.isfinite(ev_out["loss"])
        assert torch.isfinite(ev_out["logits"]).all()

    # Diagnostics cover all spectral/collapse + FP8 telemetry keys and are finite floats
    diag = spec.collect_diagnostics(model)
    assert diag is not None
    for req_key in (
        "lowrank_erank_a_mean",
        "lowrank_product_rank_util_mean",
        "lowrank_dead_rank_frac",
        "ternary_frac_zero_mean",
        "r4c_fp8_w_scale",
        "r4c_fp8_subnormal_frac",
        "r4c_fp8_sat_frac",
        "r4c_linear_static_bpp_peak",
        "r4c_linear_static_bpp_steady",
        "r4c_linear_gnorm_mean",
        "r4c_num_super_buckets",
    ):
        assert req_key in diag, f"Missing diagnostic key {req_key}"
        assert isinstance(diag[req_key], float) and math.isfinite(diag[req_key])
    assert diag["r4c_fp8_sat_frac"] == 0.0
    assert diag["r4c_linear_gnorm_mean"] > 0.0

    # AGENTS.md Rule 1: refuse non-bf16 config silently
    with pytest.raises(RuntimeError, match="requires|expects"):
        spec.build_optimizer(_build_tiny_model(), _build_dummy_cfg(master_dtype="fp32"))


def test_r4c_fp8_normuon_compile_aot_eager_grad_accum_checkpoint_and_nan_abort() -> None:
    cfg = _build_dummy_cfg(lr=2e-3)
    torch.manual_seed(77)
    input_ids = torch.randint(0, 256, (2, 20), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :4] = -100

    # 1. Fullgraph aot_eager compilation over multiple LR-changing steps
    m_comp = _build_tiny_model()
    for p in m_comp.parameters():
        p.data = p.data.to(torch.bfloat16)
    opt_comp = build_r4c_fp8_normuon_optimizer(
        m_comp, cfg, compile_muon_step=True, compile_backend="aot_eager"
    )
    assert opt_comp.compile_muon_step_active is True
    sched = torch.optim.lr_scheduler.LambdaLR(opt_comp, lr_lambda=lambda s: 0.9**s)

    l_start = None
    l_end = None
    for _ in range(6):
        opt_comp.zero_grad(set_to_none=True)
        # Also test 2-microbatch grad accumulation cleanly!
        loss1 = m_comp(input_ids=input_ids, labels=labels)["loss"] * 0.5
        loss1.backward()
        loss2 = m_comp(input_ids=input_ids, labels=labels)["loss"] * 0.5
        loss2.backward()
        tot = float((loss1 + loss2).item())
        if l_start is None:
            l_start = tot
        l_end = tot
        opt_comp.step()
        sched.step()
    assert opt_comp.compile_muon_step_active is True
    assert l_start is not None and l_end is not None and l_end < l_start
    # Reset Dynamo caches so shared pytest runs never hit decorate_context recompile_limit
    torch._dynamo.reset()

    # 2. state_dict / load_state_dict roundtrip (both model FP8 buffers & optimizer states)
    m_sd = m_comp.state_dict()
    o_sd = opt_comp.state_dict()

    m_restored = _build_tiny_model()
    for p in m_restored.parameters():
        p.data = p.data.to(torch.bfloat16)
    opt_restored = build_r4c_fp8_normuon_optimizer(
        m_restored, cfg, compile_muon_step=False
    )
    m_restored.load_state_dict(m_sd)
    opt_restored.load_state_dict(o_sd)
    assert torch.equal(opt_restored.w_fp8_flat, opt_comp.w_fp8_flat)
    assert torch.equal(opt_restored.q_flat, opt_comp.q_flat)
    assert torch.equal(opt_restored.sc_flat, opt_comp.sc_flat)

    opt_restored.zero_grad(set_to_none=True)
    loss_r = m_restored(input_ids=input_ids, labels=labels)["loss"]
    loss_r.backward()
    opt_restored.step()
    assert torch.isfinite(loss_r)

    # 3. Non-finite linear gradient triggers hard abort per AGENTS.md Rule 1
    opt_restored.zero_grad(set_to_none=True)
    opt_restored.slots[0].grad_q = torch.ones(
        opt_restored.slots[0].padded_n, dtype=torch.int8
    )
    opt_restored.slots[0].grad_scale = torch.full(
        (opt_restored.slots[0].num_blocks,), float("nan"), dtype=torch.float32
    )
    with pytest.raises(RuntimeError, match="Non-finite"):
        opt_restored.step()
