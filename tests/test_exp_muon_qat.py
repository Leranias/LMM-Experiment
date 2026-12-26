"""CPU-only unit & integration tests for Spur B: Muon-QAT on LowRankBitLinear + BF16 SR.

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
)
from src.experiments.muon_qat import (
    EXPERIMENTS,
    HybridMuonBF16Optimizer,
    _composed_lowrank_product_util,
    _fast_ns5_normuon_bucket_kernel,
    _plan_super_bucket_groups,
    build_b2_normuon_optimizer,
    collect_diagnostics,
    dequantize_momentum_int8_batched,
    effective_singular_rank,
    estimate_hybrid_muon_bytes_per_param,
    get_experiments,
    muon_rms_scale,
    newton_schulz_5,
    partition_muon_parameters,
    quantize_momentum_int8_batched,
)
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.sub1bit import LowRankBitLinear
from src.training.low_precision_optim import (
    dequantize_first_moment_int8,
    quantize_first_moment_int8,
)


def _build_tiny_hybrid_model(
    *,
    tie_word_embeddings: bool = True,
    cache_weights: bool = False,
    num_layers: int = 4,
    engram_layers: tuple[int, ...] = (1, 3),
) -> DummyQwenHybridModel:
    """Build a fast CPU-friendly DummyQwenHybridModel matching the 40M MLA+0.64b+Engram topology."""
    cfg = ModelConfig(
        vocab_size=256,
        embed_dim=32,
        hidden_size=64,
        num_layers=num_layers,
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
            cache_quantized_weights=cache_weights,
        ),
        engram=EngramConfig(
            enabled=True,
            layer_indices=engram_layers,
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
    model = DummyQwenHybridModel(cfg)
    for p in model.parameters():
        p.data = p.data.to(dtype=torch.bfloat16)
    return model


def _build_dummy_cfg(
    *,
    master_dtype: str = "bf16",
    lr: float = 8e-4,
    weight_decay: float = 0.05,
    block_size: int = 256,
) -> SimpleNamespace:
    return SimpleNamespace(
        seed=42,
        precision=SimpleNamespace(
            master_dtype=master_dtype,
            autocast_dtype="bf16",
            use_autocast=True,
            stochastic_rounding=True,
            optimizer_state_dtype="int8",
            optimizer_state_block_size=block_size,
            optimizer_state_stochastic_rounding=True,
        ),
        training=SimpleNamespace(
            learning_rate=lr,
            min_learning_rate=8e-5,
            weight_decay=weight_decay,
            betas=(0.9, 0.95),
            torch_compile=False,
        ),
    )


def test_newton_schulz_5_tall_wide_square_transpose_and_rms_invariance() -> None:
    torch.manual_seed(7)
    # Shapes mirroring LowRankBitLinear (up to 29:1 aspect) & BitLinear
    shapes = [(29, 512), (896, 31), (48, 256), (256, 48), (64, 64)]

    rms_values: list[float] = []
    for m, n in shapes:
        r = min(m, n)
        u, _ = torch.linalg.qr(torch.randn(m, r))
        v, _ = torch.linalg.qr(torch.randn(n, r))
        s = torch.logspace(0.0, -2.0, r)  # condition number = 100
        g = (u * s) @ v.T

        for dt in (torch.float32, torch.bfloat16):
            o = newton_schulz_5(g, steps=5, ns_dtype=dt)
            assert o.shape == (m, n)
            assert o.dtype == torch.float32
            assert torch.isfinite(o).all()

            sv = torch.linalg.svdvals(o)
            assert sv.min().item() > 0.50
            assert sv.max().item() < 1.25
            # Massive condition-number compression: 100.0 -> < 2.2
            assert (sv.max().item() / sv.min().item()) < 2.2

        # Exact transpose equivariance proves tall/wide Gram handling is symmetric
        o_fp32 = newton_schulz_5(g, steps=5, ns_dtype=torch.float32)
        o_t = newton_schulz_5(g.T, steps=5, ns_dtype=torch.float32)
        assert torch.allclose(o_t, o_fp32.T, atol=1e-5, rtol=1e-4)

        # Moonlight RMS-matched scaling yields aspect-ratio-invariant per-entry RMS (~0.175..0.20)
        scaled = o_fp32 * muon_rms_scale(m, n)
        rms = float(scaled.square().mean().sqrt().item())
        assert 0.15 < rms < 0.22
        rms_values.append(rms)

    # All aspect ratios (1:1 to 29:1) produce tightly matched update RMS
    assert max(rms_values) - min(rms_values) < 0.02

    # Batched 3D execution matches per-matrix 2D results exactly
    batch = torch.randn(4, 31, 128)
    out_batch = newton_schulz_5(batch, steps=5, ns_dtype=torch.float32)
    for i in range(4):
        out_single = newton_schulz_5(batch[i], steps=5, ns_dtype=torch.float32)
        assert torch.allclose(out_batch[i], out_single, atol=1e-5, rtol=1e-4)

    # Exact zero input produces finite all-zero output
    zeros = torch.zeros(16, 32)
    out_zero = newton_schulz_5(zeros, steps=5, ns_dtype=torch.float32)
    assert torch.isfinite(out_zero).all()
    assert torch.equal(out_zero, zeros)


def test_muon_bf16_stochastic_rounding_overcomes_sub_ulp_stall() -> None:
    """Verify exact IEEE-754 BF16 SR moves weights under sub-ULP Muon steps while RNE stalls."""
    # At w = 1.0, BF16 ULP is 2^-7 = 0.0078125 (half-ULP = 0.00390625).
    # With lr = 4e-4, Muon step RMS ~ 0.18 * 4e-4 = 7.2e-5 (54x below half-ULP!).
    shape = (64, 64)
    torch.manual_seed(123)
    w_sr = nn.Parameter(torch.ones(shape, dtype=torch.bfloat16))
    w_rne = nn.Parameter(torch.ones(shape, dtype=torch.bfloat16))
    # Positive isotropic gradient -> NS5(I) ~ 0.88 * I -> strictly negative update along diag
    # Use a rank-full positive matrix so every entry gets a tiny negative sub-ULP step
    g_const = torch.ones(shape, dtype=torch.bfloat16)

    opt_sr = HybridMuonBF16Optimizer(
        muon_params=[w_sr],
        adamw_params=[],
        lr=4e-4,
        weight_decay=0.0,
        stochastic_rounding=True,
        sr_seed=99,
    )
    opt_rne = HybridMuonBF16Optimizer(
        muon_params=[w_rne],
        adamw_params=[],
        lr=4e-4,
        weight_decay=0.0,
        stochastic_rounding=False,
    )

    expected_step = 4e-4 * muon_rms_scale(64, 64) * float(
        newton_schulz_5(g_const.float(), ns_dtype=torch.float32).mean().item()
    )
    num_steps = 300
    for _ in range(num_steps):
        w_sr.grad = g_const.clone()
        w_rne.grad = g_const.clone()
        opt_sr.step()
        opt_rne.step()

    assert w_sr.dtype == torch.bfloat16
    assert w_rne.dtype == torch.bfloat16

    expected_final = 1.0 - num_steps * expected_step
    sr_mean = float(w_sr.float().mean().item())
    rne_mean = float(w_rne.float().mean().item())

    # RNE is completely frozen at 1.0; SR tracks the exact unbiased FP32 trajectory
    assert abs(rne_mean - 1.0) < 1e-6
    assert abs(sr_mean - expected_final) < 3e-3

    # Zero-LR step leaves exact BF16 grid points bit-exact (zero SR perturbation)
    w_before = w_sr.detach().clone()
    opt_sr.param_groups[0]["lr"] = 0.0
    w_sr.grad = g_const.clone()
    opt_sr.step()
    assert torch.equal(w_sr.detach(), w_before)


def test_int8_batched_momentum_roundtrip_parity_and_sr_unbiasedness() -> None:
    torch.manual_seed(11)
    # Includes shapes not divisible by block_size=256 (31*128=3968, 17*19=323)
    for shape in [(29, 64), (31, 128), (17, 19)]:
        m_batch = torch.randn(3, *shape, dtype=torch.float32) * 0.05
        q_b, sc_b = quantize_momentum_int8_batched(
            m_batch, block_size=256, stochastic_rounding=False
        )
        rec_b = dequantize_momentum_int8_batched(
            q_b, sc_b, matrix_shape=shape, block_size=256
        )
        assert rec_b.shape == m_batch.shape
        assert q_b.dtype == torch.int8
        assert sc_b.dtype == torch.float32

        # Exact parity with baseline low_precision_optim int8 quantizer
        for i in range(3):
            q_ref, sc_ref = quantize_first_moment_int8(
                m_batch[i], block_size=256, stochastic_rounding=False
            )
            rec_ref = dequantize_first_moment_int8(q_ref, sc_ref, block_size=256)[
                : shape[0] * shape[1]
            ].view(shape)
            assert torch.equal(q_b[i], q_ref)
            assert torch.allclose(sc_b[i], sc_ref, atol=1e-7)
            assert torch.allclose(rec_b[i], rec_ref, atol=1e-7)

    # Verify SR unbiasedness for tiny sub-LSB values (0.15 of 1 LSB in a block dominated by 1.0)
    m_sub = torch.full((1, 16, 16), 0.15 / 127.0, dtype=torch.float32)
    m_sub[0, 0, 0] = 1.0  # Sets block scale = 1.0 / 127.0
    # Deterministic rounding zeroes out every sub-LSB entry
    q_det, sc_det = quantize_momentum_int8_batched(m_sub, block_size=256, stochastic_rounding=False)
    rec_det = dequantize_momentum_int8_batched(q_det, sc_det, matrix_shape=(16, 16), block_size=256)
    assert float(rec_det[0, 1:, :].abs().max().item()) == 0.0

    # Stochastic rounding recovers exact sub-LSB mean unbiasedly across trials
    gen = torch.Generator(device="cpu").manual_seed(2026)
    acc = torch.zeros_like(m_sub)
    trials = 400
    for _ in range(trials):
        q_sr, sc_sr = quantize_momentum_int8_batched(
            m_sub, block_size=256, stochastic_rounding=True, generator=gen
        )
        acc += dequantize_momentum_int8_batched(q_sr, sc_sr, matrix_shape=(16, 16), block_size=256)
    mean_rec = acc / float(trials)
    target_val = 0.15 / 127.0
    assert abs(float(mean_rec[0, 1:, :].mean().item()) - target_val) < 1.5e-4


def test_normuon_long_axis_state_shapes_and_low_static_memory() -> None:
    torch.manual_seed(5)
    w_wide = nn.Parameter(torch.randn(16, 128, dtype=torch.bfloat16) * 0.05)  # m < n -> (1, 128)
    w_tall = nn.Parameter(torch.randn(128, 16, dtype=torch.bfloat16) * 0.05)  # m > n -> (128, 1)
    w_sq = nn.Parameter(torch.randn(32, 32, dtype=torch.bfloat16) * 0.05)     # m == n -> (32, 1)

    opt = HybridMuonBF16Optimizer(
        muon_params=[w_wide, w_tall, w_sq],
        adamw_params=[],
        lr=1e-3,
        momentum_dtype="int8",
        momentum_block_size=256,
        momentum_stochastic_rounding=True,
        normuon=True,
        sr_seed=17,
    )
    for p in (w_wide, w_tall, w_sq):
        p.grad = torch.randn_like(p) * 0.1
    opt.step()

    assert opt.state[w_wide]["normuon_v"].shape == (1, 128)
    assert opt.state[w_tall]["normuon_v"].shape == (128, 1)
    assert opt.state[w_sq]["normuon_v"].shape == (32, 1)
    for p in (w_wide, w_tall, w_sq):
        assert opt.state[p]["exp_avg_q"].dtype == torch.int8
        assert opt.state[p]["exp_avg_scale"].dtype == torch.float32
        assert opt.state[p]["normuon_v"].dtype == torch.float32
        assert torch.isfinite(p).all()

    # Verify static memory of b2_normuon_int8_sr drops strictly below 8-bit AdamW (6.03 B/param)
    model = _build_tiny_hybrid_model()
    mem_b2 = estimate_hybrid_muon_bytes_per_param(
        model, momentum_dtype="int8", normuon=True, adamw_state_dtype="int8", block_size=256
    )
    assert mem_b2["muon_bytes_per_param"] < 5.5
    assert mem_b2["overall_bytes_per_param"] < mem_b2["adamw_bytes_per_param"]


def test_b3_spectral_balance_aligns_factor_scales_and_lifts_weak_ranks() -> None:
    torch.manual_seed(31)
    layer = LowRankBitLinear(in_features=64, out_features=96, target_bits=0.45)
    with torch.no_grad():
        # Create severe 10:1 absmean imbalance + artificially crushed rank channels in A and B
        layer.weight_a.data = (torch.randn_like(layer.weight_a) * 0.01).to(torch.bfloat16)
        layer.weight_b.data = (torch.randn_like(layer.weight_b) * 0.10).to(torch.bfloat16)
        layer.weight_a.data[:3, :] *= 0.15  # Crushed rows -> ternary dead-zone
        layer.weight_b.data[:, :3] *= 0.15  # Crushed cols -> ternary dead-zone
        layer.in_norm.weight.data = layer.in_norm.weight.data.to(torch.bfloat16)
        layer.mid_norm.weight.data = layer.mid_norm.weight.data.to(torch.bfloat16)

    diag_before = collect_diagnostics(layer)
    assert diag_before["lowrank_absmean_ratio_mean"] < 0.25
    assert diag_before["lowrank_dead_rank_frac"] > 0.0

    muon_p, adam_p, pairs = partition_muon_parameters(layer)
    assert len(pairs) == 1
    opt = HybridMuonBF16Optimizer(
        muon_params=muon_p,
        adamw_params=adam_p,
        lr=5e-4,
        weight_decay=0.0,
        spectral_balance=True,
        lowrank_pairs=pairs,
        balance_scale_alpha=0.25,
        balance_rank_alpha=0.10,
        sr_seed=55,
    )

    x = torch.randn(4, 16, 64, dtype=torch.bfloat16)
    target = torch.randn(4, 16, 96, dtype=torch.bfloat16)
    sb_initial = float(layer.weight_b.detach().float().abs().mean().item())

    for _ in range(20):
        opt.zero_grad(set_to_none=True)
        out = layer(x)
        loss = (out.float() - target.float()).square().mean()
        loss.backward()
        opt.step()

    diag_after = collect_diagnostics(layer)
    sb_after = float(layer.weight_b.detach().float().abs().mean().item())

    # W_a absmean aligned tightly toward W_b without shocking W_b scale
    assert abs(diag_after["lowrank_absmean_ratio_mean"] - 1.0) < 0.08
    assert abs(sb_after - sb_initial) / sb_initial < 0.25
    # Crushed rank channels lifted out of ternary dead-zone and CV reduced
    assert diag_after["lowrank_channel_rms_cv_mean"] < diag_before["lowrank_channel_rms_cv_mean"]
    assert diag_after["lowrank_dead_rank_frac"] < diag_before["lowrank_dead_rank_frac"]


def test_partition_isolation_zero_state_dict_mutation_and_fp32_rejection() -> None:
    model = _build_tiny_hybrid_model(tie_word_embeddings=True)
    muon_params, adamw_params, pairs = partition_muon_parameters(model)

    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}
    assert muon_ids.isdisjoint(adamw_ids)
    assert len(muon_params) > 0
    assert len(adamw_params) > 0
    assert len(pairs) > 0

    # Verify EVERY LowRankBitLinear (weight_a, weight_b) & BitLinear (weight) is in Muon
    # and EVERY non-2D / embedding / engram / w_kr / norm / embed_proj is in AdamW
    for name, mod in model.named_modules():
        if isinstance(mod, LowRankBitLinear):
            assert id(mod.weight_a) in muon_ids
            assert id(mod.weight_b) in muon_ids
            assert id(mod.mid_norm.weight) in adamw_ids
            if mod.in_norm is not None:
                assert id(mod.in_norm.weight) in adamw_ids
        elif isinstance(mod, BitLinear):
            assert id(mod.weight) in muon_ids
            if mod.norm is not None:
                assert id(mod.norm.weight) in adamw_ids

    assert id(model.embed_tokens.weight) in adamw_ids
    assert id(model.lm_head.weight) in adamw_ids
    assert model.embed_in_proj is not None and id(model.embed_in_proj.weight) in adamw_ids
    assert model.embed_out_proj is not None and id(model.embed_out_proj.weight) in adamw_ids
    for layer in model.layers:
        assert id(layer.attn.w_kr.weight) in adamw_ids
        if layer.engram is not None:
            for ep in layer.engram.parameters():
                assert id(ep) in adamw_ids

    # patch_model must make ZERO state_dict or parameter modifications across all 3 specs
    sd_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    cfg = _build_dummy_cfg()
    exps = get_experiments()
    assert set(exps.keys()) == {
        "b1_muon_bf16_sr",
        "b2_normuon_int8_sr",
        "b3_muon_spectral_balance",
    }
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    for spec in exps.values():
        assert spec.track == "B"
        assert spec.compute_loss is None
        info = spec.patch_model(model, cfg)
        assert info["extra_inference_bytes"] == 0
        sd_after = model.state_dict()
        assert list(sd_after.keys()) == list(sd_before.keys())
        for k in sd_before:
            assert torch.equal(sd_after[k], sd_before[k])

    # AGENTS.md Rule 1: refuse FP32 master weights with explicit error (no silent cast)
    cfg_fp32 = _build_dummy_cfg(master_dtype="fp32")
    with pytest.raises(RuntimeError, match="requires precision.master_dtype='bf16'"):
        exps["b1_muon_bf16_sr"].build_optimizer(model, cfg_fp32)

    p32 = nn.Parameter(torch.ones(8, 8, dtype=torch.float32))
    p32.grad = torch.ones_like(p32)
    opt_bad = HybridMuonBF16Optimizer(muon_params=[p32], adamw_params=[], lr=1e-3)
    with pytest.raises(TypeError, match="requires torch.bfloat16"):
        opt_bad.step()


@pytest.mark.parametrize(
    "exp_name",
    ["b1_muon_bf16_sr", "b2_normuon_int8_sr", "b3_muon_spectral_balance"],
)
def test_e2e_dummy_model_training_scheduler_cache_and_state_dict_roundtrip(exp_name: str) -> None:
    model = _build_tiny_hybrid_model(tie_word_embeddings=True, cache_weights=True)
    cfg = _build_dummy_cfg(lr=2e-3, weight_decay=0.01)
    spec = get_experiments()[exp_name]

    spec.patch_model(model, cfg)
    opt = spec.build_optimizer(model, cfg)
    assert isinstance(opt, HybridMuonBF16Optimizer)
    assert isinstance(opt, torch.optim.Optimizer)

    # Verify strict ablation isolation flags
    if exp_name == "b1_muon_bf16_sr":
        assert opt.momentum_dtype == "fp32"
        assert opt.normuon is False
        assert opt.spectral_balance is False
    elif exp_name == "b2_normuon_int8_sr":
        assert opt.momentum_dtype == "int8"
        assert opt.momentum_stochastic_rounding is True
        assert opt.normuon is True
        assert opt.spectral_balance is False
    elif exp_name == "b3_muon_spectral_balance":
        assert opt.momentum_dtype == "fp32"
        assert opt.normuon is False
        assert opt.spectral_balance is True

    # Verify LambdaLR scheduler updates BOTH Muon and AdamW param groups cleanly
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.5 ** (s / 10.0))

    torch.manual_seed(101)
    input_ids = torch.randint(0, 256, (2, 24), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :6] = -100

    # Prime quantized weight cache and track parameter version counters
    model.refresh_quantized_weight_cache(compute_dtype=torch.bfloat16)
    sample_lr_mod = next(m for m in model.modules() if isinstance(m, LowRankBitLinear))
    ver_a_before = sample_lr_mod.weight_a._version
    ver_b_before = sample_lr_mod.weight_b._version

    losses: list[float] = []
    last_stepped_adamw_lr = 0.0
    for _ in range(12):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        loss = out["loss"]
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))
        loss.backward()
        last_stepped_adamw_lr = float(opt.param_groups[1]["lr"])
        opt.step()
        assert opt._adamw is not None
        assert math.isclose(opt._adamw.param_groups[0]["lr"], last_stepped_adamw_lr, rel_tol=1e-6)
        scheduler.step()

    # Overfit batch loss drops cleanly and LR schedule propagated to delegated BF16MasterAdamW
    assert losses[-1] < losses[0]
    assert opt._adamw is not None
    assert last_stepped_adamw_lr < 2e-3
    assert opt.param_groups[0]["lr"] < last_stepped_adamw_lr

    # Parameter versions incremented in-place (cache_quantized_weights stays valid!)
    assert sample_lr_mod.weight_a._version > ver_a_before
    assert sample_lr_mod.weight_b._version > ver_b_before

    # Every master weight stays strictly BF16 and finite
    for name, p in model.named_parameters():
        assert p.dtype == torch.bfloat16, f"{name} drifted from bf16 to {p.dtype}"
        assert torch.isfinite(p).all(), f"Non-finite weights in {name}"

    # state_dict -> load_state_dict roundtrip preserves exact state dtypes
    sd = opt.state_dict()
    opt2 = spec.build_optimizer(model, cfg)
    opt2.load_state_dict(sd)
    for group in opt2.param_groups:
        if group.get("use_muon", False):
            for p in group["params"]:
                st = opt2.state[p]
                if opt2.momentum_dtype == "int8":
                    assert st["exp_avg_q"].dtype == torch.int8
                    assert st["exp_avg_scale"].dtype == torch.float32
                else:
                    assert st["exp_avg"].dtype == torch.float32
                if opt2.normuon:
                    assert st["normuon_v"].dtype == torch.float32
    assert opt2._adamw is not None
    for p in opt2._adamw.param_groups[0]["params"]:
        st = opt2._adamw.state[p]
        if st:
            assert st["exp_avg_q"].dtype == torch.int8
            assert st["exp_avg_sq_q"].dtype == torch.uint8
            assert st["exp_avg_scale"].dtype == torch.float32
            assert st["exp_avg_sq_scale"].dtype == torch.float32

    # One more step after reload succeeds cleanly with finite outputs
    opt2.zero_grad(set_to_none=True)
    out2 = model(input_ids=input_ids, labels=labels)
    out2["loss"].backward()
    opt2.step()
    assert torch.isfinite(out2["loss"])


def test_diagnostics_exact_erank_qr_parity_and_collapse_sensitivity() -> None:
    # 1. Exact effective_singular_rank properties
    eye = torch.eye(16, dtype=torch.float32)
    erank_eye, util_eye, cond_eye = effective_singular_rank(eye)
    assert math.isclose(erank_eye, 16.0, rel_tol=1e-5)
    assert math.isclose(util_eye, 1.0, rel_tol=1e-5)
    assert math.isclose(cond_eye, 1.0, rel_tol=1e-5)

    rank1 = torch.ones((12, 20), dtype=torch.float32)
    erank_r1, util_r1, _ = effective_singular_rank(rank1)
    assert math.isclose(erank_r1, 1.0, rel_tol=1e-4)
    assert math.isclose(util_r1, 1.0 / 12.0, rel_tol=1e-4)

    erank_z, util_z, _ = effective_singular_rank(torch.zeros((8, 16)))
    assert erank_z == 0.0
    assert util_z == 0.0

    # 2. Thin-QR composed product effective rank matches brute-force SVD of W_b @ W_a
    torch.manual_seed(77)
    codes_a = torch.randint(-1, 2, (10, 48)).float()
    codes_b = torch.randint(-1, 2, (64, 10)).float()
    util_qr = _composed_lowrank_product_util(codes_a, codes_b)
    sv_full = torch.linalg.svdvals(codes_b @ codes_a)[:10]
    p_full = sv_full / sv_full.sum()
    erank_full = math.exp(float(-(p_full[p_full > 1e-12] * p_full[p_full > 1e-12].log()).sum().item()))
    util_full = erank_full / 10.0
    assert math.isclose(util_qr, util_full, rel_tol=1e-4, abs_tol=1e-4)

    # 3. Full diagnostics on DummyQwenHybridModel: read-only, finite, and sensitive to collapse
    model = _build_tiny_hybrid_model()
    sd_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    diag_healthy = collect_diagnostics(model)
    for k, v in model.state_dict().items():
        assert torch.equal(v, sd_before[k]), f"collect_diagnostics mutated {k}"

    expected_keys = {
        "lowrank_erank_a_mean",
        "lowrank_erank_b_mean",
        "lowrank_rank_util_a_mean",
        "lowrank_rank_util_b_mean",
        "lowrank_rank_util_min",
        "lowrank_product_rank_util_mean",
        "lowrank_dead_rank_frac",
        "lowrank_frac_zero_a",
        "lowrank_frac_zero_b",
        "bitlinear_erank_mean",
        "bitlinear_rank_util_mean",
        "bitlinear_frac_zero",
        "ternary_frac_zero_mean",
        "lowrank_frob_ratio_mean",
        "lowrank_frob_ratio_std",
        "lowrank_absmean_ratio_mean",
        "lowrank_absmean_ratio_log_std",
        "lowrank_channel_rms_cv_mean",
        "lowrank_cond_a_median",
        "lowrank_cond_b_median",
    }
    assert expected_keys.issubset(diag_healthy.keys())
    for k, v in diag_healthy.items():
        assert isinstance(v, float), f"{k} must be float"
        assert math.isfinite(v), f"{k} is not finite: {v}"

    assert 0.5 < diag_healthy["lowrank_rank_util_a_mean"] <= 1.0
    assert 0.5 < diag_healthy["lowrank_rank_util_b_mean"] <= 1.0
    assert 0.0 < diag_healthy["ternary_frac_zero_mean"] < 1.0
    assert diag_healthy["lowrank_frob_ratio_mean"] > 0.0

    # Inject artificial Low-Rank Collapse + dead rank rows -> diagnostics must immediately detect it
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, LowRankBitLinear):
                # Force rank-1 collapse on top half of rows and zero-out bottom half
                base_row = mod.weight_a[0:1, :].clone()
                r_half = max(1, mod.weight_a.shape[0] // 2)
                mod.weight_a.data[:r_half, :] = base_row.expand(r_half, -1)
                mod.weight_a.data[r_half:, :] = 0.0

    diag_collapsed = collect_diagnostics(model)
    assert diag_collapsed["lowrank_rank_util_a_mean"] < 0.35
    assert diag_collapsed["lowrank_dead_rank_frac"] >= 0.4
    assert diag_collapsed["lowrank_frac_zero_a"] > diag_healthy["lowrank_frac_zero_a"]


# ---------------------------------------------------------------------------
# Round-3 Fast Super-Bucketed & Compiled Muon-QAT Parity Tests
# ---------------------------------------------------------------------------


def test_fast_muon_ns5_zero_padding_exact_parity() -> None:
    """Verify zero-padded mult-16 baddbmm NS5 + NorMuon kernel matches reference NS5+NorMuon."""
    torch.manual_seed(2027)
    # Mix wide, tall, square, and odd-rank shapes (incl. d2's 81x128 & 29x128)
    shapes = [(29, 128), (128, 29), (31, 128), (81, 128), (64, 64)]
    pad_r, pad_c = 96, 128
    k = len(shapes)

    x_buf = torch.zeros((k, pad_r, pad_c), dtype=torch.float32)
    v_buf = torch.zeros((k, 1, pad_c), dtype=torch.float32)
    inv_r = torch.zeros((k, 1, 1), dtype=torch.float32)
    rms_s = torch.zeros((k, 1, 1), dtype=torch.float32)
    raw_mats: list[torch.Tensor] = []

    for i, (m, n) in enumerate(shapes):
        g = torch.randn(m, n, dtype=torch.float32) * 0.2
        raw_mats.append(g)
        transposed = m >= n
        g_can = g.t() if transposed else g
        tr, tc = g_can.shape
        x_buf[i, :tr, :tc] = g_can
        inv_r[i, 0, 0] = 1.0 / float(tr)
        rms_s[i, 0, 0] = muon_rms_scale(m, n, rms_target=0.2)

    beta2 = 0.95
    bc2 = 1.0 - beta2
    out_fast, v_fast = _fast_ns5_normuon_bucket_kernel(
        x_buf,
        v_buf,
        inv_r,
        rms_s,
        torch.full((), 1.0 / bc2, dtype=torch.float32),
        ns_steps=5,
        ns_eps=1e-7,
        use_bf16_ns=False,
        normuon=True,
        beta2=beta2,
        normuon_eps=1e-7,
    )

    for i, ((m, n), g) in enumerate(zip(shapes, raw_mats)):
        transposed = m >= n
        tr, tc = (n, m) if transposed else (m, n)
        # Reference NS5 + NorMuon (exact original b2_normuon_int8_sr math)
        o_ref = newton_schulz_5(g, steps=5, eps=1e-7, ns_dtype=torch.float32)
        reduce_dim = -1 if m >= n else -2
        s_ref = o_ref.square().mean(dim=reduce_dim, keepdim=True)
        v_ref = (1.0 - beta2) * s_ref
        v_hat = v_ref / bc2
        orig_norm = o_ref.norm()
        scaled_ref = o_ref / (v_hat.sqrt() + 1e-7)
        o_ref = scaled_ref * (orig_norm / scaled_ref.norm().clamp(min=1e-12))
        upd_ref = o_ref * muon_rms_scale(m, n, rms_target=0.2)

        sl = out_fast[i, :tr, :tc]
        upd_fast = sl.t() if transposed else sl
        assert torch.allclose(upd_fast, upd_ref, atol=2e-5, rtol=1e-4)

        v_fast_i = v_fast[i, 0, :tc].view((m, 1) if m >= n else (1, n))
        assert torch.allclose(v_fast_i, v_ref, atol=1e-6, rtol=1e-5)

        # Padded regions must remain strictly exact 0.0
        if tr < pad_r:
            assert float(out_fast[i, tr:, :].abs().max().item()) == 0.0
        if tc < pad_c:
            assert float(out_fast[i, :, tc:].abs().max().item()) == 0.0
            assert float(v_fast[i, 0, tc:].abs().max().item()) == 0.0


@pytest.mark.parametrize("momentum_dtype,normuon", [("int8", True), ("fp32", False)])
def test_fast_muon_step_numerical_parity_vs_original(
    momentum_dtype: str,
    normuon: bool,
) -> None:
    """Verify fast_muon_step=True matches original b2/b1 across wide, tall, square & non-256 shapes."""
    torch.manual_seed(404)
    # Include exact non-256-divisible shapes from d2_recurrent_mhc ((81, 128), (128, 31)) + square
    shapes = [
        (29, 128),
        (128, 29),
        (81, 128),
        (128, 81),
        (48, 256),
        (256, 48),
        (64, 64),
        (17, 19),
    ]
    params_ref = [nn.Parameter((torch.randn(sh) * 0.05).to(torch.bfloat16)) for sh in shapes]
    params_fast = [nn.Parameter(p.detach().clone()) for p in params_ref]
    adam_ref = [nn.Parameter((torch.randn(32) * 0.05).to(torch.bfloat16))]
    adam_fast = [nn.Parameter(adam_ref[0].detach().clone())]

    common_kw = dict(
        lr=1e-3,
        weight_decay=0.05,
        betas=(0.9, 0.95),
        muon_momentum=0.95,
        nesterov=True,
        ns_steps=5,
        ns_dtype="fp32",
        stochastic_rounding=False,
        momentum_dtype=momentum_dtype,
        momentum_block_size=256,
        momentum_stochastic_rounding=False,
        normuon=normuon,
        adamw_state_dtype="int8",
        adamw_state_stochastic_rounding=False,
    )
    opt_ref = HybridMuonBF16Optimizer(
        muon_params=params_ref, adamw_params=adam_ref, fast_muon_step=False, **common_kw  # type: ignore[arg-type]
    )
    opt_fast = HybridMuonBF16Optimizer(
        muon_params=params_fast, adamw_params=adam_fast, fast_muon_step=True, **common_kw  # type: ignore[arg-type]
    )

    sched_ref = torch.optim.lr_scheduler.LambdaLR(opt_ref, lr_lambda=lambda s: 0.85**s)
    sched_fast = torch.optim.lr_scheduler.LambdaLR(opt_fast, lr_lambda=lambda s: 0.85**s)

    for step in range(5):
        torch.manual_seed(1000 + step)
        for pr, pf in zip(params_ref, params_fast):
            g = (torch.randn(pr.shape) * 0.1).to(torch.bfloat16)
            pr.grad = g.clone()
            pf.grad = g.clone()
        ga = (torch.randn(32) * 0.1).to(torch.bfloat16)
        adam_ref[0].grad = ga.clone()
        adam_fast[0].grad = ga.clone()

        opt_ref.step()
        opt_fast.step()
        sched_ref.step()
        sched_fast.step()

    summary = opt_fast.fast_plan_summary()
    assert summary["fast_muon_step"] is True
    assert summary["num_super_buckets"] < summary["num_exact_shapes"]

    for pr, pf in zip(params_ref, params_fast):
        # BF16 weight parity (at most 0-1 ULP from FP32 baddbmm reduction order)
        assert torch.allclose(pf.float(), pr.float(), atol=5e-4, rtol=1e-2)
        if momentum_dtype == "int8":
            assert torch.equal(opt_fast.state[pf]["exp_avg_q"], opt_ref.state[pr]["exp_avg_q"])
            assert torch.allclose(
                opt_fast.state[pf]["exp_avg_scale"],
                opt_ref.state[pr]["exp_avg_scale"],
                atol=1e-6,
            )
        else:
            assert torch.allclose(
                opt_fast.state[pf]["exp_avg"], opt_ref.state[pr]["exp_avg"], atol=1e-6
            )
        if normuon:
            assert opt_fast.state[pf]["normuon_v"].shape == opt_ref.state[pr]["normuon_v"].shape
            assert torch.allclose(
                opt_fast.state[pf]["normuon_v"],
                opt_ref.state[pr]["normuon_v"],
                atol=1e-5,
                rtol=1e-4,
            )
    assert torch.equal(adam_fast[0].detach(), adam_ref[0].detach())


def test_compile_muon_step_aot_eager_fullgraph_and_windows_fallback() -> None:
    """Verify compile_muon_step=True works with fullgraph aot_eager AND falls back cleanly w/o Triton."""
    cfg = _build_dummy_cfg(lr=2e-3, weight_decay=0.05)

    # 1. Exact parity between fast_muon_step eager and compile_muon_step (aot_eager, fullgraph=True)
    m_eager = _build_tiny_hybrid_model()
    m_comp = _build_tiny_hybrid_model()
    m_comp.load_state_dict(m_eager.state_dict())

    opt_eager = build_b2_normuon_optimizer(m_eager, cfg, fast_muon_step=True, compile_muon_step=False)
    opt_comp = build_b2_normuon_optimizer(
        m_comp, cfg, fast_muon_step=True, compile_muon_step=True, compile_backend="aot_eager"
    )
    assert opt_comp.compile_muon_step_active is True
    assert opt_comp.fast_muon_step is True

    # Deterministic rounding mode for bit-exact eager vs compiled check
    opt_eager.stochastic_rounding = False
    opt_eager.momentum_stochastic_rounding = False
    opt_comp.stochastic_rounding = False
    opt_comp.momentum_stochastic_rounding = False
    assert opt_eager._adamw is not None and opt_comp._adamw is not None
    opt_eager._adamw.stochastic_rounding = False
    opt_eager._adamw.state_stochastic_rounding = False
    opt_comp._adamw.stochastic_rounding = False
    opt_comp._adamw.state_stochastic_rounding = False

    sched_eager = torch.optim.lr_scheduler.LambdaLR(opt_eager, lr_lambda=lambda s: 0.9**s)
    sched_comp = torch.optim.lr_scheduler.LambdaLR(opt_comp, lr_lambda=lambda s: 0.9**s)

    torch.manual_seed(303)
    input_ids = torch.randint(0, 256, (2, 24), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :6] = -100

    losses_comp: list[float] = []
    for _ in range(10):
        opt_eager.zero_grad(set_to_none=True)
        opt_comp.zero_grad(set_to_none=True)
        loss_e = m_eager(input_ids=input_ids, labels=labels)["loss"]
        loss_c = m_comp(input_ids=input_ids, labels=labels)["loss"]
        losses_comp.append(float(loss_c.item()))
        loss_e.backward()
        loss_c.backward()
        opt_eager.step()
        opt_comp.step()
        sched_eager.step()
        sched_comp.step()

    assert opt_comp.compile_muon_step_active is True  # Never fell back during 10 LR-changing steps!
    assert losses_comp[-1] < losses_comp[0]
    for pe, pc in zip(m_eager.parameters(), m_comp.parameters()):
        assert torch.allclose(pc.float(), pe.float(), atol=1e-4, rtol=1e-3)

    # 2. Graceful fallback when compile_muon_step=True and compile_backend=None (Windows w/o Triton)
    m_fb = _build_tiny_hybrid_model()
    opt_fb = build_b2_normuon_optimizer(m_fb, cfg, fast_muon_step=True, compile_muon_step=True)
    assert opt_fb.fast_muon_step is True
    for _ in range(3):
        opt_fb.zero_grad(set_to_none=True)
        loss = m_fb(input_ids=input_ids, labels=labels)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        opt_fb.step()
    summary_fb = opt_fb.fast_plan_summary()
    if not summary_fb["compile_muon_step_active"]:
        assert summary_fb["compile_muon_step_fallback_reason"] is not None


def test_fast_muon_checkpoint_cross_compat_and_partial_grad_fallback() -> None:
    """Verify state_dict roundtrips seamlessly between fast_muon_step=False and True."""
    cfg = _build_dummy_cfg(lr=1e-3, weight_decay=0.05)
    m_orig = _build_tiny_hybrid_model()
    m_fast = _build_tiny_hybrid_model()
    m_fast.load_state_dict(m_orig.state_dict())

    opt_orig = build_b2_normuon_optimizer(m_orig, cfg, fast_muon_step=False)
    opt_fast = build_b2_normuon_optimizer(m_fast, cfg, fast_muon_step=True)
    for opt in (opt_orig, opt_fast):
        opt.stochastic_rounding = False
        opt.momentum_stochastic_rounding = False
        assert opt._adamw is not None
        opt._adamw.stochastic_rounding = False
        opt._adamw.state_stochastic_rounding = False

    torch.manual_seed(55)
    input_ids = torch.randint(0, 256, (2, 20), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :4] = -100

    # Train 2 steps on original, load checkpoint into fast, verify 3rd step matches original
    for _ in range(2):
        opt_orig.zero_grad(set_to_none=True)
        m_orig(input_ids=input_ids, labels=labels)["loss"].backward()
        opt_orig.step()

    m_fast.load_state_dict(m_orig.state_dict())
    opt_fast.load_state_dict(opt_orig.state_dict())

    opt_orig.zero_grad(set_to_none=True)
    opt_fast.zero_grad(set_to_none=True)
    m_orig(input_ids=input_ids, labels=labels)["loss"].backward()
    m_fast(input_ids=input_ids, labels=labels)["loss"].backward()
    opt_orig.step()
    opt_fast.step()

    for po, pf in zip(m_orig.parameters(), m_fast.parameters()):
        assert torch.allclose(pf.float(), po.float(), atol=5e-4, rtol=1e-2)

    # Save from fast -> load into fresh original -> verify exact state dtypes
    sd_fast = opt_fast.state_dict()
    opt_orig2 = build_b2_normuon_optimizer(m_orig, cfg, fast_muon_step=False)
    opt_orig2.load_state_dict(sd_fast)
    for p in opt_orig2.param_groups[0]["params"]:
        st = opt_orig2.state[p]
        assert st["exp_avg_q"].dtype == torch.int8
        assert st["exp_avg_scale"].dtype == torch.float32
        assert st["normuon_v"].dtype == torch.float32

    # Partial grad fallback: if one Muon param has grad=None, fast path falls back without error
    opt_fast.zero_grad(set_to_none=True)
    m_fast(input_ids=input_ids, labels=labels)["loss"].backward()
    opt_fast.param_groups[0]["params"][0].grad = None
    opt_fast.step()
    for p in m_fast.parameters():
        assert torch.isfinite(p).all()


def test_fast_muon_super_bucketing_on_d2_recurrent_and_non_256_shapes() -> None:
    """Verify fast_muon_step handles d2_recurrent_mhc & non-256-divisible Core shapes cleanly."""
    from src.config import load_train_config
    from src.experiments.hyperloop_routing import patch_d2_recurrent_mhc

    # 1. Verify exact super-bucket compression on real 40M Standard & 40M d2_recurrent_mhc shapes
    cfg_40m = load_train_config("configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    with torch.device("meta"):
        m_std_40m = DummyQwenHybridModel(cfg_40m.model)
    muon_std, _, _ = partition_muon_parameters(m_std_40m)
    sb_std = _plan_super_bucket_groups(muon_std, align_tc=16, ns_steps=5)
    assert len(sb_std) <= 8  # Down from 21 exact shapes (176 tensors)
    for r_pad, c_pad, _ in sb_std:
        assert r_pad % 16 == 0 and c_pad % 16 == 0

    # 2. Live CPU training with d2_recurrent_mhc + fast b2_normuon_int8_sr + LambdaLR
    # Use 8 baseline layers (1 prelude + 6 inner + 1 coda) so 4 Core blocks fit strictly iso-byte
    model = _build_tiny_hybrid_model(num_layers=8, engram_layers=(1, 3, 5, 7))
    cfg_tiny = _build_dummy_cfg(lr=2e-3, weight_decay=0.05)
    # Re-cast to FP32 before patch_d2_recurrent_mhc (matches harness CPU-before-BF16 order)
    for p in model.parameters():
        p.data = p.data.to(torch.float32)
    patch_d2_recurrent_mhc(model, cfg_tiny, num_core_blocks=2, num_loops=3)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)

    opt = build_b2_normuon_optimizer(model, cfg_tiny, fast_muon_step=True, compile_muon_step=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.95**s)

    torch.manual_seed(808)
    input_ids = torch.randint(0, 256, (2, 24), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :6] = -100

    losses: list[float] = []
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        loss = out["loss"]
        assert torch.isfinite(loss)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()
        sched.step()

    assert losses[-1] < losses[0]
    summary = opt.fast_plan_summary()
    assert summary["num_super_buckets"] < summary["num_exact_shapes"]
    for _, r_pad, c_pad in summary["bucket_shapes"]:
        assert r_pad % 16 == 0 and c_pad % 16 == 0
    for p in model.parameters():
        assert p.dtype == torch.bfloat16
        assert torch.isfinite(p).all()

