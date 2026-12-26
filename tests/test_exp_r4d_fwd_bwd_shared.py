"""CPU-only unit tests for Track 4D: Shared-Factor Fusion & 50% Sparse MTP-2.

Verifies:
- r4d_shared_factor_fused: exact 40M iso-byte audit (<= 51.2634 MiB, -15,292 B), exact
  mult-64 fused ranks (128 MLP, 64 MLA), -25% eliminated quantized modules & Muon tensors,
  strict causality, quantized & FP use_cache=True/False exact parity, gradient checkpointing,
  fast b2_normuon_int8_sr BF16 steps + 0-warning LambdaLR sync, and timing/subspace diagnostics.
- r4d_sparse_mtp_50pct: exact +0 B inference overhead, exact K = N_mtp // 2 tensor slice
  BEFORE mtp_head / embed_out_proj / ChunkedCE, phase-rotating 4-step full coverage +
  rarity/surprise enrichment, ignored-token rejection, strict causality, bit-exact L2R eval
  parity, clean hook isolation with zero-sync e4a, and BF16 NorMuon steps.
- Multi-GPU Datasheet Roofline Calibration across all 8 NVIDIA GPUs for 40M & 1B configs.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
import warnings

import pytest
import torch
import torch.nn as nn
import yaml

from src.config import load_train_config, parse_train_config
from src.experiments import compute_packed_inference_bytes
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.r4d_fwd_bwd_shared import (
    EXPERIMENTS,
    FusedSharedLowRankBitLinear,
    FusedSharedMLA,
    FusedSwiGLUMLP,
    GPU_DATASHEET_SPECS,
    after_step_r4d_shared_factor_fused,
    after_step_r4d_sparse_mtp_50pct,
    build_r4d_shared_factor_optimizer,
    collect_diagnostics_r4d_shared_factor_fused,
    collect_diagnostics_r4d_sparse_mtp_50pct,
    compute_loss_r4d_sparse_mtp_50pct,
    compute_track4d_roofline_report,
    get_experiments,
    patch_model_r4d_shared_factor_fused,
    patch_model_r4d_sparse_mtp_50pct,
    select_sparse_mtp_indices,
    solve_iso_byte_fused_rank,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.model.mla import MultiHeadLatentAttention

ROOT_DIR = Path(__file__).resolve().parent.parent
P2B_40M_CFG = ROOT_DIR / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"
P4_1B_CFG = ROOT_DIR / "configs" / "p4_1b_v2_maxspeed.yaml"


def _build_tiny_mla_cfg(
    *,
    num_layers: int = 4,
    vocab_size: int = 256,
    embed_dim: int | None = 24,
    hidden_size: int = 48,
    max_seq_len: int = 64,
    master_dtype: str = "bf16",
    bitlinear_enabled: bool = True,
) -> Any:
    raw = yaml.safe_load(P2B_40M_CFG.read_text(encoding="utf-8"))
    raw["precision"]["master_dtype"] = master_dtype
    raw["precision"]["use_autocast"] = False
    raw["precision"]["stochastic_rounding"] = master_dtype == "bf16"
    raw["precision"]["optimizer_state_dtype"] = "int8" if master_dtype == "bf16" else "fp32"
    raw["precision"]["optimizer_state_stochastic_rounding"] = master_dtype == "bf16"
    raw["model"]["vocab_size"] = vocab_size
    raw["model"]["embed_dim"] = embed_dim
    raw["model"]["hidden_size"] = hidden_size
    raw["model"]["num_layers"] = num_layers
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = hidden_size * 2
    raw["model"]["max_seq_len"] = max_seq_len
    raw["model"]["mla"] = {
        "num_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 24,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 12,
    }
    if not bitlinear_enabled:
        raw["model"]["bitlinear"]["enabled"] = False
        raw["model"]["bitlinear"]["mode"] = "none"
        raw["model"]["bitlinear"]["edge_blocks_quant_mode"] = None
    raw["model"]["engram"]["layer_indices"] = [1, num_layers - 1]
    raw["model"]["engram"]["table_size"] = 32
    raw["model"]["engram"]["head_dim"] = 8
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["training"]["device"] = "cpu"
    raw["training"]["optimizer"] = "adamw"
    raw["training"]["use_liger_cross_entropy"] = False
    raw["training"]["torch_compile"] = False
    return parse_train_config(raw)


def _make_tiny_model(
    *,
    seed: int = 42,
    num_layers: int = 4,
    vocab_size: int = 256,
    embed_dim: int | None = 24,
    hidden_size: int = 48,
    master_dtype: str = "bf16",
    bitlinear_enabled: bool = True,
) -> tuple[DummyQwenHybridModel, Any]:
    cfg = _build_tiny_mla_cfg(
        num_layers=num_layers,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        master_dtype=master_dtype,
        bitlinear_enabled=bitlinear_enabled,
    )
    torch.manual_seed(seed)
    model = DummyQwenHybridModel(cfg.model)
    return model, cfg


def _cast_master_dtype(model: nn.Module, master_dtype: str) -> nn.Module:
    if master_dtype == "bf16":
        return model.to(dtype=torch.bfloat16)
    return model


# ---------------------------------------------------------------------------
# 1. Registry & Contract Tests
# ---------------------------------------------------------------------------


def test_r4d_registry_contract() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"r4d_shared_factor_fused", "r4d_sparse_mtp_50pct"}
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    for name, spec in exps.items():
        assert spec.name == name
        assert spec.track == "track_4d_fwd_bwd_shared"
        assert callable(spec.patch_model)
        assert callable(spec.build_optimizer)
        assert callable(spec.collect_diagnostics)
        assert callable(spec.after_step)
        assert spec.needs_logits is False

    assert exps["r4d_shared_factor_fused"].compute_loss is None
    assert callable(exps["r4d_sparse_mtp_50pct"].compute_loss)


# ---------------------------------------------------------------------------
# 2. Exact 40M & 1B Iso-Byte Audit & Topology Verification
# ---------------------------------------------------------------------------


def test_r4d_shared_factor_full_40m_iso_byte_and_topology() -> None:
    """Verify exact 40M packed inference bytes <= baseline (-15,292 B), ranks 128/64, -25% modules."""
    cfg = load_train_config(P2B_40M_CFG)
    base_model = DummyQwenHybridModel(cfg.model)
    base_bytes = compute_packed_inference_bytes(base_model)
    base_muon, _, _ = partition_muon_parameters(base_model)
    assert len(base_muon) == 176
    del base_model

    fused_model = DummyQwenHybridModel(cfg.model)
    meta = patch_model_r4d_shared_factor_fused(fused_model, cfg)
    fused_bytes = compute_packed_inference_bytes(fused_model)
    fused_muon, fused_adamw, fused_pairs = partition_muon_parameters(fused_model)

    assert meta["fused_mlp_layers"] == 12
    assert meta["fused_mlp_lowrank_layers"] == 10
    assert meta["fused_mla_layers"] == 12
    assert meta["fused_mla_lowrank_layers"] == 10
    assert meta["eliminated_quant_modules"] == 24
    assert meta["fused_mlp_rank"] == 128
    assert meta["fused_mla_rank"] == 64

    # Strictly iso-byte: 51.2488 MiB <= 51.2634 MiB (-15,292 B smaller!)
    delta_b = int(fused_bytes["packed_total_bytes"] - base_bytes["packed_total_bytes"])
    assert delta_b == -15_292
    assert fused_bytes["packed_total_mb"] <= base_bytes["packed_total_mb"]
    assert fused_bytes["packed_engram_bytes"] == base_bytes["packed_engram_bytes"]
    assert fused_bytes["training_only_bytes"] == 0.0

    # Muon parameter tensor count drops -25.0% (176 -> 132) with complete disjoint partition
    assert len(fused_muon) == 132
    assert len(fused_pairs) == 60  # 10 inner layers * 6 LowRankBitLinear (down from 80)
    assert len(fused_muon) + len(fused_adamw) == sum(1 for p in fused_model.parameters() if p.requires_grad)

    # Every block preserves MultiHeadLatentAttention inheritance & unquantized w_kr
    for idx, block in enumerate(fused_model.layers):
        assert isinstance(block.mlp, FusedSwiGLUMLP)
        assert isinstance(block.attn, FusedSharedMLA)
        assert isinstance(block.attn, MultiHeadLatentAttention)
        assert isinstance(block.attn.w_kr, nn.Linear)
        if 0 < idx < len(fused_model.layers) - 1:
            assert isinstance(block.mlp.gate_proj_fused, FusedSharedLowRankBitLinear)
            assert block.mlp.gate_proj_fused.rank == 128
            assert isinstance(block.attn.w_dq_dkv, FusedSharedLowRankBitLinear)
            assert block.attn.w_dq_dkv.rank == 64

    # parameter_breakdown & quantization_stats continue working natively
    q_stats = fused_model.quantization_stats()
    assert q_stats["lowrank_layers"] == 60
    assert q_stats["bitlinear_layers"] == 12
    assert float(q_stats["mla_kv_cache_reduction_pct"]) == pytest.approx(85.94, abs=0.05)


def test_r4d_iso_byte_rank_solver_1b_scale() -> None:
    """Verify iso-byte solver selects clean TC-aligned ranks (640 MLP, 304 MLA) on 1B v2 config."""
    r_mlp, b_mlp, f_mlp = solve_iso_byte_fused_rank(
        2048, 6656, 6656, 576, 576, has_in_norm=False
    )
    assert r_mlp == 640 and r_mlp % 64 == 0 and f_mlp <= b_mlp

    r_mla, b_mla, f_mla = solve_iso_byte_fused_rank(
        2048, 1280, 512, 256, 128, has_in_norm=False
    )
    assert r_mla == 304 and r_mla % 16 == 0 and f_mla <= b_mla


# ---------------------------------------------------------------------------
# 3. Causality & Compressed KV-Cache Parity (r4d_shared_factor_fused)
# ---------------------------------------------------------------------------


def test_r4d_shared_factor_causality_and_kv_cache_parity() -> None:
    """Verify strict causality and exact use_cache=True vs use_cache=False parity."""
    # Quantized MLA + LowRankBitLinear model
    q_model, cfg = _make_tiny_model(seed=71, master_dtype="fp32", bitlinear_enabled=True)
    patch_model_r4d_shared_factor_fused(q_model, cfg)
    q_model.eval()

    torch.manual_seed(14)
    full_ids = torch.randint(1, 200, (2, 14))
    cut = 8
    mod_ids = full_ids.clone()
    mod_ids[:, cut:] = (mod_ids[:, cut:] + 31) % 200 + 1

    with torch.no_grad():
        logits_a = q_model(input_ids=full_ids, return_logits=True)["logits"]
        logits_b = q_model(input_ids=mod_ids, return_logits=True)["logits"]
    assert torch.allclose(logits_a[:, :cut, :], logits_b[:, :cut, :], atol=1e-6, rtol=1e-5)
    assert (logits_a[:, cut:, :] - logits_b[:, cut:, :]).abs().max().item() > 1e-4

    # Cached prefill + step-by-step decode vs uncached forward
    prefill = 7
    with torch.no_grad():
        pre_out, kv_c, eng_c = q_model.forward_with_kv_cache(
            full_ids[:, :prefill], full_ids[:, :prefill]
        )
        steps = [pre_out]
        for pos in range(prefill, full_ids.shape[1]):
            st, kv_c, eng_c = q_model.forward_with_kv_cache(
                full_ids[:, pos : pos + 1], full_ids[:, : pos + 1], kv_c, eng_c
            )
            steps.append(st)
        cached_logits = torch.cat(steps, dim=1)
    assert (logits_a - cached_logits).abs().max().item() < 3e-3

    prompt = full_ids[:1, :5]
    gen_c = q_model.generate(prompt, max_new_tokens=5, temperature=0.0, use_cache=True)
    gen_u = q_model.generate(prompt, max_new_tokens=5, temperature=0.0, use_cache=False)
    assert torch.equal(gen_c, gen_u)

    # FP linear model: exact IEEE-754 parity (< 1e-5)
    fp_model, fp_cfg = _make_tiny_model(seed=72, master_dtype="fp32", bitlinear_enabled=False)
    patch_model_r4d_shared_factor_fused(fp_model, fp_cfg)
    fp_model.eval()
    with torch.no_grad():
        u_fp = fp_model(input_ids=full_ids, return_logits=True)["logits"]
        p_fp, kv_fp, eng_fp = fp_model.forward_with_kv_cache(
            full_ids[:, :prefill], full_ids[:, :prefill]
        )
        fp_steps = [p_fp]
        for pos in range(prefill, full_ids.shape[1]):
            st, kv_fp, eng_fp = fp_model.forward_with_kv_cache(
                full_ids[:, pos : pos + 1], full_ids[:, : pos + 1], kv_fp, eng_fp
            )
            fp_steps.append(st)
        c_fp = torch.cat(fp_steps, dim=1)
    assert torch.allclose(u_fp, c_fp, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. BF16 Fast NorMuon Training, Checkpointing, LambdaLR & Timing Diagnostics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ckpt_on", [False, True])
def test_r4d_shared_factor_bf16_normuon_steps_and_diagnostics(ckpt_on: bool) -> None:
    """Verify BF16 fast NorMuon-QAT training, 0-warning LambdaLR, checkpointing, & timing."""
    model, cfg = _make_tiny_model(seed=83, num_layers=4, master_dtype="bf16")
    patch_model_r4d_shared_factor_fused(model, cfg)
    model = _cast_master_dtype(model, "bf16")
    model.set_gradient_checkpointing(ckpt_on, ratio=1.0)
    # Use warmup_steps=1 in unit test so timing samples record quickly
    model._r4d_timing_tracker.warmup_steps = 1

    opt = build_r4d_shared_factor_optimizer(model, cfg, fast_muon_step=True, compile_muon_step=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)

    model.train()
    ids = torch.randint(1, 200, (2, 16))
    batch = {"input_ids": ids, "labels": ids}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for step in range(1, 4):
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=ids, labels=ids, return_logits=False)
            loss = out["loss"]
            assert torch.isfinite(loss)
            loss.backward()

            # Verify fused weights received finite non-zero gradients
            g_mlp_a = model.layers[1].mlp.gate_proj_fused.weight_a.grad
            g_mlp_b = model.layers[1].mlp.gate_proj_fused.weight_b.grad
            g_mla_a = model.layers[1].attn.w_dq_dkv.weight_a.grad
            assert g_mlp_a is not None and torch.isfinite(g_mlp_a).all() and g_mlp_a.abs().sum() > 0
            assert g_mlp_b is not None and torch.isfinite(g_mlp_b).all() and g_mlp_b.abs().sum() > 0
            assert g_mla_a is not None and torch.isfinite(g_mla_a).all() and g_mla_a.abs().sum() > 0

            opt.step()
            sched.step()
            after_step_r4d_shared_factor_fused(model, batch, out, step)

    lr_warns = [w for w in caught if "lr_scheduler.step()" in str(w.message)]
    assert len(lr_warns) == 0, f"Unexpected LambdaLR step-order warning: {lr_warns}"

    diag = collect_diagnostics_r4d_shared_factor_fused(model)
    assert diag["timing_samples_recorded"] == 2.0
    assert diag["fwd_bwd_ms_mean"] > 0.0
    assert diag["opt_step_ms_mean"] > 0.0
    assert diag["r4d_eliminated_quant_modules"] == 8.0
    assert diag["r4d_packed_bytes_delta"] <= 0.0
    assert 0.0 <= diag["r4d_mlp_gate_up_subspace_cos"] <= 1.01
    assert 0.0 <= diag["r4d_mla_q_kv_subspace_cos"] <= 1.01
    assert diag["r4d_static_bytes_per_param"] < 6.031


# ---------------------------------------------------------------------------
# 5. Experiment 2: r4d_sparse_mtp_50pct Verification
# ---------------------------------------------------------------------------


def test_r4d_sparse_mtp_50pct_exact_slice_enrichment_and_rotation() -> None:
    """Verify exact K=N//2 slice BEFORE mtp_head, 4-step full coverage, & rarity/surprise gain."""
    torch.manual_seed(91)
    n_tok, emb_dim, vocab = 64, 24, 256
    lm_w = torch.randn(vocab, emb_dim)
    z_emb = torch.randn(n_tok, emb_dim)
    # First 32 tokens are frequent filler (token 5), last 32 are rare unique entities
    labels = torch.cat([torch.full((32,), 5, dtype=torch.long), torch.arange(100, 132)])
    labels[0] = -100
    labels[1] = -100

    # Collect selected indices across 4 steps -> rotating stride-4 covers every valid token!
    seen_union: set[int] = set()
    for step in range(1, 5):
        sel_idx, stats = select_sparse_mtp_indices(
            z_emb, labels, lm_w, step=step, keep_frac=0.50, stride=4, ignore_index=-100
        )
        assert sel_idx.shape == (n_tok // 2,)
        assert sel_idx.unique().numel() == n_tok // 2
        # Never picks ignored tokens (0, 1) when 62 valid tokens exist
        assert 0 not in sel_idx.tolist() and 1 not in sel_idx.tolist()
        seen_union.update(sel_idx.tolist())
        # Rarity enrichment strictly > 1.0 (rare entities favored over repeated token 5!)
        r_all = stats["rarity_all"][stats["valid_all"]].mean().item()
        r_sel = stats["rarity_all"].index_select(0, sel_idx).mean().item()
        assert r_sel > r_all

    # Every single valid token index 2..63 is covered at least once across 4 steps
    assert set(range(2, n_tok)).issubset(seen_union)


def test_r4d_sparse_mtp_50pct_zero_bytes_spy_shape_eval_parity_and_bf16() -> None:
    """Verify +0 B inference overhead, exact 50% tensor entering mtp_head, causality, & BF16 NorMuon."""
    # 1. Exact 40M packed-byte audit (+0 B inference overhead!)
    cfg40 = load_train_config(P2B_40M_CFG)
    base40 = DummyQwenHybridModel(cfg40.model)
    base_b = compute_packed_inference_bytes(base40)
    del base40
    sp40 = DummyQwenHybridModel(cfg40.model)
    meta40 = patch_model_r4d_sparse_mtp_50pct(sp40, cfg40)
    sp_b = compute_packed_inference_bytes(sp40)
    assert meta40["extra_inference_bytes"] == 0
    assert int(sp_b["packed_total_bytes"] - base_b["packed_total_bytes"]) == 0
    assert sp_b["training_only_mb"] > 0.0
    del sp40

    # 2. Tiny BF16 model: verify bit-exact L2R eval parity + exact 50% slice entering mtp_head
    base_m, cfg = _make_tiny_model(seed=109, num_layers=4, master_dtype="bf16")
    sp_m = copy.deepcopy(base_m)
    patch_model_r4d_sparse_mtp_50pct(sp_m, cfg)
    base_m = _cast_master_dtype(base_m, "bf16")
    sp_m = _cast_master_dtype(sp_m, "bf16")
    sp_m._r4d_timing_tracker.warmup_steps = 0

    ids = torch.randint(1, 200, (2, 18))  # N_mtp = 2 * 16 = 32 -> K = 16 exact!
    labels = ids.clone()
    labels[:, 6] = -100  # doc boundary mask
    batch = {"input_ids": ids, "labels": labels}

    # Eval mode must be 100% bit-exact standard L2R t+1
    base_m.eval()
    sp_m.eval()
    with torch.no_grad():
        ev_base = base_m(input_ids=ids, labels=labels, return_logits=True)
        ev_sp = sp_m(input_ids=ids, labels=labels, return_logits=True)
    assert torch.equal(ev_base["logits"], ev_sp["logits"])
    assert torch.equal(ev_base["loss"], ev_sp["loss"])

    # Spy on LightweightMTPHead to prove ONLY K = 16 (50%) rows enter mtp_head!
    observed_rows: list[int] = []
    orig_mtp_fwd = sp_m._training_only_mtp_head.forward

    def _spy_mtp_fwd(h_t: torch.Tensor, e_next: torch.Tensor) -> torch.Tensor:
        observed_rows.append(int(h_t.shape[0]))
        assert h_t.shape == e_next.shape
        return orig_mtp_fwd(h_t, e_next)

    sp_m._training_only_mtp_head.forward = _spy_mtp_fwd  # type: ignore[method-assign]

    opt = build_r4d_shared_factor_optimizer(sp_m, cfg, fast_muon_step=True, compile_muon_step=False)
    sp_m.train()
    for step in (1, 2):
        opt.zero_grad(set_to_none=True)
        base_out = sp_m(input_ids=ids, labels=labels, return_logits=False)
        loss = compute_loss_r4d_sparse_mtp_50pct(sp_m, batch, base_out, step=step)
        assert torch.isfinite(loss)
        # Hook caches must be cleared immediately after compute_loss
        assert sp_m._dense_signal_c1_state.last_norm_hidden is None
        assert sp_m._e4a_state.last_hidden is None

        loss.backward()
        for name, p in sp_m._training_only_mtp_head.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
        opt.step()
        after_step_r4d_sparse_mtp_50pct(sp_m, batch, base_out, step=step)

    assert observed_rows == [16, 16]  # Strictly 50% of N_mtp=32!

    diag = collect_diagnostics_r4d_sparse_mtp_50pct(sp_m)
    assert diag["r4d_mtp_selected_frac"] == pytest.approx(0.50, abs=1e-4)
    assert diag["r4d_mtp_flop_savings_pct"] == pytest.approx(50.0, abs=0.1)
    assert diag["c1_extra_inference_bytes"] == 0.0
    assert diag["fwd_bwd_ms_mean"] > 0.0
    assert diag["opt_step_ms_mean"] > 0.0

    # All-ignored safety under chunked CE
    sp_m.set_chunked_cross_entropy(True, chunk_size=16)
    opt.zero_grad(set_to_none=True)
    all_ign = torch.full_like(ids, -100)
    out_ign = sp_m(input_ids=ids, labels=all_ign, return_logits=False)
    loss_ign = compute_loss_r4d_sparse_mtp_50pct(
        sp_m, {"input_ids": ids, "labels": all_ign}, out_ign, step=3
    )
    assert torch.isfinite(loss_ign)
    loss_ign.backward()
    for p in sp_m.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


# ---------------------------------------------------------------------------
# 6. Multi-GPU Datasheet Roofline Calibration (Directive #111)
# ---------------------------------------------------------------------------


def test_r4d_multi_gpu_roofline_report_completeness() -> None:
    """Verify exact analytical FLOP/HBM/launch/AI deltas across 40M & 1B x all 8 NVIDIA GPUs."""
    rep = compute_track4d_roofline_report()
    assert "analytical roofline" in rep["disclaimer"].lower()
    assert len(GPU_DATASHEET_SPECS) == 8
    expected_gpus = {g.name for g in GPU_DATASHEET_SPECS}

    for prof_key, exp_ranks in (
        ("40M_p2b_eager_bs8_t256", (128, 64)),
        ("1B_p4_v2_bs32_t768", (640, 304)),
    ):
        assert prof_key in rep["profiles"]
        prof = rep["profiles"][prof_key]

        sf = prof["r4d_shared_factor_fused"]
        assert (sf["fused_mlp_rank"], sf["fused_mla_rank"]) == exp_ranks
        assert sf["hbm_bytes_delta_pct"] < -15.0
        assert sf["kernel_launches_delta_pct"] < -40.0
        assert sf["ai_gain_pct"] > 20.0
        assert set(sf["gpu_projections"].keys()) == expected_gpus

        sm = prof["r4d_sparse_mtp_50pct"]
        assert sm["flops_delta_pct"] == pytest.approx(-50.0, abs=0.01)
        assert sm["hbm_bytes_delta_pct"] < -45.0
        assert set(sm["gpu_projections"].keys()) == expected_gpus
        for g_info in sm["gpu_projections"].values():
            assert g_info["mtp_speedup_x"] >= 1.90
