"""CPU-only unit tests for Phase 0 Iso-Byte Control (`r4_iso_byte_fullrank_158bit`).

Verifies every mandatory confound-free scientific-control invariant strictly on CPU:
1. Auto-discovery via `discover_experiments()` (`r4_iso_byte_fullrank_158bit`).
2. Exact 40M byte matching vs `r4_dream_combo_v4_bf16`:
   - `abs(linear_bytes_fullrank - linear_bytes_dream_v4) / linear_bytes_dream_v4 <= 0.005`
     (in fact `-224 B` = `-0.0059%` at uniform `intermediate_size = 1176`!)
   - `abs(total_bytes_fullrank - total_bytes_dream_v4) / total_bytes_dream_v4 <= 0.005`
   - `packed_total_mb <= 51.2634` (baseline budget)
   - Bit-identical `packed_embed_bytes`, `packed_engram_bytes`, `hidden_size = 512`,
     `q_lora_rank = 256`, `kv_lora_rank = 128`, head dims, and 4x Hadamard-INT4 Engram
     (`packed_other_bytes` drops by exact `-13,520 B` from eliminated `mid_norm` + smaller `down_proj.norm`)!
   - Strictly `0` `LowRankBitLinear`, `0` `mid_norm`, and `36` Full-Rank `1.58-Bit BitLinear` Muon tensors.
3. Single-CE slope (`== 1.0`), strict causal eval, and B=1 cached decode parity across all 6 blocks.
4. 5-step CPU training smoke test with `NorMuonInt8SR` BF16+SR (`0` NaN/Inf, verified weight updates,
   all combined diagnostics present & finite).
5. Zero edits to base `src/model/`, `src/training/`, `src/config.py`, `configs/`, or `scripts/`.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess

import pytest
import torch

from src.config import load_train_config
from src.experiments import compute_packed_inference_bytes, discover_experiments
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.r4_dream_combo_v4 import (
    DreamAdaptiveMoDHyperloopCore,
    get_experiments as get_v4_experiments,
)
from src.experiments.r4_iso_byte_fullrank import (
    EXPERIMENTS,
    get_experiments,
)
from src.experiments.r4b_engram_frontier import HadamardInt4STEEngram
from src.experiments.r4d_fwd_bwd_shared import FusedSharedMLA, FusedSwiGLUMLP
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.sub1bit import LowRankBitLinear
from tests.test_exp_r4_dream_combo_v4 import _make_tiny_train_cfg

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_40M_PATH = REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"


def test_r4_iso_byte_fullrank_discovery_and_contract() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"r4_iso_byte_fullrank_158bit"}
    assert set(EXPERIMENTS.keys()) == {"r4_iso_byte_fullrank_158bit"}

    discovered = discover_experiments()
    assert "r4_iso_byte_fullrank_158bit" in discovered
    spec = discovered["r4_iso_byte_fullrank_158bit"]
    assert spec.track == "round4_phase0_iso_byte_control"
    assert spec.needs_logits is False
    assert spec.transform_batch is None
    assert callable(spec.patch_model)
    assert callable(spec.build_optimizer)
    assert callable(spec.compute_loss)
    assert callable(spec.collect_diagnostics)
    assert callable(spec.after_step)


def test_r4_iso_byte_fullrank_40m_exact_byte_parity_vs_dream_v4() -> None:
    """Audit exact 40M linear & total byte matching against r4_dream_combo_v4_bf16 at fixed H=512."""
    cfg = load_train_config(CONFIG_40M_PATH)

    # 1. Baseline 40M
    torch.manual_seed(42)
    base = DummyQwenHybridModel(cfg.model)
    base_pb = compute_packed_inference_bytes(base)
    assert base_pb["packed_total_mb"] == pytest.approx(51.2634, abs=1e-4)

    # 2. Reference champion: r4_dream_combo_v4_bf16
    torch.manual_seed(42)
    m_v4 = DummyQwenHybridModel(cfg.model)
    v4_spec = get_v4_experiments()["r4_dream_combo_v4_bf16"]
    assert v4_spec.patch_model is not None
    v4_spec.patch_model(m_v4, cfg)
    v4_pb = compute_packed_inference_bytes(m_v4)

    # 3. Full-Rank 1.58-Bit control: r4_iso_byte_fullrank_158bit
    torch.manual_seed(42)
    m_fr = DummyQwenHybridModel(cfg.model)
    fr_spec = get_experiments()["r4_iso_byte_fullrank_158bit"]
    assert fr_spec.patch_model is not None
    meta = fr_spec.patch_model(m_fr, cfg)
    fr_pb = compute_packed_inference_bytes(m_fr)

    # Exact #158 byte-matching gate: <= ±0.5% on BOTH linear and total bytes, AND <= 51.2634 MiB!
    lin_rel_err = abs(fr_pb["packed_linear_bytes"] - v4_pb["packed_linear_bytes"]) / v4_pb["packed_linear_bytes"]
    tot_rel_err = abs(fr_pb["packed_total_bytes"] - v4_pb["packed_total_bytes"]) / v4_pb["packed_total_bytes"]
    assert lin_rel_err <= 0.005, f"Linear byte mismatch {lin_rel_err*100:.4f}% > 0.5%"
    assert tot_rel_err <= 0.005, f"Total byte mismatch {tot_rel_err*100:.4f}% > 0.5%"
    assert fr_pb["packed_total_mb"] <= 51.2634
    assert fr_pb["packed_total_bytes"] <= base_pb["packed_total_bytes"]

    # On 40M, uniform intermediate_size = 1176 lands within -224 B (-0.0059% linear!)
    assert meta["fullrank_intermediate_size"] == 1176
    assert abs(fr_pb["packed_linear_bytes"] - v4_pb["packed_linear_bytes"]) == 224.0

    # Zero confounds: embed, Engram, training_only are BIT-IDENTICAL; other drops ONLY by mid_norm + down_proj.norm!
    assert fr_pb["packed_embed_bytes"] == v4_pb["packed_embed_bytes"]
    assert fr_pb["packed_engram_bytes"] == v4_pb["packed_engram_bytes"]
    assert fr_pb["packed_other_bytes"] == v4_pb["packed_other_bytes"] - 13_520.0
    assert fr_pb["training_only_bytes"] == v4_pb["training_only_bytes"]

    core = m_fr.layers[0]
    assert isinstance(core, DreamAdaptiveMoDHyperloopCore)
    assert core.hidden_size == 512

    # Strictly 0 LowRankBitLinear, 0 mid_norm, 36 Full-Rank 1.58-Bit BitLinear modules across all 6 blocks
    lowranks = [m for m in m_fr.modules() if isinstance(m, LowRankBitLinear)]
    bitlinears = [m for m in m_fr.modules() if isinstance(m, BitLinear)]
    assert len(lowranks) == 0
    assert len(bitlinears) == 36
    assert all(m.mode == "1.58bit" for m in bitlinears)
    assert not any(hasattr(m, "mid_norm") for m in m_fr.modules())

    # Exact block topology: 6 FusedSwiGLUMLP (all I=1176), 6 FusedSharedMLA (q=256, kv=128), 4 Hadamard-INT4 Engram
    fused_mlps = [m for m in core.modules() if isinstance(m, FusedSwiGLUMLP)]
    fused_mlas = [m for m in core.modules() if isinstance(m, FusedSharedMLA)]
    had_engrams = [m for m in core.modules() if isinstance(m, HadamardInt4STEEngram)]
    assert len(fused_mlps) == 6
    assert all(m.intermediate_size == 1176 for m in fused_mlps)
    assert len(fused_mlas) == 6
    assert all(m.q_lora_rank == 256 and m.kv_lora_rank == 128 for m in fused_mlas)
    assert len(had_engrams) == 4
    assert all((e.table_size_u, e.table_size_v) == (7281, 7282) for e in had_engrams)

    # Exact Muon partition: 36 2D full-rank BitLinear weights, 0 lowrank pairs, 0 leaks, 0 duplicates
    muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(m_fr)
    id_to_name = {id(p): n for n, p in m_fr.named_parameters()}
    assert len(muon_params) == 36
    assert len(lowrank_pairs) == 0
    assert len(adamw_params) > 160
    for p in muon_params:
        pname = id_to_name[id(p)]
        assert not any(
            bad in pname
            for bad in ("mhc", "loop_", "stream_", "router", "engram", "mtp", "norm", "w_kr")
        ), f"Non-BitLinear parameter leaked into Muon: {pname}"
    all_ids = [id(p) for p in m_fr.parameters()]
    assert len(all_ids) == len(set(all_ids))


def test_r4_iso_byte_fullrank_single_ce_causality_and_cached_decode() -> None:
    """Verify exact single-CE slope == 1.0, strict causal eval, and B=1 cached decode parity."""
    torch.manual_seed(19)
    cfg = _make_tiny_train_cfg(num_layers=12, vocab_size=4096)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()["r4_iso_byte_fullrank_158bit"]
    assert spec.patch_model is not None and spec.compute_loss is not None
    spec.patch_model(model, cfg)

    # 1. Single-CE slope == 1.0 & hook cleanup
    model.train()
    x = torch.randint(1, 200, (2, 24))
    batch = {"input_ids": x, "labels": x.clone(), "eos_token_id": 0}
    out = model(input_ids=x, labels=x)
    probe_base = out["loss"].detach().clone().requires_grad_(True)
    total = spec.compute_loss(model, batch, {"loss": probe_base}, step=3)
    grad_base = torch.autograd.grad(total, probe_base, retain_graph=True)[0]
    assert abs(float(grad_base.item()) - 1.0) < 1e-6
    assert getattr(model, "_e4a_state").last_hidden is None
    assert getattr(model, "_dense_signal_c1_state").last_norm_hidden is None

    # 2. Strict causality in eval()
    model.eval()
    x1 = torch.randint(1, 200, (2, 20))
    x2 = x1.clone()
    t_cut = 11
    x2[:, t_cut:] = (x2[:, t_cut:] + 31) % cfg.model.vocab_size
    with torch.no_grad():
        y1 = model(input_ids=x1)["logits"]
        y2 = model(input_ids=x2)["logits"]
    assert (y1[:, :t_cut, :] - y2[:, :t_cut, :]).abs().max().item() < 1e-5
    assert (y1[:, t_cut:, :] - y2[:, t_cut:, :]).abs().max().item() > 1e-3

    # 3. Cached B=1 prefill + token-by-token decode parity
    ids = torch.randint(1, 200, (1, 16))
    with torch.no_grad():
        full_logits = model(input_ids=ids)["logits"]
        prefill_len = 8
        lg_pre, kv, eng = model.forward_with_kv_cache(
            step_input_ids=ids[:, :prefill_len],
            full_input_ids=ids[:, :prefill_len],
        )
        chunks = [lg_pre]
        for pos in range(prefill_len, ids.shape[1]):
            lg, kv, eng = model.forward_with_kv_cache(
                step_input_ids=ids[:, pos : pos + 1],
                full_input_ids=ids[:, : pos + 1],
                kv_caches=kv,
                engram_caches=eng,
            )
            chunks.append(lg)
        cached_logits = torch.cat(chunks, dim=1)
    assert (cached_logits[:, :prefill_len] - full_logits[:, :prefill_len]).abs().max().item() < 1e-5
    assert (cached_logits - full_logits).abs().mean().item() < 5e-4
    assert (cached_logits - full_logits).abs().max().item() < 5e-3


def test_r4_iso_byte_fullrank_5_cpu_steps_and_diagnostics() -> None:
    """Run 5 full CPU steps with NorMuonInt8SR BF16+SR verifying 0 NaN/Inf, updates, & telemetry."""
    torch.manual_seed(77)
    cfg = _make_tiny_train_cfg(num_layers=12, vocab_size=4096, max_steps=20)
    model = DummyQwenHybridModel(cfg.model)

    spec = get_experiments()["r4_iso_byte_fullrank_158bit"]
    assert spec.patch_model is not None
    assert spec.build_optimizer is not None
    assert spec.compute_loss is not None
    assert spec.collect_diagnostics is not None
    assert spec.after_step is not None

    spec.patch_model(model, cfg)
    model = model.to(dtype=torch.bfloat16)
    opt = spec.build_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.5 + 0.5 * (s / 5.0))

    core = model.layers[0]
    assert isinstance(core, DreamAdaptiveMoDHyperloopCore)
    init_core_gate = core.core_blocks[0].mlp.gate_proj_fused.weight.detach().clone()
    had_mods = [m for m in core.modules() if isinstance(m, HadamardInt4STEEngram)]
    init_engram_u = had_mods[0].embeddings_u.weight.detach().clone()
    init_router_w = core.loop1_router.weight.detach().clone()

    x = torch.randint(1, 200, (4, 32))
    model.train()
    for step in range(1, 6):
        batch = {
            "input_ids": x.clone(),
            "labels": x.clone(),
            "eos_token_id": 0,
            "unique_tokens_delta": int(x.numel()),
        }
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=batch["input_ids"], labels=batch["labels"], return_logits=False)
        loss = spec.compute_loss(model, batch, out, step)
        assert torch.isfinite(loss), f"Step {step} non-finite loss: {loss}"
        loss.backward()
        for pname, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Step {step} non-finite grad on {pname}"
        opt.step()
        sched.step()
        spec.after_step(model, batch, out, step)

    assert not torch.equal(core.core_blocks[0].mlp.gate_proj_fused.weight.detach(), init_core_gate)
    assert not torch.equal(had_mods[0].embeddings_u.weight.detach(), init_engram_u)
    assert not torch.equal(core.loop1_router.weight.detach(), init_router_w)

    model.eval()
    with torch.no_grad():
        eval_out = model(input_ids=x, labels=x, return_logits=False)
        assert torch.isfinite(eval_out["loss"])

    diag = spec.collect_diagnostics(model)
    required_keys = (
        "fullrank_intermediate_size",
        "baseline_intermediate_size",
        "fullrank_bitlinear_count",
        "fullrank_lowrank_count",
        "dream_v4_linear_bytes",
        "fullrank_linear_bytes",
        "fullrank_vs_dream_v4_linear_delta_bytes",
        "fullrank_vs_dream_v4_linear_rel_delta_pct",
        "fullrank_vs_dream_v4_total_delta_bytes",
        "fullrank_vs_dream_v4_total_rel_delta_pct",
        "bitlinear_erank_mean",
        "bitlinear_rank_util_mean",
        "bitlinear_frac_zero",
        "d2_inter_loop_cos_mean",
        "eval_k1",
        "eval_k2",
        "causal_thresh_acc",
        "r4d_mtp_selected_frac",
        "gate_alpha",
        "int4_sat",
        "linear_bytes_per_param_peak",
        "linear_bytes_per_param_steady",
        "opt_step_ms_mean",
        "packed_total_mb",
        "packed_linear_mb",
        "iso_byte_delta_kb",
    )
    for key in required_keys:
        assert key in diag, f"Missing diagnostic key: {key}"
        assert math.isfinite(diag[key]), f"Non-finite diagnostic {key}={diag[key]}"

    assert diag["fullrank_lowrank_count"] == 0.0
    assert diag["fullrank_bitlinear_count"] == 36.0
    assert abs(diag["fullrank_vs_dream_v4_linear_rel_delta_pct"]) <= 0.5
    assert abs(diag["fullrank_vs_dream_v4_total_rel_delta_pct"]) <= 0.5
    assert diag["iso_byte_delta_kb"] <= 0.0
    assert diag["d2_sinkhorn_max_row_err"] < 1e-6
    assert diag["d2_sinkhorn_max_col_err"] < 1e-6
    assert 0.45 <= diag["r4d_mtp_selected_frac"] <= 0.55


def test_r4_iso_byte_fullrank_zero_base_file_modifications() -> None:
    """Guardrail: ZERO edits to base src/model/, src/training/, src/config.py, configs/, or scripts/."""
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip("git status unavailable")

    allowed = {
        "src/experiments/__init__.py",
        "src/experiments/r4_iso_byte_fullrank.py",
        "tests/test_exp_r4_iso_byte_fullrank.py",
    }
    unexpected: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        rel = line[3:].strip().replace("\\", "/")
        if rel not in allowed:
            unexpected.append(rel)
    assert not unexpected, f"Unexpected modified/untracked files: {unexpected}"
