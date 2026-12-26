"""CPU-only unit tests for Round-4 Option (B) v4 Dream-Combo A/B (`bf16` vs `fp8`).

Verifies every mandatory composition, iso-byte, causality, optimizer-attachment, and telemetry
requirement strictly on CPU:
1. Auto-discovery via `discover_experiments()` (`r4_dream_combo_v4_bf16`, `r4_dream_combo_v4_fp8`).
2. Exact 40M packed-byte audit (`packed_total_mb < 51.2634 MiB`, exact 1:1 parity between `bf16`
   and `fp8`, zero double-counting across Hadamard-INT4 + Shared-Factor + MoD Hyperloop).
3. Exact parameter partition (`60` 2D ternary Muon/FP8 slots across Prelude + 4 Core + Coda after
   Shared-Factor fusion; zero leaks of Hadamard-INT4 Engram, MoD routers, Sinkhorn mHC, or MTP head).
4. `FP8NorMuonOptimizer` cleanly attaches to `FusedSharedLowRankBitLinear` / `BitLinear` inside
   `FusedSwiGLUMLP` & `FusedSharedMLA` and leaves `HadamardInt4STEEngram` & MoD routers untouched.
5. Single-CE slope (`d(total)/d(base_loss) == 1.0`), `e4a`-before-`SparseMTP` hook isolation,
   strict causal eval (with `eval_k1/eval_k2` thresholding), and cached decode parity across 4D
   Hadamard Engram + FusedSharedMLA.
6. 5-step CPU training smoke test on BOTH `r4_dream_combo_v4_bf16` and `r4_dream_combo_v4_fp8`
   with `0` NaN/Inf and ALL combined diagnostics verified present & finite.
7. Zero edits to base `src/model/`, `src/training/`, `src/config.py`, or `configs/`.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess

import pytest
import torch

from src.config import (
    BitLinearConfig,
    CheckpointConfig,
    DataConfig,
    EngramConfig,
    LoggingConfig,
    MambaAdapterConfig,
    MLAConfig,
    ModelConfig,
    PrecisionConfig,
    TrainExperimentConfig,
    TrainLoopConfig,
    load_train_config,
)
from src.experiments import compute_packed_inference_bytes, discover_experiments
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.r4_dream_combo_v4 import (
    DreamAdaptiveMoDHyperloopCore,
    EXPERIMENTS,
    get_experiments,
)
from src.experiments.r4b_engram_frontier import HadamardInt4STEEngram
from src.experiments.r4c_fp8_normuon import (
    FP8NorMuonBitLinear,
    FP8NorMuonLowRankBitLinear,
    FP8NorMuonOptimizer,
)
from src.experiments.r4d_fwd_bwd_shared import FusedSharedMLA, FusedSwiGLUMLP
from src.model.dummy_model import DummyQwenHybridModel

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_40M_PATH = REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"


def _make_tiny_train_cfg(
    *,
    num_layers: int = 12,
    vocab_size: int = 256,
    max_steps: int = 20,
) -> TrainExperimentConfig:
    engram_layers = (2, 5, 8, 11) if num_layers >= 12 else (2, 5, num_layers - 1)
    mcfg = ModelConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=192,
        max_seq_len=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        embed_dim=32,
        backend="mla",
        mla=MLAConfig(
            kv_lora_rank=16,
            q_lora_rank=32,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=16,
            num_heads=4,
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
            layer_indices=engram_layers,
            table_size=64,
            ngram_orders=(2, 3),
            num_heads=2,
            head_dim=8,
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
    return TrainExperimentConfig(
        seed=42,
        precision=PrecisionConfig(
            master_dtype="bf16",
            autocast_dtype="bf16",
            use_autocast=True,
            stochastic_rounding=True,
            optimizer_state_dtype="int8",
            optimizer_state_block_size=256,
            optimizer_state_stochastic_rounding=True,
        ),
        model=mcfg,
        data=DataConfig(
            dataset_name="dummy",
            dataset_config=None,
            split="train",
            text_column="text",
            tokenizer_name="dummy",
            streaming=True,
            shuffle_buffer_size=10,
            context_len=8,
            target_len=32,
        ),
        training=TrainLoopConfig(
            device="cpu",
            optimizer="adamw_fused",
            learning_rate=8e-4,
            min_learning_rate=8e-5,
            weight_decay=0.05,
            betas=(0.9, 0.95),
            grad_clip_norm=1.0,
            max_steps=max_steps,
            batch_size=4,
            grad_accum_steps=1,
            warmup_steps=5,
            lr_schedule="cosine",
        ),
        checkpoint=CheckpointConfig(
            dir="tmp_ckpt",
            save_every_steps=100,
            save_total_limit=2,
            resume_from_checkpoint=False,
        ),
        logging=LoggingConfig(
            output_dir="runs",
            run_name="r4_dream_combo_v4_test",
            log_every_steps=10,
            write_csv=False,
            write_jsonl=False,
        ),
    )


def test_v4_dream_combo_discovery_and_contract() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"r4_dream_combo_v4_bf16", "r4_dream_combo_v4_fp8"}
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    discovered = discover_experiments()
    assert "r4_dream_combo_v4_bf16" in discovered
    assert "r4_dream_combo_v4_fp8" in discovered
    for name in ("r4_dream_combo_v4_bf16", "r4_dream_combo_v4_fp8"):
        spec = discovered[name]
        assert spec.track == "round4_v4_dream_combo"
        assert spec.needs_logits is False
        assert spec.transform_batch is None
        assert callable(spec.patch_model)
        assert callable(spec.build_optimizer)
        assert callable(spec.compute_loss)
        assert callable(spec.collect_diagnostics)
        assert callable(spec.after_step)


def test_v4_dream_combo_40m_exact_iso_byte_and_no_double_counting() -> None:
    """Audit exact 40M packed bytes (< 51.2634 MiB), 60-tensor Muon/FP8 partition, & 1.70B Engram slots."""
    cfg = load_train_config(CONFIG_40M_PATH)
    torch.manual_seed(42)
    base = DummyQwenHybridModel(cfg.model)
    base_pb = compute_packed_inference_bytes(base)
    assert base_pb["packed_total_mb"] == pytest.approx(51.2634, abs=1e-4)

    # Patch both variants identically on CPU and verify exact byte parity & strict iso-byte budget
    pbs: dict[str, dict[str, float]] = {}
    for name in ("r4_dream_combo_v4_bf16", "r4_dream_combo_v4_fp8"):
        torch.manual_seed(42)
        model = DummyQwenHybridModel(cfg.model)
        spec = get_experiments()[name]
        assert spec.patch_model is not None
        meta = spec.patch_model(model, cfg)
        pb = compute_packed_inference_bytes(model)
        pbs[name] = pb

        # Strictly smaller than 51.2634 MiB baseline!
        assert pb["packed_total_mb"] < 51.2634
        assert pb["packed_total_bytes"] < base_pb["packed_total_bytes"] - 20_000
        assert pb["packed_engram_bytes"] == base_pb["packed_engram_bytes"] - 320
        assert pb["training_only_mb"] > 2.0

        # Topology checks: 1 DreamAdaptiveMoDHyperloopCore, 6 FusedSwiGLUMLP, 6 FusedSharedMLA, 4 Hadamard-INT4 Engram
        core = model.layers[0]
        assert isinstance(core, DreamAdaptiveMoDHyperloopCore)
        fused_mlps = [m for m in core.modules() if isinstance(m, FusedSwiGLUMLP)]
        fused_mlas = [m for m in core.modules() if isinstance(m, FusedSharedMLA)]
        had_engrams = [m for m in core.modules() if isinstance(m, HadamardInt4STEEngram)]
        assert len(fused_mlps) == 6
        assert len(fused_mlas) == 6
        assert len(had_engrams) == 4
        assert all((e.table_size_u, e.table_size_v) == (7281, 7282) for e in had_engrams)
        assert meta["hadamard_int4_virtual_slots_total"] == 4 * 8 * 7281 * 7282

        # Exact Muon partition: 60 2D ternary tensors (down from 80 -> -25% via Shared-Factor fusion!), 0 leaks
        muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
        id_to_name = {id(p): n for n, p in model.named_parameters()}
        assert len(muon_params) == 60
        assert len(lowrank_pairs) == 24  # 4 Core blocks x 6 fused LowRank projections each
        assert len(adamw_params) > 180
        for p in muon_params:
            pname = id_to_name[id(p)]
            assert not any(
                bad in pname
                for bad in ("mhc", "loop_", "stream_", "router", "engram", "mtp", "norm", "w_kr")
            ), f"Non-ternary parameter leaked into Muon: {pname}"

        # No parameter id duplication across entire model
        all_ids = [id(p) for p in model.parameters()]
        assert len(all_ids) == len(set(all_ids))

    # BF16 and FP8 variants must have BIT-IDENTICAL packed inference byte breakdown
    assert pbs["r4_dream_combo_v4_bf16"]["packed_total_bytes"] == pbs["r4_dream_combo_v4_fp8"]["packed_total_bytes"]
    assert pbs["r4_dream_combo_v4_bf16"]["packed_engram_bytes"] == pbs["r4_dream_combo_v4_fp8"]["packed_engram_bytes"]


def test_v4_dream_combo_single_ce_causality_and_cached_decode() -> None:
    """Verify exact single-CE slope == 1.0, strict causal eval, and B=1 cached decode parity."""
    torch.manual_seed(17)
    cfg = _make_tiny_train_cfg(num_layers=12)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()["r4_dream_combo_v4_bf16"]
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

    # 2. Strict causality in eval() (calibrated EMA thresholds from the training step above)
    model.eval()
    x1 = torch.randint(1, 200, (2, 20))
    x2 = x1.clone()
    t_cut = 11
    x2[:, t_cut:] = (x2[:, t_cut:] + 29) % cfg.model.vocab_size
    with torch.no_grad():
        y1 = model(input_ids=x1)["logits"]
        y2 = model(input_ids=x2)["logits"]
    assert (y1[:, :t_cut, :] - y2[:, :t_cut, :]).abs().max().item() < 1e-5
    assert (y1[:, t_cut:, :] - y2[:, t_cut:, :]).abs().max().item() > 1e-3

    # 3. Cached B=1 prefill + decode matches uncached eval() across 4D Hadamard Engram + FusedSharedMLA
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


@pytest.mark.parametrize("exp_name", ["r4_dream_combo_v4_bf16", "r4_dream_combo_v4_fp8"])
def test_v4_dream_combo_5_cpu_steps_and_full_diagnostics(exp_name: str) -> None:
    """Run 5 full CPU steps on BOTH BF16 and FP8 variants verifying 0 NaN/Inf & ALL #151 telemetry."""
    torch.manual_seed(77)
    cfg = _make_tiny_train_cfg(num_layers=12, vocab_size=256, max_steps=20)
    model = DummyQwenHybridModel(cfg.model)
    base_pb = compute_packed_inference_bytes(model)

    spec = get_experiments()[exp_name]
    assert spec.patch_model is not None
    assert spec.build_optimizer is not None
    assert spec.compute_loss is not None
    assert spec.collect_diagnostics is not None
    assert spec.after_step is not None

    spec.patch_model(model, cfg)
    pre_fp8_pb = compute_packed_inference_bytes(model)
    assert pre_fp8_pb["packed_total_bytes"] < base_pb["packed_total_bytes"]

    pre_muon_params, _, _ = partition_muon_parameters(model)
    id_to_name_pre = {id(p): n for n, p in model.named_parameters()}
    pre_muon_names = {id_to_name_pre[id(p)] for p in pre_muon_params}

    model = model.to(dtype=torch.bfloat16)
    opt = spec.build_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.5 + 0.5 * (s / 5.0))

    core = model.layers[0]
    assert isinstance(core, DreamAdaptiveMoDHyperloopCore)
    had_mods = [m for m in core.modules() if isinstance(m, HadamardInt4STEEngram)]
    assert len(had_mods) == 4
    init_engram_u = had_mods[0].embeddings_u.weight.detach().clone()
    init_router_w = core.loop1_router.weight.detach().clone()
    init_fp8_flat: torch.Tensor | None = None

    if exp_name == "r4_dream_combo_v4_fp8":
        assert isinstance(opt, FP8NorMuonOptimizer)
        # Exactly 60 FP8 slots matching BF16's 60 Muon 2D ternary matrices (1:1 exact name parity!)
        assert len(opt.slots) == 60
        assert {s.name for s in opt.slots} == pre_muon_names
        init_fp8_flat = opt.w_fp8_flat.detach().clone()
        # Verify FP8 cleanly wrapped FusedSwiGLUMLP & FusedSharedMLA linear factors
        assert any(isinstance(m, FP8NorMuonBitLinear) for m in core.prelude.modules())
        assert any(isinstance(m, FP8NorMuonLowRankBitLinear) for m in core.core_blocks.modules())
        # Verify HadamardInt4STEEngram & MoD routers remained untouched BF16 on AdamW
        for hm in had_mods:
            assert hm.embeddings_u.weight.dtype == torch.bfloat16
            assert hm.embeddings_v.weight.dtype == torch.bfloat16
        assert core.loop1_router.weight.dtype == torch.bfloat16
        assert core.loop2_router.weight.dtype == torch.bfloat16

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
        assert torch.isfinite(loss), f"{exp_name} step {step} non-finite loss: {loss}"
        loss.backward()
        for pname, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"{exp_name} step {step} non-finite grad on {pname}"
        opt.step()
        sched.step()
        spec.after_step(model, batch, out, step)

    # Verify weights actually updated across the 5 CPU steps (no frozen linear/Engram/router params)
    assert not torch.equal(had_mods[0].embeddings_u.weight.detach(), init_engram_u)
    assert not torch.equal(core.loop1_router.weight.detach(), init_router_w)
    if exp_name == "r4_dream_combo_v4_fp8":
        assert isinstance(opt, FP8NorMuonOptimizer)
        opt.verify_fp8_invariants()
        assert init_fp8_flat is not None
        assert not torch.equal(opt.w_fp8_flat.detach(), init_fp8_flat)

    # Run 1 eval forward + B=1 cached decode so eval_k1/eval_k2 populate and cache works on BF16 & FP8
    model.eval()
    with torch.no_grad():
        eval_out = model(input_ids=x, labels=x, return_logits=False)
        assert torch.isfinite(eval_out["loss"])
        lg_pre, kv, eng = model.forward_with_kv_cache(
            step_input_ids=x[:1, :8], full_input_ids=x[:1, :8]
        )
        lg_next, _, _ = model.forward_with_kv_cache(
            step_input_ids=x[:1, 8:9],
            full_input_ids=x[:1, :9],
            kv_caches=kv,
            engram_caches=eng,
        )
        assert torch.isfinite(lg_pre).all() and torch.isfinite(lg_next).all()

    diag = spec.collect_diagnostics(model)
    # Mandatory #151 combined telemetry keys
    required_common = (
        "d2_inter_loop_cos_mean",
        "eval_k1",
        "eval_k2",
        "mod_eval_k1_frac",
        "mod_eval_k2_frac",
        "mod_r1_causal_thresh_acc",
        "mod_r2_causal_thresh_acc",
        "causal_thresh_acc",
        "causal_thresh_acc_l1",
        "causal_thresh_acc_l2",
        "r4d_mtp_selected_frac",
        "r4d_mlp_gate_up_subspace_cos",
        "r4d_mla_q_kv_subspace_cos",
        "gate_alpha",
        "engram_gate_alpha_mean",
        "int4_sat",
        "engram_int4_sat_frac",
        "linear_bytes_per_param_peak",
        "linear_bytes_per_param_steady",
        "opt_step_ms_mean",
        "fwd_bwd_ms_mean",
        "packed_total_mb",
        "iso_byte_delta_kb",
        "lowrank_product_rank_util_mean",
        "lowrank_dead_rank_frac",
    )
    for key in required_common:
        assert key in diag, f"{exp_name} missing required diagnostic key: {key}"
        assert math.isfinite(diag[key]), f"{exp_name} non-finite diagnostic {key}={diag[key]}"

    assert diag["iso_byte_delta_kb"] < 0.0
    assert diag["d2_sinkhorn_max_row_err"] < 1e-6
    assert diag["d2_sinkhorn_max_col_err"] < 1e-6
    assert 0.45 <= diag["r4d_mtp_selected_frac"] <= 0.55

    if exp_name == "r4_dream_combo_v4_fp8":
        for key in ("fp8_sat_frac", "fp8_subnormal_frac", "r4c_fp8_sat_frac", "r4c_fp8_subnormal_frac"):
            assert key in diag, f"FP8 missing diagnostic key: {key}"
            assert math.isfinite(diag[key])
        assert diag["linear_bytes_per_param_peak"] < 3.5
        assert diag["linear_bytes_per_param_steady"] < 2.5
    else:
        assert 4.8 < diag["linear_bytes_per_param_peak"] < 5.5


def test_v4_dream_combo_zero_base_file_modifications() -> None:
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
        "src/experiments/r4_dream_combo_v4.py",
        "tests/test_exp_r4_dream_combo_v4.py",
    }
    unexpected: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        rel = line[3:].strip().replace("\\", "/")
        if rel not in allowed:
            unexpected.append(rel)
    assert not unexpected, f"Unexpected modified/untracked files: {unexpected}"
