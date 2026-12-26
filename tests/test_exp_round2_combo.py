"""CPU-only unit & integration tests for Round-2 Super-Multiplier combinations."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from src.config import (
    BitLinearConfig,
    CheckpointConfig,
    DataConfig,
    EngramConfig,
    GenerationConfig,
    LoggingConfig,
    MambaAdapterConfig,
    MLAConfig,
    ModelConfig,
    PrecisionConfig,
    TrainExperimentConfig,
    TrainLoopConfig,
    load_train_config,
)
from src.experiments import (
    compute_packed_inference_bytes,
    discover_experiments,
)
from src.experiments.dense_signal import compute_loss_c1_mtp_t2
from src.experiments.round2_combo import (
    ContrastAwareSpacedReplayController,
    _compute_window_contrast_stats,
    get_experiments,
    l2r_tail_cooldown_scale,
)
from src.experiments.token_multiplier_wild import _compute_e4a_loss, _compute_e4b_loss
from src.model.dummy_model import DummyQwenHybridModel

REPO_ROOT = Path(__file__).resolve().parent.parent
P2B_40M_CFG = REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"


def _make_tiny_train_cfg(
    *,
    max_steps: int = 10,
    vocab_size: int = 256,
    embed_dim: int = 32,
    hidden_size: int = 64,
    num_layers: int = 3,
    max_seq_len: int = 64,
) -> TrainExperimentConfig:
    model_cfg = ModelConfig(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=128,
        max_seq_len=max_seq_len,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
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
            target_bits=0.5,
            edge_blocks_quant_mode="bitlinear",
            eps=1e-5,
        ),
        engram=EngramConfig(
            enabled=True,
            layer_indices=(1,),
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
            use_autocast=False,
            stochastic_rounding=True,
            optimizer_state_dtype="int8",
            optimizer_state_block_size=256,
            optimizer_state_stochastic_rounding=True,
        ),
        model=model_cfg,
        data=DataConfig(
            dataset_name="synthetic",
            dataset_config=None,
            split="train",
            text_column="text",
            tokenizer_name="synthetic",
            streaming=True,
            shuffle_buffer_size=10,
            context_len=8,
            target_len=32,
        ),
        training=TrainLoopConfig(
            device="cpu",
            optimizer="adamw_fused",
            learning_rate=8e-4,
            min_learning_rate=3e-5,
            weight_decay=0.05,
            betas=(0.9, 0.95),
            grad_clip_norm=1.0,
            max_steps=max_steps,
            batch_size=3,
            grad_accum_steps=1,
            warmup_steps=2,
            lr_schedule="cosine",
        ),
        checkpoint=CheckpointConfig(
            dir="checkpoints/test_r2",
            save_every_steps=100,
            save_total_limit=2,
            resume_from_checkpoint=False,
        ),
        logging=LoggingConfig(
            output_dir="runs/test_r2",
            run_name="test_r2",
            log_every_steps=5,
            write_csv=False,
            write_jsonl=False,
        ),
        generation=GenerationConfig(
            prompt="test",
            max_new_tokens=4,
            temperature=0.0,
            top_k=0,
        ),
    )


def _make_batch(
    *,
    bsz: int = 3,
    seq_len: int = 40,
    vocab_size: int = 256,
    eos_id: int = 240,
    step: int = 1,
) -> dict[str, object]:
    gen = torch.Generator().manual_seed(100 + step)
    inp = torch.randint(0, vocab_size - 20, (bsz, seq_len), generator=gen)
    inp[0, 18] = eos_id
    lbl = inp.clone()
    lbl[0, 19] = -100
    return {
        "input_ids": inp,
        "labels": lbl,
        "context_ids": None,
        "eos_token_id": eos_id,
        "step": step,
        "unique_tokens_delta": bsz * seq_len,
    }


def test_discovery_and_contract() -> None:
    discovered = discover_experiments()
    assert "r2_super_vnext" in discovered
    assert "r2_super_rehearsal" in discovered
    specs = get_experiments()
    for name in ("r2_super_vnext", "r2_super_rehearsal"):
        spec = specs[name]
        assert spec.needs_logits is False
        assert spec.patch_model is not None
        assert spec.build_optimizer is not None
        assert spec.compute_loss is not None
        assert spec.transform_batch is not None
        assert spec.after_step is not None
        assert spec.collect_diagnostics is not None


@pytest.mark.parametrize("exp_name", ["r2_super_vnext", "r2_super_rehearsal"])
def test_40m_exact_iso_byte_audit_strictly_below_baseline(exp_name: str) -> None:
    """Both Round-2 stacks MUST be strictly <= baseline packed_total_bytes (-298 B on 40M!)."""
    cfg = load_train_config(P2B_40M_CFG)
    cfg = replace(cfg, training=replace(cfg.training, max_steps=2500))

    # Measure exact packed bytes on real CPU tensors (meta data_ptr() == 0 collides identical shapes)
    model = DummyQwenHybridModel(cfg.model)
    base_bytes = compute_packed_inference_bytes(model)

    spec = get_experiments()[exp_name]
    spec.patch_model(model, cfg)  # type: ignore[misc]
    r2_bytes = compute_packed_inference_bytes(model)

    delta_bytes = int(r2_bytes["packed_total_bytes"] - base_bytes["packed_total_bytes"])
    # a2_engram_int4_ste saves -320 B; c2_mla_value_res adds +22 B -> exact net -298 B!
    assert int(base_bytes["packed_total_bytes"]) == 53_753_564
    assert delta_bytes == -298, f"Expected exact -298 B delta, got {delta_bytes} B"
    assert r2_bytes["packed_total_mb"] <= base_bytes["packed_total_mb"]
    # Training-only heads (c1 MTP + e4b FutureBagHead) are excluded from inference & logged separately
    assert r2_bytes["training_only_mb"] > 2.5


def test_l2r_tail_cooldown_schedule() -> None:
    assert l2r_tail_cooldown_scale(1, 2500, 0.15) == 1.0
    assert l2r_tail_cooldown_scale(2125, 2500, 0.15) == 1.0
    mid = l2r_tail_cooldown_scale(2312, 2500, 0.15)
    assert 0.45 < mid < 0.55
    assert l2r_tail_cooldown_scale(2500, 2500, 0.15) == 0.0


def test_single_ce_summation_no_double_counting() -> None:
    """Verify primary CE is counted EXACTLY ONCE (never double-counted by e4a/e4b)."""
    torch.manual_seed(7)
    cfg = _make_tiny_train_cfg(max_steps=100)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()["r2_super_vnext"]
    spec.patch_model(model, cfg)  # type: ignore[misc]
    model.to(dtype=torch.bfloat16)
    model.train()

    batch = _make_batch(step=10)
    out = model(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    # Capture pure auxiliary terms separately by re-running hooks via fresh forward
    comb_loss = spec.compute_loss(model, batch, out, 10)  # type: ignore[misc]
    state = getattr(model, "_r2_combo_state")
    base_val = float(out["loss"].detach().float().item())

    # c1_total = base + c1_aux; total = c1_total + e4a_aux + e4b_aux
    # Check that total - (e4a_aux + e4b_aux) == c1_total AND c1_total > base_val
    reconstructed = state.last_c1_total_loss + state.last_e4a_aux_loss + state.last_e4b_aux_loss
    assert abs(float(comb_loss.item()) - reconstructed) < 1e-4
    # If base CE had been added 2x or 3x, comb_loss would be >= 2 * base_val
    assert float(comb_loss.item()) < 1.8 * base_val

    # Independent verification: pass base_loss + 100.0 -> total must shift by EXACTLY +100.0 (slope == 1.0!)
    out2 = model(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    shifted_out = dict(out2)
    shifted_out["loss"] = out2["loss"] + 100.0
    comb_shifted = spec.compute_loss(model, batch, shifted_out, 10)  # type: ignore[misc]
    delta = float(comb_shifted.item()) - float(comb_loss.item())
    assert abs(delta - 100.0) < 1e-3, f"Primary CE slope != 1.0 (delta={delta:.4f} vs 100.0)"


def test_contrast_metric_surfaces_structured_low_loss_facts() -> None:
    """Scale-invariant contrast (p95-p50)/max(p50,0.5) ranks spiky factual windows above flat prose."""
    # Flat high-entropy prose: uniform ~6.5..7.5 -> low contrast
    prose = torch.linspace(6.2, 7.6, steps=64)
    # Structured factual bio: 70% template glue ~0.3, 30% hard entity spans ~4.2 -> HUGE contrast
    fact = torch.cat([torch.full((44,), 0.3), torch.full((20,), 4.2)])
    valid = torch.ones(64, dtype=torch.bool)

    m_p, u_p, c_p, _ = _compute_window_contrast_stats(prose, valid)
    m_f, u_f, c_f, _ = _compute_window_contrast_stats(fact, valid)
    assert u_f < u_p  # Lower absolute upper-quartile than prose
    assert c_f > 5.0 * c_p  # Yet >5x higher scale-invariant within-window contrast!
    assert m_f < m_p


@pytest.mark.parametrize("exp_name", ["r2_super_vnext", "r2_super_rehearsal"])
def test_end_to_end_bf16_training_cooldown_eval_purity_and_hook_cleanup(exp_name: str) -> None:
    """Full CPU training loop (with b2 NorMuon int8+SR), L2R tail cooldown, hook cleanup, & eval purity."""
    torch.manual_seed(2026)
    cfg = _make_tiny_train_cfg(max_steps=10)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()[exp_name]
    patch_meta = spec.patch_model(model, cfg)  # type: ignore[misc]
    assert patch_meta["r2_variant"] == exp_name

    model.to(dtype=torch.bfloat16)
    optimizer = spec.build_optimizer(model, cfg)  # type: ignore[misc]

    # For rehearsal test, lower warmup_admit_step & intervals so admission & replay both fire in 10 steps
    ctrl = getattr(model, "_r2_rehearsal_controller", None)
    if ctrl is not None:
        ctrl.warmup_admit_step = 2
        ctrl.intervals = (2, 4, 8)
        ctrl.z_admit_min = -1.0  # guarantee admission on random tiny tokens

    model.train()
    seen_unique_less_than_total = False
    for step in range(1, 11):
        batch = _make_batch(step=step)
        tb_out = spec.transform_batch(batch, step, model)  # type: ignore[misc]
        batch_t, tb_meta = tb_out
        if int(tb_meta["unique_tokens_delta"]) < int(batch_t["input_ids"].numel()):
            seen_unique_less_than_total = True

        # At final step (step=10, cooldown == 0.0), e1b MUST NOT transform any tokens (100% pure L2R!)
        if step == 10:
            assert len(batch_t.get("_r2_cloze_rows", set())) == 0

        optimizer.zero_grad(set_to_none=True)
        base_out = model(
            input_ids=batch_t["input_ids"],  # type: ignore[arg-type]
            labels=batch_t["labels"],  # type: ignore[arg-type]
            return_logits=False,
        )
        loss = spec.compute_loss(model, batch_t, base_out, step)  # type: ignore[misc]
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
        optimizer.step()
        spec.after_step(model, batch_t, base_out, step)  # type: ignore[misc]

        # All 3+ read-only hooks MUST be cleanly cleared after every step
        assert getattr(model, "_dense_signal_c1_state").last_norm_hidden is None
        assert getattr(model, "_e4a_state").last_hidden is None
        assert getattr(model, "_e4b_state").last_norm_hidden is None
        if ctrl is not None:
            assert ctrl._captured_hidden is None

    if exp_name == "r2_super_rehearsal":
        assert isinstance(ctrl, ContrastAwareSpacedReplayController)
        assert ctrl.total_admitted > 0
        # Every stored entry in buffer must contain ZERO sentinel IDs (pure L2R!)
        for entry in ctrl._entries.values():
            assert int(entry.input_ids_cpu.max().item()) <= 240
        assert seen_unique_less_than_total

    # Eval purity & strict causality check
    model.eval()
    eval_a = torch.randint(0, 200, (2, 24))
    eval_b = eval_a.clone()
    eval_b[:, 12:] = (eval_b[:, 12:] + 13) % 200
    with torch.no_grad():
        logits_a = model(input_ids=eval_a, return_logits=True)["logits"]
        logits_b = model(input_ids=eval_b, return_logits=True)["logits"]
    assert torch.allclose(logits_a[:, :12, :], logits_b[:, :12, :], atol=0.0, rtol=0.0)
    assert getattr(model, "_e4a_state").last_hidden is None
    assert getattr(model, "_e4b_state").last_norm_hidden is None

    diag = spec.collect_diagnostics(model)  # type: ignore[misc]
    assert diag["r2_cooldown_scale_last"] == 0.0
    assert "packed_engram_mb" in diag
    assert "c1_mtp_lambda" in diag
    assert "c2_gate_mean" in diag
    assert "e4a_nce_loss" in diag
    assert "e4b_bag_kl" in diag
    assert all(torch.isfinite(torch.tensor(v)) for v in diag.values())
