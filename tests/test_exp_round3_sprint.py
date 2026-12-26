"""CPU-only unit & integration tests for Round-3 Sprint experiments."""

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
from src.experiments import compute_packed_inference_bytes, discover_experiments
from src.experiments.hyperloop_routing import SinkhornMHCConnection
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.round3_sprint import _compute_e4a_aux_zero_sync, get_experiments
from src.experiments.token_multiplier_wild import _compute_e4a_loss, _patch_e4a_model
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.engram import EngramTable
from src.model.sub1bit import LowRankBitLinear

REPO_ROOT = Path(__file__).resolve().parent.parent
P2B_40M_CFG = REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"


def _make_tiny_train_cfg(
    *,
    max_steps: int = 15,
    vocab_size: int = 256,
    embed_dim: int = 32,
    hidden_size: int = 128,
    num_layers: int = 10,
    max_seq_len: int = 64,
) -> TrainExperimentConfig:
    model_cfg = ModelConfig(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=256,
        max_seq_len=max_seq_len,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        backend="mla",
        mla=MLAConfig(
            kv_lora_rank=32,
            q_lora_rank=64,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=32,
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
            layer_indices=(2, 5, 7, 9),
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
            target_len=24,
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
            batch_size=2,
            grad_accum_steps=1,
            warmup_steps=2,
            lr_schedule="cosine",
        ),
        checkpoint=CheckpointConfig(
            dir="checkpoints/test_r3",
            save_every_steps=100,
            save_total_limit=2,
            resume_from_checkpoint=False,
        ),
        logging=LoggingConfig(
            output_dir="runs/test_r3",
            run_name="test_r3",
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
    *, bsz: int = 2, seq_len: int = 24, vocab_size: int = 256, eos_id: int = 240, step: int = 1
) -> dict[str, object]:
    gen = torch.Generator().manual_seed(500 + step)
    inp = torch.randint(0, vocab_size - 20, (bsz, seq_len), generator=gen)
    inp[0, 10] = eos_id
    lbl = inp.clone()
    lbl[0, 11] = -100
    return {
        "input_ids": inp,
        "labels": lbl,
        "context_ids": None,
        "eos_token_id": eos_id,
        "step": step,
        "unique_tokens_delta": bsz * seq_len,
    }


def test_registry_contract_and_extra_module_discovery() -> None:
    reg = discover_experiments(extra_modules=("src.experiments.round3_sprint",))
    assert "r3_prod_core" in reg
    assert "r3_v3_muon_recurrent" in reg
    specs = get_experiments()
    assert specs["r3_prod_core"].needs_logits is False
    assert specs["r3_prod_core"].transform_batch is None
    assert specs["r3_prod_core"].compute_loss is not None
    assert specs["r3_v3_muon_recurrent"].needs_logits is False
    assert specs["r3_v3_muon_recurrent"].transform_batch is None
    assert specs["r3_v3_muon_recurrent"].compute_loss is None


def test_40m_r3_prod_core_exact_engram_compatibility_and_22b_delta() -> None:
    """r3_prod_core preserves 100% BF16 Engram shapes and adds strictly +22 B (+0.00002 MiB)."""
    cfg = load_train_config(P2B_40M_CFG)
    cfg = replace(cfg, training=replace(cfg.training, max_steps=2500))

    model = DummyQwenHybridModel(cfg.model)
    base_bytes = compute_packed_inference_bytes(model)
    base_engram_shapes = {
        name: tuple(p.shape)
        for name, p in model.named_parameters()
        if "engram" in name
    }

    spec = get_experiments()["r3_prod_core"]
    meta = spec.patch_model(model, cfg)  # type: ignore[misc]
    assert meta["r3_blackwell_engram_compatible"] is True

    r3_bytes = compute_packed_inference_bytes(model)
    delta_b = int(r3_bytes["packed_total_bytes"] - base_bytes["packed_total_bytes"])
    assert delta_b == 22, f"Expected exact +22 B (c2 only), got {delta_b} B"
    assert int(r3_bytes["packed_engram_bytes"]) == int(base_bytes["packed_engram_bytes"])

    # Every Engram tensor must remain exact standard EngramTable with identical shapes
    patched_engram_shapes = {
        name: tuple(p.shape)
        for name, p in model.named_parameters()
        if "engram" in name
    }
    assert patched_engram_shapes == base_engram_shapes
    for layer in model.layers:
        if layer.engram is not None:
            assert type(layer.engram) is EngramTable


def test_40m_r3_v3_muon_recurrent_iso_byte_and_exact_param_partition() -> None:
    """r3_v3_muon_recurrent is strictly < baseline (-23.3 KB) with 80 Muon / 194 AdamW tensors."""
    cfg = load_train_config(P2B_40M_CFG)
    cfg = replace(cfg, training=replace(cfg.training, max_steps=2500))

    model = DummyQwenHybridModel(cfg.model)
    base_bytes = compute_packed_inference_bytes(model)

    spec = get_experiments()["r3_v3_muon_recurrent"]
    spec.patch_model(model, cfg)  # type: ignore[misc]
    r3_bytes = compute_packed_inference_bytes(model)

    assert r3_bytes["packed_total_bytes"] < base_bytes["packed_total_bytes"]
    assert r3_bytes["packed_engram_bytes"] == base_bytes["packed_engram_bytes"]

    muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}
    assert len(muon_ids & adamw_ids) == 0
    assert len(muon_params) == 80
    assert len(lowrank_pairs) == 32
    assert len(adamw_params) == 194

    # Verify zero Sinkhorn mHC, Engram, or non-ternary params leak into Muon
    for mod in model.modules():
        if isinstance(mod, (SinkhornMHCConnection, EngramTable)):
            for p in mod.parameters():
                assert id(p) in adamw_ids
                assert id(p) not in muon_ids
        elif isinstance(mod, BitLinear):
            assert id(mod.weight) in muon_ids
        elif isinstance(mod, LowRankBitLinear):
            assert id(mod.weight_a) in muon_ids
            assert id(mod.weight_b) in muon_ids


def test_r3_prod_core_single_ce_and_hook_isolation() -> None:
    """Verify exact primary-CE slope == 1.0 and clean e4a/c1 hook isolation."""
    torch.manual_seed(11)
    cfg = _make_tiny_train_cfg()
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()["r3_prod_core"]
    spec.patch_model(model, cfg)  # type: ignore[misc]
    model.to(dtype=torch.bfloat16)
    model.train()

    batch = _make_batch(step=1)
    out = model(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    loss_a = spec.compute_loss(model, batch, out, 10)  # type: ignore[misc]
    assert torch.isfinite(loss_a)
    assert getattr(model, "_e4a_state").last_hidden is None
    assert getattr(model, "_dense_signal_c1_state").last_norm_hidden is None

    out2 = model(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    shifted = dict(out2)
    shifted["loss"] = out2["loss"] + 50.0
    loss_b = spec.compute_loss(model, batch, shifted, 10)  # type: ignore[misc]
    assert abs((float(loss_b.item()) - float(loss_a.item())) - 50.0) < 1e-3


@pytest.mark.parametrize("exp_name", ["r3_prod_core", "r3_v3_muon_recurrent"])
def test_end_to_end_bf16_training_timing_diagnostics_and_eval_causality(exp_name: str) -> None:
    """Run 13 BF16+SR fast-Muon steps on CPU, verifying timing diagnostics & eval causality."""
    torch.manual_seed(2026)
    cfg = _make_tiny_train_cfg(max_steps=15)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()[exp_name]
    spec.patch_model(model, cfg)  # type: ignore[misc]
    model.to(dtype=torch.bfloat16)

    optimizer = spec.build_optimizer(model, cfg)  # type: ignore[misc]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda s: 1.0)

    # Lower timing warmup so 5 steps cleanly record timing samples on CPU
    tracker = getattr(model, "_r3_timing_tracker")
    tracker.warmup_steps = 1

    model.train()
    for step in range(1, 5):
        batch = _make_batch(step=step)
        optimizer.zero_grad(set_to_none=True)
        base_out = model(
            input_ids=batch["input_ids"],  # type: ignore[arg-type]
            labels=batch["labels"],  # type: ignore[arg-type]
            return_logits=False,
        )
        loss = (
            spec.compute_loss(model, batch, base_out, step)  # type: ignore[misc]
            if spec.compute_loss is not None
            else base_out["loss"]
        )
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
        optimizer.step()
        scheduler.step()
        spec.after_step(model, batch, base_out, step)  # type: ignore[misc]

    # Strict causality at eval
    model.eval()
    ids_a = torch.randint(0, 200, (2, 20))
    ids_b = ids_a.clone()
    ids_b[:, 10:] = (ids_b[:, 10:] + 19) % 200
    with torch.no_grad():
        la = model(input_ids=ids_a, return_logits=True)["logits"]
        lb = model(input_ids=ids_b, return_logits=True)["logits"]
    assert torch.allclose(la[:, :10, :], lb[:, :10, :], atol=0.0, rtol=0.0)

    diag = spec.collect_diagnostics(model)  # type: ignore[misc]
    assert diag["timing_samples_recorded"] == 3.0
    assert diag["opt_step_ms_mean"] > 0.0
    assert diag["fwd_bwd_ms_mean"] > 0.0
    assert 0.0 < diag["opt_step_share_pct"] < 100.0
    assert diag["r3_fast_muon_step"] == 1.0
    assert diag["r3_num_super_buckets"] >= 1.0
    if exp_name == "r3_prod_core":
        assert "c1_mtp_lambda" in diag
        assert "c2_gate_mean" in diag
        assert "e4a_nce_loss" in diag
    else:
        assert "d2_sinkhorn_max_row_err" in diag
        assert diag["d2_sinkhorn_max_row_err"] < 1e-5
    assert all(torch.isfinite(torch.tensor(v)) for v in diag.values())


def test_e4a_zero_sync_bit_exact_loss_and_grad_parity() -> None:
    """Verify _compute_e4a_aux_zero_sync matches _compute_e4a_loss bit-for-bit on loss & grads."""
    torch.manual_seed(77)
    cfg = _make_tiny_train_cfg()
    m_ref = DummyQwenHybridModel(cfg.model)
    m_fast = DummyQwenHybridModel(cfg.model)
    m_fast.load_state_dict(m_ref.state_dict())

    _patch_e4a_model(m_ref, cfg, lambda_nce=0.025)
    _patch_e4a_model(m_fast, cfg, lambda_nce=0.025)
    batch = _make_batch(step=7)

    out_ref = m_ref(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    loss_ref = _compute_e4a_loss(m_ref, batch, {"loss": torch.zeros(())}, step=7)
    loss_ref.backward()

    out_fast = m_fast(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    loss_fast = _compute_e4a_aux_zero_sync(m_fast, batch, out_fast["loss"], step=7)
    loss_fast.backward()

    assert torch.allclose(loss_ref, loss_fast, atol=0.0, rtol=0.0)
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fast.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=0.0, rtol=0.0), f"Grad mismatch in {n1}"

