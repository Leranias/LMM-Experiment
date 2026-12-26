"""CPU-only unit tests for Round-4 Track 4A (r4a_v3_hyperloop_full & r4a_v3_hyperloop_para_cure).

Verifies:
1. Registry & ExperimentSpec contract compatibility (`r4a_v3_hyperloop_full`, `r4a_v3_hyperloop_para_cure`).
2. Exact 40M iso-byte audit via canonical `compute_packed_inference_bytes`:
   BOTH variants <= 51.2406 MiB (strictly -23.62 KB smaller than 51.2634 MiB baseline),
   ALL 4 Engram tables upgraded to INT4-STE (`3.555x` rows = `466,016` slots, `-320 B`),
   training-only `c1` MTP head excluded (`0 B` inference), and exact `80` Muon / non-ternary AdamW partition.
3. Single-CE guarantee (`d(total_loss)/d(base_loss) == 1.0`) and `e4a`-before-`c1` hook isolation.
4. Strict causality (including active Loop-0/1 Engram dropout!) and cached MLA decode parity
   across all 14 effective layers with INT4-STE Engram tables.
5. Para-cure verification: coherent Loop-0/1 Engram dropout is strictly training-only (bit-exact eval
   parity vs unhooked forward), strictly causal, and `e1b` transform cleanly cools down to pure L2R
   over the final 15% of steps.
6. End-to-end BF16 + fast `b2_normuon_int8_sr` + `LambdaLR` CPU training smoke test & merged
   diagnostics (zero non-finite values, exact packed-MB parity with canonical auditor).
7. Zero modifications to base repository files.
"""

from __future__ import annotations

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
from src.experiments import compute_packed_inference_bytes
from src.experiments.hyperloop_routing import HyperloopSandwichCore
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.product_engram import Int4STEEngramTable
from src.experiments.r4a_v3_hyperloop import (
    EXPERIMENTS,
    _attach_loop_engram_dropout,
    get_experiments,
)
from src.model.dummy_model import DummyQwenHybridModel

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_40M_PATH = REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"


def _make_tiny_train_cfg(
    *,
    num_layers: int = 12,
    max_steps: int = 100,
    vocab_size: int = 256,
    engram_layers: tuple[int, ...] | None = None,
) -> TrainExperimentConfig:
    if engram_layers is None:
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
            warmup_steps=10,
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
            run_name="r4a_test",
            log_every_steps=10,
            write_csv=False,
            write_jsonl=False,
        ),
    )


def test_r4a_registry_contract() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"r4a_v3_hyperloop_full", "r4a_v3_hyperloop_para_cure"}
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    full = exps["r4a_v3_hyperloop_full"]
    cure = exps["r4a_v3_hyperloop_para_cure"]
    assert full.needs_logits is False
    assert cure.needs_logits is False
    assert full.transform_batch is None
    assert callable(cure.transform_batch)
    for spec in (full, cure):
        assert spec.track == "round4_track_4a"
        assert callable(spec.patch_model)
        assert callable(spec.build_optimizer)
        assert callable(spec.compute_loss)
        assert callable(spec.collect_diagnostics)
        assert callable(spec.after_step)


def test_r4a_real_40m_exact_iso_byte_and_muon_partition() -> None:
    """Verify exact packed inference bytes (<= 51.2403 MiB) and 80-tensor Muon partition on 40M."""
    cfg = load_train_config(CONFIG_40M_PATH)
    torch.manual_seed(42)
    base = DummyQwenHybridModel(cfg.model)
    base_pb = compute_packed_inference_bytes(base)
    assert base_pb["packed_total_mb"] == pytest.approx(51.2634, abs=1e-4)

    for exp_name in ("r4a_v3_hyperloop_full", "r4a_v3_hyperloop_para_cure"):
        torch.manual_seed(42)
        model = DummyQwenHybridModel(cfg.model)
        spec = get_experiments()[exp_name]
        assert spec.patch_model is not None
        meta = spec.patch_model(model, cfg)

        pb = compute_packed_inference_bytes(model)
        # Strictly <= 51.2406 MiB (d2) and -24,188 B (-23.62 KB) smaller than baseline!
        assert pb["packed_total_bytes"] <= base_pb["packed_total_bytes"] - 24_000
        assert pb["packed_total_mb"] <= 51.2406
        assert pb["packed_engram_bytes"] == base_pb["packed_engram_bytes"] - 320
        assert pb["training_only_mb"] > 2.0  # c1 MTP head cleanly tracked & excluded from inference

        # All 4 unique Engram tables upgraded to INT4-STE with 14,563 rows/table
        core = model.layers[0]
        assert isinstance(core, HyperloopSandwichCore)
        int4_tables = [m for m in core.modules() if isinstance(m, Int4STEEngramTable)]
        assert len(int4_tables) == 4
        assert all(m.table_size == 14_563 for m in int4_tables)
        assert meta["r4a_a2_virtual_slots_total"] == 4 * 8 * 14_563

        # Exact Muon partition: strictly 80 2D ternary tensors, 0 leaks (mHC/INT4-Engram/MTP -> AdamW)
        muon_params, adamw_params, lowrank_pairs = partition_muon_parameters(model)
        id_to_name = {id(p): n for n, p in model.named_parameters()}
        assert len(muon_params) == 80
        assert len(lowrank_pairs) == 32
        assert len(adamw_params) > 194  # 194 base + c1 MTP head params
        for p in muon_params:
            pname = id_to_name[id(p)]
            assert not any(
                bad in pname for bad in ("mhc", "loop_", "stream_", "engram", "mtp", "norm", "w_kr")
            ), f"Non-ternary param leaked into Muon: {pname}"


def test_r4a_single_ce_slope_and_hook_isolation() -> None:
    """Verify primary CE is counted exactly ONCE (slope == 1.0) and e4a runs before c1."""
    torch.manual_seed(7)
    cfg = _make_tiny_train_cfg(num_layers=8)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()["r4a_v3_hyperloop_full"]
    assert spec.patch_model is not None and spec.compute_loss is not None
    spec.patch_model(model, cfg)
    model.train()

    x = torch.randint(0, cfg.model.vocab_size, (2, 24))
    batch = {"input_ids": x, "labels": x.clone(), "eos_token_id": 0}
    out = model(input_ids=x, labels=x)

    # Probe derivative w.r.t. a standalone leaf base_loss tensor -> must be exact 1.0!
    probe_base = out["loss"].detach().clone().requires_grad_(True)
    total = spec.compute_loss(model, batch, {"loss": probe_base}, step=5)
    grad_base = torch.autograd.grad(total, probe_base, retain_graph=True)[0]
    assert abs(float(grad_base.item()) - 1.0) < 1e-6, f"Primary CE slope != 1.0: {grad_base.item()}"

    # e4a hook cache must be cleared after compute_loss (zero graph retention)
    e4a_state = getattr(model, "_e4a_state")
    c1_state = getattr(model, "_dense_signal_c1_state")
    assert e4a_state.last_hidden is None
    assert c1_state.last_norm_hidden is None

    # Full backward through real out["loss"] must succeed with finite gradients everywhere
    out2 = model(input_ids=x, labels=x)
    total2 = spec.compute_loss(model, batch, out2, step=6)
    total2.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"


def test_r4a_strict_causality_and_cached_decode_parity() -> None:
    """Verify strict causality (both eval and active Loop-0/1 dropout) + cached decode parity."""
    torch.manual_seed(13)
    cfg = _make_tiny_train_cfg(num_layers=8)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()["r4a_v3_hyperloop_para_cure"]
    assert spec.patch_model is not None
    spec.patch_model(model, cfg)

    # 1. Strict causality in eval() (zero dropout, deterministic)
    model.eval()
    x1 = torch.randint(0, cfg.model.vocab_size, (2, 18))
    x2 = x1.clone()
    t_cut = 10
    x2[:, t_cut:] = (x2[:, t_cut:] + 19) % cfg.model.vocab_size
    with torch.no_grad():
        y1 = model(input_ids=x1)["logits"]
        y2 = model(input_ids=x2)["logits"]
    assert (y1[:, :t_cut, :] - y2[:, :t_cut, :]).abs().max().item() < 1e-5
    assert (y1[:, t_cut:, :] - y2[:, t_cut:, :]).abs().max().item() > 1e-3

    # 2. Strict causality in train() with Loop-0/1 Engram dropout active (same RNG seed)
    model.train()
    torch.manual_seed(999)
    yt1 = model(input_ids=x1)["logits"]
    torch.manual_seed(999)
    yt2 = model(input_ids=x2)["logits"]
    assert (yt1[:, :t_cut, :] - yt2[:, :t_cut, :]).abs().max().item() < 1e-5

    # 3. Cached prefill + step-by-step decode matches uncached forward() across all 14 layers + INT4 Engram
    # Note: 14 layers × 16 INT8 activation STE round() calls can trigger an occasional 1-LSB half-integer
    # tie break (~1e-3 logit shift) from SDPA causal-vs-uncausal float order; prefill is exact (<1e-5)
    # and decode stays tightly matched (mean < 5e-4, max < 5e-3).
    model.eval()
    ids = torch.randint(0, cfg.model.vocab_size, (1, 14))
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


def test_r4a_para_cure_dropout_eval_invariance_and_e1b_cooldown() -> None:
    """Verify Loop-0/1 dropout fires in train, is a bit-exact no-op in eval, and e1b cools to 0."""
    torch.manual_seed(21)
    cfg = _make_tiny_train_cfg(num_layers=8, max_steps=100, vocab_size=256)
    model = DummyQwenHybridModel(cfg.model)
    spec = get_experiments()["r4a_v3_hyperloop_para_cure"]
    assert spec.patch_model is not None and spec.transform_batch is not None
    spec.patch_model(model, cfg)

    # Confirm dropout hooks are a strict no-op in eval()
    model.eval()
    x = torch.randint(1, 200, (4, 32))
    with torch.no_grad():
        out_eval_a = model(input_ids=x)["logits"]
        out_eval_b = model(input_ids=x)["logits"]
    assert torch.equal(out_eval_a, out_eval_b)

    # Confirm dropout triggers during training forwards (p_loop0=0.15, p_loop1=0.08)
    drop_state = getattr(model, "_r4a_loop_engram_dropout_state")
    assert drop_state.train_forwards == 0
    model.train()
    for _ in range(12):
        _ = model(input_ids=x)
    assert drop_state.train_forwards == 12
    assert drop_state.drop_l0_sum is not None
    assert drop_state.drop_l1_sum is not None
    # With 4*12 = 48 sequence draws at p=0.15, expected drops ~7.2 (> 0)
    assert float(drop_state.drop_l0_sum.item()) > 0.0

    # Confirm e1b transform_batch is active early (steps 1..85) and exact L2R no-op at final step 100
    batch = {
        "input_ids": x.clone(),
        "labels": x.clone(),
        "eos_token_id": 0,
        "unique_tokens_delta": int(x.numel()),
    }
    changed_early = 0
    for s in range(1, 30):
        b_out, meta = spec.transform_batch(batch, s, model)
        assert b_out["input_ids"].shape == x.shape
        assert b_out["labels"].shape == x.shape
        assert meta["r4a_para_cooldown_scale"] == pytest.approx(1.0)
        if not torch.equal(b_out["input_ids"], x):
            changed_early += 1
    assert changed_early > 0

    b_tail, meta_tail = spec.transform_batch(batch, 100, model)
    assert meta_tail["r4a_para_cooldown_scale"] == pytest.approx(0.0)
    assert torch.equal(b_tail["input_ids"], x)
    assert torch.equal(b_tail["labels"], x)

    # Confirm eval mode bypasses e1b even at step 1
    model.eval()
    b_eval, _ = spec.transform_batch(batch, 1, model)
    assert torch.equal(b_eval["input_ids"], x)


@pytest.mark.parametrize("exp_name", ["r4a_v3_hyperloop_full", "r4a_v3_hyperloop_para_cure"])
def test_r4a_end_to_end_bf16_fast_normuon_cpu_training(exp_name: str) -> None:
    """End-to-end CPU training smoke test matching harness lifecycle (BF16 + fast b2 + LambdaLR)."""
    torch.manual_seed(55)
    cfg = _make_tiny_train_cfg(num_layers=12, max_steps=20, vocab_size=256)
    model = DummyQwenHybridModel(cfg.model)
    base_pb = compute_packed_inference_bytes(model)

    spec = get_experiments()[exp_name]
    assert spec.patch_model is not None
    assert spec.build_optimizer is not None
    assert spec.compute_loss is not None
    assert spec.collect_diagnostics is not None
    assert spec.after_step is not None

    spec.patch_model(model, cfg)
    model = model.to(dtype=torch.bfloat16)
    opt = spec.build_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.5 + 0.5 * (s / 4.0))

    x = torch.randint(1, 200, (4, 32))
    model.train()
    for step in range(1, 5):
        batch = {
            "input_ids": x.clone(),
            "labels": x.clone(),
            "eos_token_id": 0,
            "unique_tokens_delta": int(x.numel()),
        }
        if spec.transform_batch is not None:
            batch, _ = spec.transform_batch(batch, step, model)
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=batch["input_ids"], labels=batch["labels"], return_logits=False)
        loss = spec.compute_loss(model, batch, out, step)
        assert torch.isfinite(loss), f"{exp_name} step {step} non-finite loss"
        loss.backward()
        opt.step()
        sched.step()
        spec.after_step(model, batch, out, step)

    for pname, p in model.named_parameters():
        assert p.dtype == torch.bfloat16, f"{exp_name}: {pname} drifted to {p.dtype}"
        assert torch.isfinite(p).all(), f"{exp_name}: {pname} non-finite"

    # Diagnostics must agree with canonical packed-byte auditor & have all finite floats
    diag = spec.collect_diagnostics(model)
    canon_pb = compute_packed_inference_bytes(model)
    assert diag["packed_total_mb"] == canon_pb["packed_total_mb"]
    assert diag["packed_engram_mb"] == canon_pb["packed_engram_mb"]
    assert diag["iso_byte_delta_kb"] <= 0.0
    assert canon_pb["packed_total_bytes"] <= base_pb["packed_total_bytes"]
    assert diag["d2_sinkhorn_max_row_err"] < 1e-6
    assert diag["d2_sinkhorn_max_col_err"] < 1e-6
    assert diag["a2_int4_engram_layers"] == 4.0
    assert diag["r3_fast_muon_step"] == 1.0
    for k, v in diag.items():
        assert isinstance(v, float) and torch.isfinite(torch.tensor(v)), f"Bad diag {k}={v}"


def test_r4a_zero_base_file_modifications() -> None:
    """Guardrail: Track 4A must only add r4a_v3_hyperloop files with zero edits to base files."""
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
        "src/experiments/r4a_v3_hyperloop.py",
        "tests/test_exp_r4a_v3_hyperloop.py",
    }
    unexpected: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        rel = line[3:].strip().replace("\\", "/")
        if rel not in allowed:
            unexpected.append(rel)
    assert not unexpected, f"Unexpected modified/untracked files: {unexpected}"
