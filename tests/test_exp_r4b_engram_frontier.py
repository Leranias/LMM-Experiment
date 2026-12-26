"""CPU-only unit tests for Track 4B frontier Engram experiments (`src/experiments/r4b_engram_frontier.py`)."""

from __future__ import annotations

import math
from pathlib import Path

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MLAConfig,
    MambaAdapterConfig,
    ModelConfig,
    PrecisionConfig,
    TrainLoopConfig,
    load_train_config,
)
from src.experiments import compute_packed_inference_bytes
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.product_engram import compute_baseline_engram_bytes, int4_per_row_ste
from src.experiments.r4b_engram_frontier import (
    EXPERIMENTS,
    HadamardInt4STEEngram,
    PKMJEPAQueryAligner,
    TwoStageInt4PKMEngram,
    collect_r4b_diagnostics,
    compute_pkm_jepa_aux_loss,
    get_experiments,
    patch_r4b_twostage_pkm_jepa_muon,
    spherical_kmeans_cone_seed,
    strip_r4b_training_only_modules,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.model.engram import EngramTable

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_model_cfg(
    *,
    vocab_size: int = 512,
    hidden_size: int = 64,
    num_layers: int = 4,
    table_size: int = 128,
    num_heads: int = 4,
    head_dim: int = 16,
) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        embed_dim=32,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=128,
        max_seq_len=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        backend="mla",
        mla=MLAConfig(
            num_heads=4,
            kv_lora_rank=16,
            q_lora_rank=32,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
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
            table_size=table_size,
            ngram_orders=(2, 3),
            num_heads=num_heads,
            head_dim=head_dim,
            conv_kernel_size=4,
        ),
        mamba_adapter=MambaAdapterConfig(
            enabled=False,
            backend="pytorch_ssm",
            num_layers=1,
            d_state=16,
            d_conv=4,
            expand=2,
            num_memory_tokens=1,
        ),
    )


def _make_tiny_train_cfg(model_cfg: ModelConfig) -> SimpleNamespace:
    return SimpleNamespace(
        seed=42,
        model=model_cfg,
        precision=PrecisionConfig(
            master_dtype="bf16",
            autocast_dtype="bf16",
            use_autocast=True,
            stochastic_rounding=True,
            optimizer_state_dtype="int8",
            optimizer_state_block_size=256,
            optimizer_state_stochastic_rounding=True,
        ),
        training=TrainLoopConfig(
            device="cpu",
            optimizer="adamw_fused",
            learning_rate=8e-4,
            min_learning_rate=3e-5,
            weight_decay=0.05,
            betas=(0.9, 0.95),
            grad_clip_norm=1.0,
            max_steps=20,
            batch_size=2,
            grad_accum_steps=1,
            warmup_steps=2,
            lr_schedule="cosine",
        ),
    )


def test_registry_and_spec_contract() -> None:
    exps = get_experiments()
    expected = {"r4b_hadamard_int4_muon", "r4b_twostage_pkm_jepa_muon"}
    assert set(exps.keys()) == expected
    assert set(EXPERIMENTS.keys()) == expected

    for name, spec in exps.items():
        assert spec.name == name
        assert spec.track == "track_4b_engram"
        assert isinstance(spec.description, str) and len(spec.description) > 20
        assert callable(spec.patch_model)
        assert callable(spec.build_optimizer)
        assert callable(spec.collect_diagnostics)
        assert callable(spec.after_step)
        assert spec.needs_logits is False

    assert exps["r4b_hadamard_int4_muon"].compute_loss is None
    assert exps["r4b_hadamard_int4_muon"].transform_batch is None
    assert callable(exps["r4b_twostage_pkm_jepa_muon"].compute_loss)
    assert callable(exps["r4b_twostage_pkm_jepa_muon"].transform_batch)


def test_exact_40m_iso_byte_budget_and_muon_partition() -> None:
    """Audit full 40M config via harness `compute_packed_inference_bytes` & Muon param partition."""
    cfg = load_train_config(REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    base_model = DummyQwenHybridModel(cfg.model)
    base_packed = compute_packed_inference_bytes(base_model)
    assert base_packed["packed_total_mb"] == 51.2634
    assert base_packed["packed_engram_bytes"] == 10_514_432.0
    assert base_packed["packed_engram_table_bytes"] == 8_388_608.0

    # 1) r4b_hadamard_int4_muon
    m_had = DummyQwenHybridModel(cfg.model)
    meta_had = get_experiments()["r4b_hadamard_int4_muon"].patch_model(m_had, cfg)
    assert meta_had is not None and meta_had["iso_byte_ok"] is True
    packed_had = compute_packed_inference_bytes(m_had)
    assert packed_had["packed_engram_bytes"] == 10_514_112.0  # exact -320 B vs baseline
    assert packed_had["packed_engram_bytes"] <= base_packed["packed_engram_bytes"]
    assert packed_had["packed_total_bytes"] <= base_packed["packed_total_bytes"]
    assert packed_had["training_only_bytes"] == 0.0

    eng_had = m_had.layers[2].engram
    assert isinstance(eng_had, HadamardInt4STEEngram)
    assert (eng_had.table_size_u, eng_had.table_size_v) == (7281, 7282)
    assert math.gcd(eng_had.table_size_u, eng_had.table_size_v) == 1
    assert eng_had.virtual_slot_count() == 8 * 7281 * 7282  # 424,161,936 virtual slots/layer!

    muon_p_had, adamw_p_had, _ = partition_muon_parameters(m_had)
    assert len(muon_p_had) == 176  # ONLY 2D BitLinear/LowRankBitLinear; zero Engram leaks!
    muon_ids_had = {id(p) for p in muon_p_had}
    for idx in cfg.model.engram.layer_indices:
        for p in m_had.layers[idx].engram.parameters():
            assert id(p) not in muon_ids_had
    assert len(adamw_p_had) > 0
    del m_had

    # 2) r4b_twostage_pkm_jepa_muon
    m_pkm = DummyQwenHybridModel(cfg.model)
    meta_pkm = get_experiments()["r4b_twostage_pkm_jepa_muon"].patch_model(m_pkm, cfg)
    assert meta_pkm is not None and meta_pkm["iso_byte_ok"] is True
    packed_pkm = compute_packed_inference_bytes(m_pkm)
    assert packed_pkm["packed_engram_bytes"] == 10_514_272.0  # exact -160 B vs baseline
    assert packed_pkm["packed_engram_bytes"] <= base_packed["packed_engram_bytes"]
    assert packed_pkm["packed_total_bytes"] <= base_packed["packed_total_bytes"]
    assert packed_pkm["training_only_bytes"] > 0.0  # training-only JEPA aligner excluded from inf!

    eng_pkm = m_pkm.layers[2].engram
    assert isinstance(eng_pkm, TwoStageInt4PKMEngram)
    assert eng_pkm.codebook_size == 224
    assert eng_pkm.num_latent_slots == 50_176  # exact 50,176 semantic slots/layer!
    assert eng_pkm.table_size == 14_563        # 58,252 physical literal INT4 slots/layer!

    muon_p_pkm, _, _ = partition_muon_parameters(m_pkm)
    assert len(muon_p_pkm) == 176  # zero Engram or PKMJEPAQueryAligner leaks into Muon!
    muon_ids_pkm = {id(p) for p in muon_p_pkm}
    for p in m_pkm._train_only_r4b_jepa_aligner.parameters():  # type: ignore[attr-defined]
        assert id(p) not in muon_ids_pkm
    for idx in cfg.model.engram.layer_indices:
        for p in m_pkm.layers[idx].engram.parameters():
            assert id(p) not in muon_ids_pkm


def test_hadamard_int4_packed_bit_exact_parity_and_hash_decorrelation() -> None:
    """Verify INT4 pack/unpack parity, coprime hash decorrelation, and step-0 std ~0.02."""
    torch.manual_seed(11)
    base = EngramTable(
        hidden_size=64, table_size=64, ngram_orders=(2, 3), num_heads=4, head_dim=16
    ).to(torch.bfloat16)
    mod = HadamardInt4STEEngram(base, seed=42)

    # 1. Exact uint8 + BF16 pack/unpack parity for both U and V
    (pu, su), (pv, sv) = mod.pack_int4_tables()
    assert pu.dtype == torch.uint8 and su.dtype == torch.bfloat16
    assert pv.dtype == torch.uint8 and sv.dtype == torch.bfloat16
    assert (
        pu.numel() + su.numel() * 2 + pv.numel() + sv.numel() * 2
    ) == mod.packed_engram_table_bytes()

    for packed_u8, scale_bf16, master_w in (
        (pu, su, mod.embeddings_u.weight),
        (pv, sv, mod.embeddings_v.weight),
    ):
        lo = (packed_u8 & 0x0F).to(torch.int8) - 8
        hi = ((packed_u8 >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack([lo, hi], dim=-1).flatten(-2)[:, : mod.head_dim]
        deq_packed = (unpacked.float() * scale_bf16.float().unsqueeze(-1)).to(master_w.dtype)
        deq_ste = int4_per_row_ste(master_w, eps=mod.quant_eps)
        assert torch.allclose(deq_ste.float(), deq_packed.float(), atol=1e-6)

    # 2. Hash decorrelation across 256 trailing tokens sharing a fixed prefix
    seq = torch.stack(
        [torch.full((256,), 77, dtype=torch.long), torch.arange(256, dtype=torch.long)], dim=1
    )
    idx = mod.compute_hash_indices(seq)
    assert idx.shape == (256, 2, 8, 2)
    pairs_h0 = set(zip(idx[:, 1, 0, 0].tolist(), idx[:, 1, 0, 1].tolist()))
    assert len(pairs_h0) >= 245

    # 3. Step-0 variance parity (target std ~0.02)
    with torch.no_grad():
        uq = int4_per_row_ste(mod.embeddings_u(idx[..., 0])).float()
        vq = int4_per_row_ste(mod.embeddings_v(idx[..., 1])).float()
        prod_std = (uq * vq * mod.product_scale).std().item()
    assert 0.015 <= prod_std <= 0.026, f"Expected step-0 Hadamard-INT4 std ~0.02, got {prod_std:.5f}"


def test_spherical_kmeans_cone_seeding_wakes_slots_and_handles_small_reservoir() -> None:
    """Verify spherical K-Means rescues anisotropic cone dead-key collapse & handles N < M."""
    torch.manual_seed(123)
    d_k = 16
    m = 32
    # Narrow anisotropic cone (mean direction + 0.15 jitter) mimicking real LLM h_t queries
    cone_axis = F.normalize(torch.randn(1, d_k), dim=-1)
    q1 = F.normalize(cone_axis + 0.25 * torch.randn(512, d_k), dim=-1)
    q2 = F.normalize(-cone_axis + 0.25 * torch.randn(512, d_k), dim=-1)

    # Compare isotropic random codebook vs cone-seeded codebook
    rand_k1 = F.normalize(torch.randn(m, d_k), dim=-1)
    rand_k2 = F.normalize(torch.randn(m, d_k), dim=-1)
    rand_top1 = (q1 @ rand_k1.t()).argmax(-1) * m + (q2 @ rand_k2.t()).argmax(-1)

    c1, cos1 = spherical_kmeans_cone_seed(q1, m, num_iters=5, target_rms=0.02, seed=42)
    c2, cos2 = spherical_kmeans_cone_seed(q2, m, num_iters=5, target_rms=0.02, seed=43)
    assert c1.shape == (m, d_k) and c2.shape == (m, d_k)
    assert torch.isfinite(c1).all() and torch.isfinite(c2).all()
    # Exact target_rms = 0.02 per row
    assert torch.allclose(c1.pow(2).mean(dim=-1).sqrt(), torch.full((m,), 0.02), atol=1e-5)
    rand_cos1 = float((q1 @ rand_k1.t()).max(dim=-1).values.mean().item())
    assert cos1 > 0.78 and cos2 > 0.78
    assert cos1 > rand_cos1 + 0.25

    c1_unit = F.normalize(c1, dim=-1)
    c2_unit = F.normalize(c2, dim=-1)
    seed_top1 = (q1 @ c1_unit.t()).argmax(-1) * m + (q2 @ c2_unit.t()).argmax(-1)
    assert seed_top1.unique().numel() > rand_top1.unique().numel() * 3

    # Edge case: tiny reservoir N < M
    tiny_q = F.normalize(torch.randn(6, d_k), dim=-1)
    c_tiny, cos_tiny = spherical_kmeans_cone_seed(tiny_q, m, num_iters=5, target_rms=0.02, seed=7)
    assert c_tiny.shape == (m, d_k) and torch.isfinite(c_tiny).all()
    assert cos_tiny > 0.95


def test_twostage_pkm_jepa_full_lifecycle_stage1a_1b_seed_stage2() -> None:
    """Exercise Stage 1A -> Stage 1B (JEPA query align) -> Cone-Seed -> Stage 2 -> Eval/Strip."""
    torch.manual_seed(42)
    cfg = _make_tiny_model_cfg()
    train_cfg = _make_tiny_train_cfg(cfg)
    model = DummyQwenHybridModel(cfg)

    # Compact stage schedule for fast CPU test (identical mechanics to 150/335/350/100)
    meta = patch_r4b_twostage_pkm_jepa_muon(
        model,
        train_cfg,
        prealign_start=2,
        cone_seed_start=4,
        stage1_steps=5,
        ramp_steps=3,
    )
    assert meta["iso_byte_ok"] is True
    model = model.to(dtype=torch.bfloat16)

    spec = get_experiments()["r4b_twostage_pkm_jepa_muon"]
    opt = spec.build_optimizer(model, train_cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    pkm_layers = [model.layers[i].engram for i in cfg.engram.layer_indices]
    assert all(isinstance(m, TwoStageInt4PKMEngram) for m in pkm_layers)

    k1_before_seed = pkm_layers[0].latent_k1.detach().clone()

    def _run_step(step: int) -> torch.Tensor:
        ids = torch.randint(0, cfg.vocab_size, (2, 20))
        batch = {
            "input_ids": ids,
            "labels": ids.clone(),
            "context_ids": None,
            "eos_token_id": 0,
            "step": step,
            "unique_tokens_delta": int(ids.numel()),
        }
        assert spec.transform_batch is not None
        batch = spec.transform_batch(batch, step, model)
        opt.zero_grad(set_to_none=True)
        out = model(batch["input_ids"], labels=batch["labels"], return_logits=False)
        assert spec.compute_loss is not None
        loss = spec.compute_loss(model, batch, out, step)
        assert torch.isfinite(loss)
        loss.backward()
        return loss

    # Stage 1A (steps 1..2): PKM bypassed, latent_q_proj untouched, backbone JEPA active
    _run_step(1)
    assert pkm_layers[0]._latent_scale == 0.0
    assert pkm_layers[0].latent_q_proj.weight.grad is None
    assert pkm_layers[0].latent_values.weight.grad is None
    assert pkm_layers[0].ngram_embeddings.weight.grad is not None
    opt.step()
    sched.step()
    spec.after_step(model, {}, {}, 1)

    _run_step(2)
    assert pkm_layers[0].latent_q_proj.weight.grad is None
    opt.step()
    sched.step()
    spec.after_step(model, {}, {}, 2)

    # Stage 1B (steps 3..5): PKM output STILL bypassed, JEPA pre-aligns latent_q_proj!
    for step in (3, 4, 5):
        _run_step(step)
        assert pkm_layers[0]._latent_scale == 0.0
        assert pkm_layers[0].latent_q_proj.weight.grad is not None
        assert pkm_layers[0].latent_q_proj.weight.grad.abs().sum().item() > 0.0
        assert pkm_layers[0].latent_values.weight.grad is None  # untouched until Stage 2!
        assert pkm_layers[0].latent_k1.grad is None
        opt.step()
        sched.step()
        spec.after_step(model, {}, {}, step)

    # Verify Step-5 Cone-Seeding fired and cleared reservoirs!
    for mod in pkm_layers:
        assert mod._codebooks_seeded is True
        assert len(mod._seed_q1_buf) == 0 and len(mod._seed_q2_buf) == 0
        assert mod._cone_seed_k1_cos > 0.0 and mod._cone_seed_k2_cos > 0.0
        assert mod._last_q_flat is None
    assert not torch.allclose(pkm_layers[0].latent_k1.detach().float(), k1_before_seed.float())

    # Stage 2 (steps 6..8): PKM ramps 1/3 -> 2/3 -> 1.0, ALL params receive healthy grads!
    for step in (6, 7, 8):
        _run_step(step)
        assert pkm_layers[0]._latent_scale > 0.0
        for mod in pkm_layers:
            for pname, param in mod.named_parameters():
                assert param.grad is not None, f"Stage 2 step {step} missing grad on {pname}"
                assert torch.isfinite(param.grad).all(), f"Non-finite grad on {pname}"
                assert param.grad.abs().sum().item() > 0.0, f"Zero grad on {pname}"
        opt.step()
        sched.step()
        spec.after_step(model, {}, {}, step)

    assert math.isclose(pkm_layers[0]._latent_scale, 1.0, abs_tol=1e-6)

    # Verify diagnostics completeness & finiteness
    diag = collect_r4b_diagnostics(model)
    for required_key in (
        "packed_engram_mb",
        "pkm_latent_scale_last",
        "pkm_codebooks_seeded_layers",
        "pkm_cone_seed_k1_cos",
        "latent_topk_entropy",
        "latent_batch_slot_utilization",
        "jepa_cos_sim",
        "pkm_jepa_q_cos_sim",
        "lowrank_product_rank_util_mean",
        "opt_step_ms_mean",
    ):
        assert required_key in diag, f"Missing diagnostic key {required_key}"
        assert math.isfinite(diag[required_key]), f"Non-finite {required_key}={diag[required_key]}"
    assert diag["pkm_codebooks_seeded_layers"] == float(len(pkm_layers))
    assert diag["r4b_cone_seeded_step"] == 5.0

    # Verify eval parity before & after stripping training-only JEPA aligner
    model.eval()
    eval_ids = torch.randint(0, cfg.vocab_size, (1, 14))
    with torch.no_grad():
        logits_before = model(eval_ids)["logits"]
    removed = strip_r4b_training_only_modules(model)
    assert "_train_only_r4b_jepa_aligner" in removed
    with torch.no_grad():
        logits_after = model(eval_ids)["logits"]
    assert torch.allclose(logits_before, logits_after, atol=1e-6)


@pytest.mark.parametrize("exp_name", ["r4b_hadamard_int4_muon", "r4b_twostage_pkm_jepa_muon"])
def test_strict_causality_and_cache_parity(exp_name: str) -> None:
    """Verify strict causality and cached decode parity for both Track 4B experiments."""
    torch.manual_seed(77)
    cfg = _make_tiny_model_cfg()
    model = DummyQwenHybridModel(cfg)
    get_experiments()[exp_name].patch_model(model, cfg)

    # For PKM, test Stage 2 (active PKM) as well as Stage 1!
    stages = [0] if exp_name == "r4b_hadamard_int4_muon" else [100, 500]
    ids_a = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133]])
    ids_b = torch.tensor([[11, 22, 33, 44, 55, 66, 401, 402, 403, 404, 405, 406]])
    h_a = torch.randn(1, 12, cfg.hidden_size)
    h_b = h_a.clone()
    h_b[:, 6:, :] = torch.randn(1, 6, cfg.hidden_size)

    for stage_step in stages:
        if exp_name == "r4b_twostage_pkm_jepa_muon":
            for i in cfg.engram.layer_indices:
                model.layers[i].engram.set_stage_schedule(stage_step)  # type: ignore[union-attr]
        model.eval()
        eng = model.layers[1].engram
        assert eng is not None

        with torch.no_grad():
            # 1) Standalone module strict causality
            out_a = eng(h_a, ids_a)
            out_b = eng(h_b, ids_b)
            assert torch.allclose(out_a[:, :6, :], out_b[:, :6, :], atol=1e-6)
            assert not torch.allclose(out_a[:, 6:, :], out_b[:, 6:, :])

            # 2) Full-model strict causality
            log_a = model(ids_a)["logits"]
            log_b = model(ids_b)["logits"]
            assert torch.allclose(log_a[:, :6, :], log_b[:, :6, :], atol=1e-5)
            assert not torch.allclose(log_a[:, 6:, :], log_b[:, 6:, :])

            # 3) Standalone forward_with_cache exact parity (atol=1e-6)
            pref, st = eng.forward_with_cache(h_a[:, :8], ids_a[:, :8], None)
            chunks = [pref]
            for t in range(8, 12):
                o, st = eng.forward_with_cache(h_a[:, t : t + 1], ids_a[:, : t + 1], st)
                chunks.append(o)
            assert torch.allclose(out_a, torch.cat(chunks, dim=1), atol=1e-6)

            # 4) Full-model forward_with_kv_cache parity (allowing BitLinear act-quant tolerance)
            p_log, kv_c, eng_c = model.forward_with_kv_cache(ids_a[:, :8], ids_a[:, :8])
            f_chunks = [p_log]
            for t in range(8, 12):
                s_log, kv_c, eng_c = model.forward_with_kv_cache(
                    ids_a[:, t : t + 1], ids_a[:, : t + 1], kv_caches=kv_c, engram_caches=eng_c
                )
                f_chunks.append(s_log)
            assert torch.allclose(log_a, torch.cat(f_chunks, dim=1), atol=2e-3)


def test_pkm_jepa_eos_document_boundary_isolation() -> None:
    """Changing tokens in packed Doc 2 after EOS must NOT change JEPA gradients on Doc 1."""
    torch.manual_seed(9)
    eos_id = 500
    aligner = PKMJEPAQueryAligner(hidden_size=32, pkm_q_dims=[16], bottleneck_dim=16)

    # Doc 1 = positions 0..5 (EOS at pos 5); Doc 2 = positions 6..11
    ids_a = torch.tensor([[10, 20, 30, 40, 50, eos_id, 60, 70, 80, 90, 100, 110]])
    ids_b = torch.tensor([[10, 20, 30, 40, 50, eos_id, 260, 270, 280, 290, 300, 310]])
    labels_a = ids_a.clone()
    labels_b = ids_b.clone()
    labels_a[:, 6] = -100
    labels_b[:, 6] = -100

    h_base = torch.randn(1, 12, 32)
    q_base = torch.randn(1, 12, 16)
    h_a = h_base.clone().requires_grad_(True)
    q_a = q_base.clone().requires_grad_(True)
    h_b = h_base.clone()
    q_b = q_base.clone()
    h_b[:, 6:, :] = torch.randn(1, 6, 32)
    q_b[:, 6:, :] = torch.randn(1, 6, 16)
    h_b.requires_grad_(True)
    q_b.requires_grad_(True)

    # Compare Doc 1 anchor prediction cosine when only Doc 2 changes (var/cov uses batch stats,
    # so isolate by comparing targets & doc_ids directly via compute_pkm_jepa_aux_loss on Doc 1 slice)
    loss_a, _, _ = compute_pkm_jepa_aux_loss(
        aligner, h_a[:, :6, :], [q_a[:, :6, :]], ids_a[:, :6], labels_a[:, :6], eos_id, step=200
    )
    loss_b, _, _ = compute_pkm_jepa_aux_loss(
        aligner, h_b[:, :6, :], [q_b[:, :6, :]], ids_b[:, :6], labels_b[:, :6], eos_id, step=200
    )
    assert torch.allclose(loss_a, loss_b, atol=1e-6)

    # Full packed window: verify Doc 1 anchors have ZERO target dependence on Doc 2 hidden states
    from src.experiments.token_jepa import build_causal_jepa_targets, compute_document_ids

    doc_ids = compute_document_ids(ids_a, labels_a, eos_token_id=eos_id)
    va_a, tgt_a, _ = build_causal_jepa_targets(h_a, doc_ids, horizon=4)
    va_b, tgt_b, _ = build_causal_jepa_targets(h_b, doc_ids, horizon=4)
    assert torch.equal(va_a, va_b)
    # First 5 valid anchors belong strictly to Doc 1 (positions 0..4) -> targets MUST be bit-identical!
    doc1_valid_cnt = int(va_a[0, :5].sum().item())
    assert doc1_valid_cnt == 5
    assert torch.allclose(tgt_a[:doc1_valid_cnt], tgt_b[:doc1_valid_cnt], atol=1e-6)


def test_hadamard_int4_muon_bf16_training_and_checkpointing() -> None:
    """Verify r4b_hadamard_int4_muon BF16 training, fast NorMuon step, LambdaLR, & ckpt."""
    torch.manual_seed(55)
    cfg = _make_tiny_model_cfg()
    train_cfg = _make_tiny_train_cfg(cfg)
    model = DummyQwenHybridModel(cfg)
    spec = get_experiments()["r4b_hadamard_int4_muon"]
    spec.patch_model(model, train_cfg)
    model = model.to(dtype=torch.bfloat16)
    model.set_gradient_checkpointing(True)

    opt = spec.build_optimizer(model, train_cfg)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)

    ids = torch.randint(0, cfg.vocab_size, (2, 20))
    for step in range(1, 4):
        opt.zero_grad(set_to_none=True)
        out = model(ids, labels=ids, return_logits=False)
        loss = out["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        for idx in cfg.engram.layer_indices:
            eng = model.layers[idx].engram
            assert isinstance(eng, HadamardInt4STEEngram)
            for pname, p in eng.named_parameters():
                assert p.grad is not None and torch.isfinite(p.grad).all()
                assert p.grad.abs().sum().item() > 0.0, f"Zero grad on {pname}"
        opt.step()
        sched.step()
        spec.after_step(model, {}, out, step)

    diag = collect_r4b_diagnostics(model)
    for k in (
        "packed_engram_mb",
        "engram_virtual_slots_per_layer",
        "had_int4_u_rms",
        "had_int4_v_rms",
        "int4_zero_frac",
        "lowrank_product_rank_util_mean",
        "opt_step_ms_mean",
    ):
        assert k in diag and math.isfinite(diag[k])
