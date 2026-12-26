"""CPU-only unit tests for Spur A iso-byte Product-Engram ablations (`src/experiments/product_engram.py`)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MLAConfig,
    MambaAdapterConfig,
    ModelConfig,
    load_train_config,
)
from src.experiments.product_engram import (
    EXPERIMENTS,
    HadamardProductEngram,
    HybridLatentKeyEngram,
    Int4STEEngramTable,
    collect_engram_diagnostics,
    compute_baseline_engram_bytes,
    compute_module_engram_bytes,
    get_experiments,
    int4_per_row_ste,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.model.engram import EngramTable
from src.training.low_precision_optim import BF16MasterAdamW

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


def test_registry_and_experiment_spec_contract() -> None:
    exps = get_experiments()
    expected = {"a1_engram_hadamard", "a2_engram_int4_ste", "a3_engram_latent_key"}
    assert set(exps.keys()) == expected
    assert set(EXPERIMENTS.keys()) == expected

    for name, spec in exps.items():
        assert spec.name == name
        assert spec.track == "spur_a_engram"
        assert isinstance(spec.description, str) and len(spec.description) > 20
        assert callable(spec.patch_model)
        assert spec.build_optimizer is None
        assert spec.compute_loss is None
        assert callable(spec.collect_diagnostics)


def test_exact_iso_byte_budget_on_40m_proxy_config() -> None:
    """Verify exact packed_engram_bytes <= baseline on the real 40M benchmark YAML geometry."""
    cfg = load_train_config(REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    m = cfg.model
    e = m.engram
    assert e.enabled is True

    # Build a single baseline EngramTable matching the exact 40M config geometry
    base_engram = EngramTable(
        hidden_size=m.hidden_size,
        table_size=e.table_size,
        ngram_orders=e.ngram_orders,
        num_heads=e.num_heads,
        head_dim=e.head_dim,
        conv_kernel_size=e.conv_kernel_size,
        rms_norm_eps=m.rms_norm_eps,
    )
    base_bytes = compute_baseline_engram_bytes(base_engram)
    assert base_bytes["table_bytes"] == 8 * 4096 * 32 * 2  # 2,097,152 bytes (2.0 MiB)
    assert base_bytes["total_bytes"] == 2_628_608

    # A1: Hadamard Product Engram
    a1 = HadamardProductEngram(base_engram, seed=42)
    a1_bytes = a1.packed_engram_bytes_breakdown()
    assert a1.table_size_u + a1.table_size_v == e.table_size
    assert math.gcd(a1.table_size_u, a1.table_size_v) == 1
    assert a1_bytes["table_bytes"] == base_bytes["table_bytes"]
    assert a1_bytes["total_bytes"] == base_bytes["total_bytes"]
    assert a1.packed_engram_bytes() == a1_bytes["total_bytes"]
    assert a1.packed_engram_table_bytes() == a1_bytes["table_bytes"]
    assert a1.virtual_slot_count() == 8 * 2047 * 2049  # 33,554,424 slots/layer (1024x baseline!)

    # A2: INT4-STE High-Slot Engram
    a2 = Int4STEEngramTable(base_engram, seed=42)
    a2_bytes = a2.packed_engram_bytes_breakdown()
    assert a2.engram_quant_bits == 4
    assert a2.row_scale_bytes == 2
    assert a2.table_size == 14_563  # 3.555x more rows than 4096
    assert a2_bytes["table_bytes"] <= base_bytes["table_bytes"]
    assert a2_bytes["total_bytes"] <= base_bytes["total_bytes"]
    assert a2.packed_engram_bytes() == a2_bytes["total_bytes"]
    assert a2.packed_engram_table_bytes() == a2_bytes["table_bytes"]
    assert a2.virtual_slot_count() == 8 * 14_563

    # A3: Hybrid N-Gram + Latent-Key Product Memory
    a3 = HybridLatentKeyEngram(base_engram, rms_norm_eps=m.rms_norm_eps, seed=42)
    a3_bytes = a3.packed_engram_bytes_breakdown()
    assert a3.num_ngram_heads == 2
    assert a3.num_latent_heads == 4
    assert a3.codebook_size == 119
    assert a3.num_latent_slots == 119 * 119
    assert a3_bytes["table_bytes"] <= base_bytes["table_bytes"]
    assert a3_bytes["total_bytes"] <= base_bytes["total_bytes"]
    assert a3.packed_engram_bytes() == a3_bytes["total_bytes"]
    assert a3.packed_engram_table_bytes() == a3_bytes["table_bytes"]


def test_hadamard_hash_decorrelation_and_step0_variance_parity() -> None:
    """Verify avalanched coprime hashing eliminates diagonal lockstep & matches baseline std."""
    torch.manual_seed(0)
    base = EngramTable(
        hidden_size=64, table_size=256, ngram_orders=(2, 3), num_heads=4, head_dim=32
    )
    had = HadamardProductEngram(base, seed=42)

    # Fix prefix token=100 and vary the trailing token across 256 distinct values
    seq = torch.stack(
        [torch.full((256,), 100, dtype=torch.long), torch.arange(256, dtype=torch.long)], dim=1
    )  # (256, 2)
    idx1 = had.compute_hash_indices(seq)
    idx2 = had.compute_hash_indices(seq)
    assert torch.equal(idx1, idx2)
    assert idx1.shape == (256, 2, 8, 2)

    # Check pair diversity at position 1 on head 0 (no diagonal collapse!)
    u_h0 = idx1[:, 1, 0, 0].tolist()
    v_h0 = idx1[:, 1, 0, 1].tolist()
    assert len(set(zip(u_h0, v_h0))) >= 240
    # Verify bounds across all tables
    assert idx1[..., 0].min().item() >= 0
    assert idx1[..., 0].max().item() < had.num_tables * had.table_size_u
    assert idx1[..., 1].min().item() >= 0
    assert idx1[..., 1].max().item() < had.num_tables * had.table_size_v

    # Check step-0 variance parity with baseline std=0.02
    with torch.no_grad():
        u = had.embeddings_u(idx1[..., 0]).float()
        v = had.embeddings_v(idx1[..., 1]).float()
        prod_std = (u * v * had.product_scale).std().item()
    assert 0.015 <= prod_std <= 0.026, f"Expected step-0 Hadamard std ~0.02, got {prod_std:.5f}"


def test_int4_ste_packed_bit_exact_parity_and_bf16_sr_updates() -> None:
    """Verify INT4 STE matches packed uint8+BF16 scale bit-exactly and updates under BF16+SR."""
    torch.manual_seed(11)
    base = EngramTable(
        hidden_size=64, table_size=64, ngram_orders=(2, 3), num_heads=2, head_dim=16
    ).to(torch.bfloat16)
    int4_mod = Int4STEEngramTable(base, seed=7)

    # 1. Verify bit-exact parity between int4_per_row_ste and explicit uint8 packed nibble decode
    w = int4_mod.embeddings.weight
    packed_u8, scale_bf16 = int4_mod.pack_int4_table()
    assert packed_u8.dtype == torch.uint8
    assert scale_bf16.dtype == torch.bfloat16
    assert packed_u8.numel() + scale_bf16.numel() * 2 == int4_mod.packed_table_bytes()

    lo = (packed_u8 & 0x0F).to(torch.int8) - 8
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int8) - 8
    unpacked_q = torch.stack([lo, hi], dim=-1).flatten(-2)[:, : int4_mod.head_dim]
    deq_packed = (unpacked_q.float() * scale_bf16.float().unsqueeze(-1)).to(w.dtype)
    deq_ste = int4_per_row_ste(w, eps=int4_mod.quant_eps)
    assert torch.allclose(deq_ste.float(), deq_packed.float(), atol=1e-6)

    # 2. Verify STE gradient identity + BF16MasterAdamW updates master table cleanly
    w_before = int4_mod.embeddings.weight.detach().clone()
    opt = BF16MasterAdamW(
        int4_mod.parameters(),
        lr=1e-2,
        weight_decay=0.05,
        stochastic_rounding=True,
        state_dtype="int8",
        state_stochastic_rounding=True,
    )
    h = torch.randn(2, 12, 64, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.randint(0, 500, (2, 12))
    out = int4_mod(h, ids)
    loss = out.float().pow(2).mean()
    loss.backward()

    assert int4_mod.embeddings.weight.grad is not None
    assert torch.isfinite(int4_mod.embeddings.weight.grad).all()
    assert int4_mod.embeddings.weight.grad.abs().sum().item() > 0.0
    opt.step()

    delta = (int4_mod.embeddings.weight.detach().float() - w_before.float()).abs().max().item()
    assert delta > 0.0, "BF16MasterAdamW + SR failed to update INT4-STE master weights"


@pytest.mark.parametrize(
    "exp_name",
    ["a1_engram_hadamard", "a2_engram_int4_ste", "a3_engram_latent_key"],
)
def test_strict_causality_module_and_full_model(exp_name: str) -> None:
    """Changing future tokens/hidden states must NEVER affect outputs at earlier positions."""
    torch.manual_seed(123)
    cfg = _make_tiny_model_cfg()
    model = DummyQwenHybridModel(cfg)
    spec = get_experiments()[exp_name]
    info = spec.patch_model(model, cfg)
    assert info["iso_byte_ok"] is True
    model.eval()

    # 1. Standalone Engram module causality (perturbing BOTH input_ids and hidden_states for t >= 5)
    engram_mod = model.layers[1].engram
    assert engram_mod is not None
    ids_a = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88, 99, 111]])
    ids_b = torch.tensor([[11, 22, 33, 44, 55, 401, 402, 403, 404, 405]])
    h_a = torch.randn(1, 10, cfg.hidden_size)
    h_b = h_a.clone()
    h_b[:, 5:, :] = torch.randn(1, 5, cfg.hidden_size)

    with torch.no_grad():
        mod_out_a = engram_mod(h_a, ids_a)
        mod_out_b = engram_mod(h_b, ids_b)
    assert torch.allclose(mod_out_a[:, :5, :], mod_out_b[:, :5, :], atol=1e-6)
    assert not torch.allclose(mod_out_a[:, 5:, :], mod_out_b[:, 5:, :])

    # 2. End-to-end DummyQwenHybridModel causality
    with torch.no_grad():
        logits_a = model(ids_a)["logits"]
        logits_b = model(ids_b)["logits"]
    assert torch.allclose(logits_a[:, :5, :], logits_b[:, :5, :], atol=1e-5)
    assert not torch.allclose(logits_a[:, 5:, :], logits_b[:, 5:, :])


@pytest.mark.parametrize(
    "exp_name",
    ["a1_engram_hadamard", "a2_engram_int4_ste", "a3_engram_latent_key"],
)
def test_forward_with_cache_matches_uncached(exp_name: str) -> None:
    """Cached prefill + incremental decode matches uncached forward 1:1."""
    torch.manual_seed(77)
    cfg = _make_tiny_model_cfg()
    model = DummyQwenHybridModel(cfg)
    get_experiments()[exp_name].patch_model(model, cfg)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    h_mod = torch.randn(1, 12, cfg.hidden_size)
    engram_mod = model.layers[1].engram
    assert engram_mod is not None

    with torch.no_grad():
        # 1. Standalone Engram module cache must match uncached forward bit-accurately
        mod_full = engram_mod(h_mod, ids)
        mod_pref, eng_st = engram_mod.forward_with_cache(h_mod[:, :8], ids[:, :8], None)
        mod_chunks = [mod_pref]
        for t in range(8, 12):
            step_out, eng_st = engram_mod.forward_with_cache(
                h_mod[:, t : t + 1], ids[:, : t + 1], eng_st
            )
            mod_chunks.append(step_out)
        mod_cached = torch.cat(mod_chunks, dim=1)
        assert torch.allclose(mod_full, mod_cached, atol=1e-6)

        # 2. Full DummyQwenHybridModel MLA+BitLinear cache parity (allowing 8-bit act-quant boundary tolerance)
        full_logits = model(ids)["logits"]
        prefill_logits, kv_cache, eng_cache = model.forward_with_kv_cache(
            step_input_ids=ids[:, :8], full_input_ids=ids[:, :8]
        )
        chunks = [prefill_logits]
        for t in range(8, 12):
            step_logits, kv_cache, eng_cache = model.forward_with_kv_cache(
                step_input_ids=ids[:, t : t + 1],
                full_input_ids=ids[:, : t + 1],
                kv_caches=kv_cache,
                engram_caches=eng_cache,
            )
            chunks.append(step_logits)
        cached_logits = torch.cat(chunks, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=2e-3)


@pytest.mark.parametrize(
    "exp_name",
    ["a1_engram_hadamard", "a2_engram_int4_ste", "a3_engram_latent_key"],
)
def test_healthy_gradients_bf16_lifecycle_and_diagnostics(exp_name: str) -> None:
    """Verify harness lifecycle (CPU patch -> BF16 cast -> fwd/bwd -> BF16MasterAdamW + diagnostics)."""
    torch.manual_seed(42)
    cfg = _make_tiny_model_cfg()
    model = DummyQwenHybridModel(cfg)
    baseline_bytes = sum(
        compute_baseline_engram_bytes(layer.engram)["total_bytes"]
        for layer in model.layers
        if layer.engram is not None
    )

    spec = get_experiments()[exp_name]
    patch_meta = spec.patch_model(model, cfg)
    assert patch_meta["patched_engram_bytes"] <= baseline_bytes

    # Exact harness lifecycle: cast patched model to BF16 master weights
    model = model.to(dtype=torch.bfloat16)
    opt = BF16MasterAdamW(
        model.parameters(),
        lr=8e-4,
        weight_decay=0.05,
        stochastic_rounding=True,
        state_dtype="int8",
        state_stochastic_rounding=True,
    )

    ids = torch.randint(0, cfg.vocab_size, (2, 24))
    out = model(ids, labels=ids, return_logits=False)
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()

    # Every single parameter in every patched Engram layer must receive finite, non-zero grads
    for layer_idx in cfg.engram.layer_indices:
        eng = model.layers[layer_idx].engram
        assert eng is not None
        assert compute_module_engram_bytes(eng)["total_bytes"] <= baseline_bytes // 2
        for pname, param in eng.named_parameters():
            assert param.grad is not None, f"[{exp_name}] layer {layer_idx} missing grad on {pname}"
            assert torch.isfinite(param.grad).all(), f"[{exp_name}] non-finite grad on {pname}"
            assert param.grad.abs().sum().item() > 0.0, f"[{exp_name}] zero grad on {pname}"

    opt.step()
    opt.zero_grad()

    # Check diagnostics completeness & finiteness
    assert spec.collect_diagnostics is not None
    diag = spec.collect_diagnostics(model)
    assert diag["packed_engram_bytes"] <= float(baseline_bytes)
    assert diag["packed_engram_mb"] > 0.0
    assert diag["engram_virtual_slots_total"] > 0.0
    assert 0.0 < diag["engram_gate_alpha_mean"] < 1.0
    assert diag["engram_gate_alpha_std"] >= 0.0
    assert diag["engram_table_rms"] > 0.0
    for k, v in diag.items():
        assert math.isfinite(v), f"[{exp_name}] non-finite diagnostic {k}={v}"

    # Verify post-step forward still finite
    out2 = model(ids, labels=ids, return_logits=False)
    assert torch.isfinite(out2["loss"])


@pytest.mark.parametrize(
    "exp_name",
    ["a1_engram_hadamard", "a2_engram_int4_ste", "a3_engram_latent_key"],
)
def test_gradient_checkpointing_compatibility(exp_name: str) -> None:
    """Verify patched Engram layers work cleanly under use_reentrant=False gradient checkpointing."""
    torch.manual_seed(99)
    cfg = _make_tiny_model_cfg()
    model = DummyQwenHybridModel(cfg)
    get_experiments()[exp_name].patch_model(model, cfg)
    model.set_gradient_checkpointing(True)

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(ids, labels=ids, return_logits=False)
    out["loss"].backward()

    for layer_idx in cfg.engram.layer_indices:
        eng = model.layers[layer_idx].engram
        assert eng is not None
        for pname, param in eng.named_parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
            assert param.grad.abs().sum().item() > 0.0, f"Zero grad under ckpt for {pname}"


def test_latent_key_paraphrase_retrieval_without_ngram_overlap() -> None:
    """Verify `a3_engram_latent_key` retrieves facts on unseen paraphrases with 0 N-gram overlap."""
    torch.manual_seed(2026)
    n_entities = 48
    hidden_size = 64

    base_for_a3 = EngramTable(
        hidden_size=hidden_size, table_size=128, ngram_orders=(2, 3), num_heads=4, head_dim=16
    )
    hybrid = HybridLatentKeyEngram(base_for_a3, top_k=8, seed=42)
    literal = EngramTable(
        hidden_size=hidden_size, table_size=128, ngram_orders=(2, 3), num_heads=4, head_dim=16
    )

    # Shared semantic entity hidden vectors; training & paraphrase have DIFFERENT surface token IDs
    z_ent = F.normalize(torch.randn(n_entities, hidden_size), dim=-1) * math.sqrt(hidden_size)
    targets = torch.randn(n_entities, hidden_size) * 0.25

    h_train = (z_ent + torch.randn_like(z_ent) * 0.20).unsqueeze(1)  # (N, 1, D)
    h_para = (z_ent + torch.randn_like(z_ent) * 0.20).unsqueeze(1)   # (N, 1, D)

    # Strictly disjoint surface token IDs (zero 1-gram/2-gram/3-gram overlap!)
    ids_train = torch.arange(10, 10 + n_entities, dtype=torch.long).unsqueeze(1)
    ids_para = torch.arange(1000, 1000 + n_entities, dtype=torch.long).unsqueeze(1)

    opt_h = torch.optim.AdamW(hybrid.parameters(), lr=4e-3, weight_decay=0.01)
    opt_l = torch.optim.AdamW(literal.parameters(), lr=4e-3, weight_decay=0.01)

    for _ in range(180):
        opt_h.zero_grad()
        loss_h = F.mse_loss(hybrid(h_train, ids_train).squeeze(1), targets)
        loss_h.backward()
        opt_h.step()

        opt_l.zero_grad()
        loss_l = F.mse_loss(literal(h_train, ids_train).squeeze(1), targets)
        loss_l.backward()
        opt_l.step()

    hybrid.eval()
    literal.eval()
    with torch.no_grad():
        para_pred_h = hybrid(h_para, ids_para).squeeze(1)
        para_pred_l = literal(h_para, ids_para).squeeze(1)
        cos_h = F.cosine_similarity(para_pred_h, targets, dim=-1).mean().item()
        cos_l = F.cosine_similarity(para_pred_l, targets, dim=-1).mean().item()

    assert cos_h > 0.75, f"Expected strong paraphrase recall for HybridLatentKeyEngram, got cos={cos_h:.4f}"
    assert cos_h > cos_l + 0.35, (
        f"Expected HybridLatentKeyEngram (cos={cos_h:.4f}) to dramatically outperform "
        f"literal EngramTable (cos={cos_l:.4f}) on zero-overlap paraphrases."
    )
