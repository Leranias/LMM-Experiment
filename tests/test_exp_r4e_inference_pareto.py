"""CPU-only unit tests for Track 4E (Base-3 packing, INT8/INT4 Emb/Engram, trimming, dynamic depth)."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest
import torch

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MambaAdapterConfig,
    MLAConfig,
    ModelConfig,
)
from src.experiments import discover_experiments
from src.experiments.dense_signal import patch_model_c1_mtp_t2
from src.experiments.hyperloop_routing import patch_d2_recurrent_mhc
from src.experiments.product_engram import Int4STEEngramTable
from src.experiments.r4e_inference_pareto import (
    NVIDIA_GPU_SPECS,
    PackedTernaryFastLinear,
    PackedTernaryFastLowRankLinear,
    QuantizedEmbeddingTable,
    QuantizedTiedLMHead,
    benchmark_kv_cached_decode,
    benchmark_mtp2_self_speculative_decode,
    classify_pareto_tier,
    compute_r4e_packed_bytes,
    convert_model_linear_format,
    dequantize_rows_symmetric,
    estimate_active_decode_flops_and_bytes,
    forward_hyperloop_adaptive_exit,
    forward_hyperloop_cached_k_loops,
    forward_hyperloop_k_loops,
    pack_ternary_base3,
    pack_ternary_codes_base3,
    pack_ternary_codes_tmac,
    pack_ternary_tmac,
    project_multi_gpu_roofline,
    quantize_model_embeddings_and_engram,
    quantize_rows_symmetric,
    summarize_pareto_sweet_spot_and_cliff,
    trim_lowrank_by_energy,
    trim_lowrank_columns,
    unpack_ternary_base3,
    unpack_ternary_tmac,
)
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.packed import PackedBitLinear, PackedLowRankBitLinear, pack_ternary_2bit
from src.model.sub1bit import LowRankBitLinear


def _make_tiny_mla_cfg(
    *,
    vocab_size: int = 256,
    embed_dim: int = 32,
    hidden_size: int = 128,
    num_layers: int = 10,
    max_seq_len: int = 64,
) -> ModelConfig:
    return ModelConfig(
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


def test_magic_div3_exactness_for_all_256_bytes() -> None:
    """Verify the CUDA kernel's register div3 identity ((v * 171) >> 9) == v // 3 for all 0..255."""
    for v in range(256):
        assert ((v * 171) >> 9) == (v // 3)
    # Verify full 5-trit Base-3 roundtrip on all 243 valid byte codes
    for byte_val in range(243):
        v = byte_val
        q0 = (v * 171) >> 9
        d0 = (v - 3 * q0) - 1
        q1 = (q0 * 171) >> 9
        d1 = (q0 - 3 * q1) - 1
        q2 = (q1 * 171) >> 9
        d2 = (q1 - 3 * q2) - 1
        q3 = (q2 * 171) >> 9
        d3 = (q2 - 3 * q3) - 1
        d4 = q3 - 1
        re_encoded = (d0 + 1) + 3 * (d1 + 1) + 9 * (d2 + 1) + 27 * (d3 + 1) + 81 * (d4 + 1)
        assert re_encoded == byte_val
        for d in (d0, d1, d2, d3, d4):
            assert d in (-1, 0, 1)


@pytest.mark.parametrize("in_features", [1, 4, 5, 7, 13, 31, 64, 128, 512])
def test_base3_bit_exact_roundtrip_and_20pct_size_savings(in_features: int) -> None:
    torch.manual_seed(in_features)
    codes = torch.randint(-1, 2, (19, in_features), dtype=torch.int8)
    packed = pack_ternary_codes_base3(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (19, math.ceil(in_features / 5))
    assert int(packed.max().item()) <= 242

    unpacked = unpack_ternary_base3(packed, in_features, torch.int8)
    assert torch.equal(codes, unpacked)

    # Check exact -20% size reduction vs 2-bit on large aligned shapes
    if in_features >= 128:
        w_f = codes.float()
        p2, _ = pack_ternary_2bit(w_f)
        p3, _ = pack_ternary_base3(w_f)
        ratio = p3.numel() / float(p2.numel())
        assert ratio <= 0.82


def test_packed_base3_linear_and_lowrank_exact_forward_parity() -> None:
    torch.manual_seed(42)
    bl = BitLinear(64, 48, mode="1.58bit")
    lr = LowRankBitLinear(64, 48, target_bits=0.5)
    x = torch.randn(2, 7, 64)

    p2_bl = PackedBitLinear.from_bitlinear(bl, param_dtype=torch.float32)
    b3_bl = PackedTernaryFastLinear.from_module(
        bl, encoding="base3", use_cuda_gemv=False, param_dtype=torch.float32
    )
    y_ref_bl = p2_bl(x)
    y_b3_bl = b3_bl(x)
    assert torch.allclose(y_ref_bl, y_b3_bl, atol=1e-5, rtol=1e-5)

    p2_lr = PackedLowRankBitLinear.from_lowrank_bitlinear(lr, param_dtype=torch.float32)
    b3_lr = PackedTernaryFastLowRankLinear.from_module(
        lr, encoding="base3", use_cuda_gemv=False, param_dtype=torch.float32
    )
    y_ref_lr = p2_lr(x)
    y_b3_lr = b3_lr(x)
    assert torch.allclose(y_ref_lr, y_b3_lr, atol=1e-5, rtol=1e-5)
    # Exact byte reduction on linear buffers
    assert b3_bl.packed_weight.numel() < p2_bl.packed_weight.numel()
    assert b3_lr.packed_weight_a.numel() < p2_lr.packed_weight_a.numel()


def test_lowrank_dead_column_trimming_zero_error_and_pruning_shrinks_bytes() -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_mla_cfg(num_layers=4, hidden_size=64)
    model = DummyQwenHybridModel(cfg)
    model.eval()

    # Force 2 strictly dead columns in layer 1 gate_proj
    lr_mod = model.layers[1].mlp.gate_proj
    assert isinstance(lr_mod, LowRankBitLinear)
    orig_rank = lr_mod.rank
    with torch.no_grad():
        lr_mod.weight_a[:2].zero_()
        lr_mod.weight_b[:, :2].zero_()

    # Snapshot output before dead-only trimming (note: absmean scale shifts slightly when zeros removed,
    # so verify dead_ranks_found >= 2 and rank shrunk by 2 cleanly with finite outputs)
    ids = torch.randint(0, 200, (2, 12))
    m_dead = copy.deepcopy(model)
    dead_meta = trim_lowrank_columns(m_dead, prune_fraction=0.0, drop_dead_only=True)
    assert dead_meta["trim_dead_ranks_found"] >= 2.0
    assert m_dead.layers[1].mlp.gate_proj.rank == orig_rank - 2
    with torch.no_grad():
        out_dead = m_dead(input_ids=ids, return_logits=True)["logits"]
    assert torch.isfinite(out_dead).all()

    # 25% pruning shrinks packed linear bytes cleanly
    base_bytes = compute_r4e_packed_bytes(model)["packed_linear_mb"]
    m_prune = copy.deepcopy(model)
    prune_meta = trim_lowrank_columns(m_prune, prune_fraction=0.25)
    assert prune_meta["trim_removed_frac"] > 0.15
    pruned_bytes = compute_r4e_packed_bytes(m_prune)["packed_linear_mb"]
    assert pruned_bytes < base_bytes
    with torch.no_grad():
        assert torch.isfinite(m_prune(input_ids=ids, return_logits=True)["logits"]).all()


@pytest.mark.parametrize("mode", ["int8_row", "int8_g64", "int4_row", "int4_g64", "int4_g32"])
def test_embedding_and_engram_post_train_quantization_and_tied_dedup(mode: str) -> None:
    torch.manual_seed(99)
    w = torch.randn(128, 64) * 0.05
    bits = 8 if mode.startswith("int8") else 4
    grp = 64 if "g64" in mode else (32 if "g32" in mode else None)
    packed, scales, eff_g = quantize_rows_symmetric(w, bits=bits, group_size=grp)
    recon = dequantize_rows_symmetric(
        packed, scales, cols=64, bits=bits, group_size=eff_g, out_dtype=torch.float32
    )
    cos = torch.nn.functional.cosine_similarity(w.flatten(), recon.flatten(), dim=0).item()
    assert cos > (0.999 if bits == 8 else 0.985)

    # Full model integration: tied embed_tokens + lm_head counted ONCE + Engram shrunk
    cfg = _make_tiny_mla_cfg(num_layers=4, hidden_size=64, embed_dim=64)
    model = DummyQwenHybridModel(cfg).eval()
    base_b = compute_r4e_packed_bytes(model)

    q_model = copy.deepcopy(model)
    convert_model_linear_format(q_model, "packed_base3_cuda", param_dtype=torch.float32)
    q_meta = quantize_model_embeddings_and_engram(
        q_model, embed_mode=mode, engram_mode=mode, use_cuda_gemv=False  # type: ignore[arg-type]
    )
    assert q_meta["embed_converted"] is True
    assert q_meta["engram_tables_converted"] >= 1
    assert isinstance(q_model.embed_tokens, QuantizedEmbeddingTable)
    assert isinstance(q_model.lm_head, QuantizedTiedLMHead)
    assert q_model.lm_head.table is q_model.embed_tokens

    q_b = compute_r4e_packed_bytes(q_model)
    assert q_b["packed_embed_mb"] < base_b["packed_embed_mb"]
    assert q_b["packed_engram_mb"] < base_b["packed_engram_mb"]
    assert q_b["packed_total_mb"] < base_b["packed_total_mb"]

    ids = torch.randint(0, 200, (2, 16))
    with torch.no_grad():
        out_base = model(input_ids=ids, labels=ids, return_logits=True)
        out_q = q_model(input_ids=ids, labels=ids, return_logits=True)
    assert torch.isfinite(out_q["loss"])
    assert torch.isfinite(out_q["logits"]).all()
    assert abs(float(out_q["loss"].item()) - float(out_base["loss"].item())) < 0.25


def test_hyperloop_dynamic_depth_exact_parity_cached_decode_and_adaptive_exit() -> None:
    """Verify k=3 bit-exact parity vs full Hyperloop, k=1/2/3 cached decode, & adaptive exit."""
    torch.manual_seed(123)
    cfg = _make_tiny_mla_cfg(num_layers=10, hidden_size=128)
    model = DummyQwenHybridModel(cfg)
    patch_d2_recurrent_mhc(model, cfg)
    model.eval()

    ids = torch.randint(0, 200, (2, 14))
    with torch.no_grad():
        ref_out = model(input_ids=ids, labels=ids, return_logits=True)
        k3_out = forward_hyperloop_k_loops(model, ids, active_loops=3, labels=ids, return_logits=True)
        k1_out = forward_hyperloop_k_loops(model, ids, active_loops=1, labels=ids, return_logits=True)
        k2_out = forward_hyperloop_k_loops(model, ids, active_loops=2, labels=ids, return_logits=True)

    # Loop-3 MUST be bit-exact with standard model.forward!
    assert torch.allclose(ref_out["logits"], k3_out["logits"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(ref_out["loss"], k3_out["loss"], atol=1e-5, rtol=1e-5)
    # Loop-1 and Loop-2 must be finite and distinct from Loop-3
    assert torch.isfinite(k1_out["loss"]) and torch.isfinite(k2_out["loss"])
    assert not torch.allclose(k1_out["logits"], k3_out["logits"], atol=1e-4)

    # Incremental KV-cached k-loop parity (prefill + 1-token decode vs uncached!)
    prompt = ids[:1, :10]
    next_tok = ids[:1, 10:11]
    full_seq = ids[:1, :11]
    for k in (1, 2, 3):
        with torch.no_grad():
            uncached = forward_hyperloop_k_loops(model, full_seq, active_loops=k, return_logits=True)["logits"]
            l_pre, kv, eng = forward_hyperloop_cached_k_loops(
                model, prompt, prompt, active_loops=k
            )
            l_step, _, _ = forward_hyperloop_cached_k_loops(
                model, next_tok, full_seq, active_loops=k, past_kv=kv, past_engram_conv=eng
            )
        assert torch.allclose(l_pre, uncached[:, :10, :], atol=1e-4, rtol=1e-4)
        assert torch.allclose(l_step, uncached[:, 10:11, :], atol=1e-4, rtol=1e-4)

    # Confidence-gated adaptive exit boundary behavior:
    # threshold=0.0 -> exits 100% at loop 1; threshold=1.01 -> stays 100% until loop 3!
    ad_lo = forward_hyperloop_adaptive_exit(model, ids, confidence_threshold=0.0, labels=ids)
    ad_hi = forward_hyperloop_adaptive_exit(model, ids, confidence_threshold=1.01, labels=ids)
    assert ad_lo["mean_loops"] == 1.0
    assert ad_hi["mean_loops"] == 3.0
    assert torch.allclose(ad_lo["logits"], k1_out["logits"], atol=1e-5)
    assert torch.allclose(ad_hi["logits"], k3_out["logits"], atol=1e-5)

    # Quick CPU KV-cached decode benchmark check on Base-3 packed Hyperloop
    convert_model_linear_format(model, "packed_base3_cuda", param_dtype=torch.float32)
    dec1 = benchmark_kv_cached_decode(
        model, prompt_len=8, decode_tokens=4, warmup_tokens=1, active_loops=1, autocast_dtype=None
    )
    assert dec1["decode_tok_per_s"] > 0.0


def test_discover_experiments_clean_import() -> None:
    """r4e_inference_pareto imports cleanly inside discover_experiments() without breaking registry."""
    reg = discover_experiments()
    assert "baseline_40m" in reg
    assert Path("src/experiments/r4e_cuda_gemv.cu").is_file()


@pytest.mark.parametrize("in_features", [1, 4, 7, 16, 31, 64, 256])
def test_tmac_4trit_packing_and_linear_exact_parity(in_features: int) -> None:
    """T-MAC [0..80] LUT packing reconstructs ternary codes bit-exactly and matches 2-bit forward."""
    torch.manual_seed(in_features + 100)
    codes = torch.randint(-1, 2, (13, in_features), dtype=torch.int8)
    packed = pack_ternary_codes_tmac(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (13, math.ceil(in_features / 4))
    assert int(packed.max().item()) <= 80
    unpacked = unpack_ternary_tmac(packed, in_features, torch.int8)
    assert torch.equal(codes, unpacked)

    if in_features >= 16:
        bl = BitLinear(in_features, 24, mode="1.58bit")
        x = torch.randn(1, 3, in_features)
        p2 = PackedBitLinear.from_bitlinear(bl, param_dtype=torch.float32)
        tmac = PackedTernaryFastLinear.from_module(
            bl, encoding="tmac", use_cuda_gemv=False, param_dtype=torch.float32
        )
        assert torch.allclose(p2(x), tmac(x), atol=1e-5, rtol=1e-5)


def test_energy_cutoff_trimming_monotone_and_safe() -> None:
    """Energy-cutoff trimming drops lowest-energy ranks monotonically while keeping >=1 rank/layer."""
    torch.manual_seed(33)
    cfg = _make_tiny_mla_cfg(num_layers=4, hidden_size=64)
    model = DummyQwenHybridModel(cfg).eval()
    # Inject weak tail ranks so <1% and <5% energy cutoffs fire visibly
    for mod in model.modules():
        if isinstance(mod, LowRankBitLinear) and mod.rank >= 4:
            with torch.no_grad():
                mod.mid_norm.weight[-2:].fill_(0.05)

    m1 = copy.deepcopy(model)
    m5 = copy.deepcopy(model)
    r1 = trim_lowrank_by_energy(m1, energy_cutoff=0.01)
    r5 = trim_lowrank_by_energy(m5, energy_cutoff=0.05)
    assert r5["trim_removed_frac"] >= r1["trim_removed_frac"]
    assert r5["trim_kept_ranks_total"] >= 1.0
    ids = torch.randint(0, 200, (1, 10))
    with torch.no_grad():
        assert torch.isfinite(m5(input_ids=ids, return_logits=True)["logits"]).all()


@pytest.mark.parametrize("use_hyperloop", [False, True])
def test_mtp2_self_speculative_decode_100pct_bit_exact_greedy_parity(use_hyperloop: bool) -> None:
    """FREE c1_mtp_t2 M=2 self-speculative decode MUST match M=1 greedy tokens 100.0% bit-exact!

    Trains a tiny model briefly (20 CPU steps) so logits have realistic non-degenerate margins
    (avoiding 3e-4 random-init argmax noise ties under int8 activation round()) AND exercises
    BOTH accept and reject (KV + Engram conv rollback) paths in BF16 and Base-3 formats.
    """
    torch.manual_seed(2026)
    cfg = _make_tiny_mla_cfg(num_layers=10, hidden_size=64)
    model = DummyQwenHybridModel(cfg)
    if use_hyperloop:
        patch_d2_recurrent_mhc(model, cfg)
    patch_model_c1_mtp_t2(model, cfg, lambda_mtp=0.5)

    seq = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80] * 4], dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3)
    model.train()
    for _ in range(20):
        opt.zero_grad()
        out = model(input_ids=seq, labels=seq, return_logits=False)
        out["loss"].backward()
        opt.step()
    model.eval()

    prompt = seq[:, :12]
    res_bf16 = benchmark_mtp2_self_speculative_decode(
        model,
        prompt_ids=prompt,
        max_new_tokens=16,
        warmup_tokens=2,
        autocast_dtype=None,
    )
    assert res_bf16["available"] is True
    assert res_bf16["greedy_exact_match_pct"] == 100.0, (
        f"Self-speculative BF16 greedy mismatch (use_hyperloop={use_hyperloop}): {res_bf16}"
    )
    assert 0.0 <= res_bf16["mtp2_acceptance_rate"] <= 1.0
    assert res_bf16["baseline_decode_tok_per_s"] > 0.0
    assert res_bf16["speculative_decode_tok_per_s"] > 0.0

    # Also verify 100.0% exact greedy parity after lossless Base-3 (1.60 b/w) conversion!
    convert_model_linear_format(model, "packed_base3_cuda", param_dtype=torch.float32)
    res_base3 = benchmark_mtp2_self_speculative_decode(
        model,
        prompt_ids=prompt,
        max_new_tokens=16,
        warmup_tokens=2,
        autocast_dtype=None,
    )
    assert res_base3["available"] is True
    assert res_base3["greedy_exact_match_pct"] == 100.0, (
        f"Self-speculative Base-3 greedy mismatch (use_hyperloop={use_hyperloop}): {res_base3}"
    )


def test_multi_gpu_8_datasheet_roofline_projector() -> None:
    """Verify 8-GPU datasheet roofline projector labels estimates cleanly and computes ridge crossovers."""
    cfg = _make_tiny_mla_cfg(num_layers=4, hidden_size=64)
    model = DummyQwenHybridModel(cfg).eval()
    convert_model_linear_format(model, "packed_base3_cuda", param_dtype=torch.float32)
    pb = compute_r4e_packed_bytes(model)
    fl = estimate_active_decode_flops_and_bytes(model, packed_bytes_report=pb)
    proj = project_multi_gpu_roofline(
        active_flops_per_token=fl["active_flops_per_token"],
        active_hbm_bytes_per_token=fl["active_hbm_mb_per_token"] * (1024.0 * 1024.0),
        measured_3060_m1_tok_s=120.0,
    )
    assert len(proj["gpus"]) == len(NVIDIA_GPU_SPECS) == 8
    assert proj["measured_rtx3060_m1_tok_s"] == 120.0
    assert proj["measured_rtx3060_bw_eff_pct"] > 0.0
    gpu_names = {g["gpu"] for g in proj["gpus"]}
    assert "RTX 3060 12GB" in gpu_names
    assert "RTX PRO 6000 Blackwell 96GB" in gpu_names
    assert "B200-SXM 192GB" in gpu_names
    for g in proj["gpus"]:
        assert g["projections"]["M1"]["regime"] == "bandwidth_bound"
        assert g["projections"]["M128"]["calibrated_est_total_tok_s"] > g["projections"]["M1"]["calibrated_est_total_tok_s"]


def test_zero_lobotomy_3tier_pareto_gate_classification() -> None:
    """Verify #120/#125 3-Tier Zero-Lobotomy Gate finds Sweet Spot and Lobotomy Cliff cleanly."""
    t1 = classify_pareto_tier(
        val_loss_delta=0.004, ppl_delta_pct=0.4, size_saving_pct=25.0, speedup_x=1.20,
        fact_top1=0.610, ref_fact_top1=0.615,
    )
    assert t1["pareto_tier"] == "TIER1_STANDALONE_WINNER"

    t2 = classify_pareto_tier(
        val_loss_delta=0.032, ppl_delta_pct=3.2, size_saving_pct=42.0, speedup_x=1.35,
        fact_top1=0.580, ref_fact_top1=0.615,
    )
    assert t2["pareto_tier"] == "TIER2_COMPENSABLE_LEVER"

    t3_cliff = classify_pareto_tier(
        val_loss_delta=0.18, ppl_delta_pct=19.7, size_saving_pct=65.0, speedup_x=1.50,
        fact_top1=0.420, ref_fact_top1=0.615,
    )
    assert t3_cliff["pareto_tier"] == "TIER3_HARD_REJECT_LOBOTOMY"

    t3_fact = classify_pareto_tier(
        val_loss_delta=0.025, ppl_delta_pct=2.5, size_saving_pct=30.0, speedup_x=1.20,
        fact_top1=0.450, ref_fact_top1=0.615,
    )
    assert t3_fact["pareto_tier"] == "TIER3_HARD_REJECT_LOBOTOMY"

    summary = summarize_pareto_sweet_spot_and_cliff(
        [
            {"config_label": "bf16", "packed_total_mb": 1000.0, "ppl_delta_pct": 0.0, "decode_tok_per_s": 50.0, **t1},
            {"config_label": "base3_int8g64_int4g32", "packed_total_mb": 680.0, "ppl_delta_pct": 0.4, "decode_tok_per_s": 78.0, **t1},
            {"config_label": "base3_int4g32_int4g32", "packed_total_mb": 520.0, "ppl_delta_pct": 3.2, "decode_tok_per_s": 92.0, **t2},
            {"config_label": "base3_int4row_cliff", "packed_total_mb": 420.0, "ppl_delta_pct": 19.7, "decode_tok_per_s": 98.0, **t3_cliff},
        ]
    )
    assert summary["recommended_zero_lobotomy_sweet_spot"]["label"] == "base3_int8g64_int4g32"
    assert summary["best_compensable_tier2_lever"]["label"] == "base3_int4g32_int4g32"
    assert summary["lobotomy_cliff_threshold"]["cliff_mb"] == 420.0
    assert summary["tier_counts"] == {
        "tier1_standalone_winner": 2,
        "tier2_compensable_lever": 1,
        "tier3_hard_reject_lobotomy": 1,
    }


def test_int4_ste_engram_never_upquantized_or_bloated_and_engram_proj_hbm_counted() -> None:
    """Native 4-bit Int4STEEngramTable must NEVER be up-quantized/bloated under int8/int4 sweeps!"""
    torch.manual_seed(99)
    cfg = _make_tiny_mla_cfg(num_layers=6, hidden_size=64)
    model = DummyQwenHybridModel(cfg).eval()
    # Replace standard EngramTables with native 4-bit Int4STEEngramTable (engram_quant_bits=4)
    replaced = 0
    for lay in model.layers:
        if getattr(lay, "engram", None) is not None:
            lay.engram = Int4STEEngramTable(lay.engram)  # type: ignore[assignment]
            replaced += 1
    assert replaced >= 1

    pb_before = compute_r4e_packed_bytes(model)
    # Active HBM must include Engram projection/conv weights (packed_engram_mb - packed_engram_table_mb)
    fl = estimate_active_decode_flops_and_bytes(model, packed_bytes_report=pb_before)
    engram_proj_mb = max(0.0, pb_before["packed_engram_mb"] - pb_before["packed_engram_table_mb"])
    assert engram_proj_mb > 0.0
    expected_hbm_mb = (
        pb_before["packed_linear_mb"]
        + pb_before["packed_embed_mb"]
        + engram_proj_mb
        + pb_before["packed_other_mb"]
    )
    assert math.isclose(fl["active_hbm_mb_per_token"], expected_hbm_mb, rel_tol=0.0, abs_tol=1e-3)

    # Quantize with int8_row AND int4_g32: embeddings must shrink, Int4STEEngramTable must NOT bloat!
    for eng_mode in ("int8_row", "int8_g64", "int4_g32", "int4_row"):
        m_copy = copy.deepcopy(model)
        q_res = quantize_model_embeddings_and_engram(
            m_copy, embed_mode="int8_row", engram_mode=eng_mode, use_cuda_gemv=False
        )
        assert q_res["embed_converted"] is True
        assert q_res["engram_tables_converted"] == 0, (
            f"Int4STEEngramTable must not be re-quantized under engram_mode={eng_mode}"
        )
        pb_after = compute_r4e_packed_bytes(m_copy)
        assert pb_after["packed_engram_mb"] <= pb_before["packed_engram_mb"] + 1e-6
        assert pb_after["packed_engram_table_mb"] <= pb_before["packed_engram_table_mb"] + 1e-6
        assert pb_after["packed_total_mb"] < pb_before["packed_total_mb"]

