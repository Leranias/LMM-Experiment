"""CPU-only unit tests for Round-4 Track 4D (`src/experiments/r4d_rank_simplify.py`).

Verifies:
- ExperimentSpec registry, full 40M exact iso-byte audit (`<= 51.2634 MiB`), and disjoint
  NorMuon / BF16MasterAdamW parameter partitioning for all 3 Track 4D specs.
- Exact per-batch RoPE parity against native `MultiHeadLatentAttention.forward`.
- `r4d_adaptive_mod_recurrent`: static `(B, T//2)` & `(B, T//4)` training shapes (`9.0` eff.
  layers), zero-sync EMA threshold calibration, strict bit-exact causality in `eval()`,
  `forward_cached` incremental decode parity + Loop-1/2 KV-cache shrinkage, and end-to-end
  CPU training with `fast b2_normuon_int8_sr` (BF16 + SR + int8 states).
- `r4d_no_midnorm_rankdrop` & `r4d_no_midnorm_only`: exact odd-homogeneity scale-folding math,
  group-theoretic 100% uniform cyclic channel exposure across ALL 40M & 1B ranks, TensorCore
  mult-8 `r_keep`, gradient-checkpointing step idempotency, full-rank `eval()`, finite grads on
  `mid_gain_delta`/`weight_a`/`weight_b`, and end-to-end CPU training with `fast b2_normuon_int8_sr`.
- Multi-GPU Datasheet Roofline Calibration across all 8 NVIDIA GPUs for 40M & 1B (#111).
"""

from __future__ import annotations

from dataclasses import replace
import math

import pytest
import torch

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MLAConfig,
    MambaAdapterConfig,
    ModelConfig,
    load_train_config,
)
from src.data.streaming import build_packed_pretrain_labels
from src.experiments import compute_packed_inference_bytes
from src.experiments.muon_qat import partition_muon_parameters
from src.experiments.r4d_rank_simplify import (
    AdaptiveMoDHyperloopCore,
    EXPERIMENTS,
    NVIDIA_ROOFLINE_GPUS,
    SimplifiedLowRankBitLinear,
    _run_mla_with_per_batch_rope,
    compute_aligned_r_keep,
    compute_r4d_roofline_report,
    cyclic_rank_drop_window,
    get_experiments,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.model.sub1bit import LowRankBitLinear, _ste_activations_8bit


def _build_tiny_mla_cfg(vocab_size: int = 128, max_seq_len: int = 64) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        num_layers=12,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=128,
        max_seq_len=max_seq_len,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        embed_dim=32,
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
        ),
        engram=EngramConfig(
            enabled=True,
            layer_indices=(2, 5, 8, 11),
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


def _load_tiny_train_cfg() -> tuple[Any, ModelConfig]:
    base_cfg = load_train_config("configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    tiny_model_cfg = _build_tiny_mla_cfg()
    tiny_train_cfg = replace(
        base_cfg,
        model=tiny_model_cfg,
        training=replace(base_cfg.training, device="cpu", batch_size=2, max_steps=10),
    )
    return tiny_train_cfg, tiny_model_cfg


def test_registry_and_full_40m_iso_byte_and_muon_partition_audit() -> None:
    """Verify exact 40M packed inference bytes <= 51.2634 MiB and clean Muon partition."""
    exps = get_experiments()
    assert set(exps.keys()) == {
        "r4d_adaptive_mod_recurrent",
        "r4d_no_midnorm_rankdrop",
        "r4d_no_midnorm_only",
    }
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    cfg40 = load_train_config("configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    # Real CPU model so every parameter has a distinct data_ptr() for exact byte dedup
    base_model = DummyQwenHybridModel(cfg40.model)
    base_info = compute_packed_inference_bytes(base_model)
    base_bytes = base_info["packed_total_bytes"]
    assert math.isclose(base_info["packed_total_mb"], 51.2634, abs_tol=1e-3)
    del base_model

    # 1. Priority spec: r4d_adaptive_mod_recurrent (meta-friendly check on real CPU tensors)
    m_mod = DummyQwenHybridModel(cfg40.model)
    spec_mod = exps["r4d_adaptive_mod_recurrent"]
    assert spec_mod.needs_logits is False
    meta_mod = spec_mod.patch_model(m_mod, cfg40)
    info_mod = compute_packed_inference_bytes(m_mod)
    assert info_mod["packed_total_bytes"] < base_bytes  # Strictly smaller than 51.2634 MiB!
    assert info_mod["training_only_bytes"] == 0.0
    assert meta_mod["router_extra_bytes"] == 2 * (512 + 1) * 2  # +2,052 B
    assert meta_mod["effective_layers_adaptive"] == 9.0
    muon_p, adamw_p, _ = partition_muon_parameters(m_mod)
    mod_core = m_mod.layers[0]
    assert isinstance(mod_core, AdaptiveMoDHyperloopCore)
    muon_ids = {id(p) for p in muon_p}
    # Routers MUST stay on AdamW, never routed to Muon
    assert id(mod_core.loop1_router.weight) not in muon_ids
    assert id(mod_core.loop2_router.weight) not in muon_ids
    assert len(muon_p) == 80  # 16 prelude/coda BitLinear + 64 core LowRankBitLinear factors
    del m_mod

    # 2. Secondary & Control specs: r4d_no_midnorm_rankdrop & r4d_no_midnorm_only
    for name, expected_drop in (("r4d_no_midnorm_rankdrop", 0.25), ("r4d_no_midnorm_only", 0.0)):
        m_simp = DummyQwenHybridModel(cfg40.model)
        spec = exps[name]
        assert spec.needs_logits is False
        meta = spec.patch_model(m_simp, cfg40)
        info = compute_packed_inference_bytes(m_simp)
        # Removed 5,550 BF16 mid_norm params (-11,100 B), added 80 scalar deltas (+160 B) = -10,940 B!
        assert info["packed_total_bytes"] == base_bytes - 10_940.0
        assert meta["layers_simplified"] == 80
        assert meta["rank_drop_prob"] == expected_drop
        if expected_drop > 0.0:
            assert 22.0 <= meta["lowrank_flop_reduction_pct"] <= 27.0
        else:
            assert meta["lowrank_flop_reduction_pct"] == 0.0
        muon_p, adamw_p, pairs = partition_muon_parameters(m_simp)
        assert len(muon_p) == 176
        assert len(pairs) == 80
        muon_ids = {id(p) for p in muon_p}
        for mod in m_simp.modules():
            if isinstance(mod, SimplifiedLowRankBitLinear):
                assert mod.mid_norm is None
                assert id(mod.mid_gain_delta) not in muon_ids
        del m_simp


def test_per_batch_rope_mla_exact_parity() -> None:
    """Verify `_run_mla_with_per_batch_rope` matches native `MultiHeadLatentAttention.forward`."""
    torch.manual_seed(7)
    cfg = _build_tiny_mla_cfg()
    model = DummyQwenHybridModel(cfg)
    model.eval()
    attn = model.layers[1].attn
    bsz, seq_len = 2, 16
    x = torch.randn(bsz, seq_len, cfg.hidden_size)
    cos, sin = model.rotary(seq_len, dtype=x.dtype)
    pos_idx = torch.arange(seq_len).unsqueeze(0).expand(bsz, -1)
    cos_b = cos[pos_idx].unsqueeze(1)
    sin_b = sin[pos_idx].unsqueeze(1)

    with torch.no_grad():
        ref_out, _ = attn(x, cos, sin, past_kv=None, use_cache=False)
        mod_out = _run_mla_with_per_batch_rope(attn, x, cos_b, sin_b)
    assert torch.allclose(ref_out, mod_out, atol=1e-5, rtol=1e-5)


def test_r4d_adaptive_mod_static_shapes_causality_and_cached_parity() -> None:
    """Verify static training shapes (T, T//2, T//4), strict causal eval, and cached decode parity."""
    torch.manual_seed(11)
    train_cfg, model_cfg = _load_tiny_train_cfg()
    model = DummyQwenHybridModel(model_cfg)
    spec = get_experiments()["r4d_adaptive_mod_recurrent"]
    spec.patch_model(model, train_cfg)
    core = model.layers[0]
    assert isinstance(core, AdaptiveMoDHyperloopCore)

    # 1. Spy on core_blocks[0] input lengths during training to prove exact static shapes!
    seen_seq_lens: list[int] = []

    def _spy_hook(_mod: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        seen_seq_lens.append(int(inputs[0].shape[1]))

    handle = core.core_blocks[0].input_norm.register_forward_pre_hook(_spy_hook)
    model.train()
    x_ids = torch.randint(4, 120, (2, 32), dtype=torch.long)
    lbl = build_packed_pretrain_labels(x_ids, eos_token_id=1, mask_doc_boundaries=True)
    out = model(input_ids=x_ids, labels=lbl, return_logits=False)
    loss = spec.compute_loss(model, {"input_ids": x_ids, "labels": lbl}, out, 1)
    loss.backward()
    handle.remove()

    # Loop 0 = 32 (100%), Loop 1 = 16 (50%), Loop 2 = 8 (25%)
    assert seen_seq_lens == [32, 16, 8]
    assert core._tau_ready_py is True
    assert bool(core._tau_initialized.item()) is True
    # Router weights MUST receive finite non-zero gradients!
    assert core.loop1_router.weight.grad is not None and core.loop1_router.weight.grad.abs().sum() > 0
    assert core.loop2_router.weight.grad is not None and core.loop2_router.weight.grad.abs().sum() > 0

    # 2. Strict causality in eval(): mutating tokens [10..31] MUST NOT change logits [0..9] AT ALL!
    model.eval()
    seq_a = torch.randint(4, 120, (2, 24), dtype=torch.long)
    seq_b = seq_a.clone()
    seq_b[:, 10:] = torch.randint(4, 120, (2, 14), dtype=torch.long)
    with torch.no_grad():
        logits_a = model(input_ids=seq_a, return_logits=True)["logits"]
        logits_b = model(input_ids=seq_b, return_logits=True)["logits"]
    max_causal_diff = float((logits_a[:, :10, :] - logits_b[:, :10, :]).abs().max().item())
    assert max_causal_diff < 1e-5, f"Future token leaked into earlier logits: {max_causal_diff}"

    # 3. Single-sequence prefix vs full-sequence exact parity & cached prefill+decode parity!
    prompt = torch.randint(4, 120, (1, 16), dtype=torch.long)
    with torch.no_grad():
        uncached_full = model(input_ids=prompt, return_logits=True)["logits"]
        # Prefill 10 tokens + decode 6 tokens one-by-one using forward_with_kv_cache
        prefill_logits, kv_c, eng_c = model.forward_with_kv_cache(
            step_input_ids=prompt[:, :10], full_input_ids=prompt[:, :10]
        )
        step_logits_list = [prefill_logits]
        for t in range(10, 16):
            sl, kv_c, eng_c = model.forward_with_kv_cache(
                step_input_ids=prompt[:, t : t + 1],
                full_input_ids=prompt[:, : t + 1],
                kv_caches=kv_c,
                engram_caches=eng_c,
            )
            step_logits_list.append(sl)
        cached_full = torch.cat(step_logits_list, dim=1)

    max_cache_diff = float((uncached_full - cached_full).abs().max().item())
    # Quantized 8-bit STE round() can flip 1 int8 ULP at exact half-integer boundaries (< 5e-3)
    assert max_cache_diff < 5e-3, f"Cached vs uncached eval mismatch (quant): {max_cache_diff}"

    # Verify exact machine-precision (< 1e-5) cached parity without round() boundary flips!
    fp_cfg = replace(model_cfg, bitlinear=replace(model_cfg.bitlinear, enabled=False))
    fp_model = DummyQwenHybridModel(fp_cfg)
    from src.experiments.hyperloop_routing import patch_d2_recurrent_mhc

    patch_d2_recurrent_mhc(fp_model, replace(train_cfg, model=fp_cfg))
    fp_model.layers = torch.nn.ModuleList([AdaptiveMoDHyperloopCore(fp_model.layers[0])])
    fp_model.eval()
    with torch.no_grad():
        u_fp = fp_model(input_ids=prompt, return_logits=True)["logits"]
        pl_fp, kv_fp, ec_fp = fp_model.forward_with_kv_cache(prompt[:, :10], prompt[:, :10])
        ls_fp = [pl_fp]
        for t in range(10, 16):
            sl_fp, kv_fp, ec_fp = fp_model.forward_with_kv_cache(
                prompt[:, t : t + 1], prompt[:, : t + 1], kv_fp, ec_fp
            )
            ls_fp.append(sl_fp)
        c_fp = torch.cat(ls_fp, dim=1)
    assert float((u_fp - c_fp).abs().max().item()) < 1e-5

    # Verify KV-cache shrinkage: Loop-1 & Loop-2 KV caches should have <= Prelude KV length (16)
    _, slot_kvs = kv_c[0]
    prelude_kv_len = slot_kvs[0][0].shape[1]
    assert prelude_kv_len == 16
    loop1_slot = 1 + core.num_core_blocks
    loop2_slot = 1 + 2 * core.num_core_blocks
    loop1_kv_len = slot_kvs[loop1_slot][0].shape[1] if slot_kvs[loop1_slot] is not None else 0
    loop2_kv_len = slot_kvs[loop2_slot][0].shape[1] if slot_kvs[loop2_slot] is not None else 0
    assert loop2_kv_len <= loop1_kv_len <= prelude_kv_len

    # 4. State-dict reload restores _tau_ready_py properly
    sd = model.state_dict()
    core._tau_ready_py = False
    model.load_state_dict(sd)
    assert core._tau_ready_py is True


def test_simplified_lowrank_homogeneity_and_uniform_cyclic_coverage() -> None:
    """Verify exact odd-homogeneity folding, step-0 RMS match, and 100% uniform cyclic rank exposure."""
    torch.manual_seed(19)

    # 1. Exact odd-homogeneity identity: Quant_8(c * z) @ W^T == Quant_8(z) @ (c * W)^T for +/- c
    z = torch.randn(4, 16, 48)
    w = torch.randn(64, 48)
    for c in (2.75, 0.31, -1.85):
        lhs = torch.nn.functional.linear(_ste_activations_8bit(z * c, 1e-5), w)
        rhs = torch.nn.functional.linear(_ste_activations_8bit(z, 1e-5), w * c)
        assert torch.allclose(lhs, rhs, atol=1e-5, rtol=1e-5)

    # 2. Step-0 output RMS parity between LowRankBitLinear (with mid_norm) and SimplifiedLowRankBitLinear
    base_lr = LowRankBitLinear(in_features=256, out_features=512, target_bits=0.5, eps=1e-5)
    simp_lr = SimplifiedLowRankBitLinear.from_lowrank(base_lr, rank_drop_prob=0.0)
    x = torch.randn(4, 32, 256)
    with torch.no_grad():
        rms_base = float(base_lr(x).pow(2).mean().sqrt().item())
        rms_simp = float(simp_lr(x).pow(2).mean().sqrt().item())
    ratio = rms_simp / max(1e-6, rms_base)
    assert 0.80 <= ratio <= 1.25, f"Step-0 RMS mismatch: simp={rms_simp:.4f} vs base={rms_base:.4f}"

    # 3. Group-theoretic exact uniform channel exposure across ALL 40M & 1B ranks!
    all_ranks = (29, 31, 48, 72, 109, 128, 256, 384, 576)
    for r in all_ranks:
        r_keep = compute_aligned_r_keep(r, 0.25)
        assert r_keep % 8 == 0
        assert 8 <= r_keep < r
        drop_len = r - r_keep
        period = r // math.gcd(drop_len, r)
        kept_counts = [0] * r
        single_slices = 0
        for step in range(period):
            ds, dl = cyclic_rank_drop_window(r, r_keep, step, phase_offset=3)
            dropped = {(ds + offset) % r for offset in range(dl)}
            for ch in range(r):
                if ch not in dropped:
                    kept_counts[ch] += 1
            if ds == 0 or ds + dl >= r:
                single_slices += 1
        assert min(kept_counts) == max(kept_counts), (
            f"Non-uniform channel exposure for rank={r}, r_keep={r_keep}: "
            f"min={min(kept_counts)} != max={max(kept_counts)}"
        )
        assert single_slices >= 1

    # 4. Gradient-checkpointing idempotency (same step -> bit-exact same output) & eval full-rank!
    simp_rd = SimplifiedLowRankBitLinear.from_lowrank(base_lr, rank_drop_prob=0.25)
    simp_rd.train()
    simp_rd.set_step(7)
    y1 = simp_rd(x)
    y2 = simp_rd(x)
    assert torch.equal(y1, y2)

    simp_rd.eval()
    y_eval_a = simp_rd(x)
    simp_rd.set_step(99)
    y_eval_b = simp_rd(x)
    assert torch.equal(y_eval_a, y_eval_b)


@pytest.mark.parametrize(
    "exp_name",
    ["r4d_adaptive_mod_recurrent", "r4d_no_midnorm_rankdrop", "r4d_no_midnorm_only"],
)
def test_end_to_end_cpu_bf16_normuon_training_and_diagnostics(exp_name: str) -> None:
    """Run real BF16 + fast NorMuon-QAT (int8+SR) steps on CPU for all 3 Track 4D specs."""
    torch.manual_seed(42)
    train_cfg, model_cfg = _load_tiny_train_cfg()
    model = DummyQwenHybridModel(model_cfg)
    spec = get_experiments()[exp_name]
    spec.patch_model(model, train_cfg)
    model = model.to(dtype=torch.bfloat16)

    optimizer = spec.build_optimizer(model, train_cfg)
    model.train()

    for step in range(1, 5):
        raw = torch.randint(4, 120, (2, 32), dtype=torch.long)
        raw[:, 15] = 1
        lbl = build_packed_pretrain_labels(raw, eos_token_id=1, mask_doc_boundaries=True)
        batch = {"input_ids": raw, "labels": lbl, "context_ids": None, "eos_token_id": 1, "step": step}

        optimizer.zero_grad(set_to_none=True)
        base_out = model(
            input_ids=raw,
            labels=lbl,
            return_logits=bool(spec.needs_logits),
        )
        assert "logits" not in base_out
        if spec.compute_loss is not None:
            loss = spec.compute_loss(model, batch, base_out, step)
        else:
            loss = base_out["loss"]
        assert torch.isfinite(loss), f"{exp_name} produced non-finite loss at step {step}"
        loss.backward()

        for pname, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {pname}"

        if exp_name != "r4d_adaptive_mod_recurrent":
            # Verify centered mid_gain_delta receives non-zero gradient
            gain_grads = [
                m.mid_gain_delta.grad.abs().item()
                for m in model.modules()
                if isinstance(m, SimplifiedLowRankBitLinear) and m.mid_gain_delta.grad is not None
            ]
            assert len(gain_grads) > 0 and max(gain_grads) > 0.0

        optimizer.step()
        if spec.after_step is not None:
            spec.after_step(model, batch, base_out, step)

    # Eval pass & diagnostics check
    model.eval()
    eval_ids = torch.randint(4, 120, (2, 24), dtype=torch.long)
    eval_lbl = build_packed_pretrain_labels(eval_ids, eos_token_id=1, mask_doc_boundaries=True)
    with torch.no_grad():
        eval_out = model(input_ids=eval_ids, labels=eval_lbl, return_logits=False)
    assert torch.isfinite(eval_out["loss"])

    diag = spec.collect_diagnostics(model)
    assert len(diag) > 10
    assert all(math.isfinite(v) for v in diag.values())
    assert "fwd_bwd_ms_mean" in diag and "opt_step_ms_mean" in diag
    if exp_name == "r4d_adaptive_mod_recurrent":
        assert math.isclose(diag["mod_eff_layers_train"], 9.0, abs_tol=1e-4)
        assert diag["d2_sinkhorn_max_row_err"] < 1e-4
        assert diag["d2_sinkhorn_max_col_err"] < 1e-4
        assert "mod_eval_k1_frac" in diag
    else:
        assert "r4d_mid_gain_mean" in diag
        assert "r4d_lowrank_flop_saved_pct" in diag


def test_multi_gpu_datasheet_roofline_calibration_report() -> None:
    """Verify #111 Multi-GPU Datasheet Roofline Calibration across all 8 NVIDIA GPUs for 40M & 1B."""
    report = compute_r4d_roofline_report()
    assert len(NVIDIA_ROOFLINE_GPUS) == 8
    assert len(report["gpus"]) == 8
    gpu_names = {g["name"] for g in report["gpus"]}
    assert {
        "RTX 3060 12GB",
        "L4 24GB",
        "RTX 5090 32GB",
        "A100-SXM4-80G",
        "H100-SXM5-80G",
        "H200-SXM-141G",
        "RTX PRO 6000 Blackwell",
        "B200-SXM-192G",
    } == gpu_names

    reg40 = report["regimes"]["40m_bs8_t256_eager"]
    reg1b = report["regimes"]["1b_bs32_t768_fused"]

    # No-MidNorm alone is strictly memory-bandwidth & launch saving (0% GEMM FLOP change)
    assert reg40["r4d_no_midnorm_only"]["flop_delta_pct"] == 0.0
    assert reg40["r4d_no_midnorm_only"]["hbm_delta_pct"] < 0.0
    assert reg1b["r4d_no_midnorm_only"]["flop_delta_pct"] == 0.0
    assert reg1b["r4d_no_midnorm_only"]["hbm_delta_pct"] < 0.0

    # No-MidNorm + Rank-Drop 25% cuts exact -25.0% LowRank FLOPs on 1B and ~-24% on 40M
    assert math.isclose(reg1b["r4d_no_midnorm_rankdrop"]["flop_delta_pct"], -25.0, abs_tol=0.01)
    assert reg40["r4d_no_midnorm_rankdrop"]["flop_delta_pct"] < -20.0
    assert reg1b["r4d_no_midnorm_rankdrop"]["hbm_delta_pct"] < -5.0
    assert reg40["r4d_no_midnorm_rankdrop"]["hbm_delta_pct"] < -3.0

    # Adaptive MoD cuts Core FLOPs/HBM by -41.67% and eff layers by -35.71% vs d2 / -25.0% vs base
    mod1b = reg1b["r4d_adaptive_mod_recurrent_vs_d2"]
    assert math.isclose(mod1b["core_flop_delta_pct"], -41.67, abs_tol=0.05)
    assert math.isclose(mod1b["effective_layer_delta_vs_d2_pct"], -35.71, abs_tol=0.05)
    assert math.isclose(mod1b["effective_layer_delta_vs_12l_baseline_pct"], -25.0, abs_tol=0.01)
