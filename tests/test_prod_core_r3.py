"""Unit tests for Round-3 Blackwell Production Core port on main:
- NorMuonInt8SR (fast super-bucketed & compiled 8-bit NorMuon-QAT)
- Training-only c1_mtp_t2 (LightweightMTPHead + ChunkedLinearCE) & zero-sync e4a InfoNCE
- Opt-in c2_mla_value_res (MLA compressed c_kv value residual)
- Strict Zero-Restart Mid-Run Resume (BF16MasterAdamW -> NorMuonInt8SR + aux modules)
- Strict ConfigValidationError guards and 100% backward compatibility of existing configs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from src.config import ConfigValidationError, load_train_config, parse_train_config
from src.data.streaming import InterleavedTextStream
from src.model.dummy_model import DummyQwenHybridModel
from src.training.aux_losses import (
    LightweightMTPHead,
    compute_entity_contrastive_nce_loss,
    compute_mtp_t2_loss,
)
from src.training.checkpoint import CheckpointManager
from src.training.normuon_optim import (
    NorMuonInt8SR,
    estimate_hybrid_muon_bytes_per_param,
    partition_muon_parameters,
)
from src.training.trainer import train_streaming


class _FakeTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [((ord(ch) * 13 + idx) % 120) + 4 for idx, ch in enumerate(text)]


def _base_raw_mla_cfg(
    tmp_path: Path,
    *,
    optimizer: str = "adamw",
    master_dtype: str = "bf16",
    mtp_t2_weight: float = 0.0,
    entity_contrastive_weight: float = 0.0,
    value_residual: bool = False,
    allow_optimizer_switch: bool = False,
    allow_new_aux_modules: bool = False,
    optimizer_switch_warmup_steps: int = 4,
    resume: bool = False,
    max_steps: int = 12,
    save_every_steps: int = 4,
    train_on_context: bool = True,
) -> dict[str, Any]:
    return {
        "seed": 42,
        "precision": {
            "master_dtype": master_dtype,
            "autocast_dtype": "bf16",
            "use_autocast": False,
            "stochastic_rounding": master_dtype == "bf16",
            "optimizer_state_dtype": "int8" if master_dtype == "bf16" else "fp32",
            "optimizer_state_block_size": 64,
            "optimizer_state_stochastic_rounding": master_dtype == "bf16",
        },
        "model": {
            "backend": "mla",
            "vocab_size": 128,
            "embed_dim": 32,
            "hidden_size": 64,
            "num_layers": 3,
            "num_heads": 4,
            "num_kv_heads": 4,
            "intermediate_size": 128,
            "max_seq_len": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": True,
            "mla": {
                "num_heads": 4,
                "kv_lora_rank": 16,
                "q_lora_rank": 24,
                "qk_nope_head_dim": 8,
                "qk_rope_head_dim": 8,
                "v_head_dim": 8,
                "value_residual": value_residual,
                "value_residual_init_bias": -4.0,
                "value_residual_gate_scale": 12.0,
            },
            "bitlinear": {
                "enabled": True,
                "mode": "lowrank_bitlinear",
                "target_bits": 0.50,
                "edge_blocks_quant_mode": "1.58bit",
                "eps": 1e-5,
            },
            "engram": {
                "enabled": True,
                "layer_indices": [1],
                "table_size": 64,
                "ngram_orders": [2, 3],
                "num_heads": 2,
                "head_dim": 8,
                "conv_kernel_size": 3,
            },
        },
        "data": {
            "dataset_name": "synthetic-unit",
            "dataset_config": None,
            "split": "train",
            "text_column": "text",
            "tokenizer_name": "synthetic",
            "streaming": True,
            "shuffle_buffer_size": 10,
            "context_len": 8,
            "target_len": 16,
            "train_on_context": train_on_context,
            "mask_doc_boundaries": True,
        },
        "training": {
            "device": "cpu",
            "optimizer": optimizer,
            "learning_rate": 1e-3,
            "min_learning_rate": 1e-4,
            "weight_decay": 0.05,
            "betas": [0.9, 0.95],
            "grad_clip_norm": 1.0,
            "max_steps": max_steps,
            "batch_size": 2,
            "grad_accum_steps": 1,
            "warmup_steps": 2,
            "lr_schedule": "cosine",
            "use_chunked_cross_entropy": True,
            "chunked_ce_chunk_size": 16,
            "mtp_t2_weight": mtp_t2_weight,
            "entity_contrastive_weight": entity_contrastive_weight,
            "compile_muon_step": False,
        },
        "checkpoint": {
            "dir": str(tmp_path / "ckpts"),
            "save_every_steps": save_every_steps,
            "save_total_limit": 2,
            "resume_from_checkpoint": resume,
            "allow_optimizer_switch": allow_optimizer_switch,
            "optimizer_switch_warmup_steps": optimizer_switch_warmup_steps,
            "allow_new_aux_modules": allow_new_aux_modules,
        },
        "logging": {
            "output_dir": str(tmp_path / "runs"),
            "run_name": "r3_unit",
            "log_every_steps": 1,
            "write_csv": True,
            "write_jsonl": False,
        },
    }


def _fake_records() -> list[dict[str, str]]:
    base = "The quick brown fox jumps over the lazy dog and learns structured science facts. "
    return [{"text": f"Doc {i}: " + base * 4} for i in range(60)]


def test_existing_p4_blackwell_config_backward_compatible() -> None:
    cfg_path = Path("configs/p4_1b_v2_maxspeed.yaml")
    cfg = load_train_config(cfg_path)
    assert cfg.training.optimizer == "adamw_fused"
    assert cfg.training.mtp_t2_weight == 0.0
    assert cfg.training.entity_contrastive_weight == 0.0
    assert cfg.model.mla is not None
    assert cfg.model.mla.value_residual is False
    assert cfg.checkpoint.allow_optimizer_switch is False
    assert cfg.checkpoint.allow_new_aux_modules is False


def test_config_validation_guards(tmp_path: Path) -> None:
    # normuon_int8_sr requires bf16 master_dtype
    bad_fp32 = _base_raw_mla_cfg(tmp_path, optimizer="normuon_int8_sr", master_dtype="fp32")
    with pytest.raises(ConfigValidationError, match="master_dtype='bf16'"):
        parse_train_config(bad_fp32)

    # normuon_int8_sr requires bitlinear.enabled=True
    bad_no_bl = _base_raw_mla_cfg(tmp_path, optimizer="normuon_int8_sr")
    bad_no_bl["model"]["bitlinear"]["enabled"] = False
    bad_no_bl["model"]["bitlinear"]["mode"] = "none"
    bad_no_bl["model"]["bitlinear"]["edge_blocks_quant_mode"] = None
    with pytest.raises(ConfigValidationError, match="bitlinear.enabled=true"):
        parse_train_config(bad_no_bl)

    # normuon_int8_sr incompatible with LOMO in_backward_step
    bad_lomo = _base_raw_mla_cfg(tmp_path, optimizer="normuon_int8_sr")
    bad_lomo["training"]["in_backward_step"] = True
    with pytest.raises(ConfigValidationError):
        parse_train_config(bad_lomo)

    # negative aux weights rejected
    bad_mtp = _base_raw_mla_cfg(tmp_path, mtp_t2_weight=-0.1)
    with pytest.raises(ConfigValidationError, match="mtp_t2_weight"):
        parse_train_config(bad_mtp)

    bad_nce = _base_raw_mla_cfg(tmp_path, entity_contrastive_weight=-0.01)
    with pytest.raises(ConfigValidationError, match="entity_contrastive_weight"):
        parse_train_config(bad_nce)

    # value_residual requires >= 2 layers
    bad_vr = _base_raw_mla_cfg(tmp_path, value_residual=True)
    bad_vr["model"]["num_layers"] = 1
    bad_vr["model"]["engram"]["layer_indices"] = [0]
    with pytest.raises(ConfigValidationError, match="value_residual=true"):
        parse_train_config(bad_vr)


def test_normuon_fast_super_buckets_and_compile_aot_eager(tmp_path: Path) -> None:
    cfg = parse_train_config(_base_raw_mla_cfg(tmp_path, optimizer="normuon_int8_sr"))
    torch.manual_seed(7)
    model = DummyQwenHybridModel(cfg.model)
    for p in model.parameters():
        p.data = p.data.to(torch.bfloat16)

    muon_params, adamw_params = partition_muon_parameters(model)
    assert len(muon_params) > 0
    assert len(adamw_params) > 0

    bpp = estimate_hybrid_muon_bytes_per_param(model, block_size=64)
    assert bpp["overall_bytes_per_param"] < 6.5

    opt = NorMuonInt8SR(
        muon_params,
        adamw_params,
        lr=1e-3,
        momentum_block_size=64,
        adamw_state_block_size=64,
        fast_muon_step=True,
        compile_muon_step=True,
        compile_backend="aot_eager",
        sr_seed=None,
    )
    assert opt.compile_muon_step_active is True

    x = torch.randint(4, 120, (2, 24))
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=x, return_logits=False)
        out["loss"].backward()
        opt.step()

    summary = opt.fast_plan_summary()
    assert summary["num_super_buckets"] >= 1
    for p in model.parameters():
        assert p.dtype == torch.bfloat16
        assert torch.isfinite(p).all()


def test_zero_restart_mid_run_resume_adamw_to_normuon_prod_core(tmp_path: Path) -> None:
    tok = _FakeTokenizer()
    recs = _fake_records()

    # Phase 1: Train 4 steps with standard BF16MasterAdamW (simulating existing Blackwell checkpoint)
    cfg_adamw = parse_train_config(
        _base_raw_mla_cfg(tmp_path, optimizer="adamw", max_steps=12, save_every_steps=4)
    )
    res1 = train_streaming(
        cfg_adamw, tokenizer_override=tok, records_override=recs, stop_at_step=4, verbose=False
    )
    assert res1.end_step == 4

    ckpt_mgr = CheckpointManager(tmp_path / "ckpts", save_total_limit=2)
    step4_path = ckpt_mgr.latest_checkpoint()
    assert step4_path is not None
    step4_payload = torch.load(step4_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    orig_model_keys = set(step4_payload["model_state_dict"].keys())

    # Guard 1: Switching to NorMuon without allow_optimizer_switch=True MUST fail loudly
    cfg_no_switch = parse_train_config(
        _base_raw_mla_cfg(
            tmp_path,
            optimizer="normuon_int8_sr",
            resume=True,
            allow_optimizer_switch=False,
        )
    )
    with pytest.raises(RuntimeError, match="allow_optimizer_switch=true"):
        train_streaming(
            cfg_no_switch, tokenizer_override=tok, records_override=recs, stop_at_step=6, verbose=False
        )

    # Guard 2: Adding mtp_t2 without allow_new_aux_modules=True MUST fail loudly
    cfg_no_aux = parse_train_config(
        _base_raw_mla_cfg(
            tmp_path,
            optimizer="normuon_int8_sr",
            mtp_t2_weight=0.25,
            entity_contrastive_weight=0.025,
            resume=True,
            allow_optimizer_switch=True,
            allow_new_aux_modules=False,
        )
    )
    with pytest.raises(RuntimeError, match="allow_new_aux_modules=true"):
        train_streaming(
            cfg_no_aux, tokenizer_override=tok, records_override=recs, stop_at_step=6, verbose=False
        )

    # Phase 2: Clean Zero-Restart Resume (step 4 -> 8) into Go (A): NorMuon + MTP-2 + Zero-Sync e4a
    cfg_r3 = parse_train_config(
        _base_raw_mla_cfg(
            tmp_path,
            optimizer="normuon_int8_sr",
            mtp_t2_weight=0.25,
            entity_contrastive_weight=0.025,
            resume=True,
            allow_optimizer_switch=True,
            allow_new_aux_modules=True,
            optimizer_switch_warmup_steps=4,
            max_steps=12,
            save_every_steps=4,
        )
    )
    res2 = train_streaming(
        cfg_r3, tokenizer_override=tok, records_override=recs, stop_at_step=8, verbose=False
    )
    assert res2.start_step == 4
    assert res2.end_step == 8
    assert res2.final_loss is not None and res2.final_loss < 10.0

    # CRITICAL Go (A) invariant: model_state_dict keys are 100% UNCHANGED for inference/export!
    step8_path = ckpt_mgr.latest_checkpoint()
    assert step8_path is not None and step8_path.name == "step_00000008"
    step8_payload = torch.load(step8_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert set(step8_payload["model_state_dict"].keys()) == orig_model_keys
    assert "aux_modules_state_dict" in step8_payload
    assert "mtp_t2_head" in step8_payload["aux_modules_state_dict"]
    assert step8_payload["optimizer_state_dict"]["optimizer_class"] == "NorMuonInt8SR"

    # Phase 3: Subsequent Resume (step 8 -> 10) loads NorMuon + MTP-2 STRICTLY (both allow_*=False!)
    cfg_r3_strict = parse_train_config(
        _base_raw_mla_cfg(
            tmp_path,
            optimizer="normuon_int8_sr",
            mtp_t2_weight=0.25,
            entity_contrastive_weight=0.025,
            resume=True,
            allow_optimizer_switch=False,
            allow_new_aux_modules=False,
            max_steps=12,
            save_every_steps=2,
        )
    )
    res3 = train_streaming(
        cfg_r3_strict, tokenizer_override=tok, records_override=recs, stop_at_step=10, verbose=False
    )
    assert res3.start_step == 8
    assert res3.end_step == 10
    assert res3.max_checkpoints_on_disk <= 2


def test_c2_mla_value_residual_forward_backward_and_kv_cache_parity(tmp_path: Path) -> None:
    cfg_base = parse_train_config(_base_raw_mla_cfg(tmp_path, value_residual=False))
    cfg_vr = parse_train_config(_base_raw_mla_cfg(tmp_path, value_residual=True))

    m_base = DummyQwenHybridModel(cfg_base.model)
    m_vr = DummyQwenHybridModel(cfg_vr.model)
    base_params = sum(p.numel() for p in m_base.parameters())
    vr_params = sum(p.numel() for p in m_vr.parameters())
    # Exactly num_layers - 1 scalar value_res_gate parameters
    assert vr_params - base_params == cfg_vr.model.num_layers - 1

    # Forward + backward updates value_res_gate cleanly
    x = torch.randint(4, 120, (2, 16))
    out = m_vr(input_ids=x, labels=x, return_logits=False)
    out["loss"].backward()
    gates = [p for n, p in m_vr.named_parameters() if n.endswith(".value_res_gate")]
    assert len(gates) == cfg_vr.model.num_layers - 1
    assert all(g.grad is not None and torch.isfinite(g.grad).all() for g in gates)

    # KV-cache parity: uncached forward vs step-by-step forward_with_kv_cache
    m_vr.eval()
    with torch.no_grad():
        for g in gates:
            g.fill_(0.25)  # Open gate noticeably to test mixing in cached path!
        prompt = torch.randint(4, 120, (1, 10))
        uncached_logits = m_vr(input_ids=prompt, return_logits=True)["logits"]

        prefill_logits, kvs, engs = m_vr.forward_with_kv_cache(
            step_input_ids=prompt[:, :8], full_input_ids=prompt[:, :8]
        )
        step1_logits, kvs, engs = m_vr.forward_with_kv_cache(
            step_input_ids=prompt[:, 8:9], full_input_ids=prompt[:, :9], kv_caches=kvs, engram_caches=engs
        )
        step2_logits, _, _ = m_vr.forward_with_kv_cache(
            step_input_ids=prompt[:, 9:10], full_input_ids=prompt[:, :10], kv_caches=kvs, engram_caches=engs
        )
        cached_logits = torch.cat([prefill_logits, step1_logits, step2_logits], dim=1)
        assert torch.allclose(uncached_logits, cached_logits, atol=1e-4, rtol=1e-4)


def test_aux_losses_standalone_shapes_and_finiteness(tmp_path: Path) -> None:
    cfg = parse_train_config(_base_raw_mla_cfg(tmp_path))
    model = DummyQwenHybridModel(cfg.model)
    mtp_head = LightweightMTPHead(cfg.model.hidden_size, cfg.model.rms_norm_eps)
    x = torch.randint(4, 120, (2, 20))
    out = model(input_ids=x, labels=x, return_logits=False, return_aux_hidden=True)
    mtp_loss = compute_mtp_t2_loss(model, mtp_head, out["norm_hidden"], x, x)
    nce_loss = compute_entity_contrastive_nce_loss(
        out["bottleneck_hidden"], x, model.lm_head.weight, step=25, lambda_nce=0.025
    )
    assert torch.isfinite(mtp_loss) and mtp_loss.item() > 0.0
    assert torch.isfinite(nce_loss) and nce_loss.item() > 0.0
    (out["loss"] + 0.25 * mtp_loss + nce_loss).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mtp_head.parameters())


def test_dataset_mix_config_and_60_40_interleaved_stream(tmp_path: Path) -> None:
    raw = _base_raw_mla_cfg(tmp_path)
    raw["data"]["dataset_mix"] = [
        {
            "dataset_name": "HuggingFaceFW/fineweb-edu",
            "dataset_config": "sample-10BT",
            "split": "train",
            "text_column": "text",
            "weight": 0.60,
        },
        {
            "dataset_name": "HuggingFaceTB/smollm-corpus",
            "dataset_config": "cosmopedia-v2",
            "split": "train",
            "text_column": "text",
            "weight": 0.40,
        },
    ]
    cfg = parse_train_config(raw)
    assert cfg.data.dataset_mix is not None
    assert len(cfg.data.dataset_mix) == 2
    assert cfg.data.dataset_mix[0].weight == pytest.approx(0.60)
    assert cfg.data.dataset_mix[1].dataset_config == "cosmopedia-v2"

    # Heterogeneous schemas (extra columns on both datasets) interleave cleanly at ~60/40
    src_a = [{"text": f"fw_{i}", "score": 4.2, "url": "https://example.org"} for i in range(600)]
    src_b = [{"text": f"cosmo_{i}", "prompt": "explain", "audience": "general"} for i in range(600)]
    stream = InterleavedTextStream(
        [(src_a, "text", 0.60), (src_b, "text", 0.40)], seed=42, target_text_column="text"
    )
    it = iter(stream)
    samples = [next(it) for _ in range(500)]
    assert all(set(r.keys()) == {"text"} for r in samples)
    n_fw = sum(1 for r in samples if r["text"].startswith("fw_"))
    frac_fw = n_fw / float(len(samples))
    assert 0.52 <= frac_fw <= 0.68

    # Invalid weight <= 0 rejected loudly
    bad_raw = _base_raw_mla_cfg(tmp_path)
    bad_raw["data"]["dataset_mix"] = [
        {"dataset_name": "a", "weight": 0.0},
    ]
    with pytest.raises(ConfigValidationError, match="weight"):
        parse_train_config(bad_raw)


def test_normuon_many_sub_buckets_no_dynamo_recompile_limit_and_parity() -> None:
    """Regression test for Blackwell 1B OOM & Dynamo recompile_limit=8 across >10 sub-buckets."""
    torch.manual_seed(123)
    # 12 distinct (R, C) matrix shapes + tight max_bucket_elems forces > 12 compiled sub-buckets
    shapes = [
        (32, 64), (32, 80), (48, 96), (48, 112), (64, 128), (64, 144),
        (80, 160), (96, 192), (112, 224), (128, 256), (144, 288), (160, 320),
    ]
    params_fast = [torch.nn.Parameter(torch.randn(s, dtype=torch.bfloat16) * 0.05) for s in shapes]
    params_ref = [torch.nn.Parameter(p.detach().clone()) for p in params_fast]

    opt_fast = NorMuonInt8SR(
        params_fast,
        [],
        lr=1e-3,
        stochastic_rounding=False,
        momentum_stochastic_rounding=False,
        momentum_block_size=64,
        fast_muon_step=True,
        compile_muon_step=True,
        compile_backend="aot_eager",
        max_bucket_elems=16_384,
        sr_seed=None,
    )
    opt_ref = NorMuonInt8SR(
        params_ref,
        [],
        lr=1e-3,
        stochastic_rounding=False,
        momentum_stochastic_rounding=False,
        momentum_block_size=64,
        fast_muon_step=False,
        compile_muon_step=False,
        sr_seed=None,
    )
    assert opt_fast.compile_muon_step_active is True

    for step_idx in range(3):
        torch.manual_seed(1000 + step_idx)
        for pf, pr in zip(params_fast, params_ref):
            g = torch.randn_like(pf) * 0.1
            pf.grad = g.clone()
            pr.grad = g.clone()
        opt_fast.step()
        opt_ref.step()

    # Must NEVER have hit Dynamo recompile_limit=8 fallback across 12 distinct sub-buckets!
    assert opt_fast.compile_muon_step_active is True
    assert opt_fast.compile_muon_step_fallback_reason is None
    assert opt_fast.fast_plan_summary()["num_super_buckets"] >= 10
    for pf, pr in zip(params_fast, params_ref):
        assert torch.allclose(pf.float(), pr.float(), atol=5e-4, rtol=1e-2)


def test_value_residual_with_regional_compile_and_selective_ckpt_executes_compiled_wrappers(
    tmp_path: Path,
) -> None:
    """Phase 1 bugfix regression: value_residual=True + regional compile MUST NOT bypass compiled blocks.

    Verifies BOTH Layer 0 (2-tuple return `(hidden, c_kv_0)`) and Layers 1..N-1 (single tensor)
    under selective gradient checkpointing (`ratio=0.25`) match eager forward/backward output
    and actually invoke the compiled regional wrappers (zero silent eager fallback).
    """
    from src.model.hybrid_model import HybridMLATransformer

    raw = _base_raw_mla_cfg(
        tmp_path,
        optimizer="adamw",
        value_residual=True,
    )
    raw["model"]["num_layers"] = 4
    raw["model"]["engram"]["layer_indices"] = [1, 3]
    cfg = parse_train_config(raw)
    torch.manual_seed(77)
    eager_model = HybridMLATransformer(cfg.model)
    compiled_model = HybridMLATransformer(cfg.model)
    compiled_model.load_state_dict(eager_model.state_dict())

    # Checkpoint Layer 0 explicitly alongside partial checkpoint ratio (ratio=0.25 -> 1 of 4 layers)
    ckpt_layers = compiled_model.set_gradient_checkpointing(True, ratio=0.25, mode="block")
    eager_model.set_gradient_checkpointing(True, ratio=0.25, mode="block")
    # Force Layer 0 into ckpt_layers too in a second pass to cover BOTH Layer-0 plain and Layer-0 ckpt!
    calls: dict[str, int] = {"l0_plain": 0, "l0_ckpt": 0, "vr_plain": 0, "vr_ckpt": 0}

    compiled_model.enable_regional_compile(dynamic=False, backend="aot_eager")
    orig_l0_plain = compiled_model._compiled_layer0_vr_plain
    orig_l0_ckpt = compiled_model._compiled_layer0_vr_ckpt
    orig_vr_plain = compiled_model._compiled_vr_plain
    orig_vr_ckpt = compiled_model._compiled_vr_ckpt

    def _wrap(key: str, fn: Any) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            calls[key] += 1
            return fn(*args, **kwargs)
        return _inner

    compiled_model._compiled_layer0_vr_plain = _wrap("l0_plain", orig_l0_plain)
    compiled_model._compiled_layer0_vr_ckpt = _wrap("l0_ckpt", orig_l0_ckpt)
    compiled_model._compiled_vr_plain = _wrap("vr_plain", orig_vr_plain)
    compiled_model._compiled_vr_ckpt = _wrap("vr_ckpt", orig_vr_ckpt)

    x = torch.randint(0, cfg.model.vocab_size, (2, 16))
    for force_l0_ckpt in (False, True):
        if force_l0_ckpt:
            compiled_model._ckpt_layer_indices = {0, 2}
            eager_model._ckpt_layer_indices = {0, 2}
        else:
            assert 0 not in ckpt_layers or len(ckpt_layers) >= 1
            compiled_model._ckpt_layer_indices = {1}
            eager_model._ckpt_layer_indices = {1}

        eager_model.zero_grad(set_to_none=True)
        compiled_model.zero_grad(set_to_none=True)
        out_e = eager_model(input_ids=x, labels=x)
        out_c = compiled_model(input_ids=x, labels=x)
        out_e["loss"].backward()
        out_c["loss"].backward()

        assert torch.allclose(out_e["loss"], out_c["loss"], atol=1e-4, rtol=1e-4)
        for (ne, pe), (nc, pc) in zip(
            eager_model.named_parameters(), compiled_model.named_parameters()
        ):
            assert ne == nc
            if pe.grad is not None:
                assert pc.grad is not None
                assert torch.allclose(pe.grad, pc.grad, atol=1e-3, rtol=1e-3), f"grad mismatch on {ne}"

    assert calls["l0_plain"] == 1
    assert calls["l0_ckpt"] == 1
    assert calls["vr_plain"] >= 2
    assert calls["vr_ckpt"] >= 2


def test_hybrid_model_rename_shim_and_cpu_engram_single_hoist(tmp_path: Path) -> None:
    """Phase 1 hygiene: DummyQwenHybridModel aliases HybridMLATransformer transparently and CPU Engram hoists indices once."""
    from src.model import dummy_model as dm_mod
    from src.model import hybrid_model as hm_mod
    from src.training.low_vram_modes import offload_engram_tables_to_cpu

    assert dm_mod is hm_mod
    assert dm_mod.DummyQwenHybridModel is hm_mod.HybridMLATransformer
    assert dm_mod.HybridBitMambaEngramModel is hm_mod.HybridMLATransformer

    raw = _base_raw_mla_cfg(tmp_path, optimizer="adamw")
    raw["model"]["num_layers"] = 4
    raw["model"]["engram"]["layer_indices"] = [1, 3]
    cfg = parse_train_config(raw)
    model = hm_mod.HybridMLATransformer(cfg.model)
    cpu_engrams = offload_engram_tables_to_cpu(model)
    assert len(cpu_engrams) == 2

    # Ensure precomputed CPU indices pass cleanly through both CPU-offloaded Engram layers
    x = torch.randint(0, cfg.model.vocab_size, (2, 16))
    out = model(input_ids=x, labels=x)
    out["loss"].backward()
    for eng in cpu_engrams:
        uniq, g_uniq, sq = eng.prepare_pending_grad()
        assert uniq is not None and g_uniq is not None and sq >= 0.0

