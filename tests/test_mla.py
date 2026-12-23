"""Unit & integration tests for Milestone 4: DeepSeek-style Multi-Head Latent Attention (MLA)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from src.config import ConfigValidationError, load_train_config, parse_train_config
from src.model import (
    BitLinear,
    HybridBitMambaEngramModel,
    LowRankBitLinear,
    MultiHeadLatentAttention,
)
from src.training.checkpoint import CheckpointManager, unwrap_model

ROOT_DIR = Path(__file__).resolve().parent.parent
M4_COLAB_CFG = ROOT_DIR / "configs" / "m4_100m_mla_mid05bit_colab.yaml"
M3_MID05_CFG = ROOT_DIR / "configs" / "m3_100m_edge1bit_mid05bit_colab.yaml"


def _build_small_mla_raw(device: str = "cpu") -> dict:
    raw = yaml.safe_load(M4_COLAB_CFG.read_text(encoding="utf-8"))
    raw["precision"]["use_autocast"] = device.startswith("cuda")
    raw["model"]["vocab_size"] = 512
    raw["model"]["embed_dim"] = 32
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 4
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["mla"] = {
        "num_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 32,
        "qk_nope_head_dim": 12,
        "qk_rope_head_dim": 4,
        "v_head_dim": 16,
    }
    raw["model"]["engram"]["layer_indices"] = [1, 3]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["data"]["context_len"] = 12
    raw["data"]["target_len"] = 20
    raw["training"]["device"] = device
    raw["training"]["optimizer"] = "adamw_fused" if device.startswith("cuda") else "adamw"
    raw["training"]["use_liger_cross_entropy"] = False
    raw["training"]["torch_compile"] = False
    return raw


def test_m4_colab_config_parity_budget_and_validation() -> None:
    m3_cfg = load_train_config(M3_MID05_CFG)
    m4_cfg = load_train_config(M4_COLAB_CFG)

    assert m4_cfg.model.backend == "mla"
    assert m4_cfg.model.mla is not None
    assert m4_cfg.model.mamba_adapter.enabled is False
    assert m4_cfg.seed == m3_cfg.seed
    assert m4_cfg.precision == m3_cfg.precision
    assert m4_cfg.data == m3_cfg.data
    assert m4_cfg.training == m3_cfg.training
    assert m4_cfg.generation == m3_cfg.generation
    assert m4_cfg.checkpoint.save_total_limit == 2
    assert m4_cfg.checkpoint.dir == "/content/drive/MyDrive/LMM_Experiment/checkpoints/m4_100m_mla_mid05bit"
    assert m4_cfg.logging.run_name == "m4_100m_mla_mid05bit"

    # Full 16-layer M4 model instantiates natively on Windows/Linux (zero mamba_ssm dependency!)
    model = HybridBitMambaEngramModel(m4_cfg.model)
    assert model.mamba_adapter is None
    counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()

    assert 122_000_000 <= counts["total"] <= 134_000_000
    assert counts["mamba_adapter"] == 0
    assert counts["engram"] > 20_000_000
    assert 195_000_000 <= int(q_stats["virtual_total_params"]) <= 225_000_000
    assert 0.62 <= float(q_stats["effective_bits_per_param"]) <= 0.65
    assert float(q_stats["mla_kv_cache_reduction_pct"]) >= 90.0

    # Reject contradictory backend='mla' + mamba_adapter.enabled=True
    bad_raw = yaml.safe_load(M4_COLAB_CFG.read_text(encoding="utf-8"))
    bad_raw["model"]["mamba_adapter"]["enabled"] = True
    with pytest.raises(ConfigValidationError, match="mamba_adapter.enabled must be false"):
        parse_train_config(bad_raw)


def test_mla_forward_backward_shapes_quantization_and_gradients() -> None:
    """Requirement 4a: Verify MLA shapes, LowRankBitLinear/Edge-BitLinear assignment, FP w_kr, and grad flow."""
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    cfg = parse_train_config(_build_small_mla_raw(device=device_str))

    torch.manual_seed(11)
    model = HybridBitMambaEngramModel(cfg.model).to(device)

    for idx, block in enumerate(model.layers):
        assert isinstance(block.attn, MultiHeadLatentAttention)
        quant_projs = [
            block.attn.w_dq,
            block.attn.w_uq,
            block.attn.w_dkv,
            block.attn.w_ukv,
            block.attn.w_o,
        ]
        if idx in (0, len(model.layers) - 1):
            assert all(isinstance(p, BitLinear) for p in quant_projs)
        else:
            assert all(isinstance(p, LowRankBitLinear) for p in quant_projs)
        # k_rope projection must remain unquantized nn.Linear in FP32
        assert isinstance(block.attn.w_kr, nn.Linear)
        assert not isinstance(block.attn.w_kr, (BitLinear, LowRankBitLinear))
        assert block.attn.w_kr.weight.dtype == torch.float32

    ctx = torch.randint(1, 512, (3, 12), device=device)
    tgt = torch.randint(1, 512, (3, 20), device=device)

    amp_on = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_on):
        out = model(input_ids=tgt, context_ids=ctx, labels=tgt)

    assert out["logits"].shape == (3, 20, 512)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    for name, param in model.named_parameters():
        assert param.dtype == torch.float32
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_mla_is_strictly_causal() -> None:
    """Requirement 4b: Perturbing token t+1..T-1 must not alter outputs at positions 0..t."""
    cfg = parse_train_config(_build_small_mla_raw(device="cpu"))
    torch.manual_seed(22)
    model = HybridBitMambaEngramModel(cfg.model)
    model.eval()

    ctx = torch.tensor([[10, 20, 30, 40, 50, 60]])
    ids_a = torch.tensor([[11, 22, 33, 44, 55, 66, 77, 88]])
    ids_b = torch.tensor([[11, 22, 33, 44, 499, 498, 497, 496]])

    with torch.no_grad():
        logits_a = model(input_ids=ids_a, context_ids=ctx)["logits"]
        logits_b = model(input_ids=ids_b, context_ids=ctx)["logits"]

    # Positions 0..3 must match identically; positions 4..7 must differ
    assert torch.allclose(logits_a[:, :4, :], logits_b[:, :4, :], atol=1e-5)
    assert not torch.allclose(logits_a[:, 4:, :], logits_b[:, 4:, :], atol=1e-4)


def test_mla_compressed_kv_cache_parity_with_uncached_generate() -> None:
    """Requirement 4c: Verify compressed (c_kv, k_rope) cache shapes (~87.5%+ savings) and generate() parity."""
    cfg = parse_train_config(_build_small_mla_raw(device="cpu"))
    torch.manual_seed(33)
    model = HybridBitMambaEngramModel(cfg.model)
    model.eval()

    prompt = torch.tensor([[15, 25, 35, 45, 55]], dtype=torch.long)

    # 1. Inspect actual cached tensor shapes & multi-step logit parity on quantized MLA + Engram
    with torch.no_grad():
        prefill_logits, kv_caches, eng_caches = model.forward_with_kv_cache(
            step_input_ids=prompt, full_input_ids=prompt
        )
        assert len(kv_caches) == 4
        c_kv_0, k_rope_0 = kv_caches[0]
        assert c_kv_0.shape == (1, 5, 16)       # (B, L, kv_lora_rank)
        assert k_rope_0.shape == (1, 1, 5, 4)   # (B, 1, L, qk_rope_head_dim)

        next_tok = prefill_logits[:, -1:, :].argmax(dim=-1)
        full_6 = torch.cat([prompt, next_tok], dim=1)
        step_logits, kv_caches_2, eng_caches_2 = model.forward_with_kv_cache(
            step_input_ids=next_tok,
            full_input_ids=full_6,
            kv_caches=list(kv_caches),
            engram_caches=eng_caches,
        )
        assert kv_caches_2[0][0].shape == (1, 6, 16)
        assert kv_caches_2[0][1].shape == (1, 1, 6, 4)

        # Compare cached step logits vs full-sequence uncached logits at final token
        uncached_logits = model(input_ids=full_6)["logits"][:, -1:, :]
        assert torch.allclose(step_logits, uncached_logits, atol=1e-4, rtol=1e-4)

        # Step through 12 teacher-forced decode tokens; 8-bit activation rounding (1/127 LSB) keeps max diff < 3e-3
        teacher_seq = torch.tensor(
            [[15, 25, 35, 45, 55, 39, 267, 272, 39, 79, 290, 417, 88, 142, 205, 311, 19]],
            dtype=torch.long,
        )
        _, kv_tf, eng_tf = model.forward_with_kv_cache(prompt, prompt)
        kv_list = list(kv_tf)
        for pos in range(5, teacher_seq.shape[1]):
            c_logits, kv_out, eng_tf = model.forward_with_kv_cache(
                teacher_seq[:, pos : pos + 1],
                teacher_seq[:, : pos + 1],
                kv_caches=kv_list,
                engram_caches=eng_tf,
            )
            kv_list = list(kv_out)
            u_logits = model(input_ids=teacher_seq[:, : pos + 1])["logits"][:, -1:, :]
            assert torch.allclose(c_logits, u_logits, atol=3e-3, rtol=3e-3)

    # 2. Multi-step autoregressive generate() parity on quantized MLA + Engram
    gen_cached = model.generate(prompt, max_new_tokens=9, temperature=0.0, use_cache=True)
    gen_uncached = model.generate(prompt, max_new_tokens=9, temperature=0.0, use_cache=False)
    assert gen_cached.shape == (1, 14)
    assert torch.equal(gen_cached, gen_uncached)

    # Short prompt (P=2 < max_ngram_order=3 and < conv_kernel_size=4) edge case
    short_prompt = torch.tensor([[7, 19]], dtype=torch.long)
    short_cached = model.generate(short_prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
    short_uncached = model.generate(short_prompt, max_new_tokens=10, temperature=0.0, use_cache=False)
    assert torch.equal(short_cached, short_uncached)

    # 3. Exact IEEE-754 parity (< 1e-6) across 14 decode steps when discrete 8-bit activation rounding is off
    fp_raw = _build_small_mla_raw(device="cpu")
    fp_raw["model"]["bitlinear"]["enabled"] = False
    fp_raw["model"]["bitlinear"]["quant_mode"] = "none"
    fp_raw["model"]["bitlinear"]["edge_blocks_quant_mode"] = None
    fp_cfg = parse_train_config(fp_raw)
    torch.manual_seed(33)
    fp_model = HybridBitMambaEngramModel(fp_cfg.model).eval()

    fp_cached = fp_model.generate(prompt, max_new_tokens=14, temperature=0.0, use_cache=True)
    fp_uncached = fp_model.generate(prompt, max_new_tokens=14, temperature=0.0, use_cache=False)
    assert fp_cached.shape == (1, 19)
    assert torch.equal(fp_cached, fp_uncached)
    with torch.no_grad():
        _, fp_kv, fp_eng = fp_model.forward_with_kv_cache(prompt, prompt)
        fp_kv_list = list(fp_kv)
        for pos in range(5, fp_cached.shape[1]):
            c_log, fp_kv_out, fp_eng = fp_model.forward_with_kv_cache(
                fp_cached[:, pos : pos + 1],
                fp_cached[:, : pos + 1],
                kv_caches=fp_kv_list,
                engram_caches=fp_eng,
            )
            fp_kv_list = list(fp_kv_out)
            u_log = fp_model(input_ids=fp_cached[:, : pos + 1])["logits"][:, -1:, :]
            assert torch.allclose(c_log, u_log, atol=1e-6, rtol=1e-5)


def test_mla_full_torch_compile_dynamic_false_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Requirement 4d: Verify full-model torch.compile(dynamic=False) + unwrap_model checkpoint round-trip."""
    cfg = parse_train_config(_build_small_mla_raw(device="cpu"))
    torch.manual_seed(44)
    raw_model = HybridBitMambaEngramModel(cfg.model)

    compile_calls = 0

    def _counting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    compiled = torch.compile(
        raw_model, backend=_counting_backend, fullgraph=False, dynamic=False
    )
    assert unwrap_model(compiled) is raw_model

    opt = torch.optim.AdamW(raw_model.parameters(), lr=1e-3)
    ctx = torch.randint(1, 512, (2, 12))
    tgt = torch.randint(1, 512, (2, 20))

    loss1 = compiled(input_ids=tgt, context_ids=ctx, labels=tgt)["loss"]
    loss1.backward()
    opt.step()
    calls_step1 = compile_calls
    assert calls_step1 >= 1

    # Second static-shape step must NOT trigger recompilations
    opt.zero_grad(set_to_none=True)
    loss2 = compiled(input_ids=tgt, context_ids=ctx, labels=tgt)["loss"]
    loss2.backward()
    opt.step()
    assert compile_calls == calls_step1

    # Cached generate() on unwrap_model(compiled) must trigger ZERO recompilations
    prompt = torch.randint(1, 512, (1, 5))
    gen = unwrap_model(compiled).generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
    assert gen.shape == (1, 13)
    assert compile_calls == calls_step1

    # Save from compiled wrapper -> clean keys -> load into both uncompiled & compiled models
    mgr = CheckpointManager(tmp_path / "mla_ckpts", save_total_limit=2)
    saved_dir = mgr.save(step=2, model=compiled, optimizer=opt)
    payload = torch.load(saved_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert all(not k.startswith("_orig_mod.") for k in payload["model_state_dict"])

    restored_uncompiled = HybridBitMambaEngramModel(cfg.model)
    mgr.load(model=restored_uncompiled)
    for (n1, p1), (n2, p2) in zip(raw_model.named_parameters(), restored_uncompiled.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)

    fresh_raw = HybridBitMambaEngramModel(cfg.model)
    fresh_compiled = torch.compile(
        fresh_raw, backend="aot_eager", fullgraph=False, dynamic=False
    )
    mgr.load(model=fresh_compiled)
    for (n1, p1), (n2, p2) in zip(raw_model.named_parameters(), fresh_raw.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)
