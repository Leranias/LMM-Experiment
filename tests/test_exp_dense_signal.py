"""CPU-only unit tests for Spur C: Denser Training Signals (src/experiments/dense_signal.py).

Verifies all three strictly isolated ablations:
- c1_mtp_t2: strict MTP-2 causality (h_t + e_{t+1} -> y_{t+2}), doc-boundary masking,
  finite gradients under BF16MasterAdamW, fair eval parity, and 0 extra inference bytes.
- c2_mla_value_res: near-zero init parity, <0.001 MB overhead, strict causality, exact
  use_cache=False vs use_cache=True prefill+decode parity, gradient checkpointing safety,
  and per-layer gate diagnostics.
- c3_surprise_loss: 0 extra params/bytes, warmup invariance, post-warmup outlier-capped
  mean-1.0 surprise weights, strict detach(), exact parity between materialized-logits and
  low-VRAM chunked weighted CE paths, and finite BF16MasterAdamW updates.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

from src.config import parse_train_config
from src.experiments.dense_signal import (
    EXPERIMENTS,
    LightweightMTPHead,
    MLACkvResidualGates,
    _C3SurpriseState,
    chunked_weighted_linear_cross_entropy,
    collect_diagnostics_c1_mtp_t2,
    collect_diagnostics_c2_mla_value_res,
    collect_diagnostics_c3_surprise_loss,
    compute_loss_c1_mtp_t2,
    compute_loss_c3_surprise_loss,
    compute_surprise_token_weights,
    get_experiments,
    patch_model_c1_mtp_t2,
    patch_model_c2_mla_value_res,
    patch_model_c3_surprise_loss,
    strip_c1_mtp_for_inference,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.training.low_precision_optim import BF16MasterAdamW

ROOT_DIR = Path(__file__).resolve().parent.parent
P2B_40M_CFG = ROOT_DIR / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"


def _build_tiny_mla_cfg(
    *,
    num_layers: int = 4,
    vocab_size: int = 256,
    embed_dim: int | None = 24,
    hidden_size: int = 48,
    max_seq_len: int = 64,
    warmup_steps: int = 5,
    master_dtype: str = "fp32",
) -> Any:
    raw = yaml.safe_load(P2B_40M_CFG.read_text(encoding="utf-8"))
    raw["precision"]["master_dtype"] = master_dtype
    raw["precision"]["use_autocast"] = False
    raw["precision"]["stochastic_rounding"] = master_dtype == "bf16"
    raw["precision"]["optimizer_state_dtype"] = "int8" if master_dtype == "bf16" else "fp32"
    raw["precision"]["optimizer_state_stochastic_rounding"] = master_dtype == "bf16"
    raw["model"]["vocab_size"] = vocab_size
    raw["model"]["embed_dim"] = embed_dim
    raw["model"]["hidden_size"] = hidden_size
    raw["model"]["num_layers"] = num_layers
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = hidden_size * 2
    raw["model"]["max_seq_len"] = max_seq_len
    raw["model"]["mla"] = {
        "num_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 24,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 12,
    }
    raw["model"]["engram"]["layer_indices"] = [1, num_layers - 1]
    raw["model"]["engram"]["table_size"] = 32
    raw["model"]["engram"]["head_dim"] = 8
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["training"]["device"] = "cpu"
    raw["training"]["optimizer"] = "adamw"
    raw["training"]["warmup_steps"] = warmup_steps
    raw["training"]["use_liger_cross_entropy"] = False
    raw["training"]["torch_compile"] = False
    return parse_train_config(raw)


def _make_tiny_model(
    *,
    seed: int = 123,
    num_layers: int = 4,
    vocab_size: int = 256,
    embed_dim: int | None = 24,
    hidden_size: int = 48,
    warmup_steps: int = 5,
    master_dtype: str = "fp32",
) -> tuple[DummyQwenHybridModel, Any]:
    cfg = _build_tiny_mla_cfg(
        num_layers=num_layers,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        warmup_steps=warmup_steps,
        master_dtype=master_dtype,
    )
    torch.manual_seed(seed)
    model = DummyQwenHybridModel(cfg.model)
    if master_dtype == "bf16":
        model = model.to(dtype=torch.bfloat16)
    return model, cfg


def _build_bf16_optimizer(model: nn.Module, cfg: Any) -> BF16MasterAdamW:
    return BF16MasterAdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        betas=cfg.training.betas,
        weight_decay=cfg.training.weight_decay,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=cfg.precision.optimizer_state_block_size,
        state_stochastic_rounding=True,
        compile_step=False,
    )


# ---------------------------------------------------------------------------
# 0. Registry & Contract Tests
# ---------------------------------------------------------------------------


def test_registry_contract_and_strict_isolation() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"c1_mtp_t2", "c2_mla_value_res", "c3_surprise_loss"}
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    for name, spec in exps.items():
        assert spec.name == name
        assert spec.track == "spur_c"
        assert isinstance(spec.description, str) and len(spec.description) > 10
        assert callable(spec.patch_model)
        assert callable(spec.collect_diagnostics)
        assert spec.build_optimizer is None
        assert spec.needs_logits is False

    assert callable(exps["c1_mtp_t2"].compute_loss)
    assert exps["c2_mla_value_res"].compute_loss is None
    assert callable(exps["c3_surprise_loss"].compute_loss)


# ---------------------------------------------------------------------------
# 1. Ablation C1: c1_mtp_t2 (Lightweight Multi-Token Prediction t+1 & t+2)
# ---------------------------------------------------------------------------


def test_c1_mtp_strict_causality_and_shift_alignment() -> None:
    """Verify h_t + e_{t+1} -> y_{t+2} NEVER leaks token_{t+2} or later tokens."""
    model, cfg = _make_tiny_model(seed=17)
    patch_model_c1_mtp_t2(model, cfg)
    model.train()

    torch.manual_seed(99)
    bsz, seq_len = 2, 16
    ids_a = torch.randint(1, 200, (bsz, seq_len))
    ids_b = ids_a.clone()
    # Perturb token at position k = 10 and beyond
    k = 10
    ids_b[:, k:] = (ids_b[:, k:] + 37) % 200 + 1

    # Capture h_t (post model.norm) and compute MTP hidden representations manually
    _ = model(input_ids=ids_a, labels=ids_a, return_logits=False)
    h_a = model._dense_signal_c1_state.last_norm_hidden.detach().clone()
    model._dense_signal_c1_state.last_norm_hidden = None

    _ = model(input_ids=ids_b, labels=ids_b, return_logits=False)
    h_b = model._dense_signal_c1_state.last_norm_hidden.detach().clone()
    model._dense_signal_c1_state.last_norm_hidden = None

    mtp_head: LightweightMTPHead = model._training_only_mtp_head
    with torch.no_grad():
        mtp_a = mtp_head(h_a[:, :-2, :], model._embed_ids(ids_a[:, 1:-1]))
        mtp_b = mtp_head(h_b[:, :-2, :], model._embed_ids(ids_b[:, 1:-1]))

    # For all t <= k - 2 (predicting y_{t+2} with t+2 <= k):
    # neither h_t (<= k-2) nor e_{t+1} (<= k-1) touches position k!
    assert torch.allclose(mtp_a[:, : k - 1, :], mtp_b[:, : k - 1, :], atol=0.0, rtol=0.0)

    # At position t = k - 1, e_{t+1} == e_k WAS changed -> mtp output MUST change!
    diff_at_k_minus_1 = (mtp_a[:, k - 1, :] - mtp_b[:, k - 1, :]).abs().max().item()
    assert diff_at_k_minus_1 > 1e-4

    # Verify target alignment: changing labels[:, 0] or labels[:, 1] (non-ignored)
    # must NOT alter the MTP-2 loss (only labels[:, 2:] are MTP-2 targets).
    lbl_1 = ids_a.clone()
    lbl_2 = ids_a.clone()
    lbl_2[:, 0] = (lbl_2[:, 0] + 11) % 200 + 1
    lbl_2[:, 1] = (lbl_2[:, 1] + 13) % 200 + 1

    out_1 = model(input_ids=ids_a, labels=lbl_1, return_logits=False)
    loss_1 = compute_loss_c1_mtp_t2(model, {"input_ids": ids_a, "labels": lbl_1}, out_1, step=1)
    mtp_1 = model._dense_signal_c1_state.last_mtp_loss.item()

    out_2 = model(input_ids=ids_a, labels=lbl_2, return_logits=False)
    loss_2 = compute_loss_c1_mtp_t2(model, {"input_ids": ids_a, "labels": lbl_2}, out_2, step=2)
    mtp_2 = model._dense_signal_c1_state.last_mtp_loss.item()

    assert abs(mtp_1 - mtp_2) < 1e-6
    assert torch.isfinite(loss_1) and torch.isfinite(loss_2)

    # Changing labels[:, 2] MUST change MTP-2 loss
    lbl_3 = ids_a.clone()
    lbl_3[:, 2] = (lbl_3[:, 2] + 19) % 200 + 1
    out_3 = model(input_ids=ids_a, labels=lbl_3, return_logits=False)
    _ = compute_loss_c1_mtp_t2(model, {"input_ids": ids_a, "labels": lbl_3}, out_3, step=3)
    mtp_3 = model._dense_signal_c1_state.last_mtp_loss.item()
    assert abs(mtp_1 - mtp_3) > 1e-5


def test_c1_mtp_doc_boundary_masking_and_context_prefix() -> None:
    """Verify cross-document mid-token ignore_index masking and MLA context_ids alignment."""
    model, cfg = _make_tiny_model(seed=21)
    patch_model_c1_mtp_t2(model, cfg)
    model.train()

    torch.manual_seed(7)
    ctx_ids = torch.randint(1, 200, (2, 6))
    inp_ids = torch.randint(1, 200, (2, 12))
    labels = inp_ids.clone()
    # Mark position 5 as ignored (e.g. first token after EOS)
    labels[:, 5] = -100

    # Changing labels[:, 6] when labels[:, 5] == -100 MUST NOT change MTP loss because
    # pair (h_4, e_5) -> y_6 crosses the ignored boundary at position 5!
    labels_mod = labels.clone()
    labels_mod[:, 6] = (labels_mod[:, 6] + 29) % 200 + 1

    out_a = model(input_ids=inp_ids, context_ids=ctx_ids, labels=labels, return_logits=False)
    _ = compute_loss_c1_mtp_t2(
        model,
        {"input_ids": inp_ids, "context_ids": ctx_ids, "labels": labels},
        out_a,
        step=1,
    )
    mtp_a = model._dense_signal_c1_state.last_mtp_loss.item()

    out_b = model(input_ids=inp_ids, context_ids=ctx_ids, labels=labels_mod, return_logits=False)
    _ = compute_loss_c1_mtp_t2(
        model,
        {"input_ids": inp_ids, "context_ids": ctx_ids, "labels": labels_mod},
        out_b,
        step=2,
    )
    mtp_b = model._dense_signal_c1_state.last_mtp_loss.item()
    assert abs(mtp_a - mtp_b) < 1e-6

    # All-ignored MTP-2 targets (labels[:, 2:] == -100 while labels[:, 1] valid) must yield 0 MTP loss
    mtp_all_ign = inp_ids.clone()
    mtp_all_ign[:, 2:] = -100
    out_mtp_ign = model(input_ids=inp_ids, labels=mtp_all_ign, return_logits=False)
    loss_mtp_ign = compute_loss_c1_mtp_t2(
        model, {"input_ids": inp_ids, "labels": mtp_all_ign}, out_mtp_ign, step=3
    )
    assert torch.isfinite(loss_mtp_ign)
    assert model._dense_signal_c1_state.last_mtp_loss.item() == 0.0
    assert torch.allclose(loss_mtp_ign, out_mtp_ign["loss"], atol=1e-6)

    # All-ignored labels under chunked CE must yield finite 0 loss & finite gradients
    model.set_chunked_cross_entropy(True, chunk_size=16)
    all_ignored = torch.full_like(inp_ids, -100)
    out_ign = model(input_ids=inp_ids, labels=all_ignored, return_logits=False)
    loss_ign = compute_loss_c1_mtp_t2(
        model, {"input_ids": inp_ids, "labels": all_ignored}, out_ign, step=4
    )
    assert torch.isfinite(loss_ign)
    loss_ign.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_c1_mtp_zero_inference_bytes_eval_parity_and_bf16_step() -> None:
    """Verify 0 extra inference bytes, bit-exact eval parity, and BF16MasterAdamW updates."""
    base_model, cfg = _make_tiny_model(seed=42, master_dtype="bf16")
    mtp_model = copy.deepcopy(base_model)
    base_keys = set(base_model.state_dict().keys())

    meta = patch_model_c1_mtp_t2(mtp_model, cfg)
    assert meta["extra_inference_bytes"] == 0
    assert meta["training_only_params"] > 0

    # Every submodule of the MTP head must be explicitly flagged training-only
    mtp_head = mtp_model._training_only_mtp_head
    for sub in mtp_head.modules():
        assert getattr(sub, "training_only_for_inference", False) is True
        assert getattr(sub, "_is_training_only", False) is True
    assert mtp_head.packed_inference_bytes() == 0

    # Fair eval parity: eval() logits & t+1 loss must be bit-exact identical to baseline
    ids = torch.randint(1, 200, (2, 16))
    base_model.eval()
    mtp_model.eval()
    with torch.no_grad():
        base_eval = base_model(input_ids=ids, labels=ids, return_logits=True)
        mtp_eval = mtp_model(input_ids=ids, labels=ids, return_logits=True)
    assert torch.equal(base_eval["logits"], mtp_eval["logits"])
    assert torch.equal(base_eval["loss"], mtp_eval["loss"])
    assert mtp_model._dense_signal_c1_state.last_norm_hidden is None

    # Training step with BF16MasterAdamW (int8 + SR + m_sr)
    mtp_model.train()
    opt = _build_bf16_optimizer(mtp_model, cfg)
    opt.zero_grad(set_to_none=True)
    base_out = mtp_model(input_ids=ids, labels=ids, return_logits=False)
    loss = compute_loss_c1_mtp_t2(mtp_model, {"input_ids": ids, "labels": ids}, base_out, step=1)
    assert torch.isfinite(loss) and loss.item() > base_out["loss"].item()
    assert mtp_model._dense_signal_c1_state.last_norm_hidden is None

    loss.backward()
    for name, p in mtp_head.named_parameters():
        assert p.grad is not None, f"Missing gradient on MTP param {name}"
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0
    assert mtp_model.embed_tokens.weight.grad is not None
    assert torch.isfinite(mtp_model.embed_tokens.weight.grad).all()
    opt.step()

    diag = collect_diagnostics_c1_mtp_t2(mtp_model)
    assert diag["c1_extra_inference_bytes"] == 0.0
    assert diag["c1_mtp_loss_last"] > 0.0
    assert diag["c1_mtp_loss_ema"] > 0.0
    assert diag["c1_mtp_to_base_ratio"] > 0.0

    # Stripping training-only head restores exact baseline state_dict keys (0 extra bytes)
    strip_c1_mtp_for_inference(mtp_model)
    assert set(mtp_model.state_dict().keys()) == base_keys


# ---------------------------------------------------------------------------
# 2. Ablation C2: c2_mla_value_res (MLA Compressed Latent c_kv Shortcut)
# ---------------------------------------------------------------------------


def test_c2_mla_value_res_init_budget_and_causality() -> None:
    """Verify <0.001 MB overhead, near-zero init parity, and strict causality."""
    base_model, cfg = _make_tiny_model(seed=33, num_layers=12, hidden_size=32, embed_dim=16)
    res_model = copy.deepcopy(base_model)
    meta = patch_model_c2_mla_value_res(res_model, cfg)

    assert meta["source_layer"] == 0
    assert meta["target_layers"] == list(range(1, 12))
    assert meta["extra_params"] == 11
    assert meta["extra_inference_bytes_bf16"] == 22
    assert meta["extra_inference_mb_bf16"] < 0.001

    # When init_bias is very negative (alpha -> 0), output must match baseline identically
    zero_model = copy.deepcopy(base_model)
    patch_model_c2_mla_value_res(zero_model, cfg, init_bias=-30.0)
    ids = torch.randint(1, 200, (2, 12))
    base_model.eval()
    zero_model.eval()
    with torch.no_grad():
        out_base = base_model(input_ids=ids, return_logits=True)["logits"]
        out_zero = zero_model(input_ids=ids, return_logits=True)["logits"]
    assert torch.allclose(out_base, out_zero, atol=1e-6, rtol=1e-5)

    # Strict causality with LARGE active gates (alpha ~= 0.62)
    with torch.no_grad():
        res_model.mla_value_res_gates.gate_logits.fill_(0.5)
    res_model.eval()
    ids_mod = ids.clone()
    cut = 7
    ids_mod[:, cut:] = (ids_mod[:, cut:] + 41) % 200 + 1
    with torch.no_grad():
        logits_a = res_model(input_ids=ids, return_logits=True)["logits"]
        logits_b = res_model(input_ids=ids_mod, return_logits=True)["logits"]
    assert torch.allclose(logits_a[:, :cut, :], logits_b[:, :cut, :], atol=1e-6, rtol=1e-5)
    assert (logits_a[:, cut:, :] - logits_b[:, cut:, :]).abs().max().item() > 1e-4


def test_c2_mla_value_res_use_cache_exact_parity_and_generate() -> None:
    """Verify c_kv residual hook safety & exact numerical parity under use_cache=False vs True."""
    model, cfg = _make_tiny_model(seed=55, num_layers=4)
    patch_model_c2_mla_value_res(model, cfg)
    gates: MLACkvResidualGates = model.mla_value_res_gates
    # Set strong, distinct per-layer gates so mixing is strongly active across every layer
    with torch.no_grad():
        gates.gate_logits.copy_(torch.tensor([0.25, 0.45, 0.65], dtype=gates.gate_logits.dtype))

    model.eval()
    torch.manual_seed(12)
    full_ids = torch.randint(1, 200, (2, 14))
    prefill_len = 8

    with torch.no_grad():
        uncached_logits = model(input_ids=full_ids, return_logits=True)["logits"]
        assert model._dense_signal_c2_state.c_kv_0 is None

        # Prefill + step-by-step incremental decode with compressed MLA KV cache
        prefill_logits, kv_caches, eng_caches = model.forward_with_kv_cache(
            step_input_ids=full_ids[:, :prefill_len],
            full_input_ids=full_ids[:, :prefill_len],
            kv_caches=None,
            engram_caches=None,
        )
        assert model._dense_signal_c2_state.c_kv_0 is None

        step_logits_list = [prefill_logits]
        for pos in range(prefill_len, full_ids.shape[1]):
            step_out, kv_caches, eng_caches = model.forward_with_kv_cache(
                step_input_ids=full_ids[:, pos : pos + 1],
                full_input_ids=full_ids[:, : pos + 1],
                kv_caches=kv_caches,
                engram_caches=eng_caches,
            )
            assert model._dense_signal_c2_state.c_kv_0 is None
            step_logits_list.append(step_out)

        cached_logits = torch.cat(step_logits_list, dim=1)

    # Quantized MLA + LowRankBitLinear has discrete 8-bit activation rounding (matches test_mla tolerance)
    max_diff = (uncached_logits - cached_logits).abs().max().item()
    assert max_diff < 3e-3, f"Cached vs uncached quantized MLA c_kv residual mismatch: {max_diff}"

    # Verify generate() greedy parity for use_cache=True vs use_cache=False
    prompt = full_ids[:1, :6]
    gen_cached = model.generate(prompt, max_new_tokens=5, temperature=0.0, use_cache=True)
    gen_uncached = model.generate(prompt, max_new_tokens=5, temperature=0.0, use_cache=False)
    assert torch.equal(gen_cached, gen_uncached)

    # Exact IEEE-754 parity (< 1e-5) when discrete 8-bit activation rounding is disabled
    fp_raw = yaml.safe_load(P2B_40M_CFG.read_text(encoding="utf-8"))
    fp_raw["precision"]["master_dtype"] = "fp32"
    fp_raw["precision"]["use_autocast"] = False
    fp_raw["precision"]["stochastic_rounding"] = False
    fp_raw["precision"]["optimizer_state_dtype"] = "fp32"
    fp_raw["precision"]["optimizer_state_stochastic_rounding"] = False
    fp_raw["model"]["vocab_size"] = 256
    fp_raw["model"]["embed_dim"] = 24
    fp_raw["model"]["hidden_size"] = 48
    fp_raw["model"]["num_layers"] = 4
    fp_raw["model"]["num_heads"] = 4
    fp_raw["model"]["num_kv_heads"] = 4
    fp_raw["model"]["intermediate_size"] = 96
    fp_raw["model"]["max_seq_len"] = 64
    fp_raw["model"]["mla"] = {
        "num_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 24,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4,
        "v_head_dim": 12,
    }
    fp_raw["model"]["bitlinear"]["enabled"] = False
    fp_raw["model"]["bitlinear"]["mode"] = "none"
    fp_raw["model"]["bitlinear"]["edge_blocks_quant_mode"] = None
    fp_raw["model"]["engram"]["layer_indices"] = [1, 3]
    fp_raw["model"]["engram"]["table_size"] = 32
    fp_raw["model"]["engram"]["head_dim"] = 8
    fp_raw["data"]["context_len"] = 8
    fp_raw["data"]["target_len"] = 16
    fp_raw["training"]["device"] = "cpu"
    fp_raw["training"]["optimizer"] = "adamw"
    fp_cfg = parse_train_config(fp_raw)
    torch.manual_seed(56)
    fp_model = DummyQwenHybridModel(fp_cfg.model)
    patch_model_c2_mla_value_res(fp_model, fp_cfg)
    with torch.no_grad():
        fp_model.mla_value_res_gates.gate_logits.copy_(torch.tensor([0.25, 0.45, 0.65]))
    fp_model.eval()
    with torch.no_grad():
        fp_uncached = fp_model(input_ids=full_ids, return_logits=True)["logits"]
        fp_pre, fp_kv, fp_eng = fp_model.forward_with_kv_cache(
            full_ids[:, :prefill_len], full_ids[:, :prefill_len]
        )
        fp_steps = [fp_pre]
        for pos in range(prefill_len, full_ids.shape[1]):
            st, fp_kv, fp_eng = fp_model.forward_with_kv_cache(
                full_ids[:, pos : pos + 1], full_ids[:, : pos + 1], fp_kv, fp_eng
            )
            fp_steps.append(st)
        fp_cached = torch.cat(fp_steps, dim=1)
    assert torch.allclose(fp_uncached, fp_cached, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ckpt_mode", ["off", "full", "half"])
def test_c2_mla_value_res_gradients_checkpointing_and_bf16(ckpt_mode: str) -> None:
    """Verify finite non-zero gate gradients under uncheckpointed & checkpointed BF16 training."""
    model, cfg = _make_tiny_model(seed=61, num_layers=4, master_dtype="bf16")
    patch_model_c2_mla_value_res(model, cfg)
    if ckpt_mode == "full":
        model.set_gradient_checkpointing(True, ratio=1.0)
    elif ckpt_mode == "half":
        model.set_gradient_checkpointing(True, ratio=0.5)
    else:
        model.set_gradient_checkpointing(False)

    model.train()
    opt = _build_bf16_optimizer(model, cfg)
    ids = torch.randint(1, 200, (2, 16))

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=ids, labels=ids, return_logits=False)
        loss = out["loss"]
        assert torch.isfinite(loss)
        loss.backward()

        g_grad = model.mla_value_res_gates.gate_logits.grad
        assert g_grad is not None
        assert torch.isfinite(g_grad).all()
        assert g_grad.abs().sum().item() > 0.0

        # Layer 0 w_dkv must also receive finite gradients
        l0_dkv_grad = model.layers[0].attn.w_dkv.weight.grad
        assert l0_dkv_grad is not None and torch.isfinite(l0_dkv_grad).all()
        opt.step()

    diag = collect_diagnostics_c2_mla_value_res(model)
    assert diag["c2_extra_inference_bytes"] == 6.0  # 3 deeper layers * 2B
    assert 0.0 < diag["c2_gate_mean"] < 1.0
    for layer_idx in (1, 2, 3):
        assert f"c2_gate_l{layer_idx}" in diag
        assert 0.0 < diag[f"c2_gate_l{layer_idx}"] < 1.0


# ---------------------------------------------------------------------------
# 3. Ablation C3: c3_surprise_loss (Online Info-Density / Surprise-Weighted CE)
# ---------------------------------------------------------------------------


def test_c3_surprise_weights_outlier_cap_mean_norm_and_monotonicity() -> None:
    """Verify outlier capping at q95, exact mean=1.0, detach(), and higher weight on hard tokens."""
    state = _C3SurpriseState(
        gamma=0.35, w_min=0.5, w_max=2.0, outlier_quantile=0.95, ema_decay=0.98, warmup_steps=0
    )
    # 1 ignored + 37 normal/hard tokens + 3 extreme irreducible noise outliers (>95th pct)
    normal_vals = torch.linspace(0.5, 9.5, 37)
    nll = torch.cat(
        [
            torch.tensor([0.3], dtype=torch.float32),  # index 0: ignored
            normal_vals,
            torch.tensor([60.0, 90.0, 140.0], dtype=torch.float32),  # top 3 outliers (7.5%)
        ]
    ).requires_grad_(True)
    valid = torch.ones_like(nll, dtype=torch.bool)
    valid[0] = False  # Ignored position

    w = compute_surprise_token_weights(nll, valid, state)
    assert not w.requires_grad
    assert w[0].item() == 0.0

    w_valid = w[valid]
    assert abs(w_valid.mean().item() - 1.0) < 1e-5
    # Hard factual tokens get strictly more weight than easy filler tokens
    assert w[37].item() > w[2].item()
    # Extreme outliers strictly above q95 (90.0 and 140.0) are capped to the exact same weight
    assert abs(w[-2].item() - w[-1].item()) < 1e-6
    assert w_valid.max().item() <= 2.5
    assert state.last_frac_clipped is not None and state.last_frac_clipped.item() > 0.0


def test_c3_chunked_weighted_ce_exact_parity_with_full_logits() -> None:
    """Verify ChunkedWeightedLinearCrossEntropyFn matches full FP32 weighted CE & gradients."""
    torch.manual_seed(77)
    n_tok, dim, vocab = 29, 24, 131
    h_ref = torch.randn(n_tok, dim, requires_grad=True)
    w_ref = torch.randn(vocab, dim, requires_grad=True)
    b_ref = torch.randn(vocab, requires_grad=True)
    labels = torch.randint(0, vocab, (n_tok,))
    labels[3] = -100
    labels[17] = -100
    weights = torch.rand(n_tok) * 1.5 + 0.5
    weights[3] = 0.0
    weights[17] = 0.0

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    b_chk = b_ref.detach().clone().requires_grad_(True)

    # Reference full FP32 weighted CE
    logits = torch.nn.functional.linear(h_ref, w_ref, b_ref)
    per_tok = torch.nn.functional.cross_entropy(logits, labels, reduction="none", ignore_index=-100)
    mask = (labels != -100).float()
    loss_ref = (per_tok * weights * mask).sum() / (weights * mask).sum()
    loss_ref.backward()

    # Chunked weighted CE with non-divisible chunk_size=7
    loss_chk = chunked_weighted_linear_cross_entropy(
        h_chk, w_chk, labels, weights, chunk_size=7, ignore_index=-100, bias=b_chk
    )
    loss_chk.backward()

    assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_chk.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b_chk.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


def test_c3_surprise_loss_warmup_parity_and_end_to_end_bf16() -> None:
    """Verify 0 extra bytes, warmup invariance, chunked==logits parity, and BF16 training."""
    base_model, cfg = _make_tiny_model(seed=88, warmup_steps=3)
    # Give embeddings realistic non-trivial scale so per-token CE losses have real variance
    with torch.no_grad():
        base_model.embed_tokens.weight.mul_(12.0)
    m_logits = copy.deepcopy(base_model)
    m_chunk = copy.deepcopy(base_model)

    meta = patch_model_c3_surprise_loss(m_logits, cfg)
    patch_model_c3_surprise_loss(m_chunk, cfg)
    assert meta["extra_params"] == 0
    assert meta["extra_inference_bytes"] == 0
    assert set(m_logits.state_dict().keys()) == set(base_model.state_dict().keys())
    assert sum(p.numel() for p in m_logits.parameters()) == sum(
        p.numel() for p in base_model.parameters()
    )

    torch.manual_seed(101)
    ids = torch.randint(1, 200, (2, 18))
    labels = ids.clone()
    labels[:, 7] = -100
    batch = {"input_ids": ids, "labels": labels}

    m_logits.train()
    m_chunk.train()

    # Steps 1..3 (warmup): MUST match unweighted base_out["loss"] bit-identically
    for step in (1, 2, 3):
        out_l = m_logits(input_ids=ids, labels=labels, return_logits=True)
        out_c = m_chunk(input_ids=ids, labels=labels, return_logits=False)
        loss_l = compute_loss_c3_surprise_loss(m_logits, batch, out_l, step=step)
        loss_c = compute_loss_c3_surprise_loss(m_chunk, batch, out_c, step=step)
        assert torch.allclose(loss_l, out_l["loss"], atol=0.0, rtol=0.0)
        assert torch.allclose(loss_c, out_c["loss"], atol=0.0, rtol=0.0)
        assert collect_diagnostics_c3_surprise_loss(m_chunk)["c3_active"] == 0.0

    # Step 4 (post-warmup): materialized-logits path vs chunked path MUST match in loss & grads!
    m_logits.zero_grad(set_to_none=True)
    m_chunk.zero_grad(set_to_none=True)
    m_chunk.chunked_ce_chunk_size = 7  # Force multiple chunks including partial tail chunk

    out_l = m_logits(input_ids=ids, labels=labels, return_logits=True)
    loss_l = compute_loss_c3_surprise_loss(m_logits, batch, out_l, step=4)
    loss_l.backward()

    out_c = m_chunk(input_ids=ids, labels=labels, return_logits=False)
    loss_c = compute_loss_c3_surprise_loss(m_chunk, batch, out_c, step=4)
    loss_c.backward()

    assert torch.allclose(loss_c, loss_l, atol=1e-5, rtol=1e-5)
    assert abs(loss_c.item() - out_c["loss"].item()) > 1e-4  # Reweighting genuinely changes loss
    for (n1, p1), (n2, p2) in zip(m_logits.named_parameters(), m_chunk.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch on {n1}"

    diag = collect_diagnostics_c3_surprise_loss(m_chunk)
    assert diag["c3_active"] == 1.0
    assert diag["c3_extra_inference_bytes"] == 0.0
    assert abs(diag["c3_weight_mean"] - 1.0) < 1e-5
    assert diag["c3_weight_std"] > 0.0
    assert diag["c3_ema_loss"] > 0.0
    assert m_chunk._dense_signal_c3_state.last_lm_input is None

    # Eval fairness: unweighted loss bit-exact with baseline
    base_model.eval()
    m_chunk.eval()
    with torch.no_grad():
        ev_base = base_model(input_ids=ids, labels=labels, return_logits=True)
        ev_c3 = m_chunk(input_ids=ids, labels=labels, return_logits=True)
    assert torch.equal(ev_base["logits"], ev_c3["logits"])
    assert torch.equal(ev_base["loss"], ev_c3["loss"])

    # End-to-end BF16MasterAdamW step + all-ignored safety
    bf16_model, bf16_cfg = _make_tiny_model(seed=91, warmup_steps=0, master_dtype="bf16")
    patch_model_c3_surprise_loss(bf16_model, bf16_cfg)
    bf16_model.train()
    opt = _build_bf16_optimizer(bf16_model, bf16_cfg)
    opt.zero_grad(set_to_none=True)
    out_bf16 = bf16_model(input_ids=ids, labels=labels, return_logits=False)
    loss_bf16 = compute_loss_c3_surprise_loss(bf16_model, batch, out_bf16, step=1)
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()
    for p in bf16_model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    opt.step()

    # All-ignored labels under chunked CE must remain finite
    bf16_model.set_chunked_cross_entropy(True, chunk_size=16)
    opt.zero_grad(set_to_none=True)
    all_ign = torch.full_like(ids, -100)
    out_ign = bf16_model(input_ids=ids, labels=all_ign, return_logits=False)
    loss_ign = compute_loss_c3_surprise_loss(
        bf16_model, {"input_ids": ids, "labels": all_ign}, out_ign, step=2
    )
    assert torch.isfinite(loss_ign)
    loss_ign.backward()
    for p in bf16_model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_c3_surprise_weights_strict_detach_no_second_order_leak() -> None:
    """Verify gradients match constant-weight weighted CE (no gradient flows through w_i)."""
    model, cfg = _make_tiny_model(seed=105, warmup_steps=0)
    with torch.no_grad():
        model.embed_tokens.weight.mul_(10.0)
    ref_model = copy.deepcopy(model)
    patch_model_c3_surprise_loss(model, cfg)

    ids = torch.randint(1, 200, (2, 16))
    labels = ids.clone()
    batch = {"input_ids": ids, "labels": labels}

    model.train()
    out = model(input_ids=ids, labels=labels, return_logits=True)
    loss = compute_loss_c3_surprise_loss(model, batch, out, step=1)
    loss.backward()

    # Recompute exact frozen weights externally and verify identical gradients
    ref_model.train()
    ref_out = ref_model(input_ids=ids, labels=labels, return_logits=True)
    shift_logits = ref_out["logits"][:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous().view(-1)
    nll = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]).float(),
        shift_labels,
        reduction="none",
        ignore_index=-100,
    )
    tmp_state = _C3SurpriseState(warmup_steps=0)
    frozen_w = compute_surprise_token_weights(nll.detach(), shift_labels != -100, tmp_state)
    ref_loss = (nll * frozen_w).sum() / frozen_w.sum()
    ref_loss.backward()

    assert torch.allclose(loss, ref_loss, atol=1e-6, rtol=1e-6)
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), ref_model.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Detach leak on {n1}"


def test_c1_and_c3_work_without_factorized_embeddings() -> None:
    """Verify C1 and C3 also work cleanly when embed_dim == hidden_size (embed_out_proj=None)."""
    m1, cfg = _make_tiny_model(seed=121, embed_dim=None, hidden_size=48, warmup_steps=0)
    assert m1.embed_out_proj is None
    m3 = copy.deepcopy(m1)
    patch_model_c1_mtp_t2(m1, cfg)
    patch_model_c3_surprise_loss(m3, cfg)

    ids = torch.randint(1, 200, (2, 14))
    batch = {"input_ids": ids, "labels": ids}

    m1.train()
    o1 = m1(input_ids=ids, labels=ids, return_logits=False)
    l1 = compute_loss_c1_mtp_t2(m1, batch, o1, step=1)
    assert torch.isfinite(l1)
    l1.backward()

    m3.train()
    o3 = m3(input_ids=ids, labels=ids, return_logits=False)
    l3 = compute_loss_c3_surprise_loss(m3, batch, o3, step=1)
    assert torch.isfinite(l3)
    l3.backward()


def test_c2_mla_value_res_fused_in_norm_unwrap_safety() -> None:
    """Verify w_ukv pre-hook routes fused_in_norm through kv_norm so c_kv_0 mixing still fires."""
    model, cfg = _make_tiny_model(seed=133, num_layers=3)
    patch_model_c2_mla_value_res(model, cfg)
    with torch.no_grad():
        model.mla_value_res_gates.gate_logits.fill_(0.5)

    # Simulate layer 0 calling w_ukv with fused_in_norm=kv_norm (as on CUDA fast_ternary_autograd)
    attn0 = model.layers[0].attn
    attn1 = model.layers[1].attn
    dkv0 = torch.randn(2, 6, attn0.kv_lora_rank)
    dkv1 = torch.randn(2, 6, attn1.kv_lora_rank)

    called_kwargs: list[Any] = []
    orig_fwd0 = attn0.w_ukv.forward
    orig_fwd1 = attn1.w_ukv.forward

    def _spy0(x: torch.Tensor, **kw: Any) -> torch.Tensor:
        called_kwargs.append((0, kw.get("fused_in_norm", None), x.detach().clone()))
        return orig_fwd0(x)

    def _spy1(x: torch.Tensor, **kw: Any) -> torch.Tensor:
        called_kwargs.append((1, kw.get("fused_in_norm", None), x.detach().clone()))
        return orig_fwd1(x)

    attn0.w_ukv.forward = _spy0  # type: ignore[method-assign]
    attn1.w_ukv.forward = _spy1  # type: ignore[method-assign]

    with torch.no_grad():
        _ = attn0.w_ukv(dkv0, fused_in_norm=attn0.kv_norm)
        _ = attn1.w_ukv(dkv1, fused_in_norm=attn1.kv_norm)

    assert called_kwargs[0][1] is None
    assert called_kwargs[1][1] is None
    c0_seen = called_kwargs[0][2]
    c1_mixed = called_kwargs[1][2]
    # Verify c1_mixed actually contains c0_seen mixed in via alpha_0
    with torch.no_grad():
        raw_c1 = torch.nn.functional.rms_norm(
            dkv1, (dkv1.shape[-1],), attn1.kv_norm.weight, attn1.kv_norm.eps
        )
        alpha = model.mla_value_res_gates.alpha_for(0)
        expected = (1.0 - alpha) * raw_c1 + alpha * c0_seen
    assert torch.allclose(c1_mixed, expected, atol=1e-6, rtol=1e-6)


def test_full_40m_config_meta_patch_and_inference_byte_audit() -> None:
    """Verify all 3 Spur C ablations patch the full 40M config cleanly on meta device."""
    from src.config import load_train_config

    cfg = load_train_config(P2B_40M_CFG)
    exps = get_experiments()

    with torch.device("meta"):
        base_m = DummyQwenHybridModel(cfg.model)
    base_params = sum(p.numel() for p in base_m.parameters())

    # C1: training-only MTP head flagged for 0 extra inference bytes
    with torch.device("meta"):
        m1 = DummyQwenHybridModel(cfg.model)
        meta1 = exps["c1_mtp_t2"].patch_model(m1, cfg)
    assert meta1["extra_inference_bytes"] == 0
    assert meta1["training_only_params"] == 1_312_256
    assert m1._training_only_mtp_head.training_only_for_inference is True
    infer_params_c1 = sum(
        p.numel()
        for name, p in m1.named_parameters()
        if not name.startswith("_training_only_mtp_head.")
    )
    assert infer_params_c1 == base_params

    # C2: 11 scalar gates = 22 B in BF16 (0.000021 MiB << 0.001 MiB)
    with torch.device("meta"):
        m2 = DummyQwenHybridModel(cfg.model)
        meta2 = exps["c2_mla_value_res"].patch_model(m2, cfg)
    assert meta2["extra_params"] == 11
    assert meta2["extra_inference_bytes_bf16"] == 22
    assert meta2["extra_inference_mb_bf16"] < 0.001
    assert sum(p.numel() for p in m2.parameters()) == base_params + 11

    # C3: strictly 0 extra parameters & 0 extra inference bytes
    with torch.device("meta"):
        m3 = DummyQwenHybridModel(cfg.model)
        meta3 = exps["c3_surprise_loss"].patch_model(m3, cfg)
    assert meta3["extra_params"] == 0
    assert meta3["extra_inference_bytes"] == 0
    assert sum(p.numel() for p in m3.parameters()) == base_params


