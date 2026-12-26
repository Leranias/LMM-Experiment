"""CPU-only unit tests for Spur E2 Token-Value Multiplier ablations (src/experiments/token_jepa.py).

Verifies:
- ExperimentSpec contract compatibility (`needs_logits=False`, registry, strict isolation)
- Exact mathematical parity + FP64 autograd gradcheck for `ChunkedSelfDistillCEKLFn`
- Strict causality (future tokens never leak into `h_mid`, `h_norm`, or `P(h_t)`)
- Strict stop-grad on teacher/readout head (E2A) and future targets (E2B)
- EOS & `ignore_index` document-boundary safety for packed windows & short fact biographies
- VICReg anti-collapse behavior (variance hinge + covariance penalty + Shannon effective rank)
- 0 extra inference bytes (E2A adds 0 params; E2B marks predictor `training_only_for_inference=True`
  and `strip_training_only_modules` restores bit-exact baseline `state_dict` & inference)
- End-to-end BF16 + SR + int8_mSR `BF16MasterAdamW` + `chunked_cross_entropy` training steps on CPU
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn.functional as F

from src.config import BitLinearConfig, EngramConfig, MLAConfig, MambaAdapterConfig, ModelConfig
from src.data.streaming import build_packed_pretrain_labels
from src.experiments.token_jepa import (
    CausalJEPAPredictor,
    EXPERIMENTS,
    build_causal_jepa_targets,
    chunked_self_distill_ce_kl,
    compute_document_ids,
    compute_shannon_effective_rank_from_cov,
    compute_vicreg_jepa_loss,
    get_experiments,
    patch_model_e2a_self_distill_deep,
    patch_model_e2b_latent_jepa,
    strip_training_only_modules,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.training.low_precision_optim import BF16MasterAdamW


def _make_tiny_mla_model(
    *,
    vocab_size: int = 128,
    embed_dim: int | None = 24,
    hidden_size: int = 48,
    num_layers: int = 4,
    tie_word_embeddings: bool = True,
    engram_enabled: bool = True,
    seed: int = 7,
) -> DummyQwenHybridModel:
    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=96,
        max_seq_len=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=tie_word_embeddings,
        backend="mla",
        mla=MLAConfig(
            num_heads=4,
            kv_lora_rank=16,
            q_lora_rank=24,
            qk_nope_head_dim=8,
            qk_rope_head_dim=4,
            v_head_dim=12,
        ),
        bitlinear=BitLinearConfig(
            enabled=True,
            mode="lowrank_bitlinear",
            target_bits=0.5,
            edge_blocks_quant_mode="bitlinear",
            eps=1e-5,
        ),
        engram=EngramConfig(
            enabled=engram_enabled,
            layer_indices=(1, num_layers - 1) if engram_enabled else (),
            table_size=32,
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
    return DummyQwenHybridModel(cfg)


def _count_inference_params(model: torch.nn.Module) -> int:
    """Count unique non-training-only parameters (matching harness iso-byte accounting)."""
    seen: set[int] = set()
    total = 0

    def _walk(mod: torch.nn.Module) -> None:
        nonlocal total
        if getattr(mod, "training_only_for_inference", False) or getattr(
            mod, "_is_training_only", False
        ):
            return
        for p in mod.parameters(recurse=False):
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += int(p.numel())
        for child in mod.children():
            _walk(child)

    _walk(model)
    return total


# ---------------------------------------------------------------------------
# 1. Registry, Contract & Isolation
# ---------------------------------------------------------------------------


def test_registry_and_contract_compatibility() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"e2a_self_distill_deep", "e2b_latent_jepa"}
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    for name, spec in exps.items():
        assert spec.name == name
        assert spec.track == "spur_e"
        assert isinstance(spec.description, str) and len(spec.description) > 10
        assert callable(spec.patch_model)
        assert spec.build_optimizer is None
        assert callable(spec.compute_loss)
        assert callable(spec.collect_diagnostics)
        assert spec.needs_logits is False


def test_strict_isolation_no_cross_contamination() -> None:
    m_e2a = _make_tiny_mla_model()
    exps = get_experiments()
    exps["e2a_self_distill_deep"].patch_model(m_e2a, None)
    assert hasattr(m_e2a, "_e2a_state")
    assert not hasattr(m_e2a, "_e2b_state")
    assert not hasattr(m_e2a, "_train_only_jepa_predictor")

    m_e2b = _make_tiny_mla_model()
    exps["e2b_latent_jepa"].patch_model(m_e2b, None)
    assert hasattr(m_e2b, "_e2b_state")
    assert hasattr(m_e2b, "_train_only_jepa_predictor")
    assert not hasattr(m_e2b, "_e2a_state")


# ---------------------------------------------------------------------------
# 2. ChunkedSelfDistillCEKLFn: Numerical Parity, Gradcheck & Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 64])
@pytest.mark.parametrize("with_bias", [False, True])
def test_chunked_self_distill_ce_kl_matches_dense_reference(
    chunk_size: int,
    with_bias: bool,
) -> None:
    torch.manual_seed(123)
    n_tok, dim, vocab = 13, 16, 53
    temp = 2.0
    w_ce = 0.15
    w_kl = 0.25

    s_ref = torch.randn(n_tok, dim, dtype=torch.float32, requires_grad=True)
    t_ref = torch.randn(n_tok, dim, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, dim, dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn(vocab, dtype=torch.float32, requires_grad=True) if with_bias else None

    labels = torch.randint(0, vocab, (n_tok,), dtype=torch.long)
    labels[0] = -100
    labels[5] = -100
    labels[12] = -100

    # Dense FP32 reference (teacher & lm_head detached)
    s_logits = F.linear(s_ref, w_ref.detach(), b_ref.detach() if b_ref is not None else None)
    t_logits = F.linear(
        t_ref.detach(), w_ref.detach(), b_ref.detach() if b_ref is not None else None
    )
    valid = labels != -100
    ce_ref = F.cross_entropy(s_logits, labels, ignore_index=-100, reduction="mean")
    p_t = F.softmax(t_logits[valid] / temp, dim=-1)
    log_p_t = F.log_softmax(t_logits[valid] / temp, dim=-1)
    log_q_s = F.log_softmax(s_logits[valid] / temp, dim=-1)
    kl_ref = (p_t * (log_p_t - log_q_s)).sum(dim=-1).mean()
    total_ref = w_ce * ce_ref + w_kl * (temp * temp) * kl_ref
    total_ref.backward()

    # Chunked autograd implementation
    s_chk = s_ref.detach().clone().requires_grad_(True)
    t_chk = t_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    b_chk = b_ref.detach().clone().requires_grad_(True) if b_ref is not None else None

    total_chk, ce_chk, kl_chk = chunked_self_distill_ce_kl(
        s_chk,
        t_chk,
        w_chk,
        labels,
        lm_bias=b_chk,
        temperature=temp,
        ce_weight=w_ce,
        kl_weight=w_kl,
        chunk_size=chunk_size,
        ignore_index=-100,
    )
    total_chk.backward()

    assert torch.allclose(total_chk, total_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ce_chk, ce_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(kl_chk, kl_ref.detach(), atol=1e-5, rtol=1e-5)
    assert s_chk.grad is not None and s_ref.grad is not None
    assert torch.allclose(s_chk.grad, s_ref.grad, atol=1e-5, rtol=1e-5)
    # Ignored rows must have exact 0 gradient
    assert torch.all(s_chk.grad[~valid] == 0.0)
    # Teacher and readout head must NEVER receive gradients
    assert t_chk.grad is None
    assert w_chk.grad is None
    if b_chk is not None:
        assert b_chk.grad is None


def test_chunked_self_distill_ce_kl_fp64_gradcheck_and_edge_cases() -> None:
    torch.manual_seed(99)
    n_tok, dim, vocab = 5, 6, 11
    s = torch.randn(n_tok, dim, dtype=torch.float64, requires_grad=True)
    t = torch.randn(n_tok, dim, dtype=torch.float64)
    w = torch.randn(vocab, dim, dtype=torch.float64)
    b = torch.randn(vocab, dtype=torch.float64)
    labels = torch.tensor([1, -100, 4, 9, 2], dtype=torch.long)

    def _fn(student_in: torch.Tensor) -> torch.Tensor:
        loss, _, _ = chunked_self_distill_ce_kl(
            student_in,
            t,
            w,
            labels,
            lm_bias=b,
            temperature=2.0,
            ce_weight=0.15,
            kl_weight=0.25,
            chunk_size=2,
            ignore_index=-100,
        )
        return loss

    assert torch.autograd.gradcheck(_fn, (s,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # All-ignored edge case -> exact 0 loss & 0 grad (no NaN)
    s_all_ign = torch.randn(4, dim, dtype=torch.float32, requires_grad=True)
    all_ign = torch.full((4,), -100, dtype=torch.long)
    loss_ign, ce_ign, kl_ign = chunked_self_distill_ce_kl(
        s_all_ign,
        t[:4].float(),
        w.float(),
        all_ign,
        chunk_size=2,
    )
    loss_ign.backward()
    assert float(loss_ign.item()) == 0.0
    assert float(ce_ign.item()) == 0.0
    assert float(kl_ign.item()) == 0.0
    assert s_all_ign.grad is not None and torch.all(s_all_ign.grad == 0.0)

    # Zero-weight edge case -> exact 0 loss & 0 grad
    s_zero = torch.randn(4, dim, dtype=torch.float32, requires_grad=True)
    loss_z, _, _ = chunked_self_distill_ce_kl(
        s_zero,
        t[:4].float(),
        w.float(),
        torch.tensor([0, 1, 2, 3]),
        ce_weight=0.0,
        kl_weight=0.0,
        chunk_size=2,
    )
    loss_z.backward()
    assert float(loss_z.item()) == 0.0
    assert s_zero.grad is not None and torch.all(s_zero.grad == 0.0)


# ---------------------------------------------------------------------------
# 3. E2A Self-Distill Deep: 0 Inference Bytes, Gradient Isolation, Causality, BF16 Step
# ---------------------------------------------------------------------------


def test_e2a_zero_extra_params_and_detached_head_isolation() -> None:
    # Untied lm_head verifies lm_head.weight receives strictly 0 gradient from aux exit
    model = _make_tiny_mla_model(num_layers=4, tie_word_embeddings=False)
    base_keys = list(model.state_dict().keys())
    base_params = _count_inference_params(model)

    meta = patch_model_e2a_self_distill_deep(model, chunk_size=8)
    assert meta["mid_layer_idx"] == 1  # (4 // 2) - 1 = 1
    assert meta["extra_params"] == 0
    assert list(model.state_dict().keys()) == base_keys
    assert _count_inference_params(model) == base_params

    model.train()
    model.set_chunked_cross_entropy(True, chunk_size=16)
    input_ids = torch.randint(0, 128, (2, 16), dtype=torch.long)
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    base_out = model(input_ids=input_ids, labels=input_ids, return_logits=False)
    # Zero out primary loss so ONLY auxiliary E2A loss drives backward
    dummy_base_out = {"loss": base_out["loss"].detach() * 0.0}
    aux_only_loss = get_experiments()["e2a_self_distill_deep"].compute_loss(
        model, batch, dummy_base_out, step=100
    )
    aux_only_loss.backward()

    # Lower half (layers 0..1) MUST receive non-zero finite gradients
    for idx in (0, 1):
        layer_grads = [
            p.grad for p in model.layers[idx].parameters() if p.grad is not None
        ]
        assert len(layer_grads) > 0
        assert all(torch.isfinite(g).all() for g in layer_grads)
        assert any(float(g.abs().sum().item()) > 0.0 for g in layer_grads)

    # Upper half (layers 2..3) and final readout head MUST receive ZERO gradient from E2A aux
    for idx in (2, 3):
        for p in model.layers[idx].parameters():
            assert p.grad is None
    assert model.norm.weight.grad is None
    assert model.embed_out_proj is not None and model.embed_out_proj.weight.grad is None
    assert model.lm_head.weight.grad is None


def test_e2a_strict_causality_context_prefix_and_eval_purity() -> None:
    base_model = _make_tiny_mla_model(num_layers=4, embed_dim=24)
    patched = copy.deepcopy(base_model)
    patch_model_e2a_self_distill_deep(patched, chunk_size=8)

    # 1. Strict causality: mutating future tokens t >= 8 must NOT alter h_mid[:, :8] or z_final[:, :8]
    patched.train()
    x1 = torch.randint(0, 128, (2, 16), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 17) % 128

    patched(input_ids=x1, labels=x1, return_logits=False)
    h_mid_1 = patched._e2a_state.captured_h_mid.detach().clone()
    z_fin_1 = patched._e2a_state.captured_z_final.detach().clone()

    patched(input_ids=x2, labels=x2, return_logits=False)
    h_mid_2 = patched._e2a_state.captured_h_mid.detach().clone()
    z_fin_2 = patched._e2a_state.captured_z_final.detach().clone()
    patched._e2a_state.captured_h_mid = None
    patched._e2a_state.captured_z_final = None

    assert torch.allclose(h_mid_1[:, :8, :], h_mid_2[:, :8, :], atol=0.0, rtol=0.0)
    assert torch.allclose(z_fin_1[:, :8, :], z_fin_2[:, :8, :], atol=0.0, rtol=0.0)

    # 2. Context-prefix alignment (context_ids != None) + unfactorized model support
    ctx = torch.randint(0, 128, (2, 6), dtype=torch.long)
    tgt = torch.randint(0, 128, (2, 10), dtype=torch.long)
    out_ctx = patched(input_ids=tgt, context_ids=ctx, labels=tgt, return_logits=False)
    loss_ctx = get_experiments()["e2a_self_distill_deep"].compute_loss(
        patched, {"input_ids": tgt, "context_ids": ctx, "labels": tgt}, out_ctx, step=50
    )
    assert torch.isfinite(loss_ctx)
    loss_ctx.backward()
    assert patched._e2a_state.captured_h_mid is None
    assert patched._e2a_state.captured_z_final is None

    # Unfactorized model (embed_out_proj is None)
    m_unfac = _make_tiny_mla_model(num_layers=4, embed_dim=None, hidden_size=48)
    patch_model_e2a_self_distill_deep(m_unfac, chunk_size=8)
    m_unfac.train()
    out_u = m_unfac(input_ids=tgt, context_ids=ctx, labels=tgt, return_logits=False)
    loss_u = get_experiments()["e2a_self_distill_deep"].compute_loss(
        m_unfac, {"input_ids": tgt, "context_ids": ctx, "labels": tgt}, out_u, step=50
    )
    assert torch.isfinite(loss_u)
    loss_u.backward()

    # 3. Eval purity & generate() bit-exact parity with unpatched baseline
    base_model.eval()
    patched.eval()
    prompt = torch.randint(0, 128, (1, 6), dtype=torch.long)
    with torch.no_grad():
        gen_base = base_model.generate(prompt, max_new_tokens=5, temperature=0.0, use_cache=True)
        gen_e2a = patched.generate(prompt, max_new_tokens=5, temperature=0.0, use_cache=True)
        out_eval_b = base_model(input_ids=x1, labels=x1, return_logits=True)
        out_eval_e = patched(input_ids=x1, labels=x1, return_logits=True)
    assert torch.equal(gen_base, gen_e2a)
    assert torch.allclose(out_eval_b["logits"], out_eval_e["logits"], atol=0.0, rtol=0.0)
    assert patched._e2a_state.captured_h_mid is None
    assert patched._e2a_state.captured_z_final is None


def test_e2a_bf16_master_adamw_steps_and_diagnostics() -> None:
    spec = get_experiments()["e2a_self_distill_deep"]
    model = _make_tiny_mla_model(num_layers=4)
    spec.patch_model(model, None)
    model.to(dtype=torch.bfloat16)
    model.set_chunked_cross_entropy(True, chunk_size=16)

    optim = BF16MasterAdamW(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=16,
        state_stochastic_rounding=True,
    )

    model.train()
    eos_id = 127
    kl_weights: list[float] = []
    for step in (1, 50, 100):
        optim.zero_grad(set_to_none=True)
        inp = torch.randint(0, 127, (2, 16), dtype=torch.long)
        inp[0, 7] = eos_id
        labels = build_packed_pretrain_labels(inp, eos_token_id=eos_id, mask_doc_boundaries=True)
        batch = {"input_ids": inp, "labels": labels, "eos_token_id": eos_id}
        base_out = model(input_ids=inp, labels=labels, return_logits=False)
        loss = spec.compute_loss(model, batch, base_out, step)
        assert torch.isfinite(loss)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        optim.step()
        diag = spec.collect_diagnostics(model)
        kl_weights.append(diag["e2a_eff_kl_weight_last"])

    assert kl_weights[0] < kl_weights[1] < kl_weights[2]
    assert math.isclose(kl_weights[2], 0.25, rel_tol=1e-4)
    diag = spec.collect_diagnostics(model)
    assert diag["e2a_extra_inference_bytes"] == 0.0
    assert diag["e2a_steps_seen"] == 3.0
    assert all(math.isfinite(v) for v in diag.values())


# ---------------------------------------------------------------------------
# 4. E2B Latent JEPA: Boundary Safety, Causality, VICReg Anti-Collapse, 0 Bytes, BF16 Step
# ---------------------------------------------------------------------------


def test_e2b_document_boundary_eos_and_padding_masking() -> None:
    eos_id = 99
    # Row 0: Doc 0 = [10, 11, 12, 99], Doc 1 = [20, 21, 22, 23] (mask_doc_boundaries=True)
    # Row 1: Doc 0 = [30, 31, 32, 33, 34] + 3 trailing pads (-100)
    input_ids = torch.tensor(
        [
            [10, 11, 12, eos_id, 20, 21, 22, 23],
            [30, 31, 32, 33, 34, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    labels = torch.tensor(
        [
            [10, 11, 12, eos_id, -100, 21, 22, 23],
            [30, 31, 32, 33, 34, -100, -100, -100],
        ],
        dtype=torch.long,
    )

    doc_ids = compute_document_ids(input_ids, labels, eos_token_id=eos_id, ignore_index=-100)
    assert doc_ids[0].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert doc_ids[1].tolist() == [0, 0, 0, 0, 0, 1, 2, 3]

    # Encode distinct non-zero hidden states for Doc 0 (+1) vs Doc 1 (+1000) to prove zero cross-doc leak
    torch.manual_seed(0)
    h = torch.randn(2, 8, 16)
    h_copy = h.clone()
    h_copy[0, 4:, :] += 500.0  # Perturb Doc 1 massively
    h_copy[1, 5:, :] += 500.0  # Perturb trailing pads massively

    valid_1, tgt_1, cnt_1 = build_causal_jepa_targets(h, doc_ids, horizon=4)
    valid_2, tgt_2, cnt_2 = build_causal_jepa_targets(h_copy, doc_ids, horizon=4)

    # Row 0: t=0,1,2 valid (counts 3,2,1), t=3 (EOS) invalid (0), t=4,5,6 valid (counts 3,2,1)
    assert valid_1[0].tolist() == [True, True, True, False, True, True, True]
    assert cnt_1[0].tolist() == [3.0, 2.0, 1.0, 0.0, 3.0, 2.0, 1.0]
    # Row 1: t=0,1,2,3 valid (counts 4,3,2,1), t=4 (end before pads) & pads t=5,6 invalid
    assert valid_1[1].tolist() == [True, True, True, True, False, False, False]
    assert cnt_1[1].tolist() == [4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0]

    # Targets for Doc 0 in Row 0 (indices 0,1,2 in tgt) and Doc 0 in Row 1 (indices 6,7,8,9) MUST be identical
    assert torch.allclose(tgt_1[:3], tgt_2[:3], atol=0.0, rtol=0.0)
    assert torch.allclose(tgt_1[6:], tgt_2[6:], atol=0.0, rtol=0.0)
    assert not tgt_1.requires_grad


def test_e2b_strict_causality_and_stop_grad_future_isolation() -> None:
    model = _make_tiny_mla_model(num_layers=4, hidden_size=48)
    patch_model_e2b_latent_jepa(model, horizon=4)
    model.train()

    x1 = torch.randint(0, 128, (2, 16), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 7:] = (x2[:, 7:] + 31) % 128

    model(input_ids=x1, labels=x1, return_logits=False)
    h1 = model._e2b_state.captured_h_norm.detach().clone()
    p1 = model._train_only_jepa_predictor(h1).detach().clone()

    model(input_ids=x2, labels=x2, return_logits=False)
    h2 = model._e2b_state.captured_h_norm.detach().clone()
    p2 = model._train_only_jepa_predictor(h2).detach().clone()
    model._e2b_state.captured_h_norm = None

    # Strictly causal: tokens >= 7 NEVER influence h[:, :7] or P(h[:, :7])
    assert torch.allclose(h1[:, :7, :], h2[:, :7, :], atol=0.0, rtol=0.0)
    assert torch.allclose(p1[:, :7, :], p2[:, :7, :], atol=0.0, rtol=0.0)

    # Stop-grad isolation: JEPA loss from anchor t=0 MUST send 0 gradient into future h[:, 1:]
    h_leaf = torch.randn(2, 10, 48, requires_grad=True)
    doc_ids = torch.zeros(2, 10, dtype=torch.int32)
    valid, targets_flat, _ = build_causal_jepa_targets(h_leaf, doc_ids, horizon=4)
    # Restrict to anchor t=0 only across the 2 batch rows
    anchor_only_t0 = h_leaf[:, 0, :]  # [2, 48]
    # Targets corresponding to t=0 are indices 0 and 9 in targets_flat (9 anchors per row)
    targets_t0 = torch.stack([targets_flat[0], targets_flat[9]], dim=0)
    pred_t0 = model._train_only_jepa_predictor(anchor_only_t0)
    loss_t0, _ = compute_vicreg_jepa_loss(pred_t0, targets_t0)
    loss_t0.backward()

    assert h_leaf.grad is not None
    assert float(h_leaf.grad[:, 0, :].abs().sum().item()) > 0.0
    assert float(h_leaf.grad[:, 1:, :].abs().sum().item()) == 0.0


def test_e2b_vicreg_anti_collapse_and_effective_rank() -> None:
    torch.manual_seed(42)
    n, dim = 256, 32
    targets = F.layer_norm(torch.randn(n, dim), (dim,))

    # 1. Constant collapsed prediction -> high variance hinge (~1.0)
    const_pred = torch.full((n, dim), 0.5, dtype=torch.float32, requires_grad=True)
    loss_const, stats_const = compute_vicreg_jepa_loss(const_pred, targets)
    assert stats_const["var_loss"] > 0.95
    loss_const.backward()
    assert const_pred.grad is not None and torch.isfinite(const_pred.grad).all()

    # 2. Rank-1 collinear prediction with unit variance -> low var_loss but HIGH cov_loss (~1.0)!
    z = torch.randn(n, 1)
    z = (z - z.mean()) / z.std(unbiased=False)
    rank1_pred = z.expand(n, dim).clone().requires_grad_(True)
    loss_r1, stats_r1 = compute_vicreg_jepa_loss(rank1_pred, targets)
    assert stats_r1["var_loss"] < 0.05
    assert stats_r1["cov_loss"] > 0.90  # Mean squared off-diagonal covariance == ~1.0!
    loss_r1.backward()
    assert rank1_pred.grad is not None and torch.isfinite(rank1_pred.grad).all()

    # 3. Isotropic full-rank prediction -> near-zero var_loss & tiny cov_loss (~1/N)
    iso_pred = torch.randn(n, dim)
    _, stats_iso = compute_vicreg_jepa_loss(iso_pred, targets)
    assert stats_iso["var_loss"] < 0.15
    assert stats_iso["cov_loss"] < 0.02

    # 4. Shannon effective rank verification
    cov_rank1 = torch.ones(dim, dim)
    cov_iso = torch.eye(dim)
    eff_r1 = compute_shannon_effective_rank_from_cov(cov_rank1)
    eff_iso = compute_shannon_effective_rank_from_cov(cov_iso)
    assert abs(eff_r1 - 1.0) < 1e-3
    assert abs(eff_iso - float(dim)) < 1e-2


def test_e2b_zero_extra_inference_bytes_and_strip_helper() -> None:
    base_model = _make_tiny_mla_model(num_layers=4, hidden_size=48)
    patched = copy.deepcopy(base_model)
    base_keys = list(base_model.state_dict().keys())
    base_inf_params = _count_inference_params(base_model)

    meta = patch_model_e2b_latent_jepa(patched, horizon=4)
    assert meta["extra_inference_bytes"] == 0
    assert meta["training_only_params"] > 0

    pred = patched._train_only_jepa_predictor
    assert isinstance(pred, CausalJEPAPredictor)
    assert pred.training_only_for_inference is True
    assert pred._is_training_only is True
    # Inference param count MUST equal baseline exactly (0 extra inference bytes)
    assert _count_inference_params(patched) == base_inf_params

    # Eval & generate before strip must already match baseline identically
    base_model.eval()
    patched.eval()
    x = torch.randint(0, 128, (2, 16), dtype=torch.long)
    with torch.no_grad():
        out_b = base_model(input_ids=x, labels=x, return_logits=True)
        out_p = patched(input_ids=x, labels=x, return_logits=True)
    assert torch.allclose(out_b["logits"], out_p["logits"], atol=0.0, rtol=0.0)
    assert patched._e2b_state.captured_h_norm is None

    # Stripping training-only modules restores exact baseline state_dict
    removed = strip_training_only_modules(patched)
    assert "_train_only_jepa_predictor" in removed
    assert "_e2b_state" in removed
    assert list(patched.state_dict().keys()) == base_keys
    with torch.no_grad():
        out_stripped = patched(input_ids=x, labels=x, return_logits=True)
    assert torch.allclose(out_b["logits"], out_stripped["logits"], atol=0.0, rtol=0.0)


def test_e2b_bf16_master_adamw_steps_and_diagnostics() -> None:
    spec = get_experiments()["e2b_latent_jepa"]
    model = _make_tiny_mla_model(num_layers=4, hidden_size=48)
    spec.patch_model(model, None)
    model.to(dtype=torch.bfloat16)
    model.set_chunked_cross_entropy(True, chunk_size=16)

    optim = BF16MasterAdamW(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=16,
        state_stochastic_rounding=True,
    )

    model.train()
    eos_id = 127
    for step in (1, 25, 50):
        optim.zero_grad(set_to_none=True)
        inp = torch.randint(0, 127, (2, 20), dtype=torch.long)
        inp[0, 9] = eos_id
        labels = build_packed_pretrain_labels(inp, eos_token_id=eos_id, mask_doc_boundaries=True)
        batch = {"input_ids": inp, "labels": labels, "eos_token_id": eos_id}
        base_out = model(input_ids=inp, labels=labels, return_logits=False)
        loss = spec.compute_loss(model, batch, base_out, step)
        assert torch.isfinite(loss)
        loss.backward()

        # Both backbone AND training-only predictor must receive finite, non-zero gradients
        pred_grads = [
            p.grad
            for p in model._train_only_jepa_predictor.parameters()
            if p.grad is not None
        ]
        assert len(pred_grads) > 0
        assert all(torch.isfinite(g).all() for g in pred_grads)
        assert any(float(g.abs().sum().item()) > 0.0 for g in pred_grads)
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        optim.step()
        assert model._e2b_state.captured_h_norm is None

    diag = spec.collect_diagnostics(model)
    assert diag["jepa_steps_seen"] == 3.0
    assert diag["jepa_extra_inference_bytes"] == 0.0
    assert diag["jepa_predictor_train_params"] > 0.0
    assert diag["jepa_hidden_eff_rank"] > 1.0
    assert 0.0 < diag["jepa_valid_anchor_frac"] <= 1.0
    assert all(math.isfinite(v) for v in diag.values())


# ---------------------------------------------------------------------------
# 5. Exact 40M Proxy Topology Audit (Meta Device) & Short Overfit / Anti-Collapse
# ---------------------------------------------------------------------------


def test_exact_40m_config_topology_and_zero_inference_overhead_meta() -> None:
    from pathlib import Path

    from src.config import load_train_config

    cfg_path = Path("configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    cfg = load_train_config(cfg_path)
    exps = get_experiments()

    with torch.device("meta"):
        base_40m = DummyQwenHybridModel(cfg.model)
        e2a_40m = DummyQwenHybridModel(cfg.model)
        e2b_40m = DummyQwenHybridModel(cfg.model)

    base_inf = _count_inference_params(base_40m)
    assert base_inf == 39_813_294

    meta_e2a = exps["e2a_self_distill_deep"].patch_model(e2a_40m, cfg)
    assert meta_e2a is not None
    assert meta_e2a["mid_layer_idx"] == 5  # Exact midpoint of 12 layers (after Engram #2)
    assert meta_e2a["extra_params"] == 0
    assert _count_inference_params(e2a_40m) == base_inf

    meta_e2b = exps["e2b_latent_jepa"].patch_model(e2b_40m, cfg)
    assert meta_e2b is not None
    assert meta_e2b["hidden_size"] == 512
    assert meta_e2b["bottleneck_dim"] == 256
    assert meta_e2b["extra_inference_bytes"] == 0
    assert _count_inference_params(e2b_40m) == base_inf
    # Training-only predictor MLP is ~0.50 MiB BF16 (< 0.7% of 40M params) and excluded at inference
    assert meta_e2b["training_only_params"] < 300_000


def test_e2a_and_e2b_short_overfit_convergence_and_non_collapse() -> None:
    exps = get_experiments()
    torch.manual_seed(2026)
    fixed_inp = torch.randint(0, 127, (2, 20), dtype=torch.long)
    fixed_inp[0, 10] = 127
    fixed_labels = build_packed_pretrain_labels(fixed_inp, eos_token_id=127, mask_doc_boundaries=True)
    batch = {"input_ids": fixed_inp, "labels": fixed_labels, "eos_token_id": 127}

    # E2A: verify both total loss and intermediate mid-CE drop cleanly over 8 steps
    m_e2a = _make_tiny_mla_model(num_layers=4, seed=11)
    exps["e2a_self_distill_deep"].patch_model(m_e2a, None)
    opt_a = torch.optim.AdamW(m_e2a.parameters(), lr=3e-3)
    m_e2a.train()
    losses_a: list[float] = []
    mid_ces: list[float] = []
    for step in range(1, 9):
        opt_a.zero_grad(set_to_none=True)
        out = m_e2a(input_ids=fixed_inp, labels=fixed_labels, return_logits=False)
        loss = exps["e2a_self_distill_deep"].compute_loss(m_e2a, batch, out, step * 15)
        loss.backward()
        opt_a.step()
        losses_a.append(float(loss.detach().item()))
        mid_ces.append(exps["e2a_self_distill_deep"].collect_diagnostics(m_e2a)["e2a_mid_ce_last"])
    assert losses_a[-1] < losses_a[0]
    assert mid_ces[-1] < mid_ces[0]

    # E2B: verify total loss drops, cosine similarity rises, and effective rank stays non-collapsed
    m_e2b = _make_tiny_mla_model(num_layers=4, hidden_size=48, seed=11)
    exps["e2b_latent_jepa"].patch_model(m_e2b, None)
    opt_b = torch.optim.AdamW(m_e2b.parameters(), lr=3e-3)
    m_e2b.train()
    losses_b: list[float] = []
    cos_sims: list[float] = []
    for step in range(1, 9):
        opt_b.zero_grad(set_to_none=True)
        out = m_e2b(input_ids=fixed_inp, labels=fixed_labels, return_logits=False)
        loss = exps["e2b_latent_jepa"].compute_loss(m_e2b, batch, out, step * 10)
        loss.backward()
        opt_b.step()
        losses_b.append(float(loss.detach().item()))
        cos_sims.append(exps["e2b_latent_jepa"].collect_diagnostics(m_e2b)["jepa_cos_sim_last"])
    assert losses_b[-1] < losses_b[0]
    assert cos_sims[-1] > cos_sims[0]
    diag_b = exps["e2b_latent_jepa"].collect_diagnostics(m_e2b)
    assert diag_b["jepa_pred_std_mean"] > 0.15
    assert diag_b["jepa_hidden_eff_rank"] > 5.0

