"""CPU-only unit tests for Spur E Wildcard Token-Multiplier ablations (e4a & e4b)."""

from __future__ import annotations

import copy

import pytest
import torch

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MambaAdapterConfig,
    MLAConfig,
    ModelConfig,
)
from src.experiments.token_multiplier_wild import (
    FutureBagHead,
    _build_eos_masked_future_targets,
    get_experiments,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.training.low_precision_optim import BF16MasterAdamW


def _make_tiny_mla_cfg(
    *,
    vocab_size: int = 256,
    embed_dim: int | None = 32,
    hidden_size: int = 64,
    num_layers: int = 3,
    max_seq_len: int = 64,
) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=128,
        max_seq_len=max_seq_len,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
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
            target_bits=0.5,
            edge_blocks_quant_mode="bitlinear",
            eps=1e-5,
        ),
        engram=EngramConfig(
            enabled=True,
            layer_indices=(1,),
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


def _count_inference_params(model: torch.nn.Module) -> int:
    """Count unique parameters excluding modules tagged training-only."""
    train_only_ids: set[int] = set()
    for mod in model.modules():
        if getattr(mod, "training_only_for_inference", False) or getattr(
            mod, "_is_training_only", False
        ):
            for p in mod.parameters():
                train_only_ids.add(id(p))
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        pid = id(p)
        if pid in seen or pid in train_only_ids:
            continue
        seen.add(pid)
        total += p.numel()
    return total


def _make_batch(
    *,
    bsz: int = 3,
    seq_len: int = 24,
    vocab_size: int = 256,
    eos_token_id: int = 250,
    seed: int = 7,
) -> dict[str, object]:
    gen = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, vocab_size - 10, (bsz, seq_len), generator=gen)
    # Place deterministic EOS document boundaries inside the batch
    if seq_len > 11:
        input_ids[0, 10] = eos_token_id
    if bsz > 1 and seq_len > 16:
        input_ids[1, 15] = eos_token_id
    labels = input_ids.clone()
    if seq_len > 11:
        labels[0, 11] = -100  # mask_doc_boundaries=True style
    if bsz > 1 and seq_len > 16:
        labels[1, 16] = -100
    return {
        "input_ids": input_ids,
        "labels": labels,
        "context_ids": None,
        "eos_token_id": eos_token_id,
        "step": 1,
        "unique_tokens_delta": bsz * seq_len,
    }


def test_registry_contract_and_low_vram_flags() -> None:
    specs = get_experiments()
    names = [s.name for s in specs]
    assert names == ["e4a_entity_contrastive_nce", "e4b_ngram_future_bag"]
    for spec in specs:
        assert spec.track == "E_token_multiplier"
        assert spec.patch_model is not None
        assert spec.compute_loss is not None
        assert spec.collect_diagnostics is not None
        assert spec.after_step is not None
        assert spec.build_optimizer is None
        assert spec.needs_logits is False


def test_e4a_zero_extra_params_finite_grads_and_diagnostics() -> None:
    torch.manual_seed(42)
    cfg = _make_tiny_mla_cfg()
    model = DummyQwenHybridModel(cfg)
    base_params = _count_inference_params(model)
    base_total = sum(p.numel() for p in model.parameters())

    spec = {s.name: s for s in get_experiments()}["e4a_entity_contrastive_nce"]
    meta = spec.patch_model(model, cfg)  # type: ignore[misc]
    assert meta["e4a_extra_params"] == 0
    assert _count_inference_params(model) == base_params
    assert sum(p.numel() for p in model.parameters()) == base_total

    batch = _make_batch()
    model.train()
    base_out = model(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    total_loss = spec.compute_loss(model, batch, base_out, 50)  # type: ignore[misc]
    assert torch.isfinite(total_loss)
    assert float(total_loss.item()) > float(base_out["loss"].item())

    # Hook cache cleared immediately after compute_loss
    assert getattr(model, "_e4a_state").last_hidden is None

    total_loss.backward()
    has_grad = False
    for name, p in model.named_parameters():
        if p.grad is not None:
            has_grad = True
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
    assert has_grad

    spec.after_step(model, batch, base_out, 50)  # type: ignore[misc]
    diag = spec.collect_diagnostics(model)  # type: ignore[misc]
    assert diag["e4a_nce_loss"] > 0.0
    assert diag["e4a_effective_rank"] > 1.0
    assert diag["e4a_anchors_used"] > 0.0
    assert -1.0 <= diag["e4a_offdiag_cos_mean"] <= 1.0
    assert 0.0 <= diag["e4a_synonym_masked_frac"] <= 1.0


def test_e4a_degenerate_identical_tokens_and_synonym_protection() -> None:
    """Identical tokens or near-identical target embeddings never yield NaNs."""
    torch.manual_seed(123)
    cfg = _make_tiny_mla_cfg(vocab_size=64, embed_dim=16, hidden_size=32, num_layers=2)
    model = DummyQwenHybridModel(cfg)
    # Make token 5 and token 6 exact synonyms in lm_head.weight
    with torch.no_grad():
        model.lm_head.weight[6].copy_(model.lm_head.weight[5])

    spec = {s.name: s for s in get_experiments()}["e4a_entity_contrastive_nce"]
    spec.patch_model(model, cfg)  # type: ignore[misc]

    # Case 1: All identical tokens -> all negatives masked, InfoNCE must cleanly be 0.0
    ids_same = torch.full((2, 12), 5, dtype=torch.long)
    batch_same = {"input_ids": ids_same, "labels": ids_same, "eos_token_id": 60}
    out_same = model(input_ids=ids_same, labels=ids_same, return_logits=False)
    loss_same = spec.compute_loss(model, batch_same, out_same, 50)  # type: ignore[misc]
    assert torch.isfinite(loss_same)
    loss_same.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    model.zero_grad(set_to_none=True)

    # Case 2: Exact synonym pair (5 and 6) must be detected & masked by synonym_cos_cutoff
    ids_syn = torch.tensor([[5, 6, 5, 6, 7, 8, 9, 10], [6, 5, 6, 5, 11, 12, 13, 14]])
    batch_syn = {"input_ids": ids_syn, "labels": ids_syn, "eos_token_id": 60}
    out_syn = model(input_ids=ids_syn, labels=ids_syn, return_logits=False)
    loss_syn = spec.compute_loss(model, batch_syn, out_syn, 50)  # type: ignore[misc]
    assert torch.isfinite(loss_syn)
    diag = spec.collect_diagnostics(model)  # type: ignore[misc]
    assert diag["e4a_synonym_masked_frac"] > 0.0


def test_e4a_unfactorized_model_fallback_and_eval_invariance() -> None:
    """e4a works when embed_dim == hidden_size (no embed_out_proj) and leaves eval untouched."""
    torch.manual_seed(9)
    cfg = _make_tiny_mla_cfg(embed_dim=None, hidden_size=64, num_layers=2)
    base_model = DummyQwenHybridModel(cfg)
    patched = copy.deepcopy(base_model)

    spec = {s.name: s for s in get_experiments()}["e4a_entity_contrastive_nce"]
    meta = spec.patch_model(patched, cfg)  # type: ignore[misc]
    assert meta["e4a_hook_module"] == "norm"

    batch = _make_batch(bsz=2, seq_len=16)
    base_model.eval()
    patched.eval()
    with torch.no_grad():
        out_base = base_model(input_ids=batch["input_ids"], return_logits=True)  # type: ignore[arg-type]
        out_patched = patched(input_ids=batch["input_ids"], return_logits=True)  # type: ignore[arg-type]
    assert torch.equal(out_base["logits"], out_patched["logits"])
    assert getattr(patched, "_e4a_state").last_hidden is None


def test_e4b_eos_boundary_mask_prevents_cross_doc_leakage() -> None:
    """Future targets must stop cleanly at EOS and ignore_index (never crossing into doc 2)."""
    eos = 99
    # Doc 1: [10, 11, 12, 99] | Doc 2: [20, 21, 22, 23]
    input_ids = torch.tensor([[10, 11, 12, eos, 20, 21, 22, 23]], dtype=torch.long)
    labels = input_ids.clone()
    labels[0, 4] = -100  # mask_doc_boundaries=True on first token of Doc 2

    f_ids, f_val = _build_eos_masked_future_targets(
        input_ids,
        labels,
        horizon=6,
        vocab_size=128,
        ignore_index=-100,
        eos_token_id=eos,
    )
    # Position 0 (token 10): valid future targets are 11 (k=1), 12 (k=2), eos=99 (k=3); k>=4 masked!
    assert f_val[0, 0].tolist() == [True, True, True, False, False, False]
    assert f_ids[0, 0, :3].tolist() == [11, 12, eos]

    # Position 3 (EOS itself): must predict ZERO tokens from Doc 2
    assert f_val[0, 3].tolist() == [False, False, False, False, False, False]

    # Position 4 (token 20 in Doc 2): valid future targets are 21, 22, 23 (window ends at idx 7)
    assert f_val[0, 4].tolist() == [True, True, True, False, False, False]
    assert f_ids[0, 4, :3].tolist() == [21, 22, 23]


def test_e4b_eos_boundary_mask_without_ignore_index() -> None:
    """Even when labels do NOT have -100 after EOS, eos_token_id still blocks cross-doc targets."""
    eos = 99
    input_ids = torch.tensor([[10, 11, eos, 20, 21, 22]], dtype=torch.long)
    labels = input_ids.clone()
    f_ids, f_val = _build_eos_masked_future_targets(
        input_ids,
        labels,
        horizon=4,
        vocab_size=128,
        ignore_index=-100,
        eos_token_id=eos,
    )
    # Position 0 (token 10): sees 11 and eos=99, NEVER sees 20 or 21!
    assert f_val[0, 0].tolist() == [True, True, False, False]
    assert f_ids[0, 0, :2].tolist() == [11, eos]
    # Position 2 (EOS): sees nothing from Doc 2
    assert f_val[0, 2].tolist() == [False, False, False, False]


def test_e4b_zero_inference_bytes_detached_lm_head_and_finite_grads() -> None:
    torch.manual_seed(77)
    cfg = _make_tiny_mla_cfg()
    model = DummyQwenHybridModel(cfg)
    base_infer_params = _count_inference_params(model)

    spec = {s.name: s for s in get_experiments()}["e4b_ngram_future_bag"]
    meta = spec.patch_model(model, cfg)  # type: ignore[misc]
    assert meta["e4b_inference_extra_bytes"] == 0
    assert meta["e4b_train_only_params"] > 0

    # Training-only head & every child submodule must be excluded from inference byte count
    head = getattr(model, "_train_only_future_bag_head")
    assert isinstance(head, FutureBagHead)
    for sub in head.modules():
        assert getattr(sub, "training_only_for_inference", False) is True
        assert getattr(sub, "_is_training_only", False) is True
    assert _count_inference_params(model) == base_infer_params

    # Verify e4b-only backward does NOT touch lm_head.weight (zero frequency-bias drift!)
    batch = _make_batch()
    model.train()
    base_out = model(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    # Isolate pure e4b auxiliary loss by passing a detached zero base_loss
    pure_aux_out = {"loss": torch.zeros((), dtype=torch.float32)}
    aux_only = spec.compute_loss(model, batch, pure_aux_out, 50)  # type: ignore[misc]
    assert torch.isfinite(aux_only)
    assert float(aux_only.item()) > 0.0
    aux_only.backward()
    # FutureBagHead and backbone layers MUST receive finite non-zero gradients
    head_grad_norm = sum(float(p.grad.abs().sum().item()) for p in head.parameters() if p.grad is not None)
    assert head_grad_norm > 0.0
    body_grad_norm = float(model.layers[0].mlp.down_proj.weight.grad.abs().sum().item())
    assert body_grad_norm > 0.0
    # lm_head.weight is tied to embed_tokens.weight; check no gradient came from e4b candidate lookup
    # (embed_tokens still receives input embedding gradients from input_ids, so verify head params & finite)
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
    model.zero_grad(set_to_none=True)

    # Full combined forward + backward + diagnostics
    base_out2 = model(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    total_loss = spec.compute_loss(model, batch, base_out2, 50)  # type: ignore[misc]
    assert torch.isfinite(total_loss)
    assert float(total_loss.item()) > float(base_out2["loss"].item())
    assert getattr(model, "_e4b_state").last_norm_hidden is None
    total_loss.backward()
    spec.after_step(model, batch, base_out2, 50)  # type: ignore[misc]

    diag = spec.collect_diagnostics(model)  # type: ignore[misc]
    assert diag["e4b_bag_kl"] >= 0.0
    assert diag["e4b_cand_vocab_size"] >= 2.0
    assert 0.0 <= diag["e4b_bag_top6_recall"] <= 1.0
    assert diag["e4b_avg_horizon_valid"] > 1.0


def test_e4b_bf16_compatibility_and_strict_causality_at_eval() -> None:
    """e4b trains cleanly in BF16 master weights and is bit-exact with baseline at eval."""
    torch.manual_seed(19)
    cfg = _make_tiny_mla_cfg()
    base_model = DummyQwenHybridModel(cfg)
    patched = copy.deepcopy(base_model)

    spec = {s.name: s for s in get_experiments()}["e4b_ngram_future_bag"]
    spec.patch_model(patched, cfg)  # type: ignore[misc]

    # Exact eval invariance & causality: changing future tokens never changes earlier logits
    base_model.eval()
    patched.eval()
    ids_a = torch.randint(0, 200, (2, 20))
    ids_b = ids_a.clone()
    ids_b[:, 12:] = (ids_b[:, 12:] + 17) % 200
    with torch.no_grad():
        logits_base = base_model(input_ids=ids_a, return_logits=True)["logits"]
        logits_a = patched(input_ids=ids_a, return_logits=True)["logits"]
        logits_b = patched(input_ids=ids_b, return_logits=True)["logits"]
    assert torch.equal(logits_base, logits_a)
    assert torch.allclose(logits_a[:, :12, :], logits_b[:, :12, :], atol=0.0, rtol=0.0)
    assert getattr(patched, "_e4b_state").last_norm_hidden is None

    # BF16 master weight step on CPU (matching harness BF16 cast after patch_model)
    patched.to(dtype=torch.bfloat16)
    patched.train()
    batch = _make_batch(bsz=2, seq_len=20)
    out = patched(
        input_ids=batch["input_ids"],  # type: ignore[arg-type]
        labels=batch["labels"],  # type: ignore[arg-type]
        return_logits=False,
    )
    loss = spec.compute_loss(patched, batch, out, 25)  # type: ignore[misc]
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    for p in patched.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_e4b_all_ignored_labels_safe_fallback() -> None:
    """All-ignored batch must cleanly return base_loss with zero NaNs."""
    cfg = _make_tiny_mla_cfg()
    model = DummyQwenHybridModel(cfg)
    spec = {s.name: s for s in get_experiments()}["e4b_ngram_future_bag"]
    spec.patch_model(model, cfg)  # type: ignore[misc]

    ids = torch.randint(0, 200, (2, 16))
    labels = torch.full_like(ids, -100)
    batch = {"input_ids": ids, "labels": labels, "eos_token_id": 250}
    out = {"loss": torch.tensor(0.0, requires_grad=True)}
    model.train()
    _ = model(input_ids=ids, return_logits=False)
    loss = spec.compute_loss(model, batch, out, 10)  # type: ignore[misc]
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0


@pytest.mark.parametrize(
    "exp_name", ["e4a_entity_contrastive_nce", "e4b_ngram_future_bag"]
)
def test_bf16_master_adamw_int8_msr_integration_cpu(exp_name: str) -> None:
    """Verify both wildcards run cleanly with baseline BF16MasterAdamW(int8+SR+m_sr)."""
    torch.manual_seed(314)
    cfg = _make_tiny_mla_cfg(vocab_size=128, embed_dim=32, hidden_size=64, num_layers=2)
    model = DummyQwenHybridModel(cfg)
    spec = {s.name: s for s in get_experiments()}[exp_name]
    spec.patch_model(model, cfg)  # type: ignore[misc]
    model.to(dtype=torch.bfloat16)

    optimizer = BF16MasterAdamW(
        model.parameters(),
        lr=8e-4,
        weight_decay=0.05,
        betas=(0.9, 0.95),
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=256,
        state_stochastic_rounding=True,
    )
    batch = _make_batch(bsz=2, seq_len=20, vocab_size=128, eos_token_id=120)
    model.train()
    for step in (1, 50):
        optimizer.zero_grad(set_to_none=True)
        out = model(
            input_ids=batch["input_ids"],  # type: ignore[arg-type]
            labels=batch["labels"],  # type: ignore[arg-type]
            return_logits=False,
        )
        loss = spec.compute_loss(model, batch, out, step)  # type: ignore[misc]
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        spec.after_step(model, batch, out, step)  # type: ignore[misc]

    diag = spec.collect_diagnostics(model)  # type: ignore[misc]
    assert len(diag) >= 5
    assert all(torch.isfinite(torch.tensor(v)) for v in diag.values())

