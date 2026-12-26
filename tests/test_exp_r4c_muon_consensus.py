"""CPU-only unit tests for Track 4C (`src/experiments/r4c_muon_consensus.py`).

Verifies every scientific, precision, memory, and contract invariant for
`r4c_normuon_e3b_consensus` (`fast b2_normuon_int8_sr` × `e3b_fast_slow_consolidate`):
1. `ExperimentSpec` contract compliance, strict isolation, `0.0000 MiB` extra inference bytes
   verified via harness `compute_packed_inference_bytes(model)`, and bit-identical `state_dict`.
2. Dual-store zero-dequantization `int8` momentum sign extraction (`extract_momentum_sign_dual`)
   across BOTH `HybridMuonBF16Optimizer.state` (176 Muon ternary tensors under `fast_muon_step=True`
   AND `False`) AND `HybridMuonBF16Optimizer._adamw.state` (268 delegated `BF16MasterAdamW` tensors).
3. Exact mathematical parity between zero-sync vectorized `_consolidate_all()` and elementwise
   Ternary-Consensus Gating (`alpha_commit=0.90`, `alpha_chatter=0.25`, `alpha_same_aligned=0.88`,
   `alpha_same_osc=0.45`, `alpha_sparse=0.92`, `alpha_dense_aligned=0.85`, `alpha_dense_osc=0.45`),
   plus chunk-size invariance (`chunk_elems=1024` vs `chunk_elems=4_194_304`).
4. Exact unbiased IEEE-754 BF16 Stochastic Rounding on sub-ULP consolidation deltas (rescuing
   deterministic RNE freeze).
5. Full PyTorch `LambdaLR` scheduling (zero ordering warnings, LR propagates to BOTH Muon and
   delegated `_adamw` param groups!), `_StepTimingTracker` instrumentation, `state_dict` /
   `load_state_dict` round-trip, and end-to-end CPU BF16 training loop with finite loss/grads and
   non-zero Muon spectral + consensus diagnostics.
6. Exact 40M lab topology meta-device audit (`39,813,294` unique params, `51.2634 MiB`,
   exact `176` Muon / `176` ternary / `5` sparse / `263` dense partition, `+0 B` inference).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import warnings

import pytest
import torch
import torch.nn as nn

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MLAConfig,
    MambaAdapterConfig,
    ModelConfig,
    PrecisionConfig,
    load_train_config,
)
from src.experiments import ExperimentSpec, compute_packed_inference_bytes
from src.experiments.muon_qat import HybridMuonBF16Optimizer, build_b2_normuon_optimizer
from src.experiments.r4c_muon_consensus import (
    EXPERIMENTS,
    NorMuonConsensusOptimizer,
    _build_r4c_normuon_consensus_optimizer,
    extract_momentum_sign_dual,
    get_experiments,
)
from src.experiments.token_rehearsal import _classify_model_params
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.training.low_precision_optim import BF16MasterAdamW


@dataclass(frozen=True)
class _TinyTrainCfg:
    learning_rate: float = 8e-4
    min_learning_rate: float = 8e-5
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    max_steps: int = 20
    warmup_steps: int = 4
    batch_size: int = 4


@dataclass(frozen=True)
class _TinyRootCfg:
    seed: int
    precision: PrecisionConfig
    model: ModelConfig
    training: _TinyTrainCfg


def _make_tiny_cfg(*, seed: int = 42, state_dtype: str = "int8") -> _TinyRootCfg:
    model_cfg = ModelConfig(
        vocab_size=256,
        embed_dim=32,
        hidden_size=64,
        num_layers=4,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=128,
        max_seq_len=128,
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
            target_bits=0.5,
            edge_blocks_quant_mode="bitlinear",
            eps=1e-5,
        ),
        engram=EngramConfig(
            enabled=True,
            layer_indices=(1, 3),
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
    prec_cfg = PrecisionConfig(
        master_dtype="bf16",
        autocast_dtype="bf16",
        use_autocast=False,
        stochastic_rounding=True,
        optimizer_state_dtype=state_dtype,
        optimizer_state_block_size=16,
        optimizer_state_stochastic_rounding=(state_dtype == "int8"),
    )
    return _TinyRootCfg(
        seed=seed,
        precision=prec_cfg,
        model=model_cfg,
        training=_TinyTrainCfg(),
    )


def _build_tiny_bf16_model(cfg: _TinyRootCfg) -> DummyQwenHybridModel:
    torch.manual_seed(cfg.seed)
    model = DummyQwenHybridModel(cfg.model)
    for p in model.parameters():
        if p.is_floating_point():
            p.data = p.data.to(dtype=torch.bfloat16)
    if cfg.model.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    return model


# ---------------------------------------------------------------------------
# 1. Registry Contract & Exact Iso-Byte Audit
# ---------------------------------------------------------------------------
def test_registry_contract_and_zero_extra_inference_bytes() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"r4c_normuon_e3b_consensus"}
    assert set(EXPERIMENTS.keys()) == {"r4c_normuon_e3b_consensus"}
    spec = exps["r4c_normuon_e3b_consensus"]
    assert isinstance(spec, ExperimentSpec)
    assert spec.patch_model is not None
    assert spec.build_optimizer is not None
    assert spec.collect_diagnostics is not None
    assert spec.compute_loss is None
    assert spec.transform_batch is None
    assert spec.after_step is None
    assert spec.needs_logits is False

    cfg = _make_tiny_cfg(seed=42)
    base_model = _build_tiny_bf16_model(cfg)
    base_bytes = compute_packed_inference_bytes(base_model)
    base_keys = set(base_model.state_dict().keys())

    model = _build_tiny_bf16_model(cfg)
    meta = spec.patch_model(model, cfg)
    assert isinstance(meta, dict)
    assert meta["extra_inference_bytes"] == 0
    _ = spec.build_optimizer(model, cfg)

    patched_bytes = compute_packed_inference_bytes(model)
    assert patched_bytes["packed_total_bytes"] == base_bytes["packed_total_bytes"]
    assert patched_bytes["training_only_bytes"] == 0.0
    assert set(model.state_dict().keys()) == base_keys


# ---------------------------------------------------------------------------
# 2. Dual-Store Zero-Dequantization int8 Momentum Sign Extraction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fast_muon_step", [True, False])
def test_dual_store_int8_momentum_sign_covers_all_muon_and_adamw_tensors(
    fast_muon_step: bool,
) -> None:
    """Verify BOTH Muon ternary tensors AND delegated _adamw tensors expose exact int8 signs."""
    cfg = _make_tiny_cfg(seed=7)
    model = _build_tiny_bf16_model(cfg)
    inner = build_b2_normuon_optimizer(
        model,
        cfg,
        fast_muon_step=fast_muon_step,
        compile_muon_step=False,
        sr_seed=7,
    )
    assert isinstance(inner, HybridMuonBF16Optimizer)

    inp = torch.randint(1, 250, (2, 16), generator=torch.Generator().manual_seed(13))
    out = model(input_ids=inp, labels=inp, return_logits=False)
    out["loss"].backward()
    inner.step()

    muon_found = 0
    adamw_found = 0
    seen: set[int] = set()
    for group in inner.param_groups:
        is_muon = bool(group.get("use_muon", False))
        for p in group["params"]:
            if id(p) in seen or p.grad is None:
                continue
            seen.add(id(p))
            m_sign = extract_momentum_sign_dual(inner, p)
            assert m_sign is not None
            assert m_sign.dtype == torch.int8
            assert m_sign.shape == p.shape
            if is_muon:
                muon_found += 1
            else:
                adamw_found += 1

    assert muon_found > 0
    assert adamw_found > 0


# ---------------------------------------------------------------------------
# 3. Exact Ternary-Consensus Alphas + Chunk-Size Invariance
# ---------------------------------------------------------------------------
def test_vectorized_ternary_consensus_exact_alphas_and_chunk_invariance() -> None:
    """Verify exact committed/chatter/same/sparse/dense alphas & bit-exact chunk invariance."""

    def _run_with_chunk(chunk_elems: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        bit = BitLinear(4, 2, bias=False, mode="1.58bit", eps=1e-5)
        emb = nn.Embedding(4, 2)
        dense = nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            # absmean(bit.weight) == 1.0 -> codes [0, 0, +1, +1]
            bit.weight.copy_(torch.tensor([[0.4, 0.4, 1.6, 1.6], [0.4, 0.4, 1.6, 1.6]]))
            emb.weight.fill_(1.0)
            dense.weight.fill_(1.0)

        class _ThreeMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bit = bit
                self.embed_tokens = emb
                self.dense_proj = dense

        m = _ThreeMod()
        role_map = _classify_model_params(m)
        assert role_map[id(bit.weight)].role == "ternary"
        assert role_map[id(emb.weight)].role == "sparse"
        assert role_map[id(dense.weight)].role == "dense"

        inner = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
        opt = NorMuonConsensusOptimizer(
            inner,
            role_map,
            k=2,
            alpha_commit=0.90,
            alpha_chatter=0.25,
            alpha_same_aligned=0.88,
            alpha_same_osc=0.45,
            alpha_sparse=0.92,
            alpha_dense_aligned=0.85,
            alpha_dense_osc=0.45,
            stochastic_rounding=False,
            chunk_elems=chunk_elems,
        )

        with torch.no_grad():
            bit.weight.copy_(torch.tensor([[0.8, 0.8, 1.8, 1.8], [0.4, 0.4, 1.6, 1.6]]))
            emb.weight.fill_(2.0)  # delta=+1.0 -> sparse alpha=0.92 -> 1.92
            dense.weight.copy_(torch.tensor([[2.0, 2.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]))
            inner.state[bit.weight] = {
                "exp_avg_q": torch.tensor([-5, 5, -5, 5, 0, 0, 0, 0], dtype=torch.int8),
            }
            inner.state[dense.weight] = {
                "exp_avg_q": torch.tensor([-5, 5, 0, 0, 0, 0, 0, 0], dtype=torch.int8),
            }

        opt._consolidate_all()
        return (
            bit.weight.detach().clone(),
            emb.weight.detach().clone(),
            dense.weight.detach().clone(),
            opt.collect_diagnostics(m),
        )

    w_a, e_a, d_a, diag_a = _run_with_chunk(1024)
    w_b, e_b, d_b, diag_b = _run_with_chunk(4_194_304)

    assert torch.equal(w_a, w_b)
    assert torch.equal(e_a, e_b)
    assert torch.equal(d_a, d_b)
    assert diag_a == diag_b

    assert w_a[0, 0].item() == pytest.approx(0.4 + 0.90 * 0.4, abs=1e-5)  # committed flip
    assert w_a[0, 1].item() == pytest.approx(0.4 + 0.25 * 0.4, abs=1e-5)  # chattering flip
    assert w_a[0, 2].item() == pytest.approx(1.6 + 0.88 * 0.2, abs=1e-5)  # aligned same code
    assert w_a[0, 3].item() == pytest.approx(1.6 + 0.45 * 0.2, abs=1e-5)  # osc same code
    assert e_a[0, 0].item() == pytest.approx(1.92, abs=1e-5)  # hippocampal sparse
    assert d_a[0, 0].item() == pytest.approx(1.85, abs=1e-5)  # aligned dense
    assert d_a[0, 1].item() == pytest.approx(1.45, abs=1e-5)  # osc dense
    assert diag_a["ternary_committed_flip_pct"] == pytest.approx(50.0, abs=1e-2)
    assert diag_a["ternary_damped_chatter_pct"] == pytest.approx(50.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 4. Exact IEEE-754 BF16 Stochastic Rounding Rescues Sub-ULP Consolidation
# ---------------------------------------------------------------------------
def test_bf16_sr_rescues_sub_ulp_consolidation_deltas() -> None:
    """Sub-ULP BF16 consolidation updates converge unbiasedly under SR while RNE freezes."""
    n = 4096
    p_sr = nn.Parameter(torch.full((n,), 1.0, dtype=torch.bfloat16))
    p_rne = nn.Parameter(torch.full((n,), 1.0, dtype=torch.bfloat16))

    opt_sr = NorMuonConsensusOptimizer(
        BF16MasterAdamW([p_sr], lr=1e-4, state_dtype="int8", state_block_size=16, sr_seed=5),
        {},
        k=2,
        alpha_dense_aligned=0.25,
        stochastic_rounding=True,
        sr_seed=5,
        chunk_elems=1024,
    )
    opt_rne = NorMuonConsensusOptimizer(
        BF16MasterAdamW([p_rne], lr=1e-4, state_dtype="int8", state_block_size=16, sr_seed=5),
        {},
        k=2,
        alpha_dense_aligned=0.25,
        stochastic_rounding=False,
        sr_seed=5,
        chunk_elems=1024,
    )

    with torch.no_grad():
        for _ in range(80):
            # 1 BF16 ULP at 1.0 is 0.0078125; alpha=0.25 gives 0.001953125 < 0.5 ULP (RNE freezes!)
            p_sr.copy_(opt_sr._slow_view_by_id[id(p_sr)].float().add(0.0078125).to(torch.bfloat16))
            p_rne.copy_(opt_rne._slow_view_by_id[id(p_rne)].float().add(0.0078125).to(torch.bfloat16))
            opt_sr._consolidate_all()
            opt_rne._consolidate_all()

    expected = 1.0 + 80 * (0.25 * 0.0078125)
    assert p_sr.dtype == torch.bfloat16
    assert abs(p_sr.float().mean().item() - expected) < 5e-3
    assert abs(p_rne.float().mean().item() - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# 5. End-to-End CPU BF16 Training, LambdaLR, Timing, and State-Dict Round-Trip
# ---------------------------------------------------------------------------
def test_end_to_end_cpu_bf16_normuon_consensus_scheduler_and_state_dict() -> None:
    """Run full r4c_normuon_e3b_consensus loop on tiny BF16 model verifying LR sync & convergence."""
    cfg = _make_tiny_cfg(seed=42)
    model = _build_tiny_bf16_model(cfg)
    spec = get_experiments()["r4c_normuon_e3b_consensus"]
    assert spec.patch_model is not None and spec.collect_diagnostics is not None

    patch_meta = spec.patch_model(model, cfg)
    assert patch_meta["extra_inference_bytes"] == 0

    opt = _build_r4c_normuon_consensus_optimizer(
        model, cfg, fast_muon_step=True, compile_muon_step=False, sr_seed=42
    )
    assert isinstance(opt, NorMuonConsensusOptimizer)
    assert isinstance(opt.inner_opt, HybridMuonBF16Optimizer)
    assert opt.inner_opt._adamw is not None

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: max(0.1, 1.0 - 0.04 * s)
    )

    # Repeat a tiny batch so loss visibly drops across 15 steps (3 consolidation syncs)
    fixed_inp = torch.randint(2, 240, (4, 24), generator=torch.Generator().manual_seed(99))
    losses: list[float] = []
    model.train()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(15):
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=fixed_inp, labels=fixed_inp, return_logits=False)
            loss = out["loss"]
            assert torch.isfinite(loss)
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            opt.step()
            scheduler.step()
            losses.append(float(loss.item()))

    # 1. Zero PyTorch scheduler warnings and LR propagated to BOTH Muon & delegated AdamW groups
    sched_warnings = [w for w in caught if "lr_scheduler.step()" in str(w.message)]
    assert len(sched_warnings) == 0
    lr_muon = opt.inner_opt.param_groups[0]["lr"]
    lr_adamw_group = opt.inner_opt.param_groups[1]["lr"]
    assert lr_muon == pytest.approx(lr_adamw_group)
    assert lr_muon < cfg.training.learning_rate
    # Delegated _adamw synced on step 15 (before scheduler.step() mutated LR for step 16)
    assert opt.inner_opt._adamw.param_groups[0]["lr"] < cfg.training.learning_rate

    # 2. Loss drops cleanly across 15 steps with 3 consolidations (k=5)
    assert losses[-1] < losses[0]

    # 3. Merged diagnostics contain Muon rank + Consensus + Timing keys
    diag = spec.collect_diagnostics(model)
    assert diag["consolidate_inner_steps"] == 15.0
    assert diag["consolidate_sync_count"] == 3.0
    assert diag["r4c_fast_muon_step"] == 1.0
    assert diag["r4c_num_super_buckets"] >= 1.0
    assert diag["lowrank_product_rank_util_mean"] > 0.5
    assert diag["lowrank_dead_rank_frac"] == 0.0
    assert diag["backbone_anchor_l2_drift_mean"] > 0.0
    assert diag["sparse_anchor_l2_drift_mean"] > 0.0
    assert diag["timing_samples_recorded"] == 5.0  # 15 steps - 10 warmup
    assert diag["opt_step_ms_mean"] > 0.0
    assert math.isfinite(diag["ternary_flip_rate_mean"])

    # 4. State-dict round-trip restores inner steps, sync count, and exact slow anchors
    sd = opt.state_dict()
    model2 = _build_tiny_bf16_model(cfg)
    opt2 = _build_r4c_normuon_consensus_optimizer(
        model2, cfg, fast_muon_step=True, compile_muon_step=False, sr_seed=42
    )
    assert isinstance(opt2, NorMuonConsensusOptimizer)
    opt2.load_state_dict(sd)
    assert opt2.inner_steps == 15
    assert opt2.sync_count == 3
    for p1, p2 in zip(opt._unique_params, opt2._unique_params):
        assert torch.equal(opt._slow_view_by_id[id(p1)], opt2._slow_view_by_id[id(p2)])


# ---------------------------------------------------------------------------
# 6. Real 40M Topology & Byte-Accounting Audit
# ---------------------------------------------------------------------------
def test_40m_topology_exact_partition_and_iso_byte_parity() -> None:
    """Verify exact 40M lab partition (176 Muon/ternary, 5 sparse, 263 dense) and 0 B delta."""
    cfg_path = (
        Path(__file__).resolve().parent.parent
        / "configs"
        / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"
    )
    cfg = load_train_config(cfg_path)
    model = DummyQwenHybridModel(cfg.model)

    base_bytes = compute_packed_inference_bytes(model)
    base_keys = set(model.state_dict().keys())
    spec = get_experiments()["r4c_normuon_e3b_consensus"]
    assert spec.patch_model is not None
    meta = spec.patch_model(model, cfg)

    patched_bytes = compute_packed_inference_bytes(model)
    assert patched_bytes["packed_total_bytes"] == base_bytes["packed_total_bytes"]
    assert patched_bytes["packed_total_mb"] == pytest.approx(51.2634, abs=1e-4)
    assert patched_bytes["training_only_bytes"] == 0.0
    assert set(model.state_dict().keys()) == base_keys
    assert meta["extra_inference_bytes"] == 0
    assert meta["muon_param_tensors"] == 176
    assert meta["adamw_param_tensors"] == 268
    assert meta["cls_ternary_tensors"] == 176
    assert meta["cls_sparse_tensors"] == 5
    assert meta["cls_dense_tensors"] == 263
    assert meta["inner_bytes_per_param"] == pytest.approx(5.6657, abs=1e-3)
    assert meta["total_static_bytes_per_param"] == pytest.approx(7.6657, abs=1e-3)


def test_zero_sync_vectorized_matches_per_tensor_reference_bit_exact() -> None:
    """Verify flat zero-sync consolidation matches per-tensor reference bit-for-bit after Muon steps."""
    cfg = _make_tiny_cfg(seed=21)
    model = _build_tiny_bf16_model(cfg)
    inner = build_b2_normuon_optimizer(
        model, cfg, fast_muon_step=True, compile_muon_step=False, sr_seed=21
    )
    role_map = _classify_model_params(model)
    opt = NorMuonConsensusOptimizer(
        inner,
        role_map,
        k=5,
        alpha_commit=0.90,
        alpha_chatter=0.25,
        alpha_same_aligned=0.88,
        alpha_same_osc=0.45,
        alpha_sparse=0.92,
        alpha_dense_aligned=0.85,
        alpha_dense_osc=0.45,
        stochastic_rounding=False,
        chunk_elems=1024,
    )

    # Snapshot initial slow anchors before running 4 inner steps + manual step 5 pre-consolidation
    phi_ref = {id(p): p.detach().clone() for p in opt._unique_params}
    gen = torch.Generator().manual_seed(123)
    for _ in range(4):
        inp = torch.randint(2, 240, (2, 16), generator=gen)
        opt.zero_grad(set_to_none=True)
        model(input_ids=inp, labels=inp, return_logits=False)["loss"].backward()
        opt.step()

    # Step 5: run inner_opt only first so we can compute exact per-tensor reference before sync
    inp = torch.randint(2, 240, (2, 16), generator=gen)
    opt.zero_grad(set_to_none=True)
    model(input_ids=inp, labels=inp, return_logits=False)["loss"].backward()
    inner.step()

    expected_after: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for p in opt._unique_params:
            pid = id(p)
            meta = role_map[pid]
            phi = phi_ref[pid].float()
            theta = p.detach().float()
            delta = theta - phi
            if meta.role == "sparse":
                expected_after[pid] = phi.add(delta, alpha=0.92).to(torch.bfloat16)
                continue
            m = extract_momentum_sign_dual(inner, p)
            assert m is not None
            aligned = ((delta > 0.0) & (m < 0)) | ((delta < 0.0) & (m > 0))
            if meta.role == "ternary":
                s_phi = phi.abs().mean().clamp(min=meta.eps)
                s_theta = theta.abs().mean().clamp(min=meta.eps)
                q_s = torch.clamp(torch.round(phi / s_phi), -1.0, 1.0)
                q_f = torch.clamp(torch.round(theta / s_theta), -1.0, 1.0)
                flipped = q_f != q_s
                alpha = torch.where(
                    flipped,
                    torch.where(aligned, 0.90, 0.25),
                    torch.where(aligned, 0.88, 0.45),
                )
            else:
                alpha = torch.where(aligned, 0.85, 0.45)
            expected_after[pid] = (phi + alpha * delta).to(torch.bfloat16)

    # Now execute zero-sync vectorized consolidation and verify bit-exact match on EVERY tensor!
    opt._consolidate_all()
    for p in opt._unique_params:
        assert torch.equal(p.detach(), expected_after[id(p)])
        assert torch.equal(opt._slow_view_by_id[id(p)], expected_after[id(p)])

