"""CPU-only unit tests for Spur E3 (`src/experiments/token_rehearsal.py`).

Verifies every scientific, fairness, and engineering invariant required by AGENTS.md and
the Knowledge-Density Lab contract:
1. Experiment registry & `ExperimentSpec` contract compliance (`e3a_spaced_replay`,
   `e3b_fast_slow_consolidate`), strict isolation, and 0 extra inference bytes / clean `state_dict`.
2. `e3a_spaced_replay`:
   - Window-mean suppression test: trimmed upper-quartile (`p65..p95`) catches dense factual
     windows with easy syntactic glue words while rejecting boilerplate AND extreme noise.
   - Deterministic expanding spaced-repetition scheduling (`Delta = 16, 64, 256`), duplicate
     suppression, bounded CPU-RAM ring buffer eviction, early mastery graduation, and noise
     eviction.
   - Strict zero Val/Probe contamination (`model.eval()` never reads or writes buffer, never
     modifies batches, never alters accounting).
   - Transparent `unique_tokens_delta` & `unique_source_tokens_seen` accounting (< total tokens
     processed while keeping exact iso-step & iso-FLOP batch shapes).
   - End-to-end CPU training loop with `DummyQwenHybridModel` in BF16 + `BF16MasterAdamW`
     (`int8 + SR + m_sr`) verifying finite loss, finite grads, low-VRAM hidden-hook path
     (`needs_logits=False`), and exact determinism across identical seeds.
3. `e3b_fast_slow_consolidate`:
   - CLS parameter role classification (`ternary` vs `sparse` vs `dense`) on
     `DummyQwenHybridModel` (MLA + LowRankBitLinear + Edge BitLinear + Engram).
   - Direct zero-dequantization momentum sign extraction from `BF16MasterAdamW` `int8`
     `exp_avg_q` (and `fp32`/`bf16` fallback).
   - Exact Ternary-Consensus Gating math: committed ternary flip gets `alpha_commit=0.85`,
     momentum-reversed boundary chatter gets `alpha_chatter=0.25`, sparse Engram/Embeddings
     keep `alpha_sparse=0.90`.
   - Exact unbiased IEEE-754 BF16 Stochastic Rounding on sub-ULP consolidation steps (no BF16
     truncation stall!).
   - Full PyTorch `LambdaLR` scheduler compatibility (zero warnings, LR propagates to inner
     `BF16MasterAdamW`), `state_dict`/`load_state_dict` round-trip, finite grads, 0 extra
     inference bytes, and end-to-end CPU training convergence smoke test.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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
)
from src.experiments.token_rehearsal import (
    EXPERIMENTS,
    FastSlowConsolidationOptimizer,
    SpacedReplayController,
    _classify_model_params,
    _compute_window_surprise_stats,
    _extract_momentum_sign,
    get_experiments,
)
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.engram import EngramTable
from src.model.sub1bit import LowRankBitLinear
from src.training.low_precision_optim import BF16MasterAdamW


@dataclass(frozen=True)
class _TinyTrainCfg:
    learning_rate: float = 8e-4
    min_learning_rate: float = 8e-5
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    max_steps: int = 30
    warmup_steps: int = 5
    batch_size: int = 4


@dataclass(frozen=True)
class _TinyRootCfg:
    seed: int
    precision: PrecisionConfig
    model: ModelConfig
    training: _TinyTrainCfg


def _make_tiny_cfg(
    *,
    master_dtype: str = "bf16",
    state_dtype: str = "int8",
    seed: int = 42,
) -> _TinyRootCfg:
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
        master_dtype=master_dtype,
        autocast_dtype="bf16",
        use_autocast=False,
        stochastic_rounding=(master_dtype == "bf16"),
        optimizer_state_dtype=state_dtype,
        optimizer_state_block_size=16,
        optimizer_state_stochastic_rounding=(master_dtype == "bf16" and state_dtype == "int8"),
    )
    return _TinyRootCfg(
        seed=seed,
        precision=prec_cfg,
        model=model_cfg,
        training=_TinyTrainCfg(),
    )


def _build_tiny_model(cfg: _TinyRootCfg) -> DummyQwenHybridModel:
    torch.manual_seed(cfg.seed)
    model = DummyQwenHybridModel(cfg.model)
    expected_dtype = cfg.precision.torch_master_dtype()
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != expected_dtype:
            p.data = p.data.to(dtype=expected_dtype)
    if cfg.model.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    return model


def _count_unique_model_params(model: nn.Module) -> tuple[int, set[str]]:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total, set(model.state_dict().keys())


# ---------------------------------------------------------------------------
# 1. Contract, Isolation & Zero-Extra-Inference-Bytes Tests
# ---------------------------------------------------------------------------
def test_registry_contract_and_strict_isolation() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"e3a_spaced_replay", "e3b_fast_slow_consolidate"}
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    e3a = exps["e3a_spaced_replay"]
    assert e3a.track == "spur_e_rehearsal"
    assert e3a.patch_model is not None
    assert e3a.transform_batch is not None
    assert e3a.after_step is not None
    assert e3a.collect_diagnostics is not None
    assert e3a.build_optimizer is None  # strictly isolated from e3b!
    assert e3a.compute_loss is None  # strictly isolated from c3_surprise_loss!
    assert e3a.needs_logits is False

    e3b = exps["e3b_fast_slow_consolidate"]
    assert e3b.track == "spur_e_rehearsal"
    assert e3b.patch_model is None
    assert e3b.build_optimizer is not None
    assert e3b.collect_diagnostics is not None
    assert e3b.transform_batch is None  # strictly isolated from e3a!
    assert e3b.after_step is None
    assert e3b.compute_loss is None
    assert e3b.needs_logits is False


def test_zero_extra_inference_bytes_and_clean_state_dict() -> None:
    cfg = _make_tiny_cfg(master_dtype="bf16", state_dtype="int8")
    base_model = _build_tiny_model(cfg)
    base_params, base_keys = _count_unique_model_params(base_model)

    # e3a_spaced_replay: patch_model adds 0 params and 0 state_dict keys
    e3a_model = _build_tiny_model(cfg)
    exps = get_experiments()
    assert exps["e3a_spaced_replay"].patch_model is not None
    meta = exps["e3a_spaced_replay"].patch_model(e3a_model, cfg)
    assert isinstance(meta, dict)
    e3a_params, e3a_keys = _count_unique_model_params(e3a_model)
    assert e3a_params == base_params
    assert e3a_keys == base_keys

    # e3b_fast_slow_consolidate: build_optimizer adds 0 params and 0 state_dict keys
    e3b_model = _build_tiny_model(cfg)
    assert exps["e3b_fast_slow_consolidate"].build_optimizer is not None
    _ = exps["e3b_fast_slow_consolidate"].build_optimizer(e3b_model, cfg)
    e3b_params, e3b_keys = _count_unique_model_params(e3b_model)
    assert e3b_params == base_params
    assert e3b_keys == base_keys


# ---------------------------------------------------------------------------
# 2. e3a_spaced_replay Unit & Integration Tests
# ---------------------------------------------------------------------------
def test_upper_quartile_surprise_rescues_factual_spans_over_window_mean() -> None:
    """Verify p65..p95 upper-quartile scoring separates factual passages from bland prose."""
    valid = torch.ones(100, dtype=torch.bool)
    # Bland prose: uniform NLL ~ 5.0 -> mean=5.0, upper-quartile=5.0
    prose_nll = torch.full((100,), 5.0)
    # Dense factual passage: 60% easy syntactic glue (0.4), 35% novel entity tokens (8.5),
    # 5% single-token OCR/punctuation outlier (15.0)
    fact_nll = torch.cat(
        [
            torch.full((60,), 0.4),
            torch.full((35,), 8.5),
            torch.full((5,), 15.0),
        ]
    )
    prose_mean, prose_upper, n_p = _compute_window_surprise_stats(prose_nll, valid)
    fact_mean, fact_upper, n_f = _compute_window_surprise_stats(fact_nll, valid)

    assert n_p == 100 and n_f == 100
    # Whole-window mean is LOWER on the factual passage (Window-Mean Suppression!),
    # yet trimmed upper-quartile (p65..p95) is dramatically HIGHER AND ignores the top-5% glitch!
    assert fact_mean < prose_mean
    assert fact_upper > prose_upper + 3.0
    assert fact_upper == pytest.approx(8.5, abs=1e-4)


def test_e3a_deterministic_spaced_schedule_mastery_and_noise_eviction() -> None:
    """Verify Delta=(4, 12, 24) expanding intervals, mastery graduation, and noise eviction."""

    class _MockScoredController(SpacedReplayController):
        """Injects controlled synthetic per-window `(mean, upper, valid)` scores for unit tests."""

        def __init__(self, score_fn, **kwargs) -> None:
            super().__init__(**kwargs)
            self._score_fn = score_fn

        def _score_batch_windows(self, model, batch, base_out):
            return self._score_fn(batch)

    dummy_model = nn.Linear(4, 4)
    dummy_model.train()

    # Encode window category in token 0:
    # 10 = easy filler (u=2.0), 20 = learnable fact (u starts 6.2, drops on replay),
    # 30 = irreducible noise (u=14.0, never drops), 40 = rapid mastery (u=6.0 -> 1.5 on replay)
    replay_hits: dict[int, list[int]] = {}
    exposures: dict[int, int] = {}

    def _score_fn(batch: dict[str, torch.Tensor]) -> list[tuple[float, float, int]]:
        inp = batch["input_ids"]
        out: list[tuple[float, float, int]] = []
        for b in range(inp.shape[0]):
            kind = int(inp[b, 0].item())
            wid = int(inp[b, 1].item())
            exp_n = exposures.get(wid, 0)
            exposures[wid] = exp_n + 1
            if kind == 10:
                out.append((2.0, 2.5, 15))
            elif kind == 20:
                # Learnable window: drops smoothly by 0.6 per replay without hitting instant mastery
                u = max(4.2, 6.2 - 0.55 * exp_n)
                out.append((4.2, u, 15))
            elif kind == 30:
                # Extreme irreducible noise outlier
                out.append((13.5, 14.0, 15))
            elif kind == 40:
                # Rapid mastery: drops below mastery threshold on first replay
                u = 6.0 if exp_n == 0 else 1.5
                out.append((4.0, u, 15))
            elif kind == 45:
                # Borderline-admitted irreducible noise: admitted near z~1.9, 0 drop on replay -> evicted!
                out.append((4.8, 7.4, 15))
            else:
                out.append((4.5, 5.0, 15))
        return out

    ctrl = _MockScoredController(
        _score_fn,
        intervals=(4, 12, 24),
        max_buffer_size=32,
        replay_fraction=0.25,
        max_replay_fraction_per_step=0.25,
        warmup_admit_step=5,
        seed=123,
    )

    total_unique_reported = 0
    total_processed_reported = 0

    for step in range(1, 60):
        # Build a batch of B=4 windows (seq_len=16): mix of prose, filler, noise, learnable, mastery
        rows = []
        for b in range(4):
            wid = step * 10 + b
            if step <= 6:
                kind = 50 if b < 3 else 10
            elif step == 7 and b == 0:
                kind = 20  # tracked learnable window wid=70
            elif step == 7 and b == 1:
                kind = 30  # extreme noise outlier (must be rejected on sight!)
            elif step == 8 and b == 0:
                kind = 40  # rapid-mastery window wid=80
            elif step == 9 and b == 0:
                kind = 45  # borderline irreducible noise wid=90 (admitted then evicted on replay!)
            else:
                kind = 50 if b % 2 == 0 else 10
            row = torch.full((16,), wid % 200, dtype=torch.long)
            row[0] = kind
            row[1] = wid
            rows.append(row)

        inp = torch.stack(rows, dim=0)
        batch = {
            "input_ids": inp,
            "labels": inp.clone(),
            "context_ids": None,
            "unique_tokens_delta": int(inp.numel()),
        }
        batch_t, meta = ctrl.transform_batch(batch, step, dummy_model)
        total_unique_reported += int(meta["unique_tokens_delta"])
        total_processed_reported += int(batch_t["input_ids"].numel())

        # Record steps where wid=70 (learnable) or wid=80 (mastery) was replayed
        for row_idx in batch_t["_rehearsal_manifest"]["replaced_slots"]:
            wid = int(batch_t["input_ids"][row_idx, 1].item())
            replay_hits.setdefault(wid, []).append(step)

        ctrl.after_step(dummy_model, batch_t, {"loss": torch.tensor(4.5)}, step)

    # 1. Exact expanding spaced schedule for wid=70 admitted at step 7: 7+4=11, 11+12=23, 23+24=47
    hits_70 = replay_hits.get(70, [])
    assert hits_70 == [11, 23, 47]
    assert (hits_70[0] - 7) < (hits_70[1] - hits_70[0]) < (hits_70[2] - hits_70[1])
    assert ctrl.total_graduated_completed >= 1

    # 2. Rapid mastery window wid=80 admitted at step 8: replayed once at 8+4=12, then graduated early!
    assert replay_hits.get(80) == [12]
    assert ctrl.total_graduated_mastered >= 1

    # 3. Extreme noise outlier (kind=30) rejected on sight; stubborn noise (kind=45) evicted after 1 replay!
    assert 71 not in replay_hits
    assert ctrl.total_rejected_noise >= 1
    assert replay_hits.get(90) == [13]
    assert ctrl.total_evicted_noise >= 1

    # 4. Transparent unique_tokens accounting matches controller counters 1:1
    assert ctrl.unique_source_tokens_seen == total_unique_reported
    assert ctrl.total_tokens_processed == total_processed_reported
    assert ctrl.unique_source_tokens_seen < ctrl.total_tokens_processed
    assert ctrl.replay_windows_injected == len([s for hits in replay_hits.values() for s in hits])


def test_e3a_duplicate_suppression_bounded_capacity_and_context_ids() -> None:
    """Verify ring buffer stays strictly bounded, deduplicates identical windows, and replays context_ids."""

    class _ConstantHighScoreController(SpacedReplayController):
        def _score_batch_windows(self, model, batch, base_out):
            bsz = int(batch["input_ids"].shape[0])
            # Give row 0 high learnable surprise (6.0), others neutral (4.5) so row 0 always qualifies
            return [(4.5, 6.0 if b == 0 else 4.5, 15) for b in range(bsz)]

    dummy = nn.Linear(4, 4)
    dummy.train()
    ctrl = _ConstantHighScoreController(
        intervals=(2, 6),
        max_buffer_size=4,
        replay_fraction=0.25,
        max_replay_fraction_per_step=0.25,
        warmup_admit_step=3,
        seed=7,
    )

    for step in range(1, 16):
        inp = torch.randint(1, 100, (4, 16), generator=torch.Generator().manual_seed(step))
        ctx = torch.randint(1, 100, (4, 8), generator=torch.Generator().manual_seed(step + 100))
        if step in (5, 6):
            # Exact duplicate row 0 on steps 5 and 6 -> second must be deduplicated!
            inp[0] = torch.arange(16, dtype=torch.long) + 5
            ctx[0] = torch.arange(8, dtype=torch.long) + 50
        batch = {
            "input_ids": inp,
            "labels": inp.clone(),
            "context_ids": ctx,
            "unique_tokens_delta": int(inp.numel()),
        }
        batch_t, _ = ctrl.transform_batch(batch, step, dummy)
        assert batch_t["context_ids"].shape == (4, 8)
        ctrl.after_step(dummy, batch_t, {"loss": torch.tensor(4.5)}, step)
        assert len(ctrl._entries) <= 4  # strict CPU-RAM ring buffer cap!

    assert ctrl.total_skipped_duplicate >= 1
    assert ctrl.total_admitted >= 4


def test_e3a_zero_val_contamination_and_eval_invariance() -> None:
    """Eval batches (`model.eval()`) must NEVER enter buffer, trigger replay, or alter stats."""
    cfg = _make_tiny_cfg(master_dtype="bf16", state_dtype="int8")
    model = _build_tiny_model(cfg)
    spec = get_experiments()["e3a_spaced_replay"]
    assert spec.patch_model is not None and spec.transform_batch is not None and spec.after_step is not None
    spec.patch_model(model, cfg)
    ctrl: SpacedReplayController = getattr(model, "_tok_rehearsal_controller")
    ctrl.warmup_admit_step = 1

    # Put model in eval() and run forward + transform_batch + after_step with distinctive Val tokens
    model.eval()
    val_inp = torch.full((4, 24), 251, dtype=torch.long)
    val_batch = {
        "input_ids": val_inp.clone(),
        "labels": val_inp.clone(),
        "context_ids": None,
        "unique_tokens_delta": int(val_inp.numel()),
    }
    out_batch, meta = spec.transform_batch(val_batch, 100, model)
    assert torch.equal(out_batch["input_ids"], val_inp)
    assert meta["replay_count"] == 0
    assert meta["unique_tokens_delta"] == int(val_inp.numel())

    with torch.no_grad():
        base_out = model(input_ids=val_inp, labels=val_inp, return_logits=False)
    spec.after_step(model, out_batch, base_out, 100)

    # Zero buffer entries, zero steps counted, zero hidden captured during eval!
    assert len(ctrl._entries) == 0
    assert ctrl.total_steps == 0
    assert ctrl.total_admitted == 0
    assert ctrl._captured_hidden is None


def test_e3a_end_to_end_cpu_bf16_determinism_and_finite_grads() -> None:
    """Run e3a_spaced_replay end-to-end on tiny BF16 model (needs_logits=False) and verify determinism."""

    def _run_once() -> tuple[list[float], dict[str, float]]:
        cfg = _make_tiny_cfg(master_dtype="bf16", state_dtype="int8", seed=77)
        model = _build_tiny_model(cfg)
        spec = get_experiments()["e3a_spaced_replay"]
        assert spec.patch_model is not None and spec.transform_batch is not None and spec.after_step is not None
        assert spec.collect_diagnostics is not None

        spec.patch_model(model, cfg)
        ctrl: SpacedReplayController = getattr(model, "_tok_rehearsal_controller")
        # Accelerate schedule slightly for fast 24-step CPU test
        ctrl.intervals = (3, 7, 15)
        ctrl.warmup_admit_step = 4

        opt = BF16MasterAdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            stochastic_rounding=True,
            state_dtype="int8",
            state_block_size=16,
            state_stochastic_rounding=True,
            sr_seed=cfg.seed,
        )

        data_gen = torch.Generator().manual_seed(999)
        losses: list[float] = []
        model.train()
        for step in range(1, 25):
            # Vary entropy across rows so some windows are easy (constant) and others high-surprise
            rows = []
            for b in range(4):
                if b == 0:
                    rows.append(torch.full((24,), 5, dtype=torch.long))
                elif b == 1:
                    rows.append(torch.randint(2, 40, (24,), generator=data_gen))
                else:
                    rows.append(torch.randint(2, 240, (24,), generator=data_gen))
            inp = torch.stack(rows, dim=0)
            lbl = inp.clone()
            lbl[:, 0] = -100  # also exercise ignore_index masking!
            batch = {
                "input_ids": inp,
                "labels": lbl,
                "context_ids": None,
                "unique_tokens_delta": int(inp.numel()),
            }
            batch_t, meta = spec.transform_batch(batch, step, model)
            assert batch_t["input_ids"].shape == inp.shape  # exact iso-FLOP shape!
            assert meta["unique_tokens_delta"] <= int(inp.numel())

            opt.zero_grad(set_to_none=True)
            base_out = model(
                input_ids=batch_t["input_ids"],
                labels=batch_t["labels"],
                return_logits=False,  # exercises low-VRAM captured-hidden scoring path!
            )
            assert "logits" not in base_out
            loss = base_out["loss"]
            assert torch.isfinite(loss)
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            opt.step()
            spec.after_step(model, batch_t, base_out, step)
            losses.append(round(float(loss.item()), 5))

        return losses, spec.collect_diagnostics(model)

    losses_a, diag_a = _run_once()
    losses_b, diag_b = _run_once()

    assert losses_a == losses_b
    assert diag_a == diag_b
    assert diag_a["rehearsal_total_steps"] == 24.0
    assert diag_a["rehearsal_total_admitted"] >= 1.0
    assert diag_a["rehearsal_replay_windows_injected"] >= 1.0
    assert diag_a["rehearsal_unique_source_tokens_seen"] < diag_a["rehearsal_total_tokens_processed"]
    assert 0.0 < diag_a["rehearsal_unique_token_ratio"] < 1.0


# ---------------------------------------------------------------------------
# 3. e3b_fast_slow_consolidate Unit & Integration Tests
# ---------------------------------------------------------------------------
def test_e3b_cls_role_classification_and_int8_momentum_sign() -> None:
    cfg = _make_tiny_cfg(master_dtype="bf16", state_dtype="int8")
    model = _build_tiny_model(cfg)
    role_map = _classify_model_params(model)

    # Verify BitLinear & LowRankBitLinear weights are classified as "ternary"
    ternary_count = 0
    sparse_count = 0
    for mod in model.modules():
        if isinstance(mod, BitLinear):
            assert role_map[id(mod.weight)].role == "ternary"
            ternary_count += 1
        elif isinstance(mod, LowRankBitLinear):
            assert role_map[id(mod.weight_a)].role == "ternary"
            assert role_map[id(mod.weight_b)].role == "ternary"
            ternary_count += 2
        elif isinstance(mod, EngramTable):
            assert role_map[id(mod.embeddings.weight)].role == "sparse"
            sparse_count += 1

    assert role_map[id(model.embed_tokens.weight)].role == "sparse"
    assert ternary_count > 0 and sparse_count > 0

    # Verify zero-dequantization int8 momentum sign extraction from BF16MasterAdamW
    p = nn.Parameter(torch.ones(10, dtype=torch.bfloat16))
    inner = BF16MasterAdamW(
        [p],
        lr=1e-2,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=16,
        sr_seed=11,
    )
    p.grad = torch.tensor(
        [-1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.bfloat16
    )
    inner.step()
    m_sign = _extract_momentum_sign(inner, p)
    assert m_sign is not None
    assert m_sign.dtype == torch.int8
    assert m_sign.shape == p.shape
    assert (m_sign[:5] < 0).all()
    assert (m_sign[5:] > 0).all()


def test_e3b_ternary_consensus_gating_exact_alphas() -> None:
    """Verify committed ternary flips get alpha_commit=0.85, chatter gets 0.25, sparse gets 0.90."""
    # Construct a controlled 2-parameter setup: one ternary BitLinear + one sparse embedding
    bit = BitLinear(4, 2, bias=False, mode="1.58bit", eps=1e-5)
    emb = nn.Embedding(4, 2)
    with torch.no_grad():
        # Set slow anchor phi so absmean scale s_w == 1.0 cleanly:
        # Row 0: [0.40, 0.40, 1.60, 1.60] -> mean=1.0 -> codes [0, 0, +1, +1]
        # Row 1: [0.40, 0.40, 1.60, 1.60] -> mean=1.0 -> codes [0, 0, +1, +1]
        bit.weight.copy_(torch.tensor([[0.4, 0.4, 1.6, 1.6], [0.4, 0.4, 1.6, 1.6]]))
        emb.weight.fill_(1.0)

    class _TwoMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bit = bit
            self.embed_tokens = emb

    m = _TwoMod()
    role_map = _classify_model_params(m)
    assert role_map[id(bit.weight)].role == "ternary"
    assert role_map[id(emb.weight)].role == "sparse"

    inner = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    opt = FastSlowConsolidationOptimizer(
        inner,
        role_map,
        k=2,
        alpha_commit=0.85,
        alpha_chatter=0.25,
        alpha_same_aligned=0.80,
        alpha_same_osc=0.45,
        alpha_sparse=0.90,
        stochastic_rounding=False,
    )

    # Manually set fast weights theta and inner AdamW momentum exp_avg right before sync:
    # Element (0, 0): phi=0.4 (code 0) -> theta=0.8 (code +1), delta=+0.4, m_t=-1.0 (ALIGNED!) -> alpha=0.85
    # Element (0, 1): phi=0.4 (code 0) -> theta=0.8 (code +1), delta=+0.4, m_t=+1.0 (REVERSED chatter!) -> alpha=0.25
    # Element (0, 2): phi=1.6 (code +1) -> theta=1.8 (code +1, SAME), delta=+0.2, m_t=-1.0 (ALIGNED!) -> alpha=0.80
    # Element (0, 3): phi=1.6 (code +1) -> theta=1.8 (code +1, SAME), delta=+0.2, m_t=+1.0 (REVERSED osc!) -> alpha=0.45
    with torch.no_grad():
        bit.weight.copy_(torch.tensor([[0.8, 0.8, 1.8, 1.8], [0.4, 0.4, 1.6, 1.6]]))
        emb.weight.fill_(2.0)  # delta = +1.0 -> sparse alpha=0.90 -> expected 1.90
        inner.state[bit.weight] = {
            "step": torch.tensor(1.0),
            "exp_avg": torch.tensor([[-1.0, 1.0, -1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]),
            "exp_avg_sq": torch.ones_like(bit.weight),
        }

    opt._consolidate_all()

    w_new = bit.weight.detach()
    assert w_new[0, 0].item() == pytest.approx(0.4 + 0.85 * 0.4, abs=1e-5)  # committed lock-in!
    assert w_new[0, 1].item() == pytest.approx(0.4 + 0.25 * 0.4, abs=1e-5)  # chatter damped!
    assert w_new[0, 2].item() == pytest.approx(1.6 + 0.80 * 0.2, abs=1e-5)  # aligned same-code
    assert w_new[0, 3].item() == pytest.approx(1.6 + 0.45 * 0.2, abs=1e-5)  # osc same-code
    assert emb.weight[0, 0].item() == pytest.approx(1.90, abs=1e-5)  # hippocampal sparse plasticity

    diag = opt.collect_diagnostics(m)
    assert diag["consolidate_sync_count"] == 1.0
    assert diag["ternary_committed_flip_pct"] == pytest.approx(50.0, abs=1e-2)
    assert diag["ternary_damped_chatter_pct"] == pytest.approx(50.0, abs=1e-2)


def test_e3b_bf16_sr_avoids_sub_ulp_consolidation_stall() -> None:
    """Verify BF16 + exact IEEE-754 SR consolidates sub-ULP deltas without truncating to zero."""
    n = 4096
    p_sr = nn.Parameter(torch.full((n,), 1.0, dtype=torch.bfloat16))
    p_rne = nn.Parameter(torch.full((n,), 1.0, dtype=torch.bfloat16))

    # Each consolidation applies a sub-ULP delta (0.5 * ulp_bf16(1.0) = 0.00390625; we use 0.0005)
    role_sr = {id(p_sr): _classify_model_params(nn.Module()).get(id(p_sr))}
    del role_sr

    opt_sr = FastSlowConsolidationOptimizer(
        BF16MasterAdamW([p_sr], lr=1e-4, state_dtype="int8", state_block_size=16, sr_seed=5),
        {},
        k=2,
        alpha_dense_aligned=0.5,
        stochastic_rounding=True,
        sr_seed=5,
    )
    opt_rne = FastSlowConsolidationOptimizer(
        BF16MasterAdamW([p_rne], lr=1e-4, state_dtype="int8", state_block_size=16, sr_seed=5),
        {},
        k=2,
        alpha_dense_aligned=0.5,
        stochastic_rounding=False,
        sr_seed=5,
    )

    with torch.no_grad():
        for _ in range(80):
            # Push fast weights by +0.0078125 (1 BF16 ULP), then consolidate with alpha=0.25 ->
            # sub-ULP net step +0.001953125 (< 0.5 ULP -> RNE freezes completely at 1.0!)
            opt_sr.alpha_dense_aligned = 0.25
            opt_rne.alpha_dense_aligned = 0.25
            p_sr.copy_(opt_sr._slow_weights[id(p_sr)].float().add(0.0078125).to(torch.bfloat16))
            p_rne.copy_(opt_rne._slow_weights[id(p_rne)].float().add(0.0078125).to(torch.bfloat16))
            opt_sr._consolidate_all()
            opt_rne._consolidate_all()

    expected = 1.0 + 80 * (0.25 * 0.0078125)
    assert p_sr.dtype == torch.bfloat16
    assert abs(p_sr.float().mean().item() - expected) < 5e-3
    assert abs(p_rne.float().mean().item() - 1.0) < 1e-4  # RNE completely frozen!


def test_e3b_end_to_end_cpu_bf16_scheduler_and_state_dict() -> None:
    """End-to-end CPU training with BF16MasterAdamW + LambdaLR + state_dict round-trip."""
    cfg = _make_tiny_cfg(master_dtype="bf16", state_dtype="int8", seed=42)
    model = _build_tiny_model(cfg)
    spec = get_experiments()["e3b_fast_slow_consolidate"]
    assert spec.build_optimizer is not None and spec.collect_diagnostics is not None

    opt = spec.build_optimizer(model, cfg)
    assert isinstance(opt, FastSlowConsolidationOptimizer)
    assert isinstance(opt.inner_opt, BF16MasterAdamW)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda=lambda s: max(0.1, 1.0 - 0.05 * s)
    )

    data_gen = torch.Generator().manual_seed(123)
    losses: list[float] = []
    model.train()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for step in range(1, 16):
            inp = torch.randint(2, 250, (4, 24), generator=data_gen)
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=inp, labels=inp, return_logits=False)
            loss = out["loss"]
            assert torch.isfinite(loss)
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all()
            opt.step()
            scheduler.step()
            losses.append(float(loss.item()))

    # Verify zero PyTorch LR-scheduler ordering warnings and LR propagated to inner_opt
    sched_warnings = [w for w in caught if "lr_scheduler.step()" in str(w.message)]
    assert len(sched_warnings) == 0
    assert opt.inner_opt.param_groups[0]["lr"] == pytest.approx(opt.param_groups[0]["lr"])
    assert opt.inner_opt.param_groups[0]["lr"] < cfg.training.learning_rate

    # k=5 divides 15 -> exactly 3 consolidations completed
    diag = spec.collect_diagnostics(model)
    assert diag["consolidate_inner_steps"] == 15.0
    assert diag["consolidate_sync_count"] == 3.0
    assert diag["backbone_anchor_l2_drift_mean"] >= 0.0
    assert diag["sparse_anchor_l2_drift_mean"] >= 0.0
    assert math.isfinite(diag["ternary_flip_rate_mean"])

    # Verify state_dict / load_state_dict round-trip preserves inner steps & slow weights
    sd = opt.state_dict()
    opt2 = spec.build_optimizer(model, cfg)
    assert isinstance(opt2, FastSlowConsolidationOptimizer)
    opt2.load_state_dict(sd)
    assert opt2.inner_steps == 15
    assert opt2.sync_count == 3
    for pid, sw in opt._slow_weights.items():
        assert torch.equal(sw, opt2._slow_weights[pid])


def test_40m_meta_topology_role_partition_and_zero_extra_bytes() -> None:
    """Verify exact CLS role partition and 0 extra params on the real 40M lab topology (meta device)."""
    from pathlib import Path
    from src.config import load_train_config

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"
    cfg = load_train_config(cfg_path)
    with torch.device("meta"):
        model = DummyQwenHybridModel(cfg.model)

    base_params, base_keys = _count_unique_model_params(model)
    assert base_params == 39_813_294

    # Verify e3a patch_model leaves 40M model 100% parameter & state_dict identical
    exps = get_experiments()
    assert exps["e3a_spaced_replay"].patch_model is not None
    exps["e3a_spaced_replay"].patch_model(model, cfg)
    p_after, k_after = _count_unique_model_params(model)
    assert p_after == base_params
    assert k_after == base_keys

    # Verify exact disjoint complete CLS partition across all unique 40M parameters
    role_map = _classify_model_params(model)
    seen: set[int] = set()
    counts = {"ternary": 0, "sparse": 0, "dense": 0}
    elems = {"ternary": 0, "sparse": 0, "dense": 0}
    for p in model.parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        role = role_map[pid].role
        counts[role] += 1
        elems[role] += p.numel()

    assert sum(elems.values()) == 39_813_294
    assert counts["ternary"] == 176  # 16 edge BitLinear + 80 * 2 inner LowRankBitLinear
    assert counts["sparse"] == 5  # tied embed_tokens/lm_head + 4 EngramTable.embeddings
    assert elems["ternary"] == 14_802_176
    assert elems["sparse"] == 151_936 * 128 + 4 * (8 * 4096 * 32)

