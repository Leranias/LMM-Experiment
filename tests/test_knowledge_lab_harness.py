"""CPU unit tests for the Knowledge-Density Research Lab harness and iso-byte accounting."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from scripts.run_knowledge_lab import (
    assemble_interleaved_train_batches,
    build_fact_probe_suite,
    compute_empirical_tvm,
    evaluate_fact_probe,
    evaluate_heldout_val,
    run_single_experiment,
)
from src.config import load_train_config
from src.experiments import (
    ExperimentSpec,
    compute_packed_inference_bytes,
    discover_experiments,
    normalize_experiment_spec,
)
from src.model.dummy_model import DummyQwenHybridModel


class _WordTokenizer:
    """Fast deterministic word-level mock tokenizer with offset_mapping support for CPU tests."""

    def __init__(self) -> None:
        self.eos_token_id = 0
        self._vocab: dict[str, int] = {"<eos>": 0}

    def __len__(self) -> int:
        return max(1024, len(self._vocab) + 1)

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self._id(w) for w in text.replace("|", " | ").replace(":", " : ").replace(",", " , ").replace(".", " . ").split()]

    def __call__(
        self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False
    ) -> dict[str, list]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i].isspace():
                i += 1
                continue
            if text[i] in "|:,.":
                ids.append(self._id(text[i]))
                offsets.append((i, i + 1))
                i += 1
                continue
            j = i
            while j < n and not text[j].isspace() and text[j] not in "|:,.":
                j += 1
            ids.append(self._id(text[i:j]))
            offsets.append((i, j))
            i = j
        out: dict[str, list] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _tiny_cfg():
    cfg = load_train_config("configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml")
    return replace(
        cfg,
        precision=replace(cfg.precision, use_autocast=False),
        model=replace(
            cfg.model,
            vocab_size=2048,
            embed_dim=32,
            hidden_size=64,
            num_layers=4,
            num_heads=4,
            num_kv_heads=4,
            intermediate_size=128,
            max_seq_len=128,
            mla=replace(
                cfg.model.mla,
                num_heads=4,
                kv_lora_rank=16,
                q_lora_rank=32,
                qk_nope_head_dim=8,
                qk_rope_head_dim=8,
                v_head_dim=16,
            ),
            engram=replace(
                cfg.model.engram,
                layer_indices=(1, 3),
                table_size=64,
                num_heads=2,
                head_dim=8,
            ),
        ),
        data=replace(cfg.data, context_len=16, target_len=48),
        training=replace(cfg.training, device="cpu", batch_size=2, max_steps=4, warmup_steps=2),
    )


def test_packed_inference_bytes_accounts_ties_quant_engram_and_training_only() -> None:
    cfg = _tiny_cfg()
    model = DummyQwenHybridModel(cfg.model)
    base = compute_packed_inference_bytes(model)

    assert base["packed_total_mb"] > 0.0
    assert base["packed_linear_mb"] > 0.0
    assert base["packed_engram_mb"] > 0.0
    assert base["packed_embed_mb"] > 0.0
    assert base["training_only_mb"] == 0.0
    # Tied lm_head must NOT double-count embed_tokens
    expected_embed_bytes = (
        model.embed_tokens.weight.numel()
        + model.embed_in_proj.weight.numel()
        + model.embed_out_proj.weight.numel()
    ) * 2
    assert int(base["packed_embed_bytes"]) == expected_embed_bytes

    # Attaching a training-only MTP module must leave packed_total_mb untouched
    mtp = nn.Linear(64, 64, bias=False)
    mtp.training_only_for_inference = True  # type: ignore[attr-defined]
    model.mtp_head = mtp  # type: ignore[attr-defined]
    after_mtp = compute_packed_inference_bytes(model)
    assert after_mtp["packed_total_bytes"] == base["packed_total_bytes"]
    assert int(after_mtp["training_only_bytes"]) == 64 * 64 * 2

    # Marking an Engram embedding as INT4 (4-bit + 2B/row scale) reduces packed_engram_bytes
    eng = model.layers[1].engram
    assert eng is not None
    old_emb_bytes = eng.embeddings.weight.numel() * 2
    eng.embeddings.quant_bits = 4  # type: ignore[attr-defined]
    eng.embeddings.scale_bytes_per_row = 2  # type: ignore[attr-defined]
    after_int4 = compute_packed_inference_bytes(model)
    rows, dim = eng.embeddings.weight.shape
    expected_int4_bytes = rows * math.ceil(dim / 2) + rows * 2
    assert int(base["packed_engram_bytes"] - after_int4["packed_engram_bytes"]) == (
        old_emb_bytes - expected_int4_bytes
    )


def test_fact_probe_suite_zero_paraphrase_leakage_and_exact_spans() -> None:
    tok = _WordTokenizer()
    suite = build_fact_probe_suite(tok, num_probe=64, num_bridge=16, seed=1234)
    assert suite.num_probe == 64
    assert suite.num_bridge == 16
    assert len(suite.literal_examples) == 64
    assert len(suite.paraphrase_examples) == 64
    # Training fact corpus must contain: 64 probe literal + 16*2 bridge (lit + para) = 96 sequences
    assert len(suite.train_fact_sequences) == 64 + 16 * 2

    # Ensure zero probe entities ever appear in Template B inside train_fact_sequences
    para_marker = tok._id("Profile")
    probe_last_ids = {tok._id(f.last) for f in suite.probe_facts}
    bridge_last_ids = {tok._id(f.last) for f in suite.bridge_facts}
    for seq in suite.train_fact_sequences:
        if seq[0] == para_marker:
            # Template B starts with ["Profile", "of", <Last>, ",", <First>, ...]
            ent_pair = (seq[4], seq[2])
            assert any(
                tok._id(bf.first) == ent_pair[0] and tok._id(bf.last) == ent_pair[1]
                for bf in suite.bridge_facts
            )
            assert not any(
                tok._id(pf.first) == ent_pair[0] and tok._id(pf.last) == ent_pair[1]
                for pf in suite.probe_facts
            )
    assert probe_last_ids or bridge_last_ids


def test_tvm_interpolation_and_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    base_traj = [
        {"unique_source_tokens_seen": 1000, "val_loss": 6.0},
        {"unique_source_tokens_seen": 2000, "val_loss": 5.0},
        {"unique_source_tokens_seen": 4000, "val_loss": 4.0},
    ]
    fast_traj = [
        {"unique_source_tokens_seen": 1000, "val_loss": 4.5},
        {"unique_source_tokens_seen": 2000, "val_loss": 4.0},
        {"unique_source_tokens_seen": 4000, "val_loss": 3.5},
    ]
    assert compute_empirical_tvm(fast_traj, base_traj, metric_key="val_loss") == 2.0

    tok = _WordTokenizer()
    cfg = _tiny_cfg()
    suite = build_fact_probe_suite(tok, num_probe=16, num_bridge=4, seed=42)
    fw = torch.randint(1, 500, (16, 64), dtype=torch.int32)
    val = torch.randint(1, 500, (4, 64), dtype=torch.int32)
    batches, meta = assemble_interleaved_train_batches(
        fw, suite, num_steps=4, batch_size=2, fact_fraction=0.25, seed=42
    )
    registry = discover_experiments()
    spec = normalize_experiment_spec(registry["baseline_40m"])
    summary = run_single_experiment(
        spec,
        cfg,
        train_batches=batches,
        val_windows=val,
        fact_suite=suite,
        data_meta=meta,
        eos_id=0,
        steps=4,
        eval_every=2,
        output_dir=tmp_path,
        verbose=False,
    )
    assert (tmp_path / "baseline_40m.json").is_file()
    assert len(summary["eval_trajectory"]) == 2
    assert summary["packed_total_mb"] > 0.0
    assert summary["unique_source_tokens_seen"] == 4 * 2 * 64
    assert summary["total_train_tokens_processed"] == 4 * 2 * 64
    assert summary["tvm"]["tvm_val_loss_unique"] == 1.0
