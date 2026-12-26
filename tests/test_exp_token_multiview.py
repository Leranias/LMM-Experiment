"""CPU-only unit tests for Spur E multi-view token-multiplier experiments (`src/experiments/token_multiview.py`).

Verifies:
- ExperimentSpec contract compatibility and 0 extra inference bytes / 0 state_dict changes.
- Sentinel ID allocation for Qwen2.5 (151,936 / 151,665) and small synthetic vocabularies.
- Strict `(B, T)` token-count preservation, determinism, and valid token ID bounds.
- Zero label leakage (unique-token no-duplication proof, masked sentinel & jump-landing labels,
  supervised bidirectional targets, EOS-segment isolation, supervised count <= baseline).
- High Engram 3-gram preservation (>94% for FIM) and unsupervised IDF salience enrichment (`e1b`).
- Eval-mode bypass (100% pure L2R evaluation) and `context_ids` boundary respect.
- End-to-end CPU forward/backward with finite gradients on `DummyQwenHybridModel` (MLA+LowRank+Engram).
"""

from __future__ import annotations

from collections import Counter
import math

import pytest
import torch

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MLAConfig,
    MambaAdapterConfig,
    ModelConfig,
)
from src.data.streaming import build_packed_pretrain_labels
from src.experiments.token_multiview import (
    EXPERIMENTS,
    IGNORE_INDEX,
    apply_fim_batch,
    apply_span_denoise_batch,
    collect_multiview_diagnostics,
    get_experiments,
    resolve_sentinel_ids,
)
from src.model.dummy_model import DummyQwenHybridModel


def _build_tiny_mla_model(vocab_size: int = 256, max_seq_len: int = 128) -> DummyQwenHybridModel:
    cfg = ModelConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        num_layers=4,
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
    return DummyQwenHybridModel(cfg)


def test_experiment_registry_and_zero_extra_inference_bytes() -> None:
    exps = get_experiments()
    assert set(exps.keys()) == {"e1_fim_multiview", "e1b_span_denoise_aux"}
    assert set(EXPERIMENTS.keys()) == set(exps.keys())

    model = _build_tiny_mla_model()
    base_breakdown = model.parameter_breakdown()
    base_state_keys = list(model.state_dict().keys())

    for name, spec in exps.items():
        assert spec.name == name
        assert spec.track == "spur_e_multiview"
        assert isinstance(spec.description, str) and len(spec.description) > 10
        assert spec.build_optimizer is None
        assert spec.compute_loss is None
        assert spec.transform_batch is not None
        assert spec.collect_diagnostics is not None
        assert spec.needs_logits is False

        meta = spec.patch_model(model, None)
        assert isinstance(meta, dict)
        assert meta.get("extra_inference_bytes") == 0
        # 0 extra params, 0 state_dict modifications -> guaranteed 0 extra inference bytes
        assert model.parameter_breakdown() == base_breakdown
        assert list(model.state_dict().keys()) == base_state_keys


def test_sentinel_resolution_qwen25_and_small_vocab() -> None:
    # Full Qwen2.5 model vocab (151,936)
    s_qwen = resolve_sentinel_ids(151_936, eos_token_id=151_643)
    assert (s_qwen.fim_prefix, s_qwen.fim_middle, s_qwen.fim_suffix) == (151_659, 151_660, 151_661)
    assert 151_643 not in s_qwen.all_ids
    assert all(0 <= tid < 151_936 for tid in s_qwen.all_ids)
    assert len(s_qwen.cloze_spans) == 4
    assert len(set(s_qwen.cloze_spans)) == 4
    assert s_qwen.cloze_sep not in s_qwen.cloze_spans

    # Exact Qwen2.5 tokenizer vocab (151,665)
    s_exact = resolve_sentinel_ids(151_665, eos_token_id=151_643)
    assert (s_exact.fim_prefix, s_exact.fim_middle, s_exact.fim_suffix) == (151_659, 151_660, 151_661)
    assert 151_643 not in s_exact.all_ids
    assert all(0 <= tid < 151_665 for tid in s_exact.all_ids)

    # Small synthetic test vocab where eos is near top of vocab
    s_small = resolve_sentinel_ids(256, eos_token_id=255)
    assert 255 not in s_small.all_ids
    assert len(s_small.all_ids) == 8
    assert all(0 <= tid < 256 for tid in s_small.all_ids)

    with pytest.raises(ValueError):
        resolve_sentinel_ids(12, eos_token_id=0)


@pytest.mark.parametrize("mode", ["psm", "spm"])
def test_fim_unique_token_zero_leakage_and_label_masking(mode: str) -> None:
    """Every content token appears at most once; sentinels & jumps masked; middle/prefix supervised."""
    vocab_size = 512
    eos_id = 1
    seq_len = 256
    # Strictly unique content tokens 10..265 (guaranteed disjoint from sentinels & EOS)
    row = torch.arange(10, 10 + seq_len, dtype=torch.long).unsqueeze(0)
    labels = build_packed_pretrain_labels(row, eos_token_id=eos_id, mask_doc_boundaries=True)

    spm_prob = 1.0 if mode == "spm" else 0.0
    sentinels = resolve_sentinel_ids(vocab_size, eos_token_id=eos_id)
    fim_sent_set = {sentinels.fim_prefix, sentinels.fim_middle, sentinels.fim_suffix}

    new_ids, new_lbls, stats = apply_fim_batch(
        row,
        labels,
        vocab_size=vocab_size,
        eos_token_id=eos_id,
        step=7,
        spm_prob=spm_prob,
        force_transform_all=True,
    )

    assert new_ids.shape == (1, seq_len)
    assert new_lbls.shape == (1, seq_len)
    assert int(new_ids.min().item()) >= 0
    assert int(new_ids.max().item()) < vocab_size
    assert stats["windows_transformed"] == 1.0
    assert stats["bidir_targets"] >= 30.0
    # Strictly <= baseline supervised token count
    assert stats["supervised_after"] <= stats["supervised_before"]

    ids_list = new_ids[0].tolist()
    lbls_list = new_lbls[0].tolist()

    # Exact 3 FIM sentinels present once each
    assert ids_list.count(sentinels.fim_prefix) == 1
    assert ids_list.count(sentinels.fim_suffix) == 1
    assert ids_list.count(sentinels.fim_middle) == 1

    # Zero content-token duplication (proves zero future-token leakage!)
    content_tokens = [t for t in ids_list if t not in fim_sent_set]
    assert len(content_tokens) == seq_len - 3
    assert len(set(content_tokens)) == len(content_tokens)
    assert set(content_tokens) == set(range(10, 10 + seq_len - 3))

    # Every sentinel position MUST be masked to IGNORE_INDEX
    for pos, tok in enumerate(ids_list):
        if tok in fim_sent_set:
            assert lbls_list[pos] == IGNORE_INDEX

    # Jump landing right after FIM_SUF MUST be masked to IGNORE_INDEX
    suf_pos = ids_list.index(sentinels.fim_suffix)
    assert lbls_list[suf_pos + 1] == IGNORE_INDEX

    # Bidirectional target region right after FIM_MID MUST be 100% supervised (incl. first token!)
    mid_pos = ids_list.index(sentinels.fim_middle)
    assert mid_pos + 1 < seq_len
    for pos in range(mid_pos + 1, seq_len):
        assert lbls_list[pos] == ids_list[pos]
        assert lbls_list[pos] != IGNORE_INDEX

    # High Engram 3-gram preservation (>94% for contiguous-span FIM!)
    assert stats["trigrams_total"] > 0
    assert (stats["trigrams_preserved"] / stats["trigrams_total"]) > 0.94


def test_fim_eos_segment_isolation_zero_cross_doc_mixing() -> None:
    """Packed multi-fact windows stay strictly within each document's EOS boundaries."""
    vocab_size = 2048
    eos_id = 1
    # 5 disjoint synthetic docs of 40 tokens each + 1 trailing partial doc = 256 tokens
    doc0 = list(range(100, 140)) + [eos_id]
    doc1 = list(range(200, 240)) + [eos_id]
    doc2 = list(range(300, 340)) + [eos_id]
    doc3 = list(range(400, 440)) + [eos_id]
    doc4 = list(range(500, 540)) + [eos_id]
    tail = list(range(600, 651))
    full_row = doc0 + doc1 + doc2 + doc3 + doc4 + tail
    assert len(full_row) == 256

    inp = torch.tensor([full_row], dtype=torch.long)
    lbl = build_packed_pretrain_labels(inp, eos_token_id=eos_id, mask_doc_boundaries=True)
    sentinels = resolve_sentinel_ids(vocab_size, eos_token_id=eos_id)
    sent_set = sentinels.all_ids

    new_ids, new_lbls, stats = apply_fim_batch(
        inp,
        lbl,
        vocab_size=vocab_size,
        eos_token_id=eos_id,
        step=13,
        max_fim_segments_per_window=3,
        force_transform_all=True,
    )
    assert new_ids.shape == (1, 256)
    assert stats["segments_transformed"] == 3.0
    assert stats["supervised_after"] <= stats["supervised_before"]

    ids_list = new_ids[0].tolist()
    lbl_list = new_lbls[0].tolist()

    # Check every EOS-delimited output segment contains tokens from AT MOST ONE source document!
    cur_doc_buckets: set[int] = set()
    for pos, tok in enumerate(ids_list):
        if pos > 0 and ids_list[pos - 1] == eos_id:
            assert lbl_list[pos] == IGNORE_INDEX
        if tok == eos_id:
            assert len(cur_doc_buckets) == 1, f"Cross-document mixing detected: {cur_doc_buckets}"
            cur_doc_buckets.clear()
        elif tok not in sent_set:
            cur_doc_buckets.add(tok // 100)
    if cur_doc_buckets:
        assert len(cur_doc_buckets) == 1


def test_cloze_unique_token_zero_leakage_and_idf_salience_enrichment() -> None:
    """Verify e1b has zero label leakage, valid sentinels, and selects rare high-IDF spans."""
    vocab_size = 20_000
    eos_id = 1
    seq_len = 256
    bsz = 8

    # Build a synthetic batch mixing frequent low-ID stopwords (10..29) with unique rare high-ID
    # entity bursts (12000..18000) placed at distinct offsets in each row.
    rows: list[list[int]] = []
    rare_cursor = 12_000
    rare_token_sets: list[set[int]] = []
    for b in range(bsz):
        row = [10 + ((i + b) % 15) for i in range(seq_len)]
        row_rares: set[int] = set()
        for burst_start in (30, 95, 165):
            for offset in range(4):
                row[burst_start + offset] = rare_cursor
                row_rares.add(rare_cursor)
                rare_cursor += 1
        rows.append(row)
        rare_token_sets.append(row_rares)

    inp = torch.tensor(rows, dtype=torch.long)
    lbl = build_packed_pretrain_labels(inp, eos_token_id=eos_id, mask_doc_boundaries=True)
    sentinels = resolve_sentinel_ids(vocab_size, eos_token_id=eos_id)
    cloze_sents = {sentinels.cloze_sep, *sentinels.cloze_spans}

    new_ids, new_lbls, stats = apply_span_denoise_batch(
        inp,
        lbl,
        vocab_size=vocab_size,
        eos_token_id=eos_id,
        step=5,
        force_transform_all=True,
    )

    assert new_ids.shape == (bsz, seq_len)
    assert new_lbls.shape == (bsz, seq_len)
    assert int(new_ids.min().item()) >= 0
    assert int(new_ids.max().item()) < vocab_size
    assert stats["windows_transformed"] == float(bsz)
    assert stats["supervised_after"] < stats["supervised_before"]
    assert stats["bidir_targets"] > 0

    # Verify IDF-guided span selection genuinely enriches rare/entity tokens over stopwords!
    mean_span_sal = stats["span_salience_sum"] / stats["span_salience_count"]
    mean_body_sal = stats["body_salience_sum"] / stats["body_salience_count"]
    assert mean_span_sal / mean_body_sal > 1.5

    # Verify structural zero-leakage: every rare token in each row appears AT MOST ONCE,
    # sentinels are masked in labels, and reconstructed tail tokens are supervised!
    for b in range(bsz):
        row_out = new_ids[b].tolist()
        lbl_out = new_lbls[b].tolist()
        sep_pos = row_out.index(sentinels.cloze_sep)
        body = row_out[:sep_pos]
        tail = row_out[sep_pos + 1 :]

        # Every rare token reconstructed in tail MUST NOT appear in the body before <SEP>!
        tail_rares = set(tail) & rare_token_sets[b]
        body_rares = set(body) & rare_token_sets[b]
        assert len(tail_rares) >= 3  # Rare entity bursts were targeted
        assert tail_rares.isdisjoint(body_rares)

        # Sentinel positions strictly masked; tail content tokens strictly supervised
        for pos, tok in enumerate(row_out):
            if tok in cloze_sents:
                assert lbl_out[pos] == IGNORE_INDEX
        for pos in range(sep_pos + 1, seq_len):
            tok = row_out[pos]
            if tok not in cloze_sents:
                assert lbl_out[pos] == tok

        # Exact token multiset conservation relative to trimmed prefix
        num_spans = sum(1 for t in body if t in sentinels.cloze_spans)
        overhead = 2 * num_spans + 1
        orig_trimmed = rows[b][: seq_len - overhead]
        out_content = [t for t in row_out if t not in cloze_sents]
        assert Counter(out_content) == Counter(orig_trimmed)


def test_cloze_salience_cliff_whole_entity_snapping() -> None:
    """Verify multi-token rare entities surrounded by stopwords stay intact inside one span."""
    vocab_size = 50_000
    eos_id = 1
    seq_len = 64
    # Build 4 rows of frequent stopwords (10..17) with 3-token rare entities (30000+) embedded cleanly
    rows: list[list[int]] = []
    entity_triples: list[list[tuple[int, int, int]]] = []
    rare_id = 30_000
    for b in range(4):
        row = [10 + ((i + b) % 8) for i in range(seq_len)]
        triples: list[tuple[int, int, int]] = []
        for pos in (12, 30):
            triple = (rare_id, rare_id + 1, rare_id + 2)
            row[pos : pos + 3] = list(triple)
            triples.append(triple)
            rare_id += 3
        rows.append(row)
        entity_triples.append(triples)

    inp = torch.tensor(rows, dtype=torch.long)
    lbl = build_packed_pretrain_labels(inp, eos_token_id=eos_id, mask_doc_boundaries=True)
    sentinels = resolve_sentinel_ids(vocab_size, eos_token_id=eos_id)

    new_ids, _, stats = apply_span_denoise_batch(
        inp,
        lbl,
        vocab_size=vocab_size,
        eos_token_id=eos_id,
        step=3,
        force_transform_all=True,
    )
    assert stats["windows_transformed"] == 4.0

    intact_reconstructed = 0
    for b in range(4):
        row_out = new_ids[b].tolist()
        sep_pos = row_out.index(sentinels.cloze_sep)
        tail = row_out[sep_pos + 1 :]
        for a, c, d in entity_triples[b]:
            for idx in range(len(tail) - 2):
                if (tail[idx], tail[idx + 1], tail[idx + 2]) == (a, c, d):
                    intact_reconstructed += 1
                    break
    # Almost every embedded 3-token entity should be captured whole without mid-entity splitting
    assert intact_reconstructed >= 6


def test_determinism_transform_rates_and_eval_bypass() -> None:
    vocab_size = 512
    eos_id = 2
    model = _build_tiny_mla_model(vocab_size=vocab_size, max_seq_len=128)
    exps = get_experiments()

    inp = torch.randint(5, 450, (8, 64), dtype=torch.long)
    lbl = build_packed_pretrain_labels(inp, eos_token_id=eos_id, mask_doc_boundaries=True)
    batch = {
        "input_ids": inp,
        "labels": lbl,
        "context_ids": torch.randint(5, 450, (8, 16), dtype=torch.long),
        "eos_token_id": eos_id,
        "step": 42,
        "unique_tokens_delta": int(inp.numel()),
    }

    for name in ("e1_fim_multiview", "e1b_span_denoise_aux"):
        spec = exps[name]
        spec.patch_model(model, None)

        # 1. Eval mode MUST leave batch 100% untouched (pure L2R eval guarantee)
        model.eval()
        eval_out = spec.transform_batch(batch, 42, model)
        assert torch.equal(eval_out["input_ids"], inp)
        assert torch.equal(eval_out["labels"], lbl)

        # 2. Training mode: bit-exact determinism for same (step, batch) + context_ids untouched
        model.train()
        out1 = spec.transform_batch(batch, 42, model)
        out2 = spec.transform_batch(batch, 42, model)
        assert torch.equal(out1["input_ids"], out2["input_ids"])
        assert torch.equal(out1["labels"], out2["labels"])
        assert torch.equal(out1["context_ids"], batch["context_ids"])
        assert out1["unique_tokens_delta"] == batch["unique_tokens_delta"]

        # 3. Empirical transform rate over 100 steps (~800 windows) matches 0.35 +/- 0.06
        spec.patch_model(model, None)
        for st in range(1, 101):
            spec.transform_batch(batch, st, model)
        diag = spec.collect_diagnostics(model)
        assert 0.28 <= diag["multiview_transform_frac"] <= 0.42
        assert diag["multiview_supervised_token_ratio"] <= 1.0
        if name == "e1_fim_multiview":
            assert 0.38 <= diag["multiview_psm_frac"] <= 0.62
            assert math.isclose(
                diag["multiview_psm_frac"] + diag["multiview_spm_frac"], 1.0, abs_tol=1e-3
            )


@pytest.mark.parametrize("exp_name", ["e1_fim_multiview", "e1b_span_denoise_aux"])
def test_end_to_end_cpu_forward_backward_finite_grads(exp_name: str) -> None:
    """Run real CPU-only forward + backward + optimizer steps on DummyQwenHybridModel."""
    torch.manual_seed(123)
    vocab_size = 256
    eos_id = 1
    model = _build_tiny_mla_model(vocab_size=vocab_size, max_seq_len=128)
    spec = get_experiments()[exp_name]
    spec.patch_model(model, None)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()

    for step in range(1, 5):
        # Mix frequent stopwords + rare tokens + EOS document boundary
        raw = torch.randint(5, 220, (4, 64), dtype=torch.long)
        raw[:, 31] = eos_id
        lbl = build_packed_pretrain_labels(raw, eos_token_id=eos_id, mask_doc_boundaries=True)
        batch = {
            "input_ids": raw,
            "labels": lbl,
            "context_ids": None,
            "eos_token_id": eos_id,
            "step": step,
            "unique_tokens_delta": int(raw.numel()),
        }

        tb = spec.transform_batch(batch, step, model)
        assert tb["input_ids"].shape == raw.shape
        assert tb["labels"].shape == lbl.shape

        opt.zero_grad(set_to_none=True)
        out = model(
            input_ids=tb["input_ids"],
            context_ids=tb["context_ids"],
            labels=tb["labels"],
            return_logits=bool(spec.needs_logits),
        )
        assert "logits" not in out  # needs_logits=False saves VRAM
        loss = out["loss"]
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss}"
        loss.backward()

        grad_count = 0
        for pname, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {pname}"
                grad_count += 1
        assert grad_count > 10
        opt.step()

    diag = collect_multiview_diagnostics(model)
    assert diag["multiview_steps"] == 4.0
    assert all(math.isfinite(v) for v in diag.values())

    # Standard L2R eval forward still works cleanly & deterministically
    model.eval()
    eval_ids = torch.randint(5, 220, (2, 64), dtype=torch.long)
    eval_lbl = build_packed_pretrain_labels(eval_ids, eos_token_id=eos_id, mask_doc_boundaries=True)
    with torch.no_grad():
        eval_out = model(input_ids=eval_ids, labels=eval_lbl, return_logits=False)
    assert torch.isfinite(eval_out["loss"])
