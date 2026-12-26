"""Unit tests for streaming dataset enforcement and continuous token packing."""

from __future__ import annotations

import pytest
import torch

from src.config import DataConfig
from src.data.streaming import PackedWindowStream, PrefetchWindowStream, open_streaming_text_source


class _MockTokenizer:
    eos_token_id = 0

    def __len__(self) -> int:
        return 1000

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Deterministic word-length / char-ord encoding for offline unit testing
        return [(ord(ch) % 200) + 1 for ch in text]


def test_open_streaming_source_rejects_streaming_false() -> None:
    cfg = DataConfig(
        dataset_name="roneneldan/TinyStories",
        dataset_config=None,
        split="train",
        text_column="text",
        tokenizer_name="Qwen/Qwen2.5-0.5B",
        streaming=False,
        shuffle_buffer_size=16,
        context_len=8,
        target_len=16,
    )
    with pytest.raises(ValueError, match="HARD RULE VIOLATION"):
        open_streaming_text_source(cfg, seed=42)


def test_packed_window_stream_shapes_eos_and_resume_skip() -> None:
    records = [{"text": f"story number {i} with tokens"} for i in range(40)]
    tok = _MockTokenizer()

    stream_full = PackedWindowStream(
        records=records,
        tokenizer=tok,
        text_column="text",
        context_len=8,
        target_len=12,
        batch_size=2,
        skip_windows=0,
    )
    ctx1, tgt1 = stream_full.next_batch(torch.device("cpu"))
    ctx2, tgt2 = stream_full.next_batch(torch.device("cpu"))

    assert ctx1.shape == (2, 8)
    assert tgt1.shape == (2, 12)
    assert stream_full.windows_consumed == 4
    # EOS token (0) should appear between packed documents across windows
    combined = torch.cat([ctx1, tgt1, ctx2, tgt2], dim=1)
    assert (combined == tok.eos_token_id).any()

    # Resuming with skip_windows=2 must yield exact same second batch as stream_full
    stream_resumed = PackedWindowStream(
        records=records,
        tokenizer=tok,
        text_column="text",
        context_len=8,
        target_len=12,
        batch_size=2,
        skip_windows=2,
    )
    ctx2_resumed, tgt2_resumed = stream_resumed.next_batch(torch.device("cpu"))
    assert torch.equal(ctx2, ctx2_resumed)
    assert torch.equal(tgt2, tgt2_resumed)
    assert stream_resumed.windows_consumed == 4


def test_packed_window_stream_missing_text_column_fails_loudly() -> None:
    records = [{"content": "wrong column name"}]
    stream = PackedWindowStream(
        records=records,
        tokenizer=_MockTokenizer(),
        text_column="text",
        context_len=4,
        target_len=4,
        batch_size=1,
    )
    with pytest.raises(KeyError, match="text_column='text'"):
        stream.next_batch(torch.device("cpu"))


def test_prefetch_window_stream_parity_exact_docs_tracking_and_error_propagation() -> None:
    """Phase 3: Verify PrefetchWindowStream matches PackedWindowStream 1:1 with exact docs_consumed."""
    records = [{"text": f"document index {i} with enough tokens for packing"} for i in range(60)]
    tok = _MockTokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sync_stream = PackedWindowStream(
        records=records,
        tokenizer=tok,
        text_column="text",
        context_len=8,
        target_len=12,
        batch_size=2,
    )
    base_for_prefetch = PackedWindowStream(
        records=records,
        tokenizer=tok,
        text_column="text",
        context_len=8,
        target_len=12,
        batch_size=2,
    )
    prefetch = PrefetchWindowStream(
        base_for_prefetch,
        prefetch_batches=4,
        pin_memory=(device.type == "cuda"),
    )
    try:
        for _ in range(5):
            ctx_sync, tgt_sync = sync_stream.next_batch(device)
            ctx_pre, tgt_pre = prefetch.next_batch(device)
            assert torch.equal(ctx_sync, ctx_pre)
            assert torch.equal(tgt_sync, tgt_pre)
            # Even though producer prefetched up to 4 batches ahead, docs/windows reflect consumed batches ONLY
            assert prefetch.docs_consumed == sync_stream.docs_consumed
            assert prefetch.windows_consumed == sync_stream.windows_consumed
    finally:
        prefetch.close()

    # Background producer exceptions must propagate cleanly to caller
    bad_base = PackedWindowStream(
        records=[{"wrong_col": "boom"}],
        tokenizer=tok,
        text_column="text",
        context_len=4,
        target_len=4,
        batch_size=1,
    )
    bad_prefetch = PrefetchWindowStream(bad_base, prefetch_batches=2, pin_memory=False)
    try:
        with pytest.raises(KeyError, match="text_column='text'"):
            bad_prefetch.next_batch(torch.device("cpu"))
    finally:
        bad_prefetch.close()


class _StatefulShardIterable:
    """Mock HF IterableDataset supporting native state_dict()/load_state_dict() without skip()."""

    def __init__(self, items: list[dict[str, str]]) -> None:
        self._items = items
        self._pos = 0
        self.skip_called = False
        self.iterated_indices: list[int] = []

    def skip(self, n: int) -> "_StatefulShardIterable":
        self.skip_called = True
        self._pos += n
        return self

    def state_dict(self) -> dict[str, int]:
        return {"pos": self._pos}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self._pos = int(state["pos"])

    def __iter__(self):
        while self._pos < len(self._items):
            idx = self._pos
            self._pos += 1
            self.iterated_indices.append(idx)
            yield self._items[idx]


def test_stream_state_dict_exact_resume_single_and_interleaved_without_skip() -> None:
    """Phase 1: Shard-level state_dict + InterleavedTextStream RNG + Prefetch exact resume."""
    from src.data.streaming import InterleavedTextStream

    tok = _MockTokenizer()
    docs_a = [{"text": f"alpha doc {i} " + ("abc " * 7)} for i in range(80)]
    docs_b = [{"content": f"beta doc {i} " + ("xyz " * 6)} for i in range(80)]

    # 1. Single native stateful source + PrefetchWindowStream (producer prefetches ahead)
    src1 = _StatefulShardIterable(docs_a)
    base1 = PackedWindowStream(src1, tok, "text", context_len=8, target_len=12, batch_size=2)
    pre1 = PrefetchWindowStream(base1, prefetch_batches=4, pin_memory=False)
    try:
        _ = pre1.next_packed_window(torch.device("cpu"))
        _ = pre1.next_packed_window(torch.device("cpu"))
        saved_state = pre1.state_dict()
        expected_b3 = pre1.next_packed_window(torch.device("cpu"))
        expected_b4 = pre1.next_packed_window(torch.device("cpu"))
    finally:
        pre1.close()

    src1_res = _StatefulShardIterable(docs_a)
    resumed1 = PackedWindowStream(
        src1_res,
        tok,
        "text",
        context_len=8,
        target_len=12,
        batch_size=2,
        stream_state=saved_state,
    )
    assert resumed1.restored_from_state_dict is True
    assert not src1_res.skip_called
    got_b3 = resumed1.next_packed_window(torch.device("cpu"))
    got_b4 = resumed1.next_packed_window(torch.device("cpu"))
    assert torch.equal(got_b3, expected_b3)
    assert torch.equal(got_b4, expected_b4)
    # Must jump straight to the saved shard index without re-iterating index 0
    assert src1_res.iterated_indices[0] == saved_state["records_state"]["state"]["pos"]

    # 2. InterleavedTextStream (weighted mix + RNG state + per-source native state_dict)
    mix_a = _StatefulShardIterable(docs_a)
    mix_b = _StatefulShardIterable(docs_b)
    inter1 = InterleavedTextStream([(mix_a, "text", 0.6), (mix_b, "content", 0.4)], seed=123)
    s_mix1 = PackedWindowStream(inter1, tok, "text", context_len=8, target_len=12, batch_size=2)
    _ = s_mix1.next_packed_window(torch.device("cpu"))
    _ = s_mix1.next_packed_window(torch.device("cpu"))
    mix_state = s_mix1.state_dict()
    exp_batches = [s_mix1.next_packed_window(torch.device("cpu")) for _ in range(6)]

    mix_a_res = _StatefulShardIterable(docs_a)
    mix_b_res = _StatefulShardIterable(docs_b)
    inter2 = InterleavedTextStream([(mix_a_res, "text", 0.6), (mix_b_res, "content", 0.4)], seed=123)
    s_mix2 = PackedWindowStream(
        inter2,
        tok,
        "text",
        context_len=8,
        target_len=12,
        batch_size=2,
        stream_state=mix_state,
    )
    got_batches = [s_mix2.next_packed_window(torch.device("cpu")) for _ in range(6)]
    for got_b, exp_b in zip(got_batches, exp_batches):
        assert torch.equal(got_b, exp_b)
    assert not mix_a_res.skip_called and not mix_b_res.skip_called
    assert mix_a_res.iterated_indices[0] == mix_state["records_state"]["source_states"][0]["pos"]
    assert mix_b_res.iterated_indices[0] == mix_state["records_state"]["source_states"][1]["pos"]

