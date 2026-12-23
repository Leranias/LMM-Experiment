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
