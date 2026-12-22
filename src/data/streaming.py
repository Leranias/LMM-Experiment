"""Streaming HuggingFace dataset pipeline with enforced streaming=True.

Hard rules enforced here:
- HuggingFace datasets MUST be opened with streaming=True (zero full dataset downloads).
- Uses a real tokenizer (e.g. Qwen/Qwen2.5-0.5B tokenizer files only, ~10 MB) and verifies
  model.vocab_size >= len(tokenizer).
- Continuously packs tokenized documents with EOS separators into fixed (context_len, target_len)
  windows so zero tokens are wasted on padding.
- Tracks docs_consumed and uses native ds.skip(docs_consumed) for fast Colab/RunPod resumes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
import itertools
from typing import Any, Protocol

import torch

from src.config import DataConfig


class TokenizerLike(Protocol):
    eos_token_id: int | None

    def __len__(self) -> int: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


def load_qwen_tokenizer(tokenizer_name: str, expected_min_vocab: int | None = None) -> Any:
    """Load only the HuggingFace tokenizer (never model weights) and validate vocab size."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    # Prevent harmless length warnings during raw document tokenization prior to fixed window packing
    tokenizer.model_max_length = 10**9

    if tokenizer.eos_token_id is None:
        raise ValueError(
            f"Tokenizer '{tokenizer_name}' has no eos_token_id; required for document packing."
        )
    if expected_min_vocab is not None and len(tokenizer) > expected_min_vocab:
        raise ValueError(
            f"Model vocab_size ({expected_min_vocab}) is smaller than tokenizer vocab size "
            f"({len(tokenizer)}) for '{tokenizer_name}'."
        )
    return tokenizer


def open_streaming_text_source(
    data_cfg: DataConfig,
    seed: int,
    skip_docs: int = 0,
) -> Iterable[dict[str, Any]]:
    """Open a HuggingFace dataset strictly in streaming=True mode with optional fast native skip."""
    if data_cfg.streaming is not True:
        raise ValueError(
            "HARD RULE VIOLATION: Refusing to load HuggingFace dataset with streaming != True."
        )

    from datasets import load_dataset

    load_kwargs: dict[str, Any] = {
        "split": data_cfg.split,
        "streaming": True,
    }
    if data_cfg.dataset_config is not None:
        ds = load_dataset(data_cfg.dataset_name, data_cfg.dataset_config, **load_kwargs)
    else:
        ds = load_dataset(data_cfg.dataset_name, **load_kwargs)

    if data_cfg.shuffle_buffer_size > 0:
        ds = ds.shuffle(seed=seed, buffer_size=data_cfg.shuffle_buffer_size)
    if skip_docs > 0:
        ds = ds.skip(skip_docs)
    return ds


class PackedWindowStream:
    """Streams raw text records, tokenizes on the fly, and yields packed (context_ids, input_ids) batches."""

    def __init__(
        self,
        records: Iterable[dict[str, Any]],
        tokenizer: TokenizerLike,
        text_column: str,
        context_len: int,
        target_len: int,
        batch_size: int,
        skip_windows: int = 0,
        skip_docs: int = 0,
        already_skipped_docs: int = 0,
    ) -> None:
        if context_len < 1 or target_len < 2:
            raise ValueError("context_len >= 1 and target_len >= 2 required.")
        if batch_size < 1:
            raise ValueError("batch_size >= 1 required.")
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define eos_token_id.")

        self.records = records
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.context_len = context_len
        self.target_len = target_len
        self.window_len = context_len + target_len
        self.batch_size = batch_size
        self.eos_id = int(tokenizer.eos_token_id)

        self._initial_skip_docs = max(0, skip_docs)
        self.docs_consumed: int = max(0, already_skipped_docs)
        self.windows_consumed: int = 0
        self._window_iter = self._iter_windows()

        # Optional fine-grained window fast-forward (used when resuming legacy checkpoints or tests)
        if skip_windows > 0:
            for _ in range(skip_windows):
                next(self._window_iter)

    def _iter_windows(self) -> Iterator[tuple[list[int], list[int]]]:
        token_buffer: deque[int] = deque()
        first_epoch = True

        while True:
            emitted_any_in_epoch = False
            source_iter: Iterable[dict[str, Any]] = self.records
            if first_epoch and self._initial_skip_docs > 0:
                if hasattr(source_iter, "skip") and callable(getattr(source_iter, "skip")):
                    source_iter = source_iter.skip(self._initial_skip_docs)  # type: ignore[attr-defined]
                else:
                    source_iter = itertools.islice(source_iter, self._initial_skip_docs, None)
                self.docs_consumed += self._initial_skip_docs
            first_epoch = False

            for record in source_iter:
                self.docs_consumed += 1
                if self.text_column not in record:
                    raise KeyError(
                        f"Configured data.text_column='{self.text_column}' not found in record keys: "
                        f"{list(record.keys())}"
                    )
                text = record[self.text_column]
                if not isinstance(text, str) or not text.strip():
                    continue

                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if not ids:
                    continue
                token_buffer.extend(ids)
                token_buffer.append(self.eos_id)

                while len(token_buffer) >= self.window_len:
                    window = [token_buffer.popleft() for _ in range(self.window_len)]
                    ctx = window[: self.context_len]
                    tgt = window[self.context_len :]
                    self.windows_consumed += 1
                    emitted_any_in_epoch = True
                    yield ctx, tgt

            if not emitted_any_in_epoch and len(token_buffer) < self.window_len:
                raise RuntimeError(
                    "Streaming dataset exhausted without producing enough tokens for even one window."
                )

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (context_ids, input_ids) tensors of shapes (B, context_len) and (B, target_len)."""
        ctx_batch: list[list[int]] = []
        tgt_batch: list[list[int]] = []
        for _ in range(self.batch_size):
            ctx, tgt = next(self._window_iter)
            ctx_batch.append(ctx)
            tgt_batch.append(tgt)

        context_ids = torch.tensor(ctx_batch, dtype=torch.long, device=device)
        input_ids = torch.tensor(tgt_batch, dtype=torch.long, device=device)
        return context_ids, input_ids
