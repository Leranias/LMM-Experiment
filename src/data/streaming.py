"""Streaming HuggingFace dataset pipeline with enforced streaming=True.

Hard rules enforced here:
- HuggingFace datasets MUST be opened with streaming=True (zero full dataset downloads).
- Uses a real tokenizer (e.g. Qwen/Qwen2.5-0.5B tokenizer files only, ~10 MB) and verifies
  model.vocab_size >= len(tokenizer).
- Continuously packs tokenized documents with EOS separators into fixed (context_len, target_len)
  windows so zero tokens are wasted on padding.
- Supports instant shard-level checkpoint resume via native HuggingFace
  `IterableDataset.state_dict()` / `load_state_dict()`, exact `InterleavedTextStream` RNG
  checkpointing, and mid-document `token_buffer` snapshots (zero multi-million-row `ds.skip()`
  stalls on long Colab/RunPod runs), while keeping backward-compatible `skip_docs` fallback for
  legacy checkpoints.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
import copy
import itertools
import queue
import random
import threading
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


class InterleavedTextStream:
    """Deterministic, schema-agnostic weighted interleaver over multiple streaming text sources.

    Reads each source's configured ``text_column`` and yields normalized ``{target_text_column: text}``
    dicts so heterogeneous HuggingFace schemas (e.g. FineWeb-Edu + Cosmopedia-v2) never collide.
    Supports exact ``state_dict()`` / ``load_state_dict()`` checkpointing of both the interleaving
    RNG state and every underlying source's native shard state.
    """

    def __init__(
        self,
        sources: list[tuple[Iterable[dict[str, Any]], str, float]],
        *,
        seed: int,
        target_text_column: str = "text",
    ) -> None:
        if not sources:
            raise ValueError("InterleavedTextStream requires at least one source.")
        weights = [float(w) for _, _, w in sources]
        if any(w <= 0.0 for w in weights):
            raise ValueError(f"All dataset_mix weights must be > 0.0, got {weights}.")
        total_w = sum(weights)
        self._sources = [(src, col) for src, col, _ in sources]
        self._probs = [w / total_w for w in weights]
        self._cum_probs: list[float] = []
        acc = 0.0
        for p in self._probs:
            acc += p
            self._cum_probs.append(acc)
        self._cum_probs[-1] = 1.0
        self._seed = int(seed)
        self._target_text_column = target_text_column
        self._rng = random.Random(self._seed)
        self._source_counts: list[int] = [0] * len(self._sources)
        self._initial_source_skips: list[int] = [0] * len(self._sources)
        self._has_loaded_state: bool = False

    def state_dict(self) -> dict[str, Any]:
        """Snapshot exact interleaving RNG state and per-source native shard state."""
        source_states: list[Any] = []
        for src, _ in self._sources:
            if hasattr(src, "state_dict") and callable(getattr(src, "state_dict")):
                source_states.append(copy.deepcopy(src.state_dict()))  # type: ignore[attr-defined]
            else:
                source_states.append(None)
        return {
            "kind": "interleaved_v1",
            "rng_state": self._rng.getstate(),
            "num_sources": len(self._sources),
            "source_counts": list(self._source_counts),
            "source_states": source_states,
        }

    def load_state_dict(self, state: dict[str, Any]) -> bool:
        """Restore interleaving RNG state and per-source native shard positions."""
        if not isinstance(state, dict) or state.get("kind") != "interleaved_v1":
            return False
        if int(state.get("num_sources", -1)) != len(self._sources):
            return False
        rng_state = state.get("rng_state")
        source_states = state.get("source_states", [])
        source_counts = state.get("source_counts", [])
        if (
            rng_state is None
            or not isinstance(source_states, list)
            or len(source_states) != len(self._sources)
        ):
            return False

        self._rng.setstate(rng_state)
        self._initial_source_skips = [0] * len(self._sources)
        self._source_counts = [
            int(source_counts[i]) if i < len(source_counts) else 0
            for i in range(len(self._sources))
        ]
        for idx, (src, _) in enumerate(self._sources):
            src_sd = source_states[idx]
            if (
                src_sd is not None
                and hasattr(src, "load_state_dict")
                and callable(getattr(src, "load_state_dict"))
            ):
                src.load_state_dict(copy.deepcopy(src_sd))  # type: ignore[attr-defined]
                self._initial_source_skips[idx] = 0
            else:
                # Plain Python iterable fallback (used in offline unit tests)
                self._initial_source_skips[idx] = self._source_counts[idx]
        self._has_loaded_state = True
        return True

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if not self._has_loaded_state:
            self._rng = random.Random(self._seed)
            self._source_counts = [0] * len(self._sources)
            initial_skips = [0] * len(self._sources)
        else:
            initial_skips = list(self._initial_source_skips)
            self._initial_source_skips = [0] * len(self._sources)
            self._has_loaded_state = False

        iters: list[Iterator[dict[str, Any]]] = []
        for idx, (src, _) in enumerate(self._sources):
            it = iter(src)
            if initial_skips[idx] > 0:
                it = itertools.islice(it, initial_skips[idx], None)
            iters.append(it)
        exhausted = [False] * len(iters)

        while not all(exhausted):
            r = self._rng.random()
            chosen = 0
            for idx, cp in enumerate(self._cum_probs):
                if r <= cp:
                    chosen = idx
                    break
            if exhausted[chosen]:
                chosen = next(i for i, done in enumerate(exhausted) if not done)
            src_obj, col_name = self._sources[chosen]
            try:
                rec = next(iters[chosen])
            except StopIteration:
                # Re-open source once if it's a multi-epoch iterable; mark exhausted if empty
                iters[chosen] = iter(src_obj)
                try:
                    rec = next(iters[chosen])
                except StopIteration:
                    exhausted[chosen] = True
                    continue
            self._source_counts[chosen] += 1
            if col_name not in rec:
                raise KeyError(
                    f"Configured dataset_mix text_column='{col_name}' not found in record keys: "
                    f"{list(rec.keys())}"
                )
            yield {self._target_text_column: rec[col_name]}


def _capture_records_state(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Capture native shard/RNG state from a streaming source when supported."""
    if isinstance(records, InterleavedTextStream):
        return records.state_dict()
    if hasattr(records, "state_dict") and callable(getattr(records, "state_dict")):
        return {
            "kind": "hf_iterable_v1",
            "state": copy.deepcopy(records.state_dict()),  # type: ignore[attr-defined]
        }
    return {"kind": "generic_count_v1"}


def _restore_records_state(
    records: Iterable[dict[str, Any]],
    rec_state: Any,
) -> bool:
    """Restore native shard/RNG state onto a streaming source. Returns True if natively restored."""
    if not isinstance(rec_state, dict):
        return False
    kind = rec_state.get("kind")
    if kind == "interleaved_v1" and isinstance(records, InterleavedTextStream):
        return records.load_state_dict(rec_state)
    if (
        kind == "hf_iterable_v1"
        and hasattr(records, "load_state_dict")
        and callable(getattr(records, "load_state_dict"))
    ):
        records.load_state_dict(copy.deepcopy(rec_state["state"]))  # type: ignore[attr-defined]
        return True
    return False


def _has_native_records_state(stream_state: dict[str, Any] | None) -> bool:
    if not isinstance(stream_state, dict) or stream_state.get("version") != 1:
        return False
    rec_state = stream_state.get("records_state")
    if not isinstance(rec_state, dict):
        return False
    return rec_state.get("kind") in ("hf_iterable_v1", "interleaved_v1")


def open_streaming_text_source(
    data_cfg: DataConfig,
    seed: int,
    skip_docs: int = 0,
    stream_state: dict[str, Any] | None = None,
) -> Iterable[dict[str, Any]]:
    """Open one or a weighted mixture of HuggingFace datasets strictly in streaming=True mode.

    When `stream_state` carries a compatible native HuggingFace `IterableDataset.state_dict()`
    (or `InterleavedTextStream` state), restores shard positions directly via `load_state_dict()`
    in seconds with zero sequential `ds.skip(skip_docs)` overhead. Falls back to `skip_docs` only
    for legacy checkpoints without `stream_state` or incompatible dataset mixes.
    """
    if data_cfg.streaming is not True:
        raise ValueError(
            "HARD RULE VIOLATION: Refusing to load HuggingFace dataset with streaming != True."
        )

    from datasets import load_dataset

    use_native_state = _has_native_records_state(stream_state)
    effective_skip = 0 if use_native_state else max(0, int(skip_docs))

    if data_cfg.dataset_mix:
        total_w = sum(item.weight for item in data_cfg.dataset_mix)
        sources: list[tuple[Iterable[dict[str, Any]], str, float]] = []
        for idx, item in enumerate(data_cfg.dataset_mix):
            load_kwargs: dict[str, Any] = {
                "split": item.split,
                "streaming": True,
            }
            if item.dataset_config is not None:
                ds_i = load_dataset(item.dataset_name, item.dataset_config, **load_kwargs)
            else:
                ds_i = load_dataset(item.dataset_name, **load_kwargs)
            if data_cfg.shuffle_buffer_size > 0:
                ds_i = ds_i.shuffle(
                    seed=seed + idx * 1009, buffer_size=data_cfg.shuffle_buffer_size
                )
            if effective_skip > 0:
                sub_skip = int(round(effective_skip * (item.weight / total_w)))
                if sub_skip > 0:
                    ds_i = ds_i.skip(sub_skip)
            sources.append((ds_i, item.text_column, item.weight))
        stream = InterleavedTextStream(
            sources,
            seed=seed,
            target_text_column=data_cfg.text_column,
        )
        if use_native_state and stream_state is not None:
            restored = _restore_records_state(stream, stream_state.get("records_state"))
            if not restored and skip_docs > 0:
                # Dataset mix changed vs saved state: fall back cleanly to proportional skip_docs
                return open_streaming_text_source(
                    data_cfg, seed=seed, skip_docs=skip_docs, stream_state=None
                )
        return stream

    load_kwargs = {
        "split": data_cfg.split,
        "streaming": True,
    }
    if data_cfg.dataset_config is not None:
        ds = load_dataset(data_cfg.dataset_name, data_cfg.dataset_config, **load_kwargs)
    else:
        ds = load_dataset(data_cfg.dataset_name, **load_kwargs)

    if data_cfg.shuffle_buffer_size > 0:
        ds = ds.shuffle(seed=seed, buffer_size=data_cfg.shuffle_buffer_size)
    if use_native_state and stream_state is not None:
        restored = _restore_records_state(ds, stream_state.get("records_state"))
        if not restored and skip_docs > 0:
            ds = ds.skip(skip_docs)
        return ds
    if effective_skip > 0:
        ds = ds.skip(effective_skip)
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
        stream_state: dict[str, Any] | None = None,
        records_already_restored: bool = False,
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

        self._token_buffer: deque[int] = deque()
        self._initial_skip_docs: int = max(0, skip_docs)
        self._skip_already_counted: bool = False
        self.docs_consumed: int = max(0, already_skipped_docs)
        self.windows_consumed: int = 0
        self.restored_from_state_dict: bool = False

        if isinstance(stream_state, dict) and stream_state.get("version") == 1:
            self._token_buffer = deque(int(t) for t in stream_state.get("token_buffer", []))
            self.docs_consumed = int(stream_state.get("docs_consumed", self.docs_consumed))
            self.windows_consumed = int(stream_state.get("windows_consumed", 0))
            if records_already_restored:
                self._initial_skip_docs = 0
                self.restored_from_state_dict = True
            else:
                native_ok = _restore_records_state(self.records, stream_state.get("records_state"))
                if native_ok:
                    self._initial_skip_docs = 0
                    self.restored_from_state_dict = True
                else:
                    # Generic iterable fallback (plain lists/generators without native state_dict)
                    self._initial_skip_docs = self.docs_consumed
                    self._skip_already_counted = True
                    self.restored_from_state_dict = True

        self._window_iter = self._iter_windows()

        # Optional fine-grained window fast-forward (used when resuming legacy checkpoints or tests)
        if skip_windows > 0 and not self.restored_from_state_dict:
            for _ in range(skip_windows):
                next(self._window_iter)

    def state_dict(self) -> dict[str, Any]:
        """Snapshot exact shard position, RNG state (if interleaved), and remaining token buffer."""
        return {
            "version": 1,
            "docs_consumed": int(self.docs_consumed),
            "windows_consumed": int(self.windows_consumed),
            "token_buffer": list(self._token_buffer),
            "records_state": _capture_records_state(self.records),
        }

    def _iter_windows(self) -> Iterator[tuple[list[int], list[int]]]:
        first_epoch = True

        # Drain any complete windows still buffered from a resumed mid-document token_buffer
        while len(self._token_buffer) >= self.window_len:
            window = [self._token_buffer.popleft() for _ in range(self.window_len)]
            ctx = window[: self.context_len]
            tgt = window[self.context_len :]
            self.windows_consumed += 1
            yield ctx, tgt

        while True:
            emitted_any_in_epoch = False
            source_iter: Iterable[dict[str, Any]] = self.records
            if first_epoch and self._initial_skip_docs > 0:
                if hasattr(source_iter, "skip") and callable(getattr(source_iter, "skip")):
                    source_iter = source_iter.skip(self._initial_skip_docs)  # type: ignore[attr-defined]
                else:
                    source_iter = itertools.islice(source_iter, self._initial_skip_docs, None)
                if not self._skip_already_counted:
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
                self._token_buffer.extend(ids)
                self._token_buffer.append(self.eos_id)

                while len(self._token_buffer) >= self.window_len:
                    window = [self._token_buffer.popleft() for _ in range(self.window_len)]
                    ctx = window[: self.context_len]
                    tgt = window[self.context_len :]
                    self.windows_consumed += 1
                    emitted_any_in_epoch = True
                    yield ctx, tgt

            if not emitted_any_in_epoch and len(self._token_buffer) < self.window_len:
                raise RuntimeError(
                    "Streaming dataset exhausted without producing enough tokens for even one window."
                )

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (context_ids, input_ids) tensors of shapes (B, context_len) and (B, target_len)."""
        win_gpu = self.next_packed_window(device)
        return win_gpu[:, : self.context_len], win_gpu[:, self.context_len :]

    def next_packed_window(self, device: torch.device) -> torch.Tensor:
        """Return a single contiguous (B, context_len + target_len) tensor (zero concat overhead)."""
        win_batch: list[list[int]] = []
        for _ in range(self.batch_size):
            ctx, tgt = next(self._window_iter)
            win_batch.append(ctx + tgt)
        return torch.tensor(win_batch, dtype=torch.long, device=device)


class _StreamError:
    """Sentinel wrapping an exception raised inside the prefetch producer thread."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class PrefetchWindowStream:
    """Asynchronous background-thread prefetcher for PackedWindowStream.

    Overlaps HuggingFace streaming I/O, tokenization, and window packing with GPU compute
    using pinned host memory and non_blocking H2D transfers, while snapshotting exact
    per-batch `docs_consumed`, `windows_consumed`, and shard-level `state_dict()` inside the
    producer thread (zero race conditions, 1:1 exact `--resume` semantics).
    """

    def __init__(
        self,
        stream: PackedWindowStream,
        *,
        prefetch_batches: int = 4,
        pin_memory: bool = True,
    ) -> None:
        if prefetch_batches < 1:
            raise ValueError(f"prefetch_batches must be >= 1, got {prefetch_batches}")
        self._stream = stream
        self._pin_memory = bool(pin_memory and torch.cuda.is_available())
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=prefetch_batches)
        self._stop_event = threading.Event()
        self.docs_consumed: int = stream.docs_consumed
        self.windows_consumed: int = stream.windows_consumed
        self._last_stream_state: dict[str, Any] = stream.state_dict()
        self._closed = False
        self._thread = threading.Thread(
            target=self._producer_loop,
            name="PrefetchWindowStream",
            daemon=True,
        )
        self._thread.start()

    def _producer_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                win_batch: list[list[int]] = []
                for _ in range(self._stream.batch_size):
                    ctx, tgt = next(self._stream._window_iter)
                    win_batch.append(ctx + tgt)
                win_cpu = torch.tensor(win_batch, dtype=torch.long)
                if self._pin_memory:
                    win_cpu = win_cpu.pin_memory()
                item = (
                    win_cpu,
                    self._stream.docs_consumed,
                    self._stream.windows_consumed,
                    self._stream.state_dict(),
                )
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            if not self._stop_event.is_set():
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(_StreamError(exc), timeout=0.1)
                        break
                    except queue.Full:
                        continue

    def state_dict(self) -> dict[str, Any]:
        """Return the exact stream state aligned to the last batch consumed by the training loop."""
        return copy.deepcopy(self._last_stream_state)

    def next_packed_window(self, device: torch.device) -> torch.Tensor:
        """Pop the next prefetched contiguous (B, context_len + target_len) batch in 1 async DMA transfer."""
        if self._closed:
            raise RuntimeError("Cannot read from a closed PrefetchWindowStream.")
        item = self._queue.get()
        if isinstance(item, _StreamError):
            raise item.exc
        win_cpu, docs_c, wins_c, snap_state = item
        self.docs_consumed = docs_c
        self.windows_consumed = wins_c
        self._last_stream_state = snap_state
        non_blocking = self._pin_memory and device.type == "cuda"
        return win_cpu.to(device, non_blocking=non_blocking)

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Pop the next prefetched batch as zero-copy (context_ids, input_ids) views from 1 async DMA transfer."""
        win_gpu = self.next_packed_window(device)
        c_len = self._stream.context_len
        return win_gpu[:, :c_len], win_gpu[:, c_len:]

    def close(self) -> None:
        """Stop the producer thread cleanly and drain any queued items."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def build_packed_pretrain_labels(
    full_ids: torch.Tensor,
    eos_token_id: int,
    *,
    mask_doc_boundaries: bool = True,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Build full-sequence pretraining labels from packed EOS-delimited windows (0% padding).

    When mask_doc_boundaries=True, masks the single shifted cross-document transition right after
    EOS (where position t-1 == eos_token_id predicts token t of an unrelated next document) while
    still supervising predicting EOS itself at the end of every document.
    """
    if not mask_doc_boundaries or full_ids.shape[1] < 2:
        return full_ids
    labels = full_ids.clone()
    prev_is_eos = full_ids[:, :-1] == int(eos_token_id)
    labels[:, 1:] = torch.where(prev_is_eos, ignore_index, labels[:, 1:])
    return labels


def build_doc_causal_attn_mask(
    full_ids: torch.Tensor,
    eos_token_id: int,
) -> torch.Tensor:
    """Build boolean (B, 1, T, T) intra-document causal attention mask resetting at every EOS boundary.

    Token at position t belongs to document `cumsum(prev_is_eos)` (so EOS stays at the end of its
    document and the token immediately following EOS begins a fresh document with zero cross-doc
    attention leakage). Note: custom 4D masks disable FlashAttention-2's `is_causal=True` fast path.
    """
    bsz, seq_len = full_ids.shape
    device = full_ids.device
    prev_is_eos = torch.zeros((bsz, seq_len), dtype=torch.int32, device=device)
    if seq_len > 1:
        prev_is_eos[:, 1:] = (full_ids[:, :-1] == int(eos_token_id)).to(torch.int32)
    doc_ids = prev_is_eos.cumsum(dim=1)  # (B, T)
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)  # (B, T, T)
    causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device).tril()
    return (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # (B, 1, T, T)
