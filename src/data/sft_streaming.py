"""Streaming ChatML SFT data pipeline with exact assistant-only loss masking (Paket 2).

Design invariants (AGENTS.md):
- HuggingFace datasets MUST be loaded with streaming=True (zero massive local downloads).
- Full-sequence position supervision starting at position 0 (context_ids=None, heals MLA pos 0..255).
- Loss is computed strictly on assistant response tokens + <|im_end|>; all system/user/role-header
  and padding tokens are masked with ignore_index=-100.
- Supports standard OpenAI `messages`, ShareGPT `conversations`, and Alpaca `instruction`/`output`
  schemas so HuggingFaceTB/smoltalk2 (no_think), QuixiAI/dolphin, and Qwen traces stream seamlessly.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
import queue
import random
import re
import threading
from typing import Any

import torch

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
IGNORE_INDEX = -100

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)

_ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
    "bot": "assistant",
}


@dataclass(frozen=True)
class SFTDatasetSource:
    dataset_name: str
    dataset_config: str | None = None
    split: str = "train"
    weight: float = 1.0


def resolve_chatml_stop_token_ids(tokenizer: Any) -> list[int]:
    """Return all stop token IDs (<|im_end|> and eos_token_id) supported by `tokenizer`."""
    stops: list[int] = []
    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(conv):
        im_end_id = conv(IM_END)
        if isinstance(im_end_id, int) and im_end_id >= 0:
            unk = getattr(tokenizer, "unk_token_id", None)
            if unk is None or im_end_id != unk:
                stops.append(im_end_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id not in stops:
        stops.append(eos_id)
    return stops


def format_chatml_prompt(
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Format a list of {role, content} messages into Qwen2.5 ChatML text."""
    parts: list[str] = []
    for msg in messages:
        role = _ROLE_MAP.get(str(msg.get("role", "")).strip().lower(), str(msg.get("role", "")).strip())
        content = str(msg.get("content", "")).strip()
        if not role:
            continue
        parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    if add_generation_prompt:
        parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def extract_messages(
    record: dict[str, Any],
    *,
    strip_think_tags: bool = True,
) -> list[dict[str, str]]:
    """Normalize OpenAI `messages`, ShareGPT `conversations`, or Alpaca fields into [{role, content}]."""
    raw_msgs: list[dict[str, str]] = []

    if isinstance(record.get("messages"), list):
        for m in record["messages"]:
            if not isinstance(m, dict):
                continue
            role = _ROLE_MAP.get(str(m.get("role", "")).strip().lower())
            content = m.get("content")
            if role and isinstance(content, str):
                raw_msgs.append({"role": role, "content": content})
    elif isinstance(record.get("conversations"), list):
        for m in record["conversations"]:
            if not isinstance(m, dict):
                continue
            role = _ROLE_MAP.get(str(m.get("from", m.get("role", ""))).strip().lower())
            content = m.get("value", m.get("content"))
            if role and isinstance(content, str):
                raw_msgs.append({"role": role, "content": content})
    elif isinstance(record.get("instruction"), str) and isinstance(
        record.get("output", record.get("response")), str
    ):
        sys_txt = record.get("system")
        if isinstance(sys_txt, str) and sys_txt.strip():
            raw_msgs.append({"role": "system", "content": sys_txt})
        instr = record["instruction"].strip()
        inp = record.get("input")
        user_txt = f"{instr}\n\n{inp.strip()}" if isinstance(inp, str) and inp.strip() else instr
        raw_msgs.append({"role": "user", "content": user_txt})
        out_txt = str(record.get("output", record.get("response", "")))
        raw_msgs.append({"role": "assistant", "content": out_txt})

    cleaned: list[dict[str, str]] = []
    for m in raw_msgs:
        content = m["content"]
        if strip_think_tags and m["role"] == "assistant":
            content = _THINK_BLOCK_RE.sub("", content)
        content = content.strip()
        if content:
            cleaned.append({"role": m["role"], "content": content})
    return cleaned


def encode_chatml_example(
    messages: Sequence[dict[str, str]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    ignore_index: int = IGNORE_INDEX,
) -> tuple[list[int], list[int]] | None:
    """Encode a ChatML conversation into (input_ids, labels) with strict assistant-only loss masking.

    Because DummyQwenHybridModel.forward computes shifted Cross-Entropy (`logits[:, :-1]` predicting
    `labels[:, 1:]`), setting `labels[i] = input_ids[i]` for assistant content + `<|im_end|>` and
    `ignore_index` (-100) for all system/user/role-header tokens ensures:
      - At the `\\n` token ending `<|im_start|>assistant\\n`, the target is the 1st assistant token.
      - Every assistant content token and `<|im_end|>` is supervised.
      - Zero system, user, or role-header tokens contribute to the loss.

    Returns None if the truncated sequence contains zero supervised assistant tokens.
    """
    if max_seq_len < 4 or not messages:
        return None

    input_ids: list[int] = []
    labels: list[int] = []
    newline_ids = list(tokenizer.encode("\n", add_special_tokens=False))
    im_end_ids = list(tokenizer.encode(IM_END, add_special_tokens=False))

    for msg in messages:
        role = _ROLE_MAP.get(str(msg.get("role", "")).strip().lower())
        content = str(msg.get("content", "")).strip()
        if not role or not content:
            continue

        header_ids = list(tokenizer.encode(f"{IM_START}{role}\n", add_special_tokens=False))
        body_ids = list(tokenizer.encode(content, add_special_tokens=False))

        # Role header is ALWAYS masked (-100)
        input_ids.extend(header_ids)
        labels.extend([ignore_index] * len(header_ids))

        if role == "assistant":
            # Supervise assistant content + <|im_end|> stop token
            supervised = body_ids + im_end_ids
            input_ids.extend(supervised)
            labels.extend(supervised)
            # Trailing newline after <|im_end|> is masked
            input_ids.extend(newline_ids)
            labels.extend([ignore_index] * len(newline_ids))
        else:
            turn_tail = body_ids + im_end_ids + newline_ids
            input_ids.extend(turn_tail)
            labels.extend([ignore_index] * len(turn_tail))

        if len(input_ids) >= max_seq_len:
            input_ids = input_ids[:max_seq_len]
            labels = labels[:max_seq_len]
            break

    # Verify at least one shifted target (labels[1:]) is supervised
    if len(input_ids) < 2 or not any(tok != ignore_index for tok in labels[1:]):
        return None
    return input_ids, labels


def open_sft_streaming_sources(
    sources: Sequence[SFTDatasetSource],
    *,
    streaming: bool = True,
    shuffle_buffer_size: int = 1000,
    seed: int = 42,
    records_override: Iterable[dict[str, Any]] | None = None,
) -> list[tuple[Iterable[dict[str, Any]], float]]:
    """Open one or more HuggingFace SFT sources strictly in streaming=True mode."""
    if not streaming:
        raise ValueError(
            "AGENTS.md violation: SFT data.streaming must be True (full dataset downloads are forbidden)."
        )
    if records_override is not None:
        return [(records_override, 1.0)]
    if not sources:
        raise ValueError("At least one SFT dataset source is required.")

    from datasets import load_dataset

    opened: list[tuple[Iterable[dict[str, Any]], float]] = []
    for idx, src in enumerate(sources):
        if src.weight <= 0.0:
            raise ValueError(f"SFT source weight must be > 0, got {src.weight} for {src.dataset_name}")
        kwargs: dict[str, Any] = {"split": src.split, "streaming": True}
        if src.dataset_config is not None:
            ds = load_dataset(src.dataset_name, src.dataset_config, **kwargs)
        else:
            ds = load_dataset(src.dataset_name, **kwargs)
        if shuffle_buffer_size > 0 and hasattr(ds, "shuffle"):
            ds = ds.shuffle(seed=seed + idx * 17, buffer_size=shuffle_buffer_size)
        opened.append((ds, float(src.weight)))
    return opened


class StreamingSFTBatcher:
    """Streams ChatML conversations, applies assistant-only masking, and yields (input_ids, labels) batches.

    Full-sequence supervision starts at position 0 (no context prefix masking), healing positions
    0..255 of the pretrained MLA checkpoint while keeping user/system/padding tokens masked (-100).
    """

    def __init__(
        self,
        weighted_sources: Sequence[tuple[Iterable[dict[str, Any]], float]],
        tokenizer: Any,
        *,
        seq_len: int,
        batch_size: int,
        seed: int = 42,
        pack_sequences: bool = True,
        strip_think_tags: bool = True,
        skip_examples: int = 0,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        if seq_len < 8:
            raise ValueError(f"SFT seq_len must be >= 8, got {seq_len}")
        if batch_size < 1:
            raise ValueError(f"SFT batch_size must be >= 1, got {batch_size}")

        self.weighted_sources = list(weighted_sources)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.pack_sequences = bool(pack_sequences)
        self.strip_think_tags = bool(strip_think_tags)
        self.ignore_index = ignore_index
        pad_id = getattr(tokenizer, "pad_token_id", None)
        eos_id = getattr(tokenizer, "eos_token_id", 0)
        self.pad_token_id = int(pad_id if pad_id is not None else eos_id)

        self.examples_consumed: int = 0
        self.batches_yielded: int = 0
        self._iter = self._build_batch_iterator(skip_examples=skip_examples)

    def _raw_record_stream(self, skip_examples: int) -> Iterator[dict[str, Any]]:
        rng = random.Random(self.seed)
        weights = [w for _, w in self.weighted_sources]
        n_src = len(self.weighted_sources)

        # Native fast skip when resuming a single HF IterableDataset source
        if n_src == 1 and skip_examples > 0 and hasattr(self.weighted_sources[0][0], "skip"):
            ds0 = self.weighted_sources[0][0].skip(skip_examples)
            self.examples_consumed = skip_examples
            while True:
                yielded = False
                for rec in ds0:
                    yielded = True
                    self.examples_consumed += 1
                    yield rec
                if not yielded:
                    raise RuntimeError("SFT data source yielded zero records.")
                ds0 = self.weighted_sources[0][0]

        iters = [iter(ds) for ds, _ in self.weighted_sources]
        skipped = 0
        while True:
            idx = 0 if n_src == 1 else rng.choices(range(n_src), weights=weights, k=1)[0]
            try:
                rec = next(iters[idx])
            except StopIteration:
                iters[idx] = iter(self.weighted_sources[idx][0])
                rec = next(iters[idx])
            self.examples_consumed += 1
            if skipped < skip_examples:
                skipped += 1
                continue
            yield rec

    def _encoded_sequence_stream(self, skip_examples: int) -> Iterator[tuple[list[int], list[int]]]:
        buf_ids: list[int] = []
        buf_labels: list[int] = []
        consecutive_skipped = 0

        for rec in self._raw_record_stream(skip_examples=skip_examples):
            msgs = extract_messages(rec, strip_think_tags=self.strip_think_tags)
            encoded = encode_chatml_example(
                msgs,
                self.tokenizer,
                max_seq_len=self.seq_len,
                ignore_index=self.ignore_index,
            )
            if encoded is None:
                consecutive_skipped += 1
                if consecutive_skipped >= 2000:
                    raise RuntimeError(
                        f"SFT stream skipped {consecutive_skipped} consecutive records with zero "
                        f"supervised assistant tokens inside seq_len={self.seq_len}. Check dataset "
                        "schema or increase sft.seq_len."
                    )
                continue
            consecutive_skipped = 0
            ex_ids, ex_labels = encoded

            if not self.pack_sequences:
                pad_n = self.seq_len - len(ex_ids)
                if pad_n > 0:
                    ex_ids = ex_ids + [self.pad_token_id] * pad_n
                    ex_labels = ex_labels + [self.ignore_index] * pad_n
                yield ex_ids, ex_labels
                continue

            # Pack multiple conversations cleanly back-to-back up to seq_len
            if buf_ids and len(buf_ids) + len(ex_ids) > self.seq_len:
                pad_n = self.seq_len - len(buf_ids)
                if pad_n > 0:
                    buf_ids.extend([self.pad_token_id] * pad_n)
                    buf_labels.extend([self.ignore_index] * pad_n)
                yield buf_ids, buf_labels
                buf_ids = []
                buf_labels = []

            buf_ids.extend(ex_ids)
            buf_labels.extend(ex_labels)

            if len(buf_ids) >= self.seq_len:
                yield buf_ids[: self.seq_len], buf_labels[: self.seq_len]
                buf_ids = []
                buf_labels = []

    def _build_batch_iterator(
        self, skip_examples: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        seq_iter = self._encoded_sequence_stream(skip_examples=skip_examples)
        while True:
            batch_ids: list[list[int]] = []
            batch_labels: list[list[int]] = []
            for _ in range(self.batch_size):
                ids, lbls = next(seq_iter)
                batch_ids.append(ids)
                batch_labels.append(lbls)
            self.batches_yielded += 1
            yield (
                torch.tensor(batch_ids, dtype=torch.long),
                torch.tensor(batch_labels, dtype=torch.long),
            )

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids, labels = next(self._iter)
        return input_ids.to(device), labels.to(device)


class PrefetchSFTBatcher:
    """Async pinned-memory CPU prefetcher overlapping HF SFT streaming with GPU compute."""

    def __init__(
        self,
        stream: StreamingSFTBatcher,
        *,
        device: torch.device,
        prefetch_batches: int = 4,
    ) -> None:
        self.stream = stream
        self.device = device
        self.pin_memory = device.type == "cuda"
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, prefetch_batches))
        self._stop_event = threading.Event()
        self._sentinel = object()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            while not self._stop_event.is_set():
                input_ids, labels = next(self.stream._iter)
                if self.pin_memory:
                    input_ids = input_ids.pin_memory()
                    labels = labels.pin_memory()
                item = (input_ids, labels, self.stream.examples_consumed)
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            if not self._stop_event.is_set():
                self._queue.put(exc)
        finally:
            try:
                self._queue.put(self._sentinel, timeout=0.2)
            except queue.Full:
                pass

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        item = self._queue.get()
        if isinstance(item, BaseException):
            raise item
        if item is self._sentinel:
            raise StopIteration("SFT prefetch stream terminated unexpectedly.")
        input_ids, labels, consumed = item
        nb = self.pin_memory
        return (
            input_ids.to(self.device, non_blocking=nb),
            labels.to(self.device, non_blocking=nb),
            consumed,
        )

    def close(self) -> None:
        self._stop_event.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
