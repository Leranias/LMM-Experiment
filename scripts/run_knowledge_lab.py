"""Isolated Knowledge-Density Research Lab benchmark harness (RTX 3060 12 GB).

Evaluates isolated iso-byte ablations on the 40M MLA + 0.64-Bit LowRankBitLinear + Engram proxy
under strictly bit-identical training batches, a strictly disjoint held-out FineWeb-Edu validation
set (204,800 tokens), and a synthetic Factual Knowledge-Bits-per-MB Stress-Test measuring both:
  1. Literal factual recall (Template A, seen during training),
  2. Paraphrase factual recall (Template B, ZERO shared 2-grams/3-grams with Template A, never seen
     for the 512 probe entities; template syntax taught strictly via 128 disjoint bridge entities),
  3. Counterfactual entity-binding gap (true entity vs cyclically shifted entity NLL),
  4. Intermediate evaluation checkpoints (e.g. Steps 250, 500, 750, 1000) to compute empirical
     Token-Value Multiplier (TVM) vs baseline_40m on both unique and total tokens.

Hard rules enforced (AGENTS.md):
- HuggingFace dataset strictly opened with streaming=True (no full downloads).
- Zero training checkpoints written during screening (zero disk bloat).
- Strictly repo-relative paths in all saved JSON summaries (public-repo Zero-Leak compliance).
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import TrainExperimentConfig, load_train_config
from src.data.streaming import (
    build_packed_pretrain_labels,
    load_qwen_tokenizer,
    open_streaming_text_source,
)
from src.experiments import (
    ExperimentSpec,
    compute_packed_inference_bytes,
    discover_experiments,
)
from src.model.dummy_model import DummyQwenHybridModel
from src.training.low_precision_optim import BF16MasterAdamW
from src.training.trainer import _check_and_clip_grads

DEFAULT_CONFIG_PATH = "configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml"
DEFAULT_OUTPUT_DIR = "runs/knowledge_lab"
DEFAULT_CACHE_PATH = ".cache/knowledge_lab_stream_seed42.pt"

# ---------------------------------------------------------------------------
# Synthetic Factual Knowledge Stress-Test ("Knowledge-Bits-per-MB Probe")
# ---------------------------------------------------------------------------
_FIRST_NAMES: tuple[str, ...] = (
    "Kaelen", "Orlith", "Vexra", "Thalor", "Mireth", "Zorvyn", "Selyra", "Draxen",
    "Nymra", "Caldric", "Brevik", "Talyra", "Quorix", "Jovran", "Lyrith", "Fendrel",
    "Cendrix", "Haldor", "Solvane", "Vornik", "Xylara", "Korvath", "Peloria", "Zynara",
    "Tarnesh", "Osterik", "Malvorn", "Relyssa", "Dravik", "Velorin", "Kythera", "Galdor",
)
_LAST_NAMES: tuple[str, ...] = (
    "Aelorn", "Bravik", "Corveth", "Durnok", "Elviran", "Falcora", "Grimhal", "Hexor",
    "Irvane", "Jalkor", "Kestril", "Lorvath", "Mornix", "Norvel", "Orvath", "Pryden",
    "Qalden", "Rovik", "Sarnok", "Torvyn", "Ulvrik", "Valdren", "Wyrden", "Xandor",
    "Yorvik", "Zeldrin", "Arveth", "Belnor", "Crovik", "Drelin", "Fyrn", "Golvik",
)
_CITY_PREFIXES: tuple[str, ...] = ("Zeph", "Kald", "Vorn", "Taly", "Mire", "Cend", "Solv", "Ostr")
_CITY_SUFFIXES: tuple[str, ...] = ("oria", "haven", "holm", "vale", "spire", "gard", "port", "mire")
_ARTIFACT_PREFIXES: tuple[str, ...] = (
    "Chrono", "Aether", "Prisma", "Flux", "Gravi", "Helio", "Vortex", "Cryo"
)
_ARTIFACT_SUFFIXES: tuple[str, ...] = (
    "loom", "spindle", "coil", "compass", "lens", "forge", "resonator", "diode"
)
_INSTITUTE_PREFIXES: tuple[str, ...] = (
    "Arktel", "Borev", "Caelor", "Drakyn", "Elysva", "Fornik", "Galvex", "Hypren"
)
_INSTITUTE_SUFFIXES: tuple[str, ...] = ("ix", "on", "um", "ar", "is", "en", "os", "al")


@dataclass(frozen=True)
class SyntheticFact:
    fact_id: int
    first: str
    last: str
    city: str
    year: str
    artifact: str
    institute: str
    is_bridge: bool

    def render_literal(self) -> str:
        return (
            f"Fact: {self.first} {self.last} was born in {self.city} in {self.year} "
            f"and invented {self.artifact} at {self.institute}."
        )

    def render_paraphrase(self) -> str:
        # Reversed name order & completely disjoint syntax -> ZERO shared 2-grams/3-grams
        # involving the entity or preceding any answer slot relative to render_literal()!
        return (
            f"Profile of {self.last}, {self.first} | birthplace: {self.city} | "
            f"year: {self.year} | invention: {self.artifact} | lab: {self.institute}."
        )


@dataclass
class TokenizedFactExample:
    fact_id: int
    token_ids: list[int]
    # List of 4 target spans (city, year, artifact, institute); each span is list of token positions
    target_spans: list[list[int]]
    all_target_positions: list[int]


@dataclass
class FactProbeSuite:
    seed: int
    num_probe: int
    num_bridge: int
    probe_facts: list[SyntheticFact]
    bridge_facts: list[SyntheticFact]
    literal_examples: list[TokenizedFactExample]
    paraphrase_examples: list[TokenizedFactExample]
    counterfactual_literal_examples: list[TokenizedFactExample]
    counterfactual_paraphrase_examples: list[TokenizedFactExample]
    bridge_paraphrase_examples: list[TokenizedFactExample]
    num_literal_target_tokens: int
    num_paraphrase_target_tokens: int
    train_fact_sequences: list[list[int]]  # Token sequences injected into training (with EOS)
    suite_sha256: str


def _build_synthetic_pools() -> tuple[list[str], list[str], list[str], list[str]]:
    cities = [f"{p}{s}" for p in _CITY_PREFIXES for s in _CITY_SUFFIXES]
    years = [str(y) for y in range(2100, 2200)]
    artifacts = [f"{p}{s}" for p in _ARTIFACT_PREFIXES for s in _ARTIFACT_SUFFIXES]
    institutes = [f"{p}{s}" for p in _INSTITUTE_PREFIXES for s in _INSTITUTE_SUFFIXES]
    return cities, years, artifacts, institutes


def _tokenize_with_answer_spans(
    tokenizer: Any,
    text: str,
    values: tuple[str, str, str, str],
) -> tuple[list[int], list[list[int]]]:
    """Tokenize `text` and find exact token positions corresponding to each factual value span.

    Uses character offset mapping when supported by fast HF tokenizers, falling back to exact
    prefix-length boundary alignment for simple/mock tokenizers in unit tests.
    """
    # Locate exact character span [start, end) of each answer value in order
    char_spans: list[tuple[int, int]] = []
    cursor = 0
    for val in values:
        idx = text.find(val, cursor)
        if idx < 0:
            raise ValueError(f"Could not locate value {val!r} in text {text!r} from offset {cursor}.")
        char_spans.append((idx, idx + len(val)))
        cursor = idx + len(val)

    # Fast HuggingFace tokenizer path: exact character offsets
    if callable(tokenizer):
        try:
            enc = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            if "offset_mapping" in enc and "input_ids" in enc:
                ids = [int(t) for t in enc["input_ids"]]
                offsets = enc["offset_mapping"]
                token_spans: list[list[int]] = []
                for c_start, c_end in char_spans:
                    pos_list: list[int] = []
                    for pos, (t_start, t_end) in enumerate(offsets):
                        # Overlap check against the non-whitespace value span [c_start, c_end)
                        if pos >= 1 and t_end > c_start and t_start < c_end:
                            pos_list.append(pos)
                    if not pos_list:
                        raise RuntimeError(
                            f"Empty token span for char span ({c_start}, {c_end}) in {text!r}."
                        )
                    token_spans.append(pos_list)
                return ids, token_spans
        except TypeError:
            pass

    # Fallback for mock tokenizers without offset_mapping: encode incremental prefixes
    ids = [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    token_spans = []
    for c_start, c_end in char_spans:
        prefix_before = tokenizer.encode(text[:c_start].rstrip(), add_special_tokens=False)
        prefix_after = tokenizer.encode(text[:c_end], add_special_tokens=False)
        start_tok = max(1, len(prefix_before))
        end_tok = max(start_tok + 1, len(prefix_after))
        end_tok = min(end_tok, len(ids))
        token_spans.append(list(range(start_tok, end_tok)))
    return ids, token_spans


def _build_tokenized_example(
    tokenizer: Any,
    fact_id: int,
    text: str,
    values: tuple[str, str, str, str],
) -> TokenizedFactExample:
    ids, spans = _tokenize_with_answer_spans(tokenizer, text, values)
    all_pos = [p for sp in spans for p in sp]
    return TokenizedFactExample(
        fact_id=fact_id,
        token_ids=ids,
        target_spans=spans,
        all_target_positions=all_pos,
    )


def build_fact_probe_suite(
    tokenizer: Any,
    *,
    num_probe: int = 512,
    num_bridge: int = 128,
    seed: int = 20260401,
) -> FactProbeSuite:
    """Build deterministic synthetic entity biographies + zero-N-gram-overlap paraphrase probes."""
    if num_probe + num_bridge > len(_FIRST_NAMES) * len(_LAST_NAMES):
        raise ValueError("Requested more entities than available unique (First, Last) pairs.")

    rng = random.Random(seed)
    cities, years, artifacts, institutes = _build_synthetic_pools()

    all_pairs = [(f, l) for f in _FIRST_NAMES for l in _LAST_NAMES]
    rng.shuffle(all_pairs)
    chosen_pairs = all_pairs[: num_bridge + num_probe]

    bridge_facts: list[SyntheticFact] = []
    probe_facts: list[SyntheticFact] = []
    for idx, (first, last) in enumerate(chosen_pairs):
        fact = SyntheticFact(
            fact_id=idx,
            first=first,
            last=last,
            city=cities[rng.randrange(len(cities))],
            year=years[rng.randrange(len(years))],
            artifact=artifacts[rng.randrange(len(artifacts))],
            institute=institutes[rng.randrange(len(institutes))],
            is_bridge=(idx < num_bridge),
        )
        if fact.is_bridge:
            bridge_facts.append(fact)
        else:
            probe_facts.append(fact)

    eos_id = int(tokenizer.eos_token_id)

    literal_examples: list[TokenizedFactExample] = []
    paraphrase_examples: list[TokenizedFactExample] = []
    cf_literal_examples: list[TokenizedFactExample] = []
    cf_paraphrase_examples: list[TokenizedFactExample] = []
    bridge_paraphrase_examples: list[TokenizedFactExample] = []

    # Verify zero 2-gram overlap between Template A and Template B prefixes (before first answer)
    for i, fact in enumerate(probe_facts):
        vals = (fact.city, fact.year, fact.artifact, fact.institute)
        lit_ex = _build_tokenized_example(tokenizer, fact.fact_id, fact.render_literal(), vals)
        para_ex = _build_tokenized_example(tokenizer, fact.fact_id, fact.render_paraphrase(), vals)

        # Audit: zero shared cross-word / predicate 2-grams between Template A and Template B!
        # (Single-word BPE subword bigrams inside <First> or <Last> alone are shared by ~20
        # distinct entities and carry zero unique entity identity; no cross-word or pair-joining
        # 2-gram is allowed to overlap.)
        lit_prefix = lit_ex.token_ids[: lit_ex.target_spans[0][0]]
        para_prefix = para_ex.token_ids[: para_ex.target_spans[0][0]]
        lit_bigrams = set(zip(lit_prefix, lit_prefix[1:]))
        para_bigrams = set(zip(para_prefix, para_prefix[1:]))
        first_toks = [int(t) for t in tokenizer.encode(" " + fact.first, add_special_tokens=False)]
        last_toks = [int(t) for t in tokenizer.encode(" " + fact.last, add_special_tokens=False)]
        allowed_single_word_internals = (
            set(zip(first_toks, first_toks[1:])) | set(zip(last_toks, last_toks[1:]))
        )
        disallowed_overlap = (lit_bigrams & para_bigrams) - allowed_single_word_internals
        if disallowed_overlap:
            raise AssertionError(
                f"Paraphrase leakage: Template A and Template B share cross-word/predicate "
                f"2-grams {disallowed_overlap} for entity {fact.first} {fact.last}."
            )

        literal_examples.append(lit_ex)
        paraphrase_examples.append(para_ex)

        # Counterfactual entity-binding probe: pair entity[(i+1)%N] with entity[i]'s attributes
        wrong = probe_facts[(i + 1) % len(probe_facts)]
        cf_fact = SyntheticFact(
            fact_id=fact.fact_id,
            first=wrong.first,
            last=wrong.last,
            city=fact.city,
            year=fact.year,
            artifact=fact.artifact,
            institute=fact.institute,
            is_bridge=False,
        )
        cf_literal_examples.append(
            _build_tokenized_example(tokenizer, fact.fact_id, cf_fact.render_literal(), vals)
        )
        cf_paraphrase_examples.append(
            _build_tokenized_example(tokenizer, fact.fact_id, cf_fact.render_paraphrase(), vals)
        )

    for bfact in bridge_facts:
        bvals = (bfact.city, bfact.year, bfact.artifact, bfact.institute)
        bridge_paraphrase_examples.append(
            _build_tokenized_example(tokenizer, bfact.fact_id, bfact.render_paraphrase(), bvals)
        )

    # Training fact corpus:
    # - 512 Probe entities: STRICTLY Template A ONLY (NEVER Template B!)
    # - 128 Bridge entities: BOTH Template A and Template B (teaches Template B syntax!)
    train_fact_sequences: list[list[int]] = []
    for ex in literal_examples:
        train_fact_sequences.append(ex.token_ids + [eos_id])
    for bfact in bridge_facts:
        b_lit_ids = [int(t) for t in tokenizer.encode(bfact.render_literal(), add_special_tokens=False)]
        b_para_ids = [int(t) for t in tokenizer.encode(bfact.render_paraphrase(), add_special_tokens=False)]
        train_fact_sequences.append(b_lit_ids + [eos_id])
        train_fact_sequences.append(b_para_ids + [eos_id])

    h = hashlib.sha256()
    for seq in train_fact_sequences:
        h.update(bytes(f"{seq}\n", "utf-8"))
    suite_sha = h.hexdigest()[:16]

    return FactProbeSuite(
        seed=seed,
        num_probe=len(probe_facts),
        num_bridge=len(bridge_facts),
        probe_facts=probe_facts,
        bridge_facts=bridge_facts,
        literal_examples=literal_examples,
        paraphrase_examples=paraphrase_examples,
        counterfactual_literal_examples=cf_literal_examples,
        counterfactual_paraphrase_examples=cf_paraphrase_examples,
        bridge_paraphrase_examples=bridge_paraphrase_examples,
        num_literal_target_tokens=sum(len(e.all_target_positions) for e in literal_examples),
        num_paraphrase_target_tokens=sum(len(e.all_target_positions) for e in paraphrase_examples),
        train_fact_sequences=train_fact_sequences,
        suite_sha256=suite_sha,
    )


def _pack_fact_windows(
    fact_sequences: list[list[int]],
    *,
    num_windows: int,
    window_len: int,
    seed: int,
) -> tuple[torch.Tensor, float]:
    """Deterministically pack cycling shuffled synthetic facts into fixed-length windows."""
    if num_windows <= 0:
        return torch.empty((0, window_len), dtype=torch.int32), 0.0
    rng = random.Random(seed + 7919)
    buf: deque[int] = deque()
    windows: list[list[int]] = []
    order = list(range(len(fact_sequences)))
    total_fact_occurrences = 0

    while len(windows) < num_windows:
        rng.shuffle(order)
        for idx in order:
            seq = fact_sequences[idx]
            buf.extend(seq)
            total_fact_occurrences += 1
            while len(buf) >= window_len and len(windows) < num_windows:
                windows.append([buf.popleft() for _ in range(window_len)])
            if len(windows) >= num_windows:
                break

    approx_passes = total_fact_occurrences / float(max(1, len(fact_sequences)))
    return torch.tensor(windows, dtype=torch.int32), approx_passes


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


def load_or_build_stream_cache(
    cfg: TrainExperimentConfig,
    tokenizer: Any,
    *,
    val_tokens: int,
    max_train_steps: int,
    cache_path: Path | None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream disjoint Held-out Validation and Training windows from FineWeb-Edu (streaming=True).

    Streams validation windows FIRST and training windows STRICTLY AFTER validation documents so
    there is zero document overlap regardless of `max_train_steps` (1000 vs 2500).
    """
    window_len = cfg.data.context_len + cfg.data.target_len
    batch_size = cfg.training.batch_size
    num_val_windows = val_tokens // window_len
    if num_val_windows < batch_size or num_val_windows % batch_size != 0:
        num_val_windows = max(batch_size, (num_val_windows // batch_size) * batch_size)
    num_train_windows_needed = max_train_steps * batch_size

    if cache_path is not None and cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cached.get("seed") == cfg.seed
            and cached.get("window_len") == window_len
            and cached.get("dataset_name") == cfg.data.dataset_name
            and cached.get("dataset_config") == cfg.data.dataset_config
            and cached["val_windows"].shape[0] == num_val_windows
            and cached["train_fw_windows"].shape[0] >= num_train_windows_needed
        ):
            if verbose:
                print(
                    f"[Data] Loaded deterministic RAM cache ({cache_path.as_posix()}): "
                    f"val={cached['val_windows'].numel():,} tok (sha={cached['val_sha256']}), "
                    f"train_fw={cached['train_fw_windows'].shape[0]} windows."
                )
            return cached

    if verbose:
        print(
            f"[Data] Streaming FineWeb-Edu (streaming=True, seed={cfg.seed}): "
            f"{num_val_windows} val windows ({num_val_windows * window_len:,} tok) + "
            f"{num_train_windows_needed} train windows ({num_train_windows_needed * window_len:,} tok)..."
        )
    t0 = time.perf_counter()
    records = open_streaming_text_source(cfg.data, seed=cfg.seed, skip_docs=0)
    eos_id = int(tokenizer.eos_token_id)

    val_windows: list[list[int]] = []
    train_windows: list[list[int]] = []
    val_doc_hashes: set[str] = set()
    train_doc_hashes: set[str] = set()
    overlap_docs_skipped = 0

    buf: deque[int] = deque()
    phase = "val"
    docs_val = 0
    docs_train = 0

    # Synthetic entity names to verify zero contamination in FineWeb-Edu
    sentinel_entities = {f"{_FIRST_NAMES[i]} {_LAST_NAMES[i]}" for i in range(min(8, len(_FIRST_NAMES)))}
    synthetic_hits = 0

    for record in records:
        text = record.get(cfg.data.text_column, "")
        if not isinstance(text, str) or not text.strip():
            continue
        doc_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]

        if phase == "train":
            if doc_hash in val_doc_hashes:
                overlap_docs_skipped += 1
                continue
            train_doc_hashes.add(doc_hash)
            docs_train += 1
        else:
            val_doc_hashes.add(doc_hash)
            docs_val += 1

        for ent in sentinel_entities:
            if ent in text:
                synthetic_hits += 1

        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos_id)

        if phase == "val":
            while len(buf) >= window_len and len(val_windows) < num_val_windows:
                val_windows.append([buf.popleft() for _ in range(window_len)])
            if len(val_windows) >= num_val_windows:
                # CRITICAL: Clear leftover tokens from the last validation document so ZERO tokens
                # from any validation document leak into the first training window!
                buf.clear()
                phase = "train"
        else:
            while len(buf) >= window_len and len(train_windows) < num_train_windows_needed:
                train_windows.append([buf.popleft() for _ in range(window_len)])
            if len(train_windows) >= num_train_windows_needed:
                break

    if len(val_windows) < num_val_windows or len(train_windows) < num_train_windows_needed:
        raise RuntimeError(
            f"Stream exhausted early: got {len(val_windows)}/{num_val_windows} val windows, "
            f"{len(train_windows)}/{num_train_windows_needed} train windows."
        )

    assert len(val_doc_hashes & train_doc_hashes) == 0, "Val/Train document overlap detected!"

    val_t = torch.tensor(val_windows, dtype=torch.int32)
    train_t = torch.tensor(train_windows, dtype=torch.int32)
    payload = {
        "seed": cfg.seed,
        "window_len": window_len,
        "dataset_name": cfg.data.dataset_name,
        "dataset_config": cfg.data.dataset_config,
        "val_windows": val_t,
        "train_fw_windows": train_t,
        "val_sha256": _tensor_sha256(val_t),
        "train_fw_sha256": _tensor_sha256(train_t),
        "val_docs_consumed": docs_val,
        "train_docs_consumed": docs_train,
        "overlap_docs_skipped": overlap_docs_skipped,
        "synthetic_entity_hits_in_fineweb": synthetic_hits,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache_path)
    if verbose:
        dt = time.perf_counter() - t0
        print(
            f"[Data] Streamed in {dt:.1f}s (val_docs={docs_val}, train_docs={docs_train}, "
            f"val_sha={payload['val_sha256']}, overlap_skipped={overlap_docs_skipped}, "
            f"synth_hits={synthetic_hits})."
        )
    return payload


def assemble_interleaved_train_batches(
    fw_windows: torch.Tensor,
    fact_suite: FactProbeSuite,
    *,
    num_steps: int,
    batch_size: int,
    fact_fraction: float,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Deterministically interleave FineWeb-Edu and Synthetic Fact windows into [steps, B, T]."""
    total_windows = num_steps * batch_size
    window_len = int(fw_windows.shape[1])
    num_fact_windows = int(round(total_windows * fact_fraction))
    num_fw_windows = total_windows - num_fact_windows
    if fw_windows.shape[0] < num_fw_windows:
        raise ValueError(
            f"Need {num_fw_windows} FineWeb-Edu windows, cache only has {fw_windows.shape[0]}."
        )

    fact_windows, approx_passes = _pack_fact_windows(
        fact_suite.train_fact_sequences,
        num_windows=num_fact_windows,
        window_len=window_len,
        seed=seed,
    )

    # Uniform deterministic interleaving across all steps (even spacing so facts appear throughout!)
    combined = torch.empty((total_windows, window_len), dtype=torch.int32)
    is_fact_slot = [False] * total_windows
    if num_fact_windows > 0:
        stride = total_windows / float(num_fact_windows)
        for k in range(num_fact_windows):
            slot = min(total_windows - 1, int(math.floor((k + 0.5) * stride)))
            while is_fact_slot[slot]:
                slot = (slot + 1) % total_windows
            is_fact_slot[slot] = True

    fw_idx = 0
    f_idx = 0
    for pos in range(total_windows):
        if is_fact_slot[pos]:
            combined[pos] = fact_windows[f_idx]
            f_idx += 1
        else:
            combined[pos] = fw_windows[fw_idx]
            fw_idx += 1

    batches = combined.view(num_steps, batch_size, window_len).contiguous()
    meta = {
        "num_steps": num_steps,
        "batch_size": batch_size,
        "window_len": window_len,
        "total_windows": total_windows,
        "fineweb_windows": num_fw_windows,
        "fact_windows": num_fact_windows,
        "fact_fraction": round(num_fact_windows / float(max(1, total_windows)), 4),
        "approx_passes_per_fact": round(approx_passes, 2),
        "train_batches_sha256": _tensor_sha256(batches),
    }
    return batches, meta


# ---------------------------------------------------------------------------
# Evaluation Routines (Held-out FineWeb-Edu + Synthetic Factual Knowledge)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_heldout_val(
    model: nn.Module,
    val_windows: torch.Tensor,
    *,
    batch_size: int,
    eos_id: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Evaluate exact token-weighted held-out FineWeb-Edu NLL & PPL (standard t+1 CE only)."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    n_win = int(val_windows.shape[0])

    try:
        for start in range(0, n_win, batch_size):
            batch_ids = val_windows[start : start + batch_size].to(device=device, dtype=torch.long)
            labels = build_packed_pretrain_labels(batch_ids, eos_id, mask_doc_boundaries=True)
            valid_count = int((labels[:, 1:] != -100).sum().item())
            if valid_count <= 0:
                continue

            if autocast_dtype is not None and device.type == "cuda":
                ctx = torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)
            else:
                ctx = torch.amp.autocast(device_type=device.type, enabled=False)
            with ctx:
                out = model(input_ids=batch_ids, context_ids=None, labels=labels, return_logits=False)
            loss_val = float(out["loss"].detach().float().item())
            total_nll += loss_val * valid_count
            total_tokens += valid_count
    finally:
        model.train(was_training)

    val_loss = total_nll / float(max(1, total_tokens))
    val_ppl = math.exp(min(val_loss, 20.0))
    return {
        "val_loss": round(val_loss, 5),
        "val_ppl": round(val_ppl, 3),
        "val_eval_tokens": float(total_tokens),
    }


@torch.no_grad()
def _score_fact_examples(
    model: nn.Module,
    examples: list[TokenizedFactExample],
    *,
    eos_id: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    eval_batch_size: int = 16,
) -> dict[str, float]:
    """Compute exact NLL, Top-1 token accuracy, and Exact-Span accuracy strictly on factual spans."""
    if not examples:
        return {"nll": 0.0, "ppl": 1.0, "top1_acc": 0.0, "exact_span_acc": 0.0, "num_tokens": 0.0}

    total_nll = 0.0
    total_correct = 0
    total_tokens = 0
    total_spans = 0
    exact_spans = 0

    for start in range(0, len(examples), eval_batch_size):
        chunk = examples[start : start + eval_batch_size]
        max_len = max(len(ex.token_ids) for ex in chunk)
        inp = torch.full((len(chunk), max_len), eos_id, dtype=torch.long, device=device)
        for row_i, ex in enumerate(chunk):
            inp[row_i, : len(ex.token_ids)] = torch.tensor(ex.token_ids, dtype=torch.long, device=device)

        if autocast_dtype is not None and device.type == "cuda":
            ctx = torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)
        else:
            ctx = torch.amp.autocast(device_type=device.type, enabled=False)
        with ctx:
            out = model(input_ids=inp, context_ids=None, labels=None, return_logits=True)
        logits = out["logits"].float()  # (B, L, V)

        # Compute per-position CE loss and argmax predictions for shifted next-token targets
        shift_logits = logits[:, :-1, :]  # predicts inp[:, 1:]
        shift_targets = inp[:, 1:]
        per_tok_nll = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.shape[-1]),
            shift_targets.reshape(-1),
            reduction="none",
        ).view(len(chunk), max_len - 1)
        preds = shift_logits.argmax(dim=-1)  # (B, L-1)

        per_tok_nll_cpu = per_tok_nll.cpu()
        preds_cpu = preds.cpu()
        targets_cpu = shift_targets.cpu()
        del out, logits, shift_logits, per_tok_nll, preds

        for row_i, ex in enumerate(chunk):
            for span in ex.target_spans:
                total_spans += 1
                span_all_ok = True
                for pos in span:
                    shift_idx = pos - 1
                    total_nll += float(per_tok_nll_cpu[row_i, shift_idx].item())
                    ok = int(preds_cpu[row_i, shift_idx].item()) == int(targets_cpu[row_i, shift_idx].item())
                    total_correct += int(ok)
                    total_tokens += 1
                    if not ok:
                        span_all_ok = False
                if span_all_ok:
                    exact_spans += 1

    mean_nll = total_nll / float(max(1, total_tokens))
    return {
        "nll": round(mean_nll, 5),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
        "top1_acc": round(total_correct / float(max(1, total_tokens)), 5),
        "exact_span_acc": round(exact_spans / float(max(1, total_spans)), 5),
        "num_tokens": float(total_tokens),
    }


@torch.no_grad()
def evaluate_fact_probe(
    model: nn.Module,
    suite: FactProbeSuite,
    *,
    vocab_size: int,
    packed_total_mb: float,
    eos_id: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    """Run literal, paraphrase, counterfactual, and bridge factual probes."""
    was_training = model.training
    model.eval()
    try:
        lit = _score_fact_examples(
            model, suite.literal_examples, eos_id=eos_id, device=device, autocast_dtype=autocast_dtype
        )
        para = _score_fact_examples(
            model, suite.paraphrase_examples, eos_id=eos_id, device=device, autocast_dtype=autocast_dtype
        )
        cf_lit = _score_fact_examples(
            model,
            suite.counterfactual_literal_examples,
            eos_id=eos_id,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        cf_para = _score_fact_examples(
            model,
            suite.counterfactual_paraphrase_examples,
            eos_id=eos_id,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        bridge_para = _score_fact_examples(
            model,
            suite.bridge_paraphrase_examples,
            eos_id=eos_id,
            device=device,
            autocast_dtype=autocast_dtype,
        )
    finally:
        model.train(was_training)

    h_uniform = math.log(float(vocab_size))
    mb_denom = max(packed_total_mb, 1e-6)
    bits_memorized = max(0.0, (h_uniform - lit["nll"]) / math.log(2.0)) * lit["num_tokens"]
    knowledge_bits_per_mb = bits_memorized / mb_denom

    binding_gap_lit = cf_lit["nll"] - lit["nll"]
    binding_bits_per_mb = (
        max(0.0, binding_gap_lit / math.log(2.0)) * lit["num_tokens"] / mb_denom
    )
    binding_gap_para = cf_para["nll"] - para["nll"]

    return {
        "fact_nll": lit["nll"],
        "fact_ppl": lit["ppl"],
        "fact_top1_acc": lit["top1_acc"],
        "fact_exact_span_acc": lit["exact_span_acc"],
        "fact_paraphrase_nll": para["nll"],
        "fact_paraphrase_ppl": para["ppl"],
        "fact_paraphrase_acc": para["top1_acc"],
        "fact_paraphrase_exact_span_acc": para["exact_span_acc"],
        "fact_counterfactual_nll": cf_lit["nll"],
        "fact_binding_gain_nats": round(binding_gap_lit, 5),
        "fact_paraphrase_binding_gain_nats": round(binding_gap_para, 5),
        "bridge_paraphrase_acc": bridge_para["top1_acc"],
        "num_fact_target_tokens": lit["num_tokens"],
        "knowledge_bits_per_mb": round(knowledge_bits_per_mb, 2),
        "entity_binding_bits_per_mb": round(binding_bits_per_mb, 2),
    }


# ---------------------------------------------------------------------------
# Model Alignment, Optimizer, Scheduler, and TVM Computation
# ---------------------------------------------------------------------------
def _align_model_device_and_dtype(
    model: nn.Module,
    device: torch.device,
    expected_master: torch.dtype,
) -> None:
    """Cast trainable float params to expected_master (preserving ties) and move to device."""
    for p in model.parameters():
        if p.is_floating_point() and p.dtype != expected_master:
            p.data = p.data.to(dtype=expected_master)
    model.to(device=device)
    if (
        hasattr(model, "cfg")
        and getattr(model.cfg, "tie_word_embeddings", False)
        and hasattr(model, "lm_head")
        and hasattr(model, "embed_tokens")
    ):
        model.lm_head.weight = model.embed_tokens.weight


def _build_default_optimizer(
    model: nn.Module,
    cfg: TrainExperimentConfig,
) -> torch.optim.Optimizer:
    if cfg.precision.master_dtype == "bf16":
        return BF16MasterAdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            stochastic_rounding=cfg.precision.stochastic_rounding,
            state_dtype=cfg.precision.optimizer_state_dtype,  # type: ignore[arg-type]
            state_block_size=cfg.precision.optimizer_state_block_size,
            state_stochastic_rounding=cfg.precision.optimizer_state_stochastic_rounding,
            sr_seed=cfg.seed,
        )
    return torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        betas=cfg.training.betas,
        weight_decay=cfg.training.weight_decay,
    )


def _build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    max_steps: int,
    warmup_steps: int,
    lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    min_ratio = min_lr / max(lr, 1e-12)

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if max_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, max_steps - warmup_steps))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _sanitize_diagnostics(raw: dict[str, Any] | None) -> dict[str, Any]:
    if not raw:
        return {}
    clean: dict[str, Any] = {}
    for k, v in raw.items():
        key = str(k)
        if isinstance(v, torch.Tensor):
            if v.numel() == 1:
                clean[key] = round(float(v.detach().cpu().item()), 6)
            else:
                clean[key] = [round(float(x), 6) for x in v.detach().float().cpu().flatten().tolist()[:16]]
        elif isinstance(v, bool):
            clean[key] = v
        elif isinstance(v, (int, float)):
            clean[key] = round(float(v), 6) if isinstance(v, float) else int(v)
        else:
            clean[key] = str(v)
    return clean


def compute_empirical_tvm(
    method_trajectory: list[dict[str, Any]],
    baseline_trajectory: list[dict[str, Any]],
    *,
    metric_key: str,
    lower_is_better: bool = True,
    token_key: str = "unique_source_tokens_seen",
) -> float | None:
    """Compute Token-Value Multiplier: baseline_tokens_to_reach_target / method_tokens_to_reach_target.

    Uses the final baseline value as the target threshold (so TVM > 1.0 means the method reached
    baseline's final quality using fewer tokens; e.g. TVM = 2.0 means 2x fewer tokens needed!).
    If the method never reaches baseline's final metric, evaluates the reverse ratio at method's
    final value (giving TVM < 1.0).
    """
    if not method_trajectory or not baseline_trajectory:
        return None

    def _first_tokens_reaching(
        traj: list[dict[str, Any]], target: float, t_key: str
    ) -> float | None:
        prev_tok: float | None = None
        prev_val: float | None = None
        for pt in traj:
            tok = float(pt.get(t_key, pt.get("total_train_tokens_processed", 0.0)))
            val = float(pt[metric_key])
            reached = (val <= target) if lower_is_better else (val >= target)
            if reached:
                if prev_tok is None or prev_val is None:
                    return tok
                denom = val - prev_val
                if abs(denom) < 1e-12:
                    return tok
                frac = min(1.0, max(0.0, (target - prev_val) / denom))
                return prev_tok + frac * (tok - prev_tok)
            prev_tok = tok
            prev_val = val
        return None

    base_final = baseline_trajectory[-1]
    base_target = float(base_final[metric_key])
    base_tokens = float(base_final.get(token_key, base_final.get("total_train_tokens_processed", 0.0)))
    if base_tokens <= 0.0:
        return None

    method_tok_at_base = _first_tokens_reaching(method_trajectory, base_target, token_key)
    if method_tok_at_base is not None and method_tok_at_base > 0.0:
        return round(base_tokens / method_tok_at_base, 3)

    # Method did not reach baseline's final quality -> interpolate where baseline reached method's final
    method_final = method_trajectory[-1]
    method_val = float(method_final[metric_key])
    method_tokens = float(
        method_final.get(token_key, method_final.get("total_train_tokens_processed", 0.0))
    )
    if method_tokens <= 0.0:
        return None
    base_tok_at_method = _first_tokens_reaching(baseline_trajectory, method_val, token_key)
    if base_tok_at_method is not None and base_tok_at_method > 0.0:
        return round(base_tok_at_method / method_tokens, 3)
    return None


# ---------------------------------------------------------------------------
# Main Experiment Runner
# ---------------------------------------------------------------------------
def run_single_experiment(
    spec: ExperimentSpec,
    base_cfg: TrainExperimentConfig,
    *,
    train_batches: torch.Tensor,
    val_windows: torch.Tensor,
    fact_suite: FactProbeSuite,
    data_meta: dict[str, Any],
    eos_id: int,
    steps: int,
    eval_every: int,
    output_dir: Path,
    save_cache_ckpt: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run one strictly isolated experiment on CUDA (or CPU in tests) and save compact JSON."""
    cfg = replace(
        base_cfg,
        training=replace(base_cfg.training, max_steps=steps),
    )

    device = torch.device(cfg.training.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Refusing silent CPU fallback.")

    # Strict deterministic reset per run
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    expected_master = cfg.precision.torch_master_dtype()
    autocast_dtype = cfg.precision.torch_autocast_dtype() if cfg.precision.use_autocast else None

    # 1. Build fresh base model on CPU, apply optional patch_model, align BF16 + device
    model: nn.Module = DummyQwenHybridModel(cfg.model)
    patch_meta: dict[str, Any] = {}
    if spec.patch_model is not None:
        res = spec.patch_model(model, cfg)
        if isinstance(res, dict):
            patch_meta = _sanitize_diagnostics(res)
    _align_model_device_and_dtype(model, device, expected_master)

    # 2. Audit exact packed inference footprint BEFORE training
    packed_stats = compute_packed_inference_bytes(model)
    packed_total_mb = float(packed_stats["packed_total_mb"])

    if verbose:
        print(
            f"\n==================== [{spec.name}] ({spec.track}) ====================\n"
            f"Desc:   {spec.description}\n"
            f"Packed: total={packed_stats['packed_total_mb']:.3f} MiB | "
            f"linear={packed_stats['packed_linear_mb']:.3f} MiB | "
            f"engram={packed_stats['packed_engram_mb']:.3f} MiB "
            f"(table={packed_stats['packed_engram_table_mb']:.3f}) | "
            f"embed={packed_stats['packed_embed_mb']:.3f} MiB | "
            f"other={packed_stats['packed_other_mb']:.3f} MiB | "
            f"train_only={packed_stats['training_only_mb']:.3f} MiB"
        )

    # 3. Build optimizer & cosine scheduler
    optimizer = (
        spec.build_optimizer(model, cfg)
        if spec.build_optimizer is not None
        else _build_default_optimizer(model, cfg)
    )
    scheduler = _build_cosine_scheduler(
        optimizer,
        max_steps=steps,
        warmup_steps=cfg.training.warmup_steps,
        lr=cfg.training.learning_rate,
        min_lr=cfg.training.min_learning_rate,
    )

    # 4. Determine evaluation checkpoints (always includes final step)
    eval_steps: set[int] = set()
    if eval_every > 0:
        for s in range(eval_every, steps + 1, eval_every):
            eval_steps.add(s)
    eval_steps.add(steps)

    eval_trajectory: list[dict[str, Any]] = []
    train_loss_curve: list[dict[str, Any]] = []
    gnorms: list[float] = []
    total_train_tokens = 0
    unique_source_tokens = 0
    steady_tokens = 0
    steady_time_s = 0.0
    steady_warmup = min(10, max(1, steps // 10))
    eval_time_total_s = 0.0

    need_logits_train = (
        spec.needs_logits if spec.needs_logits is not None else (spec.compute_loss is not None)
    )
    batch_size = cfg.training.batch_size
    window_len = int(train_batches.shape[2])

    model.train()
    t_run_start = time.perf_counter()

    for step in range(1, steps + 1):
        t_step_start = time.perf_counter()
        raw_window = train_batches[step - 1].to(device=device, dtype=torch.long, non_blocking=True)
        labels = build_packed_pretrain_labels(raw_window, eos_id, mask_doc_boundaries=True)
        step_tokens = int(raw_window.numel())

        batch_dict: dict[str, Any] = {
            "input_ids": raw_window,
            "labels": labels,
            "context_ids": None,
            "eos_token_id": eos_id,
            "step": step,
            "unique_tokens_delta": step_tokens,
        }
        if spec.transform_batch is not None:
            tb_out = spec.transform_batch(batch_dict, step, model)
            if isinstance(tb_out, tuple) and len(tb_out) == 2:
                batch_dict, tb_meta = tb_out
                if isinstance(tb_meta, dict):
                    if "unique_tokens_delta" in tb_meta:
                        batch_dict["unique_tokens_delta"] = int(tb_meta["unique_tokens_delta"])
                    elif "unique_source_tokens" in tb_meta:
                        batch_dict["unique_tokens_delta"] = int(tb_meta["unique_source_tokens"])
                    batch_dict["_transform_meta"] = tb_meta
            else:
                batch_dict = tb_out

        inp_ids = batch_dict["input_ids"]
        lbl_ids = batch_dict["labels"]
        ctx_ids = batch_dict.get("context_ids", None)
        unique_delta = int(batch_dict.get("unique_tokens_delta", int(inp_ids.numel())))

        optimizer.zero_grad(set_to_none=True)
        if autocast_dtype is not None and device.type == "cuda":
            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=autocast_dtype)
        else:
            amp_ctx = torch.amp.autocast(device_type=device.type, enabled=False)

        with amp_ctx:
            base_out = model(
                input_ids=inp_ids,
                context_ids=ctx_ids,
                labels=lbl_ids,
                return_logits=need_logits_train,
            )
            if spec.compute_loss is not None:
                loss = spec.compute_loss(model, batch_dict, base_out, step)
            else:
                loss = base_out["loss"]
                if "aux_loss" in base_out:
                    loss = loss + base_out["aux_loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"[{spec.name}] Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        grad_info = _check_and_clip_grads(
            model,
            cfg.training.grad_clip_norm,
            extra_scalars=[base_out["loss"].detach(), loss.detach()],
        )
        gnorm = float(grad_info["total"])
        base_loss_val = float(grad_info["extra_scalars"][0])
        total_loss_val = float(grad_info["extra_scalars"][1])
        gnorms.append(gnorm)

        optimizer.step()
        scheduler.step()

        if spec.after_step is not None:
            spec.after_step(model, batch_dict, base_out, step)

        total_train_tokens += int(inp_ids.numel())
        unique_source_tokens += unique_delta

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_dt = time.perf_counter() - t_step_start
        if step > steady_warmup:
            steady_tokens += int(inp_ids.numel())
            steady_time_s += step_dt

        if step == 1 or step % 50 == 0 or step == steps:
            cur_lr = float(optimizer.param_groups[0]["lr"])
            train_loss_curve.append(
                {
                    "step": step,
                    "base_loss": round(base_loss_val, 5),
                    "total_loss": round(total_loss_val, 5),
                    "gnorm": round(gnorm, 4),
                    "lr": round(cur_lr, 7),
                }
            )
            if verbose and (step == 1 or step % 100 == 0 or step == steps):
                tps = (steady_tokens / steady_time_s) if steady_time_s > 0 else (int(inp_ids.numel()) / max(step_dt, 1e-6))
                print(
                    f"  [Step {step:4d}/{steps}] loss={base_loss_val:.4f} (tot={total_loss_val:.4f}) "
                    f"| gnorm={gnorm:.3f} | lr={cur_lr:.2e} | {tps:,.0f} tok/s",
                    flush=True,
                )

        # Intermediate & final evaluation checkpoints (for exact TVM!)
        if step in eval_steps:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            t_ev = time.perf_counter()
            val_res = evaluate_heldout_val(
                model,
                val_windows,
                batch_size=batch_size,
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            fact_res = evaluate_fact_probe(
                model,
                fact_suite,
                vocab_size=cfg.model.vocab_size,
                packed_total_mb=packed_total_mb,
                eos_id=eos_id,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            ev_dt = time.perf_counter() - t_ev
            eval_time_total_s += ev_dt
            pt = {
                "step": step,
                "total_train_tokens_processed": total_train_tokens,
                "unique_source_tokens_seen": unique_source_tokens,
                **val_res,
                **fact_res,
            }
            eval_trajectory.append(pt)
            if verbose:
                print(
                    f"  >>> [Eval @{step:4d}] val_loss={val_res['val_loss']:.4f} "
                    f"(ppl={val_res['val_ppl']:.2f}) | fact_nll={fact_res['fact_nll']:.4f} "
                    f"top1={fact_res['fact_top1_acc']*100:.1f}% span={fact_res['fact_exact_span_acc']*100:.1f}% | "
                    f"para_nll={fact_res['fact_paraphrase_nll']:.4f} para_acc={fact_res['fact_paraphrase_acc']*100:.1f}% "
                    f"(bridge={fact_res['bridge_paraphrase_acc']*100:.1f}%) | "
                    f"bits/MB={fact_res['knowledge_bits_per_mb']:.1f} "
                    f"(bind={fact_res['entity_binding_bits_per_mb']:.1f}) [{ev_dt:.1f}s]",
                    flush=True,
                )

    total_wall_s = time.perf_counter() - t_run_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    tok_per_s = round(steady_tokens / max(steady_time_s, 1e-6), 1) if steady_tokens > 0 else 0.0

    custom_diag = _sanitize_diagnostics(
        spec.collect_diagnostics(model) if spec.collect_diagnostics is not None else {}
    )
    if patch_meta:
        custom_diag["patch_meta"] = patch_meta

    final_eval = eval_trajectory[-1]

    # Compute empirical TVM vs baseline_40m if baseline summary exists
    tvm_metrics: dict[str, float | None] = {
        "tvm_val_loss_unique": None,
        "tvm_val_loss_total": None,
        "tvm_fact_nll_unique": None,
        "tvm_fact_top1_unique": None,
    }
    baseline_json_path = output_dir / "baseline_40m.json"
    if spec.name == "baseline_40m":
        tvm_metrics = {
            "tvm_val_loss_unique": 1.0,
            "tvm_val_loss_total": 1.0,
            "tvm_fact_nll_unique": 1.0,
            "tvm_fact_top1_unique": 1.0,
        }
    elif baseline_json_path.is_file():
        try:
            base_doc = json.loads(baseline_json_path.read_text(encoding="utf-8"))
            base_traj = base_doc.get("eval_trajectory", [])
            if base_traj:
                tvm_metrics["tvm_val_loss_unique"] = compute_empirical_tvm(
                    eval_trajectory,
                    base_traj,
                    metric_key="val_loss",
                    lower_is_better=True,
                    token_key="unique_source_tokens_seen",
                )
                tvm_metrics["tvm_val_loss_total"] = compute_empirical_tvm(
                    eval_trajectory,
                    base_traj,
                    metric_key="val_loss",
                    lower_is_better=True,
                    token_key="total_train_tokens_processed",
                )
                tvm_metrics["tvm_fact_nll_unique"] = compute_empirical_tvm(
                    eval_trajectory,
                    base_traj,
                    metric_key="fact_nll",
                    lower_is_better=True,
                    token_key="unique_source_tokens_seen",
                )
                tvm_metrics["tvm_fact_top1_unique"] = compute_empirical_tvm(
                    eval_trajectory,
                    base_traj,
                    metric_key="fact_top1_acc",
                    lower_is_better=False,
                    token_key="unique_source_tokens_seen",
                )
        except Exception:
            pass

    summary: dict[str, Any] = {
        "exp_name": spec.name,
        "track": spec.track,
        "description": spec.description,
        "config_path": DEFAULT_CONFIG_PATH,
        "steps": steps,
        "seed": cfg.seed,
        "lr": cfg.training.learning_rate,
        "min_lr": cfg.training.min_learning_rate,
        "warmup_steps": cfg.training.warmup_steps,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        # Primary evaluation metrics
        "val_loss": final_eval["val_loss"],
        "val_ppl": final_eval["val_ppl"],
        "fact_nll": final_eval["fact_nll"],
        "fact_ppl": final_eval["fact_ppl"],
        "fact_top1_acc": final_eval["fact_top1_acc"],
        "fact_exact_span_acc": final_eval["fact_exact_span_acc"],
        "fact_paraphrase_nll": final_eval["fact_paraphrase_nll"],
        "fact_paraphrase_ppl": final_eval["fact_paraphrase_ppl"],
        "fact_paraphrase_acc": final_eval["fact_paraphrase_acc"],
        "fact_paraphrase_exact_span_acc": final_eval["fact_paraphrase_exact_span_acc"],
        "fact_counterfactual_nll": final_eval["fact_counterfactual_nll"],
        "fact_binding_gain_nats": final_eval["fact_binding_gain_nats"],
        "fact_paraphrase_binding_gain_nats": final_eval["fact_paraphrase_binding_gain_nats"],
        "bridge_paraphrase_acc": final_eval["bridge_paraphrase_acc"],
        "num_fact_target_tokens": final_eval["num_fact_target_tokens"],
        # True iso-byte packed footprint & knowledge density
        "packed_total_mb": packed_stats["packed_total_mb"],
        "packed_engram_mb": packed_stats["packed_engram_mb"],
        "packed_engram_table_mb": packed_stats["packed_engram_table_mb"],
        "packed_linear_mb": packed_stats["packed_linear_mb"],
        "packed_embed_mb": packed_stats["packed_embed_mb"],
        "packed_other_mb": packed_stats["packed_other_mb"],
        "packed_body_mb": packed_stats["packed_body_mb"],
        "training_only_mb": packed_stats["training_only_mb"],
        "total_inference_params": int(packed_stats["total_inference_params"]),
        "knowledge_bits_per_mb": final_eval["knowledge_bits_per_mb"],
        "entity_binding_bits_per_mb": final_eval["entity_binding_bits_per_mb"],
        # Token accounting & Token-Value Multiplier (TVM)
        "total_train_tokens_processed": total_train_tokens,
        "unique_source_tokens_seen": unique_source_tokens,
        "tvm": tvm_metrics,
        # Systems & stability
        "tok_per_s": tok_per_s,
        "peak_vram_mb": peak_vram_mb,
        "gnorm_mean": round(sum(gnorms) / float(max(1, len(gnorms))), 5),
        "gnorm_max": round(max(gnorms) if gnorms else 0.0, 5),
        "wall_time_s": round(total_wall_s, 2),
        "eval_time_s": round(eval_time_total_s, 2),
        # Provenance fingerprints (proving bit-identical data across all runs)
        "data_provenance": data_meta,
        "eval_trajectory": eval_trajectory,
        "train_loss_curve": train_loss_curve,
        "diagnostics": custom_diag,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{spec.name}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Optional temporary gitignored .cache/ weight snapshot for post-training inference benchmarks
    if save_cache_ckpt is not None:
        resolved_ckpt = save_cache_ckpt.resolve()
        cache_root = (PROJECT_ROOT / ".cache").resolve()
        try:
            resolved_ckpt.relative_to(cache_root)
        except ValueError as exc:
            raise ValueError(
                "HARD RULE (AGENTS.md): --save-cache-ckpt must live strictly inside .cache/."
            ) from exc
        resolved_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "exp_name": spec.name,
                "steps": steps,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "summary": {
                    "val_loss": summary["val_loss"],
                    "val_ppl": summary["val_ppl"],
                    "fact_nll": summary["fact_nll"],
                    "fact_top1_acc": summary["fact_top1_acc"],
                    "packed_total_mb": summary["packed_total_mb"],
                },
            },
            resolved_ckpt,
        )

    # Clean up VRAM immediately before any subsequent sequential run
    del model, optimizer, scheduler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if verbose:
        rel_out = out_file.as_posix()
        try:
            rel_out = out_file.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            pass
        print(
            f"[{spec.name}] Saved -> {rel_out} | val_loss={summary['val_loss']:.4f} "
            f"| fact_top1={summary['fact_top1_acc']*100:.1f}% | para_acc={summary['fact_paraphrase_acc']*100:.1f}% "
            f"| bits/MB={summary['knowledge_bits_per_mb']:.1f} | tok/s={summary['tok_per_s']:,.0f} "
            f"| peak_vram={summary['peak_vram_mb']:.0f} MiB | wall={summary['wall_time_s']:.1f}s"
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run isolated Knowledge-Density Research Lab benchmarks sequentially on RTX 3060."
    )
    parser.add_argument(
        "--exp",
        type=str,
        nargs="*",
        default=["baseline_40m"],
        help="One or more experiment names to run strictly sequentially.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all discovered experiments and exit.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="Base YAML config (default: configs/p2b_40m_bf16_sr_8bit_opt_msr.yaml).",
    )
    parser.add_argument("--steps", type=int, default=1000, help="Training steps (1000=R1, 2500=R2).")
    parser.add_argument("--eval-every", type=int, default=250, help="Intermediate eval interval.")
    parser.add_argument("--lr", type=float, default=8e-4, help="Peak learning rate.")
    parser.add_argument("--min-lr", type=float, default=3e-5, help="Cosine final minimum LR.")
    parser.add_argument("--warmup", type=int, default=100, help="Linear warmup steps.")
    parser.add_argument(
        "--fact-fraction",
        type=float,
        default=0.10,
        help="Fraction of training windows devoted to synthetic entity biographies.",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=204800,
        help="Held-out FineWeb-Edu validation token count (default: 204,800).",
    )
    parser.add_argument(
        "--max-cache-steps",
        type=int,
        default=2500,
        help="FineWeb-Edu steps cached in RAM/disk snapshot so R1 (1000) & R2 (2500) share exact prefix.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for compact repo-relative JSON summaries.",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=DEFAULT_CACHE_PATH,
        help="Bounded gitignored token-cache file (~21 MB) ensuring bit-identical batches across runs.",
    )
    parser.add_argument(
        "--save-cache-ckpt",
        type=str,
        default=None,
        help="Optional temporary .cache/*.pt snapshot for post-training inference benchmarks (single exp only).",
    )
    args = parser.parse_args()

    registry = discover_experiments()
    if args.list:
        print(f"Discovered {len(registry)} experiments:")
        for name in sorted(registry):
            sp = registry[name]
            print(f"  - {sp.name:28s} [{sp.track:10s}] {sp.description}")
        return 0

    for exp_name in args.exp:
        if exp_name not in registry:
            available = ", ".join(sorted(registry))
            raise KeyError(f"Unknown experiment '{exp_name}'. Available: {available}")

    cfg = load_train_config(PROJECT_ROOT / args.config)
    cfg = replace(
        cfg,
        training=replace(
            cfg.training,
            learning_rate=float(args.lr),
            min_learning_rate=float(args.min_lr),
            warmup_steps=int(args.warmup),
            max_steps=int(args.steps),
        ),
    )

    tokenizer = load_qwen_tokenizer(cfg.data.tokenizer_name, expected_min_vocab=cfg.model.vocab_size)
    eos_id = int(tokenizer.eos_token_id)

    fact_suite = build_fact_probe_suite(tokenizer, num_probe=512, num_bridge=128, seed=20260401)
    cache_file = PROJECT_ROOT / args.cache_path if args.cache_path else None
    stream_data = load_or_build_stream_cache(
        cfg,
        tokenizer,
        val_tokens=int(args.val_tokens),
        max_train_steps=max(int(args.max_cache_steps), int(args.steps)),
        cache_path=cache_file,
        verbose=True,
    )

    train_batches, batch_meta = assemble_interleaved_train_batches(
        stream_data["train_fw_windows"],
        fact_suite,
        num_steps=int(args.steps),
        batch_size=cfg.training.batch_size,
        fact_fraction=float(args.fact_fraction),
        seed=cfg.seed,
    )
    data_meta = {
        "dataset_name": cfg.data.dataset_name,
        "dataset_config": cfg.data.dataset_config,
        "val_tokens": int(stream_data["val_windows"].numel()),
        "val_sha256": stream_data["val_sha256"],
        "val_docs_consumed": int(stream_data["val_docs_consumed"]),
        "overlap_docs_skipped": int(stream_data["overlap_docs_skipped"]),
        "synthetic_entity_hits_in_fineweb": int(stream_data["synthetic_entity_hits_in_fineweb"]),
        "fact_suite_sha256": fact_suite.suite_sha256,
        "num_probe_facts": fact_suite.num_probe,
        "num_bridge_facts": fact_suite.num_bridge,
        **batch_meta,
    }
    print(
        f"[Suite] Probe={fact_suite.num_probe} entities (Bridge={fact_suite.num_bridge}), "
        f"literal_target_toks={fact_suite.num_literal_target_tokens}, "
        f"fact_windows={batch_meta['fact_windows']}/{batch_meta['total_windows']} "
        f"({batch_meta['fact_fraction']*100:.1f}%, ~{batch_meta['approx_passes_per_fact']:.1f} passes/fact), "
        f"train_sha={batch_meta['train_batches_sha256']}"
    )

    output_dir = PROJECT_ROOT / args.output_dir
    save_ckpt_path = (PROJECT_ROOT / args.save_cache_ckpt) if args.save_cache_ckpt else None
    if save_ckpt_path is not None and len(args.exp) != 1:
        raise ValueError("--save-cache-ckpt requires running exactly one --exp at a time.")
    for exp_name in args.exp:
        run_single_experiment(
            registry[exp_name],
            cfg,
            train_batches=train_batches,
            val_windows=stream_data["val_windows"],
            fact_suite=fact_suite,
            data_meta=data_meta,
            eos_id=eos_id,
            steps=int(args.steps),
            eval_every=int(args.eval_every),
            output_dir=output_dir,
            save_cache_ckpt=save_ckpt_path,
            verbose=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
