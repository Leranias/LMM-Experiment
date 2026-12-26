"""Spur E (Track `tok_multiview`): Multi-View / Bidirectional / Causal-FIM Token-Value Multipliers.

Standard left-to-right (L2R) Causal LM extracts only 1 unidirectional conditional factorization
per token, causing the Reversal Curse and starving paraphrase / entity-attribute binding.

This module implements TWO strictly isolated, 0-extra-inference-byte, 1.0x-FLOP training-only
input-view transformations compatible with `scripts/run_knowledge_lab.py`'s `ExperimentSpec`:

1. `e1_fim_multiview` (Document-Aware 50/50 PSM + SPM Causal FIM):
   - Deterministically transforms `fim_rate = 0.35` of training windows on-the-fly while preserving
     exact `(B, T)` tensor shapes, exact token budget, and `100%` standard L2R evaluation.
   - EOS-segment aware: partitions packed windows by `eos_token_id` so every `[PRE][SUF][MID]`
     reordering stays strictly within a single coherent document or synthetic fact (zero
     cross-document contamination).
   - 50% PSM (`[PRE] prefix [SUF] suffix [MID] middle`) teaches bidirectional middle infilling;
     50% SPM (`[PRE] [SUF] suffix [MID] prefix+middle`) conditions 100% of the opening span on
     the closing suffix (directly curing the Reversal Curse) with only a single cut.
   - Contiguous-span reordering preserves >96% of natural 2/3-grams for `EngramTable` while
     training Engram's sigmoid context gate under bidirectional context.
   - Masks `labels = -100` ONLY on sentinel and random-jump landing tokens (`FIM_PRE`, `FIM_SUF`,
     `suffix[0]`, `FIM_MID`), preventing any probability leakage into sentinel IDs at L2R eval
     while keeping `middle[0:]` / `prefix[0:]` 100% supervised.

2. `e1b_span_denoise_aux` (Unsupervised IDF-Guided Multi-Span Causal Cloze Denoising):
   - Strictly isolated alternative to macro 1-cut FIM. On `denoise_rate = 0.35` of training
     windows, scores tokens using purely unsupervised in-batch inverse frequency (IDF) + BPE
     token-ID rarity rank (zero corpus or probe heuristics), grows `K = 2..3` non-overlapping
     contiguous rare/entity spans (`2..6` tokens, keeping entity-internal N-grams intact),
     replaces them with ordered sentinels `<S_0>..<S_{K-1}>`, and appends the causal cloze
     reconstruction tail `[<SEP> <S_0> span_0 <S_1> span_1 ...]` at the end of the segment.
   - Forces simultaneous multi-entity bidirectional binding (entity <-> city <-> artifact) within
     a single causal pass at 1.0x FLOPs and 0 extra inference bytes.

Stateless pure functional transforms (`apply_fim_batch`, `apply_span_denoise_batch`) are also
exported for clean Round-2 composition (e.g., Active-Recall Spaced Multi-View Replay).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any

import torch
import torch.nn as nn

from src.data.streaming import build_packed_pretrain_labels
from src.model.bitlinear import BitLinear
from src.model.engram import EngramTable
from src.model.sub1bit import LowRankBitLinear

try:
    from src.experiments import ExperimentSpec as _HarnessExperimentSpec
except ImportError:
    _HarnessExperimentSpec = None

# Qwen2.5 native vocabulary size & built-in FIM sentinel IDs
_QWEN25_MIN_VOCAB = 151_665
_QWEN25_FIM_PREFIX = 151_659  # <|fim_prefix|>
_QWEN25_FIM_MIDDLE = 151_660  # <|fim_middle|>
_QWEN25_FIM_SUFFIX = 151_661  # <|fim_suffix|>
_QWEN25_FIM_PAD = 151_662  # <|fim_pad|>
_QWEN25_REPO_NAME = 151_663  # <|repo_name|>
_QWEN25_RESERVED_START = 151_665  # Unused reserved rows inside Qwen2.5 151,936 vocab
_QWEN25_DEFAULT_EOS = 151_643  # <|endoftext|>

IGNORE_INDEX = -100
DEFAULT_SEED = 20260401
MAX_CLOZE_SPANS = 4


@dataclass
class _LocalExperimentSpec:
    """Fallback ExperimentSpec dataclass matching `src.experiments.ExperimentSpec` field-for-field."""

    name: str
    track: str
    description: str
    patch_model: Callable[[nn.Module, Any], dict[str, Any] | None] | None = None
    build_optimizer: Callable[[nn.Module, Any], torch.optim.Optimizer] | None = None
    compute_loss: Callable[
        [nn.Module, dict[str, torch.Tensor], dict[str, torch.Tensor], int],
        torch.Tensor,
    ] | None = None
    collect_diagnostics: Callable[[nn.Module], dict[str, float]] | None = None
    transform_batch: Callable[[dict[str, Any], int, nn.Module], dict[str, Any]] | None = None
    after_step: Callable[[nn.Module, dict[str, Any], dict[str, torch.Tensor], int], None] | None = None
    needs_logits: bool | None = None


def _make_spec(**kwargs: Any) -> Any:
    cls = _HarnessExperimentSpec if _HarnessExperimentSpec is not None else _LocalExperimentSpec
    return cls(**kwargs)


@dataclass(frozen=True)
class SentinelIds:
    """Valid, distinct sentinel token IDs strictly in `[0, vocab_size - 1]` and != `eos_token_id`."""

    fim_prefix: int
    fim_middle: int
    fim_suffix: int
    cloze_sep: int
    cloze_spans: tuple[int, ...]

    @property
    def all_ids(self) -> frozenset[int]:
        return frozenset(
            (self.fim_prefix, self.fim_middle, self.fim_suffix, self.cloze_sep, *self.cloze_spans)
        )


def resolve_sentinel_ids(
    vocab_size: int,
    eos_token_id: int | None = None,
    num_cloze_spans: int = MAX_CLOZE_SPANS,
) -> SentinelIds:
    """Resolve valid sentinel token IDs for Qwen2.5 or arbitrary smaller test vocabularies."""
    if vocab_size < 16:
        raise ValueError(f"vocab_size must be >= 16 to allocate sentinel tokens, got {vocab_size}.")
    if num_cloze_spans < 1 or num_cloze_spans > 8:
        raise ValueError(f"num_cloze_spans must be in [1, 8], got {num_cloze_spans}.")

    eos_i = int(eos_token_id) if eos_token_id is not None else -1

    if vocab_size >= _QWEN25_MIN_VOCAB and eos_i not in (
        _QWEN25_FIM_PREFIX,
        _QWEN25_FIM_MIDDLE,
        _QWEN25_FIM_SUFFIX,
        _QWEN25_FIM_PAD,
    ):
        fim_pre = _QWEN25_FIM_PREFIX
        fim_mid = _QWEN25_FIM_MIDDLE
        fim_suf = _QWEN25_FIM_SUFFIX
        cloze_sep = _QWEN25_FIM_PAD
        if vocab_size >= _QWEN25_RESERVED_START + num_cloze_spans:
            span_ids: list[int] = []
            cand = _QWEN25_RESERVED_START
            while len(span_ids) < num_cloze_spans and cand < vocab_size:
                if cand != eos_i:
                    span_ids.append(cand)
                cand += 1
            if len(span_ids) == num_cloze_spans:
                return SentinelIds(
                    fim_prefix=fim_pre,
                    fim_middle=fim_mid,
                    fim_suffix=fim_suf,
                    cloze_sep=cloze_sep,
                    cloze_spans=tuple(span_ids),
                )
        # Compact Qwen2.5 vocab (exact 151,665): reuse unused non-prose sentinels
        pool = [_QWEN25_FIM_PREFIX, _QWEN25_FIM_MIDDLE, _QWEN25_FIM_SUFFIX, _QWEN25_REPO_NAME]
        span_ids = [t for t in pool if t != eos_i][:num_cloze_spans]
        return SentinelIds(
            fim_prefix=fim_pre,
            fim_middle=fim_mid,
            fim_suffix=fim_suf,
            cloze_sep=cloze_sep,
            cloze_spans=tuple(span_ids),
        )

    # Generic fallback for small-vocab CPU tests: allocate strictly from top of vocab downward
    needed = 4 + num_cloze_spans
    allocated: list[int] = []
    cand = vocab_size - 1
    while len(allocated) < needed and cand >= 0:
        if cand != eos_i:
            allocated.append(cand)
        cand -= 1
    if len(allocated) < needed:
        raise ValueError(
            f"Unable to allocate {needed} distinct sentinel IDs inside vocab_size={vocab_size}."
        )
    # Deterministic ascending assignment at top of vocabulary
    allocated.reverse()
    return SentinelIds(
        fim_prefix=allocated[0],
        fim_middle=allocated[1],
        fim_suffix=allocated[2],
        cloze_sep=allocated[3],
        cloze_spans=tuple(allocated[4 : 4 + num_cloze_spans]),
    )


def _row_rng(seed: int, step: int, row_idx: int, salt: str) -> random.Random:
    """Create a strictly deterministic, stateless per-(seed, step, row) RNG."""
    digest = hashlib.blake2b(
        f"{seed}:{salt}:{step}:{row_idx}".encode("ascii"),
        digest_size=8,
    ).digest()
    return random.Random(int.from_bytes(digest, "little"))


@dataclass
class _Segment:
    tokens: list[int]
    labels: list[int]
    has_eos: bool
    eos_label: int


def _split_eos_segments(
    tokens: list[int],
    labels: list[int],
    eos_token_id: int | None,
) -> list[_Segment]:
    """Partition a packed token sequence into coherent EOS-delimited document segments."""
    n = len(tokens)
    if eos_token_id is None:
        return [_Segment(tokens=list(tokens), labels=list(labels), has_eos=False, eos_label=IGNORE_INDEX)]

    eos_i = int(eos_token_id)
    segments: list[_Segment] = []
    start = 0
    for idx, tok in enumerate(tokens):
        if tok == eos_i:
            segments.append(
                _Segment(
                    tokens=tokens[start:idx],
                    labels=labels[start:idx],
                    has_eos=True,
                    eos_label=labels[idx],
                )
            )
            start = idx + 1
    if start < n or not segments:
        segments.append(
            _Segment(
                tokens=tokens[start:n],
                labels=labels[start:n],
                has_eos=False,
                eos_label=IGNORE_INDEX,
            )
        )
    return segments


def _count_preserved_trigrams(
    orig_tokens: list[int],
    new_tokens: list[int],
    *,
    eos_token_id: int | None,
    sentinel_set: frozenset[int],
) -> tuple[int, int]:
    """Return `(preserved, total)` intra-document 3-grams preserved after view transformation."""
    eos_i = int(eos_token_id) if eos_token_id is not None else -1

    def _extract(seq: list[int]) -> Counter[tuple[int, int, int]]:
        c: Counter[tuple[int, int, int]] = Counter()
        for i in range(len(seq) - 2):
            a, b, d = seq[i], seq[i + 1], seq[i + 2]
            if a == eos_i or b == eos_i or d == eos_i:
                continue
            if a in sentinel_set or b in sentinel_set or d in sentinel_set:
                continue
            c[(a, b, d)] += 1
        return c

    orig_c = _extract(orig_tokens)
    total = sum(orig_c.values())
    if total == 0:
        return 0, 0
    new_c = _extract(new_tokens)
    preserved = sum(min(cnt, new_c[gram]) for gram, cnt in orig_c.items())
    return preserved, total


def _infer_vocab_size(model: nn.Module | None, input_ids: torch.Tensor) -> int:
    if model is not None:
        cfg = getattr(model, "cfg", None)
        if cfg is not None and hasattr(cfg, "vocab_size"):
            return int(cfg.vocab_size)
        emb = getattr(model, "embed_tokens", None)
        if emb is not None and hasattr(emb, "num_embeddings"):
            return int(emb.num_embeddings)
    max_tok = int(input_ids.max().item()) if input_ids.numel() > 0 else 0
    return max(max_tok + 16, _QWEN25_MIN_VOCAB if max_tok >= 100_000 else max_tok + 16)


def _infer_eos_id(
    batch: dict[str, Any],
    model: nn.Module | None,
    vocab_size: int,
) -> int | None:
    if "eos_token_id" in batch and batch["eos_token_id"] is not None:
        return int(batch["eos_token_id"])
    if model is not None:
        cfg = getattr(model, "cfg", None)
        if cfg is not None and getattr(cfg, "eos_token_id", None) is not None:
            return int(cfg.eos_token_id)
    if vocab_size >= _QWEN25_MIN_VOCAB:
        return _QWEN25_DEFAULT_EOS
    return None


def _ensure_labels(
    input_ids: torch.Tensor,
    labels: torch.Tensor | None,
    eos_token_id: int | None,
) -> torch.Tensor:
    if labels is not None:
        return labels
    if eos_token_id is not None:
        return build_packed_pretrain_labels(
            input_ids, eos_token_id=eos_token_id, mask_doc_boundaries=True
        )
    return input_ids.clone()


# =============================================================================
# 1. Pure Stateless Transform: Document-Aware 50/50 PSM + SPM Causal FIM
# =============================================================================


def _transform_segment_fim(
    seg: _Segment,
    sentinels: SentinelIds,
    rng: random.Random,
    *,
    spm_prob: float,
    min_span_frac: float,
    max_span_frac: float,
) -> tuple[list[int], list[int], str, int]:
    """Apply PSM or SPM FIM to a single coherent segment (`len(seg.tokens) >= 16`).

    Returns `(new_tokens, new_labels, mode_str, bidirectional_target_count)`.
    Output length is ALWAYS `len(seg.tokens) + 3` (the 3 FIM sentinels).
    """
    toks = seg.tokens
    lbls = seg.labels
    m = len(toks)
    use_spm = rng.random() < spm_prob

    if use_spm:
        # SPM: [FIM_PRE, FIM_SUF] + suffix + [FIM_MID] + first_part
        lo = max(4, int(math.floor(m * 0.30)))
        hi = min(m - 4, int(math.ceil(m * 0.72)))
        if hi < lo:
            lo = max(2, m // 3)
            hi = max(lo, m - max(2, m // 3))
        split = rng.randint(lo, hi)

        first_t = toks[:split]
        first_l = lbls[:split]
        suf_t = toks[split:]
        suf_l = lbls[split:]

        # Mask sentinel & jump-landing labels; supervise all of first_part conditioned on suffix!
        # Note: if first_l[0] was masked due to preceding EOS in L2R, in SPM first_t[0] is now
        # predicted strictly from `suffix` of the SAME document -> safe, zero cross-doc leak!
        out_t = [sentinels.fim_prefix, sentinels.fim_suffix] + suf_t + [sentinels.fim_middle] + first_t
        suf_out_l = [IGNORE_INDEX] + suf_l[1:]
        first_out_l = [first_t[0]] + first_l[1:]
        out_l = [IGNORE_INDEX, IGNORE_INDEX] + suf_out_l + [IGNORE_INDEX] + first_out_l
        bidir_targets = sum(1 for v in first_out_l if v != IGNORE_INDEX)
        return out_t, out_l, "spm", bidir_targets

    # PSM: [FIM_PRE] + prefix + [FIM_SUF] + suffix + [FIM_MID] + middle
    min_mid = max(3, int(math.floor(m * min_span_frac)))
    max_mid = max(min_mid, min(m - 6, int(math.ceil(m * max_span_frac))))
    mid_len = rng.randint(min_mid, max_mid)
    max_s1 = max(3, m - mid_len - 3)
    s1 = rng.randint(3, max_s1)
    s2 = s1 + mid_len

    pre_t, pre_l = toks[:s1], lbls[:s1]
    mid_t, mid_l = toks[s1:s2], lbls[s1:s2]
    suf_t, suf_l = toks[s2:], lbls[s2:]

    out_t = (
        [sentinels.fim_prefix]
        + pre_t
        + [sentinels.fim_suffix]
        + suf_t
        + [sentinels.fim_middle]
        + mid_t
    )
    pre_out_l = [IGNORE_INDEX] + pre_l[1:]
    suf_out_l = [IGNORE_INDEX] + suf_l[1:]
    # mid_t[0:] is predicted from BOTH prefix and suffix -> 100% supervised (incl. mid_t[0])
    mid_out_l = [mid_t[0]] + mid_l[1:]
    out_l = (
        [IGNORE_INDEX]
        + pre_out_l
        + [IGNORE_INDEX]
        + suf_out_l
        + [IGNORE_INDEX]
        + mid_out_l
    )
    bidir_targets = sum(1 for v in mid_out_l if v != IGNORE_INDEX)
    return out_t, out_l, "psm", bidir_targets


def apply_fim_batch(
    input_ids: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    vocab_size: int,
    eos_token_id: int | None,
    step: int,
    fim_rate: float = 0.35,
    spm_prob: float = 0.50,
    min_segment_len: int = 16,
    min_span_frac: float = 0.18,
    max_span_frac: float = 0.42,
    max_fim_segments_per_window: int = 3,
    seed: int = DEFAULT_SEED,
    force_transform_all: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Stateless Document-Aware 50/50 PSM+SPM Causal FIM batch transform.

    Guarantees:
    - Exact `(B, T)` shape and dtype/device preservation.
    - All token IDs strictly in `[0, vocab_size - 1]`.
    - Zero label leakage (every content token appears at most once; sentinel & jump-landing
      labels masked to `-100`).
    - Strictly `<=` baseline supervised token count per transformed row.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}.")
    bsz, seq_len = input_ids.shape
    base_labels = _ensure_labels(input_ids, labels, eos_token_id)

    sentinels = resolve_sentinel_ids(vocab_size, eos_token_id=eos_token_id)
    selected_rows: list[bool] = []
    for b in range(bsz):
        if force_transform_all:
            selected_rows.append(True)
        else:
            rng_sel = _row_rng(seed, step, b, "fim_sel")
            selected_rows.append(rng_sel.random() < fim_rate)

    if not any(selected_rows) or seq_len < (min_segment_len + 3):
        orig_sup = int((base_labels[:, 1:] != IGNORE_INDEX).sum().item()) if seq_len > 1 else 0
        return (
            input_ids.clone(),
            base_labels.clone(),
            {
                "windows_total": float(bsz),
                "windows_transformed": 0.0,
                "psm_count": 0.0,
                "spm_count": 0.0,
                "segments_transformed": 0.0,
                "bidir_targets": 0.0,
                "supervised_after": float(orig_sup),
                "supervised_before": float(orig_sup),
                "trigrams_preserved": 0.0,
                "trigrams_total": 0.0,
            },
        )

    ids_cpu = input_ids.detach().cpu().tolist()
    lbl_cpu = base_labels.detach().cpu().tolist()
    out_ids: list[list[int]] = []
    out_lbls: list[list[int]] = []

    windows_transformed = 0
    psm_count = 0
    spm_count = 0
    segments_transformed = 0
    bidir_targets_total = 0
    trigrams_preserved = 0
    trigrams_total = 0

    # Cap total sentinel tokens to <= max(3, seq_len // 16) so >=94% of window stays real content
    max_k_budget = min(max_fim_segments_per_window, max(1, (seq_len // 16) // 3))
    sentinel_set = sentinels.all_ids

    for b in range(bsz):
        row_t = ids_cpu[b]
        row_l = lbl_cpu[b]
        if not selected_rows[b]:
            out_ids.append(row_t)
            out_lbls.append(row_l)
            continue

        rng = _row_rng(seed, step, b, "fim_body")
        chosen_k = 0
        chosen_segments: list[_Segment] = []
        chosen_eligible: list[int] = []

        # Pre-trim `3 * k` tokens from the trailing window tail so complete inner segments lose 0 tokens
        for k in range(max_k_budget, 0, -1):
            trim_len = seq_len - 3 * k
            if trim_len < min_segment_len:
                continue
            segs = _split_eos_segments(row_t[:trim_len], row_l[:trim_len], eos_token_id)
            eligible = [
                idx
                for idx, seg in enumerate(segs)
                if len(seg.tokens) >= min_segment_len
                and sum(1 for v in seg.labels if v != IGNORE_INDEX) >= max(4, min_segment_len // 2)
            ]
            if len(eligible) >= k:
                chosen_k = k
                chosen_segments = segs
                chosen_eligible = eligible
                break

        if chosen_k == 0:
            out_ids.append(row_t)
            out_lbls.append(row_l)
            continue

        target_seg_indices = set(rng.sample(chosen_eligible, chosen_k))
        new_row_t: list[int] = []
        new_row_l: list[int] = []

        for idx, seg in enumerate(chosen_segments):
            if idx in target_seg_indices:
                ft, fl, mode_str, bidir_cnt = _transform_segment_fim(
                    seg,
                    sentinels,
                    rng,
                    spm_prob=spm_prob,
                    min_span_frac=min_span_frac,
                    max_span_frac=max_span_frac,
                )
                new_row_t.extend(ft)
                new_row_l.extend(fl)
                segments_transformed += 1
                bidir_targets_total += bidir_cnt
                if mode_str == "spm":
                    spm_count += 1
                else:
                    psm_count += 1
            else:
                new_row_t.extend(seg.tokens)
                new_row_l.extend(seg.labels)

            if seg.has_eos:
                assert eos_token_id is not None
                new_row_t.append(int(eos_token_id))
                new_row_l.append(seg.eos_label)

        # Hard length invariant check
        assert len(new_row_t) == seq_len and len(new_row_l) == seq_len, (
            f"FIM length invariant violated: expected {seq_len}, got {len(new_row_t)}/{len(new_row_l)}"
        )

        # Ensure strict cross-doc boundary masking right after every EOS token
        if eos_token_id is not None:
            eos_i = int(eos_token_id)
            for pos in range(1, seq_len):
                if new_row_t[pos - 1] == eos_i:
                    new_row_l[pos] = IGNORE_INDEX

        pres, tot = _count_preserved_trigrams(
            row_t, new_row_t, eos_token_id=eos_token_id, sentinel_set=sentinel_set
        )
        trigrams_preserved += pres
        trigrams_total += tot
        windows_transformed += 1
        out_ids.append(new_row_t)
        out_lbls.append(new_row_l)

    new_ids_t = torch.tensor(out_ids, dtype=input_ids.dtype, device=input_ids.device)
    new_lbls_t = torch.tensor(out_lbls, dtype=base_labels.dtype, device=base_labels.device)
    sup_before = int((base_labels[:, 1:] != IGNORE_INDEX).sum().item()) if seq_len > 1 else 0
    sup_after = int((new_lbls_t[:, 1:] != IGNORE_INDEX).sum().item()) if seq_len > 1 else 0

    stats = {
        "windows_total": float(bsz),
        "windows_transformed": float(windows_transformed),
        "psm_count": float(psm_count),
        "spm_count": float(spm_count),
        "segments_transformed": float(segments_transformed),
        "bidir_targets": float(bidir_targets_total),
        "supervised_after": float(sup_after),
        "supervised_before": float(sup_before),
        "trigrams_preserved": float(trigrams_preserved),
        "trigrams_total": float(trigrams_total),
    }
    return new_ids_t, new_lbls_t, stats


# =============================================================================
# 2. Pure Stateless Transform: Unsupervised IDF-Guided Multi-Span Causal Cloze
# =============================================================================


def _compute_token_salience(
    tok: int,
    batch_counts: Counter[int],
    v_ref: float,
    eos_i: int,
    sentinel_set: frozenset[int],
) -> float:
    """Unsupervised salience: in-batch IDF + BPE token-ID rarity proxy (0 corpus heuristics)."""
    if tok == eos_i or tok in sentinel_set:
        return 0.0
    cnt = max(1, batch_counts.get(tok, 1))
    idf_term = 1.0 / math.sqrt(float(cnt))
    rank_term = 0.5 * (min(float(tok), v_ref) / max(1.0, v_ref))
    return idf_term + rank_term


def _select_idf_spans(
    seg_tokens: list[int],
    salience: list[float],
    num_spans: int,
    rng: random.Random,
) -> list[tuple[int, int]]:
    """Select `num_spans` non-overlapping high-salience contiguous spans (preserving entities).

    Each span is grown symmetrically from a jittered peak-salience anchor so multi-token entities
    stay intact inside a single contiguous span, with >= 2 unmasked context tokens between spans.
    """
    m = len(seg_tokens)
    min_span_len = 2
    max_span_len = 5 if m >= 56 else (4 if m >= 36 else 3)
    hard_cap_len = 7 if m >= 56 else 5
    target_total_masked = max(num_spans * min_span_len, min(int(m * 0.32), num_spans * max_span_len))
    per_span_target = max(min_span_len, min(max_span_len, target_total_masked // max(1, num_spans)))
    seg_mean_sal = sum(salience) / max(1, m)
    entity_absorb_thresh = 1.15 * seg_mean_sal

    # Keep >= 2 tokens at segment start unmasked so local prefix context exists
    occupied = [False] * m
    occupied[0] = True
    if m > 1:
        occupied[1] = True

    spans: list[tuple[int, int]] = []
    min_gap = 2

    for _ in range(num_spans):
        best_score = -1.0
        best_anchor = -1
        for pos in range(2, m - 1):
            if occupied[pos]:
                continue
            # Multiplicative jitter ensures repeated exposures of the same document/fact mask
            # DIFFERENT high-IDF entity subsets while still strongly outscoring stopwords.
            jittered = salience[pos] * rng.uniform(0.65, 1.35)
            if jittered > best_score:
                best_score = jittered
                best_anchor = pos

        if best_anchor < 0:
            break

        # Grow contiguous span from anchor toward higher-salience neighbors (keeps multi-token
        # entities intact rather than splitting mid-name!)
        left = best_anchor
        right = best_anchor + 1  # exclusive
        desired_len = rng.randint(min_span_len, max(min_span_len, per_span_target))

        while (right - left) < desired_len:
            can_left = (left - 1 >= 2) and (not occupied[left - 1])
            can_right = (right < m - 1) and (not occupied[right])
            if not can_left and not can_right:
                break
            if can_left and can_right:
                if salience[left - 1] >= salience[right]:
                    left -= 1
                else:
                    right += 1
            elif can_left:
                left -= 1
            else:
                right += 1

        # Salience-cliff snapping: absorb adjacent high-IDF subword tokens (e.g. remaining pieces
        # of a multi-token entity name) while stopping cleanly at low-salience function words.
        while (right - left) < hard_cap_len:
            can_left = (
                (left - 1 >= 2)
                and (not occupied[left - 1])
                and (salience[left - 1] >= entity_absorb_thresh)
            )
            can_right = (
                (right < m - 1)
                and (not occupied[right])
                and (salience[right] >= entity_absorb_thresh)
            )
            if not can_left and not can_right:
                break
            if can_left and can_right:
                if salience[left - 1] >= salience[right]:
                    left -= 1
                else:
                    right += 1
            elif can_left:
                left -= 1
            else:
                right += 1

        if (right - left) < min_span_len:
            # Mark anchor unusable and stop growing if segment is too cramped
            occupied[best_anchor] = True
            continue

        spans.append((left, right))
        # Mark span + min_gap buffer on both sides as occupied
        buf_lo = max(0, left - min_gap)
        buf_hi = min(m, right + min_gap)
        for p in range(buf_lo, buf_hi):
            occupied[p] = True

    spans.sort(key=lambda ab: ab[0])
    return spans


def _transform_segment_cloze(
    seg: _Segment,
    spans: list[tuple[int, int]],
    sentinels: SentinelIds,
) -> tuple[list[int], list[int], int]:
    """Replace `spans` with `<S_0>..<S_{K-1}>` in body and append `[<SEP> <S_0> span_0 ...]`.

    Output length is ALWAYS `len(seg.tokens) + (2 * len(spans) + 1)`.
    """
    toks = seg.tokens
    lbls = seg.labels
    k = len(spans)
    assert 1 <= k <= len(sentinels.cloze_spans)

    body_t: list[int] = []
    body_l: list[int] = []
    tail_t: list[int] = [sentinels.cloze_sep]
    tail_l: list[int] = [IGNORE_INDEX]

    cursor = 0
    bidir_targets = 0
    for j, (a, b) in enumerate(spans):
        if cursor < a:
            seg_piece_t = toks[cursor:a]
            seg_piece_l = list(lbls[cursor:a])
            # Mask jump-landing token immediately following a replaced span
            if j > 0 and seg_piece_l:
                seg_piece_l[0] = IGNORE_INDEX
            body_t.extend(seg_piece_t)
            body_l.extend(seg_piece_l)

        sentinel_id = sentinels.cloze_spans[j]
        body_t.append(sentinel_id)
        body_l.append(IGNORE_INDEX)

        span_t = toks[a:b]
        tail_t.append(sentinel_id)
        tail_l.append(IGNORE_INDEX)
        tail_t.extend(span_t)
        # Every token of the reconstructed span is 100% supervised conditioned on full body + prior spans
        tail_l.extend(span_t)
        bidir_targets += len(span_t)
        cursor = b

    if cursor < len(toks):
        rem_t = toks[cursor:]
        rem_l = list(lbls[cursor:])
        if rem_l:
            rem_l[0] = IGNORE_INDEX  # Jump-landing after last sentinel
        body_t.extend(rem_t)
        body_l.extend(rem_l)

    out_t = body_t + tail_t
    out_l = body_l + tail_l
    return out_t, out_l, bidir_targets


def apply_span_denoise_batch(
    input_ids: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    vocab_size: int,
    eos_token_id: int | None,
    step: int,
    denoise_rate: float = 0.35,
    min_segment_len: int = 20,
    max_cloze_segments_per_window: int = 2,
    seed: int = DEFAULT_SEED,
    force_transform_all: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Stateless Unsupervised IDF-Guided Multi-Span Causal Cloze batch transform.

    Guarantees:
    - Exact `(B, T)` shape and dtype/device preservation.
    - All token IDs strictly in `[0, vocab_size - 1]`.
    - Zero label leakage (every masked span token is removed from body and reconstructed once in tail).
    - Zero corpus/probe heuristics (pure in-batch IDF + BPE ID rarity).
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}.")
    bsz, seq_len = input_ids.shape
    base_labels = _ensure_labels(input_ids, labels, eos_token_id)

    sentinels = resolve_sentinel_ids(vocab_size, eos_token_id=eos_token_id, num_cloze_spans=MAX_CLOZE_SPANS)
    selected_rows: list[bool] = []
    for b in range(bsz):
        if force_transform_all:
            selected_rows.append(True)
        else:
            rng_sel = _row_rng(seed, step, b, "cloze_sel")
            selected_rows.append(rng_sel.random() < denoise_rate)

    if not any(selected_rows) or seq_len < (min_segment_len + 5):
        orig_sup = int((base_labels[:, 1:] != IGNORE_INDEX).sum().item()) if seq_len > 1 else 0
        return (
            input_ids.clone(),
            base_labels.clone(),
            {
                "windows_total": float(bsz),
                "windows_transformed": 0.0,
                "segments_transformed": 0.0,
                "spans_masked_total": 0.0,
                "bidir_targets": 0.0,
                "supervised_after": float(orig_sup),
                "supervised_before": float(orig_sup),
                "trigrams_preserved": 0.0,
                "trigrams_total": 0.0,
                "span_salience_sum": 0.0,
                "span_salience_count": 0.0,
                "body_salience_sum": 0.0,
                "body_salience_count": 0.0,
            },
        )

    ids_cpu = input_ids.detach().cpu().tolist()
    lbl_cpu = base_labels.detach().cpu().tolist()

    # In-batch token frequencies (strictly unsupervised, within current training batch only)
    batch_counts: Counter[int] = Counter()
    for row in ids_cpu:
        batch_counts.update(row)
    eos_i = int(eos_token_id) if eos_token_id is not None else -1
    v_ref = float(min(vocab_size, _QWEN25_DEFAULT_EOS))
    sentinel_set = sentinels.all_ids

    out_ids: list[list[int]] = []
    out_lbls: list[list[int]] = []

    windows_transformed = 0
    segments_transformed = 0
    spans_masked_total = 0
    bidir_targets_total = 0
    trigrams_preserved = 0
    trigrams_total = 0
    span_sal_sum = 0.0
    span_sal_cnt = 0
    body_sal_sum = 0.0
    body_sal_cnt = 0

    # Budget sentinel overhead to <= max(5, seq_len // 14) (~7% max, ~3-5% typical at T=256)
    max_overhead = max(5, seq_len // 14)

    for b in range(bsz):
        row_t = ids_cpu[b]
        row_l = lbl_cpu[b]
        if not selected_rows[b]:
            out_ids.append(row_t)
            out_lbls.append(row_l)
            continue

        rng = _row_rng(seed, step, b, "cloze_body")

        # Determine candidate segment plans (num_segs, k_per_seg) ordered from richest to simplest
        candidate_plans: list[tuple[int, int]] = []
        for n_seg in range(max_cloze_segments_per_window, 0, -1):
            for k_spans in (3, 2, 1):
                ov = n_seg * (2 * k_spans + 1)
                if ov <= max_overhead and (seq_len - ov) >= min_segment_len:
                    candidate_plans.append((n_seg, k_spans))

        applied_row = False
        for n_seg, k_spans in candidate_plans:
            overhead = n_seg * (2 * k_spans + 1)
            trim_len = seq_len - overhead
            segs = _split_eos_segments(row_t[:trim_len], row_l[:trim_len], eos_token_id)
            min_needed_len = max(min_segment_len, k_spans * 8 + 4)
            eligible = [
                idx
                for idx, seg in enumerate(segs)
                if len(seg.tokens) >= min_needed_len
                and sum(1 for v in seg.labels if v != IGNORE_INDEX) >= max(8, min_needed_len // 2)
            ]
            if len(eligible) < n_seg:
                continue

            # Pick n_seg distinct eligible segments deterministically
            target_indices = sorted(rng.sample(eligible, n_seg))
            seg_spans_map: dict[int, list[tuple[int, int]]] = {}
            seg_sal_map: dict[int, list[float]] = {}
            all_ok = True
            for seg_idx in target_indices:
                seg_toks = segs[seg_idx].tokens
                sal = [
                    _compute_token_salience(tok, batch_counts, v_ref, eos_i, sentinel_set)
                    for tok in seg_toks
                ]
                chosen_spans = _select_idf_spans(seg_toks, sal, k_spans, rng)
                if len(chosen_spans) != k_spans:
                    all_ok = False
                    break
                seg_spans_map[seg_idx] = chosen_spans
                seg_sal_map[seg_idx] = sal

            if not all_ok:
                continue

            new_row_t: list[int] = []
            new_row_l: list[int] = []
            for idx, seg in enumerate(segs):
                if idx in seg_spans_map:
                    chosen_spans = seg_spans_map[idx]
                    sal = seg_sal_map[idx]
                    masked_pos = set()
                    for a, c in chosen_spans:
                        for p in range(a, c):
                            masked_pos.add(p)
                            span_sal_sum += sal[p]
                            span_sal_cnt += 1
                    for p, s_val in enumerate(sal):
                        if p not in masked_pos:
                            body_sal_sum += s_val
                            body_sal_cnt += 1

                    ct, cl, bidir_cnt = _transform_segment_cloze(seg, chosen_spans, sentinels)
                    new_row_t.extend(ct)
                    new_row_l.extend(cl)
                    segments_transformed += 1
                    spans_masked_total += len(chosen_spans)
                    bidir_targets_total += bidir_cnt
                else:
                    new_row_t.extend(seg.tokens)
                    new_row_l.extend(seg.labels)

                if seg.has_eos:
                    assert eos_token_id is not None
                    new_row_t.append(int(eos_token_id))
                    new_row_l.append(seg.eos_label)

            assert len(new_row_t) == seq_len and len(new_row_l) == seq_len, (
                f"Cloze length invariant violated: expected {seq_len}, got {len(new_row_t)}/{len(new_row_l)}"
            )

            if eos_token_id is not None:
                for pos in range(1, seq_len):
                    if new_row_t[pos - 1] == eos_i:
                        new_row_l[pos] = IGNORE_INDEX

            pres, tot = _count_preserved_trigrams(
                row_t, new_row_t, eos_token_id=eos_token_id, sentinel_set=sentinel_set
            )
            trigrams_preserved += pres
            trigrams_total += tot
            windows_transformed += 1
            out_ids.append(new_row_t)
            out_lbls.append(new_row_l)
            applied_row = True
            break

        if not applied_row:
            out_ids.append(row_t)
            out_lbls.append(row_l)

    new_ids_t = torch.tensor(out_ids, dtype=input_ids.dtype, device=input_ids.device)
    new_lbls_t = torch.tensor(out_lbls, dtype=base_labels.dtype, device=base_labels.device)
    sup_before = int((base_labels[:, 1:] != IGNORE_INDEX).sum().item()) if seq_len > 1 else 0
    sup_after = int((new_lbls_t[:, 1:] != IGNORE_INDEX).sum().item()) if seq_len > 1 else 0

    stats = {
        "windows_total": float(bsz),
        "windows_transformed": float(windows_transformed),
        "segments_transformed": float(segments_transformed),
        "spans_masked_total": float(spans_masked_total),
        "bidir_targets": float(bidir_targets_total),
        "supervised_after": float(sup_after),
        "supervised_before": float(sup_before),
        "trigrams_preserved": float(trigrams_preserved),
        "trigrams_total": float(trigrams_total),
        "span_salience_sum": float(span_sal_sum),
        "span_salience_count": float(span_sal_cnt),
        "body_salience_sum": float(body_sal_sum),
        "body_salience_count": float(body_sal_cnt),
    }
    return new_ids_t, new_lbls_t, stats


# =============================================================================
# 3. Diagnostics & Harness ExperimentSpec Integration
# =============================================================================


_STATS_ATTR = "_tok_multiview_stats"


def _init_model_stats(model: nn.Module, mode: str) -> dict[str, float | str]:
    stats: dict[str, float | str] = {
        "mode": mode,
        "steps": 0.0,
        "windows_total": 0.0,
        "windows_transformed": 0.0,
        "psm_count": 0.0,
        "spm_count": 0.0,
        "segments_transformed": 0.0,
        "spans_masked_total": 0.0,
        "bidir_targets": 0.0,
        "supervised_after": 0.0,
        "supervised_before": 0.0,
        "trigrams_preserved": 0.0,
        "trigrams_total": 0.0,
        "span_salience_sum": 0.0,
        "span_salience_count": 0.0,
        "body_salience_sum": 0.0,
        "body_salience_count": 0.0,
    }
    setattr(model, _STATS_ATTR, stats)
    return stats


def _accumulate_stats(model: nn.Module | None, mode: str, step_stats: dict[str, float]) -> None:
    if model is None:
        return
    acc = getattr(model, _STATS_ATTR, None)
    if not isinstance(acc, dict) or acc.get("mode") != mode:
        acc = _init_model_stats(model, mode)
    acc["steps"] = float(acc.get("steps", 0.0)) + 1.0
    for k, v in step_stats.items():
        if k in acc and isinstance(acc[k], (int, float)):
            acc[k] = float(acc[k]) + float(v)


def _collect_weight_health(model: nn.Module) -> dict[str, float]:
    """Mirror baseline ternary sparsity and Engram L2 diagnostics."""
    total_ternary = 0
    zero_ternary = 0
    engram_norms: list[float] = []
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, BitLinear):
                w = mod.weight.detach().float()
                sc = w.abs().mean().clamp(min=mod.eps)
                q = torch.clamp(torch.round(w / sc), -1.0, 1.0)
                total_ternary += int(q.numel())
                zero_ternary += int((q == 0).sum().item())
            elif isinstance(mod, LowRankBitLinear):
                for w_t in (mod.weight_a, mod.weight_b):
                    w = w_t.detach().float()
                    sc = w.abs().mean().clamp(min=mod.eps)
                    q = torch.clamp(torch.round(w / sc), -1.0, 1.0)
                    total_ternary += int(q.numel())
                    zero_ternary += int((q == 0).sum().item())
            elif isinstance(mod, EngramTable):
                engram_norms.append(float(mod.embeddings.weight.detach().float().norm().item()))

    out: dict[str, float] = {}
    if total_ternary > 0:
        out["ternary_frac_zero"] = round(zero_ternary / float(total_ternary), 5)
    if engram_norms:
        out["engram_table_l2_mean"] = round(sum(engram_norms) / len(engram_norms), 4)
    return out


def collect_multiview_diagnostics(model: nn.Module) -> dict[str, float]:
    """Collect mechanistic multi-view stats + baseline weight health diagnostics."""
    out = _collect_weight_health(model)
    acc = getattr(model, _STATS_ATTR, None)
    if not isinstance(acc, dict):
        return out

    w_tot = float(acc.get("windows_total", 0.0))
    w_tr = float(acc.get("windows_transformed", 0.0))
    sup_b = float(acc.get("supervised_before", 0.0))
    sup_a = float(acc.get("supervised_after", 0.0))
    tri_p = float(acc.get("trigrams_preserved", 0.0))
    tri_t = float(acc.get("trigrams_total", 0.0))

    out["multiview_steps"] = float(acc.get("steps", 0.0))
    out["multiview_transform_frac"] = round(w_tr / max(1.0, w_tot), 4)
    out["multiview_supervised_token_ratio"] = round(sup_a / max(1.0, sup_b), 5)
    out["multiview_bidir_target_frac"] = round(
        float(acc.get("bidir_targets", 0.0)) / max(1.0, sup_a), 5
    )
    out["multiview_segments_per_transformed_win"] = round(
        float(acc.get("segments_transformed", 0.0)) / max(1.0, w_tr), 4
    )
    if tri_t > 0.0:
        out["multiview_engram_3gram_preserved_frac"] = round(tri_p / tri_t, 5)

    if acc.get("mode") == "e1_fim_multiview":
        psm = float(acc.get("psm_count", 0.0))
        spm = float(acc.get("spm_count", 0.0))
        tot_seg = max(1.0, psm + spm)
        out["multiview_psm_frac"] = round(psm / tot_seg, 4)
        out["multiview_spm_frac"] = round(spm / tot_seg, 4)
    elif acc.get("mode") == "e1b_span_denoise_aux":
        s_cnt = float(acc.get("span_salience_count", 0.0))
        b_cnt = float(acc.get("body_salience_count", 0.0))
        out["multiview_spans_per_transformed_win"] = round(
            float(acc.get("spans_masked_total", 0.0)) / max(1.0, w_tr), 4
        )
        if s_cnt > 0.0 and b_cnt > 0.0:
            mean_span_sal = float(acc.get("span_salience_sum", 0.0)) / s_cnt
            mean_body_sal = float(acc.get("body_salience_sum", 0.0)) / b_cnt
            out["multiview_span_salience_mean"] = round(mean_span_sal, 4)
            out["multiview_body_salience_mean"] = round(mean_body_sal, 4)
            out["multiview_salience_enrichment_ratio"] = round(
                mean_span_sal / max(1e-6, mean_body_sal), 4
            )
    return out


def _make_fim_transform_batch(
    *,
    fim_rate: float = 0.35,
    spm_prob: float = 0.50,
    min_segment_len: int = 16,
    max_fim_segments_per_window: int = 3,
    seed: int = DEFAULT_SEED,
) -> Callable[[dict[str, Any], int, nn.Module], dict[str, Any]]:
    def _transform_batch(
        batch: dict[str, Any],
        step: int,
        model: nn.Module,
    ) -> dict[str, Any]:
        # Defense-in-depth: never transform batches in eval mode
        if model is not None and not model.training:
            return batch

        input_ids: torch.Tensor = batch["input_ids"]
        labels: torch.Tensor | None = batch.get("labels", None)
        vocab_size = _infer_vocab_size(model, input_ids)
        eos_id = _infer_eos_id(batch, model, vocab_size)

        new_ids, new_lbls, stats = apply_fim_batch(
            input_ids,
            labels,
            vocab_size=vocab_size,
            eos_token_id=eos_id,
            step=int(step),
            fim_rate=fim_rate,
            spm_prob=spm_prob,
            min_segment_len=min_segment_len,
            max_fim_segments_per_window=max_fim_segments_per_window,
            seed=seed,
        )
        _accumulate_stats(model, "e1_fim_multiview", stats)
        out = dict(batch)
        out["input_ids"] = new_ids
        out["labels"] = new_lbls
        return out

    return _transform_batch


def _make_cloze_transform_batch(
    *,
    denoise_rate: float = 0.35,
    min_segment_len: int = 20,
    max_cloze_segments_per_window: int = 2,
    seed: int = DEFAULT_SEED,
) -> Callable[[dict[str, Any], int, nn.Module], dict[str, Any]]:
    def _transform_batch(
        batch: dict[str, Any],
        step: int,
        model: nn.Module,
    ) -> dict[str, Any]:
        # Defense-in-depth: never transform batches in eval mode
        if model is not None and not model.training:
            return batch

        input_ids: torch.Tensor = batch["input_ids"]
        labels: torch.Tensor | None = batch.get("labels", None)
        vocab_size = _infer_vocab_size(model, input_ids)
        eos_id = _infer_eos_id(batch, model, vocab_size)

        new_ids, new_lbls, stats = apply_span_denoise_batch(
            input_ids,
            labels,
            vocab_size=vocab_size,
            eos_token_id=eos_id,
            step=int(step),
            denoise_rate=denoise_rate,
            min_segment_len=min_segment_len,
            max_cloze_segments_per_window=max_cloze_segments_per_window,
            seed=seed,
        )
        _accumulate_stats(model, "e1b_span_denoise_aux", stats)
        out = dict(batch)
        out["input_ids"] = new_ids
        out["labels"] = new_lbls
        return out

    return _transform_batch


def _make_stats_patch(mode: str, meta: dict[str, Any]) -> Callable[[nn.Module, Any], dict[str, Any]]:
    def _patch_model(model: nn.Module, cfg: Any) -> dict[str, Any]:
        del cfg
        _init_model_stats(model, mode)
        return dict(meta)

    return _patch_model


def get_experiments() -> dict[str, Any]:
    """Return strictly isolated Spur E multi-view experiments for auto-discovery."""
    return {
        "e1_fim_multiview": _make_spec(
            name="e1_fim_multiview",
            track="spur_e_multiview",
            description=(
                "Document-aware 50/50 PSM+SPM Causal FIM on 35% of training windows with "
                "masked-sentinel labels (0 extra inference bytes, 1.0x FLOPs, pure L2R eval)."
            ),
            patch_model=_make_stats_patch(
                "e1_fim_multiview",
                {
                    "fim_rate": 0.35,
                    "spm_prob": 0.50,
                    "eos_segment_aware": True,
                    "masked_sentinel_labels": True,
                    "extra_inference_bytes": 0,
                },
            ),
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_multiview_diagnostics,
            transform_batch=_make_fim_transform_batch(
                fim_rate=0.35,
                spm_prob=0.50,
                min_segment_len=16,
                max_fim_segments_per_window=3,
                seed=DEFAULT_SEED,
            ),
            after_step=None,
            needs_logits=False,
        ),
        "e1b_span_denoise_aux": _make_spec(
            name="e1b_span_denoise_aux",
            track="spur_e_multiview",
            description=(
                "Unsupervised IDF-guided multi-span causal cloze denoising (K=2..3 entity-sized "
                "spans per segment) on 35% of training windows (0 extra inference bytes, 1.0x FLOPs)."
            ),
            patch_model=_make_stats_patch(
                "e1b_span_denoise_aux",
                {
                    "denoise_rate": 0.35,
                    "idf_guided_spans": True,
                    "eos_segment_aware": True,
                    "masked_sentinel_labels": True,
                    "extra_inference_bytes": 0,
                },
            ),
            build_optimizer=None,
            compute_loss=None,
            collect_diagnostics=collect_multiview_diagnostics,
            transform_batch=_make_cloze_transform_batch(
                denoise_rate=0.35,
                min_segment_len=20,
                max_cloze_segments_per_window=2,
                seed=DEFAULT_SEED,
            ),
            after_step=None,
            needs_logits=False,
        ),
    }


EXPERIMENTS = get_experiments()

__all__ = [
    "EXPERIMENTS",
    "SentinelIds",
    "apply_fim_batch",
    "apply_span_denoise_batch",
    "collect_multiview_diagnostics",
    "get_experiments",
    "resolve_sentinel_ids",
]
