"""Offline unit tests for scripts/eval_benchmarks.py (sliding-window PPL, MC log-likelihood, zero-leak paths)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from scripts.eval_benchmarks import (
    EvalModelAdapter,
    MultipleChoiceExample,
    _safe_rel_or_basename,
)


class _SimpleWordTokenizer:
    """Deterministic toy tokenizer mapping space-separated words/chars to IDs."""

    eos_token_id = 0

    def __init__(self) -> None:
        self._vocab = {"<eos>": 0, "sky": 1, "is": 2, "blue": 3, "green": 4, "water": 5, "wet": 6, "dry": 7}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        for tok in text.strip().split():
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            out.append(self._vocab[tok])
        return out


class _ControlledLogitLM(nn.Module):
    """Minimal LMM-compatible mock returning deterministic logits to verify exact PPL & MC math."""

    def __init__(self, vocab_size: int = 32, preferred_next: dict[int, int] | None = None) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.preferred_next = dict(preferred_next or {})

    def forward(self, input_ids: torch.Tensor, return_logits: bool = True) -> dict[str, torch.Tensor]:
        del return_logits
        bsz, seq_len = input_ids.shape
        logits = torch.zeros((bsz, seq_len, self.vocab_size), dtype=torch.float32, device=input_ids.device)
        for b in range(bsz):
            for t in range(seq_len):
                tid = int(input_ids[b, t].item())
                if tid in self.preferred_next:
                    logits[b, t, self.preferred_next[tid]] = 6.0
        return {"logits": logits}


def test_sliding_window_ppl_scores_every_token_once_and_matches_uniform_analytic() -> None:
    tok = _SimpleWordTokenizer()
    vocab_size = 32
    model = _ControlledLogitLM(vocab_size=vocab_size)
    adapter = EvalModelAdapter(
        model,
        tok,
        device=torch.device("cpu"),
        max_seq_len=16,
        is_hf_model=False,
        autocast_dtype=None,
    )
    seq = [1, 2, 3, 4, 5, 6, 7] * 5  # 35 tokens -> multiple overlapping windows
    res = adapter.evaluate_sliding_window_ppl(seq, stride=8)
    # Uniform logits over 32 tokens => exact analytic PPL = 32.0, NLL = ln(32)
    assert res["tokens_scored"] == len(seq) - 1
    assert abs(float(res["nll"]) - math.log(vocab_size)) < 1e-4
    assert abs(float(res["ppl"]) - float(vocab_size)) < 1e-2


def test_multiple_choice_scoring_acc_and_byte_length_norm() -> None:
    tok = _SimpleWordTokenizer()
    # After "is" (id=2), prefer "blue" (id=3) over "green" (id=4);
    # After "water" (id=5), prefer "wet" (id=6) over "dry" (id=7).
    model = _ControlledLogitLM(vocab_size=32, preferred_next={2: 3, 5: 6})
    adapter = EvalModelAdapter(
        model,
        tok,
        device=torch.device("cpu"),
        max_seq_len=16,
        is_hf_model=False,
        autocast_dtype=None,
    )
    examples = [
        MultipleChoiceExample(context="sky is", choices=(" blue", " green"), label=0),
        MultipleChoiceExample(context="water", choices=(" dry", " wet"), label=1),
    ]
    res = adapter.evaluate_multiple_choice(examples, task_name="toy_mc")
    assert res["num_examples"] == 2
    assert res["acc"] == 100.0
    assert res["acc_norm"] == 100.0
    assert res["stderr_pct"] == 0.0


def test_safe_rel_or_basename_strips_personal_paths(tmp_path: Path) -> None:
    outside = tmp_path / "secret_user" / "my_checkpoint.pt"
    sanitized = _safe_rel_or_basename(outside)
    assert sanitized == "my_checkpoint.pt"
    assert "secret_user" not in (sanitized or "")

    inside = Path(__file__).resolve()
    rel = _safe_rel_or_basename(inside)
    assert rel == "tests/test_eval_benchmarks.py"
    # Verify JSON-serializability
    assert json.loads(json.dumps({"ckpt": sanitized, "rel": rel}))["ckpt"] == "my_checkpoint.pt"
