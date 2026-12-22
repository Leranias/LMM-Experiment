"""Tests for Milestone 2C 3k configs, autoregressive generation, and sample comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from src.config import load_train_config, parse_train_config
from src.model.dummy_model import DummyQwenHybridModel
from src.training.trainer import train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.compare_runs import format_table, load_run_rows


class _DecodableMockTokenizer:
    eos_token_id = 0

    def __len__(self) -> int:
        return 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(ord(ch) % 90) + 32 for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == 0))


def test_all_three_m2c_configs_validate_strictly() -> None:
    expected = {
        "m2c_158bit_3k.yaml": ("1.58bit", True),
        "m2c_lowrank_025bit_3k.yaml": ("lowrank_bitlinear", True),
        "m2c_lowrank_025bit_no_engram_3k.yaml": ("lowrank_bitlinear", False),
    }
    for fname, (mode, engram_on) in expected.items():
        cfg = load_train_config(ROOT_DIR / "configs" / fname)
        assert cfg.training.max_steps == 3000
        assert cfg.training.warmup_steps == 100
        assert cfg.checkpoint.save_every_steps == 1000
        assert cfg.checkpoint.save_total_limit == 2
        assert cfg.data.streaming is True
        assert cfg.model.bitlinear.mode == mode
        assert cfg.model.engram.enabled is engram_on
        assert cfg.generation is not None
        assert cfg.generation.prompt == "Once upon a time, there was a little"
        assert cfg.generation.max_new_tokens == 60
        assert cfg.generation.temperature == 0.8


@pytest.mark.parametrize("engram_enabled", [True, False])
def test_model_generate_greedy_and_sampled_deterministic(engram_enabled: bool) -> None:
    raw = yaml.safe_load((ROOT_DIR / "configs" / "m2c_lowrank_025bit_3k.yaml").read_text(encoding="utf-8"))
    raw["model"]["vocab_size"] = 256
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 2
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["engram"]["enabled"] = engram_enabled
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["model"]["mamba_adapter"]["num_layers"] = 1
    raw["model"]["mamba_adapter"]["num_memory_tokens"] = 4
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16

    cfg = parse_train_config(raw)
    torch.manual_seed(0)
    model = DummyQwenHybridModel(cfg.model)
    prompt = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)

    g1 = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    g2 = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    assert g1.shape == (1, 14)
    assert torch.equal(g1, g2)

    s1 = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=20, seed=42)
    s2 = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=20, seed=42)
    assert s1.shape == (1, 14)
    assert torch.equal(s1, s2)


def test_trainer_saves_generated_samples_and_compare_shows_them(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT_DIR / "configs" / "m2c_158bit_3k.yaml").read_text(encoding="utf-8"))
    raw["precision"]["use_autocast"] = False
    raw["model"]["vocab_size"] = 256
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 2
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["model"]["mamba_adapter"]["num_layers"] = 1
    raw["model"]["mamba_adapter"]["num_memory_tokens"] = 4
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["training"]["device"] = "cpu"
    raw["training"]["max_steps"] = 2
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 1
    raw["training"]["warmup_steps"] = 1
    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    raw["checkpoint"]["save_every_steps"] = 10
    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["run_name"] = "m2c_test_run"
    raw["generation"]["max_new_tokens"] = 8

    cfg = parse_train_config(raw)
    records = [{"text": f"Once upon a time story {i} with little friends. " * 4} for i in range(20)]
    res = train_streaming(
        cfg, tokenizer_override=_DecodableMockTokenizer(), records_override=records, verbose=False
    )

    summary = json.loads(res.summary_json_path.read_text(encoding="utf-8"))
    gs = summary["generated_samples"]
    assert gs is not None
    assert gs["prompt"] == "Once upon a time, there was a little"
    assert len(gs["greedy"]) > 0
    assert len(gs["sampled"]) > 0

    rows = load_run_rows(tmp_path / "runs", prefix="m2c_")
    assert len(rows) == 1
    rendered = format_table(rows, markdown=True, show_samples=True)
    assert "Generierte Text-Samples:" in rendered
    assert "m2c_test_run" in rendered
