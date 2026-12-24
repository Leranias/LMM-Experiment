"""Tests for Milestone 2C 3k configs, autoregressive generation, and sample comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from src.config import load_train_config, parse_train_config
from src.model.dummy_model import DummyQwenHybridModel, build_mla_context_primer_ids
from src.training.trainer import train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.compare_runs import format_table, load_run_rows
from scripts.infer_local import generate_text, load_model_for_inference, run_sanity_check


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


def test_generate_top_p_repetition_penalty_and_start_idx() -> None:
    raw = yaml.safe_load((ROOT_DIR / "configs" / "m2c_lowrank_025bit_3k.yaml").read_text(encoding="utf-8"))
    raw["model"]["vocab_size"] = 128
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 2
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["engram"]["enabled"] = False
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["mamba_adapter"]["num_layers"] = 1
    raw["model"]["mamba_adapter"]["num_memory_tokens"] = 4
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16

    cfg = parse_train_config(raw)
    torch.manual_seed(7)
    model = DummyQwenHybridModel(cfg.model)
    prompt = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)

    # Validation checks
    with pytest.raises(ValueError, match="top_p"):
        model.generate(prompt, max_new_tokens=4, top_p=0.0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        model.generate(prompt, max_new_tokens=4, repetition_penalty=0.0)
    with pytest.raises(ValueError, match="repetition_penalty_start_idx"):
        model.generate(prompt, max_new_tokens=4, repetition_penalty_start_idx=-1)

    # Determinism with top_p + repetition_penalty
    s1 = model.generate(
        prompt, max_new_tokens=8, temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.2, seed=42
    )
    s2 = model.generate(
        prompt, max_new_tokens=8, temperature=0.8, top_k=20, top_p=0.9, repetition_penalty=1.2, seed=42
    )
    assert torch.equal(s1, s2)

    # Starting repetition penalty past prompt length behaves identically to penalty=1.0 on step 1
    g_base = model.generate(prompt, max_new_tokens=1, temperature=0.0, repetition_penalty=1.0)
    g_skip = model.generate(
        prompt,
        max_new_tokens=1,
        temperature=0.0,
        repetition_penalty=5.0,
        repetition_penalty_start_idx=prompt.shape[1],
    )
    assert torch.equal(g_base, g_skip)


def test_build_mla_context_primer_ids_and_infer_local_roundtrip(tmp_path: Path) -> None:
    tok = _DecodableMockTokenizer()
    assert build_mla_context_primer_ids(tok, 0) == []
    primer = build_mla_context_primer_ids(tok, 32)
    assert len(primer) == 32
    assert primer[-1] == tok.eos_token_id

    # Build a tiny MLA checkpoint and run load_model_for_inference + sanity_check + generate_text
    raw = yaml.safe_load((ROOT_DIR / "configs" / "p3b_1b_l4_tier2.yaml").read_text(encoding="utf-8"))
    raw["model"]["vocab_size"] = 128
    raw["model"]["hidden_size"] = 64
    raw["model"]["embed_dim"] = 32
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 128
    raw["model"]["mla"]["num_heads"] = 4
    raw["model"]["mla"]["q_lora_rank"] = 32
    raw["model"]["mla"]["kv_lora_rank"] = 16
    raw["model"]["mla"]["qk_nope_head_dim"] = 8
    raw["model"]["mla"]["qk_rope_head_dim"] = 8
    raw["model"]["mla"]["v_head_dim"] = 8
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["model"]["bitlinear"]["rank_align"] = 16
    raw["model"]["bitlinear"]["selective_int8_mm"] = False
    raw["data"]["context_len"] = 16
    raw["data"]["target_len"] = 32

    cfg_path = tmp_path / "tiny_mla.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_train_config(cfg_path)

    torch.manual_seed(0)
    src_model = DummyQwenHybridModel(cfg.model)
    ckpt_path = tmp_path / "tiny_ckpt.pt"
    torch.save(
        {
            "step": 42,
            "model_state_dict": src_model.state_dict(),
            "extra_state": {"loss": 3.5, "total_tokens_seen": 1024},
        },
        ckpt_path,
    )

    device = torch.device("cpu")
    loaded_model, loaded_cfg, meta = load_model_for_inference(
        ckpt_path, cfg_path, device=device, weight_dtype=torch.float32
    )
    assert meta["step"] == 42
    assert loaded_cfg.model.backend == "mla"

    # Run sanity check and primed text generation on CPU
    run_sanity_check(
        loaded_model,
        loaded_cfg,
        tok,
        prompt="Hello world",
        device=device,
        autocast_dtype=None,
        primer_len=16,
    )
    text, tps, n_new = generate_text(
        loaded_model,
        tok,
        prompt="Hello world",
        device=device,
        max_new_tokens=6,
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        repetition_penalty=1.15,
        use_cache=True,
        autocast_dtype=None,
        primer_len=16,
        seed=42,
    )
    assert n_new == 6
    assert tps > 0.0
    expected_prefix = tok.decode(tok.encode("Hello world", add_special_tokens=False), skip_special_tokens=True)
    assert text.startswith(expected_prefix)
