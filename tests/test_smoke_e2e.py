"""End-to-end integration tests for DummyQwenHybridModel and smoke-test pipeline."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import yaml

from src.config import load_config, parse_config
from src.model.dummy_model import DummyQwenHybridModel
from src.training.smoke_test import run_smoke_test

SMOKE_CFG_PATH = Path(__file__).resolve().parent.parent / "configs" / "smoke_test.yaml"


def test_dummy_model_parameter_budget_around_10m() -> None:
    cfg = load_config(SMOKE_CFG_PATH)
    model = DummyQwenHybridModel(cfg.model)
    breakdown = model.parameter_breakdown()
    # Target ~10M dummy model (allow reasonable 8M..13M range)
    assert 8_000_000 <= breakdown["total"] <= 13_000_000
    assert breakdown["bitlinear"] > 0
    assert breakdown["engram"] > 0
    assert breakdown["mamba_adapter"] > 0


def test_dummy_model_supports_1bit_mode() -> None:
    with SMOKE_CFG_PATH.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["model"]["bitlinear"]["mode"] = "1bit"
    raw["model"]["num_layers"] = 2
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["hidden_size"] = 64
    raw["model"]["intermediate_size"] = 128
    raw["model"]["engram"]["table_size"] = 128
    raw["model"]["engram"]["head_dim"] = 8
    raw["model"]["mamba_adapter"]["num_layers"] = 1
    raw["model"]["mamba_adapter"]["num_memory_tokens"] = 4

    cfg = parse_config(raw)
    model = DummyQwenHybridModel(cfg.model)
    ctx = torch.randint(0, cfg.model.vocab_size, (2, 16))
    tgt = torch.randint(0, cfg.model.vocab_size, (2, 16))
    out = model(input_ids=tgt, context_ids=ctx, labels=tgt)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()


@pytest.mark.skipif(
    importlib.util.find_spec("bitsandbytes") is not None,
    reason="Only verifies hard failure when bitsandbytes is not installed",
)
def test_adamw8bit_missing_fails_hard_without_silent_fallback(tmp_path: Path) -> None:
    with SMOKE_CFG_PATH.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["training"]["device"] = "cpu"
    raw["precision"]["use_autocast"] = False
    raw["training"]["optimizer"] = "adamw8bit"
    raw["training"]["num_steps"] = 2
    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    cfg = parse_config(raw)

    with pytest.raises(RuntimeError, match="Refusing silent fallback"):
        run_smoke_test(cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for full smoke test")
def test_full_cuda_smoke_test_overfits_and_preserves_invariants(tmp_path: Path) -> None:
    with SMOKE_CFG_PATH.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["checkpoint"]["dir"] = str(tmp_path / "smoke_ckpts")
    cfg = parse_config(raw)

    report = run_smoke_test(cfg)
    assert report.final_loss < report.initial_loss
    assert report.loss_drop >= cfg.training.overfit_min_loss_drop
    assert report.max_checkpoints_on_disk <= 2
    assert report.resume_verified is True
    assert report.module_param_deltas["bitlinear"] > 0.0
    assert report.module_param_deltas["engram"] > 0.0
    assert report.module_param_deltas["mamba_adapter"] > 0.0
