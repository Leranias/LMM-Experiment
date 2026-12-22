"""Tests for strict config validation and hard project rules."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from src.config import ConfigValidationError, load_config, parse_config

SMOKE_CFG_PATH = Path(__file__).resolve().parent.parent / "configs" / "smoke_test.yaml"


def _load_raw_smoke() -> dict:
    with SMOKE_CFG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_smoke_config_loads_and_matches_rules() -> None:
    cfg = load_config(SMOKE_CFG_PATH)
    assert cfg.precision.master_dtype == "fp32"
    assert cfg.precision.autocast_dtype == "bf16"
    assert cfg.precision.use_autocast is True
    assert cfg.model.bitlinear.mode == "1.58bit"
    assert cfg.model.mamba_adapter.backend == "pytorch_ssm"
    assert cfg.training.optimizer == "adamw"
    assert cfg.checkpoint.save_total_limit == 2


def test_save_total_limit_above_two_rejected() -> None:
    raw = _load_raw_smoke()
    raw["checkpoint"]["save_total_limit"] = 3
    with pytest.raises(ConfigValidationError, match="HARD RULE VIOLATION"):
        parse_config(raw)


def test_missing_required_key_rejected() -> None:
    raw = _load_raw_smoke()
    del raw["training"]["learning_rate"]
    with pytest.raises(ConfigValidationError, match="Silent defaults are forbidden"):
        parse_config(raw)


def test_invalid_bitlinear_mode_rejected() -> None:
    raw = _load_raw_smoke()
    raw["model"]["bitlinear"]["mode"] = "4bit"
    with pytest.raises(ConfigValidationError, match="bitlinear.mode"):
        parse_config(raw)


def test_invalid_mamba_backend_rejected() -> None:
    raw = _load_raw_smoke()
    raw["model"]["mamba_adapter"]["backend"] = "auto"
    with pytest.raises(ConfigValidationError, match="mamba_adapter.backend"):
        parse_config(raw)


def test_engram_layer_out_of_bounds_rejected() -> None:
    raw = copy.deepcopy(_load_raw_smoke())
    raw["model"]["engram"]["layer_indices"] = [0, 99]
    with pytest.raises(ConfigValidationError, match="out of bounds"):
        parse_config(raw)
