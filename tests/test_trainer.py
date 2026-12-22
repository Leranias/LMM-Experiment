"""Unit & integration tests for Milestone 2A configs, streaming trainer, and checkpoint resume."""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from src.config import ConfigValidationError, load_train_config, parse_train_config
from src.training.trainer import train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_CFG_PATH = ROOT_DIR / "configs" / "m2_local_stream.yaml"
COLAB_CFG_PATH = ROOT_DIR / "configs" / "m2_colab.yaml"


class _TinyTokenizer:
    eos_token_id = 0

    def __len__(self) -> int:
        return 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(ord(ch) % 120) + 1 for ch in text]


def test_m2_local_and_colab_configs_validate_strictly() -> None:
    local_cfg = load_train_config(LOCAL_CFG_PATH)
    assert local_cfg.precision.master_dtype == "fp32"
    assert local_cfg.precision.autocast_dtype == "bf16"
    assert local_cfg.model.tie_word_embeddings is True
    assert local_cfg.model.bitlinear.mode == "1.58bit"
    assert local_cfg.model.mamba_adapter.backend == "pytorch_ssm"
    assert local_cfg.training.optimizer == "adamw"
    assert local_cfg.training.max_steps == 100
    assert local_cfg.data.streaming is True
    assert local_cfg.data.dataset_name == "roneneldan/TinyStories"
    assert local_cfg.data.tokenizer_name == "Qwen/Qwen2.5-0.5B"
    assert local_cfg.checkpoint.save_total_limit == 2

    colab_cfg = load_train_config(COLAB_CFG_PATH)
    assert colab_cfg.precision.master_dtype == "fp32"
    assert colab_cfg.precision.autocast_dtype == "bf16"
    assert colab_cfg.model.mamba_adapter.backend == "mamba_ssm"
    assert colab_cfg.training.optimizer == "adamw8bit"
    assert colab_cfg.data.streaming is True
    assert colab_cfg.checkpoint.save_total_limit == 2
    assert colab_cfg.checkpoint.resume_from_checkpoint is True
    assert colab_cfg.checkpoint.dir == "/content/drive/MyDrive/LMM_Experiment/checkpoints/m2_colab_158bit"
    assert colab_cfg.logging.output_dir == "/content/drive/MyDrive/LMM_Experiment/runs"


def test_train_config_rejects_streaming_false_and_limit_above_two() -> None:
    with LOCAL_CFG_PATH.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    bad_stream = copy.deepcopy(raw)
    bad_stream["data"]["streaming"] = False
    with pytest.raises(ConfigValidationError, match="data.streaming must be true"):
        parse_train_config(bad_stream)

    bad_limit = copy.deepcopy(raw)
    bad_limit["checkpoint"]["save_total_limit"] = 3
    with pytest.raises(ConfigValidationError, match="HARD RULE VIOLATION"):
        parse_train_config(bad_limit)


@pytest.mark.skipif(
    importlib.util.find_spec("mamba_ssm") is not None,
    reason="Only verifies hard failure when mamba_ssm is missing locally",
)
def test_colab_config_fails_hard_without_mamba_ssm() -> None:
    colab_cfg = load_train_config(COLAB_CFG_PATH)
    with pytest.raises(RuntimeError, match="Refusing silent fallback"):
        train_streaming(
            colab_cfg,
            tokenizer_override=_TinyTokenizer(),
            records_override=[{"text": "hello world " * 40}],
            verbose=False,
        )


def test_trainer_offline_checkpoint_rotation_and_resume(tmp_path: Path) -> None:
    with LOCAL_CFG_PATH.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    # Compact CPU test model to verify full loop, metrics, rotation (limit=2), and resume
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
    raw["training"]["max_steps"] = 6
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 1
    raw["training"]["warmup_steps"] = 2

    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    raw["checkpoint"]["save_every_steps"] = 2
    raw["checkpoint"]["save_total_limit"] = 2
    raw["checkpoint"]["resume_from_checkpoint"] = False

    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["run_name"] = "offline_test"

    records = [{"text": f"Once upon a time story {i} with repeated words. " * 4} for i in range(60)]
    tok = _TinyTokenizer()

    # Phase 1: Train steps 1..6 (saves at 2, 4, 6 -> must prune step 2, keeping [4, 6])
    cfg1 = parse_train_config(raw)
    res1 = train_streaming(cfg1, tokenizer_override=tok, records_override=records, verbose=False)
    assert res1.start_step == 0
    assert res1.end_step == 6
    assert res1.max_checkpoints_on_disk == 2
    assert res1.metrics_csv_path.is_file()
    assert res1.summary_json_path.is_file()

    # Phase 2: Resume from step 6 to step 10
    raw2 = copy.deepcopy(raw)
    raw2["training"]["max_steps"] = 10
    raw2["checkpoint"]["resume_from_checkpoint"] = True
    cfg2 = parse_train_config(raw2)
    res2 = train_streaming(cfg2, tokenizer_override=tok, records_override=records, verbose=False)

    assert res2.start_step == 6
    assert res2.end_step == 10
    assert res2.max_checkpoints_on_disk <= 2
    assert res2.total_tokens_seen > res1.total_tokens_seen

    with res2.metrics_csv_path.open("r", encoding="utf-8") as f:
        steps = [int(r["step"]) for r in csv.DictReader(f)]
    assert steps == list(range(1, 11))

    summary = json.loads(res2.summary_json_path.read_text(encoding="utf-8"))
    assert summary["last_step"] == 10
    assert summary["total_tokens_seen"] == res2.total_tokens_seen
