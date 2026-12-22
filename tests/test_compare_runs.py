"""Unit tests for Engram ablation (engram.enabled: false) and scripts/compare_runs.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from src.config import parse_train_config
from src.training.trainer import train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.compare_runs import format_table, load_run_rows


class _TinyTokenizer:
    eos_token_id = 0

    def __len__(self) -> int:
        return 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(ord(ch) % 120) + 1 for ch in text]


def test_engram_disabled_and_codebook_end_to_end_offline(tmp_path: Path) -> None:
    raw = yaml.safe_load(
        (ROOT_DIR / "configs" / "m2b_codebook_05bit_no_engram.yaml").read_text(encoding="utf-8")
    )
    raw["precision"]["use_autocast"] = False
    raw["model"]["vocab_size"] = 256
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 2
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["bitlinear"]["codebook_size"] = 32
    raw["model"]["bitlinear"]["block_size"] = 16
    raw["model"]["engram"]["enabled"] = False
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["mamba_adapter"]["num_layers"] = 1
    raw["model"]["mamba_adapter"]["num_memory_tokens"] = 4
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["training"]["device"] = "cpu"
    raw["training"]["max_steps"] = 3
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 1
    raw["training"]["warmup_steps"] = 1
    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    raw["checkpoint"]["save_every_steps"] = 5
    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["run_name"] = "cb_no_engram_test"

    cfg = parse_train_config(raw)
    records = [{"text": f"sample story {i} for codebook ablation test " * 5} for i in range(20)]
    res = train_streaming(
        cfg, tokenizer_override=_TinyTokenizer(), records_override=records, verbose=False
    )

    summary = json.loads(res.summary_json_path.read_text(encoding="utf-8"))
    assert summary["param_counts"]["engram"] == 0
    assert summary["config"]["model"]["engram"]["enabled"] is False
    q_stats = summary["quantization_stats"]
    assert q_stats["mode"] == "codebook"
    assert q_stats["codebook_active_mean"] > 0
    assert q_stats["amortized_bits_per_param"] > q_stats["effective_bits_per_param"]


def test_compare_runs_loads_m2a_and_m2b_and_computes_ablation(tmp_path: Path) -> None:
    def _write_summary(
        name: str,
        mode: str,
        engram: bool,
        mean_l10: float,
        q_stats: dict | None,
    ) -> None:
        run_dir = tmp_path / name
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_name": name,
            "mean_loss_last_10": mean_l10,
            "final_loss": mean_l10,
            "mean_tokens_per_sec": 5000.0,
            "peak_vram_mb": 1995.0,
            "config": {
                "model": {
                    "bitlinear": {"mode": mode},
                    "engram": {"enabled": engram},
                }
            },
        }
        if q_stats is not None:
            payload["quantization_stats"] = q_stats
        (run_dir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")

    # M2A baseline without quantization_stats key (backwards-compat check)
    _write_summary("m2_local_158bit_baseline", "1.58bit", True, 5.6280, None)
    _write_summary(
        "m2b_codebook_05bit",
        "codebook",
        True,
        5.8000,
        {
            "mode": "codebook",
            "effective_bits_per_param": 0.50,
            "amortized_bits_per_param": 0.62,
            "codebook_size": 256,
            "codebook_active_mean": 240.5,
            "codebook_utilization_pct": 93.9,
        },
    )
    _write_summary(
        "m2b_codebook_05bit_no_engram",
        "codebook",
        False,
        6.1000,
        {
            "mode": "codebook",
            "effective_bits_per_param": 0.50,
            "amortized_bits_per_param": 0.62,
            "codebook_size": 256,
            "codebook_active_mean": 238.0,
            "codebook_utilization_pct": 93.0,
        },
    )

    rows = load_run_rows(tmp_path, baseline_name="m2_local_158bit_baseline")
    assert len(rows) == 3
    by_name = {r.run_name: r for r in rows}
    assert abs(by_name["m2_local_158bit_baseline"].delta_vs_baseline or 0.0) < 1e-9
    assert abs((by_name["m2b_codebook_05bit"].delta_vs_baseline or 0.0) - 0.1720) < 1e-6

    table = format_table(rows, markdown=True)
    assert "m2_local_158bit_baseline" in table
    assert "240.5/256 (93.9%)" in table
    assert "Engram-Gewinn = +0.3000 Loss" in table
