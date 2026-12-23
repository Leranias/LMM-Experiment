"""Tests for Milestone 3: ~100M standalone architecture, factorized embeddings, grad checkpointing, and fast resume."""

from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest
import torch
import yaml

from src.config import load_train_config, parse_train_config
from src.data.streaming import PackedWindowStream
from src.model import HybridBitMambaEngramModel
from src.training.trainer import train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_M3_CFG = ROOT_DIR / "configs" / "m3_100m_local_smoke.yaml"
COLAB_M3_CFG = ROOT_DIR / "configs" / "m3_100m_colab.yaml"


class _DecodableMockTokenizer:
    eos_token_id = 0

    def __len__(self) -> int:
        return 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(ord(ch) % 90) + 32 for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i == 0))


def test_m3_configs_validate_and_hit_100m_parameter_budget() -> None:
    local_cfg = load_train_config(LOCAL_M3_CFG)
    colab_cfg = load_train_config(COLAB_M3_CFG)

    for cfg in (local_cfg, colab_cfg):
        assert cfg.precision.master_dtype == "fp32"
        assert cfg.precision.autocast_dtype == "bf16"
        assert cfg.model.embed_dim == 256
        assert cfg.model.hidden_size == 768
        assert cfg.model.tie_word_embeddings is True
        assert cfg.model.bitlinear.mode == "lowrank_bitlinear"
        assert cfg.model.bitlinear.target_bits == 0.25
        assert cfg.data.dataset_name == "HuggingFaceFW/fineweb-edu"
        assert cfg.data.dataset_config == "sample-10BT"
        assert cfg.data.streaming is True
        assert cfg.training.gradient_checkpointing is True
        assert cfg.checkpoint.save_total_limit == 2

    assert local_cfg.model.mamba_adapter.backend == "pytorch_ssm"
    assert local_cfg.training.optimizer == "adamw"
    assert colab_cfg.model.mamba_adapter.backend == "mamba_ssm"
    assert colab_cfg.training.optimizer == "adamw8bit"
    assert colab_cfg.checkpoint.resume_from_checkpoint is True

    # Instantiate real 100M model on CPU meta/fp32 and verify exact parameter breakdown
    model = HybridBitMambaEngramModel(local_cfg.model)
    assert model.lm_head.weight is model.embed_tokens.weight
    assert model.embed_in_proj is not None and model.embed_out_proj is not None

    counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()
    assert 95_000_000 <= counts["total"] <= 105_000_000
    assert counts["embeddings_and_head"] < 42_000_000  # Factorized embeddings <= ~40%
    assert counts["bitlinear"] > 15_000_000            # Real 0.25-bit weight share
    assert counts["engram"] > 20_000_000               # Substantial Engram memory
    assert counts["mamba_adapter"] > 10_000_000        # Substantial Mamba context module
    assert int(q_stats["virtual_total_params"]) >= 195_000_000


def test_factorized_embeddings_and_gradient_checkpointing_match_gradients() -> None:
    raw = yaml.safe_load(LOCAL_M3_CFG.read_text(encoding="utf-8"))
    raw["model"]["vocab_size"] = 256
    raw["model"]["embed_dim"] = 32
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

    cfg = parse_train_config(raw)
    torch.manual_seed(0)
    m_plain = HybridBitMambaEngramModel(cfg.model)
    m_ckpt = HybridBitMambaEngramModel(cfg.model)
    m_ckpt.load_state_dict(m_plain.state_dict())
    m_ckpt.set_gradient_checkpointing(True)

    ctx = torch.randint(0, 256, (2, 8))
    tgt = torch.randint(0, 256, (2, 16))

    out_plain = m_plain(input_ids=tgt, context_ids=ctx, labels=tgt)
    out_plain["loss"].backward()

    out_ckpt = m_ckpt(input_ids=tgt, context_ids=ctx, labels=tgt)
    out_ckpt["loss"].backward()

    assert torch.allclose(out_plain["loss"], out_ckpt["loss"], atol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4), f"Grad mismatch on {n1}"


def test_packed_window_stream_calls_native_skip_on_iterable_dataset() -> None:
    class _SkippableRecords:
        def __init__(self, items: list[dict[str, str]]) -> None:
            self.items = items
            self.skipped_n: int | None = None

        def skip(self, n: int) -> "_SkippableRecords":
            self.skipped_n = n
            return _SkippableRecords(self.items[n:])

        def __iter__(self):
            return iter(self.items)

    base = _SkippableRecords([{"text": f"doc {i} " * 10} for i in range(30)])
    stream = PackedWindowStream(
        records=base,
        tokenizer=_DecodableMockTokenizer(),
        text_column="text",
        context_len=8,
        target_len=12,
        batch_size=1,
        skip_docs=5,
    )
    _ = stream.next_batch(torch.device("cpu"))
    assert base.skipped_n == 5
    assert stream.docs_consumed > 5


def test_two_phase_stop_at_step_and_resume_preserves_cosine_schedule(tmp_path: Path) -> None:
    raw = yaml.safe_load(LOCAL_M3_CFG.read_text(encoding="utf-8"))
    raw["precision"]["use_autocast"] = False
    raw["model"]["vocab_size"] = 256
    raw["model"]["embed_dim"] = 32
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
    raw["checkpoint"]["save_every_steps"] = 3
    raw["checkpoint"]["save_total_limit"] = 2
    raw["checkpoint"]["resume_from_checkpoint"] = False
    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["run_name"] = "m3_resume_test"
    raw["logging"]["log_every_steps"] = 1
    raw["generation"]["max_new_tokens"] = 6

    records = [{"text": f"Educational science article number {i} explaining physics. " * 4} for i in range(80)]
    tok = _DecodableMockTokenizer()

    # Phase 1: Stop early at step 3 of a 6-step cosine schedule
    cfg1 = parse_train_config(raw)
    res1 = train_streaming(
        cfg1, tokenizer_override=tok, records_override=records, stop_at_step=3, verbose=False
    )
    assert res1.start_step == 0
    assert res1.end_step == 3

    # Phase 2: Resume seamlessly from step 3 -> 6
    raw2 = copy.deepcopy(raw)
    raw2["checkpoint"]["resume_from_checkpoint"] = True
    cfg2 = parse_train_config(raw2)
    res2 = train_streaming(cfg2, tokenizer_override=tok, records_override=records, verbose=False)

    assert res2.start_step == 3
    assert res2.end_step == 6
    assert res2.max_checkpoints_on_disk <= 2

    with res2.metrics_csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["step"]) for r in rows] == [1, 2, 3, 4, 5, 6]
    # Verify cosine decay continued smoothly after step 3 (LR at step 6 < LR at step 3)
    assert float(rows[-1]["lr"]) < float(rows[2]["lr"])

    summary = json.loads(res2.summary_json_path.read_text(encoding="utf-8"))
    assert summary["last_step"] == 6
    assert summary["generated_samples"] is not None


def test_baseline_83m_config_matches_m3_hyperparams_and_memory_budget() -> None:
    from dataclasses import replace
    from src.config import ConfigValidationError
    from src.model.bitlinear import BitLinear
    from src.model.engram import EngramTable
    from src.model.sub1bit import CodebookLinear, LowRankBitLinear

    m3_cfg = load_train_config(COLAB_M3_CFG)
    base_cfg = load_train_config(ROOT_DIR / "configs" / "baseline_83m_colab.yaml")

    # Identical data, tokenizer, context window, and training schedule
    assert base_cfg.data == m3_cfg.data
    assert base_cfg.precision == m3_cfg.precision
    assert base_cfg.training.max_steps == m3_cfg.training.max_steps == 5000
    assert base_cfg.training.batch_size == m3_cfg.training.batch_size == 8
    assert base_cfg.training.grad_accum_steps == m3_cfg.training.grad_accum_steps == 4
    assert base_cfg.training.learning_rate == m3_cfg.training.learning_rate
    assert base_cfg.training.min_learning_rate == m3_cfg.training.min_learning_rate
    assert base_cfg.training.warmup_steps == m3_cfg.training.warmup_steps
    assert base_cfg.training.lr_schedule == m3_cfg.training.lr_schedule
    assert base_cfg.training.gradient_checkpointing is False
    assert base_cfg.checkpoint.save_total_limit == 2
    assert base_cfg.checkpoint.dir != m3_cfg.checkpoint.dir
    assert base_cfg.logging.run_name == "baseline_83m_bf16"

    # Quantization & Engram disabled
    assert base_cfg.model.bitlinear.enabled is False
    assert base_cfg.model.bitlinear.mode == "none"
    assert base_cfg.model.engram.enabled is False

    # Instantiate locally with parameter-equivalent pytorch_ssm to verify exact 83M / 166 MB budget
    dry_model_cfg = replace(
        base_cfg.model,
        mamba_adapter=replace(base_cfg.model.mamba_adapter, backend="pytorch_ssm"),
    )
    model = HybridBitMambaEngramModel(dry_model_cfg)
    for mod in model.modules():
        assert not isinstance(mod, (BitLinear, LowRankBitLinear, CodebookLinear, EngramTable))

    counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()
    assert 82_500_000 <= counts["total"] <= 83_500_000
    assert counts["engram"] == 0
    assert q_stats["mode"] == "fp_linear"
    assert q_stats["effective_bits_per_param"] == 16.0
    assert q_stats["virtual_total_params"] == counts["total"]

    # Reject contradictory enabled=true + mode="none"
    raw_bad = yaml.safe_load((ROOT_DIR / "configs" / "baseline_83m_colab.yaml").read_text(encoding="utf-8"))
    raw_bad["model"]["bitlinear"]["enabled"] = True
    with pytest.raises(ConfigValidationError, match="cannot be combined with mode='none'"):
        parse_train_config(raw_bad)


def test_edge_blocks_quant_mode_layer_assignment_effbits_and_forward_backward() -> None:
    from dataclasses import replace
    import math
    from src.config import ConfigValidationError
    from src.model.bitlinear import BitLinear
    from src.model.sub1bit import LowRankBitLinear

    m3_cfg = load_train_config(COLAB_M3_CFG)
    edge_cfg = load_train_config(ROOT_DIR / "configs" / "m3_100m_edge1bit_colab.yaml")

    # Exact parity on all training/data/architecture hyperparams except edge_blocks_quant_mode & paths
    assert edge_cfg.seed == m3_cfg.seed
    assert edge_cfg.precision == m3_cfg.precision
    assert edge_cfg.data == m3_cfg.data
    assert edge_cfg.training == m3_cfg.training
    assert edge_cfg.generation == m3_cfg.generation
    assert edge_cfg.model.engram == m3_cfg.model.engram
    assert edge_cfg.model.mamba_adapter == m3_cfg.model.mamba_adapter
    assert edge_cfg.model.bitlinear.mode == "lowrank_bitlinear"
    assert edge_cfg.model.bitlinear.target_bits == 0.25
    assert edge_cfg.model.bitlinear.edge_blocks_quant_mode == "bitlinear"
    assert edge_cfg.checkpoint.save_total_limit == 2
    assert edge_cfg.checkpoint.dir == "/content/drive/MyDrive/LMM_Experiment/checkpoints/m3_100m_edge1bit"
    assert edge_cfg.logging.output_dir == "/content/drive/MyDrive/LMM_Experiment/runs"
    assert edge_cfg.logging.run_name == "m3_100m_edge1bit"

    # Instantiate locally with parameter-equivalent pytorch_ssm to check every layer & exact EffBits
    dry_model_cfg = replace(
        edge_cfg.model,
        mamba_adapter=replace(edge_cfg.model.mamba_adapter, backend="pytorch_ssm"),
    )
    model = HybridBitMambaEngramModel(dry_model_cfg)

    for idx, block in enumerate(model.layers):
        linears = [
            block.attn.q_proj,
            block.attn.k_proj,
            block.attn.v_proj,
            block.attn.o_proj,
            block.mlp.gate_proj,
            block.mlp.up_proj,
            block.mlp.down_proj,
        ]
        if idx in (0, len(model.layers) - 1):
            for lin in linears:
                assert isinstance(lin, BitLinear) and lin.mode == "1.58bit"
        else:
            for lin in linears:
                assert isinstance(lin, LowRankBitLinear)

    q_stats = model.quantization_stats()
    assert q_stats["mode"] == "lowrank_bitlinear+edge_bitlinear"
    assert q_stats["bitlinear_layers"] == 14
    assert q_stats["lowrank_layers"] == 98
    expected_eff = (2.0 * math.log2(3.0) + 14.0 * 0.2491) / 16.0
    assert abs(float(q_stats["effective_bits_per_param"]) - expected_eff) < 0.002
    assert q_stats["effective_bits_per_param"] == q_stats["amortized_bits_per_param"]

    # Reject unknown edge_blocks_quant_mode
    raw_bad = yaml.safe_load((ROOT_DIR / "configs" / "m3_100m_edge1bit_colab.yaml").read_text(encoding="utf-8"))
    raw_bad["model"]["bitlinear"]["edge_blocks_quant_mode"] = "4bit"
    with pytest.raises(ConfigValidationError, match="edge_blocks_quant_mode"):
        parse_train_config(raw_bad)

    # Compact forward + backward pass verifying finite non-zero grads on both edge & inner blocks
    raw_small = yaml.safe_load((ROOT_DIR / "configs" / "m3_100m_edge1bit_colab.yaml").read_text(encoding="utf-8"))
    raw_small["model"]["vocab_size"] = 256
    raw_small["model"]["embed_dim"] = 32
    raw_small["model"]["hidden_size"] = 64
    raw_small["model"]["num_layers"] = 4
    raw_small["model"]["num_heads"] = 4
    raw_small["model"]["num_kv_heads"] = 2
    raw_small["model"]["intermediate_size"] = 128
    raw_small["model"]["max_seq_len"] = 64
    raw_small["model"]["engram"]["layer_indices"] = [1, 3]
    raw_small["model"]["engram"]["table_size"] = 64
    raw_small["model"]["engram"]["head_dim"] = 8
    raw_small["model"]["mamba_adapter"]["backend"] = "pytorch_ssm"
    raw_small["model"]["mamba_adapter"]["num_layers"] = 1
    raw_small["model"]["mamba_adapter"]["num_memory_tokens"] = 4
    raw_small["data"]["context_len"] = 8
    raw_small["data"]["target_len"] = 16

    small_cfg = parse_train_config(raw_small)
    small_model = HybridBitMambaEngramModel(small_cfg.model)
    ctx = torch.randint(0, 256, (2, 8))
    tgt = torch.randint(0, 256, (2, 16))
    out = small_model(input_ids=tgt, context_ids=ctx, labels=tgt)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # Edge blocks (0, 3) use BitLinear.weight; inner blocks (1, 2) use LowRankBitLinear.weight_a/b
    for idx in (0, 3):
        w = small_model.layers[idx].attn.q_proj.weight
        assert w.grad is not None and torch.isfinite(w.grad).all() and w.grad.abs().sum().item() > 0.0
    for idx in (1, 2):
        wa = small_model.layers[idx].attn.q_proj.weight_a
        wb = small_model.layers[idx].attn.q_proj.weight_b
        assert wa.grad is not None and torch.isfinite(wa.grad).all() and wa.grad.abs().sum().item() > 0.0
        assert wb.grad is not None and torch.isfinite(wb.grad).all() and wb.grad.abs().sum().item() > 0.0


def test_edge1bit_mid05bit_colab_config_parity_and_effbits() -> None:
    from dataclasses import replace

    edge025 = load_train_config(ROOT_DIR / "configs" / "m3_100m_edge1bit_colab.yaml")
    edge050 = load_train_config(ROOT_DIR / "configs" / "m3_100m_edge1bit_mid05bit_colab.yaml")

    assert edge050.seed == edge025.seed
    assert edge050.precision == edge025.precision
    assert edge050.data == edge025.data
    assert edge050.generation == edge025.generation
    assert edge050.model.engram == edge025.model.engram
    assert edge050.model.mamba_adapter == edge025.model.mamba_adapter
    assert edge050.model.bitlinear.mode == "lowrank_bitlinear"
    assert edge050.model.bitlinear.target_bits == 0.50
    assert edge050.model.bitlinear.edge_blocks_quant_mode == "bitlinear"
    assert edge050.training.gradient_checkpointing is False
    assert edge050.training.optimizer == "adamw_fused"
    assert edge050.training.use_liger_cross_entropy is True
    assert edge050.training.torch_compile is True
    assert edge050.training.batch_size == 16
    assert edge050.training.grad_accum_steps == 2
    assert (
        edge050.training.batch_size * edge050.training.grad_accum_steps
        == edge025.training.batch_size * edge025.training.grad_accum_steps
        == 32
    )
    assert edge050.training.max_steps == edge025.training.max_steps == 5000
    assert edge050.training.learning_rate == edge025.training.learning_rate
    assert edge050.training.min_learning_rate == edge025.training.min_learning_rate
    assert edge050.training.warmup_steps == edge025.training.warmup_steps
    assert edge050.training.lr_schedule == edge025.training.lr_schedule
    assert edge050.checkpoint.save_total_limit == 2
    assert edge050.checkpoint.dir == "/content/drive/MyDrive/LMM_Experiment/checkpoints/m3_100m_edge1bit_mid05bit"
    assert edge050.logging.output_dir == "/content/drive/MyDrive/LMM_Experiment/runs"
    assert edge050.logging.run_name == "m3_100m_edge1bit_mid05bit"

    dry_model_cfg = replace(
        edge050.model,
        mamba_adapter=replace(edge050.model.mamba_adapter, backend="pytorch_ssm"),
    )
    model = HybridBitMambaEngramModel(dry_model_cfg)
    q_stats = model.quantization_stats()
    assert q_stats["mode"] == "lowrank_bitlinear+edge_bitlinear"
    assert q_stats["bitlinear_layers"] == 14
    assert q_stats["lowrank_layers"] == 98
    assert 0.63 <= float(q_stats["effective_bits_per_param"]) <= 0.64
    assert q_stats["effective_bits_per_param"] == q_stats["amortized_bits_per_param"]
