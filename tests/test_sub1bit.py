"""Unit tests for LowRankBitLinear and CodebookLinear (Milestone 2B Sub-1-Bit layers)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml

from src.config import ConfigValidationError, load_train_config, parse_train_config
from src.model.dummy_model import DummyQwenHybridModel
from src.model.sub1bit import CodebookLinear, LowRankBitLinear

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def test_lowrank_bitlinear_bitrates_and_ste_gradients() -> None:
    torch.manual_seed(0)
    lr05 = LowRankBitLinear(256, 256, target_bits=0.5)
    lr025 = LowRankBitLinear(256, 256, target_bits=0.25)

    assert 0.45 <= lr05.effective_bits_per_param() <= 0.50
    assert 0.22 <= lr025.effective_bits_per_param() <= 0.25
    assert lr05.weight_a.dtype == torch.float32
    assert lr05.weight_b.dtype == torch.float32

    x = torch.randn(2, 8, 256, requires_grad=True)
    y = lr05(x)
    assert y.shape == (2, 8, 256)
    y.pow(2).mean().backward()

    for p in (lr05.weight_a, lr05.weight_b, x):
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0


def test_codebook_linear_bitrates_ste_ema_and_commitment_loss() -> None:
    torch.manual_seed(1)
    cb05 = CodebookLinear(256, 256, codebook_size=256, block_size=16, commitment_weight=0.05)
    cb025 = CodebookLinear(256, 256, codebook_size=256, block_size=32, commitment_weight=0.05)

    assert abs(cb05.index_bits_per_param() - 0.50) < 1e-9
    assert abs(cb025.index_bits_per_param() - 0.25) < 1e-9
    assert cb05.amortized_bits_per_param() > cb05.index_bits_per_param()
    assert cb05.weight.dtype == torch.float32

    codebook_before = cb05.codebook.clone()
    x = torch.randn(2, 8, 256, requires_grad=True)
    y = cb05(x)
    assert y.shape == (2, 8, 256)
    assert cb05.last_active_codes > 0
    assert 0.0 < cb05.last_utilization_pct <= 100.0
    assert cb05.last_codebook_perplexity > 1.0

    # EMA must have updated codebook during training forward
    assert not torch.equal(cb05.codebook, codebook_before)

    aux = cb05.pop_commitment_loss()
    assert aux is not None and aux.item() >= 0.0
    assert cb05.pop_commitment_loss() is None  # Must be cleared to prevent graph retention

    (y.pow(2).mean() + aux).backward()
    assert cb05.weight.grad is not None
    assert torch.isfinite(cb05.weight.grad).all()
    assert cb05.weight.grad.abs().sum().item() > 0.0

    # In eval mode, codebook must NOT mutate
    cb05.eval()
    cb_eval_before = cb05.codebook.clone()
    with torch.no_grad():
        _ = cb05(x.detach())
    assert torch.equal(cb05.codebook, cb_eval_before)


def test_codebook_dead_code_reset_prevents_collapse() -> None:
    torch.manual_seed(7)
    cb = CodebookLinear(
        128,
        128,
        codebook_size=64,
        block_size=16,
        ema_decay=0.5,
        dead_code_threshold=0.5,
        commitment_weight=0.05,
    )
    # Deliberately collapse 50 of 64 codes far away with near-zero cluster mass
    with torch.no_grad():
        cb.codebook[:50].fill_(1000.0)
        cb.ema_cluster_size[:50].fill_(0.01)
        cb.ema_weight_sum[:50].fill_(10.0)

    x = torch.randn(2, 4, 128)
    _ = cb(x)
    assert cb.last_dead_code_resets >= 50
    assert cb.total_dead_code_resets >= 50
    # After reset, collapsed entries should be back near actual weight magnitudes (not 1000.0)
    assert cb.codebook[:50].abs().max().item() < 10.0

    # Next pass should show strong utilization recovery
    _ = cb(x)
    assert cb.last_active_codes >= 40


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 autocast test")
@pytest.mark.parametrize("kind", ["lowrank", "codebook"])
def test_sub1bit_fp32_master_weights_under_bf16_autocast(kind: str) -> None:
    torch.manual_seed(3)
    layer = (
        LowRankBitLinear(128, 128, target_bits=0.5).cuda()
        if kind == "lowrank"
        else CodebookLinear(128, 128, codebook_size=64, block_size=16, commitment_weight=0.05).cuda()
    )
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-2)
    x = torch.randn(2, 8, 128, device="cuda")

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = layer(x)
        assert y.dtype == torch.bfloat16
        loss = y.float().pow(2).mean()
        if isinstance(layer, CodebookLinear):
            aux = layer.pop_commitment_loss()
            assert aux is not None
            loss = loss + aux

    loss.backward()
    opt.step()

    for name, p in layer.named_parameters():
        assert p.dtype == torch.float32, f"Master weight '{name}' drifted from fp32 to {p.dtype}"


def test_all_seven_m2b_configs_validate_and_reject_missing_fields() -> None:
    m2b_files = sorted(CONFIGS_DIR.glob("m2b_*.yaml"))
    assert len(m2b_files) == 7

    for path in m2b_files:
        cfg = load_train_config(path)
        assert cfg.data.streaming is True
        assert cfg.checkpoint.save_total_limit == 2
        assert cfg.precision.master_dtype == "fp32"
        assert cfg.precision.autocast_dtype == "bf16"

    # Reject missing target_bits for lowrank_bitlinear
    raw_lr = yaml.safe_load((CONFIGS_DIR / "m2b_lowrank_05bit.yaml").read_text(encoding="utf-8"))
    bad_lr = copy.deepcopy(raw_lr)
    del bad_lr["model"]["bitlinear"]["target_bits"]
    with pytest.raises(ConfigValidationError, match="target_bits"):
        parse_train_config(bad_lr)

    # Reject missing commitment_weight for codebook
    raw_cb = yaml.safe_load((CONFIGS_DIR / "m2b_codebook_05bit.yaml").read_text(encoding="utf-8"))
    bad_cb = copy.deepcopy(raw_cb)
    del bad_cb["model"]["bitlinear"]["commitment_weight"]
    with pytest.raises(ConfigValidationError, match="commitment_weight"):
        parse_train_config(bad_cb)

    # Reject non-divisible block_size
    bad_bs = copy.deepcopy(raw_cb)
    bad_bs["model"]["bitlinear"]["block_size"] = 24
    with pytest.raises(ConfigValidationError, match="must divide"):
        parse_train_config(bad_bs)


def test_dummy_model_quantization_stats_for_sub1bit_modes() -> None:
    for fname, expected_bits in [
        ("m2b_lowrank_05bit.yaml", 0.49),
        ("m2b_lowrank_025bit.yaml", 0.24),
        ("m2b_codebook_05bit.yaml", 0.50),
        ("m2b_codebook_025bit.yaml", 0.25),
    ]:
        raw = yaml.safe_load((CONFIGS_DIR / fname).read_text(encoding="utf-8"))
        raw["model"]["vocab_size"] = 256  # Fast instantiation
        cfg = parse_train_config(raw)
        model = DummyQwenHybridModel(cfg.model)
        stats = model.quantization_stats()
        assert abs(float(stats["effective_bits_per_param"]) - expected_bits) < 0.02
