"""Tests for EngramTable deterministic multi-head N-gram hashing, causality, and gradients."""

from __future__ import annotations

import pytest
import torch

from src.model.engram import EngramTable


def test_engram_deterministic_hashing_and_shapes() -> None:
    torch.manual_seed(0)
    engram = EngramTable(
        hidden_size=64,
        table_size=256,
        ngram_orders=(2, 3),
        num_heads=4,
        head_dim=16,
        conv_kernel_size=4,
    )
    input_ids = torch.randint(0, 1000, (2, 12))
    idx1 = engram.compute_hash_indices(input_ids)
    idx2 = engram.compute_hash_indices(input_ids)

    assert idx1.shape == (2, 12, 8)  # 2 ngram orders * 4 heads
    assert torch.equal(idx1, idx2)
    assert idx1.min().item() >= 0
    assert idx1.max().item() < engram.num_tables * engram.table_size

    h = torch.randn(2, 12, 64, requires_grad=True)
    out = engram(h, input_ids)
    assert out.shape == (2, 12, 64)
    out.pow(2).mean().backward()

    for name, param in engram.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_engram_is_strictly_causal() -> None:
    """Modifying a future token must NOT change Engram outputs at earlier positions."""
    torch.manual_seed(42)
    engram = EngramTable(hidden_size=32, table_size=128, ngram_orders=(2, 3), num_heads=2, head_dim=8)
    engram.eval()

    ids_a = torch.tensor([[10, 20, 30, 40, 50, 60]])
    ids_b = torch.tensor([[10, 20, 30, 999, 888, 777]])
    h = torch.randn(1, 6, 32)

    with torch.no_grad():
        out_a = engram(h, ids_a)
        out_b = engram(h, ids_b)

    # Positions 0, 1, 2 must match identically despite tokens 3..5 changing
    assert torch.allclose(out_a[:, :3, :], out_b[:, :3, :], atol=1e-6)
    # Later positions must differ
    assert not torch.allclose(out_a[:, 3:, :], out_b[:, 3:, :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for cross-device hash test")
def test_engram_hash_identical_cpu_and_cuda() -> None:
    engram_cpu = EngramTable(hidden_size=32, table_size=512, ngram_orders=(2, 3), num_heads=4, head_dim=8)
    engram_gpu = EngramTable(hidden_size=32, table_size=512, ngram_orders=(2, 3), num_heads=4, head_dim=8).cuda()

    ids = torch.randint(0, 4096, (2, 16))
    idx_cpu = engram_cpu.compute_hash_indices(ids)
    idx_gpu = engram_gpu.compute_hash_indices(ids.cuda()).cpu()
    assert torch.equal(idx_cpu, idx_gpu)
