"""Tests for BitLinear (1.58-bit ternary and 1-bit binary) with STE & FP32 master weights."""

from __future__ import annotations

import pytest
import torch

from src.model.bitlinear import BitLinear


def test_bitlinear_158bit_ternary_codes_and_ste_gradients() -> None:
    torch.manual_seed(0)
    layer = BitLinear(64, 32, bias=False, mode="1.58bit")
    assert layer.weight.dtype == torch.float32

    codes, scale = layer.quantize_weight_codes(layer.weight)
    unique_vals = set(codes.unique().tolist())
    assert unique_vals.issubset({-1.0, 0.0, 1.0})
    assert scale.item() > 0.0

    x = torch.randn(2, 8, 64, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 8, 32)
    loss = y.pow(2).mean()
    loss.backward()

    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()
    assert layer.weight.grad.abs().sum().item() > 0.0
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0


def test_bitlinear_1bit_strict_binary_codes() -> None:
    torch.manual_seed(1)
    layer = BitLinear(32, 16, bias=True, mode="1bit")
    # Put an exact zero in weights to verify strict {-1, +1} without 0
    with torch.no_grad():
        layer.weight[0, 0] = 0.0

    codes, scale = layer.quantize_weight_codes(layer.weight)
    unique_vals = set(codes.unique().tolist())
    assert unique_vals == {-1.0, 1.0}
    assert scale.item() > 0.0

    x = torch.randn(2, 5, 32)
    y = layer(x)
    y.sum().backward()
    assert layer.weight.grad is not None and layer.weight.grad.abs().sum().item() > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 autocast test")
def test_bitlinear_fp32_master_weights_under_bf16_autocast() -> None:
    torch.manual_seed(2)
    layer = BitLinear(64, 64, mode="1.58bit").cuda()
    opt = torch.optim.AdamW(layer.parameters(), lr=1e-2)
    w_before = layer.weight.detach().clone()

    x = torch.randn(2, 16, 64, device="cuda")
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = layer(x)
        assert y.dtype == torch.bfloat16
        loss = y.float().pow(2).mean()

    loss.backward()
    opt.step()

    assert layer.weight.dtype == torch.float32
    assert not torch.equal(layer.weight, w_before)
