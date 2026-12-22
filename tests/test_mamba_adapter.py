"""Tests for MambaContextAdapter compression, gradient flow, and hard backend enforcement."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from src.model.mamba_adapter import MambaContextAdapter


def test_mamba_adapter_compresses_variable_context_lengths_and_flows_gradients() -> None:
    torch.manual_seed(0)
    adapter = MambaContextAdapter(
        hidden_size=64,
        num_layers=2,
        d_state=8,
        d_conv=4,
        expand=2,
        num_memory_tokens=8,
        backend="pytorch_ssm",
    )

    for ctx_len in (20, 48):
        x = torch.randn(2, ctx_len, 64, requires_grad=True)
        mem = adapter(x)
        assert mem.shape == (2, 8, 64)
        assert torch.isfinite(mem).all()

    adapter.zero_grad()
    x = torch.randn(2, 32, 64, requires_grad=True)
    mem = adapter(x)
    mem.pow(2).mean().backward()

    for name, param in adapter.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


@pytest.mark.skipif(
    importlib.util.find_spec("mamba_ssm") is not None,
    reason="Only verifies hard failure when mamba_ssm is not installed",
)
def test_mamba_ssm_missing_fails_hard_without_silent_fallback() -> None:
    with pytest.raises(RuntimeError, match="Refusing silent fallback"):
        MambaContextAdapter(hidden_size=64, backend="mamba_ssm")
