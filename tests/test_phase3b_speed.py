"""Unit & integration tests for Phase 3B L4 Speed Optimizations (Tier 1 + Tier 2 + Profiler)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.config import ConfigValidationError, load_train_config, parse_train_config
from src.model import (
    BitLinear,
    ChunkedLinearCrossEntropyFn,
    DummyQwenHybridModel,
    EngramTable,
    Int8TernaryLinearFn,
    LowRankBitLinear,
    chunked_linear_cross_entropy,
    resolve_chunked_ce_chunk_size,
    should_use_int8_mm,
)
from scripts.profile_l4 import build_arg_parser, run_profile

ROOT_DIR = Path(__file__).resolve().parent.parent
P3_FAST_CFG = ROOT_DIR / "configs" / "p3_1b_l4_fast.yaml"
TIER1_CFG = ROOT_DIR / "configs" / "p3b_1b_l4_tier1.yaml"
TIER2_CFG = ROOT_DIR / "configs" / "p3b_1b_l4_tier2.yaml"


def _build_small_p3b_raw(
    *,
    device: str = "cpu",
    rank_align: int | None = None,
    skip_redundant_double_norm: bool = False,
    selective_int8_mm: bool = False,
    use_chunked_ce: bool = False,
    chunk_size: int | str = 32,
    grad_ckpt: bool = False,
    ckpt_ratio: float = 1.0,
    compile_mode: str = "default",
    torch_compile: bool = False,
    num_layers: int = 8,
    engram_layers: list[int] | None = None,
) -> dict:
    raw = yaml.safe_load(P3_FAST_CFG.read_text(encoding="utf-8"))
    raw["precision"]["master_dtype"] = "bf16" if device.startswith("cuda") else "fp32"
    raw["precision"]["use_autocast"] = device.startswith("cuda")
    raw["precision"]["stochastic_rounding"] = device.startswith("cuda")
    raw["precision"]["optimizer_state_dtype"] = "int8" if device.startswith("cuda") else "fp32"
    raw["precision"]["optimizer_state_stochastic_rounding"] = device.startswith("cuda")
    raw["model"]["vocab_size"] = 256
    raw["model"]["embed_dim"] = 32
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = num_layers
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["mla"] = {
        "num_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": 32,
        "qk_nope_head_dim": 12,
        "qk_rope_head_dim": 4,
        "v_head_dim": 16,
    }
    raw["model"]["bitlinear"]["rank_align"] = rank_align
    raw["model"]["bitlinear"]["skip_redundant_double_norm"] = skip_redundant_double_norm
    raw["model"]["bitlinear"]["selective_int8_mm"] = selective_int8_mm
    raw["model"]["engram"]["layer_indices"] = engram_layers if engram_layers is not None else [1, 3, 5, 7]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["training"]["device"] = device
    raw["training"]["optimizer"] = "adamw_fused" if device.startswith("cuda") else "adamw"
    raw["training"]["gradient_checkpointing"] = grad_ckpt
    raw["training"]["gradient_checkpointing_ratio"] = ckpt_ratio
    raw["training"]["use_liger_cross_entropy"] = False
    raw["training"]["use_chunked_cross_entropy"] = use_chunked_ce
    raw["training"]["chunked_ce_chunk_size"] = chunk_size
    raw["training"]["torch_compile"] = torch_compile
    raw["training"]["compile_mode"] = compile_mode
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 2
    raw["training"]["max_steps"] = 4
    return raw


# ---------------------------------------------------------------------------
# 1. ChunkedLinearCrossEntropy: parity, ignore_index, all-ignored chunk, 0 graph breaks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ignore_index", [-100, 0])
@pytest.mark.parametrize("use_bias", [False, True])
def test_chunked_linear_ce_parity_and_ignore_index(ignore_index: int, use_bias: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(7)

    bsz, seq_len, dim, vocab = 4, 24, 64, 512
    h_ref = torch.randn((bsz, seq_len, dim), device=device, dtype=dtype, requires_grad=True)
    w_ref = torch.randn((vocab, dim), device=device, dtype=dtype, requires_grad=True)
    b_ref = torch.randn((vocab,), device=device, dtype=dtype, requires_grad=True) if use_bias else None

    h_chk = h_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    b_chk = b_ref.detach().clone().requires_grad_(True) if use_bias else None

    labels = torch.randint(1, vocab, (bsz, seq_len), device=device, dtype=torch.long)
    # Make an entire chunk all-ignored (first 16 tokens) plus scattered ignores
    labels[0, :16] = ignore_index
    labels[1, 3:7] = ignore_index
    labels[3, -4:] = ignore_index

    logits_ref = F.linear(h_ref, w_ref, b_ref).float()
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, vocab), labels.reshape(-1), ignore_index=ignore_index)
    loss_ref.backward()

    loss_chk = chunked_linear_cross_entropy(
        h_chk,
        w_chk,
        labels,
        chunk_size=16,
        ignore_index=ignore_index,
        bias=b_chk,
    )
    loss_chk.backward()

    assert loss_chk.dtype == torch.float32
    atol_loss = 1e-4 if dtype == torch.bfloat16 else 1e-6
    atol_grad = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(loss_chk, loss_ref, rtol=1e-4, atol=atol_loss)
    torch.testing.assert_close(h_chk.grad, h_ref.grad, rtol=1e-2, atol=atol_grad)
    torch.testing.assert_close(w_chk.grad, w_ref.grad, rtol=1e-2, atol=atol_grad)
    if use_bias:
        assert b_chk is not None and b_ref is not None
        torch.testing.assert_close(b_chk.grad, b_ref.grad, rtol=1e-2, atol=atol_grad)


def test_chunked_linear_ce_all_ignored_returns_zero_loss_and_zero_grads() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h = torch.randn((2, 10, 32), device=device, requires_grad=True)
    w = torch.randn((128, 32), device=device, requires_grad=True)
    labels = torch.full((2, 10), -100, device=device, dtype=torch.long)

    loss = chunked_linear_cross_entropy(h, w, labels, chunk_size=8, ignore_index=-100)
    loss.backward()

    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0
    assert h.grad is not None and torch.all(h.grad == 0)
    assert w.grad is not None and torch.all(w.grad == 0)


def test_chunked_linear_ce_zero_dynamo_graph_breaks() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    h = torch.randn((2, 32, 32), device=device, dtype=dtype, requires_grad=True)
    w = torch.randn((256, 32), device=device, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, 256, (2, 32), device=device, dtype=torch.long)

    def _fn(x: torch.Tensor, wt: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return chunked_linear_cross_entropy(x, wt, y, chunk_size=16, ignore_index=-100)

    torch._dynamo.reset()
    exp = torch._dynamo.explain(_fn)(h, w, labels)
    torch._dynamo.reset()

    assert exp.graph_break_count == 0, f"Unexpected graph breaks: {exp.break_reasons}"
    assert exp.graph_count == 1
    assert ChunkedLinearCrossEntropyFn is not None

    # Also verify chunk_size="auto" produces 0 graph breaks
    def _fn_auto(x: torch.Tensor, wt: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return chunked_linear_cross_entropy(x, wt, y, chunk_size="auto", ignore_index=-100)

    torch._dynamo.reset()
    exp_auto = torch._dynamo.explain(_fn_auto)(h, w, labels)
    torch._dynamo.reset()
    assert exp_auto.graph_break_count == 0, f"Unexpected graph breaks for auto: {exp_auto.break_reasons}"
    assert exp_auto.graph_count == 1


@pytest.mark.parametrize("chunk_size", [16, 64, 512, 2048, 4096, "auto"])
@pytest.mark.parametrize("ignore_index", [-100, 0])
@pytest.mark.parametrize("use_bias", [False, True])
def test_chunked_linear_ce_fused_cuda_parity_across_chunk_sizes(
    chunk_size: int | str,
    ignore_index: int,
    use_bias: bool,
) -> None:
    """Verify exact FP32 CE parity (loss, grad_h, grad_w, grad_b <= 1e-3) across chunk sizes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(2026)

    n_tokens, dim, vocab = 2100, 64, 512
    h_base = torch.randn((n_tokens, dim), device=device, dtype=dtype)
    w_base = torch.randn((vocab, dim), device=device, dtype=dtype) * 0.05
    b_base = torch.randn((vocab,), device=device, dtype=dtype) * 0.05

    labels = torch.randint(1, vocab, (n_tokens,), device=device, dtype=torch.long)
    labels[:32] = ignore_index
    labels[500:520] = ignore_index
    labels[-8:] = ignore_index

    h_ref = h_base.clone().requires_grad_(True)
    w_ref = w_base.clone().requires_grad_(True)
    b_ref = b_base.clone().requires_grad_(True) if use_bias else None
    loss_ref = F.cross_entropy(F.linear(h_ref, w_ref, b_ref).float(), labels, ignore_index=ignore_index)
    (loss_ref * 0.5).backward()

    h_chk = h_base.clone().requires_grad_(True)
    w_chk = w_base.clone().requires_grad_(True)
    b_chk = b_base.clone().requires_grad_(True) if use_bias else None
    loss_chk = chunked_linear_cross_entropy(
        h_chk,
        w_chk,
        labels,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        bias=b_chk,
    )
    (loss_chk * 0.5).backward()

    assert loss_chk.dtype == torch.float32
    torch.testing.assert_close(loss_chk, loss_ref, rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(h_chk.grad, h_ref.grad, rtol=1e-2, atol=1e-3)
    torch.testing.assert_close(w_chk.grad, w_ref.grad, rtol=1e-2, atol=1e-3)
    if use_bias:
        assert b_chk is not None and b_ref is not None
        torch.testing.assert_close(b_chk.grad, b_ref.grad, rtol=1e-2, atol=1e-3)


def test_chunked_linear_ce_edge_cases_needs_grad_odd_vocab_and_bf16_all_ignored() -> None:
    """Verify BF16 all-ignored (with bias), partial needs_input_grad, odd V, and empty N=0."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(99)

    # 1. All-ignored on BF16 CUDA with bias -> exact 0 loss, 0 grads, zero NaN
    h_ign = torch.randn((32, 32), device=device, dtype=dtype, requires_grad=True)
    w_ign = torch.randn((256, 32), device=device, dtype=dtype, requires_grad=True)
    b_ign = torch.randn((256,), device=device, dtype=dtype, requires_grad=True)
    y_ign = torch.full((32,), -100, device=device, dtype=torch.long)
    loss_ign = chunked_linear_cross_entropy(h_ign, w_ign, y_ign, chunk_size=16, ignore_index=-100, bias=b_ign)
    loss_ign.backward()
    assert torch.isfinite(loss_ign) and float(loss_ign.item()) == 0.0
    assert h_ign.grad is not None and torch.all(h_ign.grad == 0)
    assert w_ign.grad is not None and torch.all(w_ign.grad == 0)
    assert b_ign.grad is not None and torch.all(b_ign.grad == 0)

    # 2. All needs_input_grad subsets (including no-grad forward-only) + odd unaligned vocab sizes
    for vocab in (1, 7, 129):
        h0 = torch.randn((20, 16), device=device, dtype=dtype)
        w0 = torch.randn((vocab, 16), device=device, dtype=dtype) * 0.05
        b0 = torch.randn((vocab,), device=device, dtype=dtype) * 0.05
        y0 = torch.randint(0, vocab, (20,), device=device, dtype=torch.long)
        ref_loss = F.cross_entropy(F.linear(h0, w0, b0).float(), y0)

        for req_h, req_w, req_b in (
            (False, False, False),
            (True, False, False),
            (False, True, False),
            (False, False, True),
        ):
            hi = h0.clone().requires_grad_(req_h)
            wi = w0.clone().requires_grad_(req_w)
            bi = b0.clone().requires_grad_(req_b)
            loss_i = chunked_linear_cross_entropy(hi, wi, y0, chunk_size=8, bias=bi)
            torch.testing.assert_close(loss_i, ref_loss, rtol=1e-4, atol=1e-3)
            if req_h or req_w or req_b:
                loss_i.backward()
                assert (hi.grad is not None) == req_h
                assert (wi.grad is not None) == req_w
                assert (bi.grad is not None) == req_b

    # 3. Empty batch N=0
    h_empty = torch.empty((0, 16), device=device, dtype=dtype, requires_grad=True)
    w_empty = torch.randn((64, 16), device=device, dtype=dtype, requires_grad=True)
    y_empty = torch.empty((0,), device=device, dtype=torch.long)
    loss_empty = chunked_linear_cross_entropy(h_empty, w_empty, y_empty, chunk_size=16)
    loss_empty.backward()
    assert float(loss_empty.item()) == 0.0
    assert h_empty.grad is not None and h_empty.grad.shape == (0, 16)
    assert w_empty.grad is not None and torch.all(w_empty.grad == 0)


def test_chunked_ce_auto_chunk_size_tiers_config_and_checkpoint_compat() -> None:
    """Verify 'auto' VRAM-tier chunk sizing, YAML validation, and 100% state_dict parity."""
    gib = 1024**3
    cu_dev = torch.device("cuda")
    v_qwen = 151936

    # A100-80GB / Blackwell-96GB -> 4096 (<= 1.5 GiB fused BF16 transient buffer)
    assert (
        resolve_chunked_ce_chunk_size(
            "auto",
            n_tokens=12272,
            vocab_size=v_qwen,
            device=cu_dev,
            fused_inplace=True,
            total_memory_bytes=80 * gib,
            available_memory_bytes=35 * gib,
        )
        == 4096
    )
    # L4-24GB / RTX 5090-32GB -> 2048
    assert (
        resolve_chunked_ce_chunk_size(
            "auto",
            n_tokens=12272,
            vocab_size=v_qwen,
            device=cu_dev,
            fused_inplace=True,
            total_memory_bytes=24 * gib,
            available_memory_bytes=12 * gib,
        )
        == 2048
    )
    # RTX 3060-12GB -> 1024
    assert (
        resolve_chunked_ce_chunk_size(
            "auto",
            n_tokens=12272,
            vocab_size=v_qwen,
            device=cu_dev,
            fused_inplace=True,
            total_memory_bytes=12 * gib,
            available_memory_bytes=6 * gib,
        )
        == 1024
    )
    # Tight free VRAM dynamically steps down safely instead of OOMing
    assert (
        resolve_chunked_ce_chunk_size(
            "auto",
            n_tokens=12272,
            vocab_size=v_qwen,
            device=cu_dev,
            fused_inplace=True,
            total_memory_bytes=12 * gib,
            available_memory_bytes=int(0.7 * gib),
        )
        == 512
    )
    # Capped cleanly to n_tokens
    assert (
        resolve_chunked_ce_chunk_size(
            "auto",
            n_tokens=300,
            vocab_size=v_qwen,
            device=cu_dev,
            fused_inplace=True,
            total_memory_bytes=80 * gib,
            available_memory_bytes=40 * gib,
        )
        == 300
    )
    # Explicit int passthrough & invalid rejections
    assert (
        resolve_chunked_ce_chunk_size(2048, n_tokens=12272, vocab_size=v_qwen, device=cu_dev)
        == 2048
    )
    with pytest.raises(ValueError):
        resolve_chunked_ce_chunk_size("invalid", n_tokens=64, vocab_size=256, device=cu_dev)
    with pytest.raises(ValueError):
        resolve_chunked_ce_chunk_size(True, n_tokens=64, vocab_size=256, device=cu_dev)

    # Config parsing + DummyQwenHybridModel setter accept both int >= 16 and "auto"
    raw_auto = _build_small_p3b_raw(use_chunked_ce=True, chunk_size="auto", num_layers=2, engram_layers=[1])
    cfg_auto = parse_train_config(raw_auto)
    assert cfg_auto.training.chunked_ce_chunk_size == "auto"

    raw_int = _build_small_p3b_raw(use_chunked_ce=True, chunk_size=2048, num_layers=2, engram_layers=[1])
    cfg_int = parse_train_config(raw_int)
    assert cfg_int.training.chunked_ce_chunk_size == 2048

    for bad_csz in (8, "fast", True):
        raw_bad = _build_small_p3b_raw(use_chunked_ce=True, chunk_size=bad_csz, num_layers=2, engram_layers=[1])
        with pytest.raises(ConfigValidationError):
            parse_train_config(raw_bad)

    # State_dict keys & weight shapes/dtypes are 100% identical across chunk_size=512 vs "auto"
    torch.manual_seed(11)
    m_512 = DummyQwenHybridModel(cfg_int.model)
    m_512.set_chunked_cross_entropy(True, chunk_size=512)
    m_auto = DummyQwenHybridModel(cfg_auto.model)
    m_auto.set_chunked_cross_entropy(True, chunk_size="auto")
    m_auto.load_state_dict(m_512.state_dict())
    assert list(m_512.state_dict().keys()) == list(m_auto.state_dict().keys())
    with pytest.raises(ValueError):
        m_auto.set_chunked_cross_entropy(True, chunk_size="bad")
    with pytest.raises(ValueError):
        m_auto.set_chunked_cross_entropy(True, chunk_size=8)


# ---------------------------------------------------------------------------
# 2. rank_align: 64 exact ranks & legacy rank_align=None compatibility
# ---------------------------------------------------------------------------
def test_lowrank_rank_align_exact_l4_shapes_and_legacy_parity() -> None:
    shapes_and_expected = [
        # (in_f, out_f, legacy_r, aligned64_r)
        (2048, 6656, 553, 576),
        (6656, 2048, 553, 576),
        (2048, 2048, 361, 384),
        (2048, 1280, 278, 256),
        (1280, 2048, 278, 256),
        (512, 3584, 158, 128),
        (2048, 512, 144, 128),
    ]
    for in_f, out_f, legacy_r, aligned_r in shapes_and_expected:
        with torch.device("meta"):
            m_legacy = LowRankBitLinear(in_f, out_f, target_bits=0.56, rank_align=None)
            m_aligned = LowRankBitLinear(in_f, out_f, target_bits=0.56, rank_align=64)
        assert m_legacy.rank == legacy_r
        assert m_aligned.rank == aligned_r
        assert m_aligned.rank % 64 == 0

    # Invalid rank_align values must fail loudly
    with pytest.raises(ValueError):
        LowRankBitLinear(64, 64, target_bits=0.56, rank_align=7)
    with pytest.raises(ValueError):
        LowRankBitLinear(64, 64, target_bits=0.56, rank_align=0)


# ---------------------------------------------------------------------------
# 3. skip_redundant_double_norm placement verification
# ---------------------------------------------------------------------------
def test_skip_redundant_double_norm_exact_placement() -> None:
    cfg_default = parse_train_config(_build_small_p3b_raw(skip_redundant_double_norm=False, num_layers=4, engram_layers=[1, 3]))
    cfg_nodbl = parse_train_config(_build_small_p3b_raw(skip_redundant_double_norm=True, num_layers=4, engram_layers=[1, 3]))

    with torch.device("meta"):
        m_default = DummyQwenHybridModel(cfg_default.model)
        m_nodbl = DummyQwenHybridModel(cfg_nodbl.model)

    def _input_norm_of(mod: nn.Module) -> nn.Module | None:
        if isinstance(mod, BitLinear):
            return mod.norm
        if isinstance(mod, LowRankBitLinear):
            return mod.in_norm
        raise AssertionError(f"Unexpected module type: {type(mod)}")

    # Default must keep ALL input norms
    for layer in m_default.layers:
        for proj in (
            layer.attn.w_dq,
            layer.attn.w_dkv,
            layer.attn.w_uq,
            layer.attn.w_ukv,
            layer.attn.w_o,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            assert _input_norm_of(proj) is not None

    # skip_redundant_double_norm=True must skip ONLY projections preceded by RMSNorm
    for layer in m_nodbl.layers:
        for skipped in (
            layer.attn.w_dq,
            layer.attn.w_dkv,
            layer.attn.w_uq,
            layer.attn.w_ukv,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
        ):
            assert _input_norm_of(skipped) is None
            if isinstance(skipped, LowRankBitLinear):
                assert skipped.mid_norm is not None
        # w_o and down_proj are NOT immediately preceded by RMSNorm -> MUST keep their input norm!
        for kept in (layer.attn.w_o, layer.mlp.down_proj):
            assert _input_norm_of(kept) is not None


# ---------------------------------------------------------------------------
# 4. selective_int8_mm: gating, numerical parity, M<=16 fallback, 0 graph breaks
# ---------------------------------------------------------------------------
def test_should_use_int8_mm_gating_rules() -> None:
    # Eligible narrowing / square 8-aligned shapes (K >= 512 and K >= N/2)
    assert should_use_int8_mm(2048, 576) is True
    assert should_use_int8_mm(6656, 576) is True
    assert should_use_int8_mm(6656, 2048) is True
    assert should_use_int8_mm(2048, 2048) is True
    assert should_use_int8_mm(512, 128) is True
    assert should_use_int8_mm(2048, 128) is True

    # Excluded wide-output / unaligned / small shapes
    assert should_use_int8_mm(576, 6656) is False   # LR MLP B (wide output -> int32 HBM wall)
    assert should_use_int8_mm(128, 3584) is False   # LR w_ukv B
    assert should_use_int8_mm(2048, 6656) is False  # Edge MLP gate/up (K < N/2)
    assert should_use_int8_mm(2048, 553) is False   # Odd unaligned rank
    assert should_use_int8_mm(256, 256) is False    # K < 512


@pytest.mark.parametrize("mode", ["1.58bit", "1bit"])
def test_int8_ternary_linear_parity_and_small_m_fallback(mode: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(19)

    in_f, out_f = 512, 256
    bl_ref = BitLinear(in_f, out_f, mode=mode, use_int8_mm=False).to(device=device, dtype=dtype)
    bl_i8 = BitLinear(in_f, out_f, mode=mode, use_int8_mm=True).to(device=device, dtype=dtype)
    bl_i8.load_state_dict(bl_ref.state_dict())

    # Large M (> 16) exercises torch._int_mm on CUDA; small M (<= 16, e.g. decode M=1) exercises BF16 fallback
    for batch_shape in ((2, 32, in_f), (1, 1, in_f)):
        x_ref = torch.randn(batch_shape, device=device, dtype=dtype, requires_grad=True)
        x_i8 = x_ref.detach().clone().requires_grad_(True)
        bl_ref.zero_grad(set_to_none=True)
        bl_i8.zero_grad(set_to_none=True)

        y_ref = bl_ref(x_ref)
        y_i8 = bl_i8(x_i8)
        target_dir = torch.randn_like(y_ref)
        (y_ref * target_dir).mean().backward()
        (y_i8 * target_dir).mean().backward()

        tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(y_i8, y_ref, rtol=2e-2, atol=tol)
        torch.testing.assert_close(x_i8.grad, x_ref.grad, rtol=2e-2, atol=tol)
        torch.testing.assert_close(bl_i8.weight.grad, bl_ref.weight.grad, rtol=3e-2, atol=tol)
        for name, a, b in (
            ("y", y_i8, y_ref),
            ("dx", x_i8.grad, x_ref.grad),
            ("dw", bl_i8.weight.grad, bl_ref.weight.grad),
        ):
            assert a is not None and b is not None
            rel_l2 = (a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-8)
            assert float(rel_l2.item()) < 1e-2, f"{name} rel_L2={float(rel_l2.item()):.5f} >= 1e-2"


def test_int8_ternary_linear_fn_zero_dynamo_graph_breaks() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    x = torch.randn((32, 512), device=device, dtype=dtype, requires_grad=True)
    w = torch.randn((256, 512), device=device, dtype=dtype, requires_grad=True)

    def _fn(inp: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
        return Int8TernaryLinearFn.apply(inp, wt, None, 1e-5, False)

    torch._dynamo.reset()
    exp = torch._dynamo.explain(_fn)(x, w)
    torch._dynamo.reset()

    assert exp.graph_break_count == 0, f"Unexpected graph breaks: {exp.break_reasons}"
    assert exp.graph_count == 1


# ---------------------------------------------------------------------------
# 5. Engram-priority Selective Checkpointing + Regional Compile + return_logits=False
# ---------------------------------------------------------------------------
def test_engram_priority_selective_checkpointing_indices() -> None:
    # 28-layer topology matching p3_1b_l4_fast.yaml on meta device
    cfg = load_train_config(P3_FAST_CFG)
    with torch.device("meta"):
        model = DummyQwenHybridModel(cfg.model)

    engram_set = set(cfg.model.engram.layer_indices)  # {3, 7, 11, 15, 19, 23, 27}
    assert len(engram_set) == 7

    off = model.set_gradient_checkpointing(False, ratio=0.5)
    assert off == set()

    full = model.set_gradient_checkpointing(True, ratio=1.0)
    assert full == set(range(28))

    half = model.set_gradient_checkpointing(True, ratio=0.5)
    assert len(half) == 14
    assert engram_set.issubset(half)

    quarter = model.set_gradient_checkpointing(True, ratio=0.25)
    assert len(quarter) == 7
    assert quarter == engram_set


def test_regional_compile_clean_state_dict_eager_generate_and_return_logits_false() -> None:
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    cfg = parse_train_config(
        _build_small_p3b_raw(
            device=device_str,
            use_chunked_ce=False,
            grad_ckpt=True,
            ckpt_ratio=0.5,
            num_layers=4,
            engram_layers=[1, 3],
        )
    )
    torch.manual_seed(31)
    model = DummyQwenHybridModel(cfg.model).to(device)
    if cfg.precision.torch_master_dtype() != torch.float32:
        for p in model.parameters():
            p.data = p.data.to(cfg.precision.torch_master_dtype())

    model.set_gradient_checkpointing(True, ratio=0.5)
    # Use eager backend so test works fast on Windows without Triton while exercising regional dispatchers
    model.enable_regional_compile(dynamic=False, backend="eager")

    # Verify clean state_dict keys (zero _orig_mod. prefix)
    keys = list(model.state_dict().keys())
    assert len(keys) > 0
    assert not any("_orig_mod." in k for k in keys)

    ctx = torch.randint(0, cfg.model.vocab_size, (2, 8), device=device)
    tgt = torch.randint(0, cfg.model.vocab_size, (2, 16), device=device)
    model.train()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.precision.use_autocast):
        out = model(input_ids=tgt, context_ids=ctx, labels=tgt, return_logits=False)
    assert "logits" not in out
    assert "loss" in out and torch.isfinite(out["loss"])
    out["loss"].backward()

    # Eager autoregressive generate() must still work cleanly after enable_regional_compile()
    prompt = torch.randint(0, cfg.model.vocab_size, (1, 6), device=device)
    gen_ids = model.generate(
        prompt_ids=prompt,
        max_new_tokens=4,
        temperature=0.0,
        autocast_dtype=torch.bfloat16 if cfg.precision.use_autocast else None,
    )
    assert gen_ids.shape == (1, 10)


# ---------------------------------------------------------------------------
# 6. Hoisted Engram hash bit-exact parity
# ---------------------------------------------------------------------------
def test_hoisted_engram_hash_bit_exact_parity() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(55)
    eg = EngramTable(hidden_size=64, table_size=64, ngram_orders=(2, 3), num_heads=4, head_dim=8).to(device)
    x = torch.randn((2, 16, 64), device=device)
    ids = torch.randint(0, 256, (2, 16), device=device)

    precomp = eg.compute_hash_indices(ids)
    out_direct = eg(x, ids)
    out_hoisted = eg(x, ids, precomputed_indices=precomp)
    assert torch.equal(out_direct, out_hoisted)


# ---------------------------------------------------------------------------
# 7. Meta-device validation of Tier 1 / Tier 2 configs + ALL existing configs
# ---------------------------------------------------------------------------
def test_tier1_tier2_meta_validation_and_existing_configs_intact() -> None:
    # 1. Verify ALL versioned YAML configs still parse cleanly (zero regressions)
    all_yamls = sorted((ROOT_DIR / "configs").glob("*.yaml"))
    assert len(all_yamls) >= 5
    for ypath in all_yamls:
        raw = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        if "data" in raw:
            cfg_any = parse_train_config(raw)
            assert cfg_any.data.streaming is True
            assert 1 <= cfg_any.checkpoint.save_total_limit <= 2

    # 2. Verify Tier 1 & Tier 2 exact contracts on meta device
    t1 = load_train_config(TIER1_CFG)
    t2 = load_train_config(TIER2_CFG)

    assert t1.checkpoint.save_total_limit == 2
    assert t1.data.streaming is True
    assert t1.training.use_liger_cross_entropy is False
    assert t1.training.use_chunked_cross_entropy is True
    assert t1.training.chunked_ce_chunk_size == 512
    assert t1.training.compile_mode == "regional"
    assert t1.training.gradient_checkpointing_ratio == pytest.approx(0.5)
    assert t1.model.bitlinear.rank_align is None
    assert t1.model.bitlinear.skip_redundant_double_norm is False
    assert t1.model.bitlinear.selective_int8_mm is False

    assert t2.checkpoint.save_total_limit == 2
    assert t2.data.streaming is True
    assert t2.training.use_liger_cross_entropy is False
    assert t2.training.use_chunked_cross_entropy is True
    assert t2.training.chunked_ce_chunk_size == 512
    assert t2.training.compile_mode == "regional"
    assert t2.training.gradient_checkpointing_ratio == pytest.approx(0.25)
    assert t2.model.bitlinear.rank_align == 64
    assert t2.model.bitlinear.skip_redundant_double_norm is True
    assert t2.model.bitlinear.selective_int8_mm is True

    with torch.device("meta"):
        m1 = DummyQwenHybridModel(t1.model)
        m2 = DummyQwenHybridModel(t2.model)

    # Verify Tier 1 keeps exact legacy ranks and Tier 2 has exact 64-aligned ranks
    inner_t1 = m1.layers[1]
    inner_t2 = m2.layers[1]
    assert inner_t1.mlp.gate_proj.rank == 553
    assert inner_t1.attn.w_o.rank == 361
    assert inner_t2.mlp.gate_proj.rank == 576
    assert inner_t2.attn.w_o.rank == 384
    assert inner_t2.attn.w_dq.rank == 256
    assert inner_t2.attn.w_ukv.rank == 128
    assert inner_t2.attn.w_dkv.rank == 128
    assert all(
        mod.rank % 64 == 0
        for mod in m2.modules()
        if isinstance(mod, LowRankBitLinear)
    )

    # 3. ConfigValidationError checks
    bad_ce = yaml.safe_load(TIER1_CFG.read_text(encoding="utf-8"))
    bad_ce["training"]["use_liger_cross_entropy"] = True
    bad_ce["training"]["use_chunked_cross_entropy"] = True
    with pytest.raises(ConfigValidationError):
        parse_train_config(bad_ce)

    bad_align = yaml.safe_load(TIER2_CFG.read_text(encoding="utf-8"))
    bad_align["model"]["bitlinear"]["rank_align"] = 12
    with pytest.raises(ConfigValidationError):
        parse_train_config(bad_align)

    bad_ratio = yaml.safe_load(TIER1_CFG.read_text(encoding="utf-8"))
    bad_ratio["training"]["gradient_checkpointing_ratio"] = 0.0
    with pytest.raises(ConfigValidationError):
        parse_train_config(bad_ratio)

    bad_cm = yaml.safe_load(TIER1_CFG.read_text(encoding="utf-8"))
    bad_cm["training"]["compile_mode"] = "invalid_mode"
    with pytest.raises(ConfigValidationError):
        parse_train_config(bad_cm)


# ---------------------------------------------------------------------------
# 8. Smoke test of scripts/profile_l4.py CLI on a tiny synthetic model
# ---------------------------------------------------------------------------
def test_profile_l4_cli_smoke_synthetic_zero_side_effects(tmp_path: Path) -> None:
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    raw = _build_small_p3b_raw(
        device=device_str,
        rank_align=8,
        skip_redundant_double_norm=True,
        selective_int8_mm=False,
        use_chunked_ce=True,
        chunk_size=16,
        grad_ckpt=True,
        ckpt_ratio=0.5,
        torch_compile=False,
        num_layers=4,
        engram_layers=[1, 3],
    )
    cfg_path = tmp_path / "tiny_prof.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    json_out = tmp_path / "prof_summary.json"

    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--config",
            str(cfg_path),
            "--steps",
            "2",
            "--warmup",
            "1",
            "--data-mode",
            "synthetic",
            "--compile-mode",
            "off",
            "--no-explain-dynamo",
            "--json-out",
            str(json_out),
        ]
    )
    summary = run_profile(args)

    assert json_out.is_file()
    assert summary["steady_median_ms"] > 0.0
    assert summary["tokens_per_sec"] > 0.0
    assert "forward_body" in summary["phases_ms"]
    assert "forward_lm_head_ce" in summary["phases_ms"]
    assert "backward_recompute_total" in summary["phases_ms"]
    assert "grad_clip" in summary["phases_ms"]
    assert "optimizer" in summary["phases_ms"]
    # Ensure zero checkpoint directories were created in tmp_path
    assert not any(p.is_dir() and "checkpoint" in p.name for p in tmp_path.iterdir())
