"""CPU-only unit tests for Spur D isolated architectural ablations (D1 & D2).

Verifies:
1. Strict separation between d1_bottleneck_routing and d2_recurrent_mhc (zero mixing).
2. Exact iso-byte budget accounting (packed_total_mb <= baseline for D2 across row-padded,
   unpadded, and theoretical ternary conventions; transparent < 1% overhead for D1) on
   both synthetic configs and the real 40M proxy config.
3. Exact Sinkhorn-Knopp 2x2 doubly-stochastic constraint (row_sum == 1, col_sum == 1,
   spectral norm <= 1, and exact forward/backward parity with 1000-step raw Sinkhorn).
4. Step-0 exact baseline parity and healthy gradient flow for D1 bottleneck micro-routing.
5. Strict causality for both D1 and D2, plus cached MLA decode parity for D2 across 3 loops.
6. Finite gradients across all 3 loops (including every per-loop mHC bias, loop_emb,
   loop_gate, and Engram table) under both FP32 and BF16 master weights + int8 BF16MasterAdamW.
7. Zero modifications to base repository files.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import subprocess

import pytest
import torch

from src.config import (
    BitLinearConfig,
    EngramConfig,
    MambaAdapterConfig,
    MLAConfig,
    ModelConfig,
    load_train_config,
)
from src.experiments.hyperloop_routing import (
    HyperloopSandwichCore,
    RoutedLowRankBitLinear,
    SinkhornMHCConnection,
    collect_d1_diagnostics,
    collect_d2_diagnostics,
    compute_packed_bytes_breakdown,
    get_experiments,
    patch_d1_bottleneck_routing,
    patch_d2_recurrent_mhc,
    sinkhorn_knopp,
)
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.sub1bit import LowRankBitLinear
from src.training.low_precision_optim import BF16MasterAdamW

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_40M_PATH = REPO_ROOT / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"


def _make_tiny_mla_config(
    *,
    num_layers: int = 8,
    hidden_size: int = 64,
    intermediate_size: int = 192,
    vocab_size: int = 256,
    embed_dim: int = 32,
    target_bits: float = 0.45,
    engram_enabled: bool = True,
    engram_layers: tuple[int, ...] = (2, 5, 7),
) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=4,
        intermediate_size=intermediate_size,
        max_seq_len=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        embed_dim=embed_dim,
        backend="mla",
        mla=MLAConfig(
            kv_lora_rank=16,
            q_lora_rank=32,
            qk_nope_head_dim=8,
            qk_rope_head_dim=8,
            v_head_dim=16,
            num_heads=4,
        ),
        bitlinear=BitLinearConfig(
            enabled=True,
            mode="lowrank_bitlinear",
            target_bits=target_bits,
            edge_blocks_quant_mode="bitlinear",
            eps=1e-5,
        ),
        engram=EngramConfig(
            enabled=engram_enabled,
            layer_indices=engram_layers,
            table_size=64,
            ngram_orders=(2, 3),
            num_heads=2,
            head_dim=8,
            conv_kernel_size=4,
        ),
        mamba_adapter=MambaAdapterConfig(
            enabled=False,
            backend="pytorch_ssm",
            num_layers=1,
            d_state=8,
            d_conv=4,
            expand=2,
            num_memory_tokens=1,
        ),
    )


def test_registry_and_strict_separation() -> None:
    exps = get_experiments()
    names = [e.name for e in exps]
    assert names == ["d1_bottleneck_routing", "d2_recurrent_mhc"]
    for spec in exps:
        assert spec.track == "spur_d"
        assert callable(spec.patch_model)
        assert callable(spec.collect_diagnostics)
        assert spec.build_optimizer is None
        assert spec.compute_loss is None

    cfg = _make_tiny_mla_config(num_layers=8)

    # D1 must contain ZERO recurrence/mHC and refuse D2 patching
    torch.manual_seed(10)
    m_d1 = DummyQwenHybridModel(cfg)
    patch_d1_bottleneck_routing(m_d1, cfg)
    assert any(isinstance(m, RoutedLowRankBitLinear) for m in m_d1.modules())
    assert not any(isinstance(m, (HyperloopSandwichCore, SinkhornMHCConnection)) for m in m_d1.modules())
    assert len(m_d1.layers) == 8
    with pytest.raises(RuntimeError, match="STRICT ISOLATION VIOLATION"):
        patch_d2_recurrent_mhc(m_d1, cfg)

    # D2 must contain ZERO RoutedLowRankBitLinear and refuse D1 patching
    torch.manual_seed(10)
    m_d2 = DummyQwenHybridModel(cfg)
    patch_d2_recurrent_mhc(m_d2, cfg)
    assert any(isinstance(m, HyperloopSandwichCore) for m in m_d2.modules())
    assert any(isinstance(m, SinkhornMHCConnection) for m in m_d2.modules())
    assert not any(isinstance(m, RoutedLowRankBitLinear) for m in m_d2.modules())
    with pytest.raises(RuntimeError, match="STRICT ISOLATION VIOLATION"):
        patch_d1_bottleneck_routing(m_d2, cfg)


def test_sinkhorn_knopp_doubly_stochastic_and_gradient_parity() -> None:
    torch.manual_seed(42)
    for scale in (0.5, 2.0, 6.0):
        logits = torch.randn(128, 2, 2) * scale
        p = sinkhorn_knopp(logits, num_iters=3)
        assert torch.isfinite(p).all()
        assert (p >= 0.0).all()
        row_err = (p.sum(dim=-1) - 1.0).abs().max().item()
        col_err = (p.sum(dim=-2) - 1.0).abs().max().item()
        assert row_err < 1e-6, f"row_err={row_err} at scale={scale}"
        assert col_err < 1e-6, f"col_err={col_err} at scale={scale}"

        # Spectral norm of every doubly-stochastic matrix is bounded by 1.0
        sv_max = torch.linalg.svdvals(p).max().item()
        assert sv_max <= 1.0 + 1e-5, f"spectral norm={sv_max} > 1.0"

    # Forward & backward parity with 1500-step raw Sinkhorn-Knopp
    base = torch.randn(64, 2, 2) * 1.8
    l_ref = base.clone().requires_grad_(True)
    l_fast = base.clone().requires_grad_(True)

    x_ref = l_ref.float() - l_ref.float().amax(dim=(-2, -1), keepdim=True)
    p_ref = torch.exp(x_ref)
    for _ in range(1500):
        p_ref = p_ref / p_ref.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        p_ref = p_ref / p_ref.sum(dim=-2, keepdim=True).clamp(min=1e-12)

    p_fast = sinkhorn_knopp(l_fast, num_iters=3)
    assert (p_fast - p_ref).abs().max().item() < 1e-5

    probe_w = torch.randn_like(p_ref)
    (p_ref * probe_w).sum().backward()
    (p_fast * probe_w).sum().backward()
    assert l_ref.grad is not None and l_fast.grad is not None
    assert (l_fast.grad - l_ref.grad).abs().max().item() < 1e-5

    # General n=3 sanity check
    p3 = sinkhorn_knopp(torch.randn(16, 3, 3), num_iters=25)
    assert (p3.sum(dim=-1) - 1.0).abs().max().item() < 1e-4
    assert (p3.sum(dim=-2) - 1.0).abs().max().item() < 1e-4


def test_d1_step0_baseline_parity_and_gradient_flow() -> None:
    torch.manual_seed(123)
    cfg = _make_tiny_mla_config(num_layers=6)
    base_model = DummyQwenHybridModel(cfg)
    d1_model = copy.deepcopy(base_model)

    meta = patch_d1_bottleneck_routing(d1_model, cfg, gate_dim=8)
    assert meta["num_routed_layers"] == 4 * 8  # 4 inner layers x 8 MLA+MLP projections

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()

    # Step 0: alpha == 0.0 -> bit-exact parity with baseline forward pass
    out_base = base_model(input_ids=input_ids, labels=labels)
    out_d1 = d1_model(input_ids=input_ids, labels=labels)
    assert (out_d1["logits"] - out_base["logits"]).abs().max().item() < 1e-6
    assert abs(out_d1["loss"].item() - out_base["loss"].item()) < 1e-6

    # Step 0 backward: gate_alpha must immediately get finite non-zero gradients
    out_d1["loss"].backward()
    routed_mods = [m for m in d1_model.modules() if isinstance(m, RoutedLowRankBitLinear)]
    assert len(routed_mods) == 32
    nonzero_alpha_grads = 0
    for mod in routed_mods:
        assert mod.gate_alpha.grad is not None
        assert torch.isfinite(mod.gate_alpha.grad).all()
        if mod.gate_alpha.grad.abs().max().item() > 0.0:
            nonzero_alpha_grads += 1
    assert nonzero_alpha_grads == len(routed_mods)

    # Take 1 AdamW step, then verify step 1 activates W_down, W_up, gate_alpha, and dynamic gating
    opt = torch.optim.AdamW(d1_model.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad()

    out_d1_s1 = d1_model(input_ids=input_ids, labels=labels)
    out_d1_s1["loss"].backward()
    for mod in routed_mods:
        for p_name, p in (
            ("weight_a", mod.weight_a),
            ("weight_b", mod.weight_b),
            ("gate_down", mod.gate_down.weight),
            ("gate_up", mod.gate_up.weight),
            ("gate_alpha", mod.gate_alpha),
        ):
            assert p.grad is not None, f"Missing grad on {p_name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {p_name}"
            assert p.grad.abs().max().item() > 0.0, f"Zero grad on {p_name} at step 1"

    diag = collect_d1_diagnostics(d1_model)
    assert diag["d1_num_routed_layers"] == 32.0
    assert diag["d1_alpha_abs_mean"] > 0.0
    assert diag["d1_gate_std_mean"] > 0.0
    assert diag["d1_gate_tok_std_mean"] > 0.0
    assert diag["packed_routing_mb"] > 0.0
    assert "d1_attn_alpha_abs_mean" in diag and "d1_mlp_alpha_abs_mean" in diag


def test_d1_strict_causality() -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_mla_config(num_layers=5)
    model = DummyQwenHybridModel(cfg)
    patch_d1_bottleneck_routing(model, cfg, gate_dim=8)
    # Activate routing gates explicitly so causality is tested under active modulation
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, RoutedLowRankBitLinear):
                m.gate_alpha.fill_(0.5)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    t_cut = 9
    x2[:, t_cut:] = (x2[:, t_cut:] + 17) % cfg.vocab_size

    with torch.no_grad():
        y1 = model(input_ids=x1)["logits"]
        y2 = model(input_ids=x2)["logits"]

    prefix_diff = (y1[:, :t_cut, :] - y2[:, :t_cut, :]).abs().max().item()
    suffix_diff = (y1[:, t_cut:, :] - y2[:, t_cut:, :]).abs().max().item()
    assert prefix_diff < 1e-5, f"D1 causality leak: prefix_diff={prefix_diff}"
    assert suffix_diff > 1e-3, "Perturbed future tokens had no effect on suffix logits"


def test_d2_causality_and_cached_decode_parity() -> None:
    torch.manual_seed(19)
    cfg = _make_tiny_mla_config(num_layers=8, engram_layers=(2, 5, 7))
    model = DummyQwenHybridModel(cfg)
    patch_d2_recurrent_mhc(model, cfg, num_core_blocks=4, num_loops=3, sinkhorn_iters=3)
    model.eval()

    # 1. Strict causality test across all 14 effective layers + 2-stream mHC + looped Engram
    x1 = torch.randint(0, cfg.vocab_size, (2, 18))
    x2 = x1.clone()
    t_cut = 10
    x2[:, t_cut:] = (x2[:, t_cut:] + 23) % cfg.vocab_size

    with torch.no_grad():
        y1 = model(input_ids=x1)["logits"]
        y2 = model(input_ids=x2)["logits"]

    prefix_diff = (y1[:, :t_cut, :] - y2[:, :t_cut, :]).abs().max().item()
    suffix_diff = (y1[:, t_cut:, :] - y2[:, t_cut:, :]).abs().max().item()
    assert prefix_diff < 1e-5, f"D2 causality leak: prefix_diff={prefix_diff}"
    assert suffix_diff > 1e-3

    # 2. Cached prefill + step-by-step decode matches uncached forward() across all 3 loops
    ids = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        full_logits = model(input_ids=ids)["logits"]
        prefill_len = 7
        logits_pre, kv_cache, eng_cache = model.forward_with_kv_cache(
            step_input_ids=ids[:, :prefill_len],
            full_input_ids=ids[:, :prefill_len],
            kv_caches=None,
            engram_caches=None,
        )
        step_logits = [logits_pre]
        for pos in range(prefill_len, ids.shape[1]):
            lg, kv_cache, eng_cache = model.forward_with_kv_cache(
                step_input_ids=ids[:, pos : pos + 1],
                full_input_ids=ids[:, : pos + 1],
                kv_caches=kv_cache,
                engram_caches=eng_cache,
            )
            step_logits.append(lg)
        cached_logits = torch.cat(step_logits, dim=1)

    cache_diff = (cached_logits - full_logits).abs().max().item()
    assert cache_diff < 1e-4, f"D2 cached vs uncached drift: {cache_diff}"


def test_d2_finite_gradients_across_all_3_loops_and_diagnostics() -> None:
    torch.manual_seed(31)
    cfg = _make_tiny_mla_config(num_layers=12, engram_layers=(2, 5, 8, 11))
    model = DummyQwenHybridModel(cfg)
    meta = patch_d2_recurrent_mhc(model, cfg, num_core_blocks=4, num_loops=3, sinkhorn_iters=3)
    assert meta["num_core_blocks"] == 4
    assert meta["num_loops"] == 3
    assert meta["effective_layers"] == 14
    assert meta["patched_packed_total_mb"] <= meta["baseline_packed_total_mb"]
    assert meta["patched_packed_engram_mb"] <= meta["baseline_packed_engram_mb"]

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()
    out = model(input_ids=input_ids, labels=labels)
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()

    core = model.layers[0]
    assert isinstance(core, HyperloopSandwichCore)

    # Every single parameter must have finite gradients; loop-indexed params must get grads on all 3 loops
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"

    for loop_idx in range(3):
        assert core.loop_emb.grad is not None
        assert core.loop_emb.grad[loop_idx].abs().max().item() > 0.0
        assert core.loop_gate.grad is not None
        assert core.loop_gate.grad[loop_idx].abs().max().item() > 0.0
        for c_idx, mhc in enumerate(core.core_mhcs):
            assert mhc.bias_res.grad is not None
            assert mhc.bias_pre.grad is not None
            assert mhc.bias_post.grad is not None
            assert mhc.bias_res.grad[loop_idx].abs().max().item() > 0.0, (
                f"Zero bias_res grad on core {c_idx} loop {loop_idx}"
            )
            assert mhc.bias_pre.grad[loop_idx].abs().max().item() > 0.0
            assert mhc.bias_post.grad[loop_idx].abs().max().item() > 0.0
            if core.core_blocks[c_idx].engram is not None:
                assert core.loop_engram_logits.grad is not None
                assert core.loop_engram_logits.grad[loop_idx, c_idx].abs().item() > 0.0

    # Verify diagnostics report Sinkhorn entropy, exact doubly-stochastic error, and loop refinement
    diag = collect_d2_diagnostics(model)
    assert diag["d2_effective_layers"] == 14.0
    assert diag["packed_total_mb"] <= diag["baseline_packed_total_mb"] + 1e-9
    assert diag["d2_sinkhorn_max_row_err"] < 1e-6
    assert diag["d2_sinkhorn_max_col_err"] < 1e-6
    assert 0.0 < diag["d2_sinkhorn_entropy_mean"] <= math.log(2.0) + 1e-6
    for t in range(3):
        assert f"d2_loop_{t}_cos_sim" in diag
        assert f"d2_loop_{t}_norm_ratio" in diag
        assert f"d2_loop_{t}_delta_ratio" in diag
        assert f"d2_loop_{t}_stream_cos" in diag
        assert math.isfinite(diag[f"d2_loop_{t}_cos_sim"])
        # No activation explosion across loops
        assert 0.2 < diag[f"d2_loop_{t}_norm_ratio"] < 5.0
        assert diag[f"d2_loop_{t}_delta_ratio"] > 0.0


def test_d1_and_d2_bf16_master_int8_adamw_cpu_steps() -> None:
    """Verify both isolated models train cleanly with BF16 master weights + int8 BF16MasterAdamW."""
    cfg = _make_tiny_mla_config(num_layers=8, engram_layers=(2, 5, 7))
    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()

    for name, patch_fn in (
        ("d1_bottleneck_routing", patch_d1_bottleneck_routing),
        ("d2_recurrent_mhc", patch_d2_recurrent_mhc),
    ):
        torch.manual_seed(99)
        model = DummyQwenHybridModel(cfg)
        patch_fn(model, cfg)
        # Replicate harness flow: patch on CPU -> cast to BF16 -> BF16MasterAdamW(int8+SR+m_sr)
        model = model.to(dtype=torch.bfloat16)
        opt = BF16MasterAdamW(
            model.parameters(),
            lr=8e-4,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            stochastic_rounding=True,
            state_dtype="int8",
            state_block_size=256,
            state_stochastic_rounding=True,
            compile_step=False,
        )
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, labels=labels)
            loss = out["loss"]
            assert torch.isfinite(loss), f"Non-finite loss in {name}"
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            opt.step()

        # Every parameter remains BF16 and finite after SR updates
        for p_name, p in model.named_parameters():
            assert p.dtype == torch.bfloat16, f"{name}: {p_name} drifted to {p.dtype}"
            assert torch.isfinite(p).all(), f"{name}: {p_name} non-finite after step"


def test_real_40m_config_iso_byte_accounting_d1_and_d2() -> None:
    """Audit exact packed MB for both D1 and D2 on the actual 40M benchmark config (CPU)."""
    train_cfg = load_train_config(CONFIG_40M_PATH)

    # Build baseline 40M once and measure exact packed footprint
    torch.manual_seed(42)
    base_model = DummyQwenHybridModel(train_cfg.model)
    base_bytes = compute_packed_bytes_breakdown(base_model)
    base_qstats = base_model.quantization_stats()
    assert base_qstats["bitlinear_layers"] == 16
    assert base_qstats["lowrank_layers"] == 80

    # 1. D1: transparent < 1% overhead, exact same 80 LowRankBitLinear + 16 BitLinear
    d1_model = copy.deepcopy(base_model)
    d1_meta = patch_d1_bottleneck_routing(d1_model, train_cfg, gate_dim=16)
    d1_bytes = compute_packed_bytes_breakdown(d1_model)
    d1_qstats = d1_model.quantization_stats()
    assert d1_meta["num_routed_layers"] == 80
    assert d1_qstats["bitlinear_layers"] == 16
    assert d1_qstats["lowrank_layers"] == 80
    assert 0.0 < d1_meta["overhead_pct"] < 1.0, f"D1 overhead too large: {d1_meta['overhead_pct']}%"
    assert d1_bytes["engram_bytes"] == base_bytes["engram_bytes"]
    assert d1_bytes["linear_bytes"] == base_bytes["linear_bytes"]

    # 2. D2: STRICT iso-byte (<= baseline under ALL 3 packing conventions) + 14 effective layers
    d2_model = base_model  # reuse baseline allocation to stay light on CPU RAM
    d2_meta = patch_d2_recurrent_mhc(d2_model, train_cfg, num_core_blocks=4, num_loops=3)
    d2_bytes = compute_packed_bytes_breakdown(d2_model)
    d2_qstats = d2_model.quantization_stats()

    assert d2_meta["num_core_blocks"] == 4
    assert d2_meta["num_loops"] == 3
    assert d2_meta["effective_layers"] == 14
    assert d2_meta["core_target_bits"] > 1.0, (
        f"Expected >1.0-bit Core blocks at iso-byte, got {d2_meta['core_target_bits']}"
    )
    assert d2_qstats["bitlinear_layers"] == 16  # 1 Prelude + 1 Coda Edge blocks
    assert d2_qstats["lowrank_layers"] == 32    # 4 unique Core blocks x 8 projections

    # Strict iso-byte guarantees across all conventions
    assert d2_bytes["total_bytes"] <= base_bytes["total_bytes"]
    assert d2_bytes["total_bytes_row_padded"] <= base_bytes["total_bytes_row_padded"]
    assert d2_bytes["total_bytes_unpadded"] <= base_bytes["total_bytes_unpadded"]
    assert d2_bytes["total_bytes_theoretical_ternary"] <= base_bytes["total_bytes_theoretical_ternary"]
    assert d2_bytes["engram_bytes"] <= base_bytes["engram_bytes"]

    # Must utilize >99% of baseline packed budget (no wasted byte budget)
    util_ratio = d2_bytes["total_bytes"] / base_bytes["total_bytes"]
    assert util_ratio > 0.99, f"D2 under-utilized iso-byte budget: {util_ratio:.4f}"

    # Verify Prelude and Coda remain Edge 1.58-Bit BitLinear
    core = d2_model.layers[0]
    assert isinstance(core, HyperloopSandwichCore)
    assert any(isinstance(m, BitLinear) for m in core.prelude.modules())
    assert any(isinstance(m, BitLinear) for m in core.coda.modules())
    for blk in core.core_blocks:
        assert any(isinstance(m, LowRankBitLinear) for m in blk.modules())
        assert not any(isinstance(m, BitLinear) for m in blk.modules())


def test_zero_modifications_to_base_repo_files() -> None:
    """Guardrail: Spur D must never modify existing src/model/*, src/training/*, src/config.py, configs/*."""
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip("git status unavailable")

    forbidden_prefixes = ("src/model/", "src/training/", "src/config.py", "configs/")
    violations: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        rel_path = line[3:].strip().replace("\\", "/")
        if rel_path.startswith(forbidden_prefixes):
            violations.append(rel_path)
    assert not violations, f"Forbidden modifications to base repo files: {violations}"
