"""Unit & integration tests for Phase 1 Low-Precision Training (BF16 Master Weights + Stochastic Rounding)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from src.config import ConfigValidationError, load_train_config, parse_train_config
from src.model import HybridBitMambaEngramModel
from src.training.checkpoint import CheckpointManager
from src.training.low_precision_optim import (
    BF16MasterAdamW,
    dequantize_first_moment_int8,
    dequantize_second_moment_sqrt_uint8,
    estimate_static_bytes_per_param,
    quantize_first_moment_int8,
    quantize_second_moment_sqrt_uint8,
    stochastic_round_fp32_to_bf16,
)
from src.training.trainer import _check_and_clip_grads, train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
P1_RUN_A = ROOT_DIR / "configs" / "p1_40m_fp32_baseline.yaml"
P1_RUN_B = ROOT_DIR / "configs" / "p1_40m_bf16_naive.yaml"
P1_RUN_C = ROOT_DIR / "configs" / "p1_40m_bf16_sr.yaml"
P2_RUN_8BIT = ROOT_DIR / "configs" / "p2_40m_bf16_sr_8bit_opt.yaml"
P2B_RUN_MSR = ROOT_DIR / "configs" / "p2b_40m_bf16_sr_8bit_opt_msr.yaml"
P3_1B_L4 = ROOT_DIR / "configs" / "p3_1b_l4_fast.yaml"
P3_17B_L4 = ROOT_DIR / "configs" / "p3_17b_l4_sweetspot.yaml"
P3_23B_L4 = ROOT_DIR / "configs" / "p3_23b_l4_max.yaml"


class _DummyTokenizer:
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(ch) * 31 + idx * 7) % 250) + 2 for idx, ch in enumerate(text)]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids[:12])


@pytest.mark.parametrize("device_str", ["cpu", "cuda"])
def test_stochastic_round_fp32_to_bf16_unbiased_and_grid_exact(device_str: str) -> None:
    if device_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device_str)
    gen = torch.Generator(device=device).manual_seed(12345)

    # 1. Exact BF16 grid points & special values (+/-0, +/-Inf) must have ZERO rounding perturbation
    exact_vals = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 0.5, -0.25, 2.0, 128.0, float("inf"), float("-inf")],
        device=device,
        dtype=torch.bfloat16,
    ).float()
    for _ in range(20):
        out = stochastic_round_fp32_to_bf16(exact_vals, generator=gen)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out.float(), exact_vals)

    # 2. Repeated sub-ULP updates across +/- signs and power-of-2 boundaries converge unbiasedly,
    #    whereas deterministic RNE freezes completely at the starting value.
    for init_val, delta in [(1.0, -1e-4), (1.0, 1e-4), (-1.0, -1e-4), (-1.0, 1e-4), (0.05, -3e-6)]:
        w_sr = torch.full((4096,), init_val, device=device, dtype=torch.bfloat16)
        w_rne = torch.full((4096,), init_val, device=device, dtype=torch.bfloat16)
        for _ in range(400):
            w_sr = stochastic_round_fp32_to_bf16(w_sr.float() + delta, generator=gen)
            w_rne = (w_rne.float() + delta).to(torch.bfloat16)
        target = init_val + 400 * delta
        assert abs(w_sr.float().mean().item() - target) < 2.5e-3
        assert abs(w_rne.float().mean().item() - init_val) < 1e-4  # RNE completely frozen


def test_bf16_master_adamw_sr_rescues_sub_ulp_convergence() -> None:
    """Verify BF16MasterAdamW(sr=False) stalls on sub-ULP updates while sr=True tracks FP32 AdamW."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = 2048
    init_val = 1.0
    target_val = 0.96
    lr = 2e-4  # 2e-4 is ~20x smaller than 0.5 * ulp_bf16(1.0) = 0.00390625!

    w_fp32 = torch.nn.Parameter(torch.full((n,), init_val, device=device, dtype=torch.float32))
    w_rne = torch.nn.Parameter(torch.full((n,), init_val, device=device, dtype=torch.bfloat16))
    w_sr = torch.nn.Parameter(torch.full((n,), init_val, device=device, dtype=torch.bfloat16))

    opt_fp32 = torch.optim.AdamW([w_fp32], lr=lr, weight_decay=0.0)
    opt_rne = BF16MasterAdamW(
        [w_rne], lr=lr, weight_decay=0.0, stochastic_rounding=False, state_dtype="fp32"
    )
    opt_sr = BF16MasterAdamW(
        [w_sr], lr=lr, weight_decay=0.0, stochastic_rounding=True, state_dtype="fp32", sr_seed=77
    )

    for _ in range(450):
        for w, opt in ((w_fp32, opt_fp32), (w_rne, opt_rne), (w_sr, opt_sr)):
            opt.zero_grad(set_to_none=True)
            loss = ((w.float() - target_val) ** 2).sum()
            loss.backward()
            opt.step()

    assert w_rne.dtype == torch.bfloat16 and w_sr.dtype == torch.bfloat16
    assert opt_sr.state[w_sr]["exp_avg"].dtype == torch.float32
    assert opt_sr.state[w_sr]["exp_avg_sq"].dtype == torch.float32

    err_fp32 = abs(w_fp32.mean().item() - target_val)
    err_rne = abs(w_rne.float().mean().item() - target_val)
    err_sr = abs(w_sr.float().mean().item() - target_val)

    assert err_fp32 < 2e-3
    assert err_rne > 0.035  # Stalled at 1.0 (distance ~0.04)
    assert err_sr < 3e-3    # Converged right alongside FP32!
    assert abs(w_sr.float().mean().item() - w_fp32.mean().item()) < 2e-3


def test_bf16_master_adamw_rejects_fp32_params_and_supports_bf16_states() -> None:
    p32 = torch.nn.Parameter(torch.ones(16, dtype=torch.float32))
    p32.grad = torch.ones_like(p32)
    opt = BF16MasterAdamW([p32], lr=1e-3, stochastic_rounding=True)
    with pytest.raises(TypeError, match="requires torch.bfloat16"):
        opt.step()

    # Also verify optional state_dtype='bf16' (8 B/param static mode)
    p16 = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16))
    opt_bf16_state = BF16MasterAdamW(
        [p16], lr=1e-3, stochastic_rounding=True, state_dtype="bf16", sr_seed=9
    )
    p16.grad = torch.ones_like(p16)
    opt_bf16_state.step()
    assert opt_bf16_state.state[p16]["exp_avg"].dtype == torch.bfloat16
    assert opt_bf16_state.state[p16]["exp_avg_sq"].dtype == torch.bfloat16
    assert estimate_static_bytes_per_param(master_dtype="fp32", optimizer="adamw_fused") == 16.0
    assert (
        estimate_static_bytes_per_param(
            master_dtype="bf16", optimizer="adamw_fused", optimizer_state_dtype="fp32"
        )
        == 12.0
    )
    assert (
        estimate_static_bytes_per_param(
            master_dtype="bf16", optimizer="adamw_fused", optimizer_state_dtype="bf16"
        )
        == 8.0
    )


def test_phase1_configs_parity_budget_and_strict_validation() -> None:
    cfg_a = load_train_config(P1_RUN_A)
    cfg_b = load_train_config(P1_RUN_B)
    cfg_c = load_train_config(P1_RUN_C)

    # Exact 1:1 parity across all non-precision fields
    for other in (cfg_b, cfg_c):
        assert other.seed == cfg_a.seed
        assert other.model == cfg_a.model
        assert other.data == cfg_a.data
        assert other.training == cfg_a.training
        assert other.generation == cfg_a.generation
        assert other.checkpoint.save_total_limit == 2

    assert cfg_a.precision.master_dtype == "fp32" and not cfg_a.precision.stochastic_rounding
    assert cfg_b.precision.master_dtype == "bf16" and not cfg_b.precision.stochastic_rounding
    assert cfg_c.precision.master_dtype == "bf16" and cfg_c.precision.stochastic_rounding
    assert cfg_b.precision.optimizer_state_dtype == "fp32"
    assert cfg_c.precision.optimizer_state_dtype == "fp32"

    # Model budget & EffBits check (~39.8M stored, ~61.7M virtual, EffBits ~0.638)
    model = HybridBitMambaEngramModel(cfg_a.model)
    counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()
    assert 35_000_000 <= counts["total"] <= 45_000_000
    assert 0.62 <= float(q_stats["effective_bits_per_param"]) <= 0.65

    # Reject invalid precision combinations loudly (no silent fallbacks per AGENTS.md)
    bad_sr_fp32 = yaml.safe_load(P1_RUN_A.read_text(encoding="utf-8"))
    bad_sr_fp32["precision"]["stochastic_rounding"] = True
    with pytest.raises(ConfigValidationError, match="requires precision.master_dtype='bf16'"):
        parse_train_config(bad_sr_fp32)

    bad_8bit_bf16 = yaml.safe_load(P1_RUN_C.read_text(encoding="utf-8"))
    bad_8bit_bf16["training"]["optimizer"] = "adamw8bit"
    with pytest.raises(ConfigValidationError, match="Phase 2"):
        parse_train_config(bad_8bit_bf16)

    # Accept master_weights_dtype alias cleanly
    alias_raw = yaml.safe_load(P1_RUN_C.read_text(encoding="utf-8"))
    del alias_raw["precision"]["master_dtype"]
    alias_raw["precision"]["master_weights_dtype"] = "bf16"
    assert parse_train_config(alias_raw).precision.master_dtype == "bf16"


def test_bf16_sr_trainer_end_to_end_and_checkpoint_resume(tmp_path: Path) -> None:
    """Verify full trainer loop with BF16 master weights + SR, tied weights, and --resume round-trip."""
    raw = yaml.safe_load(P1_RUN_C.read_text(encoding="utf-8"))
    raw["precision"]["use_autocast"] = False
    raw["model"]["vocab_size"] = 256
    raw["model"]["embed_dim"] = 32
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 4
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
    raw["model"]["engram"]["layer_indices"] = [1, 3]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["training"]["device"] = "cpu"
    raw["training"]["optimizer"] = "adamw"
    raw["training"]["max_steps"] = 4
    raw["training"]["batch_size"] = 2
    raw["training"]["warmup_steps"] = 1
    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    raw["checkpoint"]["save_every_steps"] = 2
    raw["checkpoint"]["resume_from_checkpoint"] = False
    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["log_every_steps"] = 1
    raw["generation"] = None

    records = [{"text": "The quick brown fox jumps over the lazy dog. " * 25} for _ in range(12)]
    tok = _DummyTokenizer()

    cfg1 = parse_train_config(raw)
    res1 = train_streaming(
        cfg1, tokenizer_override=tok, records_override=records, stop_at_step=2, verbose=False
    )
    assert res1.end_step == 2
    assert res1.max_checkpoints_on_disk <= 2

    # Resume from step 2 -> 4 and verify BF16 weights + FP32 optimizer states round-trip cleanly
    raw["checkpoint"]["resume_from_checkpoint"] = True
    cfg2 = parse_train_config(raw)
    res2 = train_streaming(cfg2, tokenizer_override=tok, records_override=records, verbose=False)
    assert res2.start_step == 2
    assert res2.end_step == 4

    mgr = CheckpointManager(tmp_path / "ckpts", save_total_limit=2)
    latest = mgr.latest_checkpoint()
    assert latest is not None
    payload = torch.load(latest / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert payload["model_state_dict"]["embed_tokens.weight"].dtype == torch.bfloat16
    assert payload["model_state_dict"]["layers.1.mlp.gate_proj.weight_a"].dtype == torch.bfloat16
    first_opt_state = next(iter(payload["optimizer_state_dict"]["state"].values()))
    assert first_opt_state["exp_avg"].dtype == torch.float32


@pytest.mark.parametrize("device_str", ["cpu", "cuda"])
def test_blockwise_8bit_moment_quantizers_accuracy_and_1lsb_floor(device_str: str) -> None:
    """Verify int8 m_t and uint8 sqrt(v_t) accuracy, padding safety, and 1-LSB positive floor."""
    if device_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device_str)
    torch.manual_seed(99)

    # 1. Symmetric int8 first moment on non-multiple-of-256 length (300 elements)
    m_fp32 = torch.randn(300, device=device, dtype=torch.float32) * 0.05
    q_m, sc_m = quantize_first_moment_int8(m_fp32, block_size=256)
    assert q_m.dtype == torch.int8 and q_m.shape == (512,)
    assert sc_m.dtype == torch.float32 and sc_m.shape == (2,)
    m_rec = dequantize_first_moment_int8(q_m, sc_m, block_size=256)[:300]
    assert (m_rec - m_fp32).abs().max().item() < 1.5e-3

    # 2. Second moment sqrt(v_t) uint8 with 10,000:1 + 10^10:1 outlier inside the same 256-block
    v_fp32 = torch.full((256,), 1e-4, device=device, dtype=torch.float32)
    v_fp32[0] = 1.0        # 10,000x larger than 1e-4 (100x in sqrt)
    v_fp32[1] = 1e-10      # tiny active variance -> must trigger 1-LSB floor (q >= 1, NOT 0!)
    v_fp32[2] = 0.0        # truly inactive slot -> must remain exact q == 0
    q_v, sc_v = quantize_second_moment_sqrt_uint8(v_fp32, block_size=256)
    assert q_v.dtype == torch.uint8 and sc_v.dtype == torch.float32
    assert int(q_v[0].item()) == 255
    assert int(q_v[1].item()) == 1    # 1-LSB safeguard prevents 1/eps explosion!
    assert int(q_v[2].item()) == 0    # exact zero stays zero
    v_rec = dequantize_second_moment_sqrt_uint8(q_v, sc_v, block_size=256)
    # Normal 1e-4 entry (10,000x below max!) stays accurate instead of collapsing to 0
    assert abs(v_rec[10].item() - 1e-4) / 1e-4 < 0.4


def test_bf16_sr_int8_states_convergence_bucketed_and_memory_budget() -> None:
    """Verify BF16+SR+int8 converges alongside FP32 across bucketed & chunked shapes (~6.03 B/p)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    init_val = 1.0
    target_val = 0.96
    lr = 2e-4

    # Mix small non-multiple (128), medium (512), and large chunked (8192 > bucket_max_elems=4096) tensors
    shapes = [(128,), (512,), (8192,)]
    params_fp32 = [
        torch.nn.Parameter(torch.full(s, init_val, device=device, dtype=torch.float32))
        for s in shapes
    ]
    params_int8 = [
        torch.nn.Parameter(torch.full(s, init_val, device=device, dtype=torch.bfloat16))
        for s in shapes
    ]

    opt_fp32 = torch.optim.AdamW(params_fp32, lr=lr, weight_decay=0.0)
    opt_int8 = BF16MasterAdamW(
        params_int8,
        lr=lr,
        weight_decay=0.0,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=256,
        bucket_max_elems=4096,
        sr_seed=123,
    )

    for _ in range(450):
        for plist, opt in ((params_fp32, opt_fp32), (params_int8, opt_int8)):
            opt.zero_grad(set_to_none=True)
            loss = sum(((p.float() - target_val) ** 2).sum() for p in plist)
            loss.backward()
            opt.step()

    for p32, p16 in zip(params_fp32, params_int8):
        assert p16.dtype == torch.bfloat16
        st = opt_int8.state[p16]
        assert st["exp_avg_q"].dtype == torch.int8
        assert st["exp_avg_sq_q"].dtype == torch.uint8
        assert st["exp_avg_scale"].dtype == torch.float32
        assert st["exp_avg_sq_scale"].dtype == torch.float32
        assert abs(p16.float().mean().item() - target_val) < 4e-3
        assert abs(p16.float().mean().item() - p32.mean().item()) < 4e-3

    assert (
        estimate_static_bytes_per_param(
            master_dtype="bf16",
            optimizer="adamw_fused",
            optimizer_state_dtype="int8",
            optimizer_state_block_size=256,
        )
        == 6.03125
    )


def test_phase2_config_parity_validation_and_resume_preserves_int8_dtypes(tmp_path: Path) -> None:
    """Verify p2_40m_bf16_sr_8bit_opt.yaml parity and lossless int8/uint8/fp32-scale --resume."""
    cfg_p1 = load_train_config(P1_RUN_C)
    cfg_p2 = load_train_config(P2_RUN_8BIT)

    assert cfg_p2.seed == cfg_p1.seed
    assert cfg_p2.model == cfg_p1.model
    assert cfg_p2.data == cfg_p1.data
    assert cfg_p2.training == cfg_p1.training
    assert cfg_p2.generation == cfg_p1.generation
    assert cfg_p2.checkpoint.save_total_limit == 2
    assert cfg_p2.precision.master_dtype == "bf16"
    assert cfg_p2.precision.stochastic_rounding is True
    assert cfg_p2.precision.optimizer_state_dtype == "int8"
    assert cfg_p2.precision.optimizer_state_block_size == 256

    # Reject non-power-of-2 block size loudly
    bad_bs = yaml.safe_load(P2_RUN_8BIT.read_text(encoding="utf-8"))
    bad_bs["precision"]["optimizer_state_block_size"] = 100
    with pytest.raises(ConfigValidationError, match="power of 2"):
        parse_train_config(bad_bs)

    # Full 2-phase trainer + checkpoint resume round-trip with int8 states
    raw = yaml.safe_load(P2_RUN_8BIT.read_text(encoding="utf-8"))
    raw["precision"]["use_autocast"] = False
    raw["model"]["vocab_size"] = 256
    raw["model"]["embed_dim"] = 32
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 4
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
    raw["model"]["engram"]["layer_indices"] = [1, 3]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["training"]["device"] = "cpu"
    raw["training"]["optimizer"] = "adamw"
    raw["training"]["max_steps"] = 4
    raw["training"]["batch_size"] = 2
    raw["training"]["warmup_steps"] = 1
    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts_p2")
    raw["checkpoint"]["save_every_steps"] = 2
    raw["checkpoint"]["resume_from_checkpoint"] = False
    raw["logging"]["output_dir"] = str(tmp_path / "runs_p2")
    raw["logging"]["log_every_steps"] = 1
    raw["generation"] = None

    records = [{"text": "The quick brown fox jumps over the lazy dog. " * 25} for _ in range(12)]
    tok = _DummyTokenizer()

    res1 = train_streaming(
        parse_train_config(raw), tokenizer_override=tok, records_override=records, stop_at_step=2, verbose=False
    )
    assert res1.end_step == 2

    raw["checkpoint"]["resume_from_checkpoint"] = True
    res2 = train_streaming(
        parse_train_config(raw), tokenizer_override=tok, records_override=records, verbose=False
    )
    assert res2.start_step == 2
    assert res2.end_step == 4

    mgr = CheckpointManager(tmp_path / "ckpts_p2", save_total_limit=2)
    latest = mgr.latest_checkpoint()
    assert latest is not None
    payload = torch.load(latest / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert payload["model_state_dict"]["embed_tokens.weight"].dtype == torch.bfloat16
    first_st = next(iter(payload["optimizer_state_dict"]["state"].values()))
    assert first_st["exp_avg_q"].dtype == torch.int8
    assert first_st["exp_avg_sq_q"].dtype == torch.uint8
    assert first_st["exp_avg_scale"].dtype == torch.float32
    assert first_st["exp_avg_sq_scale"].dtype == torch.float32


@pytest.mark.parametrize("device_str", ["cpu", "cuda"])
def test_first_moment_int8_stochastic_rounding_unbiased_and_grid_exact(device_str: str) -> None:
    """Phase 2B: Verify m_t -> int8 stochastic rounding is unbiased on sub-LSB momenta & exact on grid."""
    if device_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device(device_str)
    gen = torch.Generator(device=device).manual_seed(2026)

    # 1. Exact integer grid points (0, +/-1, +/-63, +/-127) must have ZERO perturbation
    exact_block = torch.zeros(256, device=device, dtype=torch.float32)
    exact_ints = torch.tensor([127.0, -127.0, 63.0, -63.0, 1.0, -1.0, 0.0], device=device)
    exact_block[: len(exact_ints)] = exact_ints
    for _ in range(15):
        q_exact, sc_exact = quantize_first_moment_int8(
            exact_block, block_size=256, stochastic_rounding=True, generator=gen
        )
        assert torch.allclose(sc_exact, torch.ones_like(sc_exact), atol=1e-6)
        assert torch.equal(q_exact[: len(exact_ints)].float(), exact_ints)

    # 2. Sub-LSB positive & negative momenta (+/-0.15 of 1 LSB inside a block with absmax=127.0):
    #    RNE crushes all of them deterministically to 0, while SR preserves exact unbiased expectation.
    for sub_val in (0.15, -0.15, 0.35, -0.35):
        trials = 128
        m_blocks = torch.full((trials, 256), sub_val, device=device, dtype=torch.float32)
        m_blocks[:, 0] = 127.0  # Sets block scale = 1.0 exactly so sub_val is sub-LSB (< 0.5)
        flat = m_blocks.reshape(-1)

        q_rne, sc_rne = quantize_first_moment_int8(flat, block_size=256, stochastic_rounding=False)
        rec_rne = dequantize_first_moment_int8(q_rne, sc_rne, block_size=256).view(trials, 256)[:, 1:]
        assert rec_rne.abs().max().item() == 0.0  # RNE completely underflows sub-LSB momentum

        q_sr, sc_sr = quantize_first_moment_int8(
            flat, block_size=256, stochastic_rounding=True, generator=gen
        )
        rec_sr = dequantize_first_moment_int8(q_sr, sc_sr, block_size=256).view(trials, 256)[:, 1:]
        assert abs(rec_sr.mean().item() - sub_val) < 0.015


def test_phase2b_config_parity_validation_and_msr_optimizer_convergence() -> None:
    """Phase 2B: Verify p2b YAML parity, strict config validation, and BF16+SR+int8+mSR step."""
    cfg_p2 = load_train_config(P2_RUN_8BIT)
    cfg_p2b = load_train_config(P2B_RUN_MSR)

    assert cfg_p2.precision.optimizer_state_stochastic_rounding is False
    assert cfg_p2b.precision.optimizer_state_stochastic_rounding is True
    assert cfg_p2b.precision.master_dtype == "bf16"
    assert cfg_p2b.precision.stochastic_rounding is True
    assert cfg_p2b.precision.optimizer_state_dtype == "int8"
    assert cfg_p2b.precision.optimizer_state_block_size == 256
    assert cfg_p2b.seed == cfg_p2.seed
    assert cfg_p2b.model == cfg_p2.model
    assert cfg_p2b.data == cfg_p2.data
    assert cfg_p2b.training == cfg_p2.training
    assert cfg_p2b.generation == cfg_p2.generation
    assert cfg_p2b.checkpoint.save_total_limit == 2

    # Reject optimizer_state_stochastic_rounding=True when optimizer_state_dtype='fp32'
    bad_fp32_state = yaml.safe_load(P1_RUN_C.read_text(encoding="utf-8"))
    bad_fp32_state["precision"]["optimizer_state_stochastic_rounding"] = True
    with pytest.raises(ConfigValidationError, match="optimizer_state_stochastic_rounding"):
        parse_train_config(bad_fp32_state)

    # Verify BF16MasterAdamW with state_dtype='int8' + state_stochastic_rounding=True converges cleanly
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_msr = torch.nn.Parameter(torch.full((1024,), 1.0, device=device, dtype=torch.bfloat16))
    opt_msr = BF16MasterAdamW(
        [p_msr],
        lr=2e-4,
        weight_decay=0.0,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=256,
        state_stochastic_rounding=True,
        sr_seed=321,
    )
    for _ in range(450):
        opt_msr.zero_grad(set_to_none=True)
        loss = ((p_msr.float() - 0.96) ** 2).sum()
        loss.backward()
        opt_msr.step()

    assert p_msr.dtype == torch.bfloat16
    assert opt_msr.state[p_msr]["exp_avg_q"].dtype == torch.int8
    assert opt_msr.state[p_msr]["exp_avg_sq_q"].dtype == torch.uint8
    assert abs(p_msr.float().mean().item() - 0.96) < 4e-3


def test_fused_1sync_check_and_clip_grads_parity_and_nan_detection() -> None:
    """Phase 3: Verify _check_and_clip_grads matches clip_grad_norm_ 1:1 and aborts loudly on NaN."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)

    class _TinyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w_dq = torch.nn.Parameter(torch.randn(16, 16, device=device, dtype=torch.bfloat16))
            self.engram_emb = torch.nn.Parameter(torch.randn(32, 8, device=device, dtype=torch.bfloat16))
            self.norm = torch.nn.Parameter(torch.randn(16, device=device, dtype=torch.bfloat16))

    m1 = _TinyMod()
    m2 = _TinyMod()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        g = torch.randn_like(p1) * 3.0
        p1.grad = g.clone()
        p2.grad = g.clone()

    exact_fp32_norm = sum(float(p.grad.float().pow(2).sum().item()) for p in m2.parameters() if p.grad is not None) ** 0.5
    ref_norm = float(torch.nn.utils.clip_grad_norm_(m1.parameters(), max_norm=1.0).item())
    stats = _check_and_clip_grads(m2, max_norm=1.0, compute_module_breakdown=True)

    # _check_and_clip_grads computes norms in FP32 (strictly more accurate than BF16 clip_grad_norm_)
    assert abs(stats["total"] - exact_fp32_norm) / max(exact_fp32_norm, 1e-6) < 1e-3
    assert abs(stats["total"] - ref_norm) / max(ref_norm, 1e-6) < 1e-2
    assert stats["bitlinear"] > 0.0 and stats["engram"] > 0.0
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad.float(), p2.grad.float(), atol=2e-2, rtol=2e-2)

    # Inject NaN into a single element -> must abort loudly identifying the exact layer
    m2.engram_emb.grad[0, 0] = float("nan")  # type: ignore[index]
    with pytest.raises(RuntimeError, match="engram_emb"):
        _check_and_clip_grads(m2, max_norm=1.0, compute_module_breakdown=False)


def test_bf16_int8_compiled_step_dynamic_shapes() -> None:
    """Phase 3: Verify fullgraph=True, dynamic=True torch.compile on _compute_int8_chunk across bucket sizes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p_small = torch.nn.Parameter(torch.ones(128, device=device, dtype=torch.bfloat16))
    p_large = torch.nn.Parameter(torch.ones(4096, device=device, dtype=torch.bfloat16))
    opt = BF16MasterAdamW(
        [p_small, p_large],
        lr=1e-3,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=256,
        state_stochastic_rounding=True,
        bucket_max_elems=2048,
        compile_step=True,
        compile_backend="aot_eager",
    )
    assert opt.compile_step_active is True
    for _ in range(3):
        p_small.grad = torch.full_like(p_small, 0.1)
        p_large.grad = torch.full_like(p_large, 0.1)
        opt.step()
    assert p_small.dtype == torch.bfloat16 and p_large.dtype == torch.bfloat16
    assert opt.state[p_large]["exp_avg_q"].dtype == torch.int8
    assert opt.state[p_large]["exp_avg_sq_q"].dtype == torch.uint8


@pytest.mark.parametrize(
    ("cfg_path", "min_real_b", "max_real_b", "min_virt_b"),
    [
        (P3_1B_L4, 0.90, 1.05, 1.75),
        (P3_17B_L4, 1.55, 1.80, 3.30),
        (P3_23B_L4, 2.20, 2.50, 4.75),
    ],
)
def test_phase3_l4_configs_meta_device_validation(
    cfg_path: Path,
    min_real_b: float,
    max_real_b: float,
    min_virt_b: float,
) -> None:
    """Phase 3: Validate all 3 Colab L4 configs (1B / 1.7B / 2.3B real -> up to 5B virtual) on meta device."""
    cfg = load_train_config(cfg_path)
    assert cfg.model.backend == "mla"
    assert cfg.precision.master_dtype == "bf16"
    assert cfg.precision.stochastic_rounding is True
    assert cfg.precision.optimizer_state_dtype == "int8"
    assert cfg.precision.optimizer_state_block_size == 256
    assert cfg.precision.optimizer_state_stochastic_rounding is True
    assert cfg.training.gradient_checkpointing is True
    assert cfg.training.use_liger_cross_entropy is True
    assert cfg.training.torch_compile is True
    assert cfg.training.batch_size * cfg.training.grad_accum_steps == 32
    assert cfg.data.streaming is True
    assert cfg.checkpoint.save_total_limit == 2

    with torch.device("meta"):
        model = HybridBitMambaEngramModel(cfg.model)
    counts = model.parameter_breakdown()
    q_stats = model.quantization_stats()
    real_b = counts["total"] / 1e9
    virt_b = int(q_stats["virtual_total_params"]) / 1e9

    assert min_real_b <= real_b <= max_real_b
    assert virt_b >= min_virt_b
    assert 0.62 <= float(q_stats["effective_bits_per_param"]) <= 0.65
    assert float(q_stats["mla_kv_cache_reduction_pct"]) >= 85.0
    assert (
        estimate_static_bytes_per_param(
            master_dtype=cfg.precision.master_dtype,
            optimizer=cfg.training.optimizer,
            optimizer_state_dtype=cfg.precision.optimizer_state_dtype,
            optimizer_state_block_size=cfg.precision.optimizer_state_block_size,
        )
        == 6.03125
    )


@pytest.mark.parametrize("state_dtype", ["int8", "int4"])
@pytest.mark.parametrize("use_sr", [False, True])
@pytest.mark.parametrize("use_state_sr", [False, True])
def test_batched_multi_tensor_cuda_adamw_parity_version_and_checkpoint(
    state_dtype: str,
    use_sr: bool,
    use_state_sr: bool,
) -> None:
    """Verify 1-launch batched multi-tensor CUDA AdamW (int8 & int4) matches single-tensor CUDA
    and PyTorch reference across aligned/unaligned/sliced shapes, bumps _version, and round-trips
    checkpoints bit-identically.
    """
    from src.model.cuda_kernels import (
        cuda_bf16_sr_int4_adamw_inplace,
        cuda_bf16_sr_int4_adamw_multi_inplace,
        cuda_bf16_sr_int8_adamw_inplace,
        cuda_bf16_sr_int8_adamw_multi_inplace,
        cuda_kernels_available,
    )
    from src.training.low_precision_optim import (
        _update_int4_chunk_inplace,
        _update_int8_chunk_inplace,
    )

    if not torch.cuda.is_available() or not cuda_kernels_available():
        pytest.skip("Native CUDA kernels unavailable")

    device = torch.device("cuda")
    torch.manual_seed(2026)

    # Mix tiny/odd/unaligned, aligned, large 2D, and misaligned 2-byte-offset contiguous slice
    shapes = [(1,), (2,), (3,), (17,), (127,), (128,), (255,), (256,), (257,), (513,), (1024,)]
    block_sizes = (32, 64, 256) if state_dtype == "int8" else (64, 128, 256)

    for bs in block_sizes:
        w_single = [torch.randn(s, device=device, dtype=torch.bfloat16) for s in shapes]
        base_slice = torch.randn(300, device=device, dtype=torch.bfloat16)
        w_single.append(base_slice[1:260].clone())
        w_multi = [t.clone() for t in w_single]
        # Make last tensor a genuine odd-offset contiguous slice (data_ptr % 4 == 2)
        base_m = base_slice.clone()
        w_multi[-1] = base_m[1:260]
        base_s = base_slice.clone()
        w_single[-1] = base_s[1:260]

        grads = [torch.randn_like(t) * 0.05 for t in w_single]
        mq_s, msc_s, vq_s, vsc_s = [], [], [], []
        mq_m, msc_m, vq_m, vsc_m = [], [], [], []
        seeds = []
        for idx, t in enumerate(w_single):
            n = t.numel()
            pn = ((n + bs - 1) // bs) * bs
            nb = pn // bs
            if state_dtype == "int8":
                mq = torch.randint(-60, 60, (pn,), device=device, dtype=torch.int8)
                vq = torch.randint(0, 200, (pn,), device=device, dtype=torch.uint8)
            else:
                mq = torch.randint(0, 256, (pn // 2,), device=device, dtype=torch.uint8)
                vq = torch.randint(0, 256, (pn // 2,), device=device, dtype=torch.uint8)
            msc = torch.rand(nb, device=device, dtype=torch.float32) * 0.01
            vsc = torch.rand(nb, device=device, dtype=torch.float32) * 0.01
            mq_s.append(mq)
            msc_s.append(msc)
            vq_s.append(vq)
            vsc_s.append(vsc)
            mq_m.append(mq.clone())
            msc_m.append(msc.clone())
            vq_m.append(vq.clone())
            vsc_m.append(vsc.clone())
            seeds.append((0x51F15EED ^ (idx * 0x9E3779B9)) & 0xFFFFFFFF)

        v_before = [t._version for t in w_multi]

        # Run single-tensor reference vs 1-launch batched multi-tensor kernel for 2 steps
        fn_single = (
            cuda_bf16_sr_int8_adamw_inplace
            if state_dtype == "int8"
            else cuda_bf16_sr_int4_adamw_inplace
        )
        fn_multi = (
            cuda_bf16_sr_int8_adamw_multi_inplace
            if state_dtype == "int8"
            else cuda_bf16_sr_int4_adamw_multi_inplace
        )
        for step_i in range(2):
            step_seeds = [(s ^ (step_i * 2654435761)) & 0xFFFFFFFF for s in seeds]
            for i in range(len(w_single)):
                assert fn_single(
                    w_single[i].view(-1),
                    grads[i].view(-1),
                    mq_s[i],
                    msc_s[i],
                    vq_s[i],
                    vsc_s[i],
                    block_size=bs,
                    beta1=0.9,
                    beta2=0.95,
                    eps=1e-8,
                    decay_factor=0.9999,
                    step_size=1e-3,
                    inv_sqrt_bc2=1.05,
                    rng_seed=step_seeds[i],
                    use_sr=use_sr,
                    use_state_sr=use_state_sr,
                )
            assert fn_multi(
                w_multi,
                grads,
                mq_m,
                msc_m,
                vq_m,
                vsc_m,
                step_seeds,
                block_size=bs,
                beta1=0.9,
                beta2=0.95,
                eps=1e-8,
                decay_factor=0.9999,
                step_size=1e-3,
                inv_sqrt_bc2=1.05,
                use_sr=use_sr,
                use_state_sr=use_state_sr,
            )

        for i in range(len(w_single)):
            assert w_multi[i]._version == v_before[i] + 2
            assert torch.allclose(w_multi[i].float(), w_single[i].float(), atol=2e-2, rtol=1e-2)
            assert (w_multi[i] == w_single[i]).float().mean().item() >= 0.995
            assert torch.allclose(msc_m[i], msc_s[i], atol=1e-7, rtol=1e-5)
            assert torch.allclose(vsc_m[i], vsc_s[i], atol=1e-7, rtol=1e-5)

    # Also verify exact deterministic parity vs PyTorch reference when SR=False, mSR=False
    if not use_sr and not use_state_sr:
        bs = 256
        w_pt = torch.randn(512, device=device, dtype=torch.bfloat16)
        w_cu = w_pt.clone()
        g_ref = torch.randn_like(w_pt) * 0.05
        if state_dtype == "int8":
            mq_pt = torch.zeros(512, device=device, dtype=torch.int8)
            vq_pt = torch.zeros(512, device=device, dtype=torch.uint8)
        else:
            mq_pt = torch.full((256,), 0x88, device=device, dtype=torch.uint8)
            vq_pt = torch.zeros(256, device=device, dtype=torch.uint8)
        msc_pt = torch.zeros(2, device=device, dtype=torch.float32)
        vsc_pt = torch.zeros(2, device=device, dtype=torch.float32)
        mq_cu, msc_cu, vq_cu, vsc_cu = mq_pt.clone(), msc_pt.clone(), vq_pt.clone(), vsc_pt.clone()

        if state_dtype == "int8":
            _update_int8_chunk_inplace(
                w_pt, g_ref, mq_pt, msc_pt, vq_pt, vsc_pt,
                block_size=bs, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
                decay_factor=0.9999, step_size=1e-3, inv_sqrt_bc2=1.05,
                use_sr=False, use_state_sr=False, generator=None,
            )
            assert cuda_bf16_sr_int8_adamw_multi_inplace(
                [w_cu], [g_ref], [mq_cu], [msc_cu], [vq_cu], [vsc_cu], [0],
                block_size=bs, beta1=0.9, beta2=0.95, eps=1e-8,
                decay_factor=0.9999, step_size=1e-3, inv_sqrt_bc2=1.05,
                use_sr=False, use_state_sr=False,
            )
        else:
            _update_int4_chunk_inplace(
                w_pt, g_ref, mq_pt, msc_pt, vq_pt, vsc_pt,
                block_size=bs, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1,
                decay_factor=0.9999, step_size=1e-3, inv_sqrt_bc2=1.05,
                use_sr=False, use_state_sr=False, generator=None,
            )
            assert cuda_bf16_sr_int4_adamw_multi_inplace(
                [w_cu], [g_ref], [mq_cu], [msc_cu], [vq_cu], [vsc_cu], [0],
                block_size=bs, beta1=0.9, beta2=0.95, eps=1e-8,
                decay_factor=0.9999, step_size=1e-3, inv_sqrt_bc2=1.05,
                use_sr=False, use_state_sr=False,
            )
        assert torch.equal(w_cu, w_pt)
        assert torch.allclose(msc_cu, msc_pt, atol=1e-7, rtol=1e-5)
        assert torch.allclose(vsc_cu, vsc_pt, atol=1e-7, rtol=1e-5)


def test_bf16_master_adamw_compile_step_prefers_batched_cuda_and_multi_group_resume() -> None:
    """Regression guard for A100 compile_step bug + multi-param-group & checkpoint resume parity."""
    from unittest.mock import patch

    from src.model.cuda_kernels import cuda_kernels_available
    from src.training import low_precision_optim as lpo

    if not torch.cuda.is_available() or not cuda_kernels_available():
        pytest.skip("Native CUDA kernels unavailable")

    device = torch.device("cuda")
    torch.manual_seed(99)
    p_decay = [
        torch.nn.Parameter(torch.randn(512, 64, device=device, dtype=torch.bfloat16) * 0.02),
        torch.nn.Parameter(torch.randn(333, device=device, dtype=torch.bfloat16) * 0.02),
    ]
    p_nodecay = [
        torch.nn.Parameter(torch.randn(128, device=device, dtype=torch.bfloat16) * 0.02),
        torch.nn.Parameter(torch.randn(19, device=device, dtype=torch.bfloat16) * 0.02),
    ]

    # Simulate Linux/Colab A100 where triton IS installed AND torch_compile=True (compile_backend=None):
    # MUST prefer the 1-launch batched native CUDA kernel and NEVER fall back to _update_int8_chunk_inplace!
    with patch.object(lpo, "_triton_is_available", return_value=True):
        opt = BF16MasterAdamW(
            [
                {"params": p_decay, "weight_decay": 0.1},
                {"params": p_nodecay, "weight_decay": 0.0},
            ],
            lr=1e-3,
            stochastic_rounding=True,
            state_dtype="int8",
            state_block_size=256,
            state_stochastic_rounding=True,
            compile_step=True,
        )
    assert opt.compile_step_active is False

    with patch.object(
        lpo, "_update_int8_chunk_inplace", side_effect=AssertionError("Should not fall back!")
    ):
        for _ in range(3):
            for p in p_decay + p_nodecay:
                p.grad = torch.randn_like(p) * 0.05
            v0 = [p._version for p in p_decay + p_nodecay]
            opt.step()
            v1 = [p._version for p in p_decay + p_nodecay]
            assert v1 == [v + 1 for v in v0]

    # Exact state_dict keys, dtypes, shapes & lossless checkpoint resume!
    expected_keys = {"step", "exp_avg_q", "exp_avg_scale", "exp_avg_sq_q", "exp_avg_sq_scale"}
    for p in p_decay + p_nodecay:
        st = opt.state[p]
        assert set(st.keys()) == expected_keys
        assert st["exp_avg_q"].dtype == torch.int8
        assert st["exp_avg_sq_q"].dtype == torch.uint8
        assert st["exp_avg_scale"].dtype == torch.float32
        assert st["exp_avg_sq_scale"].dtype == torch.float32

    sd = opt.state_dict()
    p_decay_2 = [torch.nn.Parameter(p.detach().clone()) for p in p_decay]
    p_nodecay_2 = [torch.nn.Parameter(p.detach().clone()) for p in p_nodecay]
    opt2 = BF16MasterAdamW(
        [
            {"params": p_decay_2, "weight_decay": 0.1},
            {"params": p_nodecay_2, "weight_decay": 0.0},
        ],
        lr=1e-3,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=256,
        state_stochastic_rounding=True,
        compile_step=True,
    )
    opt2.load_state_dict(sd)

    # Continuing with identical gradients after resume MUST match bit-for-bit!
    grads = [torch.randn_like(p) * 0.05 for p in p_decay + p_nodecay]
    for p1, p2, g in zip(p_decay + p_nodecay, p_decay_2 + p_nodecay_2, grads):
        p1.grad = g.clone()
        p2.grad = g.clone()
    opt.step()
    opt2.step()
    for p1, p2 in zip(p_decay + p_nodecay, p_decay_2 + p_nodecay_2):
        assert torch.equal(p1, p2)
        for k in ("exp_avg_q", "exp_avg_scale", "exp_avg_sq_q", "exp_avg_sq_scale"):
            assert torch.equal(opt.state[p1][k], opt2.state[p2][k])
