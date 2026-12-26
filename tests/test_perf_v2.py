"""Unit tests for v2 maximum training throughput optimizations (Paket A-E)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml

from src.config import ConfigValidationError, parse_train_config
from src.data.streaming import build_doc_causal_attn_mask, build_packed_pretrain_labels
from src.model.dummy_model import DummyQwenHybridModel
from src.training.trainer import train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent


class _SimpleMockTok:
    eos_token_id = 0

    def __len__(self) -> int:
        return 128

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (ord(ch) % 90) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i + 31) for i in ids if not (skip_special_tokens and i == 0))


def _make_tiny_mla_raw(tmp_path: Path, **data_overrides: object) -> dict:
    raw = yaml.safe_load((ROOT_DIR / "configs" / "p3b_1b_l4_tier2.yaml").read_text(encoding="utf-8"))
    raw["precision"] = {
        "master_dtype": "fp32",
        "autocast_dtype": "bf16",
        "use_autocast": False,
        "stochastic_rounding": False,
        "optimizer_state_dtype": "fp32",
        "optimizer_state_block_size": 256,
        "optimizer_state_stochastic_rounding": False,
    }
    raw["model"]["vocab_size"] = 128
    raw["model"]["hidden_size"] = 64
    raw["model"]["embed_dim"] = 32
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["mla"]["num_heads"] = 4
    raw["model"]["mla"]["q_lora_rank"] = 32
    raw["model"]["mla"]["kv_lora_rank"] = 16
    raw["model"]["mla"]["qk_nope_head_dim"] = 8
    raw["model"]["mla"]["qk_rope_head_dim"] = 8
    raw["model"]["mla"]["v_head_dim"] = 8
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["model"]["bitlinear"]["rank_align"] = 8
    raw["model"]["bitlinear"]["selective_int8_mm"] = False
    raw["data"]["context_len"] = 8
    raw["data"]["target_len"] = 16
    raw["data"].update(data_overrides)
    raw["training"]["device"] = "cpu"
    raw["training"]["optimizer"] = "adamw"
    raw["training"]["gradient_checkpointing"] = False
    raw["training"]["use_chunked_cross_entropy"] = True
    raw["training"]["chunked_ce_chunk_size"] = 16
    raw["training"]["torch_compile"] = False
    raw["training"]["max_steps"] = 3
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 1
    raw["training"]["warmup_steps"] = 1
    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    raw["checkpoint"]["save_every_steps"] = 10
    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["run_name"] = "paket_a_test"
    raw["generation"] = None
    return raw


def test_paket_a_doc_boundary_labels_and_causal_mask() -> None:
    eos = 0
    # Two packed documents: [5, 6, 0] and [7, 8, 9, 0] and [10]
    full_ids = torch.tensor([[5, 6, 0, 7, 8, 9, 0, 10]], dtype=torch.long)

    labels = build_packed_pretrain_labels(full_ids, eos_token_id=eos, mask_doc_boundaries=True)
    # Position 3 (token 7 right after EOS at pos 2) and Position 7 (token 10 right after EOS at pos 6) MUST be -100;
    # EOS tokens themselves (pos 2 and pos 6) MUST remain supervised!
    expected = torch.tensor([[5, 6, 0, -100, 8, 9, 0, -100]], dtype=torch.long)
    assert torch.equal(labels, expected)

    # Unmasked option returns exact same tensor without altering any token
    unmasked = build_packed_pretrain_labels(full_ids, eos_token_id=eos, mask_doc_boundaries=False)
    assert torch.equal(unmasked, full_ids)

    # Intra-document causal attention mask isolates doc 0 (0..2), doc 1 (3..6), doc 2 (7)
    mask = build_doc_causal_attn_mask(full_ids, eos_token_id=eos)
    assert mask.shape == (1, 1, 8, 8)
    m = mask[0, 0]
    # Pos 2 (EOS of doc 0) attends to 0, 1, 2 only
    assert m[2].tolist() == [True, True, True, False, False, False, False, False]
    # Pos 3 (first token of doc 1) attends ONLY to pos 3 (zero leakage from doc 0!)
    assert m[3].tolist() == [False, False, False, True, False, False, False, False]
    # Pos 5 attends to 3, 4, 5 only
    assert m[5].tolist() == [False, False, False, True, True, True, False, False]
    # Pos 7 (doc 2) attends ONLY to pos 7
    assert m[7].tolist() == [False, False, False, False, False, False, False, True]


def test_paket_a_train_on_context_rejected_on_mamba_and_supervises_pos0(tmp_path: Path) -> None:
    # Reject train_on_context=True on hybrid_mamba
    mamba_raw = yaml.safe_load((ROOT_DIR / "configs" / "m2_local_stream.yaml").read_text(encoding="utf-8"))
    mamba_raw["data"]["train_on_context"] = True
    with pytest.raises(ConfigValidationError, match="train_on_context"):
        parse_train_config(mamba_raw)

    # Verify MLA with train_on_context=True + reset_attention_at_eos=True has zero cross-doc leak
    raw_iso = _make_tiny_mla_raw(
        tmp_path, train_on_context=True, mask_doc_boundaries=True, reset_attention_at_eos=True
    )
    raw_iso["model"]["engram"]["enabled"] = False
    cfg_iso = parse_train_config(raw_iso)
    torch.manual_seed(0)
    model = DummyQwenHybridModel(cfg_iso.model).eval()

    seq_a = torch.tensor([[5, 6, 7, 0, 11, 12, 13, 14]], dtype=torch.long)
    seq_b = torch.tensor([[99, 98, 97, 0, 11, 12, 13, 14]], dtype=torch.long)
    mask_a = build_doc_causal_attn_mask(seq_a, eos_token_id=0)
    mask_b = build_doc_causal_attn_mask(seq_b, eos_token_id=0)
    with torch.no_grad():
        out_a = model(input_ids=seq_a, attn_mask=mask_a, return_logits=True)["logits"]
        out_b = model(input_ids=seq_b, attn_mask=mask_b, return_logits=True)["logits"]
    # Doc 1 positions (4..7) MUST be bit-identical despite completely different Doc 0 tokens!
    assert torch.allclose(out_a[:, 4:, :], out_b[:, 4:, :], atol=1e-5)

    # Verify trainer runs end-to-end with Engram enabled and supervises pos 0..23
    cfg = parse_train_config(
        _make_tiny_mla_raw(tmp_path, train_on_context=True, mask_doc_boundaries=True, reset_attention_at_eos=True)
    )
    records = [{"text": f"Hello packed world sentence {i} with enough tokens! " * 3} for i in range(20)]
    res = train_streaming(
        cfg, tokenizer_override=_SimpleMockTok(), records_override=records, verbose=False
    )
    assert res.end_step == 3
    assert res.final_loss is not None and res.final_loss > 0.0
    csv_text = res.metrics_csv_path.read_text(encoding="utf-8")
    assert "target_tokens_per_sec" in csv_text


def test_paket_b_vectorized_engram_hash_is_bit_exact_and_zero_graph_breaks() -> None:
    from src.model.engram import EngramTable, _HASH_MOD

    eng = EngramTable(hidden_size=64, table_size=512, ngram_orders=(2, 3), num_heads=4, head_dim=8)
    ids = torch.randint(0, 5000, (3, 32), dtype=torch.long)
    fast_idx = eng.compute_hash_indices(ids)

    # Scalar reference matching the exact original loop
    tokens = ids.to(torch.int64) + 1
    padded = torch.nn.functional.pad(tokens, (2, 0), value=0)
    ref_list = []
    t_idx = 0
    for order in eng.ngram_orders:
        slices = [padded[:, (2 - k) : (2 - k + 32)] for k in range(order)]
        for _ in range(eng.num_heads):
            h = eng.hash_seeds[t_idx].expand(3, 32).clone()
            for k in range(order):
                h = torch.remainder(h * eng.hash_mults[t_idx, k] + slices[k], _HASH_MOD)
            ref_list.append(torch.remainder(h, eng.table_size) + eng.table_offsets[t_idx])
            t_idx += 1
    ref_idx = torch.stack(ref_list, dim=-1)
    assert torch.equal(fast_idx, ref_idx)

    if torch.cuda.is_available():
        eng_cu = eng.cuda()
        ids_cu = ids.cuda()
        assert torch.equal(eng_cu.compute_hash_indices(ids_cu).cpu(), ref_idx)

    # Zero Dynamo graph breaks on compute_hash_indices + forward
    torch._dynamo.reset()
    dev = next(eng.parameters()).device
    x = torch.randn(3, 32, 64, device=dev)
    exp = torch._dynamo.explain(lambda h_in, tok_in: eng(h_in, tok_in))(x, ids.to(dev))
    assert exp.graph_break_count == 0
    torch._dynamo.reset()


def test_paket_c_fast_ternary_autograd_parity_cache_invalidation_and_fallbacks() -> None:
    import torch.nn.functional as F
    from src.model.bitlinear import BitLinear
    from src.model.sub1bit import LowRankBitLinear
    from src.model.triton_kernels import (
        fused_quant_act_int8,
        fused_quant_ternary_int8,
        fused_rmsnorm_quant_int8,
        fused_rope_single,
        fused_swiglu,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(11)

    # 1. BitLinear parity: exact on FP32 (<1e-4) and >0.998 cosine parity on BF16 (0.28% boundary weights)
    ref_bl_f32 = BitLinear(64, 64, bias=True, mode="1.58bit", use_int8_mm=False).to(device=device)
    fast_bl_f32 = BitLinear(
        64,
        64,
        bias=True,
        mode="1.58bit",
        use_int8_mm=True,
        fast_ternary_autograd=True,
        cache_quantized_weights=True,
        matmul_backend="auto",
    ).to(device=device)
    fast_bl_f32.load_state_dict(ref_bl_f32.state_dict())
    xf1 = torch.randn(2, 24, 64, device=device, dtype=torch.float32, requires_grad=True)
    xf2 = xf1.detach().clone().requires_grad_(True)
    yf_ref = ref_bl_f32(xf1)
    yf_fast = fast_bl_f32(xf2)
    assert torch.allclose(yf_ref, yf_fast, atol=1e-4, rtol=1e-4)
    dy_f = torch.randn_like(yf_ref)
    yf_ref.backward(dy_f)
    yf_fast.backward(dy_f)
    assert torch.allclose(xf1.grad, xf2.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(ref_bl_f32.weight.grad, fast_bl_f32.weight.grad, atol=1e-4, rtol=1e-4)

    ref_bl = BitLinear(64, 64, bias=True, mode="1.58bit", use_int8_mm=False).to(device=device, dtype=dtype)
    fast_bl = BitLinear(
        64,
        64,
        bias=True,
        mode="1.58bit",
        use_int8_mm=True,
        fast_ternary_autograd=True,
        cache_quantized_weights=True,
        matmul_backend="auto",
    ).to(device=device, dtype=dtype)
    fast_bl.load_state_dict(ref_bl.state_dict())

    x1 = torch.randn(2, 24, 64, device=device, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y_ref = ref_bl(x1)
    y_fast = fast_bl(x2)
    cos_y = torch.nn.functional.cosine_similarity(
        y_ref.float().reshape(-1), y_fast.float().reshape(-1), dim=0
    ).item()
    assert cos_y > 0.998
    assert (y_ref.float() - y_fast.float()).abs().mean().item() < 1.5e-2

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_fast.backward(dy)
    cos_dx = torch.nn.functional.cosine_similarity(
        x1.grad.float().reshape(-1), x2.grad.float().reshape(-1), dim=0
    ).item()
    cos_dw = torch.nn.functional.cosine_similarity(
        ref_bl.weight.grad.float().reshape(-1), fast_bl.weight.grad.float().reshape(-1), dim=0
    ).item()
    assert cos_dx > 0.995 and cos_dw > 0.995

    # 2. Verify cache hit + automatic invalidation when weight is modified in-place (optimizer step)
    key_before = fast_bl._cache_key
    assert key_before is not None
    _ = fast_bl(x2.detach())
    assert fast_bl._cache_key == key_before  # Cache hit!
    with torch.no_grad():
        fast_bl.weight.add_(0.5)  # Simulates in-place optimizer update -> increments _version
    _ = fast_bl(x2.detach())
    assert fast_bl._cache_key != key_before  # Automatically invalidated and refreshed!

    # 3. LowRankBitLinear fast_ternary_autograd + FP8 graceful fallback check (never crashes on sm_86/CPU)
    lr = LowRankBitLinear(
        64,
        64,
        target_bits=0.5,
        rank_align=16,
        fast_ternary_autograd=True,
        cache_quantized_weights=True,
        matmul_backend="fp8",
        use_triton_kernels=True,
    ).to(device=device, dtype=dtype)
    y_lr = lr(x2.detach().clone().requires_grad_(True))
    y_lr.sum().backward()
    assert lr.weight_a.grad is not None and torch.isfinite(lr.weight_a.grad).all()
    assert lr.weight_b.grad is not None and torch.isfinite(lr.weight_b.grad).all()

    # 4. Zero Dynamo graph breaks with fast_ternary_autograd + cache_quantized_weights enabled
    torch._dynamo.reset()
    exp = torch._dynamo.explain(lambda t: lr(t))(x2.detach())
    assert exp.graph_break_count == 0
    torch._dynamo.reset()

    # 5. Triton fallback wrappers parity (RMSNorm+Quant, SwiGLU, RoPE)
    x_2d = torch.randn(16, 64, device=device, dtype=torch.float32)
    nw = torch.ones(64, device=device, dtype=torch.float32)
    q_fused, s_fused = fused_rmsnorm_quant_int8(x_2d, nw, eps=1e-5, use_triton=True)
    x_rn = torch.nn.functional.rms_norm(x_2d, (64,), nw, 1e-5)
    q_sep, s_sep = fused_quant_act_int8(x_rn, eps=1e-5, use_triton=False)
    assert torch.equal(q_fused, q_sep) and torch.allclose(s_fused, s_sep)

    w_q, w_s = fused_quant_ternary_int8(x_2d, eps=1e-5, is_binary=False, use_triton=True)
    assert set(w_q.unique().tolist()).issubset({-1, 0, 1}) and w_s.item() > 0

    g_t = torch.randn(4, 16, device=device, dtype=torch.float32, requires_grad=True)
    u_t = torch.randn(4, 16, device=device, dtype=torch.float32, requires_grad=True)
    assert torch.allclose(fused_swiglu(g_t, u_t, use_triton=True), torch.nn.functional.silu(g_t) * u_t, atol=1e-5)

    r_x = torch.randn(2, 4, 8, 16, device=device, dtype=torch.float32)
    cos = torch.cos(torch.arange(8, device=device, dtype=torch.float32).unsqueeze(-1).expand(8, 16))
    sin = torch.sin(torch.arange(8, device=device, dtype=torch.float32).unsqueeze(-1).expand(8, 16))
    x1_h, x2_h = r_x.chunk(2, dim=-1)
    ref_rope = r_x * cos.unsqueeze(0).unsqueeze(0) + torch.cat([-x2_h, x1_h], dim=-1) * sin.unsqueeze(0).unsqueeze(0)
    assert torch.allclose(fused_rope_single(r_x, cos, sin), ref_rope, atol=1e-5)


def test_paket_d_4bit_optimizer_states_convergence_memory_budget_and_resume() -> None:
    from src.training.low_precision_optim import BF16MasterAdamW, estimate_static_bytes_per_param

    assert estimate_static_bytes_per_param(
        master_dtype="bf16", optimizer="adamw_fused", optimizer_state_dtype="int4", optimizer_state_block_size=256
    ) == pytest.approx(5.03125)
    assert estimate_static_bytes_per_param(
        master_dtype="bf16", optimizer="adamw_fused", optimizer_state_dtype="int4", optimizer_state_block_size=128
    ) == pytest.approx(5.0625)

    for dev_name in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        device = torch.device(dev_name)
        torch.manual_seed(7)
        # Include both block-aligned (1024) and unaligned (333) BF16 params
        p1 = torch.nn.Parameter(torch.randn(1024, device=device, dtype=torch.bfloat16))
        p2 = torch.nn.Parameter(torch.randn(333, device=device, dtype=torch.bfloat16))
        target1 = torch.randn(1024, device=device, dtype=torch.bfloat16) * 0.25
        target2 = torch.randn(333, device=device, dtype=torch.bfloat16) * 0.25

        opt = BF16MasterAdamW(
            [p1, p2],
            lr=5e-2,
            weight_decay=0.01,
            stochastic_rounding=True,
            state_dtype="int4",
            state_block_size=128,
            state_stochastic_rounding=True,
            sr_seed=42,
        )

        init_loss = ((p1.float() - target1.float()).pow(2).mean() + (p2.float() - target2.float()).pow(2).mean()).item()
        for _ in range(50):
            opt.zero_grad(set_to_none=True)
            loss = (p1.float() - target1.float()).pow(2).mean() + (p2.float() - target2.float()).pow(2).mean()
            loss.backward()
            opt.step()
        final_loss = ((p1.float() - target1.float()).pow(2).mean() + (p2.float() - target2.float()).pow(2).mean()).item()
        assert final_loss < init_loss * 0.15

        # Verify exact uint8 packed storage & load_state_dict dtype preservation
        st1 = opt.state[p1]
        assert st1["exp_avg_q"].dtype == torch.uint8 and st1["exp_avg_q"].numel() == 512
        assert st1["exp_avg_sq_q"].dtype == torch.uint8 and st1["exp_avg_sq_q"].numel() == 512
        assert st1["exp_avg_scale"].dtype == torch.float32 and st1["exp_avg_scale"].numel() == 8

        sd = opt.state_dict()
        opt2 = BF16MasterAdamW(
            [p1, p2],
            lr=2e-2,
            weight_decay=0.01,
            stochastic_rounding=True,
            state_dtype="int4",
            state_block_size=128,
            state_stochastic_rounding=True,
            sr_seed=42,
        )
        opt2.load_state_dict(sd)
        assert opt2.state[p1]["exp_avg_q"].dtype == torch.uint8
        assert opt2.state[p1]["exp_avg_scale"].dtype == torch.float32
        assert torch.equal(opt2.state[p1]["exp_avg_q"], st1["exp_avg_q"])


def test_paket_d_selective_op_checkpointing_gradient_parity(tmp_path: Path) -> None:
    cfg = parse_train_config(_make_tiny_mla_raw(tmp_path, train_on_context=True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    m_plain = DummyQwenHybridModel(cfg.model).to(device)
    m_sel = DummyQwenHybridModel(cfg.model).to(device)
    m_sel.load_state_dict(m_plain.state_dict())
    m_sel.set_gradient_checkpointing(True, ratio=1.0, mode="selective_op")

    x = torch.randint(0, 100, (2, 24), device=device)
    l_plain = m_plain(input_ids=x, labels=x)["loss"]
    l_plain.backward()
    l_sel = m_sel(input_ids=x, labels=x)["loss"]
    l_sel.backward()

    assert torch.allclose(l_plain, l_sel, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_sel.named_parameters()):
        assert n1 == n2
        if p1.grad is not None:
            assert p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3)


def test_paket_d_optimizer_bumps_param_version_and_invalidates_weight_cache() -> None:
    """Regression guard: external CUDA/Triton AdamW kernels MUST bump p._version so
    `BitLinear` / `LowRankBitLinear` `cache_quantized_weights=True` never serves stale weights.
    """
    import torch.nn.functional as F
    from src.model.bitlinear import BitLinear
    from src.model.sub1bit import LowRankBitLinear
    from src.training.low_precision_optim import BF16MasterAdamW

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for state_dtype in ("int8", "int4"):
        torch.manual_seed(17)
        bl = BitLinear(
            64,
            64,
            bias=False,
            mode="1.58bit",
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
        ).to(device=device, dtype=torch.bfloat16)
        lr = LowRankBitLinear(
            64,
            64,
            target_bits=0.5,
            rank_align=16,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
        ).to(device=device, dtype=torch.bfloat16)

        opt = BF16MasterAdamW(
            list(bl.parameters()) + list(lr.parameters()),
            lr=1e-1,
            stochastic_rounding=True,
            state_dtype=state_dtype,
            state_block_size=128,
            state_stochastic_rounding=True,
            sr_seed=42,
        )

        x = torch.randn(2, 16, 64, device=device, dtype=torch.bfloat16)
        v_bl_0 = bl.weight._version
        v_a_0 = lr.weight_a._version
        v_b_0 = lr.weight_b._version

        y = lr(bl(x))
        y.pow(2).mean().backward()
        key_bl_0 = bl._cache_key
        key_a_0 = lr._cache_key_a
        key_b_0 = lr._cache_key_b
        assert key_bl_0 is not None and key_a_0 is not None and key_b_0 is not None

        opt.step()
        opt.zero_grad(set_to_none=True)

        assert bl.weight._version == v_bl_0 + 1, f"{state_dtype} AdamW failed exact +1 BitLinear._version bump!"
        assert lr.weight_a._version == v_a_0 + 1, f"{state_dtype} AdamW failed exact +1 weight_a._version bump!"
        assert lr.weight_b._version == v_b_0 + 1, f"{state_dtype} AdamW failed exact +1 weight_b._version bump!"

        # Next forward MUST see new cache keys (cache invalidated & refreshed!)
        _ = lr(bl(x))
        assert bl._cache_key != key_bl_0
        assert lr._cache_key_a != key_a_0
        assert lr._cache_key_b != key_b_0


def test_paket_e_p4_1b_v2_maxspeed_config_meta_device_validation() -> None:
    """Validate configs/p4_1b_v2_maxspeed.yaml against AGENTS.md & 1B architectural invariants."""
    from src.training.low_precision_optim import estimate_static_bytes_per_param

    cfg_path = ROOT_DIR / "configs" / "p4_1b_v2_maxspeed.yaml"
    assert cfg_path.is_file()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = parse_train_config(raw)

    # AGENTS.md hard rules
    assert cfg.data.streaming is True
    assert cfg.checkpoint.save_total_limit == 2
    assert cfg.precision.master_dtype == "bf16"
    assert cfg.precision.stochastic_rounding is True
    assert cfg.precision.optimizer_state_dtype == "int8"
    assert cfg.precision.optimizer_state_stochastic_rounding is True

    # v2 speed flags
    assert cfg.data.train_on_context is True
    assert cfg.data.mask_doc_boundaries is True
    assert cfg.data.reset_attention_at_eos is False
    assert cfg.model.bitlinear.fast_ternary_autograd is True
    assert cfg.model.bitlinear.cache_quantized_weights is True
    assert cfg.model.bitlinear.matmul_backend == "auto"
    assert cfg.model.bitlinear.use_triton_kernels is True
    assert cfg.training.use_chunked_cross_entropy is True
    assert cfg.training.compile_mode == "regional"
    assert cfg.training.gradient_checkpointing_mode == "block"

    b_per_p = estimate_static_bytes_per_param(
        master_dtype=cfg.precision.master_dtype,
        optimizer=cfg.training.optimizer,
        optimizer_state_dtype=cfg.precision.optimizer_state_dtype,
        optimizer_state_block_size=cfg.precision.optimizer_state_block_size,
    )
    assert b_per_p == pytest.approx(6.03125)

    # Zero-VRAM meta-device instantiation check: exact 976.65M real / 1.86B virtual / 0.6434 EffBits
    with torch.device("meta"):
        m = DummyQwenHybridModel(cfg.model)
    counts = m.parameter_breakdown()
    q_stats = m.quantization_stats()
    assert 970_000_000 <= counts["total"] <= 985_000_000
    assert 1_850_000_000 <= q_stats["virtual_total_params"] <= 1_875_000_000
    assert q_stats["effective_bits_per_param"] == pytest.approx(0.6434, abs=1e-3)
    assert cfg.logging.timestamped_naming is True


def test_timestamped_hierarchical_logging_resume_and_compare_runs(tmp_path: Path) -> None:
    """Verify chronological run_id naming, GPU tags, seamless resume appending, and compare_runs."""
    from datetime import datetime
    import json

    from scripts.compare_runs import load_run_rows
    from src.training.metrics import (
        build_precision_tag,
        build_timestamped_run_id,
        short_gpu_tag,
    )

    assert short_gpu_tag("NVIDIA L4") == "L4"
    assert short_gpu_tag("NVIDIA GeForce RTX 3060") == "RTX3060"
    assert short_gpu_tag("NVIDIA GeForce RTX 5090") == "RTX5090"
    assert short_gpu_tag("NVIDIA RTX PRO 6000 Blackwell Workstation Edition") == "RTXPRO6000"
    assert short_gpu_tag("cpu") == "CPU"

    ptag = build_precision_tag(master_dtype="bf16", optimizer_state_dtype="int8", matmul_backend="auto")
    assert ptag == "bf16-int8-auto"
    rid = build_timestamped_run_id(
        "p4_1b_v2_maxspeed",
        "NVIDIA L4",
        ptag,
        now=datetime(2026, 12, 25, 10, 30),
    )
    assert rid == "2026-12-25_10-30_p4_1b_v2_maxspeed_L4_bf16-int8-auto"

    # End-to-end 2-phase resume test: Phase 1 (steps 1->2), Phase 2 (resume 2->4) -> SAME folder & CSV!
    raw = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw["training"]["max_steps"] = 4
    raw["checkpoint"]["save_every_steps"] = 2
    raw["checkpoint"]["resume_from_checkpoint"] = True
    raw["logging"]["run_name"] = "hier_test_run"
    raw["logging"]["timestamped_naming"] = True
    raw["logging"]["log_every_steps"] = 1
    cfg = parse_train_config(raw)
    records = [{"text": f"Chronological logging test sentence {i} with tokens! " * 3} for i in range(20)]

    r1 = train_streaming(
        cfg, tokenizer_override=_SimpleMockTok(), records_override=records, stop_at_step=2, verbose=False
    )
    assert r1.end_step == 2
    assert r1.metrics_csv_path.name.endswith("_metrics.csv")
    assert r1.summary_json_path.name.endswith("_summary.json")
    assert "hier_test_run_CPU_" in r1.metrics_csv_path.parent.name
    assert r1.metrics_csv_path.name.startswith(r1.metrics_csv_path.parent.name)

    r2 = train_streaming(
        cfg, tokenizer_override=_SimpleMockTok(), records_override=records, stop_at_step=4, verbose=False
    )
    assert r2.start_step == 2 and r2.end_step == 4
    # Must resume into the EXACT same timestamped directory & CSV (zero duplicate folders!)
    assert r2.metrics_csv_path == r1.metrics_csv_path
    assert r2.summary_json_path == r1.summary_json_path
    csv_lines = r2.metrics_csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_lines) == 1 + 4  # header + steps 1..4
    run_dirs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1

    # Add a legacy summary.json alongside and verify compare_runs discovers both & matches prefix!
    legacy_dir = tmp_path / "runs" / "legacy_run"
    legacy_dir.mkdir(parents=True)
    summary_data = json.loads(r2.summary_json_path.read_text(encoding="utf-8"))
    assert summary_data["base_run_name"] == "hier_test_run"
    legacy_summary = dict(summary_data)
    legacy_summary["run_name"] = "legacy_run"
    legacy_summary["run_id"] = "legacy_run"
    legacy_summary["base_run_name"] = "legacy_run"
    legacy_summary["timestamp_utc"] = "2026-01-01T00:00:00+00:00"
    (legacy_dir / "summary.json").write_text(json.dumps(legacy_summary), encoding="utf-8")

    rows_all = load_run_rows(tmp_path / "runs", sort_by="time")
    assert len(rows_all) == 2
    assert rows_all[0].run_name == "legacy_run"  # Chronologically first!
    assert "hier_test_run" in rows_all[1].run_name

    rows_pref = load_run_rows(tmp_path / "runs", prefix="hier_test_")
    assert len(rows_pref) == 1
    assert "hier_test_run" in rows_pref[0].run_name


def test_fp8_ternary_linear_casts_int8_via_bf16_for_triton_inductor() -> None:
    """Regression guard: Triton/Inductor rejects direct int8 -> float8_e4m3fn casts."""
    import inspect
    from unittest.mock import patch

    from src.model.bitlinear import BitLinear
    from src.model.sub1bit import LowRankBitLinear
    from src.model.triton_kernels import fp8_ternary_linear_fwd, fp8_ternary_linear_fwd_with_cache

    src_wrap = inspect.getsource(fp8_ternary_linear_fwd)
    src_core = inspect.getsource(fp8_ternary_linear_fwd_with_cache)
    src_bl = inspect.getsource(BitLinear.refresh_quantized_weight_cache)
    src_lr = inspect.getsource(LowRankBitLinear._refresh_one)
    for src in (src_wrap, src_core, src_bl, src_lr):
        assert "w_i8.to(torch.float8_e4m3fn)" not in src
        assert "_i8.to(torch.float8_e4m3fn)" not in src
    assert ".to(torch.bfloat16).to(torch.float8_e4m3fn)" in src_core
    assert ".to(torch.bfloat16).to(torch.float8_e4m3fn)" in src_bl
    assert ".to(torch.bfloat16).to(torch.float8_e4m3fn)" in src_lr

    # Verify exact ternary {-1, 0, +1} preservation & column-major layout passed to _scaled_mm
    captured: dict[str, torch.Tensor] = {}

    def _fake_scaled_mm(a: torch.Tensor, b: torch.Tensor, **kwargs: object) -> torch.Tensor:
        captured["a"] = a
        captured["b"] = b
        return torch.zeros((a.shape[0], b.shape[1]), dtype=kwargs["out_dtype"])  # type: ignore[arg-type]

    x = torch.randn(32, 32, dtype=torch.bfloat16)
    w_i8 = torch.randint(-1, 2, (48, 32), dtype=torch.int8)
    sw = torch.tensor(0.25, dtype=torch.float32)

    with patch.object(torch, "_scaled_mm", side_effect=_fake_scaled_mm):
        y = fp8_ternary_linear_fwd(x, w_i8, sw, bias=None, eps=1e-5, out_dtype=torch.bfloat16)

    assert y.shape == (32, 48)
    assert captured["a"].dtype == torch.float8_e4m3fn and captured["a"].is_contiguous()
    assert captured["b"].dtype == torch.float8_e4m3fn and captured["b"].shape == (32, 48)
    assert captured["b"].stride() == (1, 32)  # exact column-major layout for cuBLASLt _scaled_mm
    assert torch.equal(captured["b"].t().to(torch.bfloat16).to(torch.int8), w_i8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for native CUDA kernel parity test")
def test_vectorized_cuda_quant_act_swiglu_and_rmsnorm_parity() -> None:
    """Verify 128-bit vectorized CUDA C kernels (quant_act, SwiGLU, RMSNorm+Quant, SwiGLU+RMSNorm)."""
    from src.model.cuda_kernels import (
        cuda_kernels_available,
        cuda_quant_act_int8_bf16,
        cuda_rmsnorm_bwd_scaled_bf16,
        cuda_rmsnorm_quant_int8_rstd_bf16,
        cuda_swiglu_rmsnorm_bwd_scaled_bf16,
        cuda_swiglu_rmsnorm_quant_int8_rstd_bf16,
    )
    from src.model.triton_kernels import fused_swiglu

    if not cuda_kernels_available():
        pytest.skip("nvcc native CUDA kernels unavailable in this environment")

    device = torch.device("cuda")
    torch.manual_seed(2026)

    # 1. quant_act_int8 across all dispatch regimes (half-warp, warp, blk-cached, 2-pass vec, odd tail)
    for m, k in [(1, 128), (33, 128), (65, 256), (64, 576), (64, 2048), (64, 6656), (8, 8200), (19, 133)]:
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        res = cuda_quant_act_int8_bf16(x, eps=1e-5)
        assert res is not None
        y_cu, sx_cu = res
        xf = x.float()
        sx_ref = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        y_ref = torch.clamp(torch.round(xf * (127.0 / sx_ref)), -128.0, 127.0).to(torch.int8)
        assert (sx_cu - sx_ref).abs().max().item() < 1e-6
        assert (y_cu.int() - y_ref.int()).abs().max().item() <= 1
        assert (y_cu != y_ref).float().mean().item() < 1e-3

    # 2. Vectorized SwiGLU fwd + bwd (aligned & unaligned odd tail)
    for shape in [(64, 6656), (3, 17)]:
        g = torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
        u = torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(shape, device=device, dtype=torch.bfloat16)
        y = fused_swiglu(g, u, use_triton=True)
        y.backward(dy)

        gf = g.detach().float().requires_grad_(True)
        uf = u.detach().float().requires_grad_(True)
        yf = torch.nn.functional.silu(gf) * uf
        yf.backward(dy.float())
        assert torch.equal(y, yf.to(torch.bfloat16))
        assert torch.allclose(g.grad.float(), gf.grad.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)
        assert torch.allclose(u.grad.float(), uf.grad.to(torch.bfloat16).float(), atol=1e-2, rtol=1e-2)

    # 3. Fused RMSNorm+QuantAct fwd + Scaled RMSNorm bwd (including partial need_dx/need_dw flags)
    for m, k in [(37, 128), (64, 576), (64, 2048), (64, 6656)]:
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        w = torch.randn(k, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        dx_raw = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        sw = torch.tensor(0.137, device=device, dtype=torch.float32)

        fwd_res = cuda_rmsnorm_quant_int8_rstd_bf16(x, w, 1e-5, 1e-5, return_rstd=True)
        assert fwd_res is not None
        y_i8, sx, rstd = fwd_res
        assert rstd is not None
        bwd_res = cuda_rmsnorm_bwd_scaled_bf16(
            dx_raw, sw, x, w, rstd, need_dx=True, need_dw=True, dw_dtype=torch.float32
        )
        assert bwd_res is not None
        dx_cu, dw_cu = bwd_res

        xf = x.float().requires_grad_(True)
        wf = w.float().requires_grad_(True)
        rn = torch.nn.functional.rms_norm(xf, (k,), wf, 1e-5)
        sx_ref = rn.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        yi8_ref = torch.clamp(torch.round(rn.detach() * (127.0 / sx_ref)), -128.0, 127.0).to(torch.int8)
        rn.backward(dx_raw.float() * sw)
        assert (sx - sx_ref).abs().max().item() < 1e-4
        assert (y_i8.int() - yi8_ref.int()).abs().max().item() <= 1
        assert torch.allclose(dx_cu.float(), xf.grad, atol=2e-2, rtol=2e-2)
        assert torch.allclose(dw_cu.float(), wf.grad, atol=2e-3, rtol=2e-3)

        # Verify partial need_dx=False / need_dw=False modes
        dx_only, dw_none = cuda_rmsnorm_bwd_scaled_bf16(
            dx_raw, sw, x, w, rstd, need_dx=True, need_dw=False, dw_dtype=torch.bfloat16
        )
        assert dw_none is None and torch.equal(dx_only, dx_cu)
        dx_none, dw_only = cuda_rmsnorm_bwd_scaled_bf16(
            dx_raw, sw, x, w, rstd, need_dx=False, need_dw=True, dw_dtype=torch.float32
        )
        assert dx_none is None and torch.allclose(dw_only, dw_cu, atol=1e-5, rtol=1e-5)

    # 4. Fused SwiGLU + RMSNorm + QuantAct fwd + bwd parity
    for m, k in [(37, 256), (64, 6656)]:
        g = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        u = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        w = torch.randn(k, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        dx_raw = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        sw = torch.tensor(0.143, device=device, dtype=torch.float32)

        y_i8, sx, rstd = cuda_swiglu_rmsnorm_quant_int8_rstd_bf16(g, u, w, 1e-5, 1e-5)
        dg_cu, du_cu, dw_cu = cuda_swiglu_rmsnorm_bwd_scaled_bf16(
            dx_raw, sw, g, u, w, rstd, need_dg=True, need_du=True, need_dw=True, dw_dtype=torch.float32
        )

        gf = g.float().requires_grad_(True)
        uf = u.float().requires_grad_(True)
        wf = w.float().requires_grad_(True)
        rn = torch.nn.functional.rms_norm(torch.nn.functional.silu(gf) * uf, (k,), wf, 1e-5)
        sx_ref = rn.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        yi8_ref = torch.clamp(torch.round(rn.detach() * (127.0 / sx_ref)), -128.0, 127.0).to(torch.int8)
        rn.backward(dx_raw.float() * sw)
        assert (sx - sx_ref).abs().max().item() < 1e-4
        assert (y_i8.int() - yi8_ref.int()).abs().max().item() <= 1
        assert torch.allclose(dg_cu.float(), gf.grad, atol=3e-2, rtol=2e-2)
        assert torch.allclose(du_cu.float(), uf.grad, atol=3e-2, rtol=2e-2)
        assert torch.allclose(dw_cu.float(), wf.grad, atol=1e-2, rtol=1e-2)


def test_shared_prequant_swiglu_mlp_mla_fused_rmsnorm_and_checkpoint_invariance() -> None:
    """Verify shared-input pre-quantization, fused RMSNorm+Quant/SwiGLU gradient parity,
    0 Dynamo graph breaks, and 100% state_dict key/shape/dtype compatibility.
    """
    import copy

    from src.model.bitlinear import prequantize_shared_act
    from src.model.dummy_model import HybridTransformerBlock

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    raw = yaml.safe_load((ROOT_DIR / "configs" / "p4_1b_v2_maxspeed.yaml").read_text(encoding="utf-8"))
    raw["model"]["vocab_size"] = 256
    raw["model"]["hidden_size"] = 256
    raw["model"]["embed_dim"] = 128
    raw["model"]["intermediate_size"] = 512
    raw["model"]["num_layers"] = 3
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["mla"] = {
        "num_heads": 4,
        "kv_lora_rank": 64,
        "q_lora_rank": 128,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 64,
    }
    raw["model"]["engram"]["enabled"] = False
    raw["model"]["engram"]["layer_indices"] = [1]
    raw["model"]["bitlinear"]["rank_align"] = 32
    cfg_fast = parse_train_config(raw)

    raw_base = copy.deepcopy(raw)
    raw_base["model"]["bitlinear"]["fast_ternary_autograd"] = False
    raw_base["model"]["bitlinear"]["use_triton_kernels"] = False
    cfg_base = parse_train_config(raw_base)

    # 1. Exact state_dict key/shape/dtype invariance (100% checkpoint compatibility)
    m_fast = DummyQwenHybridModel(cfg_fast.model)
    m_base = DummyQwenHybridModel(cfg_base.model)
    sd_fast = m_fast.state_dict()
    sd_base = m_base.state_dict()
    assert list(sd_fast.keys()) == list(sd_base.keys())
    for k in sd_fast:
        assert sd_fast[k].shape == sd_base[k].shape
        assert sd_fast[k].dtype == sd_base[k].dtype

    # 2. Both Edge (BitLinear) and Inner (LowRankBitLinear) blocks: parity & 0 graph breaks
    for blk_idx in (0, 1):
        torch.manual_seed(55 + blk_idx)
        blk = HybridTransformerBlock(cfg_fast.model, layer_idx=blk_idx).to(device=device, dtype=dtype)

        # 2a. Shared pre-quant gate_proj & up_proj must be 100% bit-exact vs separate calls
        x_a = torch.randn(2, 16, 256, device=device, dtype=dtype, requires_grad=True)
        x_b = x_a.detach().clone().requires_grad_(True)
        mlp_copy = copy.deepcopy(blk.mlp)
        pq = prequantize_shared_act(
            x_a, eps=blk.mlp.gate_proj.eps, use_triton=blk.mlp.gate_proj.use_triton_kernels
        )
        ga = blk.mlp.gate_proj(x_a, prequant_act=pq)
        ua = blk.mlp.up_proj(x_a, prequant_act=pq)
        gb = mlp_copy.gate_proj(x_b)
        ub = mlp_copy.up_proj(x_b)
        assert torch.equal(ga, gb) and torch.equal(ua, ub)
        grad_s = torch.randn_like(ga)
        (ga + ua).backward(grad_s)
        (gb + ub).backward(grad_s)
        assert torch.equal(x_a.grad, x_b.grad)

        # 2b. Full SwiGLUMLP (shared prequant + fused SwiGLU+RMSNorm+QuantAct) vs unfused ref
        mlp_opt = copy.deepcopy(blk.mlp)
        mlp_ref = copy.deepcopy(blk.mlp)
        for p in mlp_opt.parameters():
            p.grad = None
        for p in mlp_ref.parameters():
            p.grad = None
        x1 = torch.randn(4, 24, 256, device=device, dtype=dtype, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = mlp_opt(x1)
        dy = torch.randn_like(y1)
        y1.backward(dy)
        y2 = mlp_ref.down_proj(torch.nn.functional.silu(mlp_ref.gate_proj(x2)) * mlp_ref.up_proj(x2))
        y2.backward(dy)
        assert torch.nn.functional.cosine_similarity(
            y1.float().reshape(-1), y2.float().reshape(-1), dim=0
        ).item() > 0.999
        assert torch.nn.functional.cosine_similarity(
            x1.grad.float().reshape(-1), x2.grad.float().reshape(-1), dim=0
        ).item() > 0.999
        for (n1, p1), (_, p2) in zip(mlp_opt.named_parameters(), mlp_ref.named_parameters()):
            assert p1.grad is not None and p2.grad is not None
            assert torch.nn.functional.cosine_similarity(
                p1.grad.float().reshape(-1), p2.grad.float().reshape(-1), dim=0
            ).item() > 0.999, f"SwiGLUMLP grad mismatch on {n1}"

        # 2c. Full MLA (shared w_dq+w_dkv prequant + fused q_norm/kv_norm) vs unfused ref
        mla_opt = copy.deepcopy(blk.attn)
        mla_ref = copy.deepcopy(blk.attn)
        x1 = torch.randn(4, 24, 256, device=device, dtype=dtype, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        cos_t = torch.ones(24, 32, device=device, dtype=dtype)
        sin_t = torch.zeros(24, 32, device=device, dtype=dtype)
        y_mla, _ = mla_opt(x1, cos_t, sin_t)
        dy_m = torch.randn_like(y_mla)
        y_mla.backward(dy_m)

        c_q = mla_ref.q_norm(mla_ref.w_dq(x2))
        q_all = mla_ref.w_uq(c_q).view(4, 24, 4, 64).transpose(1, 2)
        c_kv = mla_ref.kv_norm(mla_ref.w_dkv(x2))
        kr = mla_ref.w_kr(x2).view(4, 24, 1, 32).transpose(1, 2).expand(-1, 4, -1, -1)
        kv_all = mla_ref.w_ukv(c_kv).view(4, 24, 4, 96).transpose(1, 2)
        k_nope, v = torch.split(kv_all, [32, 64], dim=-1)
        k = torch.cat([k_nope, kr], dim=-1)
        ao = torch.nn.functional.scaled_dot_product_attention(q_all, k, v, is_causal=True)
        y_ref = mla_ref.w_o(ao.transpose(1, 2).contiguous().view(4, 24, 256))
        y_ref.backward(dy_m)

        assert torch.nn.functional.cosine_similarity(
            y_mla.float().reshape(-1), y_ref.float().reshape(-1), dim=0
        ).item() > 0.999
        assert torch.nn.functional.cosine_similarity(
            x1.grad.float().reshape(-1), x2.grad.float().reshape(-1), dim=0
        ).item() > 0.999
        for (n1, p1), (_, p2) in zip(mla_opt.named_parameters(), mla_ref.named_parameters()):
            assert p1.grad is not None and p2.grad is not None
            assert torch.nn.functional.cosine_similarity(
                p1.grad.float().reshape(-1), p2.grad.float().reshape(-1), dim=0
            ).item() > 0.998, f"MLA grad mismatch on {n1}"

        # 2d. Input with requires_grad=False must still populate norm.weight.grad & linear weight grads
        mlp_nograd_in = copy.deepcopy(blk.mlp)
        x_ng = torch.randn(2, 16, 256, device=device, dtype=dtype, requires_grad=False)
        mlp_nograd_in(x_ng).sum().backward()
        for n, p in mlp_nograd_in.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing grad on {n}"

        # 2e. Zero Dynamo graph breaks on full HybridTransformerBlock
        torch._dynamo.reset()
        ids = torch.randint(0, 256, (2, 24), device=device)
        exp = torch._dynamo.explain(lambda h: blk(h, cos_t, sin_t, ids, 0))(x1.detach())
        assert exp.graph_break_count == 0
def test_compiled_weight_cache_zero_breaks_zero_recompiles_and_clean_state_dict(
    tmp_path: Path,
) -> None:
    """Verify compile-safe pre-scaled weight cache: 0 graph breaks, 0 recompiles, 0 stale weights, 0 state_dict keys."""
    import torch.nn.functional as F
    from src.model.bitlinear import BitLinear
    from src.model.sub1bit import LowRankBitLinear

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    raw = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw["precision"]["master_dtype"] = "bf16" if device.type == "cuda" else "fp32"
    raw["precision"]["use_autocast"] = device.type == "cuda"
    raw["precision"]["stochastic_rounding"] = device.type == "cuda"
    raw["precision"]["optimizer_state_dtype"] = "int8" if device.type == "cuda" else "fp32"
    raw["precision"]["optimizer_state_stochastic_rounding"] = device.type == "cuda"
    raw["model"]["bitlinear"]["fast_ternary_autograd"] = True
    raw["model"]["bitlinear"]["cache_quantized_weights"] = True
    raw["model"]["bitlinear"]["selective_int8_mm"] = True
    raw["training"]["device"] = device_str
    raw["training"]["optimizer"] = "adamw_fused" if device.type == "cuda" else "adamw"
    cfg = parse_train_config(raw)

    torch.manual_seed(101)
    m_eager = DummyQwenHybridModel(cfg.model).to(device)
    m_comp = DummyQwenHybridModel(cfg.model).to(device)
    if dtype != torch.float32:
        for p in m_eager.parameters():
            p.data = p.data.to(dtype)
        for p in m_comp.parameters():
            p.data = p.data.to(dtype)
    m_comp.load_state_dict(m_eager.state_dict())

    keys_before = {k: (v.shape, v.dtype) for k, v in m_comp.state_dict().items()}
    refreshed_1 = m_comp.refresh_quantized_weight_cache(
        compute_dtype=dtype, enable_compiled_cache=True
    )
    assert refreshed_1 > 0
    # Immediate second call before optimizer step must be a 0-work cache hit
    assert m_comp.refresh_quantized_weight_cache(compute_dtype=dtype, enable_compiled_cache=True) == 0

    # state_dict keys, shapes, and dtypes MUST be 100% unchanged (checkpoint compatible!)
    keys_after = {k: (v.shape, v.dtype) for k, v in m_comp.state_dict().items()}
    assert keys_before == keys_after

    # BF16-only projections must NOT waste VRAM caching w_i8
    for mod in m_comp.modules():
        if isinstance(mod, BitLinear) and not (mod.use_int8_mm or mod.use_fp8_mm):
            assert mod._cached_w_i8 is None
            assert mod._cached_w_scaled is not None
        elif isinstance(mod, LowRankBitLinear):
            if not (mod.use_int8_mm_a or mod.use_fp8_mm_a):
                assert mod._cached_wa_i8 is None and mod._cached_wa_scaled is not None
            if not (mod.use_int8_mm_b or mod.use_fp8_mm_b):
                assert mod._cached_wb_i8 is None and mod._cached_wb_scaled is not None

    x = torch.randint(0, 128, (2, 24), device=device, dtype=torch.long)

    # Zero Dynamo graph breaks with compiled weight cache active
    torch._dynamo.reset()
    exp = torch._dynamo.explain(
        lambda ids: m_comp(input_ids=ids, labels=ids, return_logits=False)["loss"]
    )(x)
    assert exp.graph_break_count == 0, f"Unexpected breaks: {exp.break_reasons}"
    torch._dynamo.reset()

    compile_calls = 0

    def _counting_backend(gm: torch.fx.GraphModule, ex_inputs: list[torch.Tensor]):
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    mc = torch.compile(m_comp, backend=_counting_backend, dynamic=False)
    opt_e = torch.optim.AdamW(m_eager.parameters(), lr=1e-2)
    opt_c = torch.optim.AdamW(m_comp.parameters(), lr=1e-2)

    losses_e: list[float] = []
    losses_c: list[float] = []
    for step in range(3):
        opt_e.zero_grad(set_to_none=True)
        opt_c.zero_grad(set_to_none=True)
        r_e = m_eager.refresh_quantized_weight_cache(compute_dtype=dtype, enable_compiled_cache=False)
        r_c = m_comp.refresh_quantized_weight_cache(compute_dtype=dtype, enable_compiled_cache=True)
        if step > 0:
            assert r_e > 0 and r_c > 0
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            le = m_eager(input_ids=x, labels=x, return_logits=False)["loss"]
            lc = mc(input_ids=x, labels=x, return_logits=False)["loss"]
        le.backward()
        lc.backward()
        opt_e.step()
        opt_c.step()
        losses_e.append(float(le.item()))
        losses_c.append(float(lc.item()))
        if step == 0:
            calls_after_step0 = compile_calls

    # ZERO recompilations across optimizer steps (in-place buffer refresh preserves data_ptr!)
    assert compile_calls == calls_after_step0
    # Loss MUST actually decrease and match eager (zero stale weights!)
    assert losses_c[-1] < losses_c[0]
    for le_v, lc_v in zip(losses_e, losses_c):
        assert abs(le_v - lc_v) < 5e-3
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 autocast RMSNorm test")
def test_rmsnorm_cuda_autocast_bf16_zero_upcast_bit_exact() -> None:
    """Verify RMSNorm stays BF16 under CUDA BF16 autocast with 0.0 bit-exact output & grad parity."""
    from src.model.bitlinear import RMSNorm

    torch.manual_seed(7)
    for w_dtype in (torch.bfloat16, torch.float32):
        rn = RMSNorm(128, eps=1e-6).cuda()
        rn.weight.data = rn.weight.data.to(w_dtype)

        x = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = rn.weight.detach().clone().requires_grad_(True)
        dy = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = rn(x)
        assert y.dtype == torch.bfloat16
        y.backward(dy)

        y_ref = torch.nn.functional.rms_norm(x_ref.float(), (128,), w_ref.float(), 1e-6)
        y_ref.backward(dy.float())

        assert (y - y_ref.bfloat16()).abs().max().item() == 0.0
        assert (x.grad.float() - x_ref.grad.float()).abs().max().item() == 0.0
        assert rn.weight.grad is not None and rn.weight.grad.dtype == w_dtype
        # Weight enters F.rms_norm in BF16 (same as original self.weight.to(x.dtype)) -> exact BF16 grad parity
        assert (rn.weight.grad.float() - w_ref.grad.bfloat16().float()).abs().max().item() == 0.0

    # Zero Dynamo graph breaks
    rn_b = RMSNorm(128, eps=1e-6).cuda()
    rn_b.weight.data = rn_b.weight.data.to(torch.bfloat16)
    x_d = torch.randn(2, 16, 128, device="cuda", dtype=torch.bfloat16)
    torch._dynamo.reset()

    def _fn(t: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return rn_b(t)

    exp = torch._dynamo.explain(_fn)(x_d)
    assert exp.graph_break_count == 0
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused MLA/quant kernel parity")
def test_fused_mla_and_quant_kernels_cuda_parity_and_zero_breaks() -> None:
    """Verify forward+backward parity & 0 Dynamo graph breaks for new 1-pass CUDA kernels."""
    from src.model.triton_kernels import (
        fused_dequant_act_int8,
        fused_int32_dequant_epilogue,
        fused_mla_kv_assemble,
        fused_mla_q_rope_transpose,
        fused_quant_act_int8_and_dequant,
        fused_rope_single,
    )

    torch.manual_seed(21)
    # 1. Quant+dequant + dequant + int32 epilogue
    x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    xi8, sx, xq = fused_quant_act_int8_and_dequant(x, eps=1e-5, use_triton=False)
    xq2 = fused_dequant_act_int8(xi8, sx, torch.bfloat16, use_triton=False)
    assert torch.equal(xq, xq2)

    w_i8 = torch.randint(-1, 2, (64, 128), device="cuda", dtype=torch.int8)
    sw = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    y32 = torch._int_mm(xi8, w_i8.t())
    bias = torch.randn(64, device="cuda", dtype=torch.bfloat16)
    y_ep = fused_int32_dequant_epilogue(y32, sx, sw, bias, torch.bfloat16, use_triton=False)
    y_ref = (y32.float() * (sx * (sw / 127.0)) + bias.float()).to(torch.bfloat16)
    assert torch.allclose(y_ep, y_ref, atol=1e-2, rtol=1e-2)

    # 2. Fused MLA Q RoPE transpose & KV assemble fwd+bwd parity
    cos = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
    q_raw = torch.randn(2, 16, 4, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q_raw_ref = q_raw.detach().clone().requires_grad_(True)
    q_fused = fused_mla_q_rope_transpose(q_raw, cos, sin, 96, 32)
    q_all = q_raw_ref.transpose(1, 2)
    qn, qr = q_all.split([96, 32], dim=-1)
    qr1, qr2 = qr.chunk(2, dim=-1)
    c1, c2 = cos.unsqueeze(0).unsqueeze(0).chunk(2, dim=-1)
    s1, s2 = sin.unsqueeze(0).unsqueeze(0).chunk(2, dim=-1)
    q_ref = torch.cat([qn, torch.cat([qr1 * c1 - qr2 * s1, qr2 * c2 + qr1 * s2], dim=-1)], dim=-1)
    assert torch.allclose(q_fused, q_ref, atol=2e-2, rtol=2e-2)
    dq = torch.randn_like(q_fused)
    q_fused.backward(dq)
    q_ref.backward(dq)
    assert torch.allclose(q_raw.grad, q_raw_ref.grad, atol=2e-2, rtol=2e-2)

    kv_raw = torch.randn(2, 16, 4, 224, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kr = torch.randn(2, 1, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kv_raw_ref = kv_raw.detach().clone().requires_grad_(True)
    kr_ref = kr.detach().clone().requires_grad_(True)
    k_f, v_f = fused_mla_kv_assemble(kv_raw, kr, 96, 32, 128)
    kn_r, v_r = kv_raw_ref.transpose(1, 2).split([96, 128], dim=-1)
    k_r = torch.cat([kn_r, kr_ref.expand(-1, 4, -1, -1)], dim=-1)
    assert torch.equal(k_f, k_r) and torch.equal(v_f, v_r)
    dk = torch.randn_like(k_f)
    dv = torch.randn_like(v_f)
    (k_f * dk).sum().add((v_f * dv).sum()).backward()
    (k_r * dk).sum().add((v_r * dv).sum()).backward()
    assert torch.equal(kv_raw.grad, kv_raw_ref.grad)
    assert torch.allclose(kr.grad, kr_ref.grad, atol=2e-2, rtol=2e-2)

    # 3. Zero Dynamo graph breaks on all fused wrappers
    torch._dynamo.reset()

    def _dyn_fn(qr_in: torch.Tensor, kvr_in: torch.Tensor, kr_in: torch.Tensor) -> torch.Tensor:
        q_o = fused_mla_q_rope_transpose(qr_in, cos, sin, 96, 32)
        kr_rot = fused_rope_single(kr_in, cos, sin)
        k_o, v_o = fused_mla_kv_assemble(kvr_in, kr_rot, 96, 32, 128)
        return q_o.sum() + k_o.sum() + v_o.sum()

    exp = torch._dynamo.explain(_dyn_fn)(q_raw.detach(), kv_raw.detach(), kr.detach())
    assert exp.graph_break_count == 0
    torch._dynamo.reset()


def test_compile_modes_config_validation_and_cudagraphs_ga2_parity(tmp_path: Path) -> None:
    """Validate new opt-in compile_mode values and verify GA=2 CUDA Graph training parity."""
    for valid_mode in (
        "default",
        "regional",
        "reduce_overhead",
        "regional_cudagraphs",
        "max_autotune_no_cudagraphs",
    ):
        raw = _make_tiny_mla_raw(tmp_path, train_on_context=True)
        raw["training"]["compile_mode"] = valid_mode
        cfg = parse_train_config(raw)
        assert cfg.training.compile_mode == valid_mode

    bad = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    bad["training"]["compile_mode"] = "nonexistent_mode"
    with pytest.raises(ConfigValidationError, match="compile_mode"):
        parse_train_config(bad)

    if not torch.cuda.is_available():
        return

    device = torch.device("cuda")
    raw_cu = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw_cu["precision"]["master_dtype"] = "bf16"
    raw_cu["precision"]["use_autocast"] = True
    raw_cu["precision"]["stochastic_rounding"] = True
    raw_cu["precision"]["optimizer_state_dtype"] = "int8"
    raw_cu["precision"]["optimizer_state_stochastic_rounding"] = True
    raw_cu["model"]["bitlinear"]["fast_ternary_autograd"] = True
    raw_cu["model"]["bitlinear"]["cache_quantized_weights"] = True
    raw_cu["training"]["device"] = "cuda"
    raw_cu["training"]["optimizer"] = "adamw_fused"
    raw_cu["training"]["grad_accum_steps"] = 2
    cfg_cu = parse_train_config(raw_cu)

    x = torch.randint(0, 128, (2, 24), device=device, dtype=torch.long)

    def _run_ga2(use_cg: bool) -> list[float]:
        torch._dynamo.reset()
        torch.manual_seed(55)
        m = DummyQwenHybridModel(cfg_cu.model).to(device)
        for p in m.parameters():
            p.data = p.data.to(torch.bfloat16)
            if use_cg and p.requires_grad:
                p.grad = torch.zeros_like(p)
        m.set_chunked_cross_entropy(True, chunk_size=16)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        if use_cg:
            m.enable_regional_compile(dynamic=False, backend="cudagraphs")
        losses: list[float] = []
        for _ in range(3):
            opt.zero_grad(set_to_none=not use_cg)
            m.refresh_quantized_weight_cache(
                compute_dtype=torch.bfloat16, enable_compiled_cache=True
            )
            for _ in range(2):
                if use_cg:
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(input_ids=x, labels=x, return_logits=False)["loss"] * 0.5
                loss.backward()
            opt.step()
            losses.append(float(loss.item()) * 2.0)
        torch.cuda.synchronize()
        return losses

    eager_losses = _run_ga2(use_cg=False)
    cg_losses = _run_ga2(use_cg=True)
    for le, lc in zip(eager_losses, cg_losses):
        assert abs(le - lc) < 5e-3, f"CUDAGraph GA=2 loss mismatch: {eager_losses} vs {cg_losses}"
    torch._dynamo.reset()



def test_cuda_cache_dir_env_var_cold_build_and_fast_warm_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify LMM_CUDA_CACHE_DIR persists compiled .dll/.so and warm-reloads in <500ms without nvcc."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for LMM_CUDA_CACHE_DIR test")

    import shutil
    from src.model import cuda_kernels as ck

    # Copy existing compiled artifact if present OR cold-build into tmp_path to test both paths cleanly
    orig_info = ck.cuda_kernels_cache_info()
    orig_lib_path = Path(orig_info["lib_path"]) if orig_info.get("lib_path") else None
    cache_dir = tmp_path / "drive_cuda_cache"
    monkeypatch.setenv("LMM_CUDA_CACHE_DIR", str(cache_dir))

    try:
        ck._reset_cuda_cache_for_tests()
        assert ck.cuda_kernels_available()
        cold_info = ck.cuda_kernels_cache_info()
        assert Path(cold_info["cache_dir"]) == cache_dir
        assert cold_info["cache_hit"] is False
        built_lib = Path(cold_info["lib_path"])
        assert built_lib.is_file() and built_lib.parent == cache_dir

        # Simulate Session 2 (warm reload from Google Drive without nvcc!)
        ck._reset_cuda_cache_for_tests()
        monkeypatch.setattr(shutil, "which", lambda *_args, **_kw: None)
        assert ck.cuda_kernels_available()
        warm_info = ck.cuda_kernels_cache_info()
        assert warm_info["cache_hit"] is True
        assert warm_info["load_time_ms"] < 500.0
        assert Path(warm_info["lib_path"]) == built_lib
    finally:
        monkeypatch.undo()
        ck._reset_cuda_cache_for_tests()
        # Re-warm default cache cleanly
        if orig_lib_path is not None and orig_lib_path.is_file():
            ck.cuda_kernels_available()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for sm_80 fused INT8 GEMM test")
def test_sm80_fused_int8_gemm_exact_parity_unaligned_and_cudagraphs() -> None:
    """Verify sm_80 fused-epilogue INT8 GEMM (0 INT32 HBM), transpose, 0 Dynamo breaks, and CUDAGraphs."""
    from src.model.cuda_kernels import (
        cuda_sm80_int8_gemm_epilogue_bf16,
        cuda_transpose_i8_2d_inplace,
        sm80_int8_gemm_available,
    )

    if not sm80_int8_gemm_available():
        pytest.skip("sm_80+ CUDA GPU with nvcc required")

    device = torch.device("cuda")
    torch.manual_seed(17)

    # 1. Numerical exactness across K=32 (1 tile), aligned, unaligned M/N, with & without bias
    for m, k, n, has_b in (
        (64, 32, 128, False),
        (128, 64, 128, False),
        (513, 192, 576, True),
        (512, 576, 640, False),
    ):
        a = torch.randint(-127, 128, (m, k), device=device, dtype=torch.int8)
        b = torch.randint(-1, 2, (n, k), device=device, dtype=torch.int8)
        sx = torch.rand((m, 1), device=device, dtype=torch.float32) * 2.5 + 0.1
        sw = torch.tensor(0.047, device=device, dtype=torch.float32)
        bias = torch.randn(n, device=device, dtype=torch.bfloat16) * 0.1 if has_b else None

        out = cuda_sm80_int8_gemm_epilogue_bf16(a, b, sx, sw, bias)
        assert out is not None and out.shape == (m, n) and out.dtype == torch.bfloat16
        ref = (a.float() @ b.float().t()) * (sx * (sw / 127.0))
        if bias is not None:
            ref = ref + bias.float()
        ref_bf = ref.to(torch.bfloat16)
        max_diff = (out.float() - ref_bf.float()).abs().max().item()
        if not has_b:
            assert torch.equal(out, ref_bf), f"Mismatch ({m},{k},{n}): max_diff={max_diff}"
        else:
            assert max_diff <= 1e-2, f"Mismatch w/ bias ({m},{k},{n}): max_diff={max_diff}"

    # 2. 32x32 shared-memory int8 transpose in-place (preserves data_ptr)
    src = torch.randint(-1, 2, (576, 384), device=device, dtype=torch.int8)
    dst = torch.empty((384, 576), device=device, dtype=torch.int8)
    ptr_before = dst.data_ptr()
    assert cuda_transpose_i8_2d_inplace(src, dst)
    assert dst.data_ptr() == ptr_before
    assert torch.equal(dst, src.t().contiguous())

    # 3. Zero Dynamo graph breaks + CUDAGraph capture parity (with & without bias)
    a_cg = torch.randint(-127, 128, (256, 256), device=device, dtype=torch.int8)
    b_cg = torch.randint(-1, 2, (256, 256), device=device, dtype=torch.int8)
    sx_cg = torch.rand((256, 1), device=device, dtype=torch.float32) + 0.1
    sw_cg = torch.tensor(0.05, device=device, dtype=torch.float32)
    bias_cg = torch.randn(256, device=device, dtype=torch.bfloat16) * 0.05

    torch._dynamo.reset()
    exp = torch._dynamo.explain(
        lambda x, w, s1, s2, bi: cuda_sm80_int8_gemm_epilogue_bf16(x, w, s1, s2, None)
        + cuda_sm80_int8_gemm_epilogue_bf16(x, w, s1, s2, bi)
    )(a_cg, b_cg, sx_cg, sw_cg, bias_cg)
    assert exp.graph_break_count == 0, f"Unexpected breaks: {exp.break_reasons}"

    fn_cg = torch.compile(
        lambda x, w, s1, s2, bi: cuda_sm80_int8_gemm_epilogue_bf16(x, w, s1, s2, bi),
        backend="cudagraphs",
        dynamic=False,
    )
    out_cg = fn_cg(a_cg, b_cg, sx_cg, sw_cg, bias_cg)
    out_eager = cuda_sm80_int8_gemm_epilogue_bf16(a_cg, b_cg, sx_cg, sw_cg, bias_cg)
    assert out_eager is not None and torch.equal(out_cg, out_eager)
    torch._dynamo.reset()


def test_cutlass_int8_fwd_and_bwd_dx_config_cos_sim_20step_parity_and_resume(
    tmp_path: Path,
) -> None:
    """Validate opt-in cutlass_int8 flags, gradient cosine similarity, 20-step drift, 0 breaks, & resume."""
    # 1. Config defaults & strict validation
    raw_def = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    cfg_def = parse_train_config(raw_def)
    assert cfg_def.model.bitlinear.cutlass_int8_epilogue_fwd is False
    assert cfg_def.model.bitlinear.cutlass_int8_backward_dx is False

    raw_bad = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw_bad["model"]["bitlinear"]["fast_ternary_autograd"] = False
    raw_bad["model"]["bitlinear"]["cutlass_int8_backward_dx"] = True
    with pytest.raises(ConfigValidationError, match="fast_ternary_autograd"):
        parse_train_config(raw_bad)

    if not torch.cuda.is_available():
        return

    import torch.nn.functional as F
    from src.model.bitlinear import BitLinear
    from src.model.cuda_kernels import sm80_int8_gemm_available
    from src.model.sub1bit import LowRankBitLinear
    from src.training.checkpoint import CheckpointManager
    from src.training.low_precision_optim import BF16MasterAdamW

    if not sm80_int8_gemm_available():
        pytest.skip("sm_80+ CUDA GPU required for live fused INT8 fwd/bwd test")

    device = torch.device("cuda")

    # 2. Direct single-layer gradient cosine similarity (BitLinear + LowRankBitLinear + SwiGLU fusion)
    torch.manual_seed(42)
    x = torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16)
    g = torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16)
    u = torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16)
    dy = torch.randn(2, 128, 256, device=device, dtype=torch.bfloat16)

    bl_ref = BitLinear(
        256, 256, fast_ternary_autograd=True, cache_quantized_weights=True
    ).to(device=device, dtype=torch.bfloat16)
    bl_i8 = BitLinear(
        256,
        256,
        fast_ternary_autograd=True,
        cache_quantized_weights=True,
        cutlass_int8_epilogue_fwd=True,
        cutlass_int8_backward_dx=True,
    ).to(device=device, dtype=torch.bfloat16)
    bl_i8.load_state_dict(bl_ref.state_dict())
    bl_ref.refresh_quantized_weight_cache(torch.bfloat16)
    bl_i8.refresh_quantized_weight_cache(torch.bfloat16)
    assert set(bl_ref.state_dict().keys()) == set(bl_i8.state_dict().keys())

    x_ref = x.clone().requires_grad_(True)
    x_i8 = x.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_ref = bl_ref(x_ref)
        y_i8 = bl_i8(x_i8)
    y_ref.backward(dy)
    y_i8.backward(dy)
    assert F.cosine_similarity(y_ref.float().flatten(), y_i8.float().flatten(), dim=0).item() > 0.9999
    assert F.cosine_similarity(x_ref.grad.float().flatten(), x_i8.grad.float().flatten(), dim=0).item() > 0.9995
    assert F.cosine_similarity(bl_ref.weight.grad.float().flatten(), bl_i8.weight.grad.float().flatten(), dim=0).item() > 0.9999

    # Also test LowRankBitLinear.forward_from_swiglu with fused INT8 fwd + INT8 dX bwd
    lr_ref = LowRankBitLinear(
        256, 256, target_bits=0.56, rank_align=64, fast_ternary_autograd=True, cache_quantized_weights=True
    ).to(device=device, dtype=torch.bfloat16)
    lr_i8 = LowRankBitLinear(
        256,
        256,
        target_bits=0.56,
        rank_align=64,
        fast_ternary_autograd=True,
        cache_quantized_weights=True,
        cutlass_int8_epilogue_fwd=True,
        cutlass_int8_backward_dx=True,
    ).to(device=device, dtype=torch.bfloat16)
    lr_i8.load_state_dict(lr_ref.state_dict())
    lr_ref.refresh_quantized_weight_cache(torch.bfloat16)
    lr_i8.refresh_quantized_weight_cache(torch.bfloat16)
    assert set(lr_ref.state_dict().keys()) == set(lr_i8.state_dict().keys())

    g1, u1 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
    g2, u2 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ys1 = lr_ref.forward_from_swiglu(g1, u1)
        ys2 = lr_i8.forward_from_swiglu(g2, u2)
    ys1.backward(dy)
    ys2.backward(dy)
    assert F.cosine_similarity(g1.grad.float().flatten(), g2.grad.float().flatten(), dim=0).item() > 0.999
    assert F.cosine_similarity(u1.grad.float().flatten(), u2.grad.float().flatten(), dim=0).item() > 0.999

    # 3. Full 4L MLA 20-step loss-drift parity + 0 Dynamo graph breaks + cross-flag checkpoint resume
    def _make_4l_cfg(use_cutlass: bool) -> Any:
        r = _make_tiny_mla_raw(tmp_path, train_on_context=True)
        r["model"]["num_layers"] = 4
        r["model"]["hidden_size"] = 256
        r["model"]["embed_dim"] = 128
        r["model"]["intermediate_size"] = 768
        r["model"]["mla"]["num_heads"] = 4
        r["model"]["mla"]["kv_lora_rank"] = 64
        r["model"]["mla"]["q_lora_rank"] = 128
        r["model"]["mla"]["qk_nope_head_dim"] = 32
        r["model"]["mla"]["qk_rope_head_dim"] = 32
        r["model"]["mla"]["v_head_dim"] = 64
        r["model"]["engram"]["layer_indices"] = [1, 3]
        r["model"]["bitlinear"]["rank_align"] = 64
        r["model"]["bitlinear"]["fast_ternary_autograd"] = True
        r["model"]["bitlinear"]["cache_quantized_weights"] = True
        r["model"]["bitlinear"]["selective_int8_mm"] = True
        r["model"]["bitlinear"]["cutlass_int8_epilogue_fwd"] = use_cutlass
        r["model"]["bitlinear"]["cutlass_int8_backward_dx"] = use_cutlass
        r["precision"]["master_dtype"] = "bf16"
        r["precision"]["use_autocast"] = True
        r["precision"]["stochastic_rounding"] = True
        r["precision"]["optimizer_state_dtype"] = "int8"
        r["precision"]["optimizer_state_stochastic_rounding"] = True
        r["training"]["device"] = "cuda"
        return parse_train_config(r)

    cfg_off = _make_4l_cfg(False)
    cfg_on = _make_4l_cfg(True)
    gen = torch.Generator(device="cpu").manual_seed(77)
    batches = [torch.randint(2, 128, (2, 64), generator=gen).to(device) for _ in range(20)]

    def _run_20(cfg_run: Any) -> tuple[list[float], DummyQwenHybridModel, BF16MasterAdamW]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        m = DummyQwenHybridModel(cfg_run.model).to(device)
        for p in m.parameters():
            p.data = p.data.to(torch.bfloat16)
        m.set_chunked_cross_entropy(True, chunk_size=64)
        opt = BF16MasterAdamW(
            m.parameters(),
            lr=6e-4,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            stochastic_rounding=True,
            state_dtype="int8",
            state_block_size=256,
            state_stochastic_rounding=True,
        )
        losses: list[float] = []
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            m.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = m(input_ids=batch, labels=batch, return_logits=False)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        return losses, m, opt

    losses_off, m_off, opt_off = _run_20(cfg_off)
    losses_on, m_on, _ = _run_20(cfg_on)
    assert abs(losses_on[0] - losses_off[0]) < 1e-3
    assert abs(losses_on[-1] - losses_off[-1]) < 2e-2, (
        f"20-step loss drift too large: off={losses_off[-1]:.4f} vs on={losses_on[-1]:.4f}"
    )

    # Zero state_dict key differences & cross-flag checkpoint --resume
    assert list(m_off.state_dict().keys()) == list(m_on.state_dict().keys())
    ckpt_mgr = CheckpointManager(tmp_path / "ckpt_cutlass_resume", save_total_limit=2)
    sched_off = torch.optim.lr_scheduler.LambdaLR(opt_off, lambda _: 1.0)
    ckpt_path = ckpt_mgr.save(step=20, model=m_off, optimizer=opt_off, scheduler=sched_off)

    m_res = DummyQwenHybridModel(cfg_on.model).to(device)
    for p in m_res.parameters():
        p.data = p.data.to(torch.bfloat16)
    opt_res = BF16MasterAdamW(
        m_res.parameters(),
        lr=6e-4,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=256,
        state_stochastic_rounding=True,
    )
    sched_res = torch.optim.lr_scheduler.LambdaLR(opt_res, lambda _: 1.0)
    ckpt_mgr.load(model=m_res, optimizer=opt_res, scheduler=sched_res, checkpoint_path=ckpt_path, map_location=device)
    m_res.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_before = float(m_off(input_ids=batches[-1], labels=batches[-1], return_logits=False)["loss"].item())
        l_after = float(m_res(input_ids=batches[-1], labels=batches[-1], return_logits=False)["loss"].item())
    assert abs(l_before - l_after) < 1e-3, f"Resume loss jump: {l_before:.4f} -> {l_after:.4f}"

    # Zero Dynamo graph breaks on full 4L model with both CUTLASS/sm80 INT8 flags active
    torch._dynamo.reset()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        exp_m = torch._dynamo.explain(m_res)(input_ids=batches[0], labels=batches[0], return_logits=False)
    assert exp_m.graph_break_count == 0, f"Unexpected breaks: {exp_m.break_reasons}"
    torch._dynamo.reset()



def test_fp8_backward_config_validation_cublaslt_contract_20step_drift_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate FP8 backward config, strict cuBLASLt _scaled_mm contracts, 20-step drift, Dynamo, & resume."""
    import torch.nn.functional as F
    from src.model import bitlinear as bl_mod
    from src.model import sub1bit as s1_mod
    from src.model import triton_kernels as tk_mod
    from src.training.checkpoint import CheckpointManager
    from src.training.low_precision_optim import BF16MasterAdamW

    # 1. Config defaults & strict validation
    raw_def = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    cfg_def = parse_train_config(raw_def)
    assert cfg_def.model.bitlinear.fp8_backward is False
    assert cfg_def.model.bitlinear.fp8_grad_dtype == "e5m2"

    # Reject fp8_backward=True without matmul_backend='fp8'
    raw_bad1 = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw_bad1["model"]["bitlinear"]["fast_ternary_autograd"] = True
    raw_bad1["model"]["bitlinear"]["matmul_backend"] = "auto"
    raw_bad1["model"]["bitlinear"]["fp8_backward"] = True
    with pytest.raises(ConfigValidationError, match="matmul_backend='fp8'"):
        parse_train_config(raw_bad1)

    # Reject fp8_backward=True without fast_ternary_autograd=True
    raw_bad2 = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw_bad2["model"]["bitlinear"]["fast_ternary_autograd"] = False
    raw_bad2["model"]["bitlinear"]["matmul_backend"] = "fp8"
    raw_bad2["model"]["bitlinear"]["fp8_backward"] = True
    with pytest.raises(ConfigValidationError, match="fast_ternary_autograd"):
        parse_train_config(raw_bad2)

    # Reject invalid fp8_grad_dtype
    raw_bad3 = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw_bad3["model"]["bitlinear"]["fp8_grad_dtype"] = "fp4"
    with pytest.raises(ConfigValidationError, match="fp8_grad_dtype"):
        parse_train_config(raw_bad3)

    if not torch.cuda.is_available():
        return

    device = torch.device("cuda")
    real_fp8_hw = tk_mod.supports_fp8_matmul(device)

    # Strict cuBLASLt contract verifier + FP8 emulator for < sm_89 GPUs (runs real _scaled_mm on sm_89+)
    call_stats = {"fwd": 0, "bwd_e5m2": 0, "bwd_e4m3": 0}
    orig_scaled_mm = torch._scaled_mm

    def _strict_scaled_mm(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
        scale_result: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        use_fast_accum: bool = False,
    ) -> torch.Tensor:
        # Enforce EVERY Ada / Hopper / Blackwell cuBLASLt invariant!
        assert mat_a.ndim == 2 and mat_b.ndim == 2
        assert mat_a.is_contiguous(), f"mat_a must be row-major contiguous, got strides={mat_a.stride()}"
        assert mat_b.stride(0) == 1 and mat_b.t().is_contiguous(), (
            f"mat_b must be col-major contiguous, got shape={mat_b.shape} strides={mat_b.stride()}"
        )
        m, k = mat_a.shape
        k2, n = mat_b.shape
        assert k == k2, f"inner dim mismatch: {k} vs {k2}"
        assert m % 16 == 0 and k % 16 == 0 and n % 16 == 0, f"dims not mult-16: ({m},{k},{n})"
        assert mat_a.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        assert mat_b.dtype == torch.float8_e4m3fn, "cuBLASLt forbids E5M2 x E5M2"
        assert scale_a.dtype == torch.float32 and scale_a.numel() == 1
        assert scale_b.dtype == torch.float32 and scale_b.numel() == 1
        assert not (use_fast_accum and mat_a.dtype == torch.float8_e5m2), (
            "use_fast_accum=True must not be used with E5M2 gradients"
        )
        if mat_a.dtype == torch.float8_e5m2:
            call_stats["bwd_e5m2"] += 1
        elif use_fast_accum:
            call_stats["fwd"] += 1
        else:
            call_stats["bwd_e4m3"] += 1

        if real_fp8_hw:
            return orig_scaled_mm(
                mat_a,
                mat_b,
                scale_a=scale_a,
                scale_b=scale_b,
                bias=bias,
                scale_result=scale_result,
                out_dtype=out_dtype,
                use_fast_accum=use_fast_accum,
            )
        target_dt = out_dtype if out_dtype is not None else torch.bfloat16
        out_fp32 = (mat_a.float() @ mat_b.float()) * (scale_a.float() * scale_b.float())
        if bias is not None:
            out_fp32 = out_fp32 + bias.float()
        return out_fp32.to(target_dt)

    # Patch supports_fp8_matmul + torch._scaled_mm so we verify every contract live on RTX 3060 too
    monkeypatch.setattr(tk_mod, "supports_fp8_matmul", lambda _dev=None: True)
    monkeypatch.setattr(bl_mod, "supports_fp8_matmul", lambda _dev=None: True)
    monkeypatch.setattr(s1_mod, "supports_fp8_matmul", lambda _dev=None: True)
    monkeypatch.setattr(torch, "_scaled_mm", _strict_scaled_mm)

    # 2. Single-layer BitLinear & LowRankBitLinear cosine similarity (E5M2 & E4M3) + odd M=1 fallback
    torch.manual_seed(42)
    x = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)  # M=128 (mult-16)
    dy = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)
    x_odd = torch.randn(1, 1, 256, device=device, dtype=torch.bfloat16)  # M=1 decode fallback!

    for gdtype in ("e5m2", "e4m3"):
        bl_ref = bl_mod.BitLinear(
            256, 256, bias=True, fast_ternary_autograd=True, cache_quantized_weights=True
        ).to(device=device, dtype=torch.bfloat16)
        bl_fp8 = bl_mod.BitLinear(
            256,
            256,
            bias=True,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
            matmul_backend="fp8",
            fp8_backward=True,
            fp8_grad_dtype=gdtype,
        ).to(device=device, dtype=torch.bfloat16)
        bl_fp8.load_state_dict(bl_ref.state_dict())
        bl_ref.refresh_quantized_weight_cache(torch.bfloat16)
        bl_fp8.refresh_quantized_weight_cache(torch.bfloat16)
        assert bl_fp8._cached_w_fp8 is not None and bl_fp8._cached_w_fp8_t is not None
        assert set(bl_ref.state_dict().keys()) == set(bl_fp8.state_dict().keys())

        x1 = x.clone().requires_grad_(True)
        x2 = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = bl_ref(x1)
            y2 = bl_fp8(x2)
            # M=1 decode fallback must work cleanly without crashing _scaled_mm
            y_odd = bl_fp8(x_odd)
        assert y_odd.shape == (1, 1, 256) and torch.isfinite(y_odd).all()
        y1.backward(dy)
        y2.backward(dy)
        min_cos = 0.995 if gdtype == "e5m2" else 0.998
        assert F.cosine_similarity(y1.float().flatten(), y2.float().flatten(), dim=0).item() > 0.998
        assert F.cosine_similarity(x1.grad.float().flatten(), x2.grad.float().flatten(), dim=0).item() > min_cos
        assert F.cosine_similarity(bl_ref.weight.grad.float().flatten(), bl_fp8.weight.grad.float().flatten(), dim=0).item() > min_cos

        lr_ref = s1_mod.LowRankBitLinear(
            256, 256, target_bits=0.56, rank_align=64, fast_ternary_autograd=True, cache_quantized_weights=True
        ).to(device=device, dtype=torch.bfloat16)
        lr_fp8 = s1_mod.LowRankBitLinear(
            256,
            256,
            target_bits=0.56,
            rank_align=64,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
            matmul_backend="fp8",
            fp8_backward=True,
            fp8_grad_dtype=gdtype,
        ).to(device=device, dtype=torch.bfloat16)
        lr_fp8.load_state_dict(lr_ref.state_dict())
        lr_ref.refresh_quantized_weight_cache(torch.bfloat16)
        lr_fp8.refresh_quantized_weight_cache(torch.bfloat16)
        assert lr_fp8._cached_wa_fp8 is not None and lr_fp8._cached_wa_fp8_t is not None
        assert lr_fp8._cached_wb_fp8 is not None and lr_fp8._cached_wb_fp8_t is not None
        assert set(lr_ref.state_dict().keys()) == set(lr_fp8.state_dict().keys())

        x1 = x.clone().requires_grad_(True)
        x2 = x.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = lr_ref(x1)
            y2 = lr_fp8(x2)
        y1.backward(dy)
        y2.backward(dy)
        assert F.cosine_similarity(x1.grad.float().flatten(), x2.grad.float().flatten(), dim=0).item() > 0.993
        assert F.cosine_similarity(lr_ref.weight_a.grad.float().flatten(), lr_fp8.weight_a.grad.float().flatten(), dim=0).item() > 0.993
        assert F.cosine_similarity(lr_ref.weight_b.grad.float().flatten(), lr_fp8.weight_b.grad.float().flatten(), dim=0).item() > 0.993

    assert call_stats["bwd_e5m2"] > 0, "E5M2 FP8 backward _scaled_mm was never called!"

    # 3. Full 4L MLA 20-step convergence parity + cross-flag checkpoint --resume
    def _make_4l_fp8_cfg(use_fp8: bool) -> Any:
        r = _make_tiny_mla_raw(tmp_path, train_on_context=True)
        r["model"]["num_layers"] = 4
        r["model"]["hidden_size"] = 256
        r["model"]["embed_dim"] = 128
        r["model"]["intermediate_size"] = 768
        r["model"]["mla"]["num_heads"] = 4
        r["model"]["mla"]["kv_lora_rank"] = 64
        r["model"]["mla"]["q_lora_rank"] = 128
        r["model"]["mla"]["qk_nope_head_dim"] = 32
        r["model"]["mla"]["qk_rope_head_dim"] = 32
        r["model"]["mla"]["v_head_dim"] = 64
        r["model"]["engram"]["layer_indices"] = [1, 3]
        r["model"]["bitlinear"]["rank_align"] = 64
        r["model"]["bitlinear"]["fast_ternary_autograd"] = True
        r["model"]["bitlinear"]["cache_quantized_weights"] = True
        r["model"]["bitlinear"]["selective_int8_mm"] = True
        r["model"]["bitlinear"]["matmul_backend"] = "fp8" if use_fp8 else "auto"
        r["model"]["bitlinear"]["fp8_backward"] = use_fp8
        r["model"]["bitlinear"]["fp8_grad_dtype"] = "e5m2"
        r["precision"]["master_dtype"] = "bf16"
        r["precision"]["use_autocast"] = True
        r["precision"]["stochastic_rounding"] = True
        r["precision"]["optimizer_state_dtype"] = "int8"
        r["precision"]["optimizer_state_stochastic_rounding"] = True
        r["training"]["device"] = "cuda"
        return parse_train_config(r)

    cfg_bf = _make_4l_fp8_cfg(False)
    cfg_fp8 = _make_4l_fp8_cfg(True)
    gen = torch.Generator(device="cpu").manual_seed(91)
    batches = [torch.randint(2, 128, (2, 64), generator=gen).to(device) for _ in range(20)]

    def _run_20(cfg_run: Any) -> tuple[list[float], DummyQwenHybridModel, BF16MasterAdamW]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        m = DummyQwenHybridModel(cfg_run.model).to(device)
        for p in m.parameters():
            p.data = p.data.to(torch.bfloat16)
        m.set_chunked_cross_entropy(True, chunk_size=64)
        opt = BF16MasterAdamW(
            m.parameters(),
            lr=6e-4,
            betas=(0.9, 0.95),
            weight_decay=0.05,
            stochastic_rounding=True,
            state_dtype="int8",
            state_block_size=256,
            state_stochastic_rounding=True,
        )
        losses: list[float] = []
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            m.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = m(input_ids=batch, labels=batch, return_logits=False)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        return losses, m, opt

    losses_bf, m_bf, opt_bf = _run_20(cfg_bf)
    losses_fp8, m_fp8, _ = _run_20(cfg_fp8)
    assert abs(losses_fp8[0] - losses_bf[0]) < 1e-2
    assert abs(losses_fp8[-1] - losses_bf[-1]) < 3e-2, (
        f"20-step FP8 backward drift too large: bf={losses_bf[-1]:.4f} vs fp8={losses_fp8[-1]:.4f}"
    )

    # Zero state_dict key differences + seamless cross-flag checkpoint --resume
    assert list(m_bf.state_dict().keys()) == list(m_fp8.state_dict().keys())
    ckpt_mgr = CheckpointManager(tmp_path / "ckpt_fp8_bwd_resume", save_total_limit=2)
    sched_bf = torch.optim.lr_scheduler.LambdaLR(opt_bf, lambda _: 1.0)
    ckpt_path = ckpt_mgr.save(step=20, model=m_bf, optimizer=opt_bf, scheduler=sched_bf)

    m_res = DummyQwenHybridModel(cfg_fp8.model).to(device)
    for p in m_res.parameters():
        p.data = p.data.to(torch.bfloat16)
    opt_res = BF16MasterAdamW(
        m_res.parameters(),
        lr=6e-4,
        betas=(0.9, 0.95),
        weight_decay=0.05,
        stochastic_rounding=True,
        state_dtype="int8",
        state_block_size=256,
        state_stochastic_rounding=True,
    )
    sched_res = torch.optim.lr_scheduler.LambdaLR(opt_res, lambda _: 1.0)
    ckpt_mgr.load(model=m_res, optimizer=opt_res, scheduler=sched_res, checkpoint_path=ckpt_path, map_location=device)
    m_res.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        l_before = float(m_bf(input_ids=batches[-1], labels=batches[-1], return_logits=False)["loss"].item())
        l_after = float(m_res(input_ids=batches[-1], labels=batches[-1], return_logits=False)["loss"].item())
    assert abs(l_before - l_after) < 1e-2, f"FP8 resume loss jump: {l_before:.4f} -> {l_after:.4f}"

    # 4. Zero Dynamo graph breaks & real aten._scaled_mm AOTAutograd fwd+bwd meta validation!
    from functorch.compile import make_boxed_func
    from torch._functorch.aot_autograd import aot_module_simplified
    from torch._subclasses.fake_tensor import FakeTensorMode

    monkeypatch.setattr(torch, "_scaled_mm", orig_scaled_mm)
    torch._dynamo.reset()
    scaled_mm_counts = {"fwd": 0, "bwd": 0}
    transpose_op_counts = {"fwd": 0, "bwd": 0}
    fp8_quant_counts = {"fwd": 0, "bwd": 0}
    rmsnorm_fp8_counts = {"fwd": 0, "bwd": 0}
    swiglu_fp8_counts = {"fwd": 0, "bwd": 0}
    rmsnorm_bwd_counts = {"fwd": 0, "bwd": 0}
    swiglu_bwd_counts = {"fwd": 0, "bwd": 0}

    def _inspect_graph(gm: torch.fx.GraphModule, key: str) -> Any:
        for node in gm.graph.nodes:
            target_s = str(node.target)
            if node.op == "call_function" and "_scaled_mm" in target_s:
                scaled_mm_counts[key] += 1
            if node.op == "call_function" and "transpose_1byte_2d" in target_s:
                transpose_op_counts[key] += 1
            if node.op == "call_function" and "fp8_quant_bf16" in target_s:
                fp8_quant_counts[key] += 1
            if node.op == "call_function" and "swiglu_rmsnorm_fp8_rstd_bf16" in target_s:
                swiglu_fp8_counts[key] += 1
            elif node.op == "call_function" and "rmsnorm_fp8_rstd_bf16" in target_s:
                rmsnorm_fp8_counts[key] += 1
            if node.op == "call_function" and "swiglu_rmsnorm_bwd_scaled_bf16" in target_s:
                swiglu_bwd_counts[key] += 1
            elif node.op == "call_function" and "rmsnorm_bwd_scaled_bf16" in target_s:
                rmsnorm_bwd_counts[key] += 1
            # Guard against direct int8 -> fp8 casts in Inductor/Triton graphs
            if node.op == "call_function" and "_to_copy" in target_s:
                dst_dt = node.kwargs.get("dtype")
                if dst_dt in (torch.float8_e4m3fn, torch.float8_e5m2) and node.args:
                    arg_val = getattr(node.args[0], "meta", {}).get("val")
                    if arg_val is not None:
                        assert arg_val.dtype != torch.int8, (
                            f"Direct int8 -> {dst_dt} cast found in {key} FX graph!"
                        )
            # Regression guard (PyTorch #210854 / Triton #13052 on sm_89 CUDA 12.x ptxas):
            # Inductor MUST NOT see aten.clone(aten.t(fp8)) which triggers horizontal fusion
            # of row-major + transposed FP8 stores into a single Triton kernel!
            if node.op == "call_function" and "aten.clone" in target_s and node.args:
                val = getattr(node, "meta", {}).get("val")
                if val is not None and val.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    src_node = node.args[0]
                    assert "aten.t" not in str(getattr(src_node, "target", "")), (
                        f"Inline transposed FP8 clone found in {key} FX graph ({node.name} <- "
                        f"{src_node.name}); must use opaque lmm::transpose_1byte_2d to prevent "
                        f"sm_89 dual-layout Triton/ptxas NaN miscompilation!"
                    )
        return make_boxed_func(gm.forward)

    def _aot_backend(gm: torch.fx.GraphModule, ex_inputs: list[torch.Tensor]) -> Any:
        return aot_module_simplified(
            gm,
            ex_inputs,
            fw_compiler=lambda g, _ex: _inspect_graph(g, "fwd"),
            bw_compiler=lambda g, _ex: _inspect_graph(g, "bwd"),
        )

    m_res.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
    with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
        fake_ids = fake_mode.from_tensor(batches[0])
        compiled_m = torch.compile(m_res, backend=_aot_backend, fullgraph=True, dynamic=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fake_loss = compiled_m(input_ids=fake_ids, labels=fake_ids, return_logits=False)["loss"]
        fake_loss.backward()

    # 4L MLA (2 Edge BitLinear + 2 Inner LowRankBitLinear, skip_redundant_double_norm=True):
    # Each Edge block has 8 BitLinear projections = 8 FP8 GEMMs;
    # Each Inner block has 8 LowRankBitLinear projections x 2 (A & B) = 16 FP8 GEMMs -> 48 fwd, 96 bwd!
    # With Packets 1-3:
    # - Fwd: 8 shared pre-quants (w_dq/w_dkv + gate/up) + 28 fused RMSNorm+FP8 (q_norm, kv_norm, w_o, mid_norm)
    #   + 4 fused SwiGLU+RMSNorm+FP8 (down_proj) = 40 quant ops instead of 48!
    # - Bwd: 48 fused dual-output dy quant+transpose (`lmm::fp8_quant_bf16`), 48 opaque x_t transposes
    #   (`lmm::transpose_1byte_2d`), 28 fused RMSNorm bwds, and 4 fused SwiGLU+RMSNorm bwds!
    assert scaled_mm_counts["fwd"] == 48, f"Expected 48 fwd _scaled_mm, got {scaled_mm_counts}"
    assert scaled_mm_counts["bwd"] == 96, f"Expected 96 bwd _scaled_mm, got {scaled_mm_counts}"
    assert fp8_quant_counts["fwd"] == 8, f"Expected 8 shared fwd fp8_quant_bf16, got {fp8_quant_counts}"
    assert fp8_quant_counts["bwd"] == 48, f"Expected 48 fused bwd dy fp8_quant_bf16, got {fp8_quant_counts}"
    assert transpose_op_counts["bwd"] == 48, (
        f"Expected 48 opaque lmm::transpose_1byte_2d calls in bwd (x_t only; dy_t is fused), got {transpose_op_counts}"
    )
    assert rmsnorm_fp8_counts["fwd"] == 28, f"Expected 28 fused fwd rmsnorm_fp8, got {rmsnorm_fp8_counts}"
    assert swiglu_fp8_counts["fwd"] == 4, f"Expected 4 fused fwd swiglu_rmsnorm_fp8, got {swiglu_fp8_counts}"
    assert rmsnorm_bwd_counts["bwd"] == 28, f"Expected 28 fused bwd rmsnorm_bwd_scaled, got {rmsnorm_bwd_counts}"
    assert swiglu_bwd_counts["bwd"] == 4, f"Expected 4 fused bwd swiglu_rmsnorm_bwd_scaled, got {swiglu_bwd_counts}"
    torch._dynamo.reset()

    # 5. Verify in-place FP8 weight cache pointer stability & regional_cudagraphs compatibility
    monkeypatch.setattr(torch, "_scaled_mm", _strict_scaled_mm)
    m_cg = DummyQwenHybridModel(cfg_fp8.model).to(device)
    for p in m_cg.parameters():
        p.data = p.data.to(torch.bfloat16)
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    m_cg.load_state_dict(m_res.state_dict())
    m_cg.set_chunked_cross_entropy(True, chunk_size=64)
    m_cg.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)

    fp8_ptrs_before: list[tuple[int, int]] = []
    for mod in m_cg.modules():
        if isinstance(mod, bl_mod.BitLinear) and mod._cached_w_fp8 is not None:
            assert mod._cached_w_fp8_t is not None
            fp8_ptrs_before.append((mod._cached_w_fp8.data_ptr(), mod._cached_w_fp8_t.data_ptr()))
        elif isinstance(mod, s1_mod.LowRankBitLinear) and mod._cached_wa_fp8 is not None:
            assert mod._cached_wa_fp8_t is not None
            assert mod._cached_wb_fp8 is not None and mod._cached_wb_fp8_t is not None
            fp8_ptrs_before.append((mod._cached_wa_fp8.data_ptr(), mod._cached_wa_fp8_t.data_ptr()))
            fp8_ptrs_before.append((mod._cached_wb_fp8.data_ptr(), mod._cached_wb_fp8_t.data_ptr()))
    assert len(fp8_ptrs_before) == 48

    opt_cg = torch.optim.AdamW(m_cg.parameters(), lr=1e-3)
    m_cg.enable_regional_compile(dynamic=False, backend="cudagraphs")
    for step_idx in range(2):
        opt_cg.zero_grad(set_to_none=False)
        m_cg.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
        torch.compiler.cudagraph_mark_step_begin()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss_cg = m_cg(
                input_ids=batches[step_idx], labels=batches[step_idx], return_logits=False
            )["loss"]
        loss_cg.backward()
        opt_cg.step()

    # After optimizer steps + cache refreshes, EVERY FP8 cache buffer data_ptr MUST remain identical
    m_cg.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
    fp8_ptrs_after: list[tuple[int, int]] = []
    for mod in m_cg.modules():
        if isinstance(mod, bl_mod.BitLinear) and mod._cached_w_fp8 is not None:
            assert mod._cached_w_fp8_t is not None
            fp8_ptrs_after.append((mod._cached_w_fp8.data_ptr(), mod._cached_w_fp8_t.data_ptr()))
        elif isinstance(mod, s1_mod.LowRankBitLinear) and mod._cached_wa_fp8 is not None:
            assert mod._cached_wa_fp8_t is not None
            assert mod._cached_wb_fp8 is not None and mod._cached_wb_fp8_t is not None
            fp8_ptrs_after.append((mod._cached_wa_fp8.data_ptr(), mod._cached_wa_fp8_t.data_ptr()))
            fp8_ptrs_after.append((mod._cached_wb_fp8.data_ptr(), mod._cached_wb_fp8_t.data_ptr()))
    assert fp8_ptrs_after == fp8_ptrs_before
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for sm_89 FP8 transpose regression test")
def test_fp8_transpose_1byte_2d_bit_exact_cudagraphs_and_no_dual_layout_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for sm_89 (L4) FP8 backward NaN bug (PyTorch #210854 / Triton #13052).

    Verifies:
      1. `cuda_transpose_1byte_2d` is 100% bit-exact (all 256 byte values incl. 0x7F/0xFF/0x7C)
         for float8_e4m3fn, float8_e5m2, int8, uint8 on 1B w_o/gate_proj shapes & odd shapes,
         both with native CUDA C kernel and with no-nvcc eager uint8 fallback.
      2. `cuda_transpose_i8_2d_inplace` works in-place on float8_e4m3fn preserving `data_ptr`.
      3. `LowRankBitLinear` (both cached and uncached weights) emits ZERO inline `aten.clone(aten.t(fp8))`
         nodes under AOTAutograd `fullgraph=True`, routing every FP8 transpose through the opaque
         `lmm::transpose_1byte_2d` custom op so TorchInductor cannot horizontally fuse row-major
         and transposed FP8 stores on sm_89.
      4. `LowRankBitLinear` (`w_o` & `gate_proj` topologies) runs cleanly under `backend='cudagraphs'`
         with `GA=4` for both `e5m2` and `e4m3`, with zero NaN/Inf gradients and exact eager parity.
    """
    from functorch.compile import make_boxed_func
    from torch._functorch.aot_autograd import aot_module_simplified
    from torch._subclasses.fake_tensor import FakeTensorMode
    from src.model import bitlinear as bl_mod
    from src.model import cuda_kernels as ck_mod
    from src.model import sub1bit as s1_mod
    from src.model import triton_kernels as tk_mod

    device = torch.device("cuda")
    real_fp8_hw = tk_mod.supports_fp8_matmul(device)

    # 1. Bit-exact 1-byte transpose parity (all 256 byte values, 1B w_o/gate_proj & odd shapes)
    for dt in (torch.float8_e4m3fn, torch.float8_e5m2, torch.int8, torch.uint8):
        for r, c in ((6144, 384), (6144, 576), (37, 131), (16, 16)):
            raw_u8 = torch.arange(r * c, device=device, dtype=torch.int64).remainder(256).to(torch.uint8).view(r, c)
            src = raw_u8.view(dt)
            out_cu = ck_mod.cuda_transpose_1byte_2d(src)
            assert out_cu.shape == (c, r) and out_cu.dtype == dt and out_cu.is_contiguous()
            assert torch.equal(out_cu.view(torch.uint8), raw_u8.t().contiguous())

    # Verify no-nvcc fallback produces identical bit-exact results
    with monkeypatch.context() as mp:
        mp.setattr(ck_mod, "_load_or_build_lib", lambda: None)
        raw_u8 = torch.arange(256 * 19, device=device, dtype=torch.int64).remainder(256).to(torch.uint8).view(19, 256)
        for dt in (torch.float8_e4m3fn, torch.float8_e5m2):
            out_fb = ck_mod.cuda_transpose_1byte_2d(raw_u8.view(dt))
            assert out_fb.shape == (256, 19) and out_fb.dtype == dt and out_fb.is_contiguous()
            assert torch.equal(out_fb.view(torch.uint8), raw_u8.t().contiguous())

    # 2. In-place 1-byte transpose works on float8_e4m3fn preserving data_ptr
    if ck_mod.cuda_kernels_available():
        src_fp8 = torch.randint(-1, 2, (384, 2048), device=device, dtype=torch.int8).to(torch.bfloat16).to(torch.float8_e4m3fn)
        dst_fp8 = torch.empty((2048, 384), device=device, dtype=torch.float8_e4m3fn)
        ptr0 = dst_fp8.data_ptr()
        assert ck_mod.cuda_transpose_i8_2d_inplace(src_fp8, dst_fp8)
        assert dst_fp8.data_ptr() == ptr0
        assert torch.equal(dst_fp8.view(torch.uint8), src_fp8.view(torch.uint8).t().contiguous())

    # 3. Verify ZERO inline transposed FP8 clone in BOTH cached and uncached LowRankBitLinear (e5m2 & e4m3)
    monkeypatch.setattr(tk_mod, "supports_fp8_matmul", lambda _d=None: True)
    monkeypatch.setattr(bl_mod, "supports_fp8_matmul", lambda _d=None: True)
    monkeypatch.setattr(s1_mod, "supports_fp8_matmul", lambda _d=None: True)

    for cache_w in (True, False):
        for gdtype in ("e5m2", "e4m3"):
            torch._dynamo.reset()
            lr = s1_mod.LowRankBitLinear(
                2048,
                2048,
                target_bits=0.56,
                rank_align=64,
                skip_input_norm=False,
                fast_ternary_autograd=True,
                cache_quantized_weights=cache_w,
                matmul_backend="fp8",
                fp8_backward=True,
                fp8_grad_dtype=gdtype,
            ).to(device=device, dtype=torch.bfloat16)
            if cache_w:
                lr.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
            x = torch.randn(2, 64, 2048, device=device, dtype=torch.bfloat16, requires_grad=True)

            stats = {"fwd_tr": 0, "bwd_tr": 0, "bwd_mm": 0, "bwd_q": 0, "fwd_rn": 0, "bwd_rn": 0}

            def _check(gm: torch.fx.GraphModule, phase: str) -> Any:
                for node in gm.graph.nodes:
                    ts = str(node.target)
                    if node.op == "call_function" and "transpose_1byte_2d" in ts:
                        stats[f"{phase}_tr"] += 1
                    if node.op == "call_function" and phase == "bwd" and "_scaled_mm" in ts:
                        stats["bwd_mm"] += 1
                    if node.op == "call_function" and phase == "bwd" and "fp8_quant_bf16" in ts:
                        stats["bwd_q"] += 1
                    if node.op == "call_function" and phase == "fwd" and "rmsnorm_fp8_rstd_bf16" in ts:
                        stats["fwd_rn"] += 1
                    if node.op == "call_function" and phase == "bwd" and "rmsnorm_bwd_scaled_bf16" in ts:
                        stats["bwd_rn"] += 1
                    if node.op == "call_function" and "aten.clone" in ts and node.args:
                        val = getattr(node, "meta", {}).get("val")
                        if val is not None and val.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                            src_t = str(getattr(node.args[0], "target", ""))
                            assert "aten.t" not in src_t, (
                                f"Forbidden transposed FP8 clone in {phase} (cache_w={cache_w}, {gdtype})"
                            )
                return make_boxed_func(gm.forward)

            with FakeTensorMode(allow_non_fake_inputs=True) as fm:
                fx = fm.from_tensor(x)
                comp = torch.compile(
                    lr,
                    backend=lambda gm, ex: aot_module_simplified(
                        gm,
                        ex,
                        fw_compiler=lambda g, _e: _check(g, "fwd"),
                        bw_compiler=lambda g, _e: _check(g, "bwd"),
                    ),
                    fullgraph=True,
                    dynamic=False,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    fy = comp(fx)
                fy.sum().backward()

            assert stats["bwd_mm"] == 4
            assert stats["bwd_q"] == 2
            assert stats["fwd_rn"] == 2 and stats["bwd_rn"] == 2
            if cache_w:
                # x_t for A and B (dy_t is produced in-pass by lmm::fp8_quant_bf16)
                assert stats["fwd_tr"] == 0 and stats["bwd_tr"] == 2
            else:
                # AOTAutograd min-cut partitioner may place w_a_t / w_b_t in fwd or bwd
                assert stats["fwd_tr"] + stats["bwd_tr"] == 4
            torch._dynamo.reset()

    # 4. Live GA=4 CUDAGraph parity on LowRankBitLinear (w_o shape) for both e5m2 & e4m3
    orig_scaled_mm = torch._scaled_mm

    def _emu_scaled_mm(
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
        scale_result: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        use_fast_accum: bool = False,
    ) -> torch.Tensor:
        assert a.is_contiguous() and b.stride(0) == 1 and b.t().is_contiguous()
        out = (a.float() @ b.float()) * (scale_a.float() * scale_b.float())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype or torch.bfloat16)

    monkeypatch.setattr(torch, "_scaled_mm", orig_scaled_mm if real_fp8_hw else _emu_scaled_mm)
    for gdtype in ("e5m2", "e4m3"):
        torch._dynamo.reset()
        torch.manual_seed(123)
        lr_e = s1_mod.LowRankBitLinear(
            512,
            512,
            target_bits=0.56,
            rank_align=64,
            skip_input_norm=False,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
            matmul_backend="fp8",
            fp8_backward=True,
            fp8_grad_dtype=gdtype,
        ).to(device=device, dtype=torch.bfloat16)
        lr_c = s1_mod.LowRankBitLinear(
            512,
            512,
            target_bits=0.56,
            rank_align=64,
            skip_input_norm=False,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
            matmul_backend="fp8",
            fp8_backward=True,
            fp8_grad_dtype=gdtype,
        ).to(device=device, dtype=torch.bfloat16)
        lr_c.load_state_dict(lr_e.state_dict())
        for p in lr_c.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
        lr_e.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
        lr_c.refresh_quantized_weight_cache(torch.bfloat16, enable_compiled_cache=True)
        if real_fp8_hw and tk_mod.TRITON_AVAILABLE:
            lr_cg = torch.compile(lr_c, mode="reduce-overhead", fullgraph=True, dynamic=False)
        else:
            lr_cg = torch.compile(lr_c, backend="cudagraphs", fullgraph=True, dynamic=False)

        xs = [torch.randn(2, 64, 512, device=device, dtype=torch.bfloat16) for _ in range(4)]
        for x_mb in xs:
            torch.compiler.cudagraph_mark_step_begin()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ye = lr_e(x_mb)
                yc = lr_cg(x_mb)
            (ye.float().pow(2).mean() * 0.25).backward()
            (yc.float().pow(2).mean() * 0.25).backward()

        for (ne, pe), (_, pc) in zip(lr_e.named_parameters(), lr_c.named_parameters()):
            assert pe.grad is not None and pc.grad is not None
            assert torch.isfinite(pc.grad).all(), f"Non-finite grad in {ne} ({gdtype})"
            assert torch.allclose(pc.grad.float(), pe.grad.float(), atol=1e-3, rtol=1e-3), (
                f"CUDAGraph GA=4 grad mismatch on {ne} ({gdtype})"
            )
    torch._dynamo.reset()


def test_fp8_blackwell_packets_1_to_4_exact_dynamic_fusions_and_fast_accum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Comprehensive verification of Blackwell sm_120 FP8 Packets 1–4 (100% exact dynamic scaling).

    Covers:
      - Packet 4: `fp8_fast_accum` default `False` + strict config validation + forwarding to `_scaled_mm`.
      - Packet 2: CUDA C exact dynamic `cuda_fp8_quant_bf16` (single + fused dual-output),
        `cuda_rmsnorm_fp8_rstd_bf16`, `cuda_swiglu_rmsnorm_fp8_rstd_bf16`, and 64x64 vec4 transpose.
      - Packet 3: `FusedRMSNormFP8LinearFn` & `FusedSwiGLURMSNormFP8LinearFn` fwd+bwd parity
        (both `use_fp8_bwd=True` and `False`, `requires_grad=False` inputs, `bias=True`, `M=1` fallback).
      - Packet 1: Shared-input `prequantize_shared_fp8` in `MultiHeadLatentAttention` (`w_dq`/`w_dkv`)
        and `SwiGLUMLP` (`gate_proj`/`up_proj`), plus `M=1` decode (`use_cache=True`) safety.
      - 1B `p4_1b_v2_maxspeed.yaml` meta-device `state_dict` parity (exact 890 keys, 0 new keys).
    """
    import torch.nn.functional as F
    from src.model import bitlinear as bl_mod
    from src.model import cuda_kernels as ck_mod
    from src.model import dummy_model as dm_mod
    from src.model import mla as mla_mod
    from src.model import sub1bit as s1_mod
    from src.model import triton_kernels as tk_mod

    # 1. Packet 4: fp8_fast_accum defaults to False everywhere & validates strictly
    raw_def = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    cfg_def = parse_train_config(raw_def)
    assert cfg_def.model.bitlinear.fp8_fast_accum is False

    raw_1b = yaml.safe_load((ROOT_DIR / "configs" / "p4_1b_v2_maxspeed.yaml").read_text(encoding="utf-8"))
    cfg_1b_base = parse_train_config(raw_1b)
    assert cfg_1b_base.model.bitlinear.fp8_fast_accum is False

    raw_bad_fa = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw_bad_fa["model"]["bitlinear"]["matmul_backend"] = "auto"
    raw_bad_fa["model"]["bitlinear"]["fp8_fast_accum"] = True
    with pytest.raises(ConfigValidationError, match="fp8_fast_accum"):
        parse_train_config(raw_bad_fa)

    # 2. 1B meta-device state_dict key/shape exact parity (890 keys, 0 new keys)
    raw_1b_fp8 = yaml.safe_load((ROOT_DIR / "configs" / "p4_1b_v2_maxspeed.yaml").read_text(encoding="utf-8"))
    raw_1b_fp8["model"]["bitlinear"]["matmul_backend"] = "fp8"
    raw_1b_fp8["model"]["bitlinear"]["fp8_backward"] = True
    raw_1b_fp8["model"]["bitlinear"]["fp8_grad_dtype"] = "e5m2"
    raw_1b_fp8["model"]["bitlinear"]["fp8_fast_accum"] = False
    cfg_1b_fp8 = parse_train_config(raw_1b_fp8)
    with torch.device("meta"):
        m_1b_base = DummyQwenHybridModel(cfg_1b_base.model)
        m_1b_fp8 = DummyQwenHybridModel(cfg_1b_fp8.model)
    sd_base = m_1b_base.state_dict()
    sd_fp8 = m_1b_fp8.state_dict()
    assert len(sd_base) == 890
    assert list(sd_base.keys()) == list(sd_fp8.keys())
    for k in sd_base:
        assert sd_base[k].shape == sd_fp8[k].shape

    if not torch.cuda.is_available():
        return

    device = torch.device("cuda")
    real_fp8_hw = tk_mod.supports_fp8_matmul(device)

    # 3. Packet 2: Exact dynamic CUDA C FP8 kernels (single, dual, all-zero, RMSNorm+FP8, SwiGLU+RMSNorm+FP8)
    # Plus SM-aligned persistent wave helpers (Blackwell 188 SMs, A100 108 SMs, L4 58 SMs, 3060 28 SMs)
    # and 1-pass ternary/binary weight quant directly into w_fp8.
    for sm in (28, 58, 108, 188):
        for k_dim in (256, 512, 2048, 6656):
            g = ck_mod._persistent_bwd_groups(24576, k_dim, sm)
            assert g % sm == 0 and g >= sm, f"Non-SM-aligned bwd groups {g} for sm={sm}, k={k_dim}"
        for hr in (False, True):
            p = ck_mod._persistent_amax_blocks(sm, high_reg=hr)
            assert p % sm == 0 and p <= 1024, f"Invalid amax blocks {p} for sm={sm}"

    w_qtest = torch.randn(256, 512, device=device, dtype=torch.bfloat16)
    sw_qtest = w_qtest.abs().mean(dtype=torch.float32).clamp(min=1e-5)
    wi8_q = torch.empty_like(w_qtest, dtype=torch.int8)
    ws_q = torch.empty_like(w_qtest)
    wfp8_q = torch.empty_like(w_qtest, dtype=torch.float8_e4m3fn)
    for is_bin in (False, True):
        if ck_mod.cuda_quant_ternary_scaled_bf16_inplace(
            w_qtest, sw_qtest, ws_q, out_w_i8=wi8_q, out_w_fp8=wfp8_q, is_binary=is_bin
        ):
            ref_wfp8 = wi8_q.to(torch.bfloat16).to(torch.float8_e4m3fn)
            assert torch.equal(wfp8_q.view(torch.uint8), ref_wfp8.view(torch.uint8))

    torch.manual_seed(77)
    for dt, fp8_max in ((torch.float8_e4m3fn, 448.0), (torch.float8_e5m2, 57344.0)):
        for r, c in ((512, 2048), (128, 576), (37, 131)):
            x = torch.randn(r, c, device=device, dtype=torch.bfloat16) * 3.5
            xf = x.float()
            amax = xf.abs().amax().clamp(min=1e-12)
            ref_scale = amax / fp8_max
            ref_row = (xf * (fp8_max / amax)).clamp(-fp8_max, fp8_max).to(dt)
            ref_t = ref_row.view(torch.uint8).t().contiguous()

            out_r1, out_t1, s1 = ck_mod.cuda_fp8_quant_bf16(x, dt, 1e-12, need_t=False)
            assert out_t1 is None
            assert torch.equal(out_r1.view(torch.uint8), ref_row.view(torch.uint8))
            assert torch.allclose(s1, ref_scale, rtol=1e-6, atol=1e-12)

            out_r2, out_t2, s2 = ck_mod.cuda_fp8_quant_bf16(x, dt, 1e-12, need_t=True)
            assert out_t2 is not None and out_t2.shape == (c, r) and out_t2.is_contiguous()
            assert torch.equal(out_r2.view(torch.uint8), ref_row.view(torch.uint8))
            assert torch.equal(out_t2.view(torch.uint8), ref_t)
            assert torch.allclose(s2, ref_scale, rtol=1e-6, atol=1e-12)

        # All-zero tensor must clamp cleanly to eps (zero NaN/Inf)
        z = torch.zeros(64, 128, device=device, dtype=torch.bfloat16)
        zr, zt, zs = ck_mod.cuda_fp8_quant_bf16(z, dt, 1e-12, need_t=True)
        assert zt is not None and torch.isfinite(zs).all() and float(zs.item()) > 0.0
        assert (zr.view(torch.uint8) == 0).all() and (zt.view(torch.uint8) == 0).all()

    for k in (128, 384, 576, 2048, 6656):
        x = torch.randn(192, k, device=device, dtype=torch.bfloat16) * 2.0
        nw = (torch.randn(k, device=device, dtype=torch.bfloat16) * 0.25 + 1.0)
        xf = x.float()
        ref_rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        xn_fp32 = xf * ref_rstd * nw.float()
        ref_s = xn_fp32.abs().amax().clamp(min=1e-12) / 448.0
        q_fp8, s, rstd = ck_mod.cuda_rmsnorm_fp8_rstd_bf16(x, nw, 1e-5, 1e-12)
        assert torch.allclose(rstd, ref_rstd, rtol=1e-4, atol=1e-5)
        assert abs(float(s.item()) - float(ref_s.item())) / float(ref_s.item()) < 1e-5
        dq = q_fp8.float() * s.float()
        assert F.cosine_similarity(dq.flatten(), xn_fp32.flatten(), dim=0).item() > 0.999

    for k in (256, 768, 6656):
        g = torch.randn(128, k, device=device, dtype=torch.bfloat16)
        u = torch.randn(128, k, device=device, dtype=torch.bfloat16)
        nw = (torch.randn(k, device=device, dtype=torch.bfloat16) * 0.25 + 1.0)
        gf = g.float()
        hf = (gf * torch.sigmoid(gf)) * u.float()
        ref_rstd = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        hn_fp32 = hf * ref_rstd * nw.float()
        ref_s = hn_fp32.abs().amax().clamp(min=1e-12) / 448.0
        q_fp8, s, rstd = ck_mod.cuda_swiglu_rmsnorm_fp8_rstd_bf16(g, u, nw, 1e-5, 1e-12)
        assert torch.allclose(rstd, ref_rstd, rtol=1e-4, atol=1e-5)
        assert abs(float(s.item()) - float(ref_s.item())) / float(ref_s.item()) < 1e-5
        dq = q_fp8.float() * s.float()
        assert F.cosine_similarity(dq.flatten(), hn_fp32.flatten(), dim=0).item() > 0.999

    # 4. Patch FP8 capability + _scaled_mm spy to verify Packet 1, 3, and 4 end-to-end on any CUDA GPU
    orig_scaled_mm = torch._scaled_mm
    fast_accum_flags: list[tuple[torch.dtype, bool]] = []

    def _spy_scaled_mm(
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: torch.Tensor | None = None,
        scale_result: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
        use_fast_accum: bool = False,
    ) -> torch.Tensor:
        fast_accum_flags.append((a.dtype, bool(use_fast_accum)))
        if real_fp8_hw:
            return orig_scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                bias=bias,
                scale_result=scale_result,
                out_dtype=out_dtype,
                use_fast_accum=use_fast_accum,
            )
        out = (a.float() @ b.float()) * (scale_a.float() * scale_b.float())
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype or torch.bfloat16)

    monkeypatch.setattr(tk_mod, "supports_fp8_matmul", lambda _d=None: True)
    monkeypatch.setattr(bl_mod, "supports_fp8_matmul", lambda _d=None: True)
    monkeypatch.setattr(s1_mod, "supports_fp8_matmul", lambda _d=None: True)
    monkeypatch.setattr(torch, "_scaled_mm", _spy_scaled_mm)

    # 5. Packet 4: verify use_fast_accum=False by default and True ONLY in fwd when fp8_fast_accum=True
    for fa_opt in (False, True):
        fast_accum_flags.clear()
        bl = bl_mod.BitLinear(
            256,
            256,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
            matmul_backend="fp8",
            fp8_backward=True,
            fp8_grad_dtype="e5m2",
            fp8_fast_accum=fa_opt,
        ).to(device=device, dtype=torch.bfloat16)
        bl.refresh_quantized_weight_cache(torch.bfloat16)
        xin = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = bl(xin)
        y.sum().backward()
        assert len(fast_accum_flags) == 3  # 1 fwd (e4m3) + 2 bwd (e5m2)
        assert fast_accum_flags[0] == (torch.float8_e4m3fn, fa_opt)
        assert fast_accum_flags[1] == (torch.float8_e5m2, False)
        assert fast_accum_flags[2] == (torch.float8_e5m2, False)

    # 6. Packet 3: FusedRMSNormFP8LinearFn & FusedSwiGLURMSNormFP8LinearFn (fp8_bwd True & False + frozen x)
    for use_fp8_bwd in (False, True):
        torch.manual_seed(11)
        g = torch.randn(2, 64, 512, device=device, dtype=torch.bfloat16)
        u = torch.randn(2, 64, 512, device=device, dtype=torch.bfloat16)
        dy = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)
        lr_ref = s1_mod.LowRankBitLinear(
            512,
            256,
            target_bits=0.56,
            rank_align=64,
            bias=True,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
            matmul_backend="auto",
        ).to(device=device, dtype=torch.bfloat16)
        lr_fp8 = s1_mod.LowRankBitLinear(
            512,
            256,
            target_bits=0.56,
            rank_align=64,
            bias=True,
            fast_ternary_autograd=True,
            cache_quantized_weights=True,
            matmul_backend="fp8",
            fp8_backward=use_fp8_bwd,
            fp8_grad_dtype="e5m2",
        ).to(device=device, dtype=torch.bfloat16)
        lr_fp8.load_state_dict(lr_ref.state_dict())
        lr_ref.refresh_quantized_weight_cache(torch.bfloat16)
        lr_fp8.refresh_quantized_weight_cache(torch.bfloat16)

        g1, u1 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
        g2, u2 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = lr_ref.forward_from_swiglu(g1, u1)
            y2 = lr_fp8.forward_from_swiglu(g2, u2)
        y1.backward(dy)
        y2.backward(dy)
        assert F.cosine_similarity(y1.float().flatten(), y2.float().flatten(), dim=0).item() > 0.996
        assert F.cosine_similarity(g1.grad.float().flatten(), g2.grad.float().flatten(), dim=0).item() > 0.99
        assert F.cosine_similarity(u1.grad.float().flatten(), u2.grad.float().flatten(), dim=0).item() > 0.99
        assert F.cosine_similarity(
            lr_ref.in_norm.weight.grad.float().flatten(),
            lr_fp8.in_norm.weight.grad.float().flatten(),
            dim=0,
        ).item() > 0.99
        assert F.cosine_similarity(
            lr_ref.mid_norm.weight.grad.float().flatten(),
            lr_fp8.mid_norm.weight.grad.float().flatten(),
            dim=0,
        ).item() > 0.99
        assert F.cosine_similarity(
            lr_ref.weight_a.grad.float().flatten(), lr_fp8.weight_a.grad.float().flatten(), dim=0
        ).item() > 0.99
        assert F.cosine_similarity(
            lr_ref.weight_b.grad.float().flatten(), lr_fp8.weight_b.grad.float().flatten(), dim=0
        ).item() > 0.99

        # Frozen inputs (requires_grad=False): norm_weight & weight grads still populate cleanly
        lr_fp8.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_frz = lr_fp8.forward_from_swiglu(g.detach(), u.detach())
        y_frz.backward(dy)
        assert lr_fp8.in_norm.weight.grad is not None and torch.isfinite(lr_fp8.in_norm.weight.grad).all()
        assert lr_fp8.mid_norm.weight.grad is not None and torch.isfinite(lr_fp8.mid_norm.weight.grad).all()
        assert lr_fp8.weight_a.grad is not None and torch.isfinite(lr_fp8.weight_a.grad).all()
        assert lr_fp8.weight_b.grad is not None and torch.isfinite(lr_fp8.weight_b.grad).all()

        # M=1 decode fallback on forward_from_swiglu
        g_dec = torch.randn(1, 1, 512, device=device, dtype=torch.bfloat16)
        u_dec = torch.randn(1, 1, 512, device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_dec = lr_fp8.forward_from_swiglu(g_dec, u_dec)
        assert y_dec.shape == (1, 1, 256) and torch.isfinite(y_dec).all()

    # 7. Packet 1: Shared-input FP8 pre-quantization in MLA & SwiGLUMLP matches unshared reference bit-exact
    raw_s = _make_tiny_mla_raw(tmp_path, train_on_context=True)
    raw_s["model"]["hidden_size"] = 256
    raw_s["model"]["intermediate_size"] = 512
    raw_s["model"]["mla"]["num_heads"] = 4
    raw_s["model"]["mla"]["q_lora_rank"] = 128
    raw_s["model"]["mla"]["kv_lora_rank"] = 64
    raw_s["model"]["mla"]["qk_nope_head_dim"] = 32
    raw_s["model"]["mla"]["qk_rope_head_dim"] = 32
    raw_s["model"]["mla"]["v_head_dim"] = 64
    raw_s["model"]["bitlinear"]["rank_align"] = 64
    raw_s["model"]["bitlinear"]["skip_redundant_double_norm"] = True
    raw_s["model"]["bitlinear"]["fast_ternary_autograd"] = True
    raw_s["model"]["bitlinear"]["cache_quantized_weights"] = True
    raw_s["model"]["bitlinear"]["matmul_backend"] = "fp8"
    raw_s["model"]["bitlinear"]["fp8_backward"] = True
    cfg_s = parse_train_config(raw_s)

    torch.manual_seed(55)
    mlp_shared = dm_mod.SwiGLUMLP(cfg_s.model).to(device=device, dtype=torch.bfloat16)
    mlp_unshared = dm_mod.SwiGLUMLP(cfg_s.model).to(device=device, dtype=torch.bfloat16)
    mlp_unshared.load_state_dict(mlp_shared.state_dict())
    for m_sub in (mlp_shared, mlp_unshared):
        for mod in m_sub.modules():
            if isinstance(mod, (bl_mod.BitLinear, s1_mod.LowRankBitLinear)):
                mod.refresh_quantized_weight_cache(torch.bfloat16)

    x_mlp = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)
    dy_mlp = torch.randn(2, 64, 256, device=device, dtype=torch.bfloat16)
    x_s = x_mlp.clone().requires_grad_(True)
    x_u = x_mlp.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_s = mlp_shared(x_s)
    y_s.backward(dy_mlp)
    with monkeypatch.context() as mp:
        mp.setattr(dm_mod, "prequantize_shared_fp8", lambda *_a, **_kw: None)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_u = mlp_unshared(x_u)
        y_u.backward(dy_mlp)
    assert torch.equal(y_s, y_u)
    assert torch.allclose(x_s.grad.float(), x_u.grad.float(), atol=1e-5, rtol=1e-5)

    # MLA shared FP8 pre-quant parity + M=1 cached decoding safety
    mla_shared = mla_mod.MultiHeadLatentAttention(
        hidden_size=256,
        num_heads=4,
        kv_lora_rank=64,
        q_lora_rank=128,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=64,
        rms_norm_eps=1e-5,
        linear_builder=lambda i, o, skip_input_norm=False: dm_mod._build_linear(
            i, o, cfg_s.model, skip_input_norm=skip_input_norm
        ),
        skip_redundant_double_norm=True,
    ).to(device=device, dtype=torch.bfloat16)
    mla_unshared = mla_mod.MultiHeadLatentAttention(
        hidden_size=256,
        num_heads=4,
        kv_lora_rank=64,
        q_lora_rank=128,
        qk_nope_head_dim=32,
        qk_rope_head_dim=32,
        v_head_dim=64,
        rms_norm_eps=1e-5,
        linear_builder=lambda i, o, skip_input_norm=False: dm_mod._build_linear(
            i, o, cfg_s.model, skip_input_norm=skip_input_norm
        ),
        skip_redundant_double_norm=True,
    ).to(device=device, dtype=torch.bfloat16)
    mla_unshared.load_state_dict(mla_shared.state_dict())
    for m_sub in (mla_shared, mla_unshared):
        for mod in m_sub.modules():
            if isinstance(mod, (bl_mod.BitLinear, s1_mod.LowRankBitLinear)):
                mod.refresh_quantized_weight_cache(torch.bfloat16)

    rot = dm_mod.RotaryEmbedding(head_dim=32, max_seq_len=128).to(device)
    cos, sin = rot(64, torch.bfloat16)
    xm_s = x_mlp.clone().requires_grad_(True)
    xm_u = x_mlp.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ym_s, _ = mla_shared(xm_s, cos, sin)
    ym_s.backward(dy_mlp)
    with monkeypatch.context() as mp:
        mp.setattr(mla_mod, "prequantize_shared_fp8", lambda *_a, **_kw: None)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ym_u, _ = mla_unshared(xm_u, cos, sin)
        ym_u.backward(dy_mlp)
    assert torch.equal(ym_s, ym_u)
    assert torch.allclose(xm_s.grad.float(), xm_u.grad.float(), atol=1e-5, rtol=1e-5)

    # Incremental KV-cache decode (prefill 5 tokens + 1 decode token — M not mult-16!)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        cos_d, sin_d = rot(8, torch.bfloat16)
        y_pre, kv = mla_shared(
            torch.randn(1, 5, 256, device=device, dtype=torch.bfloat16),
            cos_d[:5],
            sin_d[:5],
            use_cache=True,
        )
        assert kv is not None and torch.isfinite(y_pre).all()
        y_tok, kv2 = mla_shared(
            torch.randn(1, 1, 256, device=device, dtype=torch.bfloat16),
            cos_d,
            sin_d,
            past_kv=kv,
            use_cache=True,
        )
        assert kv2 is not None and y_tok.shape == (1, 1, 256) and torch.isfinite(y_tok).all()
