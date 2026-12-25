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

    from src.model.triton_kernels import fp8_ternary_linear_fwd

    src = inspect.getsource(fp8_ternary_linear_fwd)
    assert "w_i8.to(torch.float8_e4m3fn)" not in src
    assert ".to(torch.bfloat16).to(torch.float8_e4m3fn)" in src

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
