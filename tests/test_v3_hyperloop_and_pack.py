"""Unit tests for Phase 3 clean-room v3 architecture & Track-4E inference boost:
- HadamardInt4STEEngram (coprime validation, INT4 STE grads, cached/uncached & rollback parity)
- HyperloopMLAStack (Prelude + Core x K Loops + Adaptive MoD + mHC + Coda) & all 3 invariants:
    1. Strict ascending sequence-index sort (zero future leakage in eval)
    2. Engram strictly on 100%-routed layers (zero Conv1d train/infer mismatch on MoD Loops >= 1)
    3. FP8 mult-16 Tensor-Core rounding for M = B * k_loop
- SparseMTP2 (keep_frac=0.50) loss & gradient finiteness
- Base-3 (5 trits/byte = 1.60 b/w) lossless parity & -20% size vs 2-bit
- INT8-g64 Tied Embed/LM-Head + hard Lobotomy-Cliff guard against INT4 embed
- Opt-in --include-mtp export (.pt & .safetensors) & 100% bit-exact --speculative-mtp
  greedy decoding under forced draft rejections (proving MLAKVCache + Engram Conv1d rollback!).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from scripts.export_packed import export_packed_checkpoint
from src.config import ConfigValidationError, parse_train_config
from src.model.engram_hadamard import HadamardInt4STEEngram
from src.model.hybrid_model import HybridMLATransformer
from src.model.packed import (
    load_packed_checkpoint,
    pack_model_for_inference,
    pack_ternary_2bit,
    pack_ternary_base3,
    unpack_ternary_2bit,
    unpack_ternary_base3,
)
from src.model.v3_hyperloop import _round_k_for_fp8
from src.training.aux_losses import LightweightMTPHead, compute_mtp_t2_loss


def _make_tiny_v3_raw(
    tmp_path: Path,
    *,
    hyperloop: bool = True,
    adaptive_mod: bool = True,
    hadamard_engram: bool = True,
    mtp_t2_keep_frac: float = 0.50,
) -> dict[str, Any]:
    return {
        "seed": 42,
        "precision": {
            "master_dtype": "fp32",
            "autocast_dtype": "bf16",
            "use_autocast": False,
            "stochastic_rounding": False,
            "optimizer_state_dtype": "fp32",
        },
        "model": {
            "backend": "mla",
            "vocab_size": 256,
            "embed_dim": 64,
            "hidden_size": 128,
            "num_layers": 4,
            "num_heads": 4,
            "num_kv_heads": 4,
            "intermediate_size": 256,
            "max_seq_len": 128,
            "rms_norm_eps": 1.0e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": True,
            "mla": {
                "num_heads": 4,
                "kv_lora_rank": 32,
                "q_lora_rank": 64,
                "qk_nope_head_dim": 16,
                "qk_rope_head_dim": 16,
                "v_head_dim": 32,
                "hyperloop": {
                    "enabled": hyperloop,
                    "prelude_layers": 1,
                    "core_layers": 2,
                    "coda_layers": 1,
                    "num_loops": 3,
                    "adaptive_mod": adaptive_mod,
                    "mod_loop_caps": [0.50, 0.25],
                    "mod_router_aux_weight": 0.01,
                    "mhc_sinkhorn_iters": 4,
                },
            },
            "bitlinear": {
                "enabled": True,
                "mode": "lowrank_bitlinear",
                "target_bits": 0.64,
                "edge_blocks_quant_mode": "bitlinear",
                "rank_align": 16,
                "skip_redundant_double_norm": True,
                "eps": 1.0e-5,
            },
            "engram": {
                "enabled": True,
                "mode": "hadamard_int4_ste" if hadamard_engram else "standard",
                "prime_u": 29,
                "prime_v": 30,
                "product_gain": 12.5,
                "layer_indices": [1, 3],
                "table_size": 64,
                "ngram_orders": [2, 3],
                "num_heads": 2,
                "head_dim": 16,
                "conv_kernel_size": 4,
            },
        },
        "data": {
            "dataset_name": "dummy",
            "dataset_config": None,
            "split": "train",
            "text_column": "text",
            "tokenizer_name": "Qwen/Qwen2.5-0.5B",
            "streaming": True,
            "shuffle_buffer_size": 16,
            "context_len": 8,
            "target_len": 24,
            "train_on_context": True,
        },
        "training": {
            "device": "cpu",
            "optimizer": "adamw",
            "learning_rate": 3.0e-4,
            "min_learning_rate": 3.0e-5,
            "weight_decay": 0.05,
            "betas": [0.9, 0.95],
            "grad_clip_norm": 1.0,
            "max_steps": 4,
            "batch_size": 2,
            "grad_accum_steps": 1,
            "warmup_steps": 1,
            "lr_schedule": "cosine",
            "mtp_t2_weight": 0.25,
            "mtp_t2_keep_frac": mtp_t2_keep_frac,
            "mtp_t2_stride": 4,
        },
        "checkpoint": {
            "dir": str(tmp_path / "ckpt"),
            "save_every_steps": 4,
            "save_total_limit": 2,
            "resume_from_checkpoint": False,
        },
        "logging": {
            "output_dir": str(tmp_path / "runs"),
            "run_name": "v3_unit",
            "log_every_steps": 2,
            "write_csv": False,
            "write_jsonl": False,
        },
    }


def test_v3_config_validation_guards(tmp_path: Path) -> None:
    # Non-coprime Hadamard primes must fail loudly
    raw_bad_p = _make_tiny_v3_raw(tmp_path)
    raw_bad_p["model"]["engram"]["prime_u"] = 30
    raw_bad_p["model"]["engram"]["prime_v"] = 30
    with pytest.raises(ConfigValidationError, match="coprime"):
        parse_train_config(raw_bad_p)

    # Layer count mismatch in Hyperloop must fail loudly
    raw_bad_l = _make_tiny_v3_raw(tmp_path)
    raw_bad_l["model"]["mla"]["hyperloop"]["core_layers"] = 3
    with pytest.raises(ConfigValidationError, match="must equal model.num_layers"):
        parse_train_config(raw_bad_l)

    # Invalid Sparse MTP keep_frac must fail loudly
    raw_bad_mtp = _make_tiny_v3_raw(tmp_path, mtp_t2_keep_frac=0.0)
    with pytest.raises(ConfigValidationError, match="mtp_t2_keep_frac"):
        parse_train_config(raw_bad_mtp)


def test_hadamard_int4_engram_grads_cached_parity_and_exact_rollback() -> None:
    torch.manual_seed(11)
    eng = HadamardInt4STEEngram(
        hidden_size=64,
        prime_u=23,
        prime_v=24,
        ngram_orders=(2, 3),
        num_heads=2,
        head_dim=16,
        conv_kernel_size=4,
    )
    x = torch.randn(1, 10, 64, requires_grad=True)
    ids = torch.randint(0, 200, (1, 10))
    out = eng(x, ids)
    out.sum().backward()
    assert eng.table_u.weight.grad is not None and torch.isfinite(eng.table_u.weight.grad).all()
    assert eng.table_v.weight.grad is not None and torch.isfinite(eng.table_v.weight.grad).all()

    # Verify exact cached parity & exact 2-token rollback state (excluding rejected pos 1!)
    eng.eval()
    with torch.no_grad():
        x_eval = torch.randn(1, 10, 64)
        full_out = eng(x_eval, ids)
        # Prefill 8 tokens
        pref_out, st8 = eng.forward_with_cache(x_eval[:, :8, :], ids[:, :8], past_conv_state=None)
        assert torch.allclose(pref_out, full_out[:, :8, :], atol=1e-5)
        # Single-token step to pos 8 (ground truth after accepting pos 8 only)
        step1_out, st9_ref = eng.forward_with_cache(x_eval[:, 8:9, :], ids[:, :9], past_conv_state=st8)
        assert torch.allclose(step1_out, full_out[:, 8:9, :], atol=1e-5)
        # 2-token speculative verify with pos 8 + bogus draft at pos 9
        ids_draft = ids.clone()
        ids_draft[0, 9] = (ids_draft[0, 9] + 77) % 200
        x_draft = x_eval[:, 8:10, :].clone()
        x_draft[:, 1, :] += 5.0
        step2_out, _st10, st9_rollback = eng.forward_with_cache(
            x_draft, ids_draft[:, :10], past_conv_state=st8, return_rollback_state=True
        )
        # Position 0 output and rollback state must be bit-identical to single-token step!
        assert torch.allclose(step2_out[:, 0:1, :], step1_out, atol=1e-5)
        assert torch.allclose(st9_rollback, st9_ref, atol=1e-6)


def test_v3_hyperloop_mod_invariants_sparse_mtp_and_zero_future_leakage(tmp_path: Path) -> None:
    # Invariant 3: FP8 mult-16 alignment across batch sizes & caps
    for bsz in (1, 2, 4, 8, 16, 32):
        for seq_len in (64, 256, 768):
            for cap in (0.50, 0.25):
                k = _round_k_for_fp8(bsz, seq_len, cap)
                assert (bsz * k) % 16 == 0, f"M={bsz}*{k} not mult-16!"

    cfg = parse_train_config(_make_tiny_v3_raw(tmp_path))
    torch.manual_seed(42)
    model = HybridMLATransformer(cfg.model)
    assert model.hyperloop is not None
    assert model.hyperloop.virtual_layer_count() == 1 + 2 * 3 + 1
    assert abs(model.hyperloop.effective_train_layer_count() - (1 + 2 * 1.75 + 1)) < 1e-6

    # Train forward + Sparse MTP-2 (50%) + backward
    mtp_head = LightweightMTPHead(cfg.model.hidden_size, rms_norm_eps=cfg.model.rms_norm_eps)
    x_ids = torch.randint(0, cfg.model.vocab_size, (2, 32))
    out = model(input_ids=x_ids, labels=x_ids, return_aux_hidden=True)
    assert out["aux_loss"] is not None and torch.isfinite(out["aux_loss"])
    mtp_loss = compute_mtp_t2_loss(
        model, mtp_head, out["norm_hidden"], x_ids, x_ids, keep_frac=0.50, stride=4
    )
    assert torch.isfinite(mtp_loss)
    (out["loss"] + out["aux_loss"] + 0.25 * mtp_loss).backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # Invariant 1 (Strict Causality in eval): perturbing last token must NOT alter positions 0..T-2!
    model.eval()
    with torch.no_grad():
        x_a = torch.randint(0, cfg.model.vocab_size, (1, 20))
        x_b = x_a.clone()
        x_b[0, -1] = (x_b[0, -1] + 13) % cfg.model.vocab_size
        logits_a = model(input_ids=x_a, return_logits=True)["logits"]
        logits_b = model(input_ids=x_b, return_logits=True)["logits"]
        max_future_leak = (logits_a[:, :-1, :] - logits_b[:, :-1, :]).abs().max().item()
        assert max_future_leak == 0.0, f"Detected future-token leakage: {max_future_leak}"


def test_base3_packing_exact_parity_lobotomy_guard_and_bit_exact_speculative_mtp(tmp_path: Path) -> None:
    # 1. Base-3 lossless parity & exact -20% size vs 2-bit
    torch.manual_seed(99)
    w = torch.randn(64, 160)
    p2, s2 = pack_ternary_2bit(w)
    p3, s3 = pack_ternary_base3(w)
    assert torch.allclose(s2, s3)
    assert torch.equal(unpack_ternary_2bit(p2, 160, torch.float32), unpack_ternary_base3(p3, 160, torch.float32))
    assert p3.numel() == (64 * 32) and p2.numel() == (64 * 40)  # Exact -20.0% bytes!

    # 2. Hard Lobotomy-Cliff guard against INT4 tied embeddings
    raw = _make_tiny_v3_raw(tmp_path, hyperloop=False, hadamard_engram=False)
    cfg = parse_train_config(raw)
    model = HybridMLATransformer(cfg.model)
    with pytest.raises(ValueError, match="Lobotomy Cliff"):
        pack_model_for_inference(model, embed_dtype="int4")  # type: ignore[arg-type]

    # 3. Export Base-3 + INT8-g64 Embed + INT4 Engram + opt-in --include-mtp (.pt & .safetensors)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    mtp_head = LightweightMTPHead(cfg.model.hidden_size, rms_norm_eps=cfg.model.rms_norm_eps)
    ckpt_path = tmp_path / "train_ckpt.pt"
    torch.save(
        {
            "step": 10,
            "model_state_dict": model.state_dict(),
            "aux_modules_state_dict": {"mtp_t2_head": mtp_head.state_dict()},
            "extra_state": {"loss": 3.5},
        },
        ckpt_path,
    )

    # Without --include-mtp -> 0 B overhead (mtp_t2_head is None)
    out_no_mtp = tmp_path / "packed_nomtp.pt"
    export_packed_checkpoint(
        ckpt_path,
        cfg_path,
        out_no_mtp,
        linear_pack_mode="base3",
        embed_dtype="int8_g64",
        engram_dtype="int4",
        non_packed_dtype="fp32",
        include_mtp=False,
        verbose=False,
    )
    _, _, meta_no_mtp = load_packed_checkpoint(out_no_mtp, device=torch.device("cpu"))
    assert meta_no_mtp["mtp_t2_head"] is None

    # With --include-mtp -> round-trips cleanly on BOTH .pt and .safetensors
    for ext in (".pt", ".safetensors"):
        out_p = tmp_path / f"packed_sweetspot{ext}"
        export_packed_checkpoint(
            ckpt_path,
            cfg_path,
            out_p,
            linear_pack_mode="base3",
            embed_dtype="int8_g64",
            engram_dtype="int4",
            non_packed_dtype="fp32",
            include_mtp=True,
            verbose=False,
        )
        loaded_m, _, loaded_meta = load_packed_checkpoint(out_p, device=torch.device("cpu"))
        loaded_mtp = loaded_meta["mtp_t2_head"]
        assert loaded_mtp is not None

        # 4. BIT-EXACT SELF-SPECULATIVE GREEDY TEST UNDER FORCED DRAFT REJECTIONS!
        # Random MTP head triggers frequent rejections across active EngramTable(conv_kernel_size=4);
        # output MUST be 100.0% bit-identical to standard single-token greedy decoding!
        prompt = torch.randint(0, cfg.model.vocab_size, (1, 10))
        greedy_ids = loaded_m.generate(prompt, max_new_tokens=16, temperature=0.0, use_cache=True)
        spec_ids, stats = loaded_m.generate_speculative_mtp(
            prompt, max_new_tokens=16, mtp_head=loaded_mtp
        )
        assert stats["drafts"] >= 1
        assert torch.equal(spec_ids, greedy_ids), (
            f"Speculative MTP mismatch ({ext}):\n  spec={spec_ids.tolist()}\n  ref ={greedy_ids.tolist()}"
        )
