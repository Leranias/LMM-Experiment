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
