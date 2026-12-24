"""Unit tests for Paket 2: ChatML formatting, assistant-only loss masking, SFT pipeline, and --chat mode."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from src.config import load_train_config
from src.data.sft_streaming import (
    IGNORE_INDEX,
    IM_END,
    IM_START,
    SFTDatasetSource,
    StreamingSFTBatcher,
    encode_chatml_example,
    extract_messages,
    format_chatml_prompt,
    open_sft_streaming_sources,
    resolve_chatml_stop_token_ids,
)
from src.model.dummy_model import DummyQwenHybridModel

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.infer_local import generate_chat_reply, load_model_for_inference
from scripts.sft import load_sft_config, parse_sft_config, run_sft


class _ChatMLMockTokenizer:
    """Deterministic word/marker tokenizer supporting <|im_start|>, <|im_end|>, and <|endoftext|>."""

    eos_token_id = 1
    pad_token_id = 1
    unk_token_id = 0

    def __init__(self) -> None:
        self._special = {
            "<|endoftext|>": 1,
            IM_START: 2,
            IM_END: 3,
            "\n": 4,
        }
        self._vocab: dict[str, int] = dict(self._special)
        self._inv: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sid in self._special.items():
                if text.startswith(sp, i):
                    ids.append(sid)
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            ch = text[i]
            if ch not in self._vocab:
                tid = 5 + (ord(ch) % 110)
                self._vocab[ch] = tid
                self._inv[tid] = ch
            ids.append(self._vocab[ch])
            i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        special_ids = {1, 2, 3}
        out: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in special_ids:
                continue
            out.append(self._inv.get(tid, "?"))
        return "".join(out)


def test_sft_1b_config_matches_tier2_architecture_and_enforces_rules() -> None:
    sft_cfg = load_sft_config(ROOT_DIR / "configs" / "sft_1b.yaml")
    base_cfg = load_train_config(ROOT_DIR / "configs" / "p3b_1b_l4_tier2.yaml")

    assert sft_cfg.model == base_cfg.model
    assert sft_cfg.precision == base_cfg.precision
    assert sft_cfg.sft.streaming is True
    assert sft_cfg.sft.seq_len == 1024
    assert sft_cfg.checkpoint.save_total_limit == 2
    assert sft_cfg.training.learning_rate == pytest.approx(2.0e-5)
    assert len(sft_cfg.sft.sources) >= 1
    assert all("no_think" in s.split for s in sft_cfg.sft.sources)

    # Hard AGENTS.md rule: streaming=False must fail
    with pytest.raises(ValueError, match="streaming"):
        open_sft_streaming_sources(sft_cfg.sft.sources, streaming=False)


def test_extract_messages_normalizes_openai_sharegpt_alpaca_and_strips_think() -> None:
    # 1. OpenAI messages + <think> stripping
    m1 = extract_messages(
        {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "<think>Let me count...</think>\n4"},
            ]
        },
        strip_think_tags=True,
    )
    assert m1 == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "4"},
    ]

    # 2. ShareGPT conversations (Dolphin format)
    m2 = extract_messages(
        {
            "conversations": [
                {"from": "human", "value": "Hello"},
                {"from": "gpt", "value": "Hi there!"},
            ]
        }
    )
    assert m2 == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]

    # 3. Alpaca instruction/input/output
    m3 = extract_messages(
        {"instruction": "Summarize", "input": "Water is wet.", "output": "Wet water."}
    )
    assert m3[0]["role"] == "user" and "Summarize" in m3[0]["content"] and "Water is wet." in m3[0]["content"]
    assert m3[1] == {"role": "assistant", "content": "Wet water."}


def test_assistant_only_loss_masking_exact_positions_and_multiturn() -> None:
    tok = _ChatMLMockTokenizer()
    msgs = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Ask1"},
        {"role": "assistant", "content": "Ans1"},
        {"role": "user", "content": "Ask2"},
        {"role": "assistant", "content": "Ans2"},
    ]
    encoded = encode_chatml_example(msgs, tok, max_seq_len=256)
    assert encoded is not None
    input_ids, labels = encoded
    assert len(input_ids) == len(labels)

    # Reconstruct which tokens are supervised (labels != -100)
    supervised_tokens = [tid for tid, lbl in zip(input_ids, labels) if lbl != IGNORE_INDEX]
    for tid, lbl in zip(input_ids, labels):
        if lbl != IGNORE_INDEX:
            assert lbl == tid

    # Exact supervised text must be ONLY "Ans1<|im_end|>Ans2<|im_end|>" (zero system/user/headers)
    decoded_supervised = tok.decode(supervised_tokens, skip_special_tokens=False)
    assert decoded_supervised == f"Ans1{IM_END}Ans2{IM_END}"

    # Verify stop token IDs include <|im_end|> and eos
    stops = resolve_chatml_stop_token_ids(tok)
    assert tok.convert_tokens_to_ids(IM_END) in stops
    assert tok.eos_token_id in stops

    # Degenerate example with no assistant turn returns None
    assert encode_chatml_example([{"role": "user", "content": "Only user"}], tok, max_seq_len=64) is None


def test_streaming_sft_batcher_packing_and_padding() -> None:
    tok = _ChatMLMockTokenizer()
    records = [
        {"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": f"A{i}"}]}
        for i in range(12)
    ]
    sources = open_sft_streaming_sources([], streaming=True, records_override=records)

    for pack in (True, False):
        batcher = StreamingSFTBatcher(sources, tok, seq_len=48, batch_size=2, pack_sequences=pack)
        x, y = batcher.next_batch(torch.device("cpu"))
        assert x.shape == (2, 48)
        assert y.shape == (2, 48)
        # Position 0..47 must have supervised assistant tokens right from the early positions (no 256 mask!)
        assert (y[:, 1:] != IGNORE_INDEX).sum().item() > 0
        # First token (pos 0 = <|im_start|>) is masked
        assert (y[:, 0] == IGNORE_INDEX).all()


def test_run_sft_end_to_end_and_chat_mode_integration(tmp_path: Path) -> None:
    tok = _ChatMLMockTokenizer()
    raw = yaml.safe_load((ROOT_DIR / "configs" / "sft_1b.yaml").read_text(encoding="utf-8"))
    raw["precision"]["master_dtype"] = "fp32"
    raw["precision"]["use_autocast"] = False
    raw["precision"]["stochastic_rounding"] = False
    raw["precision"]["optimizer_state_dtype"] = "fp32"
    raw["precision"]["optimizer_state_stochastic_rounding"] = False

    raw["model"]["vocab_size"] = 128
    raw["model"]["hidden_size"] = 64
    raw["model"]["embed_dim"] = 32
    raw["model"]["num_layers"] = 2
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 4
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 128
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

    raw["sft"]["seq_len"] = 96
    raw["training"]["device"] = "cpu"
    raw["training"]["optimizer"] = "adamw"
    raw["training"]["gradient_checkpointing"] = False
    raw["training"]["torch_compile"] = False
    raw["training"]["max_steps"] = 3
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 1
    raw["training"]["warmup_steps"] = 1
    raw["checkpoint"]["dir"] = str(tmp_path / "sft_ckpts")
    raw["checkpoint"]["save_every_steps"] = 2
    raw["checkpoint"]["save_total_limit"] = 2
    raw["logging"]["output_dir"] = str(tmp_path / "sft_runs")
    raw["logging"]["run_name"] = "sft_unit_test"
    raw["generation"]["max_new_tokens"] = 8

    # Create a synthetic base checkpoint to initialize from
    base_cfg_tmp = parse_sft_config({**raw, "sft": {**raw["sft"], "init_from_checkpoint": None}})
    torch.manual_seed(0)
    base_model = DummyQwenHybridModel(base_cfg_tmp.model)
    base_ckpt = tmp_path / "base_40k.pt"
    torch.save({"step": 40000, "model_state_dict": base_model.state_dict()}, base_ckpt)
    raw["sft"]["init_from_checkpoint"] = str(base_ckpt)

    cfg_path = tmp_path / "tiny_sft.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_sft_config(cfg_path)

    records = [
        {
            "messages": [
                {"role": "system", "content": "Brief."},
                {"role": "user", "content": f"Q{i}: hi?"},
                {"role": "assistant", "content": f"A{i}: hello!"},
            ]
        }
        for i in range(16)
    ]

    res = run_sft(cfg, tokenizer_override=tok, records_override=records, verbose=False)
    assert res.end_step == 3
    assert res.initial_loss is not None and res.final_loss is not None
    assert res.supervised_tokens_seen > 0
    assert res.max_checkpoints_on_disk <= 2
    assert res.generated_chat_reply is not None

    summary = json.loads(res.summary_json_path.read_text(encoding="utf-8"))
    assert summary["generated_samples"]["chat_format"] == "chatml"

    # Load saved SFT checkpoint via infer_local and verify sft=True detection + ChatML reply helper
    sft_ckpt_dir = tmp_path / "sft_ckpts" / "step_00000003"
    loaded_model, loaded_cfg, meta = load_model_for_inference(
        sft_ckpt_dir, cfg_path, device=torch.device("cpu"), weight_dtype=torch.float32
    )
    assert meta["extra_state"]["sft"] is True
    assert meta["extra_state"]["chat_format"] == "chatml"

    chat_prompt = format_chatml_prompt(
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        add_generation_prompt=True,
    )
    assert chat_prompt.endswith(f"{IM_START}assistant\n")

    reply, tps, n_tok = generate_chat_reply(
        model=loaded_model,
        cfg=loaded_cfg,
        tok=tok,
        messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        device=torch.device("cpu"),
        max_new_tokens=6,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        use_cache=True,
        autocast_dtype=None,
        primer_len=0,
    )
    assert isinstance(reply, str)
    assert n_tok >= 1 and tps > 0.0
