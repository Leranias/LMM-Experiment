"""Unit tests for Paket 1: lossless 2-bit packed inference, Engram quantization/offload, and export/load."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from src.config import load_train_config
from src.model.bitlinear import BitLinear
from src.model.dummy_model import DummyQwenHybridModel
from src.model.packed import (
    PACKED_FORMAT_VERSION,
    PackedBitLinear,
    PackedEngramEmbedding,
    PackedLowRankBitLinear,
    enable_packed_decode_graphs,
    load_packed_checkpoint,
    pack_ternary_2bit,
    unpack_ternary_2bit,
)
from src.model.sub1bit import LowRankBitLinear

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.export_packed import export_packed_checkpoint
from scripts.infer_local import load_model_for_inference


@pytest.mark.parametrize("in_features", [16, 17, 63, 64])
@pytest.mark.parametrize("is_binary", [False, True])
def test_pack_unpack_ternary_2bit_exact_roundtrip(in_features: int, is_binary: bool) -> None:
    torch.manual_seed(42)
    w = torch.randn(32, in_features, dtype=torch.float32)
    packed, scale = pack_ternary_2bit(w, eps=1e-5, is_binary=is_binary)

    assert packed.dtype == torch.uint8
    assert packed.shape == (32, (in_features + 3) // 4)
    assert scale.dtype == torch.float32 and scale.ndim == 0

    unpacked = unpack_ternary_2bit(packed, in_features=in_features, dtype=torch.float32)
    assert unpacked.shape == (32, in_features)

    # Verify exact equality with BitLinear's ternary/binary quantization rule
    expected_scale = w.abs().mean().clamp(min=1e-5)
    assert torch.allclose(scale, expected_scale, atol=1e-7)
    if is_binary:
        expected_codes = torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))
    else:
        expected_codes = torch.clamp(torch.round(w / expected_scale), -1.0, 1.0)
    assert torch.equal(unpacked, expected_codes)


@pytest.mark.parametrize("skip_norm", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_packed_bitlinear_and_lowrank_mathematical_parity(skip_norm: bool, with_bias: bool) -> None:
    torch.manual_seed(123)
    x = torch.randn(2, 5, 64, dtype=torch.float32)

    # 1. BitLinear (1.58bit) parity
    bl = BitLinear(64, 48, bias=with_bias, mode="1.58bit", skip_input_norm=skip_norm).eval()
    pbl = PackedBitLinear.from_bitlinear(bl, param_dtype=torch.float32).eval()
    with torch.no_grad():
        y_ref = bl(x)
        y_packed = pbl(x)
    assert torch.allclose(y_ref, y_packed, atol=1e-5, rtol=1e-4)

    # 2. LowRankBitLinear parity
    lr = LowRankBitLinear(
        64, 48, target_bits=0.5, bias=with_bias, rank_align=8, skip_input_norm=skip_norm
    ).eval()
    plr = PackedLowRankBitLinear.from_lowrank_bitlinear(lr, param_dtype=torch.float32).eval()
    with torch.no_grad():
        y_ref_lr = lr(x)
        y_packed_lr = plr(x)
    assert torch.allclose(y_ref_lr, y_packed_lr, atol=1e-5, rtol=1e-4)
    assert plr.packed_weight_a.dtype == torch.uint8
    assert plr.packed_weight_b.dtype == torch.uint8


@pytest.mark.parametrize("engram_dtype", ["bf16", "int8", "int4"])
def test_packed_engram_embedding_dtypes_and_cpu_offload(engram_dtype: str) -> None:
    torch.manual_seed(7)
    emb = nn.Embedding(256, 32)
    nn.init.normal_(emb.weight, mean=0.0, std=0.05)

    p_emb = PackedEngramEmbedding.from_embedding(
        emb, engram_dtype=engram_dtype, engram_device="cpu"
    )
    idx = torch.randint(0, 256, (2, 8, 4), dtype=torch.long)

    with torch.no_grad():
        ref = emb(idx)
        out = p_emb(idx)

    assert out.shape == ref.shape
    max_err = (ref.float() - out.float()).abs().max().item()
    if engram_dtype == "bf16":
        assert max_err < 1e-3
    elif engram_dtype == "int8":
        assert max_err < 3e-3
    else:  # int4
        assert max_err < 2.5e-2

    # If CUDA is available, verify CPU offload stays strictly on CPU after .to("cuda")
    if torch.cuda.is_available():
        p_emb.to("cuda")
        assert p_emb.weight.device.type == "cpu"
        idx_gpu = idx.to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_gpu = p_emb(idx_gpu)
        assert out_gpu.device.type == "cuda"
        assert out_gpu.shape == ref.shape


@pytest.mark.parametrize("ext", [".safetensors", ".pt"])
@pytest.mark.parametrize("engram_dtype", ["bf16", "int8", "int4"])
def test_export_and_load_packed_roundtrip(tmp_path: Path, ext: str, engram_dtype: str) -> None:
    raw = yaml.safe_load((ROOT_DIR / "configs" / "p3b_1b_l4_tier2.yaml").read_text(encoding="utf-8"))
    raw["model"]["vocab_size"] = 128
    raw["model"]["hidden_size"] = 64
    raw["model"]["embed_dim"] = 32
    raw["model"]["num_layers"] = 3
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

    cfg_path = tmp_path / "tiny_mla.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg = load_train_config(cfg_path)

    torch.manual_seed(99)
    ref_model = DummyQwenHybridModel(cfg.model).eval()
    raw_ckpt = tmp_path / "raw_step.pt"
    torch.save(
        {
            "step": 100,
            "model_state_dict": ref_model.state_dict(),
            "extra_state": {"loss": 3.76, "total_tokens_seen": 9999},
        },
        raw_ckpt,
    )

    packed_path = tmp_path / f"packed_{engram_dtype}{ext}"
    res = export_packed_checkpoint(
        checkpoint_path=raw_ckpt,
        config_path=cfg_path,
        output_path=packed_path,
        engram_dtype=engram_dtype,
        engram_device="cpu",
        non_packed_dtype="fp32",
        verbose=False,
    )
    assert packed_path.is_file()
    assert res["pack_meta"]["format"] == PACKED_FORMAT_VERSION
    assert res["pack_meta"]["bitlinear_packed"] > 0
    assert res["pack_meta"]["lowrank_packed"] > 0
    assert res["pack_meta"]["engram_tables_packed"] == 1
    assert res["packed_size_mb"] < res["source_size_mb"]

    # Load directly via infer_local's auto-detect loader (without needing --config!)
    loaded_model, loaded_cfg, meta = load_model_for_inference(
        packed_path, config_path=None, device=torch.device("cpu"), weight_dtype=torch.float32
    )
    assert meta["packed"] is True
    assert meta["step"] == 100
    assert loaded_cfg.model.backend == "mla"
    assert loaded_model.lm_head.weight.data_ptr() == loaded_model.embed_tokens.weight.data_ptr()

    # Check forward logits parity & cached greedy generation parity
    prompt = torch.tensor([[5, 12, 23, 34, 45, 56]], dtype=torch.long)
    with torch.no_grad():
        ref_logits = ref_model(input_ids=prompt, return_logits=True)["logits"]
        pk_logits = loaded_model(input_ids=prompt, return_logits=True)["logits"]
    max_diff = (ref_logits - pk_logits).abs().max().item()
    if engram_dtype == "bf16":
        assert max_diff < 2e-2
        ref_gen = ref_model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
        pk_gen = loaded_model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
        assert torch.equal(ref_gen, pk_gen)
    else:
        assert max_diff < 0.25

    # Also verify direct load_packed_checkpoint with engram_device_override
    m2, _, meta2 = load_packed_checkpoint(packed_path, device=torch.device("cpu"), engram_device_override="cpu")
    assert meta2["pack_meta"]["engram_device"] == "cpu"
    assert m2.quantization_stats()["effective_bits_per_param"] == ref_model.quantization_stats()["effective_bits_per_param"]

    # On CUDA, verify enable_packed_decode_graphs produces bit-exact decode output
    if torch.cuda.is_available() and ext == ".safetensors" and engram_dtype == "bf16":
        cuda_dev = torch.device("cuda")
        m_cuda, _, _ = load_packed_checkpoint(packed_path, device=cuda_dev, engram_device_override="cpu")
        p_cuda = prompt.to(cuda_dev)
        out_eager = m_cuda.generate(
            p_cuda, max_new_tokens=6, temperature=0.0, use_cache=True, autocast_dtype=torch.bfloat16
        )
        n_graphs = enable_packed_decode_graphs(m_cuda, device=cuda_dev, dtype=torch.bfloat16)
        assert n_graphs > 0
        out_graph = m_cuda.generate(
            p_cuda, max_new_tokens=6, temperature=0.0, use_cache=True, autocast_dtype=torch.bfloat16
        )
        assert torch.equal(out_eager, out_graph)
