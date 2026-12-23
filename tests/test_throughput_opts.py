"""Tests for L4 throughput optimizations: LigerFusedLinearCrossEntropyLoss, torch.compile, fused AdamW, TF32."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.config import parse_train_config
from src.model import HybridBitMambaEngramModel
from src.training.checkpoint import CheckpointManager, unwrap_model
from src.training.trainer import _build_optimizer, train_streaming

ROOT_DIR = Path(__file__).resolve().parent.parent
HAS_LIGER = importlib.util.find_spec("liger_kernel") is not None


class _ReferenceChunkedFusedLinearCE(nn.Module):
    """Chunked reference matching LigerFusedLinearCrossEntropyLoss(ignore_index, reduction='mean')."""

    def __init__(self, ignore_index: int = -100, chunk_size: int = 16) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size

    def forward(
        self,
        lin_weight: torch.Tensor,
        _input: torch.Tensor,
        target: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert _input.ndim == 2 and target.ndim == 1
        assert _input.dtype == lin_weight.dtype, (
            f"Liger requires matching dtypes, got {_input.dtype} vs {lin_weight.dtype}"
        )
        losses: list[torch.Tensor] = []
        valid_counts: list[torch.Tensor] = []
        for start in range(0, _input.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, _input.shape[0])
            chunk_logits = F.linear(_input[start:end], lin_weight, bias).float()
            chunk_tgt = target[start:end]
            valid = (chunk_tgt != self.ignore_index).sum()
            if int(valid.item()) > 0:
                chunk_sum = F.cross_entropy(
                    chunk_logits,
                    chunk_tgt,
                    ignore_index=self.ignore_index,
                    reduction="sum",
                )
                losses.append(chunk_sum)
                valid_counts.append(valid)
        total_valid = torch.stack(valid_counts).sum().clamp(min=1)
        return torch.stack(losses).sum() / total_valid.float()


def _build_small_m3_cfg(device: str = "cpu") -> dict:
    raw = yaml.safe_load(
        (ROOT_DIR / "configs" / "m3_100m_edge1bit_mid05bit_colab.yaml").read_text(encoding="utf-8")
    )
    raw["precision"]["use_autocast"] = device.startswith("cuda")
    raw["model"]["vocab_size"] = 512
    raw["model"]["embed_dim"] = 32
    raw["model"]["hidden_size"] = 64
    raw["model"]["num_layers"] = 4
    raw["model"]["num_heads"] = 4
    raw["model"]["num_kv_heads"] = 2
    raw["model"]["intermediate_size"] = 128
    raw["model"]["max_seq_len"] = 64
    raw["model"]["engram"]["layer_indices"] = [1, 3]
    raw["model"]["engram"]["table_size"] = 64
    raw["model"]["engram"]["head_dim"] = 8
    raw["model"]["mamba_adapter"]["backend"] = "pytorch_ssm"
    raw["model"]["mamba_adapter"]["num_layers"] = 1
    raw["model"]["mamba_adapter"]["num_memory_tokens"] = 8
    raw["data"]["context_len"] = 12
    raw["data"]["target_len"] = 20
    raw["training"]["device"] = device
    raw["training"]["optimizer"] = "adamw_fused" if device.startswith("cuda") else "adamw"
    raw["training"]["torch_compile"] = False
    raw["training"]["use_liger_cross_entropy"] = False
    return raw


@pytest.mark.parametrize("ignore_idx", [-100, 0])
def test_fused_linear_ce_mathematical_parity_shift_window_and_mask(ignore_idx: int) -> None:
    """Verify 1:1 loss & gradient parity (shift, Mamba window prefix, ignore_index, BF16 autocast)."""
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    cfg = parse_train_config(_build_small_m3_cfg(device=device_str))

    torch.manual_seed(123)
    m_std = HybridBitMambaEngramModel(cfg.model).to(device)
    m_fused = HybridBitMambaEngramModel(cfg.model).to(device)
    m_fused.load_state_dict(m_std.state_dict())
    m_fused.set_liger_cross_entropy(
        True,
        custom_factory=lambda idx: _ReferenceChunkedFusedLinearCE(ignore_index=idx),
    )

    ctx = torch.randint(1, 512, (3, 12), device=device)
    tgt = torch.randint(1, 512, (3, 20), device=device)
    labels = tgt.clone()
    # Mask arbitrary positions (including first shifted target, middle tokens, and final token)
    labels[0, 1:5] = ignore_idx
    labels[1, -3:] = ignore_idx
    labels[2, ::3] = ignore_idx

    amp_enabled = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        out_std = m_std(input_ids=tgt, context_ids=ctx, labels=labels, ignore_index=ignore_idx)
        out_fused = m_fused(input_ids=tgt, context_ids=ctx, labels=labels, ignore_index=ignore_idx)

    # Fused path must NOT materialize [B, T, V] logits tensor
    assert "logits" in out_std
    assert "logits" not in out_fused
    assert torch.allclose(out_std["loss"], out_fused["loss"], atol=1e-3, rtol=1e-3)

    out_std["loss"].backward()
    out_fused["loss"].backward()

    for (n1, p1), (n2, p2) in zip(m_std.named_parameters(), m_fused.named_parameters()):
        assert n1 == n2
        assert p1.dtype == torch.float32 and p2.dtype == torch.float32
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-3, rtol=1e-3), f"Grad mismatch on {n1}"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_LIGER),
    reason="Real liger_kernel CUDA test runs when liger_kernel is installed (e.g. Colab Linux GPU)",
)
def test_real_liger_kernel_cuda_parity() -> None:
    cfg = parse_train_config(_build_small_m3_cfg(device="cuda"))
    torch.manual_seed(999)
    m_std = HybridBitMambaEngramModel(cfg.model).cuda()
    m_liger = HybridBitMambaEngramModel(cfg.model).cuda()
    m_liger.load_state_dict(m_std.state_dict())
    assert m_liger.set_liger_cross_entropy(True) is True

    ctx = torch.randint(1, 512, (4, 12), device="cuda")
    tgt = torch.randint(1, 512, (4, 20), device="cuda")
    labels = tgt.clone()
    labels[:, 1:4] = -100
    labels[0, -2:] = -100

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_std = m_std(input_ids=tgt, context_ids=ctx, labels=labels, ignore_index=-100)
        out_liger = m_liger(input_ids=tgt, context_ids=ctx, labels=labels, ignore_index=-100)

    assert "logits" not in out_liger
    assert torch.allclose(out_std["loss"], out_liger["loss"], atol=1e-3, rtol=1e-3)

    out_std["loss"].backward()
    out_liger["loss"].backward()
    assert torch.allclose(
        m_std.embed_tokens.weight.grad,
        m_liger.embed_tokens.weight.grad,
        atol=2e-3,
        rtol=2e-3,
    )


@pytest.mark.skipif(HAS_LIGER, reason="Verifies graceful fallback warning when liger_kernel is missing")
def test_liger_missing_logs_warning_and_falls_back_cleanly() -> None:
    cfg = parse_train_config(_build_small_m3_cfg(device="cpu"))
    model = HybridBitMambaEngramModel(cfg.model)
    with pytest.warns(RuntimeWarning, match="liger_kernel"):
        active = model.set_liger_cross_entropy(True)
    assert active is False
    assert model.use_liger_cross_entropy is False


def test_targeted_submodule_compile_dynamic_false_no_recompiles_and_checkpoint_safe(
    tmp_path: Path,
) -> None:
    """Verify targeted BitLinear/LowRankBitLinear compilation (dynamic=False) avoids mamba_ssm & generation recompiles."""
    cfg = parse_train_config(_build_small_m3_cfg(device="cpu"))
    torch.manual_seed(88)
    model = HybridBitMambaEngramModel(cfg.model)

    compile_calls = 0

    def _counting_backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        nonlocal compile_calls
        compile_calls += 1
        return gm.forward

    # 4 blocks * 7 linear projections = 28 quantized submodules (14 edge BitLinear + 14 inner LowRankBitLinear)
    compiled_n = model.compile_quantized_modules(dynamic=False, backend=_counting_backend)
    assert compiled_n == 28
    # Mamba adapter must NOT be compiled (avoids mamba_ssm custom CUDA kernel graph breaks)
    assert model.mamba_adapter is not None
    assert getattr(model.mamba_adapter, "_compiled_call_impl", None) is None

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ctx = torch.randint(1, 512, (2, 12))
    tgt = torch.randint(1, 512, (2, 20))

    # Step 1 compiles each submodule once for static training shape
    loss1 = model(input_ids=tgt, context_ids=ctx, labels=tgt)["loss"]
    loss1.backward()
    opt.step()
    calls_after_step1 = compile_calls
    assert calls_after_step1 > 0

    # Step 2 with identical static shapes must trigger ZERO new compilations
    opt.zero_grad(set_to_none=True)
    loss2 = model(input_ids=tgt, context_ids=ctx, labels=tgt)["loss"]
    loss2.backward()
    opt.step()
    assert compile_calls == calls_after_step1

    # End-of-run autoregressive generation (changing seq lengths) must trigger ZERO recompilations
    prompt = torch.randint(1, 512, (1, 5))
    gen_out = model.generate(prompt_ids=prompt, max_new_tokens=10, temperature=0.0)
    assert gen_out.shape == (1, 15)
    assert compile_calls == calls_after_step1

    # Checkpoint state_dict keys remain 100% clean (no '_orig_mod.') and load into uncompiled model
    mgr = CheckpointManager(tmp_path / "submod_ckpts", save_total_limit=2)
    saved_dir = mgr.save(step=2, model=model, optimizer=opt)
    payload = torch.load(saved_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert all(not k.startswith("_orig_mod.") for k in payload["model_state_dict"])

    fresh_uncompiled = HybridBitMambaEngramModel(cfg.model)
    mgr.load(model=fresh_uncompiled)
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), fresh_uncompiled.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)


def test_torch_compile_checkpoint_save_and_load_compatibility(tmp_path: Path) -> None:
    """Verify CheckpointManager saves/loads cleanly across compiled and uncompiled models."""
    cfg = parse_train_config(_build_small_m3_cfg(device="cpu"))
    torch.manual_seed(77)

    raw_base = HybridBitMambaEngramModel(cfg.model)
    # Use aot_eager backend so torch.compile works identically on Windows (no Triton) and Linux
    compiled_model = torch.compile(raw_base, backend="aot_eager", fullgraph=False, dynamic=False)
    assert unwrap_model(compiled_model) is raw_base
    assert any(k.startswith("_orig_mod.") for k in compiled_model.state_dict())

    opt = torch.optim.AdamW(raw_base.parameters(), lr=1e-3)
    ctx = torch.randint(1, 512, (2, 12))
    tgt = torch.randint(1, 512, (2, 20))
    loss = compiled_model(input_ids=tgt, context_ids=ctx, labels=tgt)["loss"]
    loss.backward()
    opt.step()

    mgr = CheckpointManager(tmp_path / "ckpts", save_total_limit=2)
    saved_dir = mgr.save(step=10, model=compiled_model, optimizer=opt)

    # 1. On-disk state_dict must NEVER contain '_orig_mod.' prefixes
    raw_payload = torch.load(saved_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert all(not k.startswith("_orig_mod.") for k in raw_payload["model_state_dict"])

    # 2. Load checkpoint saved from compiled model into a fresh UNCOMPILED model
    uncompiled_restored = HybridBitMambaEngramModel(cfg.model)
    mgr.load(model=uncompiled_restored)
    for (n1, p1), (n2, p2) in zip(raw_base.named_parameters(), uncompiled_restored.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)

    # 3. Load checkpoint into an ALREADY-COMPILED model (--resume compatibility)
    fresh_raw = HybridBitMambaEngramModel(cfg.model)
    fresh_compiled = torch.compile(fresh_raw, backend="aot_eager", fullgraph=False)
    mgr.load(model=fresh_compiled)
    for (n1, p1), (n2, p2) in zip(raw_base.named_parameters(), fresh_raw.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)

    # 4. Defensive check: legacy checkpoint with '_orig_mod.' keys still loads cleanly
    prefixed_payload = dict(raw_payload)
    prefixed_payload["model_state_dict"] = {
        f"_orig_mod.{k}": v for k, v in raw_payload["model_state_dict"].items()
    }
    legacy_dir = tmp_path / "ckpts" / "step_00000020"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    torch.save(prefixed_payload, legacy_dir / "checkpoint.pt")
    legacy_target = HybridBitMambaEngramModel(cfg.model)
    mgr.load(model=legacy_target, checkpoint_path=legacy_dir)
    for (_, p1), (_, p2) in zip(raw_base.named_parameters(), legacy_target.named_parameters()):
        assert torch.equal(p1, p2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for fused AdamW & TF32 test")
def test_adamw_fused_and_tf32_on_cuda(tmp_path: Path) -> None:
    class _Tok:
        eos_token_id = 0

        def __len__(self) -> int:
            return 128

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [(ord(ch) % 120) + 1 for ch in text]

    raw = _build_small_m3_cfg(device="cuda")
    raw["training"]["optimizer"] = "adamw_fused"
    raw["training"]["use_liger_cross_entropy"] = True
    raw["training"]["torch_compile"] = False
    raw["training"]["max_steps"] = 2
    raw["training"]["batch_size"] = 2
    raw["training"]["grad_accum_steps"] = 1
    raw["training"]["warmup_steps"] = 1
    raw["checkpoint"]["dir"] = str(tmp_path / "ckpts")
    raw["checkpoint"]["save_every_steps"] = 2
    raw["checkpoint"]["resume_from_checkpoint"] = False
    raw["logging"]["output_dir"] = str(tmp_path / "runs")
    raw["logging"]["run_name"] = "fused_cuda_test"
    raw["generation"] = None

    cfg = parse_train_config(raw)
    m_cpu = HybridBitMambaEngramModel(cfg.model)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        _build_optimizer(m_cpu, cfg)

    records = [{"text": f"Fast L4 throughput test document {i}. " * 6} for i in range(30)]
    res = train_streaming(cfg, tokenizer_override=_Tok(), records_override=records, verbose=False)
    assert res.end_step == 2
    assert torch.get_float32_matmul_precision() == "high"
    assert torch.backends.cuda.matmul.allow_tf32 is True
