"""Milestone 1 Smoke-Test Pipeline.

Verifies on a fixed mini-batch (overfit sanity check):
1. Master weights remain in configured precision (FP32) while forward/backward uses BF16 autocast.
2. Complete forward/backward/optimizer steps finish with zero NaN/Inf in loss or gradients.
3. All three core components (BitLinear, EngramTable, MambaContextAdapter) receive non-zero
   gradients AND non-zero parameter updates.
4. Loss drops measurably over the fixed mini-batch (proving real learning progress).
5. Steady-state VRAM shows no memory leak and stays well within GPU memory.
6. Checkpoint rotation strictly enforces save_total_limit <= 2 and resumes cleanly.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.config import ExperimentConfig
from src.model.dummy_model import DummyQwenHybridModel
from src.training.checkpoint import CheckpointManager


@dataclass
class SmokeTestReport:
    device: str
    param_counts: dict[str, int]
    initial_loss: float
    final_loss: float
    loss_drop: float
    losses: list[float]
    module_grad_norms: dict[str, float]
    module_param_deltas: dict[str, float]
    peak_vram_mb: float
    steady_vram_drift_mb: float
    max_checkpoints_on_disk: int
    resume_verified: bool


def _build_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    opt_name = cfg.training.optimizer
    if opt_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
        )
    if opt_name == "adamw_fused":
        first_param = next(model.parameters(), None)
        if first_param is None or not first_param.is_cuda:
            raise RuntimeError(
                "Config requested training.optimizer='adamw_fused', which requires CUDA tensors. "
                "Refusing silent fallback per project rules."
            )
        return torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
            fused=True,
        )
    if opt_name == "adamw8bit":
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Config requested training.optimizer='adamw8bit', but 'bitsandbytes' is not "
                "installed in this environment. Refusing silent fallback per project rules."
            ) from exc
        return bnb.optim.AdamW8bit(
            model.parameters(),
            lr=cfg.training.learning_rate,
            betas=cfg.training.betas,
            weight_decay=cfg.training.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer '{opt_name}'.")


def _resolve_device(requested_device: str) -> torch.device:
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Config requested training.device='{requested_device}', but CUDA is not available. "
            "Refusing silent fallback to CPU per project rules."
        )
    return torch.device(requested_device)


def _classify_param(name: str) -> str:
    if "engram" in name:
        return "engram"
    if "mamba_adapter" in name:
        return "mamba_adapter"
    if any(
        k in name
        for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    ):
        return "bitlinear"
    return "backbone_other"


def _check_gradients_and_record(model: nn.Module) -> dict[str, float]:
    """Fail loudly with layer diagnostics on any NaN/Inf gradient; return per-module L2 grad norms."""
    sq_norms: dict[str, float] = {
        "bitlinear": 0.0,
        "engram": 0.0,
        "mamba_adapter": 0.0,
        "backbone_other": 0.0,
    }
    bad_layers: list[str] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            continue
        grad = param.grad
        if not torch.isfinite(grad).all():
            bad_layers.append(name)
            continue
        bucket = _classify_param(name)
        sq_norms[bucket] += float(grad.detach().float().pow(2).sum().item())

    if bad_layers:
        raise RuntimeError(
            f"Non-finite (NaN/Inf) gradients detected in layers: {bad_layers[:10]} "
            f"(total affected: {len(bad_layers)}). Aborting without changing config."
        )
    return {k: v**0.5 for k, v in sq_norms.items()}


def _make_fixed_overfit_batch(
    cfg: ExperimentConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a deterministic fixed mini-batch where context informs target tokens."""
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    bsz = cfg.training.batch_size
    ctx_len = cfg.training.context_len
    tgt_len = cfg.training.target_len
    vocab = cfg.model.vocab_size

    # Use a structured subset of tokens so a small model can measurably memorize patterns in ~30 steps
    context_ids = torch.randint(1, min(vocab, 256), (bsz, ctx_len), generator=gen, dtype=torch.long)
    # Build target sequence partially correlated with context + repeating n-gram motifs (exercises Mamba + Engram)
    motif = context_ids[:, : min(ctx_len, tgt_len)]
    if tgt_len <= ctx_len:
        target_ids = ((motif + 7) % (vocab - 1)) + 1
    else:
        pad_part = torch.randint(
            1, min(vocab, 256), (bsz, tgt_len - ctx_len), generator=gen, dtype=torch.long
        )
        target_ids = torch.cat([((motif + 7) % (vocab - 1)) + 1, pad_part], dim=1)

    return context_ids.to(device), target_ids.to(device)


def run_smoke_test(cfg: ExperimentConfig) -> SmokeTestReport:
    """Execute full Milestone 1 verification and return structured metrics."""
    torch.manual_seed(cfg.seed)
    device = _resolve_device(cfg.training.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = DummyQwenHybridModel(cfg.model).to(device=device, dtype=cfg.precision.torch_master_dtype())

    # Verify master weight precision invariant
    expected_master = cfg.precision.torch_master_dtype()
    for name, param in model.named_parameters():
        if param.dtype != expected_master:
            raise AssertionError(
                f"Master weight precision violation: '{name}' has dtype {param.dtype}, "
                f"expected {expected_master}."
            )

    optimizer = _build_optimizer(model, cfg)
    ckpt_mgr = CheckpointManager(
        checkpoint_dir=cfg.checkpoint.dir,
        save_total_limit=cfg.checkpoint.save_total_limit,
    )
    # Start clean unless resume is explicitly requested
    if not cfg.checkpoint.resume_from_checkpoint:
        ckpt_mgr.cleanup_all()

    # Snapshot initial parameters to verify real updates across every module
    initial_params: dict[str, torch.Tensor] = {
        name: param.detach().float().clone() for name, param in model.named_parameters()
    }

    context_ids, target_ids = _make_fixed_overfit_batch(cfg, device)

    use_amp = cfg.precision.use_autocast
    autocast_dtype = cfg.precision.torch_autocast_dtype()

    losses: list[float] = []
    vram_after_step_mb: list[float] = []
    max_ckpts_seen = 0
    last_grad_norms: dict[str, float] = {}

    model.train()
    try:
        for step in range(1, cfg.training.num_steps + 1):
            optimizer.zero_grad(set_to_none=True)

            amp_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=autocast_dtype)
                if use_amp
                else nullcontext()
            )
            with amp_ctx:
                out = model(
                    input_ids=target_ids,
                    context_ids=context_ids if cfg.model.mamba_adapter.enabled else None,
                    labels=target_ids,
                )
                loss = out["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at step {step}. "
                    "Aborting without modifying config."
                )

            loss.backward()
            last_grad_norms = _check_gradients_and_record(model)

            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
            optimizer.step()

            # Verify master weights stayed in configured precision after optimizer step
            for name, param in model.named_parameters():
                if param.dtype != expected_master:
                    raise AssertionError(
                        f"Post-step master weight dtype drift on '{name}': {param.dtype} != {expected_master}"
                    )

            losses.append(float(loss.detach().item()))

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                vram_after_step_mb.append(torch.cuda.memory_allocated(device) / (1024.0**2))

            if cfg.checkpoint.save_every_steps > 0 and step % cfg.checkpoint.save_every_steps == 0:
                ckpt_mgr.save(
                    step=step,
                    model=model,
                    optimizer=optimizer,
                    extra_state={"loss": losses[-1]},
                )
                on_disk = len(ckpt_mgr.list_checkpoints())
                max_ckpts_seen = max(max_ckpts_seen, on_disk)
                if on_disk > cfg.checkpoint.save_total_limit:
                    raise AssertionError(
                        f"Checkpoint limit violated: {on_disk} > {cfg.checkpoint.save_total_limit}"
                    )

        # Compute parameter update deltas by component
        delta_sq: dict[str, float] = {
            "bitlinear": 0.0,
            "engram": 0.0,
            "mamba_adapter": 0.0,
            "backbone_other": 0.0,
        }
        for name, param in model.named_parameters():
            diff = (param.detach().float() - initial_params[name]).pow(2).sum().item()
            delta_sq[_classify_param(name)] += float(diff)
        module_param_deltas = {k: v**0.5 for k, v in delta_sq.items()}

        # Verify all enabled core modules received non-zero gradients and real parameter updates
        required_modules = []
        if cfg.model.bitlinear.enabled:
            required_modules.append("bitlinear")
        if cfg.model.engram.enabled:
            required_modules.append("engram")
        if cfg.model.mamba_adapter.enabled:
            required_modules.append("mamba_adapter")

        for mod in required_modules:
            if last_grad_norms.get(mod, 0.0) <= 0.0:
                raise AssertionError(f"Module '{mod}' received zero gradient norm!")
            if module_param_deltas.get(mod, 0.0) <= 0.0:
                raise AssertionError(f"Module '{mod}' master weights did not update!")

        # Overfit sanity check: loss must drop measurably
        initial_loss = losses[0]
        final_loss = losses[-1]
        loss_drop = initial_loss - final_loss
        if loss_drop < cfg.training.overfit_min_loss_drop:
            raise AssertionError(
                f"Overfit sanity check failed: loss dropped by {loss_drop:.4f} "
                f"(initial={initial_loss:.4f} -> final={final_loss:.4f}), "
                f"required >= {cfg.training.overfit_min_loss_drop:.4f}."
            )

        # VRAM leak check (compare step 2 steady state vs final step)
        peak_vram_mb = 0.0
        steady_drift_mb = 0.0
        if device.type == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
            if len(vram_after_step_mb) >= 3:
                steady_drift_mb = vram_after_step_mb[-1] - vram_after_step_mb[1]
                if steady_drift_mb > cfg.training.vram_leak_tolerance_mb:
                    raise AssertionError(
                        f"Potential VRAM leak detected: steady-state allocated VRAM grew by "
                        f"{steady_drift_mb:.2f} MiB (tolerance: {cfg.training.vram_leak_tolerance_mb} MiB)."
                    )

        # Verify checkpoint resume round-trip if at least one checkpoint was written
        resume_verified = False
        if ckpt_mgr.latest_checkpoint() is not None:
            model_restored = DummyQwenHybridModel(cfg.model).to(
                device=device, dtype=cfg.precision.torch_master_dtype()
            )
            opt_restored = _build_optimizer(model_restored, cfg)
            payload = ckpt_mgr.load(model_restored, opt_restored, map_location=device)
            assert payload["step"] == cfg.training.num_steps - (
                cfg.training.num_steps % cfg.checkpoint.save_every_steps
            )
            # Compare restored weights if last step was saved
            if cfg.training.num_steps % cfg.checkpoint.save_every_steps == 0:
                for (n1, p1), (n2, p2) in zip(
                    model.named_parameters(), model_restored.named_parameters()
                ):
                    assert n1 == n2
                    assert torch.equal(p1, p2), f"Restored weight mismatch on '{n1}'"
            resume_verified = True

        return SmokeTestReport(
            device=str(device),
            param_counts=model.parameter_breakdown(),
            initial_loss=initial_loss,
            final_loss=final_loss,
            loss_drop=loss_drop,
            losses=losses,
            module_grad_norms=last_grad_norms,
            module_param_deltas=module_param_deltas,
            peak_vram_mb=peak_vram_mb,
            steady_vram_drift_mb=steady_drift_mb,
            max_checkpoints_on_disk=max_ckpts_seen,
            resume_verified=resume_verified,
        )
    finally:
        if cfg.checkpoint.cleanup_after_smoke_test:
            ckpt_mgr.cleanup_all()
