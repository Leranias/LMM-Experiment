"""Disk-safe Checkpoint Manager with enforced save_total_limit <= 2.

Hard rules enforced here:
- save_total_limit is strictly capped at 2 (anti-data-bloat).
- Atomic checkpoint creation via temporary directory + rename.
- Immediate pruning of older checkpoints after every save.
- Seamless resume_from_checkpoint support for Colab 24h session recovery.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import torch

from src.config import MAX_SAVE_TOTAL_LIMIT

_CKPT_PATTERN = re.compile(r"^step_(\d+)$")
_COMPILED_PREFIX = "_orig_mod."


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying uncompiled base nn.Module if wrapped by torch.compile."""
    raw = model
    while hasattr(raw, "_orig_mod"):
        raw = getattr(raw, "_orig_mod")
    return raw


def _strip_compiled_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip leading '_orig_mod.' from keys if a checkpoint was ever saved from a compiled wrapper."""
    if state_dict and all(k.startswith(_COMPILED_PREFIX) for k in state_dict):
        return {k[len(_COMPILED_PREFIX) :]: v for k, v in state_dict.items()}
    return state_dict


class CheckpointManager:
    """Manages rotating training checkpoints with a hard disk limit."""

    def __init__(self, checkpoint_dir: str | Path, save_total_limit: int = 2) -> None:
        if save_total_limit < 1 or save_total_limit > MAX_SAVE_TOTAL_LIMIT:
            raise ValueError(
                f"HARD RULE VIOLATION: save_total_limit={save_total_limit}. "
                f"Must be between 1 and {MAX_SAVE_TOTAL_LIMIT}."
            )
        self.checkpoint_dir = Path(checkpoint_dir)
        self.save_total_limit = save_total_limit

    def list_checkpoints(self) -> list[tuple[int, Path]]:
        """Return existing checkpoints sorted by ascending step number."""
        if not self.checkpoint_dir.exists():
            return []
        found: list[tuple[int, Path]] = []
        for entry in self.checkpoint_dir.iterdir():
            if entry.is_dir():
                match = _CKPT_PATTERN.match(entry.name)
                if match:
                    found.append((int(match.group(1)), entry))
        found.sort(key=lambda item: item[0])
        return found

    def latest_checkpoint(self) -> Path | None:
        """Return path to the newest checkpoint directory, or None if none exist."""
        ckpts = self.list_checkpoints()
        return ckpts[-1][1] if ckpts else None

    def prune_old_checkpoints(self) -> list[Path]:
        """Delete oldest checkpoints until at most save_total_limit remain."""
        ckpts = self.list_checkpoints()
        removed: list[Path] = []
        while len(ckpts) > self.save_total_limit:
            _, oldest_path = ckpts.pop(0)
            shutil.rmtree(oldest_path)
            removed.append(oldest_path)
        return removed

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        extra_state: dict[str, Any] | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        aux_modules: dict[str, torch.nn.Module] | None = None,
    ) -> Path:
        """Atomically save a checkpoint and prune old checkpoints to save_total_limit."""
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        target_dir = self.checkpoint_dir / f"step_{step:08d}"
        tmp_dir = self.checkpoint_dir / f".tmp_step_{step:08d}"

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        raw_model = unwrap_model(model)
        payload: dict[str, Any] = {
            "step": step,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "extra_state": extra_state or {},
            "rng_state": {
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
            },
        }
        if scheduler is not None:
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if aux_modules:
            payload["aux_modules_state_dict"] = {
                name: unwrap_model(mod).state_dict() for name, mod in aux_modules.items()
            }

        torch.save(payload, tmp_dir / "checkpoint.pt")

        if target_dir.exists():
            shutil.rmtree(target_dir)
        tmp_dir.rename(target_dir)

        self.prune_old_checkpoints()
        remaining = self.list_checkpoints()
        assert len(remaining) <= self.save_total_limit, (
            f"Checkpoint count ({len(remaining)}) exceeded save_total_limit ({self.save_total_limit})"
        )
        return target_dir

    def load(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        checkpoint_path: str | Path | None = None,
        map_location: str | torch.device = "cpu",
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        aux_modules: dict[str, torch.nn.Module] | None = None,
        allow_optimizer_switch: bool = False,
        allow_new_aux_modules: bool = False,
    ) -> dict[str, Any]:
        """Load the specified or latest checkpoint into model (and optional optimizer/scheduler)."""
        ckpt_dir = Path(checkpoint_path) if checkpoint_path is not None else self.latest_checkpoint()
        if ckpt_dir is None or not ckpt_dir.exists():
            raise FileNotFoundError(f"No checkpoint found to load in {self.checkpoint_dir}")

        ckpt_file = ckpt_dir / "checkpoint.pt"
        payload = torch.load(ckpt_file, map_location=map_location, weights_only=False)
        raw_model = unwrap_model(model)
        model_sd = _strip_compiled_prefix(payload["model_state_dict"])
        if allow_new_aux_modules:
            incompat = raw_model.load_state_dict(model_sd, strict=False)
            if incompat.unexpected_keys:
                raise RuntimeError(
                    f"Unexpected keys in checkpoint model_state_dict: {incompat.unexpected_keys[:10]}"
                )
            disallowed_missing = [
                k for k in incompat.missing_keys if not k.endswith(".value_res_gate")
            ]
            if disallowed_missing:
                raise RuntimeError(
                    "Checkpoint missing non-auxiliary model keys even with "
                    f"allow_new_aux_modules=true: {disallowed_missing[:10]}"
                )
        else:
            raw_model.load_state_dict(model_sd)

        if aux_modules:
            saved_aux = payload.get("aux_modules_state_dict", {})
            if not isinstance(saved_aux, dict):
                saved_aux = {}
            for name, mod in aux_modules.items():
                if name in saved_aux:
                    unwrap_model(mod).load_state_dict(saved_aux[name])
                elif not allow_new_aux_modules:
                    raise RuntimeError(
                        f"Checkpoint missing training auxiliary module '{name}'. "
                        "Set checkpoint.allow_new_aux_modules=true to initialize newly enabled "
                        "training-only modules fresh on resume."
                    )

        optimizer_switched = False
        if optimizer is not None and "optimizer_state_dict" in payload:
            opt_sd = payload["optimizer_state_dict"]
            saved_groups = opt_sd.get("param_groups", []) if isinstance(opt_sd, dict) else []
            cur_groups = optimizer.param_groups
            saved_cls = opt_sd.get("optimizer_class") if isinstance(opt_sd, dict) else None
            cur_cls = type(optimizer).__name__
            shape_mismatch = len(saved_groups) != len(cur_groups) or any(
                "params" in sg and len(sg["params"]) != len(cg.get("params", []))
                for sg, cg in zip(saved_groups, cur_groups)
            )
            cls_mismatch = (
                (saved_cls is not None and saved_cls != cur_cls)
                or (cur_cls == "NorMuonInt8SR" and "adamw_state_dict" not in opt_sd)
            )
            if shape_mismatch or cls_mismatch:
                if not allow_optimizer_switch:
                    raise RuntimeError(
                        f"Optimizer state mismatch on resume (target={cur_cls}, "
                        f"saved_groups={len(saved_groups)} vs current_groups={len(cur_groups)}). "
                        "Set checkpoint.allow_optimizer_switch=true to intentionally switch "
                        "optimizers mid-run with fresh momentum states."
                    )
                optimizer_switched = True
            else:
                try:
                    optimizer.load_state_dict(opt_sd)
                except (ValueError, KeyError) as exc:
                    if not allow_optimizer_switch:
                        raise
                    optimizer_switched = True
                    payload["_optimizer_switch_reason"] = str(exc)

        payload["_optimizer_switched"] = optimizer_switched

        if scheduler is not None:
            if optimizer_switched:
                # Synchronize LR schedule across all new param_groups cleanly to exact saved step
                resume_step = int(payload["step"])
                scheduler.last_epoch = resume_step
                if hasattr(scheduler, "_step_count"):
                    scheduler._step_count = resume_step + 1
                if hasattr(scheduler, "lr_lambdas") and hasattr(scheduler, "base_lrs"):
                    new_lrs = [
                        float(base_lr) * float(lmbda(resume_step))
                        for base_lr, lmbda in zip(scheduler.base_lrs, scheduler.lr_lambdas)
                    ]
                else:
                    new_lrs = [float(g["lr"]) for g in scheduler.optimizer.param_groups]
                for group, lr_val in zip(scheduler.optimizer.param_groups, new_lrs):
                    group["lr"] = float(lr_val)
                if hasattr(scheduler, "_last_lr"):
                    scheduler._last_lr = [float(lr_val) for lr_val in new_lrs]
            elif "scheduler_state_dict" in payload:
                scheduler.load_state_dict(payload["scheduler_state_dict"])
        rng_state = payload.get("rng_state")
        if isinstance(rng_state, dict):
            cpu_rng = rng_state.get("torch_cpu")
            if isinstance(cpu_rng, torch.Tensor):
                torch.set_rng_state(cpu_rng.detach().to(device="cpu", dtype=torch.uint8))
            cuda_rng = rng_state.get("torch_cuda")
            if (
                torch.cuda.is_available()
                and isinstance(cuda_rng, list)
                and len(cuda_rng) == torch.cuda.device_count()
            ):
                torch.cuda.set_rng_state_all(
                    [t.detach().to(device="cpu", dtype=torch.uint8) for t in cuda_rng]
                )
        return payload

    def cleanup_all(self) -> None:
        """Remove the entire checkpoint directory (used for smoke-test cleanup)."""
        if self.checkpoint_dir.exists():
            shutil.rmtree(self.checkpoint_dir)
