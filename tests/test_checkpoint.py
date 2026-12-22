"""Tests for CheckpointManager save_total_limit <= 2 enforcement and resume round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.training.checkpoint import CheckpointManager


def test_checkpoint_manager_rejects_limit_above_two(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="HARD RULE VIOLATION"):
        CheckpointManager(tmp_path / "ckpts", save_total_limit=3)


def test_checkpoint_manager_enforces_limit_two_and_resumes(tmp_path: Path) -> None:
    mgr = CheckpointManager(tmp_path / "ckpts", save_total_limit=2)
    model = torch.nn.Linear(8, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    for step in (10, 20, 30, 40, 50):
        with torch.no_grad():
            model.weight.fill_(float(step))
        mgr.save(step=step, model=model, optimizer=opt, extra_state={"loss": 1.0 / step})
        ckpts = mgr.list_checkpoints()
        assert len(ckpts) <= 2

    final_steps = [s for s, _ in mgr.list_checkpoints()]
    assert final_steps == [40, 50]

    restored_model = torch.nn.Linear(8, 4)
    restored_opt = torch.optim.AdamW(restored_model.parameters(), lr=1e-2)
    payload = mgr.load(restored_model, restored_opt)
    assert payload["step"] == 50
    assert torch.equal(restored_model.weight, model.weight)
