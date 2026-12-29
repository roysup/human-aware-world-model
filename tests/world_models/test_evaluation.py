"""Tests for world_models.core.evaluation.

Anything that is not a DV3 checkpoint or world model (e.g. an actor record of the earlier generic world model) is
refused explicitly, the CLI refuses the removed --ai-type values, and the stay baseline. evaluate() itself, the DV3
dispatch and the DV3 adapter are tested in tests/world_models/core/test_resume_v3.py and tests/world_models/core/test_precision_v3.py.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from world_models.core import evaluation as E  # noqa: E402

CPU = torch.device("cpu")


def test_non_dv3_checkpoints_and_world_models_are_refused():
    old_ckpt = {"arch_version": "2026-10-25.2", "variant": "wm", "wm_path": "x.pt"}      # an actor record of the earlier generic world model
    with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
        E.load_wm(old_ckpt, CPU, "x.pt")
    with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
        E.load_actor("x.pt", torch.nn.Linear(1, 1), CPU)
    with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
        E.RSSMACActor(torch.nn.Linear(1, 1), None, num_envs=1, device=CPU)
    for gone in ("RSSMState", "BCActor", "PPOActor", "load_bc_partner", "load_ppo_actor", "check_arch_version"):
        assert not hasattr(E, gone), gone


@pytest.mark.parametrize("ai_type", ["bc", "ppo"])
def test_cli_refuses_the_removed_ai_types(ai_type, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog", "--ai-type", ai_type, "--partner-type", "carroll_bc",
                                      "--partner-model", "unused.npz", "--layout", "cramped_room"])
    with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
        E.main()


def test_stay_actor_always_plays_stay():
    a = E.ConstantActor(device=CPU)
    out = a.act(torch.zeros(3, 26, 5, 4))
    assert out.tolist() == [4, 4, 4] and out.dtype == torch.int64
