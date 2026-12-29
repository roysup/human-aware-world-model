"""Tests for the training-reward definition:

    training reward = sparse team reward + BOTH agents' shaped rewards (no annealing)
                      (--reward-field reward --reward-shaping team)
    evaluation      = sparse team reward

Covered: the reward-shaping modes of the DV3 collector and trainer (team is the default; an unknown mode is
refused) and the evaluation's sparse team reward. The DV3 collector's stored shaped rewards (team: both agents'
subgoal rewards) are checked in tests/world_models/core/test_collector_v3.py.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)


CPU = torch.device("cpu")
BC = __import__("partners.loading", fromlist=["x"]).selected_bc_train_path("cramped_room")   # the pinned BC_train


def test_reward_shaping_rejects_unknown_mode():
    from world_models.core.collector import CollectorV3
    with pytest.raises(ValueError):
        CollectorV3("cramped_room", None, None, 1, 400, reward_shaping="annealed")


def test_dv3_trainer_default_is_team():
    from world_models.core import training as T
    from world_models.core.train_common import REWARD_SHAPING_MODES
    a = T.build_parser().parse_args(["--layout", "cramped_room", "--partner-type", "carroll_bc", "--partner-model", BC,
                                     "--out-dir", "x", "--total-env-steps", "40", "--train-ratio", "16",
                                     "--replay-capacity", "400"])
    assert a.reward_shaping == "team" and REWARD_SHAPING_MODES == ("team", "ego")


def test_evaluation_reports_sparse_team_reward(monkeypatch):
    """evaluate() (monitoring and final evaluation) reports the sparse team reward from the
    environment; shaped rewards of either agent never enter it, and final_eval pools the
    sparse returns."""
    import overcooked.environment
    from world_models.core.evaluation import ConstantActor, evaluate
    from partners.loading import make_partner
    from world_models.core.final_evaluation import aggregate
    real = overcooked.environment.VectorizedOvercooked.step

    def injected(self, actions):
        nxt, sp, sh, pot, dn = real(self, actions)
        sp = np.full_like(sp, 2.0)                           # 2 per step per env
        sh = np.full_like(sh, 100.0)                         # large shaped rewards for both agents
        return nxt, sp, sh, pot, dn
    monkeypatch.setattr(overcooked.environment.VectorizedOvercooked, "step", injected)
    partner = make_partner("carroll_bc", BC, layout="cramped_room", num_envs=2, seed=0, device=CPU,
                           purpose="monitor")
    res = {}
    for seat in (0, 1):
        r = evaluate(ConstantActor(2), partner, "cramped_room", num_episodes=2, horizon=10, num_envs=2,
                     seed=0, ego_seat=seat)
        assert r["sparse_returns"] == [20.0, 20.0]           # 10 steps x 2, nothing from shaping
        assert r["by_signal"]["sparse"]["mean"] == 20.0
        res[f"bc_train|P{seat}"] = res[f"h_proxy|P{seat}"] = r
    pooled, _, _ = aggregate(res)
    assert pooled["bc_train"]["mean"] == 20.0 and pooled["h_proxy"]["mean"] == 20.0
