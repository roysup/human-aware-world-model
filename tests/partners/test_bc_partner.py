"""Training partner memory: per-environment histories (used everywhere) and the partner's resumable state."""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from partners.loading import CarrollBCPartner, make_partner, selected_bc_train_path   # noqa: E402

CPU = torch.device("cpu")
BC = selected_bc_train_path()


def _env(n):
    from overcooked.environment import VectorizedOvercooked
    return VectorizedOvercooked("cramped_room", num_envs=n, horizon=400, old_dynamics=True)


def test_training_partner_has_independent_per_env_memory():
    """Training partners (all three algorithms) keep one history per (env, seat) and reset it at
    episode boundaries: the intentional correction to Carroll's shared training memory."""
    with pytest.raises(TypeError):
        make_partner("carroll_bc", BC, layout="cramped_room", num_envs=2, seed=0, device=CPU,
                     purpose="train", memory="shared")
    p = make_partner("carroll_bc", BC, layout="cramped_room", num_envs=3, seed=0, device=CPU, purpose="train")
    assert type(p) is CarrollBCPartner and p.describe()["memory"] == "per_env"
    assert len(p.agents) == 3 and all(len(r) == 2 for r in p.agents)
    assert len({id(a) for r in p.agents for a in r}) == 6 and len({id(a.rng) for r in p.agents for a in r}) == 6
    env = _env(3)
    for _ in range(6):
        p.act(None, env.states(), np.ones(3, dtype=np.int64))
    assert all(None not in p.agents[i][1].history for i in range(3))
    p.reset(np.array([True, False, True]))
    assert all(h is None for h in p.agents[0][1].history) and None not in p.agents[1][1].history


def test_partner_state_dict_resume():
    """Saving after k steps and restoring into a fresh partner continues with identical actions."""
    N = 4
    mk = lambda: make_partner("carroll_bc", BC, layout="cramped_room", num_envs=N, seed=9, device=CPU,
                              purpose="train")
    env = _env(N)
    rng = np.random.default_rng(1)
    a = mk()
    seats = np.array([1, 0, 1, 0])
    hist = []
    for t in range(60):
        st = env.states()
        pa = a.act(None, st, seats)
        joint = np.stack([rng.integers(0, 6, N), rng.integers(0, 6, N)], 1)
        joint[np.arange(N), seats] = pa
        env.step(joint)
        hist.append(pa)
        if t == 29:                                   # snapshot after step 29
            saved = copy.deepcopy(a.state_dict())
            env_saved = [e.state.deepcopy() for e in env.envs]
    b = mk()
    b.load_state_dict(saved)
    env2 = _env(N)
    for e, s in zip(env2.envs, env_saved):
        e.state = s
    rng2 = np.random.default_rng(1)
    for t in range(60):
        joint = np.stack([rng2.integers(0, 6, N), rng2.integers(0, 6, N)], 1)
        if t < 30:
            continue
        st = env2.states()
        pb = b.act(None, st, seats)
        assert np.array_equal(pb, hist[t]), t
        joint[np.arange(N), seats] = pb
        env2.step(joint)
