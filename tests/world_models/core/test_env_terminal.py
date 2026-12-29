"""Tests of the overcooked.environment terminal observation (last_terminal_obs).

T-ENV-1  PPO_BC unaffected: PPO_BC-style rollouts (CarrollPPONet sampling, Carroll seats, self-play and a seeded
         partner; fixed seeds; 2 episodes; both observation encodings) with the pinned overcooked.environment without the terminal
         observation (reference/env_utils_c2165627.py) and the current one give bit-identical observations, actions,
         values, rewards, dones and env states.
T-EP-2   (environment part) last_terminal_obs equals a direct encoding of the final state (timestep = horizon),
         obtained independently by applying the last joint action to the pre-step state with the MDP; it is written
         only for envs whose episode ended, and the returned observation is still the reset state.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import io
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

import overcooked.environment as new_env_utils                                      # noqa: E402
from overcooked.seats import CarrollSeatSequence                           # noqa: E402
from ppo_bc.model import CarrollPPONet                                  # noqa: E402

REF_PATH = os.path.join(REPO, "tests", "world_models", "core", "reference", "env_utils_c2165627.py")
REF_BLOB = "ff5da1b50eb07e9beeab36322da307524e14265b"      # git blob hash of the pinned reference copy
LAYOUT, HORIZON, N_ENVS = "cramped_room", 400, 4


def _load_reference():
    # the pinned copy imports the encoding module under its former package name (carroll); alias it
    import overcooked
    import overcooked.encoding
    sys.modules.setdefault("carroll", overcooked)
    sys.modules.setdefault("carroll.encoding", overcooked.encoding)
    spec = importlib.util.spec_from_file_location("env_utils_c2165627", REF_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reference_copy_is_the_c2165627_blob():
    data = open(REF_PATH, "rb").read().replace(b"\r\n", b"\n")      # git blob of the LF-normalised content
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert blob == REF_BLOB


def _state_dict(s):
    return s.to_dict()


def ppo_bc_rollout(mod, obs_encoding: str, seed: int, episodes: int = 2):
    """The PPO_BC collection loop of ppo_bc/train.py (iteration body, lines 440-470) with a seeded uniform partner in
    place of BC_train (no model files) and self-play in half of the envs. Returns every recorded quantity."""
    env = mod.VectorizedOvercooked(LAYOUT, num_envs=N_ENVS, horizon=HORIZON, old_dynamics=True,
                                   obs_encoding=obs_encoding, compute_potential=False)
    C, W, H = env.channels, env.height, env.width
    torch.manual_seed(seed)
    net = CarrollPPONet(C, W, H, env.num_actions)
    seats = CarrollSeatSequence()
    rng = np.random.default_rng([seed, 99])
    sp_envs = np.arange(N_ENVS) % 2 == 1
    idx = np.arange(N_ENVS)
    rec = {k: [] for k in ("obs", "act", "val", "other", "sparse", "shaped", "dones", "states")}
    obs = env.reset()
    for _ in range(episodes):
        seat = np.full(N_ENVS, seats.next(), dtype=np.int64)
        for t in range(HORIZON):
            o_l = np.ascontiguousarray(obs[idx, seat])
            with torch.no_grad():
                a, v, _ = net.step(torch.from_numpy(o_l))
                a_sp, _, _ = net.step(torch.from_numpy(np.ascontiguousarray(obs[idx, 1 - seat])))
            other = rng.integers(0, 6, size=N_ENVS)
            other[sp_envs] = a_sp.numpy()[sp_envs]
            joint = np.empty((N_ENVS, 2), np.int64)
            joint[idx, seat] = a.numpy()
            joint[idx, 1 - seat] = other
            obs, sparse, shaped, _, dones = env.step(joint)
            rec["obs"].append(o_l); rec["act"].append(a.numpy()); rec["val"].append(v.numpy())
            rec["other"].append(other); rec["sparse"].append(sparse); rec["shaped"].append(shaped)
            rec["dones"].append(dones)
            if t % 50 == 0 or dones.any():
                rec["states"].append([_state_dict(s) for s in env.states()])
        assert dones.all()
    rec["final_obs"] = obs
    return rec


@pytest.mark.parametrize("obs_encoding", ["modern26", "carroll2019"])
def test_t_env_1_ppo_bc_rollouts_bit_identical(obs_encoding):
    ref = _load_reference()
    a = ppo_bc_rollout(ref, obs_encoding, seed=7)
    b = ppo_bc_rollout(new_env_utils, obs_encoding, seed=7)
    for k in ("obs", "act", "val", "other", "sparse", "shaped", "dones"):
        x, y = np.stack(a[k]), np.stack(b[k])
        assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y), k
    assert np.array_equal(a["final_obs"], b["final_obs"])
    assert a["states"] == b["states"]
    # the rollouts are not degenerate: both episodes ran, rewards and different actions occurred
    assert np.stack(a["dones"]).sum() == 2 * N_ENVS
    assert len(np.unique(np.stack(a["act"]))) == 6
    assert np.stack(a["shaped"]).sum() > 0 or np.stack(a["sparse"]).sum() > 0


from tests.world_models.core.testing import encode_state as _encode_state                # noqa: E402


@pytest.mark.parametrize("obs_encoding", ["modern26", "carroll2019"])
def test_t_ep_2_terminal_obs_is_the_final_state(obs_encoding):
    horizon = 37                                    # short episodes; envs end together, as in training
    env = new_env_utils.VectorizedOvercooked(LAYOUT, num_envs=3, horizon=horizon, old_dynamics=True,
                                             obs_encoding=obs_encoding, compute_potential=False)
    rng = np.random.default_rng(5)
    env.reset()
    checked = 0
    for t in range(3 * horizon):
        before = [copy.deepcopy(s) for s in env.states()]
        term_before = env.last_terminal_obs.copy()
        joint = rng.integers(0, 6, size=(3, 2))
        obs, _, _, _, dones = env.step(joint)
        assert np.array_equal(env.last_dones, dones)
        for i in range(3):
            if not dones[i]:
                assert np.array_equal(env.last_terminal_obs[i], term_before[i])      # untouched
                continue
            from overcooked_ai_py.mdp.actions import Action
            with contextlib.redirect_stdout(io.StringIO()):
                final, _ = env.mdp.get_state_transition(
                    before[i], (Action.ALL_ACTIONS[joint[i, 0]], Action.ALL_ACTIONS[joint[i, 1]]))
            assert final.timestep == horizon
            assert env.last_terminal_states[i] == final
            assert np.array_equal(env.last_terminal_obs[i], _encode_state(env, final))
            # the returned observation is the next episode's start
            assert env.states()[i].timestep == 0
            assert np.array_equal(obs[i], _encode_state(env, env.states()[i]))
            assert not np.array_equal(obs[i], env.last_terminal_obs[i])
            checked += 1
    assert checked == 3 * 3
