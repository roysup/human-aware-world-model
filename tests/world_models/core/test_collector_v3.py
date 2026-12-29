"""Tests of CollectorV3.

Every stored step is compared with an independent ground truth: the env's states before each step, the joint actions
and the returned rewards are logged (testing.log_env_steps), and transitions are recomputed with the MDP.

T-RW-1  reward alignment (collector): the reward of the action at t is stored at step t + 1; the is_first reward is 0;
        the terminal reward is stored at the terminal step; per-episode sums equal the environment's returns
        (game_stats), for reward_shaping "team" and "ego".
T-RP-4  action convention: the action stored at step t was chosen after observing obs_t (it is the policy's function of
        obs_t) and executing the stored joint action from the stored state gives obs_{t+1}. A policy that acts on
        obs_{t-1} (negative control) is detected.
T-EP-2  (collector part) 401 stored steps per 400-step episode: obs_0 .. obs_400; is_first only at 0; is_last, the
        terminal observation (direct encoding of the final state) and act_valid = False only at 400.
Also: the latent entry stored with step t is the policy's entry after observing obs_t (incl. the terminal step); seats
are constant within an episode; the copied constants equal the originals; the partner firewall; boundary-only state.
Also: seeded seat draws, the fixed seat mode, and, with the pinned BC_train, seats and partner resets at episode
boundaries; a self-play partner is refused.
"""
from __future__ import annotations

import ast
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from world_models.core import collector as C  # noqa: E402
from world_models.core.collector import CollectorV3, make_replay_for                      # noqa: E402
from tests.world_models.core.testing import (ScriptedCookPartner, ScriptedPolicy, encode_state,  # noqa: E402
                              log_env_steps, transition)

LAYOUT, H = "cramped_room", 400


def collect(n_envs=3, episodes=2, reward_shaping="team", obs_encoding="modern26", lag=0, seat_seed=3, extra=1):
    pol = ScriptedPolicy(n_envs, lag=lag)
    par = ScriptedCookPartner(LAYOUT, n_envs, seed=11)
    col = CollectorV3(LAYOUT, par, pol, n_envs, H, seat_seed=seat_seed, reward_shaping=reward_shaping,
                      obs_encoding=obs_encoding, initial_ep_id=100)
    log = log_env_steps(col.env)
    rp = make_replay_for(col, capacity=n_envs * 4000, deter=pol.deter, stoch=pol.stoch)
    eps = []
    for _ in range(episodes * H + extra):
        eps += col.step(rp)["episodes"]
    return col, rp, log, pol, eps


def stream(rp, i):
    n = int(rp.added[i])
    assert n <= rp.cap
    return {k: v[i, :n] for k, v in rp.data.items()}


@pytest.fixture(scope="module")
def team_run():
    return collect()


def test_copied_constants_equal_the_originals():
    # the originals are the constants defined in world_models/core/train_common.py
    src = open(os.path.join(REPO, "world_models", "core", "train_common.py"), encoding="utf-8").read()
    consts = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("REWARD_SHAPING_MODES", "EPISODE_EVENTS"):
                consts[node.targets[0].id] = ast.literal_eval(node.value)
    assert consts == {"REWARD_SHAPING_MODES": C.REWARD_SHAPING_MODES, "EPISODE_EVENTS": C.EPISODE_EVENTS}


def test_t_ep_2_401_steps_per_episode_and_terminal_obs(team_run):
    col, rp, log, pol, eps = team_run
    assert len(eps) == 2 * col.num_envs
    for i in range(col.num_envs):
        s = stream(rp, i)
        assert len(s["ep_id"]) == 2 * (H + 1) + 1                 # two complete episodes + the next is_first
        for ep in np.unique(s["ep_id"])[:2]:
            m = s["ep_id"] == ep
            assert m.sum() == H + 1
            assert np.array_equal(s["ep_step"][m], np.arange(H + 1))
            assert np.array_equal(np.flatnonzero(s["is_first"][m]), [0])
            assert np.array_equal(np.flatnonzero(s["is_last"][m]), [H])
            assert np.array_equal(np.flatnonzero(~s["act_valid"][m]), [H])
            assert not s["is_terminal"][m].any()
            assert len(set(s["ego_seat"][m].tolist())) == 1 and s["ego_seat"][m][0] == col.episode_seat[int(ep)]
        assert s["is_first"][-1] and s["ep_step"][-1] == 0
    # the terminal observation is the direct encoding of the final state (timestep = horizon)
    c_end = [c for c, r in enumerate(log) if r["dones"].any()]
    assert len(c_end) == 2
    for n_ep, c in enumerate(c_end):
        for i in range(col.num_envs):
            s = stream(rp, i)
            k = (n_ep + 1) * (H + 1) - 1
            term = log[c]["term"][i]
            assert term.timestep == H
            assert np.array_equal(s["obs"][k], encode_state(col.env, term)[s["ego_seat"][k]].astype(np.uint8))
            assert s["ego_action"][k] == 0 and s["partner_action"][k] == 0


def _expected(col, log, i):
    """Expected stream of env i from the log alone: obs, incoming sparse/shaped (team), joint actions, is_first."""
    rows = []
    in_sp, in_sh, t = 0.0, 0.0, 0
    for r in log:
        rows.append({"state": r["before"][i], "sparse": in_sp, "shaped_team": in_sh, "joint": r["joint"][i], "t": t,
                     "shaped_by_agent_in": None})
        in_sp, in_sh = float(r["sparse"][i]), float(r["shaped"][i].sum())
        t += 1
        if r["dones"][i]:
            rows.append({"state": r["term"][i], "sparse": in_sp, "shaped_team": in_sh, "joint": None, "t": t})
            in_sp, in_sh, t = 0.0, 0.0, 0
    return rows


def test_t_rw_1_reward_alignment_team(team_run):
    col, rp, log, pol, eps = team_run
    total_sparse = 0.0
    for i in range(col.num_envs):
        s = stream(rp, i)
        exp = _expected(col, log, i)
        assert len(exp) == len(s["obs"])
        for k, e in enumerate(exp):
            assert s["ep_step"][k] == e["t"]
            seat = int(s["ego_seat"][k])
            assert np.array_equal(s["obs"][k], encode_state(col.env, e["state"])[seat].astype(np.uint8)), k
            assert s["sparse"][k] == np.float32(e["sparse"]) and s["shaped"][k] == np.float32(e["shaped_team"]), k
            if s["is_first"][k]:
                assert s["sparse"][k] == 0 and s["shaped"][k] == 0
        # the reward of the action at t (transition t -> t+1, logged by the env) is stored at step t + 1
        k = 0
        for r in log:
            if k + 1 >= len(s["obs"]):                     # the last transition's reward is stored with the next step
                break
            assert s["sparse"][k + 1] == np.float32(r["sparse"][i])
            assert s["shaped"][k + 1] == np.float32(r["shaped"][i].sum())
            k += 2 if r["dones"][i] else 1
        total_sparse += float(s["sparse"].sum())
    # per-episode sums equal the environment's returns (game_stats of the finished episodes)
    for rec in eps:
        i = rec["env"]
        s = stream(rp, i)
        m = s["ep_id"] == rec["ep_id"]
        assert float(s["sparse"][m].sum()) == pytest.approx(rec["team_sparse"], abs=0)
        assert float(s["shaped"][m].sum()) == pytest.approx(rec["ego_shaped"] + rec["partner_shaped"], abs=1e-6)
        assert s["sparse"][m][0] == 0
    assert total_sparse >= 20 * 2 * col.num_envs           # deliveries happened (the test is not vacuous)


def test_t_rw_1_reward_alignment_ego_shaping():
    col, rp, log, pol, eps = collect(n_envs=2, episodes=1, reward_shaping="ego")
    for rec in eps:
        s = stream(rp, rec["env"])
        m = s["ep_id"] == rec["ep_id"]
        assert float(s["shaped"][m].sum()) == pytest.approx(rec["ego_shaped"], abs=1e-6)
        assert float(s["sparse"][m].sum()) == rec["team_sparse"]
    for i in range(col.num_envs):
        s = stream(rp, i)
        k = 0
        for r in log:
            if k + 1 >= len(s["obs"]):
                break
            seat = int(s["ego_seat"][k])
            assert s["shaped"][k + 1] == np.float32(r["shaped"][i][seat])
            k += 2 if r["dones"][i] else 1


def test_t_rp_4_action_convention_and_entries(team_run):
    col, rp, log, pol, eps = team_run
    n_checked = 0
    for i in range(col.num_envs):
        s = stream(rp, i)
        exp = _expected(col, log, i)
        for k in range(len(exp)):
            t, seat = int(s["ep_step"][k]), int(s["ego_seat"][k])
            # the latent entry stored with step t is the policy's entry after observing obs_t (terminal step too)
            d_ref, s_ref = pol.entry_of(s["obs"][k], t)
            assert np.array_equal(s["deter"][k], d_ref.astype(np.float16)) and np.array_equal(s["stoch"][k], s_ref)
            if not s["act_valid"][k] or k + 1 >= len(s["obs"]):
                continue
            # chosen after observing obs_t ...
            assert s["ego_action"][k] == ScriptedPolicy.action_of(s["obs"][k], t)
            # ... and executed from obs_t: the stored joint action leads to the next stored observation
            joint = np.empty(2, np.int64)
            joint[seat], joint[1 - seat] = s["ego_action"][k], s["partner_action"][k]
            assert np.array_equal(joint, exp[k]["joint"])
            nxt, sp, _ = transition(col.env, exp[k]["state"], joint)
            assert np.array_equal(s["obs"][k + 1], encode_state(col.env, nxt)[seat].astype(np.uint8))
            assert s["sparse"][k + 1] == np.float32(sp)
            n_checked += 1
    assert n_checked == 2 * H * col.num_envs
    # the policy received exactly the executed joint actions (its next RSSM action input)
    assert len(pol.recorded) == 2 * H + 1


def test_t_rp_4_negative_control_lagged_policy():
    col, rp, log, pol, eps = collect(n_envs=1, episodes=0, extra=60, lag=1)
    s = stream(rp, 0)
    mism = [k for k in range(len(s["obs"])) if s["act_valid"][k]
            and s["ego_action"][k] != ScriptedPolicy.action_of(s["obs"][k], int(s["ep_step"][k]))]
    assert len(mism) > 20


def test_carroll2019_encoding_stores_exactly():
    col, rp, log, pol, eps = collect(n_envs=1, episodes=0, extra=120, obs_encoding="carroll2019")
    s = stream(rp, 0)
    exp = _expected(col, log, 0)
    for k, e in enumerate(exp):
        assert np.array_equal(s["obs"][k], encode_state(col.env, e["state"])[int(s["ego_seat"][k])].astype(np.uint8))
        assert np.array_equal(s["obs"][k].astype(np.float32), encode_state(col.env, e["state"])[int(s["ego_seat"][k])])


class _FakeBC:
    kind, dataset, purpose, num_envs = "carroll_bc", "h_proxy", "train", 2

    def check_env(self, env):
        pass


def test_partner_firewall_copied():
    with pytest.raises(RuntimeError, match="BC_train"):
        CollectorV3(LAYOUT, _FakeBC(), ScriptedPolicy(2), 2, H)


def test_state_only_at_episode_boundary():
    pol = ScriptedPolicy(2)
    col = CollectorV3(LAYOUT, ScriptedCookPartner(LAYOUT, 2, seed=1), pol, 2, 20, seat_seed=5)
    rp = make_replay_for(col, capacity=2 * 200, deter=pol.deter, stoch=pol.stoch)
    col.step(rp)
    with pytest.raises(RuntimeError, match="boundary"):
        col.state_dict()
    for _ in range(19):
        col.step(rp)
    d = col.state_dict()
    col2 = CollectorV3(LAYOUT, ScriptedCookPartner(LAYOUT, 2, seed=1), ScriptedPolicy(2), 2, 20, seat_seed=99)
    col2.load_state_dict(d)
    assert np.array_equal(col2.ego_seat, col.ego_seat) and np.array_equal(col2.ep_ids, col.ep_ids)
    assert np.array_equal(col2._draw_seats(50), col._draw_seats(50))


def test_seat_draws_are_seeded():
    def seats(seed):
        pol = ScriptedPolicy(4)
        col = CollectorV3(LAYOUT, ScriptedCookPartner(LAYOUT, 4, seed=1), pol, 4, 3, seat_seed=seed)
        rp = make_replay_for(col, capacity=4 * 200, deter=pol.deter, stoch=pol.stoch)
        for _ in range(15):
            col.step(rp)
        return sorted(col.episode_seat.items())
    a = seats(5)
    assert a == seats(5) and a != seats(6)


def test_fixed_seat_mode():
    pol = ScriptedPolicy(3)
    col = CollectorV3(LAYOUT, ScriptedCookPartner(LAYOUT, 3, seed=1), pol, 3, 4, ego_seat_mode=0)
    rp = make_replay_for(col, capacity=3 * 200, deter=pol.deter, stoch=pol.stoch)
    for _ in range(12):
        col.step(rp)
        assert (col.ego_seat == 0).all()
    assert col.seat_counts.tolist() == [12, 0]


def test_seats_and_partner_resets_at_episode_boundaries_with_bc_train():
    """The pinned BC_train as partner, random seats: the seat is constant within an episode, only the partner seat's
    agent of each env acts, every agent is reset at each episode boundary (whole mask), and the seats are balanced."""
    from partners.loading import CarrollBCPartner, selected_bc_train_path
    N, HZ, EPS = 6, 5, 20
    partner = CarrollBCPartner(selected_bc_train_path(LAYOUT), LAYOUT, N, seed=3, purpose="train")
    pol = ScriptedPolicy(N)
    col = CollectorV3(LAYOUT, partner, pol, N, HZ, seat_seed=3)
    rp = make_replay_for(col, capacity=N * 400, deter=pol.deter, stoch=pol.stoch)
    resets = []
    real_reset = partner.reset

    def spy_reset(mask=None):
        resets.append(None if mask is None else np.asarray(mask).copy())
        real_reset(mask)
    partner.reset = spy_reset
    seat_of = {}
    n_acts = np.zeros((N, 2), dtype=int)
    for t in range(HZ * EPS):
        ego, ep = col.ego_seat.copy(), col.ep_ids.copy()
        for i in range(N):
            assert seat_of.setdefault(int(ep[i]), int(ego[i])) == int(ego[i])      # constant within the episode
        info = col.step(rp)
        for i in range(N):
            n_acts[i, 1 - ego[i]] += 1
            assert [partner.agents[i][s].n_actions for s in (0, 1)] == list(n_acts[i])
        if (t + 1) % HZ == 0:
            assert info["n_dones"] == N and resets and resets[-1] is not None and resets[-1].all()
            assert all(a.history == [None] * 4 for row in partner.agents for a in row)
        else:
            assert info["n_dones"] == 0 and len(resets) == (t + 1) // HZ
    assert len(resets) == EPS
    assert all(col.episode_seat[e] == s for e, s in seat_of.items())
    seats = np.array(list(seat_of.values()))
    assert len(seats) == N * EPS and 0.35 < seats.mean() < 0.65
    assert col.seat_counts.sum() == N * (EPS + 1)


def test_self_play_partner_is_refused():
    class _SelfPlay(ScriptedCookPartner):
        self_play = True
    with pytest.raises(ValueError, match="self-play"):
        CollectorV3(LAYOUT, _SelfPlay(LAYOUT, 2, seed=1), ScriptedPolicy(2), 2, 20)
