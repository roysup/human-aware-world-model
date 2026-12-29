"""Tests of ReplayV3. DreamerV3 reference: embodied/core/replay.py, dreamerv3/agent.py:312-340.

T-RW-2  reward alignment (replay): in sampled batches reward[t] is the reward of action[t-1] taken from obs[t-1] and
        belongs to obs[t] (recomputed with the MDP from the logged states), across episode boundaries too.
T-RP-1  coverage: per-step sampling coverage over 1e6 uniform samples is flat within +-2% (no taper at episode ends);
        an episode-bounded sampler (negative control) fails the same check.
T-RP-2  online queue: one queue entry per L steps per stream at the starts DV3 queues (1, L+1, 2L+1, ...), consumed
        first and in order; evicted entries are dropped; chi-square uniformity of the uniform part.
        (The exact queue order is also cross-checked against DV3's own Replay class by a separate script, not included.)
T-RP-3  write-back: exactly T entries written at the sampled step ids (positions 1..T, not the context); the next
        window starting there carries the written entry as its context; later sequences win where windows overlap;
        evicted steps are skipped.
T-RP-5  capacity: FIFO eviction per stream; sampled windows never span overwritten data, including across the ring wrap.
T-RP-6  storage: uint8 observation round-trip exact (non-integer or out-of-range observations are refused); float16
        deter error <= 1e-3 on [-1, 1]; stoch indices exact (one-hot input exact, non-one-hot refused).
Also: DV3 batch annotation, save()/load() and state_dict() round trips, len() = number of items.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from world_models.core.replay import ReplayV3, annotate_batch, default_fields             # noqa: E402

L = 65


def small_fields(deter=4, stoch=3):
    return default_fields((2, 2, 1), deter, stoch)


def fill(rp, ticks, ep_len=401, env_order=None, start=0):
    """Lock-step synthetic steps: ep_id = absolute step index k (unique id), ep_step = k % ep_len."""
    n = rp.num_envs
    order = np.arange(n) if env_order is None else np.asarray(env_order)
    for k in range(start, start + ticks):
        t = k % ep_len
        rec = {"obs": np.full((n, 2, 2, 1), k % 251, np.uint8), "sparse": np.full(n, float(t % 7 == 0)),
               "shaped": np.zeros(n), "is_first": np.full(n, t == 0), "is_last": np.full(n, t == ep_len - 1),
               "is_terminal": np.zeros(n, bool), "ego_action": np.full(n, k % 6), "partner_action": np.full(n, 5 - k % 6),
               "act_valid": np.full(n, t != ep_len - 1), "ego_seat": np.zeros(n), "ep_id": np.full(n, k),
               "ep_step": np.full(n, t), "deter": np.zeros((n, rp.fields["deter"][0][0])),
               "stoch": np.zeros((n, rp.fields["stoch"][0][0]), np.int64)}
        rp.add({key: v[order] if np.ndim(v) else v for key, v in rec.items()}, order)


def chi2_sf(x, k):
    """Survival function of chi-square(k), Wilson-Hilferty approximation (no scipy)."""
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def chi2_uniform(counts):
    counts = np.asarray(counts, np.float64)
    e = counts.sum() / len(counts)
    return float(((counts - e) ** 2 / e).sum()), len(counts) - 1


# ---------------------------------------------------------------- T-RW-2 (real collection, MDP ground truth)
@pytest.fixture(scope="module")
def collected():
    from world_models.core.collector import CollectorV3, make_replay_for
    from tests.world_models.core.testing import ScriptedCookPartner, ScriptedPolicy, log_env_steps
    pol = ScriptedPolicy(3)
    col = CollectorV3("cramped_room", ScriptedCookPartner("cramped_room", 3, seed=4), pol, 3, 400, seat_seed=8)
    log = log_env_steps(col.env)
    rp = make_replay_for(col, capacity=3 * 4000, deter=pol.deter, stoch=pol.stoch, seed=21)
    for _ in range(2 * 400 + 150):
        col.step(rp)
    return col, rp, log


def test_t_rw_2_sampled_rewards_follow_previous_action(collected):
    from tests.world_models.core.testing import encode_state, stream_truth, transition
    col, rp, log = collected
    truth = [stream_truth(log, i) for i in range(col.num_envs)]
    n_pos = n_cross = n_reward = n_online = 0
    for _ in range(60):
        b = rp.sample(16)
        n_online += int(b["is_online"].sum())
        for j in range(16):
            e = int(b["env"][j])
            raw = rp.gather(b["env"][j:j + 1], b["stepid"][j:j + 1])
            for key in rp.fields:
                if key not in ("is_first", "is_last"):
                    assert np.array_equal(b[key][j], raw[key][0])
            for p in range(1, L):
                sid = int(b["stepid"][j, p])
                state_prev, joint_prev = truth[e][sid - 1]
                if b["is_first"][j, p]:                       # episode boundary inside the window
                    assert b["is_last"][j, p - 1] and not b["act_valid"][j, p - 1]
                    assert b["sparse"][j, p] == 0 and b["shaped"][j, p] == 0
                    n_cross += 1
                    continue
                seat = int(b["ego_seat"][j, p - 1])
                joint = np.empty(2, np.int64)
                joint[seat], joint[1 - seat] = b["ego_action"][j, p - 1], b["partner_action"][j, p - 1]
                assert np.array_equal(joint, joint_prev)
                nxt, sp, sh = transition(col.env, state_prev, joint)
                assert b["sparse"][j, p] == np.float32(sp) and b["shaped"][j, p] == np.float32(sh.sum())
                assert np.array_equal(b["obs"][j, p], encode_state(col.env, nxt)[int(b["ego_seat"][j, p])])
                n_pos += 1
                n_reward += int(sp > 0)
    assert n_online > 0 and n_cross > 0 and n_reward > 0 and n_pos > 50000


def test_annotation_matches_dv3():
    d = {"is_first": np.array([[0, 0, 1, 0], [0, 1, 0, 0]], bool), "is_last": np.array([[0, 0, 0, 1], [0, 0, 0, 0]], bool)}
    a = annotate_batch(d)
    assert a["is_first"].tolist() == [[1, 0, 1, 0], [1, 1, 0, 0]]
    assert a["is_last"].tolist() == [[0, 1, 0, 1], [1, 0, 0, 0]]
    assert d["is_first"][0, 0] == 0                       # input not modified


# ---------------------------------------------------------------- T-RP-1 coverage
def _coverage(n_steps, envs, starts, length):
    cov = np.zeros((envs.max() + 1, n_steps + length + 1), np.int64)
    np.add.at(cov, (envs, starts), 1)
    np.add.at(cov, (envs, starts + length), -1)
    return np.cumsum(cov, axis=1)[:, :n_steps]


def test_t_rp_1_uniform_coverage_without_taper():
    ep = 401
    rp = ReplayV3(4, 4 * 5 * ep, L, small_fields(), seed=1)
    fill(rp, 5 * ep)
    assert len(rp) == 4 * (5 * ep - L + 1)
    env, start = rp.sample_starts_uniform(1_000_000)
    cov = _coverage(5 * ep, env, start, L)
    mid = cov[:, ep:4 * ep]                                  # episodes 2-4: no stream-end effect
    by_step = mid.reshape(4, 3, ep).sum(axis=(0, 1))         # coverage per episode step 0..400
    dev = np.abs(by_step / by_step.mean() - 1).max()
    assert dev <= 0.02, dev
    assert abs(by_step[0] / by_step.mean() - 1) <= 0.02 and abs(by_step[-1] / by_step.mean() - 1) <= 0.02
    # negative control: windows confined to one episode taper at the episode ends
    rng = np.random.default_rng(2)
    e2 = rng.integers(0, 4, 1_000_000)
    epi = rng.integers(0, 5, 1_000_000)
    s2 = epi * ep + rng.integers(0, ep - L + 1, 1_000_000)
    by2 = _coverage(5 * ep, e2, s2, L)[:, ep:4 * ep].reshape(4, 3, ep).sum(axis=(0, 1))
    assert np.abs(by2 / by2.mean() - 1).max() > 0.5


def test_sample_uses_the_uniform_selector_chi2():
    rp = ReplayV3(3, 3 * 900, L, small_fields(), seed=3)
    fill(rp, 900)
    counts = np.zeros((3, 20), np.int64)
    n_items = 900 - L + 1
    for _ in range(3000):
        b = rp.sample(16, mode="report")
        assert not b["is_online"].any()
        np.add.at(counts, (b["env"], (b["stepid"][:, 0] * 20) // n_items), 1)
    x, k = chi2_uniform(counts.ravel())
    assert chi2_sf(x, k) > 1e-3, (x, k)


# ---------------------------------------------------------------- T-RP-2 online queue
def test_t_rp_2_online_queue_rate_order_and_consumption():
    rp = ReplayV3(3, 3 * 2000, L, small_fields(), seed=5)
    fill(rp, 500, env_order=[2, 0, 1])
    expected = [(e, k - L + 1) for k in range(500) for e in (2, 0, 1) if k >= L - 1 and k % L == 0]
    assert list(rp.queue) == expected
    assert [s for e, s in expected if e == 0] == [1 + j * L for j in range(len(expected) // 3)]
    q = list(rp.queue)
    got = []
    while rp.queue:
        b = rp.sample(4)
        on = b["is_online"]
        assert np.all(on[:on.sum()]) and not on[on.sum():].any()          # queued windows come first
        got += list(zip(b["env"][on].tolist(), b["stepid"][on, 0].tolist()))
    assert got == q                                                         # consumed once each, in order
    assert rp.metrics["online_samples"] == len(q)
    # uniform part after the queue is empty: chi-square over start bins
    counts = np.zeros((3, 16), np.int64)
    n_items = 500 - L + 1
    for _ in range(2500):
        b = rp.sample(16)
        assert not b["is_online"].any()
        np.add.at(counts, (b["env"], (b["stepid"][:, 0] * 16) // n_items), 1)
    x, k = chi2_uniform(counts.ravel())
    assert chi2_sf(x, k) > 1e-3, (x, k)
    # report/eval batches never consume the queue
    fill(rp, 2 * L, start=500)
    n_q = len(rp.queue)
    assert n_q > 0
    rp.sample(16, mode="report")
    assert len(rp.queue) == n_q


def test_t_rp_2_evicted_queue_entries_are_dropped():
    rp = ReplayV3(2, 2 * 150, L, small_fields(), seed=6)
    fill(rp, 700)                                   # far beyond capacity, queue never consumed
    old = rp.oldest()
    n_valid = sum(1 for e, s in rp.queue if s >= old[e])
    b = rp.sample(16)
    assert int(b["is_online"].sum()) == min(16, n_valid)
    n_queued = sum(1 for k in range(700) for e in (0, 1) if k >= L - 1 and k % L == 0)
    assert rp.metrics["queue_dropped"] == n_queued - n_valid           # the stale entries are at the queue's front
    assert np.all(b["stepid"][:, 0] >= old[b["env"]])


# ---------------------------------------------------------------- T-RP-3 write-back
def test_t_rp_3_write_back_positions_and_context():
    rp = ReplayV3(2, 2 * 1000, L, small_fields(deter=5, stoch=3), seed=7)
    fill(rp, 600)
    before = {k: rp.data[k].copy() for k in ("deter", "stoch")}
    env = np.array([0, 1, 0])
    starts = np.array([100, 40, 300])
    stepid = starts[:, None] + np.arange(L)[None]
    T = L - 1
    rng = np.random.default_rng(0)
    deter = rng.uniform(-1, 1, (3, T, 5))
    stoch_idx = rng.integers(0, 4, (3, T, 3))
    onehot = np.eye(4, dtype=np.float32)[stoch_idx]
    n = rp.update_entries(env, stepid[:, 1:], deter, onehot)
    assert n == 3 * T == rp.metrics["updates"]
    written = np.zeros_like(rp.data["stoch"][..., 0], bool)
    for b in range(3):
        written[env[b], stepid[b, 1:] % rp.cap] = True
        assert not written[env[b], starts[b] % rp.cap]                      # the context position is not written
        assert np.array_equal(rp.data["stoch"][env[b], stepid[b, 1:] % rp.cap], stoch_idx[b])
        assert np.abs(rp.data["deter"][env[b], stepid[b, 1:] % rp.cap].astype(np.float64) - deter[b]).max() <= 1e-3
    assert written.sum() == 3 * T
    for k in ("deter", "stoch"):
        assert np.array_equal(rp.data[k][~written], before[k][~written])     # nothing else changed
    # the next window starting at a written step carries that entry as its replay context (position 0)
    nxt = rp.gather(np.array([0]), (starts[0] + 10 + np.arange(L))[None])
    assert np.array_equal(nxt["stoch"][0, 0], stoch_idx[0, 9])
    assert np.array_equal(nxt["deter"][0, 0], deter[0, 9].astype(np.float16))


def test_t_rp_3_overlap_later_sequence_wins_and_evicted_skipped():
    rp = ReplayV3(1, 300, L, small_fields(deter=2, stoch=1), seed=8)
    fill(rp, 300)
    T = L - 1
    stepid = np.array([[50 + t for t in range(1, L)], [60 + t for t in range(1, L)]])
    d = np.stack([np.full((T, 2), 0.25), np.full((T, 2), -0.5)])
    rp.update_entries(np.array([0, 0]), stepid, d, np.zeros((2, T, 1), np.int64))
    assert np.all(rp.data["deter"][0, 61:115] == np.float16(-0.5)) and np.all(rp.data["deter"][0, 51:61] == np.float16(0.25))
    fill(rp, 40, start=300)                         # evicts steps 0..39
    sid = np.arange(10, 10 + T)[None]
    n = rp.update_entries(np.array([0]), sid, np.zeros((1, T, 2)), np.zeros((1, T, 1), np.int64))
    assert n == T - 30 and rp.metrics["update_skipped"] == 30


# ---------------------------------------------------------------- T-RP-5 capacity
def test_t_rp_5_fifo_eviction_and_no_overwritten_data():
    rp = ReplayV3(3, 3 * 200 + 2, L, small_fields(), seed=9)
    assert rp.cap == 200 and rp.capacity == 600
    for chunk in range(20):
        fill(rp, 50, start=chunk * 50)
        n = (chunk + 1) * 50
        assert np.all(rp.oldest() == max(0, n - 200))
        assert np.all(rp.num_starts() == max(0, min(n, 200) - L + 1))
        if len(rp) == 0:
            continue
        for mode in ("train", "report"):
            b = rp.sample(32, mode=mode)
            assert np.array_equal(b["ep_id"], b["stepid"])                    # each id is its own step: no stale data
            assert np.all(np.diff(b["stepid"], axis=1) == 1)
            assert np.all(b["stepid"][:, 0] >= rp.oldest()[b["env"]])
            assert np.all(b["stepid"][:, -1] < rp.added[b["env"]])
    wrap = rp.gather(np.array([1]), (rp.added[1] - L + np.arange(L))[None])  # crosses the ring end
    assert np.array_equal(wrap["ep_id"][0], rp.added[1] - L + np.arange(L))
    with pytest.raises(KeyError):
        rp.gather(np.array([0]), (rp.oldest()[0] - 1 + np.arange(L))[None])


# ---------------------------------------------------------------- T-RP-6 storage
def _one(rp, **over):
    rec = {"obs": np.zeros((1, 2, 2, 1)), "sparse": [0.0], "shaped": [0.0], "is_first": [True], "is_last": [False],
           "is_terminal": [False], "ego_action": [0], "partner_action": [0], "act_valid": [True], "ego_seat": [0],
           "ep_id": [0], "ep_step": [0], "deter": np.zeros((1, 4)), "stoch": np.zeros((1, 3), np.int64)}
    rec.update(over)
    rp.add(rec, [0])


def test_t_rp_6_storage_precision_and_refusals():
    rp = ReplayV3(1, 1000, L, small_fields(), seed=10)
    obs = np.array([0, 1, 26, 255], np.float32).reshape(1, 2, 2, 1)
    _one(rp, obs=obs)
    assert rp.data["obs"].dtype == np.uint8 and np.array_equal(rp.data["obs"][0, 0].astype(np.float32), obs[0])
    for bad in (0.5, 256.0, -1.0, np.nan):
        with pytest.raises(ValueError):
            _one(rp, obs=np.full((1, 2, 2, 1), bad, np.float32))
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.uniform(-1, 1, 100000), [-1.0, 1.0, 0.0, 1e-8, -0.9999]])
    err = np.abs(x.astype(np.float16).astype(np.float64) - x).max()
    assert err <= 1e-3
    d = rng.uniform(-1, 1, (1, 4))
    _one(rp, deter=d)
    assert np.abs(rp.data["deter"][0, 1].astype(np.float64) - d[0]).max() <= 1e-3
    for bad in (np.inf, 7e4):
        with pytest.raises(ValueError):
            _one(rp, deter=np.full((1, 4), bad))
    _one(rp, stoch=np.array([[0, 15, 127]]))
    assert rp.data["stoch"][0, 2].tolist() == [0, 15, 127]
    for bad in (np.array([[0.0, 1.0, 2.0]]), np.array([[-1, 0, 0]]), np.array([[128, 0, 0]])):
        with pytest.raises((ValueError, TypeError)):
            _one(rp, stoch=bad)
    with pytest.raises(ValueError, match="one-hot"):
        rp.update_entries(np.array([0]), np.array([[0]]), np.zeros((1, 1, 4)), np.full((1, 1, 3, 4), 0.25))
    with pytest.raises(KeyError):
        rp.add({"obs": np.zeros((1, 2, 2, 1))}, [0])


def test_bytes_per_step_matches_plan_formula():
    f = default_fields((26, 5, 4), 2048, 32)
    from world_models.core.replay import bytes_per_step
    assert bytes_per_step(f) == 520 + 32 + 2 * 2048 + 4 + 4 + 3 + 2 + 1 + 1 + 4 + 2


# ---------------------------------------------------------------- state
def test_save_load_and_state_dict_round_trip(tmp_path):
    rp = ReplayV3(3, 3 * 300, L, small_fields(), seed=11)
    fill(rp, 420)
    rp.sample(4)
    path = str(tmp_path / "replay.npz")
    rp.save(path)
    assert not os.path.exists(path + ".tmp")
    with np.load(path) as z:                            # a standard .npz: readable without ReplayV3
        assert all(np.array_equal(z["data." + k], rp.data[k]) for k in rp.data)
        assert np.array_equal(z["added"], rp.added)
    rp2 = ReplayV3(3, 3 * 300, L, small_fields(), seed=999)
    rp2.load(path)
    for k in rp.data:
        assert np.array_equal(rp.data[k], rp2.data[k]) and rp.data[k].dtype == rp2.data[k].dtype
    assert np.array_equal(rp.added, rp2.added) and list(rp.queue) == list(rp2.queue) and len(rp2.queue) > 0
    a, b = rp.sample(8), rp2.sample(8)                 # same sampler state: identical continuation
    assert all(np.array_equal(a[k], b[k]) for k in a)
    st = rp.state_dict()
    assert all(st["data"][k] is rp.data[k] for k in rp.data)               # references, not copies
    rp3 = ReplayV3(3, 3 * 300, L, small_fields(), seed=0)
    rp3.load_state_dict(st)
    a, b = rp.sample(8, mode="report"), rp3.sample(8, mode="report")
    assert all(np.array_equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError):
        ReplayV3(3, 3 * 301, L, small_fields(), seed=0).load(path)
    with pytest.raises(ValueError):
        ReplayV3(3, 3 * 300, L, small_fields(deter=5), seed=0).load_state_dict(st)
