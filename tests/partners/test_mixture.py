"""Tests of partners.mixture (the optional --partner-mix training-partner mixture). No H_proxy file is touched.

Run: python -m pytest tests/partners/test_mixture.py -q
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from partners import mixture as PM  # noqa: E402
from partners.loading import CarrollBCPartner, selected_bc_train_path  # noqa: E402

LAYOUT = "cramped_room"
BC = selected_bc_train_path(LAYOUT)


def _env(n):
    from overcooked.environment import VectorizedOvercooked
    return VectorizedOvercooked(LAYOUT, num_envs=n, horizon=400, old_dynamics=True, obs_encoding="modern26",
                                compute_potential=False)


def _random_ego(rng, n):
    return rng.integers(0, 6, size=n)


def test_firewall_attributes_and_monitor_spawn():
    p = PM.MixedBCPartner(CarrollBCPartner(BC, LAYOUT, 2, seed=0, purpose="train"), "bc3", seed=0)
    assert (p.kind, p.dataset, p.purpose) == ("carroll_bc", "bc_train", "train")
    m = p.spawn(num_envs=3, seed=5, purpose="monitor")
    assert isinstance(m, CarrollBCPartner) and m.purpose == "monitor" and m.dataset == "bc_train"
    d = p.describe()
    assert d["sha256"] == CarrollBCPartner(BC, LAYOUT, 1, seed=0, purpose="train").sha256
    assert d["mix"]["name"] == "bc3" and d["mix"]["within_episode_switch"] is False
    assert tuple(d["mix"]["obstruction_control"]["park_tile"]) == (2, 2)
    with pytest.raises(ValueError):
        PM.MixedBCPartner(CarrollBCPartner(BC, LAYOUT, 2, seed=0, purpose="train"), "unknown", seed=0)


def test_normal_condition_is_bc_train_exactly(monkeypatch):
    """With only the normal condition, actions, histories and random streams equal CarrollBCPartner's."""
    monkeypatch.setitem(PM.MIXES, "normal_only", ("normal",))
    n = 3
    env_a, env_b = _env(n), _env(n)
    a = CarrollBCPartner(BC, LAYOUT, n, seed=7, purpose="train")
    b = PM.MixedBCPartner(CarrollBCPartner(BC, LAYOUT, n, seed=7, purpose="train"), "normal_only", seed=7)
    env_a.reset(); env_b.reset(); a.reset(); b.reset()
    rng = np.random.default_rng(0)
    for t in range(500):
        ego = _random_ego(rng, n)
        seat = np.full(n, t // 200 % 2)
        pa = a.act(None, env_a.states(), 1 - seat)
        pb = b.act(None, env_b.states(), 1 - seat)
        assert np.array_equal(pa, pb)
        j = np.zeros((n, 2), np.int64)
        j[np.arange(n), seat], j[np.arange(n), 1 - seat] = ego, pa
        _, _, _, _, da = env_a.step(j)
        _, _, _, _, db = env_b.step(j)
        a.reset(da); b.reset(db)
    for ra, rb in zip(a.agents, b.base.agents):
        for x, y in zip(ra, rb):
            assert x.history == y.history and x.rng.bit_generator.state == y.rng.bit_generator.state


def test_sampling_uniform_deterministic_and_separate_stream():
    base1 = CarrollBCPartner(BC, LAYOUT, 4, seed=3, purpose="train")
    base2 = CarrollBCPartner(BC, LAYOUT, 4, seed=3, purpose="train")
    p1, p2 = PM.MixedBCPartner(base1, "bc3", seed=3), PM.MixedBCPartner(base2, "bc3", seed=3)
    s0 = [ag.rng.bit_generator.state for row in base1.agents for ag in row]
    seq1, seq2 = [], []
    for _ in range(1500):
        p1.reset(); p2.reset()
        seq1.append(p1.cond.copy()); seq2.append(p2.cond.copy())
    assert np.array_equal(np.array(seq1), np.array(seq2))
    frac = np.bincount(np.concatenate(seq1), minlength=3) / (1500 * 4)
    assert np.all(np.abs(frac - 1 / 3) < 0.02), frac
    assert [ag.rng.bit_generator.state for row in base1.agents for ag in row] == s0    # draws use the mix stream only
    assert p1.drawn.sum() == 1500 * 4
    other = PM.MixedBCPartner(CarrollBCPartner(BC, LAYOUT, 4, seed=4, purpose="train"), "bc3", seed=4)
    other.reset()
    assert any(not np.array_equal(other.cond, c) for c in seq1[:1])


def test_predicates_catch_every_role_transition_and_masked_states_never_interact():
    """On BC_train self-play states: every cooking / serving transition of INTERACT is caught by its predicate, and
    with the mask INTERACT is never drawn at a predicate state."""
    import copy
    from overcooked_ai_py.mdp.actions import Action
    n = 4
    env = _env(n)
    bc = CarrollBCPartner(BC, LAYOUT, n, seed=11, purpose="train")
    env.reset(); bc.reset()
    mdp, A = env.mdp, Action.ALL_ACTIONS
    seen = {"cook": 0, "serve": 0}
    masked = 0
    for t in range(600):
        states = env.states()
        joint = np.zeros((n, 2), np.int64)
        for i, st in enumerate(states):
            feats = bc.featurizer(st)
            for s in (0, 1):
                j = [A[4], A[4]]
                j[s] = A[5]
                nxt, _ = mdp.get_state_transition(st.deepcopy(), tuple(j))
                hb = None if st.players[s].held_object is None else st.players[s].held_object.name
                ha = None if nxt.players[s].held_object is None else nxt.players[s].held_object.name
                f, terr, _ = PM._facing(mdp, st, s)
                cooks = (hb is None and ha == "onion") or (hb == "onion" and ha is None and terr == "P")
                serves = ((hb is None and ha in ("dish", "soup")) or (hb == "dish" and ha == "soup")
                          or (hb == "soup" and ha is None and terr == "S"))
                if cooks:
                    seen["cook"] += 1
                    assert PM.cooking_interact(mdp, st, s)
                if serves:
                    seen["serve"] += 1
                    assert PM.serving_interact(mdp, st, s)
                for pred in (PM.cooking_interact, PM.serving_interact):
                    if pred(mdp, st, s):
                        ag = copy.deepcopy(bc.agents[i][s])
                        masked += 1
                        assert PM.bc_act(ag, feats[s], st.players[s].pos_and_or, True) != 5
                joint[i, s] = bc.agents[i][s].act(feats[s], st.players[s].pos_and_or)
        _, _, _, _, d = env.step(joint)
        bc.reset(d)
    assert seen["cook"] > 50 and seen["serve"] > 10 and masked > 100, (seen, masked)


def test_masked_conditions_block_their_role_and_state_round_trip():
    """Collector run with a random ego: in nocook episodes BC_train never picks up onions or pots, in noserve episodes it
    never picks up dishes / soups or delivers; episode labels are recorded; resumed state reproduces the actions."""
    from world_models.core.collector import CollectorV3
    from tests.world_models.core.testing import ScriptedPolicy

    class Replay:
        def add(self, *a, **k):
            pass
    n = 4
    p = PM.MixedBCPartner(CarrollBCPartner(BC, LAYOUT, n, seed=21, purpose="train"), "bc3", seed=21)
    col = CollectorV3(LAYOUT, p, ScriptedPolicy(n), n, 100, ego_seat_mode="random", seat_seed=21)
    eps = []
    for _ in range(100 * 9):
        eps += col.step(Replay())["episodes"]
    labels = {e["partner"] for e in eps}
    assert labels <= {"bc_train", "bc_train_nocook", "bc_train_noserve"} and len(labels) == 3
    for e in eps:
        if e["partner"] == "bc_train_nocook":
            assert e["partner_onion_pickup"] == 0 and e["partner_potting_onion"] == 0
        if e["partner"] == "bc_train_noserve":
            assert e["partner_dish_pickup"] == 0 and e["partner_soup_pickup"] == 0 and e["partner_soup_delivery"] == 0
    # state round trip at an episode boundary
    sd = col.state_dict()
    q = PM.MixedBCPartner(CarrollBCPartner(BC, LAYOUT, n, seed=99, purpose="train"), "bc3", seed=99)
    q.load_state_dict(sd["partner"])
    env = col.env
    states = env.states()
    seat = np.array([0, 1, 0, 1])
    import copy
    a1 = copy.deepcopy(p).act(None, states, seat)
    a2 = q.act(None, states, seat)
    assert np.array_equal(a1, a2) and np.array_equal(p.cond, q.cond)


def test_counter_circuit_park_tile_is_the_reported_one():
    """The partner-mixture geometry of Counter Circuit picks the park tile (2, 1) used in the reported runs."""
    from partners.features import make_mdp
    from partners.mixture import Geometry
    assert tuple(Geometry(make_mdp("counter_circuit_o_1order")).park) == (2, 1)
