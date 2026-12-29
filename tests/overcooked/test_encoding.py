"""The modern 26-channel observation (overcooked.environment obs_encoding="modern26"), used by PPO_BC and WM/HAWM.

The checks decode every observation back into the game state using only the documented channel
semantics and compare it with the OvercookedState: both players' positions, orientations and held
objects (including soups), every object on counters, and every pot's contents and cooking status.
They run on all five of Carroll's layouts, on random play and on hand-built edge states (every
pair of held objects, soups on counters, all counters full, both pots in different states, and the
unreachable "3 onions, cooking tick 0" pot). They also check the terrain and tomato channels, the
urgency channel, and the information equivalence with Carroll's 20 channels when the 2019
encoder's object-shadowing defect is removed. Channel list (per observing player k):

   0 / 1   k's / the other player's position          2-5 / 6-9  k's / other's orientation (N, S, E, W)
  10-15    pot, counter, onion dispenser, tomato dispenser, dish dispenser, serving location
  16 / 17  onions / tomatoes in an idle pot (not cooking: 1-2 onions under the 2019 dynamics)
  18 / 19  onions / tomatoes in a soup that is cooking or done (in a pot, on a counter or held)
  20       cooking time remaining (20..0) of a soup in a pot that is cooking or done
  21       soup done (in a pot when ready; always for a soup outside a pot)
  22 / 23 / 24  dishes / onions / tomatoes (on counters or held)
  25       urgency: 1 everywhere when horizon - timestep < 40
Channels 13, 17, 19 and 24 (tomatoes) are zero on these onion-only layouts.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from overcooked_ai_py.mdp.actions import Direction                                   # noqa: E402
from overcooked_ai_py.mdp.overcooked_mdp import (OvercookedState, PlayerState,       # noqa: E402
                                                 ObjectState, SoupState)
from overcooked.layouts import LAYOUT_ORDER                                             # noqa: E402
import overcooked.encoding as E                                                         # noqa: E402
from overcooked.environment import VectorizedOvercooked                                           # noqa: E402
from partners.features import make_mdp                                            # noqa: E402

TOMATO = [13, 17, 19, 24]
POT_COOK = 20                 # cook time of the onion soup on all five layouts


def describe(st, k):
    def held(p):
        if not p.has_object():
            return None
        o = p.get_object()
        return ("soup", len(o.ingredients), bool(o.is_ready)) if o.name == "soup" else (o.name,)
    objs = {}
    for pos, o in st.objects.items():
        if o.name == "soup":
            status = "idle" if o.is_idle else ("ready" if o.is_ready else "cooking")
            objs[pos] = ("soup", len(o.ingredients), status, None if o.is_idle else o.cook_time - o._cooking_tick)
        else:
            objs[pos] = (o.name,)
    me, ot = st.players[k], st.players[1 - k]
    return (me.position, me.orientation, held(me)), (ot.position, ot.orientation, held(ot)), objs


def decode(mdp, x):
    """x: (W, H, 26) integer view of one player."""
    pots = set(mdp.get_pot_locations())

    def one(ch):
        cells = [tuple(int(c) for c in cell) for cell in zip(*np.nonzero(x[..., ch]))]
        assert len(cells) == 1 and x[cells[0] + (ch,)] == 1, (ch, cells)
        return cells[0]

    def orient(base, pos):
        assert x[..., base:base + 4].sum() == 1
        return Direction.INDEX_TO_DIRECTION[int(np.argmax(x[pos + (slice(base, base + 4),)]))]

    def obj_at(pos, in_pot):
        oip, ois, rem, done, dish, onion = (int(x[pos + (c,)]) for c in (16, 18, 20, 21, 22, 23))
        found = []
        if dish:
            assert dish == 1; found.append(("dish",))
        if onion:
            assert onion == 1; found.append(("onion",))
        if in_pot:
            if oip:
                assert not (ois or rem or done); found.append(("soup", oip, "idle", None))
            if ois:
                assert (rem == 0) == bool(done)
                found.append(("soup", ois, "ready" if done else "cooking", rem))
        else:
            assert not (oip or rem)
            if ois or done:
                assert done == 1 and ois > 0; found.append(("soup", ois, True))
        assert len(found) <= 1, (pos, found)
        return found[0] if found else None

    me, ot = one(0), one(1)
    objs = {}
    for cell in itertools.product(range(x.shape[0]), range(x.shape[1])):
        if cell in (me, ot):
            continue
        o = obj_at(cell, cell in pots)
        if o is not None:
            objs[cell] = ("soup", o[1], "ready", 0) if o[0] == "soup" and cell not in pots else o
    return (me, orient(2, me), obj_at(me, False)), (ot, orient(6, ot), obj_at(ot, False)), objs


def _all_objects_merged(state):
    return list(state.objects.values()) + [p.get_object() for p in state.players if p.has_object()]


def encode_2019_fixed(mdp, st, monkeypatch):
    """Carroll's 20 channels with the 2019 object-shadowing defect removed."""
    monkeypatch.setattr(E, "_all_objects_2019", _all_objects_merged)
    return E.lossless_state_encoding_2019(mdp, st)


def modern_to_2019(mdp, m):
    pots = np.zeros(m.shape[:2], bool)
    for p in mdp.get_pot_locations():
        pots[p] = True
    out = np.zeros(m.shape[:2] + (20,), np.int64)
    out[..., 0:13] = m[..., 0:13]
    out[..., 13], out[..., 14] = m[..., 14], m[..., 15]
    oip, ois, rem, done = m[..., 16], m[..., 18], m[..., 20], m[..., 21]
    out[..., 15] = np.where(pots, oip + ois, 0)
    out[..., 16] = np.where(pots & (ois > 0), POT_COOK - rem, 0)
    out[..., 17] = np.where(~pots, done, 0)
    out[..., 18], out[..., 19] = m[..., 22], m[..., 23]
    return out


def check_state(mdp, st, x2, monkeypatch, horizon=400):
    """x2: (2, W, H, 26) both players' views."""
    b = encode_2019_fixed(mdp, st, monkeypatch)
    for k in (0, 1):
        x = np.asarray(x2[k]).astype(np.int64)
        assert x.shape[-1] == 26
        assert decode(mdp, x) == describe(st, k)
        for ch, locs in ((10, mdp.get_pot_locations()), (11, mdp.get_counter_locations()),
                         (12, mdp.get_onion_dispenser_locations()), (14, mdp.get_dish_dispenser_locations()),
                         (15, mdp.get_serving_locations())):
            m = np.zeros(x.shape[:2], np.int64)
            for loc in locs:
                m[loc] = 1
            assert np.array_equal(x[..., ch], m), ch
        assert not x[..., TOMATO].any()
        assert (x[..., 25] == int(horizon - st.timestep < 40)).all()
        assert np.array_equal(modern_to_2019(mdp, x), b[k])          # the 26 channels determine the fixed 20


def _soup(pos, n, tick):
    return SoupState(pos, ingredients=[ObjectState("onion", pos) for _ in range(n)], cooking_tick=tick)


def _held(kind, pos):
    return None if kind is None else (_soup(pos, 3, POT_COOK) if kind == "soup" else ObjectState(kind, pos))


@pytest.mark.parametrize("layout", LAYOUT_ORDER)
def test_modern26_decodes_to_the_game_state_on_edge_states(layout, monkeypatch):
    mdp = make_mdp(layout)
    rng = np.random.default_rng(0)
    floor, counters, pots = (list(mdp.get_valid_player_positions()), list(mdp.get_counter_locations()),
                             list(mdp.get_pot_locations()))
    kinds = [None, "onion", "dish", "soup"]
    for i in range(240):
        p0, p1 = (floor[j] for j in rng.choice(len(floor), 2, replace=False))
        h = [kinds[i // 4], kinds[i % 4]] if i < 16 else [kinds[rng.integers(4)], kinds[rng.integers(4)]]
        players = [PlayerState(p, Direction.ALL_DIRECTIONS[rng.integers(4)], _held(k, p)) for p, k in zip((p0, p1), h)]
        n_fill = len(counters) if i % 3 == 0 else int(rng.integers(0, len(counters) + 1))
        objects = {}
        for c in rng.choice(len(counters), n_fill, replace=False):
            kind = ["onion", "dish", "soup"][rng.integers(3)]
            objects[counters[c]] = _held(kind, counters[c])
        for pos in pots:
            s = int(rng.integers(6))
            if s:
                n, tick = [(1, -1), (2, -1), (3, int(rng.integers(1, POT_COOK))), (3, POT_COOK), (3, 0)][s - 1]
                objects[pos] = _soup(pos, n, tick)
        st = OvercookedState(players, objects, timestep=int(rng.integers(0, 400)))
        check_state(mdp, st, np.stack(mdp.lossless_state_encoding(st)), monkeypatch)


@pytest.mark.parametrize("layout", LAYOUT_ORDER)
def test_modern26_env_observations_on_play(layout, monkeypatch):
    """overcooked.environment' (N, 2, 26, W, H) observations during a full 400-step episode of biased random
    play, and the next episode's start state returned by the final step: lossless, player-centric
    for both seats, and urgency exactly in the last 39 steps (t > 360) of the 400-step episode."""
    vec = VectorizedOvercooked(layout, num_envs=2, horizon=400, obs_encoding="modern26", compute_potential=False)
    rng = np.random.default_rng(1)
    obs = vec.reset()
    assert obs.shape[1:3] == (2, 26)
    urgent = []
    for t in range(400):
        st = vec.states()
        for i in range(2):
            assert st[i].timestep == t
            check_state(vec.mdp, st[i], obs[i].transpose(0, 2, 3, 1), monkeypatch)
        urgent.append(bool(obs[0, 0, 25].all()))
        acts = np.where(rng.random((2, 2)) < 0.4, 5, rng.integers(0, 5, (2, 2)))
        obs, _, _, _, dones = vec.step(acts)
        assert dones.all() == (t == 399) and dones.any() == (t == 399)
    assert urgent == [t > 360 for t in range(400)]
    st = vec.states()
    assert all(s.timestep == 0 for s in st) and not obs[:, :, 25].any()
    for i in range(2):
        check_state(vec.mdp, st[i], obs[i].transpose(0, 2, 3, 1), monkeypatch)


def test_modern26_detects_the_2019_defect(monkeypatch):
    """The decoder check is not vacuous: Carroll's object-shadowing defect, applied to the 26
    channels, is detected."""
    mdp = make_mdp("asymmetric_advantages")
    pots, counters, floor = mdp.get_pot_locations(), mdp.get_counter_locations(), mdp.get_valid_player_positions()
    st = OvercookedState([PlayerState(floor[0], Direction.NORTH, _held("soup", floor[0])),
                          PlayerState(floor[-1], Direction.SOUTH, None)],
                         {pots[0]: _soup(pots[0], 3, 7), counters[0]: _held("onion", counters[0])}, timestep=5)
    x = np.stack(mdp.lossless_state_encoding(st)).astype(np.int64)
    check_state(mdp, st, x, monkeypatch)
    x[:, pots[0][0], pots[0][1], [18, 20]] = 0                     # the pot "looks empty" while a soup is held
    with pytest.raises(AssertionError):
        check_state(mdp, st, x, monkeypatch)
