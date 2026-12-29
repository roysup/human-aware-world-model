"""Carroll et al. (2019) hand-crafted BC state features, ported to modern overcooked_ai.

Port of `OvercookedGridworld.featurize_state` from the pinned 2019
overcooked_ai (commit 6eaceb0, overcooked_mdp.py:1077-1159), operating on
modern `OvercookedState` objects so the same function featurizes both the
human data and the live training/evaluation environment.

Two modes
---------
mode="2019"       Bit-for-bit reproduction of the released 2019 code, including
                  its defects. 62 dims. Verified against the original code on
                  all 19,190 states x 2 players of the 16 paper games
                  (`python -m human_proxy.features --verify`).

mode="corrected"  The intended representation. 64 dims. Fixes the three
                  defects found in the 2019 code (listed in docs/DETAILS.md):
                  D1  `facing_empty_counter` was never emitted: the loop compared an
                      int direction index with a tuple orientation (and recorded the
                      player's own position instead of the adjacent one).
                      -> emitted per player (+1 dim each, +2 total).
                  D2  Player 1's view used player 0's absolute position.
                      -> uses player 1's own position.
                  D3  Closest 1-onion / 2-onion pot features were always (0, 0):
                      the code read keys "one_onion"/"two_onion" but get_pot_states
                      produced "1_items"/"2_items".
                      -> partially filled pots are reported.

Layout of one player's block (29 dims in "2019", 30 in "corrected"):
    orientation one-hot (N, S, E, W)                         4
    held object one-hot (onion, soup, dish)                  3
    (dx, dy) to closest: onion source, empty pot, 1-onion pot, 2-onion pot,
        cooking pot, ready pot, dish source, counter soup, serving    18
    wall flags for N, S, E, W neighbors                       4
    [corrected only] facing an empty counter                 1
Full vector for player i:  [block_i, block_other, pos_other - pos_i, abs_pos_i]
("closest" = lowest motion-planner cost to reach and interact, as in 2019;
deltas are closest_pos - own_pos; (0, 0) if no such object or if already holding it.)
"""
from __future__ import annotations

import json
from typing import Tuple

import numpy as np

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState
from overcooked_ai_py.planning.planners import MotionPlanner

MODES = ("2019", "corrected")
FEATURE_DIM = {"2019": 62, "corrected": 64}
_OBJ_IDX = {"onion": 0, "soup": 1, "dish": 2}


class CarrollFeaturizer:
    """Holds the per-layout motion planner (built once; cheap for cramped_room)."""

    def __init__(self, mdp: OvercookedGridworld, mode: str = "corrected"):
        assert mode in MODES, mode
        self.mdp = mdp
        self.mode = mode
        self.dim = FEATURE_DIM[mode]
        # 2019: MediumLevelPlanner(mdp, NO_COUNTERS_PARAMS).mp == MotionPlanner(mdp, counter_goals=[])
        self.mp = MotionPlanner(mdp, counter_goals=[])
        self._onion_src = list(mdp.get_onion_dispenser_locations())
        self._dish_src = list(mdp.get_dish_dispenser_locations())
        self._serving = list(mdp.get_serving_locations())
        self._pots = list(mdp.get_pot_locations())
        self._counters = set(mdp.get_counter_locations())

    # ------------------------------------------------------------------
    def _closest_delta(self, player, locations):
        if not locations:
            return (0, 0)
        _, closest = self.mp.min_cost_to_feature(player.pos_and_or, locations, with_argmin=True)
        if closest is None:
            return (0, 0)
        return (closest[0] - player.position[0], closest[1] - player.position[1])

    def _pot_states(self, state: OvercookedState):
        empty, one, two, cooking, ready = [], [], [], [], []
        for pos in self._pots:
            if not state.has_object(pos):
                empty.append(pos)
                continue
            soup = state.get_object(pos)
            n = len(soup.ingredients)
            if soup.is_ready:
                ready.append(pos)
            elif n >= 3:
                cooking.append(pos)       # old dynamics: 3 onions => cooking
            elif n == 2:
                two.append(pos)
            elif n == 1:
                one.append(pos)
        if self.mode == "2019":
            one, two = [], []             # D3: dead keys in the 2019 code
        return empty, one, two, cooking, ready

    def _counter_objects(self, state: OvercookedState):
        out = {"onion": [], "dish": [], "soup": []}
        for obj in state.objects.values():
            if obj.position in self._counters and obj.name in out:
                out[obj.name].append(obj.position)
        return out

    def _player_block(self, state, player, pots, counter_objs):
        empty, one, two, cooking, ready = pots
        f = []
        f.extend(np.eye(4)[Direction.DIRECTION_TO_INDEX[player.orientation]])
        held = player.held_object.name if player.held_object is not None else None
        objs = np.zeros(3)
        if held is not None:
            objs[_OBJ_IDX[held]] = 1
        f.extend(objs)
        f.extend((0, 0) if held == "onion" else
                 self._closest_delta(player, self._onion_src + counter_objs["onion"]))
        f.extend(self._closest_delta(player, empty))
        f.extend(self._closest_delta(player, one))
        f.extend(self._closest_delta(player, two))
        f.extend(self._closest_delta(player, cooking))
        f.extend(self._closest_delta(player, ready))
        f.extend((0, 0) if held == "dish" else
                 self._closest_delta(player, self._dish_src + counter_objs["dish"]))
        f.extend((0, 0) if held == "soup" else self._closest_delta(player, counter_objs["soup"]))
        f.extend(self._closest_delta(player, self._serving))
        for d in Direction.ALL_DIRECTIONS:
            adj = Action.move_in_direction(player.position, d)
            f.append(0 if self.mdp.get_terrain_type_at_pos(adj) == " " else 1)
        if self.mode == "corrected":   # D1
            facing = Action.move_in_direction(player.position, player.orientation)
            f.append(1 if (self.mdp.get_terrain_type_at_pos(facing) == "X"
                           and not state.has_object(facing)) else 0)
        return np.asarray(f, dtype=np.float32)

    def __call__(self, state: OvercookedState) -> Tuple[np.ndarray, np.ndarray]:
        pots = self._pot_states(state)
        counter_objs = self._counter_objects(state)
        p0, p1 = state.players
        b0 = self._player_block(state, p0, pots, counter_objs)
        b1 = self._player_block(state, p1, pots, counter_objs)
        rel_10 = np.asarray([p1.position[0] - p0.position[0], p1.position[1] - p0.position[1]], np.float32)
        abs_0 = np.asarray(p0.position, np.float32)
        abs_1 = np.asarray(p0.position if self.mode == "2019" else p1.position, np.float32)  # D2
        f0 = np.concatenate([b0, b1, rel_10, abs_0])
        f1 = np.concatenate([b1, b0, -rel_10, abs_1])
        assert f0.shape[0] == self.dim, (f0.shape, self.dim)
        return f0, f1


def state_from_json(s: str) -> OvercookedState:
    return OvercookedState.from_dict(json.loads(s))


def featurize_frozen(df, featurizer: CarrollFeaturizer) -> np.ndarray:
    """(N, 2, D) features for every row of the frozen dataset (row order kept)."""
    out = np.empty((len(df), 2, featurizer.dim), dtype=np.float32)
    for i, s in enumerate(df.state_json):
        out[i, 0], out[i, 1] = featurizer(state_from_json(s))
    return out


def make_mdp(layout: str = "cramped_room") -> OvercookedGridworld:
    return OvercookedGridworld.from_layout_name(layout, old_dynamics=True)


# ----------------------------------------------------------------------
def verify(layout: str = "cramped_room"):
    """Check mode="2019" against the original 2019 featurizer output, exactly (one layout)."""
    import pandas as pd
    from . import paths
    from .freeze_split import check_layout

    df, _ = check_layout(layout)
    ref = np.load(paths.feature_reference(layout))
    mdp = make_mdp(layout)
    # Reference rows are ordered (train sessions sorted, then proxy sessions sorted), t ascending.
    order = []
    for sess, t in zip(ref["session"], ref["t"]):
        order.append((int(sess), int(t)))
    df_idx = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(df.session, df.t))}
    rows = df.iloc[[df_idx[k] for k in order]]
    f19 = featurize_frozen(rows, CarrollFeaturizer(mdp, "2019"))
    diff = np.abs(f19 - ref["features"])
    print(f"[features] mode=2019 vs original 2019 code: {diff.size} values, "
          f"max |diff| = {diff.max():.3g}, mismatching values = {(diff > 0).sum()}")
    assert diff.max() == 0, "2019-compatible featurizer does not match the original"

    fc = featurize_frozen(rows, CarrollFeaturizer(mdp, "corrected"))
    print(f"[features] mode=corrected: shape {fc.shape}")
    # corrected must equal 2019 on every dimension untouched by D1-D3
    blk19 = list(range(0, 11)) + list(range(15, 29))          # per-player dims not touched by D3
    for pl in (0, 1):
        a = f19[:, pl]
        c = fc[:, pl]
        same = (np.array_equal(c[:, blk19], a[:, blk19])
                and np.array_equal(c[:, [30 + i for i in blk19]], a[:, [29 + i for i in blk19]])
                and np.array_equal(c[:, 60:62], a[:, 58:60]))
        print(f"[features] player {pl}: corrected == 2019 on all untouched dims: {same}")
        assert same
        assert np.array_equal(c[:, 62:64], a[:, 60:62]) == (pl == 0)  # D2 only changes player 1
    nz = lambda x: int((x != 0).any(axis=1).sum())
    print(f"[features] D3 partial-pot features non-zero in {nz(fc[:, 0, 11:15])} / {len(fc)} states "
          f"(2019: {nz(f19[:, 0, 11:15])})")
    print(f"[features] D1 facing-empty-counter = 1 in {int(fc[:, 0, 29].sum())} (p0) and "
          f"{int(fc[:, 1, 29].sum())} (p1) states")
    print(f"[features] counter-soup features non-zero in {nz(fc[:, 0, 21:23])} states")
    return True


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--layout", default="cramped_room")
    a = p.parse_args()
    if a.verify:
        verify(a.layout)
