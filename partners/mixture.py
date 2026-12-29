"""Partner-condition mixture for training (--partner-mix bc3).

MixedBCPartner wraps the pinned BC_train (partners.loading.CarrollBCPartner, purpose "train") and gives every
(environment, episode) one partner CONDITION, drawn uniformly at each episode start from its own random stream:

  normal    BC_train unchanged (CarrollBCAgent.act, identical actions and random draws)
  nocook    BC_train whose cooking INTERACTs are removed for the whole episode: empty-handed at an onion dispenser or
            at an onion on a counter, or holding an onion at the pot
  noserve   BC_train whose serving INTERACTs are removed for the whole episode: empty-handed at the dish dispenser or
            at a dish / soup on a counter, holding a dish at the pot, holding a soup at the serving window

Removal: BC_train's action distribution is computed exactly as CarrollBCAgent.act
(model probabilities, then the 2019 unstuck rule); at a masked state INTERACT gets probability 0 and the rest is
renormalized (uniform over the other five if nothing remains); one draw from BC_train's own stream.

Obstruction control, in masked conditions only; BC_train's own draw is still made, so its stream and history advance as usual:
  (1) an object it can no longer use (onion under nocook; dish or soup under noserve) is put down on the nearest free
      counter (where the ego can take it);
  (2) after YIELD_AFTER (2) consecutive masked states it walks to the park tile and stays YIELD_HOLD (8) steps instead
      of hovering at a station it cannot use. Park tile: the floor tile that is no access tile of the pot, dish
      dispenser, serving window or an onion dispenser, nearest the pot's access tile (Cramped Room: (2, 2)); refused if
      removing it disconnects the floor.

No within-episode switch: a condition holds for the whole episode. The wrapper keeps the firewall attributes of the
wrapped partner (kind carroll_bc, dataset bc_train, purpose train); spawn() (monitoring) returns a plain BC_train
partner. Episode labels for the episode log: "bc_train", "bc_train_nocook", "bc_train_noserve".
"""
from __future__ import annotations

import collections
from typing import Dict, List, Optional

import numpy as np

PARTNER_MIX_VERSION = "2026-11-17.1"
MIXES = {"bc3": ("normal", "nocook", "noserve")}
LABEL = {"normal": "bc_train", "nocook": "bc_train_nocook", "noserve": "bc_train_noserve"}
MIX_STREAM = 31                 # SeedSequence tag (partners 1, seats 2, self-play 13, replay 21)
YIELD_AFTER, YIELD_HOLD = 2, 8
STAY, INTERACT, N_ACT = 4, 5, 6


# ============================================================================================================ geometry
class Geometry:
    def __init__(self, mdp):
        from overcooked_ai_py.mdp.actions import Action, Direction
        self.mdp = mdp
        self.fset = set(tuple(p) for p in mdp.get_valid_player_positions())
        self.dirs = [tuple(d) for d in Direction.ALL_DIRECTIONS]
        self.dir_index = {d: Action.ACTION_TO_INDEX[d] for d in self.dirs}
        if Action.ACTION_TO_INDEX[Action.STAY] != STAY or Action.ACTION_TO_INDEX[Action.INTERACT] != INTERACT:
            raise RuntimeError("action indices differ from STAY = 4, INTERACT = 5")

        def stands(locs):
            return [((L[0] - d[0], L[1] - d[1]), d, tuple(L)) for L in locs for d in self.dirs
                    if (L[0] - d[0], L[1] - d[1]) in self.fset]
        self.stands = {"pot": stands(mdp.get_pot_locations()), "dish": stands(mdp.get_dish_dispenser_locations()),
                       "serve": stands(mdp.get_serving_locations()), "onion": stands(mdp.get_onion_dispenser_locations()),
                       "counter": stands(mdp.get_counter_locations())}
        access = {t for k in ("pot", "dish", "serve", "onion") for t, _, _ in self.stands[k]}
        cand = sorted(t for t in self.fset if t not in access)
        if not cand or not self.stands["pot"]:
            raise RuntimeError("no park tile (every floor tile is an access tile) or no pot")
        pot_tile = self.stands["pot"][0][0]
        cand.sort(key=lambda t: (abs(t[0] - pot_tile[0]) + abs(t[1] - pot_tile[1]), t))
        self.park = cand[0]
        if not self.connected(self.fset - {self.park}):
            raise RuntimeError(f"park tile {self.park} disconnects the floor")

    def connected(self, tiles) -> bool:
        tiles = set(tiles)
        if not tiles:
            return True
        start = next(iter(tiles))
        seen, q = {start}, collections.deque([start])
        while q:
            c = q.popleft()
            for d in self.dirs:
                nb = (c[0] + d[0], c[1] + d[1])
                if nb in tiles and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        return seen == tiles

    def step_toward(self, pos, block, goals) -> int:
        """First move of a shortest free path from pos to a goal tile (STAY if none or already there)."""
        if pos in goals:
            return STAY
        prev = {pos: None}
        q = collections.deque([pos])
        found = None
        while q:
            c = q.popleft()
            if c in goals:
                found = c
                break
            for d in self.dirs:
                nb = (c[0] + d[0], c[1] + d[1])
                if nb in self.fset and nb not in prev and nb not in block:
                    prev[nb] = (c, d)
                    q.append(nb)
        if found is None:
            return STAY
        c = found
        while prev[c][0] != pos:
            c = prev[c][0]
        return self.dir_index[prev[c][1]]


# ========================================================================================================== predicates
def _facing(mdp, st, s):
    pl = st.players[s]
    f = (pl.position[0] + pl.orientation[0], pl.position[1] + pl.orientation[1])
    held = None if pl.held_object is None else pl.held_object.name
    return f, mdp.get_terrain_type_at_pos(f), held


def cooking_interact(mdp, st, s: int) -> bool:
    """Would INTERACT by player s be a cooking action (onion pickup from a dispenser or a counter, or onion into a pot)?"""
    f, terr, held = _facing(mdp, st, s)
    if held is None and terr == "O":
        return True
    if held is None and terr == "X" and st.has_object(f) and st.get_object(f).name == "onion":
        return True
    return held == "onion" and terr == "P"


def serving_interact(mdp, st, s: int) -> bool:
    """Would INTERACT by player s be a serving action (module docstring)?"""
    f, terr, held = _facing(mdp, st, s)
    if held is None and terr == "D":
        return True
    if held is None and terr == "X" and st.has_object(f) and st.get_object(f).name in ("dish", "soup"):
        return True
    if held == "dish" and terr == "P":
        return True
    return held == "soup" and terr == "S"


PREDICATE = {"nocook": cooking_interact, "noserve": serving_interact}


def bc_act(ag, features: np.ndarray, pos_and_or, remove_interact: bool) -> int:
    """CarrollBCAgent.act step for step, with INTERACT removed when remove_interact (module docstring)."""
    p = ag.model.probs(features[None])[0]
    ag.entropy_sum += float(-(p * np.log(np.clip(p, 1e-12, None))).sum())
    ag.p_stay_sum += float(p[STAY])
    stuck, last_actions = ag._is_stuck(pos_and_or)
    if stuck:
        p = p.copy()
        p[list(set(last_actions))] = 0.0
        p = p / p.sum()
        ag.n_stuck += 1
    if remove_interact:
        p = p.copy()
        p[INTERACT] = 0.0
        tot = float(p.sum())
        if tot <= 0.0:
            p = np.ones(N_ACT)
            p[INTERACT] = 0.0
            p = p / p.sum()
        else:
            p = p / tot
    a = int(ag.rng.choice(N_ACT, p=p)) if ag.stochastic else int(p.argmax())
    ag.history = ag.history[1:] + [(pos_and_or, a)]
    ag.n_actions += 1
    return a


# ============================================================================================================ partner
class MixedBCPartner:
    """BC_train with one condition per (environment, episode) (module docstring)."""

    def __init__(self, base, mix: str, seed: int):
        if mix not in MIXES:
            raise ValueError(f"unknown partner mix {mix!r}; have {list(MIXES)}")
        if base.kind != "carroll_bc" or base.dataset != "bc_train":
            raise ValueError("MixedBCPartner wraps a BC_train CarrollBCPartner only")
        self.base, self.mix, self.conditions = base, mix, MIXES[mix]
        self.kind, self.dataset, self.purpose = base.kind, base.dataset, base.purpose
        self.num_envs, self.layout, self.memory = base.num_envs, base.layout, base.memory
        self.agents = base.agents
        self.mdp = base.featurizer.mdp
        self.geo = Geometry(self.mdp)
        self._rng = np.random.default_rng(np.random.SeedSequence([int(seed), MIX_STREAM]))
        n = self.num_envs
        self.cond = np.zeros(n, np.int64)
        self.run_masked = np.zeros(n, np.int64)
        self.hold_until = np.zeros(n, np.int64)
        self.t = np.zeros(n, np.int64)
        self.counts = {"masked": np.zeros(n, np.int64), "yield": np.zeros(n, np.int64), "drop": np.zeros(n, np.int64)}
        self.drawn = np.zeros(len(self.conditions), np.int64)      # episodes per condition so far

    # ---- the partners.loading interface ------------------------------------------------------------------------------
    def check_env(self, env) -> None:
        self.base.check_env(env)
        if env.mdp.terrain_mtx != self.mdp.terrain_mtx:
            raise ValueError("partner mdp does not match the environment")

    def spawn(self, num_envs: int, seed: int, purpose: str):
        """Monitoring partner: a plain BC_train (no condition)."""
        return self.base.spawn(num_envs=num_envs, seed=seed, purpose=purpose)

    def reset(self, mask: Optional[np.ndarray] = None) -> None:
        self.base.reset(mask)
        idx = np.arange(self.num_envs) if mask is None else np.flatnonzero(mask)
        for i in idx:                      # one draw per env, in env order
            c = int(self._rng.integers(len(self.conditions)))
            self.cond[i] = c
            self.drawn[c] += 1
            self.run_masked[i] = self.hold_until[i] = self.t[i] = 0
            for k in self.counts:
                self.counts[k][i] = 0

    def condition(self, i: int) -> str:
        return self.conditions[int(self.cond[i])]

    def episode_label(self, i: int) -> str:
        return LABEL[self.condition(i)]

    def episode_counts(self, i: int) -> Dict[str, int]:
        return {k: int(v[i]) for k, v in self.counts.items()}

    def _place_on_counter(self, st, s: int) -> int:
        me, other = tuple(st.players[s].position), tuple(st.players[1 - s].position)
        ori = tuple(st.players[s].orientation)
        free = [(t, d) for t, d, L in self.geo.stands["counter"] if not st.has_object(L)]
        for t, d in free:
            if me == t:
                return INTERACT if ori == d else self.geo.dir_index[d]
        tiles = {t for t, _ in free if t != other}
        return self.geo.step_toward(me, {other}, tiles) if tiles else STAY

    def act(self, obs_np, states, partner_seat, active=None) -> np.ndarray:
        if active is not None:
            raise ValueError("MixedBCPartner: 'active' (self-play envs) is not supported")
        assert len(states) == self.num_envs == len(partner_seat)
        out = np.full(self.num_envs, -1, dtype=np.int64)
        feat = self.base.featurizer
        for i, st in enumerate(states):
            s = int(partner_seat[i])
            c = self.condition(i)
            ag = self.agents[i][s]
            f = feat(st)
            if c == "normal":
                out[i] = ag.act(f[s], st.players[s].pos_and_or)        # CarrollBCAgent.act, unchanged
                self.t[i] += 1
                continue
            rm = PREDICATE[c](self.mdp, st, s)
            a = bc_act(ag, f[s], st.players[s].pos_and_or, rm)
            if rm:
                self.counts["masked"][i] += 1
                self.run_masked[i] += 1
            else:
                self.run_masked[i] = 0
            held = None if st.players[s].held_object is None else st.players[s].held_object.name
            unusable = (c == "nocook" and held == "onion") or (c == "noserve" and held in ("dish", "soup"))
            me, other = tuple(st.players[s].position), tuple(st.players[1 - s].position)
            if unusable:
                a = self._place_on_counter(st, s)
                self.counts["drop"][i] += 1
            elif self.t[i] < self.hold_until[i] or (rm and self.run_masked[i] >= YIELD_AFTER):
                if self.t[i] >= self.hold_until[i]:
                    self.hold_until[i] = self.t[i] + YIELD_HOLD
                a = self.geo.step_toward(me, {other}, {self.geo.park})
                self.counts["yield"][i] += 1
            out[i] = a
            self.t[i] += 1
        return out

    def describe(self) -> Dict:
        d = dict(self.base.describe())
        d["mix"] = {"name": self.mix, "conditions": list(self.conditions), "labels": [LABEL[c] for c in self.conditions],
                    "sampling": "uniform per (environment, episode), own stream SeedSequence([seed, 31])",
                    "within_episode_switch": False, "obstruction_control": {"yield_after": YIELD_AFTER,
                                                                            "yield_hold": YIELD_HOLD,
                                                                            "park_tile": list(self.geo.park)},
                    "version": PARTNER_MIX_VERSION}
        return d

    def state_dict(self) -> Dict:
        return {"mix_version": PARTNER_MIX_VERSION, "mix": self.mix, "base": self.base.state_dict(),
                "rng": self._rng.bit_generator.state, "cond": self.cond.copy(), "drawn": self.drawn.copy(),
                "run_masked": self.run_masked.copy(), "hold_until": self.hold_until.copy(), "t": self.t.copy(),
                "counts": {k: v.copy() for k, v in self.counts.items()}}

    def load_state_dict(self, d: Dict) -> None:
        if d.get("mix_version") != PARTNER_MIX_VERSION or d.get("mix") != self.mix:
            raise ValueError("partner-mix state does not match this partner")
        self.base.load_state_dict(d["base"])
        self._rng.bit_generator.state = d["rng"]
        self.cond, self.drawn = d["cond"].copy(), d["drawn"].copy()
        self.run_masked, self.hold_until, self.t = d["run_masked"].copy(), d["hold_until"].copy(), d["t"].copy()
        self.counts = {k: v.copy() for k, v in d["counts"].items()}
