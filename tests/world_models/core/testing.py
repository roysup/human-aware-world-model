"""Test doubles for the collector / replay tests (no model files, no checkpoints, no H_proxy data).

ScriptedPolicy      ego policy of the CollectorV3 interface whose action and latent entry are fixed functions of
                    (observation, steps since is_first), so a stored step can be checked against its own observation.
ScriptedCookPartner partner of the partners.loading interface that cooks and delivers soups by shortest paths
                    (overcooked_ai MediumLevelActionManager, built in memory, never saved), so episodes contain
                    sparse and shaped rewards.
"""
from __future__ import annotations

import contextlib
import io
import zlib
from typing import Dict, Optional, Sequence

import numpy as np

NUM_ACTIONS = 6
_STAY = 4


def obs_key(obs: np.ndarray, t: int) -> int:
    """32-bit key of an observation (as stored: uint8) and the step since is_first."""
    o = np.asarray(obs)
    u8 = o.astype(np.uint8)
    if not np.array_equal(u8, o):
        raise ValueError("observation is not integer-valued")
    return zlib.crc32(u8.tobytes() + int(t).to_bytes(4, "little"))


class ScriptedPolicy:
    """action_t = f(obs_t, t); entry_t = g(obs_t, t) with deter in (-1, 1) and stoch class indices.

    lag=1 is a deliberately wrong variant (negative control): the action is computed from the PREVIOUS observation."""

    def __init__(self, num_envs: int, deter: int = 8, stoch: int = 4, classes: int = 4, lag: int = 0):
        self.num_envs, self.deter, self.stoch, self.classes, self.lag = num_envs, deter, stoch, classes, lag
        self.t = np.zeros(num_envs, dtype=np.int64)
        self.prev_obs = [None] * num_envs
        self.recorded = []                    # (env_idx, ego, partner) per record_actions call
        self.calls = 0

    @staticmethod
    def action_of(obs: np.ndarray, t: int) -> int:
        return obs_key(obs, t) % NUM_ACTIONS

    def entry_of(self, obs: np.ndarray, t: int):
        k = obs_key(obs, t)
        deter = np.sin(k % 100003 + np.arange(self.deter, dtype=np.float64) * 0.7) * 0.999
        stoch = (k >> np.arange(self.stoch)) % self.classes
        return deter.astype(np.float32), stoch.astype(np.int64)

    def act(self, obs, is_first, env_idx):
        self.calls += 1
        n = len(env_idx)
        acts = np.zeros(n, dtype=np.int64)
        deter = np.zeros((n, self.deter), np.float32)
        stoch = np.zeros((n, self.stoch), np.int64)
        for j, e in enumerate(np.asarray(env_idx).tolist()):
            if is_first[j]:
                self.t[e] = 0
                self.prev_obs[e] = None
            else:
                self.t[e] += 1
            src = obs[j] if (self.lag == 0 or self.prev_obs[e] is None) else self.prev_obs[e]
            acts[j] = self.action_of(src, int(self.t[e]))
            deter[j], stoch[j] = self.entry_of(obs[j], int(self.t[e]))
            self.prev_obs[e] = np.array(obs[j])
        return acts, {"deter": deter, "stoch": stoch}

    def record_actions(self, env_idx, ego_action, partner_action):
        self.recorded.append((np.array(env_idx), np.array(ego_action), np.array(partner_action)))


def encode_state(env, state) -> np.ndarray:
    """The observation overcooked.environment returns for `state`, computed from the MDP directly: (2, C, H, W) float32."""
    if env.obs_encoding == "carroll2019":
        from overcooked.encoding import lossless_state_encoding_2019
        x = lossless_state_encoding_2019(env.mdp, state).astype(np.float32)
    else:
        x = np.stack(env.mdp.lossless_state_encoding(state, horizon=env.horizon), axis=0).astype(np.float32)
    return np.transpose(x, (0, 3, 1, 2))


def transition(env, state, joint):
    """(next_state, sparse team reward, shaped rewards by agent) of a joint action (two indices), by the MDP."""
    from overcooked_ai_py.mdp.actions import Action
    with contextlib.redirect_stdout(io.StringIO()):
        nxt, info = env.mdp.get_state_transition(
            state, (Action.ALL_ACTIONS[int(joint[0])], Action.ALL_ACTIONS[int(joint[1])]))
    return nxt, float(sum(info["sparse_reward_by_agent"])), np.asarray(info["shaped_reward_by_agent"], np.float32)


def log_env_steps(env):
    """Wrap env.step of one VectorizedOvercooked instance (test only) to record, per call: the states before the step
    (deep copies), the joint action, the returned rewards and dones, and the terminal states of the ended episodes."""
    import copy
    orig = env.step
    log = []

    def step(joint):
        before = [copy.deepcopy(s) for s in env.states()]
        out = orig(joint)
        log.append({"before": before, "joint": np.array(joint), "sparse": out[1].copy(), "shaped": out[2].copy(),
                    "dones": out[4].copy(),
                    "term": {int(i): copy.deepcopy(env.last_terminal_states[i]) for i in np.flatnonzero(out[4])}})
        return out
    env.step = step
    return log


def stream_truth(log, i: int):
    """Per stored step of env i (in stream order), from the env log alone: the state the step's observation shows and
    the joint action executed from it (None at the terminal step)."""
    rows = []
    for r in log:
        rows.append((r["before"][i], r["joint"][i]))
        if r["dones"][i]:
            rows.append((r["term"][i], None))
    return rows


_MLAM_CACHE: Dict[str, object] = {}


def _mlam(layout: str, mdp):
    if layout not in _MLAM_CACHE:
        from overcooked_ai_py.planning.planners import MediumLevelActionManager, NO_COUNTERS_PARAMS
        with contextlib.redirect_stdout(io.StringIO()):
            _MLAM_CACHE[layout] = MediumLevelActionManager(mdp, NO_COUNTERS_PARAMS)   # in memory only
    return _MLAM_CACHE[layout]


class ScriptedCookPartner:
    """Partner (partners.loading interface): onion -> pot (x3), dish -> soup -> serve, by shortest paths; when its
    position and orientation do not change after a move it takes a random action (seeded) to get unstuck."""

    kind = "scripted_cook"
    dataset = "none"
    purpose = "test"

    def __init__(self, layout: str, num_envs: int, seed: int = 0):
        self.layout, self.num_envs = layout, num_envs
        self.rng = np.random.default_rng(seed)
        self.mdp = None
        self.last = [None] * num_envs

    def check_env(self, env) -> None:
        self.mdp = env.mdp
        _mlam(self.layout, self.mdp)

    def reset(self, mask: Optional[np.ndarray] = None) -> None:
        for i in range(self.num_envs):
            if mask is None or mask[i]:
                self.last[i] = None

    def _goals(self, state, p):
        mdp, mlam = self.mdp, _mlam(self.layout, self.mdp)
        player = state.players[p]
        pots = mdp.get_pot_states(state)
        counters = mdp.get_counter_objects_dict(state, list(mdp.terrain_pos_dict["X"]))
        if not player.has_object():
            soup_on = mdp.get_ready_pots(pots) + mdp.get_cooking_pots(pots) + mdp.get_full_pots(pots)
            return mlam.pickup_dish_actions(counters) if soup_on else mlam.pickup_onion_actions(counters)
        name = player.get_object().name
        if name == "onion":
            return mlam.put_onion_in_pot_actions(pots)
        if name == "dish":
            return mlam.pickup_soup_with_dish_actions(pots, only_nearly_ready=False)
        return mlam.deliver_soup_actions()

    def _action(self, i: int, state, p: int) -> int:
        from overcooked_ai_py.mdp.actions import Action
        player = state.players[p]
        start = (player.position, player.orientation)
        if self.last[i] is not None and self.last[i][0] == start and self.last[i][1] not in (_STAY, 5):
            a = int(self.rng.integers(NUM_ACTIONS))
        else:
            mp = _mlam(self.layout, self.mdp).motion_planner
            best = None
            for g in self._goals(state, p):
                if not mp.is_valid_motion_start_goal_pair(start, g):
                    continue
                plan, _, cost = mp.get_plan(start, g)
                if best is None or cost < best[0]:
                    best = (cost, plan)
            a = _STAY if best is None else Action.ACTION_TO_INDEX[best[1][0]]
        self.last[i] = (start, a)
        return a

    def act(self, obs_np, states: Sequence, partner_seat: np.ndarray) -> np.ndarray:
        return np.array([self._action(i, states[i], int(partner_seat[i])) for i in range(self.num_envs)], np.int64)

    def state_dict(self) -> Dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, d: Dict) -> None:
        self.rng.bit_generator.state = d["rng"]
        self.last = [None] * self.num_envs
