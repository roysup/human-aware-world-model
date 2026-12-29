"""Vectorized Overcooked env wrapper.

step() returns, per env: the team sparse reward (delivery reward, the same for both
agents), the per-agent shaped (subgoal) rewards `shaped_r_by_agent` (onion into pot,
useful dish pickup, soup pickup), and the potential difference phi_s' - phi_s.

How these became training rewards in Carroll et al.:
  - 2019 paper code (human_aware_rl/baselines ppo2): sparse + factor * TEAM shaped
    reward (info['shaped_r'], one scalar summed over both players), with the factor
    annealed linearly to 0 (REW_SHAPING_HORIZON, e.g. 1e6 of 8e6 steps for PPO_BC
    on cramped_room).
  - later rllib reimplementation (overcooked_ai/src/human_aware_rl/rllib/rllib.py):
    sparse + factor * per-agent shaped reward (or the potential), also annealed.

This project's trainer (rssm.train_dreamer_online, --reward-shaping) uses the team
form without annealing: sparse + shaped[:, 0] + shaped[:, 1].

Terminal observation (as required by DreamerV3's replay): step() resets an env whose
episode ended before returning, so its returned observation is the next episode's start. Before that reset, the
terminal state (timestep = horizon) is encoded into `last_terminal_obs[i]` (same layout as one env's slice of
the returned observation, (2, C, H, W)) and kept as `last_terminal_states[i]`; `last_dones` marks which envs ended.
These are additive attributes: the return values of step() and reset(), the env states and every random draw are
unaffected by them, so callers that ignore them (PPO_BC, evaluation) see the same behavior (test T-ENV-1).
"""
from __future__ import annotations
import contextlib
import io
import os
import sys
import numpy as np

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.actions import Action


@contextlib.contextmanager
def _silence_stdout():
    devnull = open(os.devnull, "w")
    old = sys.stdout
    sys.stdout = devnull
    try:
        yield
    finally:
        sys.stdout = old
        devnull.close()


OBS_ENCODINGS = ("modern26", "carroll2019")
OBS_CHANNELS = {"modern26": 26, "carroll2019": 20}


class VectorizedOvercooked:
    def __init__(self, layout: str, num_envs: int = 30, horizon: int = 400,
                 old_dynamics: bool = True, obs_encoding: str = "modern26",
                 compute_potential: bool = True):
        """old_dynamics=True matches Carroll's published runs (cooking auto-starts at 3 items).

        obs_encoding  "modern26": modern overcooked_ai lossless_state_encoding (26 channels; the
                      common observation of PPO_BC, WM and HAWM). Its "urgency" channel is 1 when
                      fewer than 40 steps of THIS env's episode remain (horizon - timestep < 40);
                      "carroll2019": Carroll's original 20-channel encoding (carroll.encoding),
                      bit-identical to the 2019 code.
        compute_potential  compute phi_s' - phi_s every step (a motion-planner query; about a
                      quarter of the step time). PPO_BC does not use it."""
        if obs_encoding not in OBS_ENCODINGS:
            raise ValueError(f"obs_encoding must be one of {OBS_ENCODINGS}, got {obs_encoding!r}")
        if obs_encoding == "carroll2019" and not old_dynamics:
            raise ValueError("Carroll's encoding is defined for the 2019 dynamics (old_dynamics=True)")
        self.layout = layout
        self.num_envs = num_envs
        self.horizon = horizon
        self.old_dynamics = old_dynamics
        self.obs_encoding = obs_encoding
        self.compute_potential = compute_potential
        with _silence_stdout():
            self.mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=old_dynamics)
            self.envs = [OvercookedEnv.from_mdp(self.mdp, horizon=horizon) for _ in range(num_envs)]
            for e in self.envs:
                e.reset()
        sample = self._encode(self.envs[0])  # (2, H, W, C)
        self.obs_shape = (sample.shape[1], sample.shape[2], sample.shape[3])
        self.channels = sample.shape[3]
        self.height = sample.shape[1]
        self.width = sample.shape[2]
        self.num_actions = Action.NUM_ACTIONS  # 6
        # Terminal observation of the last step(): valid where last_dones is True.
        self.last_dones = np.zeros(num_envs, dtype=bool)
        self.last_terminal_obs = np.zeros((num_envs, 2, self.channels, self.height, self.width), dtype=np.float32)
        self.last_terminal_states = [None] * num_envs

    def _encode(self, env) -> np.ndarray:
        if self.obs_encoding == "carroll2019":
            from carroll.encoding import lossless_state_encoding_2019
            return lossless_state_encoding_2019(self.mdp, env.state).astype(np.float32)  # (2, H, W, 20)
        # Urgency from the episode's own horizon (the library default assumes 400).
        feats = self.mdp.lossless_state_encoding(env.state, horizon=self.horizon)  # tuple of 2 (H,W,C)
        return np.stack(feats, axis=0).astype(np.float32)

    def _encode_one(self, env) -> np.ndarray:
        """One env's observation in the layout of _encode_all: (2, C, H, W)."""
        return np.transpose(self._encode(env), (0, 3, 1, 2))

    def _encode_all(self) -> np.ndarray:
        out = np.stack([self._encode(e) for e in self.envs], axis=0)  # (N, 2, H, W, C)
        return np.transpose(out, (0, 1, 4, 2, 3))  # (N, 2, C, H, W)

    def states(self) -> list:
        """Current OvercookedState of every env (for state-based partners).

        Consistent with the last observation returned by reset()/step(): after a
        done step the env has already been reset, so this is the next episode's
        start state, exactly as encoded in the returned next_obs.
        """
        return [e.state for e in self.envs]

    def reset(self) -> np.ndarray:
        with _silence_stdout():
            for e in self.envs:
                e.reset()
            return self._encode_all()

    def step(self, actions: np.ndarray):
        """actions: (N_ENVS, 2) int array of action indices.

        Returns:
            next_obs:    (N, 2, C, H, W) float32
            team_sparse: (N,) float32   — scalar team sparse reward per env step.
            shaped:      (N, 2) float32 — per-agent sub-goal shaping rewards.
            potential:   (N,) float32   — phi_s_prime - phi_s, also returned for analysis.
            dones:       (N,) bool

        Both shaping signals are returned so the trainer can choose which one to use
        (Carroll's run_experiments.sh uses use_phi=False, i.e. shaped_r_by_agent).
        """
        team_sparse = np.zeros(self.num_envs, dtype=np.float32)
        shaped = np.zeros((self.num_envs, 2), dtype=np.float32)
        potential = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        # Per-seat delivery reward of this step (who delivered), for evaluation only.
        # Kept as an attribute so the 5-tuple return signature is unchanged.
        self.last_sparse_by_agent = np.zeros((self.num_envs, 2), dtype=np.float32)
        self.last_dones = np.zeros(self.num_envs, dtype=bool)
        with _silence_stdout():
            for i, env in enumerate(self.envs):
                a0 = Action.ALL_ACTIONS[int(actions[i, 0])]
                a1 = Action.ALL_ACTIONS[int(actions[i, 1])]
                _, sparse_team, done, info = env.step((a0, a1), display_phi=self.compute_potential)
                team_sparse[i] = sparse_team
                shaped[i] = info["shaped_r_by_agent"]
                self.last_sparse_by_agent[i] = info["sparse_r_by_agent"]
                if info.get("phi_s_prime") is not None and info.get("phi_s") is not None:
                    potential[i] = info["phi_s_prime"] - info["phi_s"]
                dones[i] = done
                if done:
                    # Keep the terminal observation before the reset discards it (encoding reads the
                    # state only; it changes neither the env nor any random stream).
                    self.last_terminal_obs[i] = self._encode_one(env)
                    self.last_terminal_states[i] = env.state
                    self.last_dones[i] = True
                    env.reset()
            return self._encode_all(), team_sparse, shaped, potential, dones
