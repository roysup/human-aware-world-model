"""CollectorV3: DreamerV3's data model for Overcooked.

Reference: embodied/core/driver.py:56-83 and dreamerv3/agent.py:137-240 of DreamerV3 at e3f0224.

What one stored step means (DV3 driver: trans = {**obs, **acts, **outs})
  obs_t        observation at step t, from the ego seat (the encoding is ego-centric)
  reward_t     INCOMING reward: the reward of the transition (obs_{t-1}, a_{t-1}) -> obs_t; 0 at is_first.
               Stored as its parts: sparse (team delivery reward) and shaped (team: both agents' subgoal rewards;
               ego: the ego's own); the trainer composes sparse + coef * shaped
  a_t          ego and partner actions chosen AFTER observing obs_t and executed from obs_t
  entry_t      the policy's latent entry (posterior deter, stoch) after observing obs_t (DV3 policy outs, replay_context)
  is_first / is_last / is_terminal   DV3 flags; is_terminal is always False (Overcooked ends by time limit)

Episode boundary. VectorizedOvercooked resets an env inside step(); its terminal observation is kept in
env.last_terminal_obs (env_utils.py). For an env whose episode ended, the collector stores, in the
same call:
  1. the last executed step t = H - 1 (obs_{H-1}, its incoming reward, the executed actions);
  2. the terminal step t = H: obs_H (the terminal observation), reward_H (the reward of the last action), is_last = True;
     the policy is applied to obs_H for its latent entry (DV3 computes outs for every observation); its actions are not
     executed and stored as 0 with act_valid = False (DV3 driver masks the actions of is_last steps);
and at the next call the reset step t = 0 of the new episode (is_first = True, reward 0). A 400-step episode therefore
stores 401 steps: obs_0 .. obs_400.

Ego seats, the partner interface, the partner firewall (only a BC_train partner built for training is accepted),
episode ids and per-episode records follow the repository's earlier online collector. The training partner is always
the pinned BC_train (or a partner mixture from rssm.partner_mix); a self-play partner is refused. The per-episode
record keeps the columns partner ("bc_train", or with rssm.partner_mix the episode's condition label) and
self_play_p (always 0.0).

Policy interface (any object with these two methods, e.g. the DreamerV3 RSSM policy):
  act(obs (n, C, H, W) float32, is_first (n,) bool, env_idx (n,) int64)
      -> (ego_action (n,) int64, {"deter": (n, D) float, "stoch": (n, S) int class indices})
      Resets its per-env carry where is_first; otherwise continues from it (prevact = the joint action recorded last).
  record_actions(env_idx (n,), ego_action (n,), partner_action (n,))
      The executed joint action of those envs (the next RSSM action input).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

COLLECTOR_V3_VERSION = "2026-11-05.1"
# Same values as rssm/train_common.py; test_collector_v3 checks they are identical.
REWARD_SHAPING_MODES = ("team", "ego")
EPISODE_EVENTS = ("potting_onion", "onion_pickup", "dish_pickup", "useful_dish_pickup", "soup_pickup",
                  "soup_delivery", "onion_drop", "dish_drop", "soup_drop")


class CollectorV3:
    """Drives a VectorizedOvercooked with a pluggable ego policy and a partner (rssm.partners) and writes DreamerV3
    steps (module docstring) into a ReplayV3 with one stream per environment."""

    def __init__(self, layout: str, partner, policy, num_envs: int, horizon: int, *, initial_ep_id: int = 0,
                 ego_seat_mode="random", seat_seed: int = 0, reward_shaping: str = "team",
                 obs_encoding: str = "modern26"):
        from env_utils import VectorizedOvercooked
        if reward_shaping not in REWARD_SHAPING_MODES:
            raise ValueError(f"reward_shaping must be one of {REWARD_SHAPING_MODES}; got {reward_shaping!r}")
        self.reward_shaping = reward_shaping
        from rssm.partners import SEAT_STREAM
        self.env = VectorizedOvercooked(layout, num_envs=num_envs, horizon=horizon, old_dynamics=True,
                                        obs_encoding=obs_encoding, compute_potential=False)
        if getattr(partner, "num_envs", num_envs) != num_envs:
            raise ValueError(f"partner built for {partner.num_envs} envs, collector has {num_envs}")
        # Firewall, defense in depth: the training partner must be BC_train built for training.
        if partner.kind == "carroll_bc" and (partner.dataset != "bc_train" or partner.purpose != "train"):
            raise RuntimeError(f"training partner must be a BC_train model built for purpose='train'; "
                               f"got dataset={partner.dataset!r}, purpose={partner.purpose!r}")
        partner.check_env(self.env)
        self.partner = partner
        self.policy = policy
        self.num_envs = int(num_envs)
        self.horizon = int(horizon)
        self.obs_encoding = obs_encoding

        self.ep_ids = np.arange(num_envs, dtype=np.int64) + initial_ep_id
        self.next_global_ep = initial_ep_id + num_envs
        self.ep_steps = np.zeros(num_envs, dtype=np.int64)
        # Incoming reward of the step about to be stored (0 at is_first).
        self.in_sparse = np.zeros(num_envs, dtype=np.float32)
        self.in_shaped = np.zeros(num_envs, dtype=np.float32)

        if ego_seat_mode not in ("random", "carroll", 0, 1):
            raise ValueError(f"ego_seat_mode must be 'random', 'carroll', 0 or 1; got {ego_seat_mode!r}")
        self.ego_seat_mode = ego_seat_mode
        self._seat_rng = np.random.default_rng(np.random.SeedSequence([int(seat_seed), SEAT_STREAM]))
        from carroll.seats import CarrollSeatSequence
        self._carroll_seats = CarrollSeatSequence()
        self.ego_seat = self._draw_seats(num_envs)
        self.seat_counts = np.bincount(self.ego_seat, minlength=2).astype(np.int64)
        self.episode_seat = {int(e): int(s) for e, s in zip(self.ep_ids, self.ego_seat)}

        self.obs_np = self.env.reset()  # (N, 2, C, H, W)
        self.partner.reset()
        if getattr(partner, "self_play", False):
            raise ValueError("CollectorV3: self-play partners were removed on 12 Nov 2026 (Stage 9 trains with BC_train)")
        self._ep_stats = [e.game_stats for e in self.env.envs]
        self.env_steps = 0          # executed env transitions (all envs)
        self.stored_steps = 0       # steps written to the replay (incl. terminal steps)

    def _draw_seats(self, n: int) -> np.ndarray:
        if self.ego_seat_mode == "random":
            return self._seat_rng.integers(0, 2, size=n).astype(np.int64)
        if self.ego_seat_mode == "carroll":
            if n != self.num_envs:
                raise RuntimeError("Carroll seats need all environments to start episodes together")
            return np.full(n, self._carroll_seats.next(), dtype=np.int64)
        return np.full(n, int(self.ego_seat_mode), dtype=np.int64)

    # ---- resumable state (episode boundaries only) -------------------------------------------------------------------
    def state_dict(self) -> Dict:
        if self.ep_steps.any():
            raise RuntimeError("collector state can only be saved at an episode boundary")
        d = {"version": COLLECTOR_V3_VERSION, "ep_ids": self.ep_ids.copy(), "next_global_ep": int(self.next_global_ep),
             "ego_seat": self.ego_seat.copy(), "seat_counts": self.seat_counts.copy(),
             "episode_seat": dict(self.episode_seat), "seat_rng": self._seat_rng.bit_generator.state,
             "carroll_seats": self._carroll_seats.state_dict(), "partner": self.partner.state_dict(),
             "env_steps": int(self.env_steps), "stored_steps": int(self.stored_steps)}
        return d

    def load_state_dict(self, d: Dict) -> None:
        if d.get("version") != COLLECTOR_V3_VERSION:
            raise ValueError(f"collector state version {d.get('version')!r} != {COLLECTOR_V3_VERSION!r}")
        self.ep_ids = d["ep_ids"].copy(); self.next_global_ep = int(d["next_global_ep"])
        self.ego_seat = d["ego_seat"].copy(); self.seat_counts = d["seat_counts"].copy()
        self.episode_seat = dict(d["episode_seat"])
        self._seat_rng.bit_generator.state = d["seat_rng"]
        self._carroll_seats.load_state_dict(d["carroll_seats"])
        self.partner.load_state_dict(d["partner"])
        self.env_steps = int(d["env_steps"]); self.stored_steps = int(d["stored_steps"])
        self.in_sparse[:] = 0.0; self.in_shaped[:] = 0.0

    # ---- one step of every env ------------------------------------------------------------------------------------------
    def step(self, replay) -> Dict:
        """Act in every env once, store step t of every env and the terminal step of every env whose episode ended."""
        N = self.num_envs
        idx = np.arange(N)
        ego = self.ego_seat.copy()
        pseat = 1 - ego
        obs_ego = np.ascontiguousarray(self.obs_np[idx, ego])          # (N, C, H, W) float32
        is_first = self.ep_steps == 0

        # Ego first, then partner.
        ego_a, entry = self.policy.act(obs_ego, is_first, idx)
        ego_a = np.asarray(ego_a, dtype=np.int64)
        partner_a = np.asarray(self.partner.act(self.obs_np, self.env.states(), pseat), dtype=np.int64)
        joint = np.empty((N, 2), dtype=np.int64)
        joint[idx, ego] = ego_a
        joint[idx, pseat] = partner_a
        next_obs, sparse, shaped, _, dones = self.env.step(joint)
        self.env_steps += N
        shaped_train = shaped.sum(axis=1) if self.reward_shaping == "team" else shaped[idx, ego]

        replay.add({"obs": obs_ego, "sparse": self.in_sparse, "shaped": self.in_shaped, "is_first": is_first,
                    "is_last": np.zeros(N, bool), "is_terminal": np.zeros(N, bool), "ego_action": ego_a,
                    "partner_action": partner_a, "act_valid": np.ones(N, bool), "ego_seat": ego,
                    "ep_id": self.ep_ids, "ep_step": self.ep_steps,
                    "deter": entry["deter"], "stoch": entry["stoch"]}, idx)
        self.stored_steps += N
        self.policy.record_actions(idx, ego_a, partner_a)
        self.in_sparse = sparse.astype(np.float32).copy()
        self.in_shaped = shaped_train.astype(np.float32).copy()
        self.ep_steps += 1

        episodes = []
        d = np.flatnonzero(dones)
        if len(d):
            if not (np.all(self.ep_steps[d] == self.horizon) and np.all(self.env.last_dones == dones)):
                raise RuntimeError("episode end does not match the horizon or the env's terminal record")
            term_obs = np.ascontiguousarray(self.env.last_terminal_obs[d, ego[d]])
            _, t_entry = self.policy.act(term_obs, np.zeros(len(d), bool), d)   # its action is never executed
            zeros = np.zeros(len(d), np.int64)
            replay.add({"obs": term_obs, "sparse": self.in_sparse[d], "shaped": self.in_shaped[d],
                        "is_first": np.zeros(len(d), bool), "is_last": np.ones(len(d), bool),
                        "is_terminal": np.zeros(len(d), bool), "ego_action": zeros, "partner_action": zeros,
                        "act_valid": np.zeros(len(d), bool), "ego_seat": ego[d], "ep_id": self.ep_ids[d],
                        "ep_step": self.ep_steps[d], "deter": t_entry["deter"], "stoch": t_entry["stoch"]}, d)
            self.stored_steps += len(d)
            for i in d:
                episodes.append(self._episode_record(int(i), self._ep_stats[i]))
                self._ep_stats[i] = self.env.envs[i].game_stats
            for i in d:
                self.ep_ids[i] = self.next_global_ep
                self.next_global_ep += 1
            if self.ego_seat_mode == "carroll" and len(d) != N:
                raise RuntimeError("Carroll seats: environments ended their episodes at different steps")
            self.ego_seat[d] = self._draw_seats(len(d))
            self.seat_counts += np.bincount(self.ego_seat[d], minlength=2)
            for i in d:
                self.episode_seat[int(self.ep_ids[i])] = int(self.ego_seat[i])
            self.partner.reset(dones)
            self.ep_steps[d] = 0
            self.in_sparse[d] = 0.0
            self.in_shaped[d] = 0.0
        self.obs_np = next_obs
        return {"sparse_total": float(sparse.sum()), "n_deliveries": int((sparse > 0).sum()),
                "n_dones": int(len(d)), "episodes": episodes, "stored": N + len(d)}

    def _episode_record(self, i: int, gs: Dict) -> Dict:
        """One finished episode of env i (per-episode log record)."""
        ep = int(self.ep_ids[i])
        seat = int(self.episode_seat.get(ep, int(self.ego_seat[i])))
        rec = {"ep_id": ep, "env": i, "ego_seat": seat,
               "partner": self.partner.episode_label(i) if hasattr(self.partner, "episode_label") else "bc_train",
               "self_play_p": 0.0,
               "team_sparse": float(sum(gs["cumulative_sparse_rewards_by_agent"]))}
        for role, s in (("ego", seat), ("partner", 1 - seat)):
            rec[f"{role}_sparse"] = float(gs["cumulative_sparse_rewards_by_agent"][s])
            rec[f"{role}_shaped"] = float(gs["cumulative_shaped_rewards_by_agent"][s])
            for k in EPISODE_EVENTS:
                rec[f"{role}_{k}"] = len(gs[k][s])
        return rec


def make_replay_for(collector: CollectorV3, *, capacity: int, batch_length: int = 64, replay_context: int = 1,
                    deter: int, stoch: int, online: bool = True, seed: int = 0):
    """ReplayV3 with the collector's record layout: one stream per env, L = batch_length + replay_context."""
    from .replay import ReplayV3, default_fields
    env = collector.env
    fields = default_fields((env.channels, env.height, env.width), deter, stoch)
    return ReplayV3(collector.num_envs, capacity, batch_length + replay_context, fields, online=online, seed=seed)
