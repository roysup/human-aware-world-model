"""Training helpers shared by the DV3 trainer (world_models/core/training.py) and its tests.

Contents: the reward-shaping modes, the episode-log columns, the shaping schedules (constant / linear / window), the
replay-ratio scheduler (DreamerV3's Ratio with an exact fractional accumulator), _silence and atomic_save.
"""
from __future__ import annotations

import contextlib
import io
import os
from fractions import Fraction
from typing import Dict, Optional, Sequence

import torch

# Shaped term of the training reward (OnlineCollector). "team" (both agents' shaped
# rewards) is the setting of the reported experiments; "ego" uses the ego's own shaped
# reward only. A checkpoint that does not record this option used "ego".
REWARD_SHAPING_MODES = ("team", "ego")
# Per-episode event counts written to episode_log.csv (overcooked_ai game_stats, per player; records only).
EPISODE_EVENTS = ("potting_onion", "onion_pickup", "dish_pickup", "useful_dish_pickup", "soup_pickup",
                  "soup_delivery", "onion_drop", "dish_drop", "soup_drop")
EPISODE_LOG_COLUMNS = (["env_steps", "ep_id", "env", "ego_seat", "partner", "self_play_p", "team_sparse"]
                       + [f"{r}_{k}" for r in ("ego", "partner") for k in ("sparse", "shaped") + EPISODE_EVENTS])
# Coefficient of the shaped term in the training reward (--shaping-schedule). The replay stores the sparse and the
# shaped reward separately; every sampled batch uses reward = sparse + c * shaped with the CURRENT c for all its
# transitions, old and new (FifoReplay.sample_sequences), so the reward head's targets and the critic's replay
# returns never mix coefficients. "window": 1 until START env steps, linear to 0 at END, 0 after.
SHAPING_SCHEDULES = ("constant", "linear", "window")


def shaping_coefficient(schedule: str, env_steps: int, horizon: Optional[float] = None,
                        window: Optional[Sequence[float]] = None) -> float:
    """The shaped-reward coefficient at env_steps: 'constant' 1; 'linear' max(0, 1 - env_steps / horizon) (Carroll's
    PPO_BC annealing); 'window' 1 until window[0], linear to 0 at window[1], then 0."""
    if schedule == "constant":
        return 1.0
    if schedule == "linear":
        return max(0.0, 1.0 - env_steps / horizon)
    if schedule == "window":
        start, end = float(window[0]), float(window[1])
        if env_steps <= start:
            return 1.0
        if env_steps >= end:
            return 0.0
        return 1.0 - (env_steps - start) / (end - start)
    raise ValueError(f"unknown shaping schedule {schedule!r}")


def _silence():
    return contextlib.redirect_stdout(io.StringIO())


class ReplayRatioScheduler:
    """DreamerV3's training schedule with an exact fractional accumulator.

    DreamerV3 (embodied/run/train.py:24-25, 73) trains `Ratio(train_ratio / (B * T))(step)` updates
    per environment transition, with Ratio (embodied/core/when.py in git 2411f7d; now
    elements.when.Ratio) defined as:

        first call:   prev = step; return 1
        later calls:  repeats = int((step - prev) * ratio); prev += repeats / ratio; return repeats

    so the fractional remainder is carried between calls and the long-run replay ratio equals the
    target exactly, whatever B, T and the number of environments. This class implements the same
    rule with exact rational arithmetic (fractions.Fraction, so no floating-point drift over the
    run) and is called once per collection cycle with the cumulative number of env transitions;
    the result does not depend on how often it is called. It starts (first call: one update, as in
    DreamerV3) at the first cycle at which the replay can supply a batch; there is no catch-up for
    the warm-up period, as in DreamerV3. Its state (including the remainder) is part of resume.pt.

    Replay ratio = replayed (trained-on) time steps per environment transition =
    updates * B * T / transitions (DreamerV3's definition; the v2 paper's "replay ratio").
    """

    def __init__(self, train_ratio: float, batch_size: int, batch_length: int):
        if train_ratio < 0 or batch_size <= 0 or batch_length <= 0:
            raise ValueError("train_ratio must be >= 0 and the batch dimensions positive")
        self.train_ratio = Fraction(str(train_ratio))
        self.batch_steps = int(batch_size) * int(batch_length)
        self.updates_per_step = self.train_ratio / self.batch_steps     # exact
        self.prev: Optional[Fraction] = None                             # None until started
        self.start_step: Optional[int] = None

    @property
    def started(self) -> bool:
        return self.prev is not None

    def __call__(self, env_steps: int) -> int:
        """Number of updates due after `env_steps` cumulative environment transitions."""
        env_steps = int(env_steps)
        if self.updates_per_step == 0:
            return 0
        if self.prev is None:
            self.prev, self.start_step = Fraction(env_steps), env_steps
            return 1
        repeats = int((env_steps - self.prev) * self.updates_per_step)  # non-negative: floor
        self.prev += Fraction(repeats) / self.updates_per_step
        return repeats

    def remainder(self, env_steps: int) -> float:
        """Fraction of the next update already earned (in [0, 1)), for logging."""
        if self.prev is None or self.updates_per_step == 0:
            return 0.0
        return float((int(env_steps) - self.prev) * self.updates_per_step)

    def describe(self, num_envs: int) -> str:
        per_cycle = self.updates_per_step * num_envs
        every = (f"one update every {1 / per_cycle} collection cycles" if 0 < per_cycle < 1 else
                 f"{per_cycle} updates per collection cycle")
        return (f"replay ratio {self.train_ratio} with batch {self.batch_steps} time steps: "
                f"{self.updates_per_step} updates per env transition = {per_cycle} per collection "
                f"cycle of {num_envs} envs ({every}); exact fractional accumulator (DreamerV3 Ratio)")

    def state_dict(self) -> Dict:
        f = lambda x: None if x is None else [x.numerator, x.denominator]
        return {"train_ratio": f(self.train_ratio), "batch_steps": self.batch_steps,
                "updates_per_step": f(self.updates_per_step), "prev": f(self.prev),
                "start_step": self.start_step}

    def load_state_dict(self, d: Dict) -> None:
        f = lambda x: None if x is None else Fraction(int(x[0]), int(x[1]))
        if f(d["updates_per_step"]) != self.updates_per_step or int(d["batch_steps"]) != self.batch_steps:
            raise ValueError(f"replay-ratio scheduler state {d} does not match this run "
                             f"({self.updates_per_step} updates per env transition, batch {self.batch_steps})")
        self.prev, self.start_step = f(d["prev"]), d["start_step"]


def atomic_save(obj, path: str, label: str = "ckpt") -> bool:
    """torch.save that cannot leave a truncated file behind.

    On a full disk torch.save can raise nothing and still leave a truncated
    zip with no central directory. Strategy: write to `<path>.tmp`, verify
    the zip is structurally complete, then `os.replace` onto the final name.
    On any failure the .tmp is removed and the previous file (if any) is left
    untouched. Returns True on success.
    """
    import zipfile
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        with zipfile.ZipFile(tmp) as zf:
            bad = zf.testzip()
        if bad is not None:
            raise IOError(f"zip member {bad!r} failed CRC")
        os.replace(tmp, path)
        return True
    except Exception as e:
        try:
            free_gb = __import__("shutil").disk_usage(os.path.dirname(path) or ".").free / 1e9
        except Exception:
            free_gb = float("nan")
        print(f"[dreamer] WARNING: {label} save FAILED ({e}); free disk = {free_gb:.1f} GB. "
              f"Previous checkpoint left intact.")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return False
