"""Carroll's PPO schedules, transcribed from baselines/baselines/ppo2/ppo2.py (human_aware_rl fork).

The shaping factor and the self-play probability are evaluated with x = update * nbatch AFTER
PPO update `update` (1-indexed) and apply to the NEXT iteration's rollouts; the first iteration
uses the initial values of ppo/ppo.py:370-372 (shaping factor 1, self-play probability 1 when a
self-play horizon is given, else 0). `shaping_for_iteration` / `self_play_for_iteration` return
the value a given iteration's rollouts used. The learning rate of update k is computed BEFORE
that update from frac = 1 - (k - 1) / nupdates (ppo2.py:141-143).
"""
from __future__ import annotations

from typing import Optional, Sequence


def shaping_factor(x: float, horizon: float) -> float:
    """Reward-shaping coefficient after x env steps (ppo2.py:255-272, annealing_thresh = 0).

    Only called when REW_SHAPING_HORIZON != 0; with annealing_thresh = 0 the first branch of
    Carroll's fn is never taken, leaving max(1 - x / horizon, 0)."""
    annealing_thresh, annealing_horizon = 0, horizon
    if annealing_thresh != 0 and annealing_thresh - (annealing_horizon / annealing_thresh) * x > 1:
        return 1
    return max(-1 * (x - annealing_thresh) * 1 / (annealing_horizon - annealing_thresh) + 1, 0)


def self_play_probability(x: float, sp_horizon: Sequence[float]) -> float:
    """Probability that an environment runs in self-play for the next iteration
    (ppo2.py:301-323, piecewise-linear schedule). Transcribed verbatim, including the
    unusual first condition; the result can slightly exceed 1 just below the threshold,
    which acts as 1 in the Bernoulli draw (np.random.random(n) < p)."""
    self_play_thresh, self_play_timeline = sp_horizon
    if self_play_thresh != 0 and self_play_timeline - (self_play_timeline / self_play_thresh) * x > 1:
        return 1
    return max(-1 * (x - self_play_thresh) * 1 / (self_play_timeline - self_play_thresh) + 1, 0)


def learning_rate(update: int, num_updates: int, lr0: float, lr_annealing: Optional[float]) -> float:
    """LR used in PPO update `update` (1-indexed): ppo2.py:84-88 and 141-143.
    frac = 1 - (update - 1) / nupdates;  lr = lr0 / f + (lr0 - lr0 / f) * frac."""
    frac = 1.0 - (update - 1.0) / num_updates
    if lr_annealing is None:
        return lr0
    return (lr0 / lr_annealing) + (lr0 - (lr0 / lr_annealing)) * frac


def shaping_for_iteration(it: int, nbatch: int, horizon: float) -> float:
    """Shaping coefficient used by the rollouts of iteration `it` (1-indexed)."""
    if horizon == 0:
        return 1.0          # REW_SHAPING_HORIZON == 0: never annealed (ppo.py:372 sets 1)
    return 1.0 if it == 1 else shaping_factor((it - 1) * nbatch, horizon)


def self_play_for_iteration(it: int, nbatch: int, sp_horizon) -> float:
    """Self-play probability used by the rollouts of iteration `it` (1-indexed)."""
    if sp_horizon is None:
        return 0.0          # ppo.py:370
    return 1.0 if it == 1 else self_play_probability((it - 1) * nbatch, sp_horizon)
