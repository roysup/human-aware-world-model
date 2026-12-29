"""Carroll's training seat sequence.

What the 2019 code does (verified against the neurips2019 code):
  - Each of the 30 parallel environments runs in its own process and calls
    np.random.seed(0) in Overcooked.custom_init (overcooked_env.py:249).
  - Overcooked.reset() draws the learner's seat, self.agent_idx = np.random.choice([0, 1])
    (overcooked_env.py:302); this is the only use of np.random in those processes.
  - reset() is called once in custom_init, once when create_model() builds a Runner
    (baselines_utils.create_model -> ppo2.learn -> Runner -> env.reset()), once when
    update_model() builds the training Runner, and then by the worker after every episode
    (subproc_vec_env.py:16). Training episode k therefore uses draw k + 2.
  - All environments make the same calls in lock-step, so in every episode all parallel
    environments put the learner in the same seat, and the sequence is the same for every
    run, seed and layout.

seat 0 = the learner is player 0 (P0); seat 1 = the learner is player 1 (P1).
"""
from __future__ import annotations

from typing import Dict

import numpy as np

SEAT_RNG_SEED = 0                 # overcooked_env.py:249
DRAWS_BEFORE_TRAINING = 2         # custom_init reset + create_model Runner reset


class CarrollSeatSequence:
    """Iterator over Carroll's per-episode learner seats. Resumable (state_dict)."""

    def __init__(self):
        self._rs = np.random.RandomState(SEAT_RNG_SEED)
        for _ in range(DRAWS_BEFORE_TRAINING):
            self._rs.choice([0, 1])
        self.episodes_drawn = 0

    def next(self) -> int:
        """Seat of the next training episode (episode index = episodes_drawn after the call)."""
        self.episodes_drawn += 1
        return int(self._rs.choice([0, 1]))

    def state_dict(self) -> Dict:
        name, keys, pos, has_gauss, cached = self._rs.get_state()
        return {"episodes_drawn": self.episodes_drawn,
                "rs_state": [name, keys.tolist(), int(pos), int(has_gauss), float(cached)]}

    def load_state_dict(self, d: Dict) -> None:
        name, keys, pos, has_gauss, cached = d["rs_state"]
        self._rs.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
        self.episodes_drawn = int(d["episodes_drawn"])


def carroll_seat_sequence(n: int) -> np.ndarray:
    """The learner's seat in training episodes 1..n."""
    s = CarrollSeatSequence()
    return np.array([s.next() for _ in range(n)], dtype=np.int64)
