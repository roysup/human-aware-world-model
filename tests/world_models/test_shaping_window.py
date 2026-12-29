"""Tests for the windowed annealing of the shaped reward (--shaping-schedule window --shaping-window START END):

    coefficient c(x) = 1 for x <= START, 1 - (x - START) / (END - START) in between, 0 for x >= END
    training reward of every SAMPLED transition = sparse + c(current env steps) * shaped

The replay stores sparse and shaped rewards separately; the coefficient is applied when a batch is sampled, with the
same current value for every transition of the batch (old or new), so the world model's reward-head targets and the
critic's replay returns never mix coefficients.

shaping_coefficient is in world_models.core.train_common and the argument checks are those of the DV3 trainer
(world_models.core.training.check_args). The DV3 trainer's window run and resume are covered by tests/world_models/core/test_resume_v3.py.
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from world_models.core import train_common as tdo  # noqa: E402
from overcooked.schedules import self_play_probability  # noqa: E402

CPU = torch.device("cpu")
BC = __import__("partners.loading", fromlist=["x"]).selected_bc_train_path("cramped_room")
WINDOW = (500_000.0, 800_000.0)


def test_window_coefficient_values():
    c = lambda x: tdo.shaping_coefficient("window", x, window=WINDOW)
    assert [c(x) for x in (0, 16, 499_984, 500_000)] == [1.0, 1.0, 1.0, 1.0]
    assert c(512_000) == pytest.approx(0.96) and c(650_000) == pytest.approx(0.5)
    assert c(768_000) == pytest.approx(0.1066667, abs=1e-6)
    assert [c(x) for x in (800_000, 800_016, 1_000_000)] == [0.0, 0.0, 0.0]
    xs = np.arange(0, 1_000_001, 16)
    vals = np.array([c(int(x)) for x in xs])
    assert (np.diff(vals) <= 0).all() and vals.min() == 0.0 and vals.max() == 1.0          # monotone, bounded
    assert np.abs(np.diff(vals)).max() <= 16 / 300_000 + 1e-12                              # no jump anywhere


def test_window_equals_the_self_play_schedule_breakpoints():
    """On every collection step (multiples of 16 env steps) the coefficient equals PPO_BC's piecewise-linear
    schedule with the same breakpoints (overcooked.schedules.self_play_probability, used by the self-play arm)."""
    for x in range(0, 1_000_001, 16):
        assert tdo.shaping_coefficient("window", x, window=WINDOW) == self_play_probability(x, WINDOW), x


def test_constant_and_linear_unchanged():
    for x in (0, 16, 1_000, 250_000, 500_000, 999_984, 1_000_000, 2_000_000):
        assert tdo.shaping_coefficient("constant", x) == 1.0
        assert tdo.shaping_coefficient("linear", x, horizon=1e6) == max(0.0, 1.0 - x / 1e6)
    with pytest.raises(ValueError):
        tdo.shaping_coefficient("cosine", 0)


BASE = ["--layout", "cramped_room", "--partner-type", "carroll_bc", "--partner-model", BC, "--cpu",
        "--seed", "0", "--total-env-steps", "40", "--num-envs", "4", "--batch-size", "4", "--batch-length", "8",
        "--train-ratio", "16", "--replay-capacity", "400", "--log-every", "1000", "--eval-every", "1000000",
        "--save-every", "40", "--resume-every", "0"]


@pytest.mark.parametrize("bad", [["--shaping-schedule", "window"],
                                 ["--shaping-schedule", "window", "--shaping-window", "800", "500"],
                                 ["--shaping-schedule", "window", "--shaping-window", "-1", "500"],
                                 ["--shaping-schedule", "window", "--shaping-window", "10", "20",
                                  "--shaping-horizon", "30"],
                                 ["--shaping-window", "10", "20"],
                                 ["--shaping-schedule", "linear", "--shaping-horizon", "30",
                                  "--shaping-window", "10", "20"]])
def test_invalid_window_arguments_are_refused(bad, tmp_path):
    from world_models.core import training as T
    p = T.build_parser()
    args = p.parse_args(BASE + ["--out-dir", str(tmp_path / "x")] + bad)
    with pytest.raises(SystemExit), __import__("contextlib").redirect_stderr(io.StringIO()):
        T.check_args(p, args)
    T.check_args(p, p.parse_args(BASE + ["--out-dir", str(tmp_path / "x"), "--shaping-schedule", "window",
                                         "--shaping-window", "10", "20"]))         # the valid form is accepted


TINY = ["--layout", "cramped_room", "--partner-type", "carroll_bc", "--partner-model", BC, "--cpu", "--variant", "wm",
        "--seed", "1", "--total-env-steps", "160", "--num-envs", "2", "--env-horizon", "20",
        "--batch-size", "2", "--batch-length", "4", "--train-ratio", "4", "--n-starts", "8",
        "--log-every", "40", "--eval-every", "80", "--eval-episodes", "2", "--eval-envs", "2",
        "--save-every", "80", "--reward-field", "reward", "--reward-shaping", "ego", "--obs-encoding", "modern26",
        "--train-ego-seat", "carroll", "--shaping-schedule", "window", "--shaping-window", "40", "120",
        "--resume-every", "40", "--lr-warmup-steps", "10", "--replay-capacity", "400"]

