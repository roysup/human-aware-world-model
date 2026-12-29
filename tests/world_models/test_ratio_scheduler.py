"""Tests for world_models.core.train_common.ReplayRatioScheduler: DreamerV3's training schedule (Ratio) with an exact
fractional accumulator. Replay ratio = replayed time steps per env transition =
updates * batch_size * batch_length / transitions."""
from __future__ import annotations

import os
import sys
from fractions import Fraction

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from world_models.core.train_common import ReplayRatioScheduler   # noqa: E402


def _run(s, start, stop, step):
    """Call the scheduler once per collection cycle of `step` transitions; return the per-cycle counts."""
    return [s(e) for e in range(start, stop + 1, step)]


def test_wm_configuration_one_update_every_two_cycles():
    """Ratio 32, batch 16 x 64, 16 envs: 1/32 update per transition = one update every two cycles; the first
    call (the replay is ready at 1,024 env steps) gives one update, as DreamerV3's Ratio does."""
    s = ReplayRatioScheduler(32, 16, 64)
    assert s.updates_per_step == Fraction(1, 32)
    counts = _run(s, 1024, 500_000, 16)
    assert counts[0] == 1 and counts[1:7] == [0, 1, 0, 1, 0, 1]
    assert sum(counts) == 1 + (500_000 - 1024) // 32 == 15_594
    assert s.start_step == 1024
    replayed = sum(counts) * 16 * 64
    assert replayed / (500_000 - 1024) == pytest.approx(32, rel=1e-3)


def test_long_run_ratio_is_exact_for_non_integer_updates_per_cycle():
    """2.5 updates per cycle (ratio 40, batch 16 x 16, 16 envs) alternate 2 and 3; 0.5 per cycle (ratio 32,
    16 x 64) is never rounded up to 1 (an integer scheduler would double it)."""
    s = ReplayRatioScheduler(40, 16, 16)
    counts = _run(s, 256, 256 + 16 * 1000, 16)
    assert set(counts[1:]) == {2, 3}
    assert sum(counts[1:]) == 2500                  # exactly 2.5 per cycle over 1000 cycles
    s = ReplayRatioScheduler(32, 16, 64)
    counts = _run(s, 0, 16 * 1000, 16)
    assert sum(counts[1:]) == 500


def test_result_does_not_depend_on_call_granularity():
    """Calling once per transition or once per 16-transition cycle gives the same cumulative count at every
    cycle boundary (DreamerV3 calls it per transition)."""
    a, b = ReplayRatioScheduler(32, 16, 64), ReplayRatioScheduler(32, 16, 64)
    ta = tb = 0
    a(1000); b(1000)
    for e in range(1001, 9001):
        ta += a(e)
        if (e - 1000) % 16 == 0:
            tb += b(e)
            assert ta == tb


def test_state_roundtrip_preserves_the_fractional_remainder():
    """Interrupting and resuming (state_dict / load_state_dict) at a point with a non-zero remainder gives the
    same updates as an uninterrupted schedule."""
    full = ReplayRatioScheduler(32, 16, 64)
    ref = _run(full, 1024, 20_000, 16)
    first = ReplayRatioScheduler(32, 16, 64)
    part1 = _run(first, 1024, 10_000, 16)
    assert 0 < first.remainder(10_000) < 1
    resumed = ReplayRatioScheduler(32, 16, 64)
    resumed.load_state_dict(first.state_dict())
    part2 = _run(resumed, 10_016, 20_000, 16)
    assert part1 + part2 == ref


def test_not_started_state_and_mismatch_are_handled():
    s = ReplayRatioScheduler(32, 16, 64)
    assert not s.started and s.remainder(5000) == 0.0
    t = ReplayRatioScheduler(32, 16, 64)
    t.load_state_dict(s.state_dict())
    assert not t.started
    with pytest.raises(ValueError, match="does not match"):
        ReplayRatioScheduler(32, 16, 16).load_state_dict(s.state_dict())
    assert ReplayRatioScheduler(0, 16, 64)(1000) == 0
