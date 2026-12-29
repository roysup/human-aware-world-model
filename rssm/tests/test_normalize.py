"""Unit tests for rssm.normalize.

Run with: python -m rssm.tests.test_normalize
"""
from __future__ import annotations
import sys
import os

import torch

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from rssm.normalize import Normalize, make_retnorm, make_valnorm, make_advnorm
else:
    from ..normalize import Normalize, make_retnorm, make_valnorm, make_advnorm


# ---------- 'none' impl ----------

def test_none_returns_identity():
    """impl='none' returns (0, 1) → x / 1 - 0 = x."""
    n = Normalize(impl='none')
    n.update(torch.randn(100))
    offset, scale = n.stats()
    assert offset.item() == 0.0
    assert scale.item() == 1.0


def test_none_update_is_noop():
    """No buffers get registered for impl='none'."""
    n = Normalize(impl='none')
    n.update(torch.randn(100) * 1000)
    n.update(torch.randn(100) * 1000)
    offset, scale = n.stats()
    assert offset.item() == 0.0
    assert scale.item() == 1.0


# ---------- 'meanstd' impl ----------

def test_meanstd_converges_to_truth():
    """After enough updates, mean/std should reflect data distribution."""
    n = Normalize(impl='meanstd', rate=0.05, debias=True)
    torch.manual_seed(0)
    # Repeatedly update with data from N(5.0, 2.0)
    for _ in range(500):
        x = torch.randn(100) * 2.0 + 5.0
        n.update(x)
    mean, std = n.stats()
    # With rate=0.05 and 500 updates, we're well-converged.
    assert abs(mean.item() - 5.0) < 0.3, f"got mean {mean.item()}"
    assert abs(std.item() - 2.0) < 0.3, f"got std {std.item()}"


def test_meanstd_debias_early_steps():
    """Bias correction should make early-step estimates closer to truth."""
    # Without debias, first update gives mean ≈ rate * batch_mean ≈ tiny.
    # With debias, mean is corrected toward batch_mean immediately.
    n_with = Normalize(impl='meanstd', rate=0.01, debias=True)
    n_no = Normalize(impl='meanstd', rate=0.01, debias=False)
    x = torch.ones(100) * 10.0
    n_with.update(x); n_no.update(x)
    m_with, _ = n_with.stats()
    m_no, _ = n_no.stats()
    # Without debias: mean ≈ 0.01 * 10 = 0.1
    # With debias:    mean ≈ 10 / 1 = 10
    assert abs(m_no.item() - 0.1) < 0.01, f"no-debias mean {m_no.item()}"
    assert abs(m_with.item() - 10.0) < 0.5, f"debias mean {m_with.item()}"


def test_meanstd_normalization_gives_unit_distribution():
    """If we normalize with EMA stats, the result should be ~unit variance."""
    torch.manual_seed(0)
    n = Normalize(impl='meanstd', rate=0.05)
    for _ in range(500):
        n.update(torch.randn(100) * 3.0 + 7.0)
    test_batch = torch.randn(1000) * 3.0 + 7.0
    mean, std = n.stats()
    normed = (test_batch - mean) / std
    assert abs(normed.mean().item()) < 0.15
    assert abs(normed.std().item() - 1.0) < 0.15


# ---------- 'perc' impl ----------

def test_perc_converges_to_percentiles():
    """For uniform [0, 10] data, perc(5, 95) → lo≈0.5, hi≈9.5."""
    torch.manual_seed(0)
    n = Normalize(impl='perc', rate=0.05, perclo=5.0, perchi=95.0,
                   limit=1.0, debias=True)
    for _ in range(300):
        x = torch.rand(1000) * 10.0
        n.update(x)
    lo, scale = n.stats()
    hi = lo + scale
    assert abs(lo.item() - 0.5) < 1.0, f"got lo {lo.item()}"
    assert abs(hi.item() - 9.5) < 1.0, f"got hi {hi.item()}"
    # Range scale should be ≈ 9
    assert abs(scale.item() - 9.0) < 1.5


def test_perc_respects_limit():
    """scale = max(limit, hi - lo). If lo == hi, scale should be limit."""
    n = Normalize(impl='perc', rate=0.5, perclo=5.0, perchi=95.0,
                   limit=2.5, debias=False)
    n.update(torch.ones(100) * 7.0)  # constant data
    n.update(torch.ones(100) * 7.0)  # again
    _, scale = n.stats()
    # lo ≈ hi (both quantiles equal 7), so hi - lo ≈ 0; clamped to limit=2.5.
    assert scale.item() >= 2.5 - 1e-5


def test_retnorm_factory_matches_v3_config():
    """make_retnorm should produce a perc normalizer with DreamerV3 defaults."""
    n = make_retnorm()
    assert n.impl == 'perc'
    assert n.rate == 0.01
    assert n.perclo == 5.0
    assert n.perchi == 95.0
    assert n.limit == 1.0
    assert n.debias is False


def test_valnorm_factory_matches_v3_default():
    """DreamerV3's default valnorm is impl='none' — disabled."""
    n = make_valnorm()
    assert n.impl == 'none'


def test_advnorm_factory_matches_v3_default():
    """DreamerV3's default advnorm is impl='none' — disabled."""
    n = make_advnorm()
    assert n.impl == 'none'


# ---------- save/load ----------

def test_state_dict_roundtrip():
    """Normalize stats should be preserved across save/load."""
    n1 = Normalize(impl='meanstd', rate=0.1)
    for _ in range(50):
        n1.update(torch.randn(100) * 2.0 + 5.0)
    m1, s1 = n1.stats()

    # Save / load
    state = n1.state_dict()
    n2 = Normalize(impl='meanstd', rate=0.1)
    n2.load_state_dict(state)
    m2, s2 = n2.stats()

    assert torch.allclose(m1, m2)
    assert torch.allclose(s1, s2)


# ---------- forward / __call__ ----------

def test_forward_combines_update_and_stats():
    """forward() with update=True should update then return current stats."""
    n = Normalize(impl='meanstd', rate=0.5, debias=False)
    x = torch.ones(100) * 8.0
    mean, std = n(x, update=True)
    # rate=0.5, one update: mean ≈ 0.5 * 8 = 4
    assert abs(mean.item() - 4.0) < 0.1


def test_forward_no_update():
    """forward() with update=False should NOT change stats."""
    n = Normalize(impl='meanstd', rate=0.5, debias=False)
    n.update(torch.ones(100) * 8.0)
    mean_before, _ = n.stats()
    # Call forward without update
    n(torch.ones(100) * -100, update=False)
    mean_after, _ = n.stats()
    assert torch.allclose(mean_before, mean_after)


# ---------- runner ----------

ALL_TESTS = [
    test_none_returns_identity,
    test_none_update_is_noop,
    test_meanstd_converges_to_truth,
    test_meanstd_debias_early_steps,
    test_meanstd_normalization_gives_unit_distribution,
    test_perc_converges_to_percentiles,
    test_perc_respects_limit,
    test_retnorm_factory_matches_v3_config,
    test_valnorm_factory_matches_v3_default,
    test_advnorm_factory_matches_v3_default,
    test_state_dict_roundtrip,
    test_forward_combines_update_and_stats,
    test_forward_no_update,
]


def main():
    passed, failed = 0, 0
    for t in ALL_TESTS:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            import traceback
            tb = traceback.format_exc().splitlines()[-3:]
            print(f"  FAIL  {t.__name__}: {e}")
            for line in tb:
                print(f"         {line}")
            failed += 1
    print()
    print(f"=== {passed} passed, {failed} failed out of {len(ALL_TESTS)} ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
