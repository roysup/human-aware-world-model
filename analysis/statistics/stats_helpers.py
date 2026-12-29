"""Shared helpers for the analysis scripts: data loading, seed-level aggregation and the paired-contrast statistics.

Unit of analysis is the training seed. A seed's score for a (partner, seat) pairing is the mean sparse team return over
its 40 evaluation episodes; "both seats" is the mean of the two seat means (equal to the pooled 80-episode mean).
"""
import itertools
import math
import os
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from scipy import stats

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(REPO, "analysis", "output")
SEEDS = [9456, 1887, 5578, 5987, 516]
LAYOUTS = ["cramped_room", "coordination_ring", "counter_circuit_o_1order"]
LAYOUT_NAMES = {"cramped_room": "Cramped Room", "coordination_ring": "Coordination Ring",
                "counter_circuit_o_1order": "Counter Circuit"}


def path(*p):
    return os.path.join(REPO, *p)


def out(name):
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)


def seed_scores(df):
    """Per-episode rows -> one row per (model, layout, seed, partner) with columns P0, P1, both."""
    s = df.groupby(["model", "layout", "seed", "partner", "seat"]).sparse_return.mean().unstack("seat")
    s["both"] = (s["P0"] + s["P1"]) / 2
    return s.reset_index()


def summarize(x):
    x = np.asarray(x, float)
    n = len(x)
    sd = x.std(ddof=1) if n > 1 else float("nan")
    return dict(n=n, mean=x.mean(), sd=sd, se=sd / math.sqrt(n) if n > 1 else float("nan"))


def signflip_p(d):
    """Exact two-sided sign-flip (randomization) p-value of the mean paired difference."""
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    cnt = sum(1 for sg in itertools.product((1.0, -1.0), repeat=n) if abs(float(np.dot(sg, d)) / n) >= obs - 1e-12)
    return cnt / 2 ** n


def holm(ps):
    """Holm step-down adjusted p-values, in input order."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def decision_rules(d, sesoi=20.0):
    """Decision rules for a paired contrast over seeds.
    observed: all differences share the sign and the 95% t CI excludes 0.
    equivalent: the 90% t CI lies within +/- sesoi. Otherwise inconclusive."""
    d = np.asarray(d, float)
    n = len(d)
    m = d.mean()
    se = d.std(ddof=1) / math.sqrt(n)
    c95, c90 = stats.t.ppf(0.975, n - 1) * se, stats.t.ppf(0.95, n - 1) * se
    same = bool((d > 0).all() or (d < 0).all())
    observed = same and (m - c95 > 0 or m + c95 < 0)
    equivalent = (m - c90 > -sesoi) and (m + c90 < sesoi)
    return dict(n=n, mean=m, sd=d.std(ddof=1), ci95_lo=m - c95, ci95_hi=m + c95, ci90_lo=m - c90, ci90_hi=m + c90,
                all_same_sign=same, n_pos=int((d > 0).sum()), p_signflip=signflip_p(d),
                verdict="observed" if observed else ("equivalent" if equivalent else "inconclusive"))


def r1(x, nd=1):
    """Round half up (decimal), e.g. 166.95 -> 167.0. Used for the formatted tables."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "nan"
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def r1_contrast(x):
    """Convention of the original contrast table: round to 2 dp, then format to 1 dp with binary floating point, so
    exact halves follow the float representation (-30.95 -> -30.9, -1.95 -> -1.9, 79.15 -> 79.2)."""
    return f"{round(float(x), 2):.1f}"


def signed(x, nd=1):
    s = r1(x, nd)
    return s if s.startswith("-") else "+" + s
