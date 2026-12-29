"""T-INIT-1 (RSSM part) and the 12M architecture identity against DreamerV3's own initialisation.

DreamerV3's values come from the golden init_stats_12m.json: the parameters that DV3's RSSM creates at the 12M
sizes (deter 2048 = 8 blocks x 256, hidden 256, stoch 32 x 16; tokens 384), with shapes, DV3 fan-ins and statistics.

  architecture  the torch RSSMv3 has exactly DV3's parameters (same names, same shapes); fan-ins equal DV3's
                compute_fans (incl. the BlockLinear rule: full input width)
  T-INIT-1      10 seeds, pooled per layer: std of every kernel within 2% of 1.1368 * 0.8796 / sqrt(fan_in);
                |values| <= the truncation bound 2 * 1.1368 / sqrt(fan_in); biases exactly 0; norm scales exactly 1
The reward / critic (exactly 0) and actor (outscale 0.01) output layers are heads and are tested in test_heads_v3.py.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from tests.world_models.core import goldens as G  # noqa: E402
from world_models.core.networks import TN_STD, WINIT_SCALE, compute_fans   # noqa: E402
from world_models.core.rssm import RSSMv3, SIZE12M            # noqa: E402

SEEDS = range(10)


def _dv3_stats():
    G.verify("init_stats")
    with open(os.path.join(G.GOLDEN_DIR, "init_stats_12m.json"), encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if k.startswith("dyn/")}


def _key(name):
    layer, leaf = name.rsplit(".", 1)
    return "dyn/" + layer.replace(".", "/") + "/" + {"kernel": "kernel", "bias": "bias", "weight": "scale"}[leaf]


def test_architecture_identity_with_dv3_12m():
    dv3 = _dv3_stats()
    m = RSSMv3(384, **SIZE12M)
    own = {_key(n): p for n, p in m.named_parameters()}
    assert set(own) == set(dv3), (sorted(set(own) ^ set(dv3)))
    for k, p in own.items():
        assert list(p.shape) == dv3[k]["shape"], k
        if k.endswith("/kernel"):
            assert compute_fans(p.shape)[0] == dv3[k]["fanin_dv3"], k
    assert dv3["dyn/dyngru/kernel"]["fanin_dv3"] == 2048 and dv3["dyn/dynhid0/kernel"]["fanin_dv3"] == 2048 + 8 * 768
    n = sum(p.numel() for p in m.parameters())
    assert n == sum(math.prod(v["shape"]) for v in dv3.values()) == 5_817_344
    core = sum(p.numel() for name, p in m.named_parameters() if name.startswith(("dynin", "dynhid", "dyngru")))
    assert core == 4_340_224                 # expected core count at this size (4.34M)


def test_t_init_1_pooled_statistics():
    dv3 = _dv3_stats()
    vals = {}
    for s in SEEDS:
        torch.manual_seed(s)
        m = RSSMv3(384, **SIZE12M)
        for n, p in m.named_parameters():
            vals.setdefault(_key(n), []).append(p.detach().double().numpy().ravel())
    report = []
    for k, chunks in vals.items():
        v = np.concatenate(chunks)
        if k.endswith("/bias"):
            assert np.all(v == 0), k
            continue
        if k.endswith("/scale"):
            assert np.all(v == 1), k
            continue
        fanin = dv3[k]["fanin_dv3"]
        expected = WINIT_SCALE * TN_STD / math.sqrt(fanin)
        rel = v.std() / expected - 1
        bound = 2 * WINIT_SCALE / math.sqrt(fanin)
        assert abs(rel) <= 0.02, (k, rel)
        assert np.abs(v).max() <= bound * (1 + 1e-6), k
        assert abs(v.mean()) <= 4 * expected / math.sqrt(v.size), k
        report.append((k, rel, dv3[k]["std"] / expected - 1))
    assert len(report) == 10                 # 10 kernels: dynin0-2, dynhid0, dyngru, obs0, obslogit, prior0-1, priorlogit
