"""Tests of the heads: golden comparisons, T-HEAD-1, T-TH-1, T-INIT-1 (heads part).

Golden cases (DV3 e3f0224, eager golden set; parameters copied, every output and every gradient compared with the
goldens.py tolerances):
  head_reward_os0 / _os1 / _nd   MLPHead symexp_twohot (1 layer; outscale 0, 1, non-degenerate output bias)
  head_continue                  MLPHead binary (Head implementation; the model has no continue head)
  head_policy / _os1             MLPHead {ego: categorical} (3 layers; DV3 ignores unimix for 'categorical')
  outs (twohot part)             TwoHot bins / pred / loss incl. out-of-range targets (+-1e9) and the loss gradient
  slowmodel                      SlowModel (rate 0.02, every 1): slow parameters after one update, source unchanged,
                                 counter 0 -> 1, and the prediction sum before the update
T-HEAD-1  layer structure Linear -> RMSNorm -> SiLU per hidden layer (exact against a hand-written composition), output
          initialisation; the 12M reward head and actor have exactly DV3's parameter names, shapes and fan-ins
T-INIT-1  heads: reward / critic output weights exactly 0 and prediction exactly 0 (eager); actor output std 0.01 x the
          fan-in rule; hidden layers within 2% pooled over 10 seeds; biases 0, norm scales 1
Note      TwoHot is ported from DV3 (rssm/dv3/dists.py) rather than reimplemented: the exact antisymmetry of a
          reimplementation's bins can depend on the torch version, the port's does not. The port is checked against
          DV3's goldens (T-TH-1).
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from rssm.dv3 import dists as D                                           # noqa: E402
from rssm.dv3.tests import goldens as G                                         # noqa: E402
from rssm.dv3 import heads as H                                           # noqa: E402
from rssm.dv3.nets import TN_STD, WINIT_SCALE, compute_fans, load_dv3_params   # noqa: E402

FEAT = 2048 + 32 * 16
HEAD_CASES = ["head_reward_os0", "head_reward_os1", "head_reward_nd", "head_continue", "head_policy",
              "head_policy_os1", "slowmodel"]


def check_all(results):
    bad = [msg for ok, msg in results if not ok]
    assert not bad, "\n".join(bad)
    assert results


def _gkey(prefix, name):
    return prefix + "/" + name.replace(".", "/").replace("/weight", "/scale")


def test_golden_files_match_the_stage1_manifest():
    for c in HEAD_CASES + ["outs", "init_stats"]:
        G.verify(c)


# ---------------------------------------------------------------------------------------------- golden head cases
def _run_head(case, head, prefix, outputs, scalar_keys):
    d = G.load(case)
    used = load_dv3_params(head, G.params(d), prefix)
    assert len(used) == len(list(head.parameters()))
    x = G.t(d["in.x"], True)
    out = outputs(head(x), d)
    total = sum(out[k].sum() for k in scalar_keys)
    total.backward()
    res = [G.cmp_fwd(k, v, d["out." + k]) for k, v in out.items() if "out." + k in d]
    assert len(res) == len([k for k in d if k.startswith("out.")]), "an output of the case was not compared"
    res.append(G.cmp_fwd("scalar", total, d["scalar"]))
    res += [G.cmp_grad(n, p.grad, d["grad.param." + _gkey(prefix, n)]) for n, p in head.named_parameters()]
    res.append(G.cmp_grad("in.x", x.grad, d["grad.in.x"]))
    return res, d


@pytest.mark.parametrize("case,outscale", [("head_reward_os0", 0.0), ("head_reward_os1", 1.0), ("head_reward_nd", 0.0)])
def test_reward_head_golden(case, outscale):
    head = H.MLPHead(80, "symexp_twohot", layers=1, units=16, outscale=outscale)
    res, d = _run_head(case, head, "rew",
                       lambda o, d: {"pred": o.pred(), "loss": o.loss(G.t(d["in.target"])), "logits": o.logits,
                                     "bins": o.bins},
                       ("loss", "pred"))
    check_all(res)
    if case == "head_reward_os0":                       # zero-initialised output layer: prediction exactly 0 (eager)
        assert np.all(d["out.pred"] == 0)
        assert torch.equal(head(G.t(d["in.x"])).pred(), torch.zeros(7))


def test_continue_head_golden_binary_implementation():
    head = H.MLPHead(80, "binary", layers=1, units=16, outscale=1.0)
    res, _ = _run_head("head_continue", head, "con",
                       lambda o, d: {"logit": o.logit, "loss": -o.logp(G.t(d["in.target"])),
                                     "prob1": o.prob(torch.ones(7)), "pred": o.pred()},
                       ("loss", "prob1"))
    check_all(res)


@pytest.mark.parametrize("case", ["head_policy", "head_policy_os1"])
def test_policy_head_golden(case):
    head = H.MLPHead(80, {"ego": "categorical"}, layers=3, units=16, classes={"ego": 6},
                     outscale=0.01 if case == "head_policy" else 1.0)
    res, _ = _run_head(case, head, "pol",
                       lambda o, d: {"logits": o["ego"].logits, "logp": o["ego"].logp(G.t(d["in.act"])),
                                     "entropy": o["ego"].entropy(), "pred": o["ego"].pred(),
                                     "probs": torch.softmax(o["ego"].logits, -1)},
                       ("logp", "entropy"))
    check_all(res)


# ------------------------------------------------------------------------------------------------------- T-TH-1
def test_t_th_1_twohot_against_golden_including_out_of_range_targets():
    d = G.load("outs")
    bins = D.twohot_bins(255)
    g = d["out.twohot_bins"].astype(np.float64)
    b = bins.double().numpy()
    nz = g != 0
    assert np.array_equal(b[~nz], g[~nz]) and b[127] == 0.0
    assert float((np.abs(b - g)[nz] / np.abs(g)[nz]).max()) <= 1e-5        # golden-harness rule for the float32 bins
    assert np.array_equal(b[:127], -b[128:][::-1])                          # exactly symmetric
    tgt = G.t(d["in.tgt"])
    assert float(tgt.max()) == 1e9 and float(tgt.min()) == -1e9             # targets beyond the outermost bins
    tl = G.t(d["in.tl"], True)
    dist = D.TwoHotDist(tl, bins)
    loss = dist.loss(tgt)
    check_all([G.cmp_fwd("pred", dist.pred(), d["out.twohot_pred"]), G.cmp_fwd("loss", loss, d["out.twohot_loss"])])
    assert float(dist.pred()[0]) == 0.0                                     # row 0: uniform logits -> exactly 0
    loss.sum().backward()                                                   # the only tl-dependent term of the scalar
    check_all([G.cmp_grad("in.tl", tl.grad, d["grad.in.tl"])])
    check_all([G.cmp_fwd("symlog", D.symlog(tgt), d["out.symlog"]),
               G.cmp_fwd("symexp", D.symexp(torch.tensor([-3.0, 0.0, 2.0])), d["out.symexp"])])


def test_t_th_1_twohot_target_weights():
    bins = D.twohot_bins(255)
    logits = torch.zeros(5, 255, requires_grad=True)
    t = torch.tensor([0.0, float(bins[200]), 0.5 * float(bins[130] + bins[131]), 1e9, -1e9])
    D.TwoHotDist(logits, bins).loss(t).sum().backward()
    w = torch.softmax(torch.zeros(255), -1) - logits.grad                  # gradient = softmax - target weights
    assert float((w.sum(-1) - 1).abs().max()) <= 1e-6
    assert float(w[0, 127]) == pytest.approx(1.0, abs=1e-6)                # on a bin: all weight there
    assert float(w[1, 200]) == pytest.approx(1.0, abs=1e-6)
    assert float(w[2, 130]) == pytest.approx(0.5, abs=1e-5) and float(w[2, 131]) == pytest.approx(0.5, abs=1e-5)
    assert float(w[3, 254]) == pytest.approx(1.0, abs=1e-6) and float(w[4, 0]) == pytest.approx(1.0, abs=1e-6)


# ------------------------------------------------------------------------------------------------------- SlowCritic
def test_slow_critic_golden_update():
    d = G.load("slowmodel")
    P = G.params(d)
    val = H.MLPHead(80, "symexp_twohot", layers=1, units=16, outscale=1.0)
    load_dv3_params(val, P, "val")
    slow = H.SlowCritic(val, rate=0.02, every=1)
    load_dv3_params(slow.model, P, "slowval")
    assert int(d["param.slowval_count/value"]) == 0 and int(slow.count) == 0
    x = G.t(d["in.x"])
    with torch.no_grad():
        pred_sum = val(x).pred() + slow(x).pred()
    slow.update()
    after = {k[len("state_after."):]: v for k, v in d.items() if k.startswith("state_after.")}
    check_all([G.cmp_fwd("slow." + n, p, after[_gkey("slowval", n)]) for n, p in slow.model.named_parameters()])
    for n, p in val.named_parameters():                                    # the source is not changed
        assert np.array_equal(p.detach().numpy(), after[_gkey("val", n)]), n
    assert int(slow.count) == int(after["slowval_count/value"]) == 1
    # prediction sum: symmetric sums over bins up to 4.85e8 cancel to values of 1e4..6e6, so float32 rounding of the
    # golden itself is up to ~1e-4 relative. Criterion of the harness's NumPy reference (np_reference.py):
    # |d| <= 1e-5 * max(1, max|g|) + 1e-4 |g|; and both float32 values are compared with a float64 evaluation.
    g = d["out.pred_sum"].astype(np.float64)
    got = pred_sum.double().numpy()
    assert np.all(np.abs(got - g) <= 1e-5 * max(1.0, np.abs(g).max()) + 1e-4 * np.abs(g))
    v64, s64 = H.MLPHead(80, "symexp_twohot", 1, 16).double(), H.MLPHead(80, "symexp_twohot", 1, 16).double()
    load_dv3_params(v64, P, "val"); load_dv3_params(s64, P, "slowval")
    with torch.no_grad():
        ref = (v64(x.double()).pred() + s64(x.double()).pred()).numpy()
    tol = 1e-6 * np.abs(ref).max()                                       # float32 eps x |largest product| level
    assert np.abs(got - ref).max() <= tol and np.abs(g - ref).max() <= tol


def test_slow_critic_semantics():
    torch.manual_seed(12)
    critic = H.Critic(40)
    with torch.no_grad():
        for p in critic.parameters():
            p.add_(torch.randn_like(p))
    slow = H.SlowCritic(critic, rate=0.02, every=2)
    for (n, p), (m, q) in zip(critic.named_parameters(), slow.model.named_parameters()):
        assert n == m and torch.equal(p, q) and not q.requires_grad      # starts as a copy (SlowModel._initonce)
    assert [n for n, _ in slow.named_parameters()] == [] or all(not p.requires_grad for p in slow.parameters())
    before = {n: p.clone() for n, p in slow.model.named_parameters()}
    with torch.no_grad():
        for p in critic.parameters():
            p.add_(1.0)
    slow.update()                                                           # count 0: 0 % 2 == 0 -> mix 0.02
    for n, p in slow.model.named_parameters():
        src = dict(critic.named_parameters())[n]
        assert torch.allclose(p, 0.02 * src + 0.98 * before[n], atol=1e-6), n
    mid = {n: p.clone() for n, p in slow.model.named_parameters()}
    slow.update()                                                           # count 1: mix 0 -> unchanged
    assert all(torch.equal(p, mid[n]) for n, p in slow.model.named_parameters())
    assert int(slow.count) == 2
    x = torch.randn(3, 40)
    (critic(x).pred().sum() + critic(x).loss(slow(x).pred().detach()).sum()).backward()
    assert all(p.grad is None for p in slow.model.parameters())
    with pytest.raises(ValueError):
        H.SlowCritic(critic, rate=0.6)


# -------------------------------------------------------------------------------------------------------- T-HEAD-1
def _manual(head, x):
    """Hand-written composition: per hidden layer x @ kernel + bias -> RMS norm (eps 1e-4) * scale -> SiLU."""
    h = x
    for i in range(head.mlp.layers):
        lin, nrm = getattr(head.mlp, f"linear{i}"), getattr(head.mlp, f"norm{i}")
        h = h @ lin.kernel + lin.bias
        h = h / torch.sqrt((h * h).mean(-1, keepdim=True) + 1e-4) * nrm.weight
        h = h * torch.sigmoid(h)
    return h


@pytest.mark.parametrize("make,layers,impl,width", [
    (H.RewardHead, 1, "symexp_twohot", 255), (H.PartnerHead, 2, "categorical", 6), (H.Actor, 3, "categorical", 6),
    (H.Critic, 3, "symexp_twohot", 255)])
def test_t_head_1_structure(make, layers, impl, width):
    torch.manual_seed(13)
    head = make(FEAT)
    names = [n for n, _ in head.named_parameters()]
    hidden = [f"mlp.{k}{i}.{p}" for i in range(layers) for k, p in (("linear", "kernel"), ("linear", "bias"),
                                                                       ("norm", "weight"))]
    assert names[:len(hidden)] == hidden and head.mlp.layers == layers
    out = head.head["ego"] if isinstance(head.head, torch.nn.ModuleDict) else head.head
    assert out.impl == impl and out.logits.units == width and out.logits.in_features == 256
    with torch.no_grad():
        for p in head.parameters():
            p.add_(0.1 * torch.randn_like(p))                              # non-trivial values everywhere
    x = torch.randn(4, 3, FEAT)
    h = _manual(head, x)
    assert float((head.mlp(x) - h).abs().max()) <= 1e-5           # float32 rounding of 3 layers (x/rms vs x*rsqrt)
    logits = h @ out.logits.kernel + out.logits.bias
    got = head(x)["ego"].logits if isinstance(head.head, torch.nn.ModuleDict) else head(x).logits
    assert float((got - logits).abs().max()) <= 1e-5
    # only feat enters a head: one positional input of width feat (no action, T-RW-5's structural part)
    assert list(inspect.signature(head.forward).parameters) == ["x"]
    assert head.mlp.linear0.in_features == FEAT


def test_t_head_1_architecture_identity_with_dv3_12m():
    G.verify("init_stats")
    with open(os.path.join(G.GOLDEN_DIR, "init_stats_12m.json"), encoding="utf-8") as f:
        dv3 = json.load(f)
    for prefix, head in (("rew", H.RewardHead(FEAT)), ("pol", H.Actor(FEAT))):
        own = {_gkey(prefix, n): p for n, p in head.named_parameters()}
        ref = {k: v for k, v in dv3.items() if k.startswith(prefix + "/")}
        assert set(own) == set(ref), sorted(set(own) ^ set(ref))
        for k, p in own.items():
            assert list(p.shape) == ref[k]["shape"], k
            if k.endswith("/kernel"):
                assert compute_fans(p.shape)[0] == ref[k]["fanin_dv3"], k
    assert sum(p.numel() for p in H.RewardHead(FEAT).parameters()) == 721_407     # 0.72M
    assert sum(p.numel() for p in H.Actor(FEAT).parameters()) == 789_510          # 0.79M
    assert sum(p.numel() for p in H.Critic(FEAT).parameters()) == 853_503         # 0.85M
    assert sum(p.numel() for p in H.PartnerHead(FEAT).parameters()) == 723_462    # 0.72M


# ------------------------------------------------------------------------------------------------ T-INIT-1 (heads)
def test_t_init_1_heads_pooled_over_10_seeds():
    vals = {}
    for s in range(10):
        torch.manual_seed(s)
        heads = {"rew": H.RewardHead(FEAT), "partner": H.PartnerHead(FEAT), "pol": H.Actor(FEAT), "val": H.Critic(FEAT)}
        x = torch.randn(16, FEAT)
        for name in ("rew", "val"):
            out = heads[name].head
            assert torch.all(out.logits.kernel == 0) and torch.all(out.logits.bias == 0)
            assert torch.equal(heads[name](x).pred(), torch.zeros(16))      # exactly 0 (eager symmetric sum)
        for name, head in heads.items():
            for n, p in head.named_parameters():
                if n.endswith(".bias"):
                    assert torch.all(p == 0), (name, n)
                elif n.endswith(".weight"):
                    assert torch.all(p == 1), (name, n)
                elif not (name in ("rew", "val") and n.startswith("head.")):
                    vals.setdefault((name, n), []).append(p.detach().double().numpy().ravel())
    outscale = {("pol", "head.ego.logits.kernel"): 0.01, ("partner", "head.logits.kernel"): 1.0}
    for (name, n), chunks in vals.items():
        v = np.concatenate(chunks)
        fanin = FEAT if n == "mlp.linear0.kernel" else 256
        expected = WINIT_SCALE * TN_STD / math.sqrt(fanin) * outscale.get((name, n), 1.0)
        assert abs(v.std() / expected - 1) <= 0.02, (name, n, v.std() / expected - 1)
    assert ("pol", "head.ego.logits.kernel") in vals and ("partner", "head.logits.kernel") in vals
