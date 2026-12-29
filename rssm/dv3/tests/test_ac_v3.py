"""Tests of the actor-critic losses: T-AC-1..7, T-RW-4 and the actor-critic configuration.

Golden cases (DV3 e3f0224, eager golden set; parameters copied, outputs and gradients compared with the goldens.py
tolerances):
  lambda_return                      T-AC-5   random last / term inside the sequence; the val argument has no effect
  imag_loss_os0 / imag_loss_nd       T-AC-1 (policy), T-AC-6 (value incl. slowreg), T-RW-4, retnorm update, metrics
  repl_loss_os0 / repl_loss_nd       T-AC-7   incl. an episode boundary (is_last) inside the sequence
  normalize_perc / _debias           T-AC-4   lo / hi / scale over 50 batches (rssm/normalize.py, unchanged)
  imag_loss / repl_loss              outscale-1 stress variants (values up to ~1e6), the harness's "numerical-range"
                                     kind (np_reference.py): forward values with the golden tolerance; gradients against a
                                     float64 evaluation of the same computation (see the note below)
T-AC-2  actor distribution: probabilities are softmax(logits), no unimix
T-AC-3  imagination weights: cumprod(con) with con = 1 - 1/333 (contdisc), to 1e-7
ac_losses  composition of agent.py:188-240: start order, boot = imagination return at each start, the constant
           continuation (no continue head), loss shapes and the scaled total

Note on the test procedure for the stress variants. They are sensitive to the
last bits of the float32 TwoHot bin table: their predictions of ~1e6 come from largely cancelling sums over bins up to
+-4.85e8. The port's bins agree with DreamerV3's within 2e-6 relative (the bins test T-TH-1 allows 1e-5) but are not
bit-identical, and the bits that differ depend on the torch version. In repl_loss this moves the largest gradient
difference from the golden to 1.9e-4 x max|golden| on torch 1.12.1 (val.mlp.norm0.weight; 5.9e-5 with DreamerV3's bins
substituted) and to 2.1e-5 on torch 2.5.1; the golden itself is within 2.5e-5 of a float64 evaluation that uses
DreamerV3's bins. For the two stress variants the test therefore requires every gradient within 1e-4 x max|g| of a
float64 evaluation of the same computation (the port's bins), and the golden within 1e-3 of it; the decisive golden
comparisons of the critic path are the _os0 and _nd cases.
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from rssm.dv3 import dists as D                                           # noqa: E402
from rssm.dv3.tests import goldens as G                                         # noqa: E402
from rssm.dv3 import heads as H                                           # noqa: E402
from rssm.dv3 import imagine as I                                         # noqa: E402
from rssm.dv3 import losses as L                                          # noqa: E402
from rssm.dv3.nets import load_dv3_params                                 # noqa: E402
from rssm.normalize import Normalize, make_advnorm, make_retnorm, make_valnorm   # noqa: E402

AC_CASES = ["lambda_return", "imag_loss", "imag_loss_os0", "imag_loss_nd", "repl_loss", "repl_loss_os0",
            "repl_loss_nd", "normalize_perc", "normalize_perc_debias"]
STRESS = ("imag_loss", "repl_loss")
F64_GRAD_RTOL, GOLDEN_F64_RTOL = 1e-4, 1e-3


def check_all(results):
    bad = [msg for ok, msg in results if not ok]
    assert not bad, "\n".join(bad)
    assert results


def _gkey(prefix, name):
    return f"grad.param.{prefix}/" + name.replace(".", "/").replace("/weight", "/scale")


def test_golden_files_match_the_stage1_manifest():
    for c in AC_CASES:
        G.verify(c)


# ----------------------------------------------------------------------------------------- float64 evaluation
class _TwoHot64(D.TwoHotDist):
    """TwoHotDist without the float32 casts (reference evaluation only)."""

    def __init__(self, logits, bins):
        self.logits, self.probs, self.bins = logits, torch.softmax(logits, -1), bins

    def loss(self, target):
        target = target.detach().to(self.bins.dtype)
        bins, n = self.bins, self.bins.shape[0]
        below = ((bins <= target[..., None]).long().sum(-1) - 1).clamp(0, n - 1)
        above = (n - (bins > target[..., None]).long().sum(-1)).clamp(0, n - 1)
        equal = below == above
        one = torch.ones_like(target)
        d_below = torch.where(equal, one, (bins[below] - target).abs())
        d_above = torch.where(equal, one, (bins[above] - target).abs())
        total = d_below + d_above
        tgt = F.one_hot(below, n) * (d_above / total)[..., None] + F.one_hot(above, n) * (d_below / total)[..., None]
        return -(tgt * (self.logits - torch.logsumexp(self.logits, -1, keepdim=True))).sum(-1)


class _Cat64(D.CategoricalDist):
    def __init__(self, logits):
        self.logits = logits


def _dists(head, x, f64):
    """head(x) as in the port (float32) or with float64 distributions on a float64 copy of the head."""
    if not f64:
        return head(x)
    h = head.mlp(x)
    if isinstance(head.head, torch.nn.ModuleDict):
        return {k: _Cat64(m.logits(h)) for k, m in head.head.items()}
    return _TwoHot64(head.head.logits(h), D.twohot_bins(255).double())


def _ac_heads(P, names, dtype):
    heads = {"pol": H.MLPHead(80, {"ego": "categorical"}, 3, 16, classes={"ego": 6}, outscale=0.01),
             "val": H.MLPHead(80, "symexp_twohot", 3, 16, outscale=1.0),
             "slowval": H.MLPHead(80, "symexp_twohot", 3, 16, outscale=1.0)}
    out = {}
    for name in names:
        used = load_dv3_params(heads[name], P, name)
        assert len(used) == len(list(heads[name].parameters()))
        out[name] = heads[name].to(dtype)
    return out


def _inp(d, key, dtype):
    return torch.as_tensor(np.asarray(d["in." + key])).to(dtype).requires_grad_(True)


def run_imag(case, dtype=torch.float32):
    d = G.load(case)
    P = G.params(d)
    hd = _ac_heads(P, ("pol", "val", "slowval"), dtype)
    retnorm = make_retnorm()
    retnorm.lo.fill_(float(P["retnorm/lo/value"]))
    retnorm.hi.fill_(float(P["retnorm/hi/value"]))
    f64 = dtype == torch.float64
    x = {k: _inp(d, k, dtype) for k in ("feat", "rew", "con")}
    act = {"ego": torch.as_tensor(d["in.act.ego"]).long()}
    los, outs, mets = L.imag_loss(act, x["rew"], x["con"], _dists(hd["pol"], x["feat"], f64),
                                  _dists(hd["val"], x["feat"], f64), _dists(hd["slowval"], x["feat"], f64), retnorm,
                                  make_valnorm(), make_advnorm(), True, **L.IMAG_LOSS_KW)
    scalar = los["policy"].mean() + los["value"].mean()
    scalar.backward()
    grads = {f"{p}.{n}": (q.grad, _gkey(p, n)) for p in ("pol", "val", "slowval") for n, q in hd[p].named_parameters()}
    grads.update({"in." + k: (v.grad, "grad.in." + k) for k, v in x.items()})
    return d, hd, los, outs, mets, scalar, retnorm, grads


def run_repl(case, dtype=torch.float32):
    d = G.load(case)
    P = G.params(d)
    hd = _ac_heads(P, ("val", "slowval"), dtype)
    f64 = dtype == torch.float64
    x = {k: _inp(d, k, dtype) for k in ("feat", "rew", "boot")}
    last, term = torch.as_tensor(d["in.last"]), torch.as_tensor(d["in.term"])
    los, outs, _ = L.repl_loss(last, term, x["rew"], x["boot"], _dists(hd["val"], x["feat"], f64),
                               _dists(hd["slowval"], x["feat"], f64), make_valnorm(), True, **L.REPL_LOSS_KW)
    scalar = los["repval"].mean()
    scalar.backward()
    grads = {f"{p}.{n}": (q.grad, _gkey(p, n)) for p in ("val", "slowval") for n, q in hd[p].named_parameters()}
    grads.update({"in." + k: (v.grad, "grad.in." + k) for k, v in x.items()})
    return d, hd, los, outs, scalar, grads


def _grad_results(case, grads, d, grads64=None):
    if case not in STRESS:
        return [G.cmp_grad(n, g, d[k]) for n, (g, k) in grads.items()]
    res = []                                       # stress variants against the float64 evaluation
    for n, (g, k) in grads.items():
        ref = np.zeros(d[k].shape) if grads64[n][0] is None else grads64[n][0].detach().double().numpy()
        got = np.zeros(d[k].shape) if g is None else g.detach().double().numpy()
        gold = d[k].astype(np.float64)
        scale = float(np.abs(ref).max())
        if scale == 0.0:
            ok = float(np.abs(got).max()) == 0.0 and float(np.abs(gold).max()) == 0.0
            res.append((ok, f"{n}: float64 gradient exactly 0 ({'ok' if ok else 'FAIL'})"))
            continue
        e_port, e_gold = float(np.abs(got - ref).max()) / scale, float(np.abs(gold - ref).max()) / scale
        ok = e_port <= F64_GRAD_RTOL and e_gold <= GOLDEN_F64_RTOL
        res.append((ok, f"{n}: port-f64 {e_port:.3g}, golden-f64 {e_gold:.3g} ({'ok' if ok else 'FAIL'})"))
    return res


# ------------------------------------------------------------------------------- T-AC-1, T-AC-6, T-RW-4 (golden)
@pytest.mark.parametrize("case", ["imag_loss_os0", "imag_loss_nd", "imag_loss"])
def test_t_ac_1_t_ac_6_imag_loss_golden(case):
    d, hd, los, outs, mets, scalar, retnorm, grads = run_imag(case)
    res = [G.cmp_fwd("losses.policy", los["policy"], d["out.losses.policy"]),
           G.cmp_fwd("losses.value", los["value"], d["out.losses.value"]),
           G.cmp_fwd("ret", outs["ret"], d["out.ret"]), G.cmp_fwd("scalar", scalar, d["scalar"])]
    res += [G.cmp_fwd("metrics." + k, mets[k], d["out.metrics." + k]) for k in ("adv", "adv_std", "ret", "weight")]
    offset, scale = retnorm.stats()
    res += [G.cmp_fwd("retnorm_stats.0", offset, d["out.retnorm_stats.0"]),
            G.cmp_fwd("retnorm_stats.1", scale, d["out.retnorm_stats.1"]),
            G.cmp_fwd("retnorm.lo after", retnorm.lo, d["state_after.retnorm/lo/value"]),
            G.cmp_fwd("retnorm.hi after", retnorm.hi, d["state_after.retnorm/hi/value"])]
    feat = G.t(d["in.feat"])
    if "out.val_pred" in d:
        res += [G.cmp_fwd("val_pred", hd["val"](feat).pred(), d["out.val_pred"]),
                G.cmp_fwd("slowval_pred", hd["slowval"](feat).pred(), d["out.slowval_pred"])]
    compared = {k for k in d if k.startswith("out.")}
    assert compared <= {"out.losses.policy", "out.losses.value", "out.ret", "out.metrics.adv", "out.metrics.adv_std",
                        "out.metrics.ret", "out.metrics.weight", "out.retnorm_stats.0", "out.retnorm_stats.1",
                        "out.val_pred", "out.slowval_pred"}, "an output of the case is not compared"
    grads64 = run_imag(case, torch.float64)[-1] if case in STRESS else None
    res += _grad_results(case, grads, d, grads64)
    rn = [k for k in d if k.startswith("grad.param.retnorm/")]          # the normaliser state: sg in DV3
    assert len(rn) == 2 and all(np.all(d[k] == 0) for k in rn)
    assert len([k for k in d if k.startswith("grad.")]) == len(grads) + len(rn)
    # slowtar False: the slow critic gets no gradient; the weights and the advantage are stop-gradients
    for n, (g, _) in grads.items():
        if n.startswith("slowval.") or n in ("in.con", "in.rew"):
            assert g is None or float(g.abs().max()) == 0.0, n
    check_all(res)


@pytest.mark.parametrize("case", ["repl_loss_os0", "repl_loss_nd", "repl_loss"])
def test_t_ac_7_repl_loss_golden_with_a_boundary_inside_the_sequence(case):
    d, hd, los, outs, scalar, grads = run_repl(case)
    last = d["in.last"]
    assert last[:, :-1].any(), "the case has no boundary inside the sequence"
    res = [G.cmp_fwd("losses.repval", los["repval"], d["out.losses.repval"]), G.cmp_fwd("ret", outs["ret"], d["out.ret"]),
           G.cmp_fwd("scalar", scalar, d["scalar"])]
    feat = G.t(d["in.feat"])
    if "out.val_pred" in d:
        res += [G.cmp_fwd("val_pred", hd["val"](feat).pred(), d["out.val_pred"]),
                G.cmp_fwd("slowval_pred", hd["slowval"](feat).pred(), d["out.slowval_pred"])]
    grads64 = run_repl(case, torch.float64)[-1] if case in STRESS else None
    res += _grad_results(case, grads, d, grads64)
    assert len([k for k in d if k.startswith("grad.")]) == len(grads)
    check_all(res)
    # weight = ~last: the loss is exactly 0 at the is_last steps (golden and port)
    m = last[:, :-1]
    assert np.all(d["out.losses.repval"][m] == 0) and torch.all(los["repval"][torch.as_tensor(m)] == 0)
    assert torch.all(los["repval"][~torch.as_tensor(m)] != 0)


# ---------------------------------------------------------------------------------------------- T-AC-5 (golden)
def test_t_ac_5_lambda_return_golden_random_last_and_term():
    d = G.load("lambda_return")
    last, term = d["in.last"], d["in.term"]
    assert last[:, 1:-1].any() and term[:, 1:-1].any(), "no boundary inside the sequence"
    x = {k: G.t(d["in." + k], k in ("rew", "val", "boot")) for k in ("last", "term", "rew", "val", "boot")}
    ret = L.lambda_return(x["last"], x["term"], x["rew"], x["val"], x["boot"], 0.997, 0.95)
    ret.sum().backward()
    res = [G.cmp_fwd("ret", ret, d["out.ret"]), G.cmp_fwd("scalar", ret.sum(), d["scalar"])]
    res += [G.cmp_grad("in." + k, x[k].grad, d["grad.in." + k]) for k in ("rew", "val", "boot")]
    check_all(res)
    assert x["val"].grad is None or torch.all(x["val"].grad == 0)        # val is unused (as in DV3)
    assert np.array_equal(d["out.ret_val_changed"], d["out.ret"])
    ret2 = L.lambda_return(x["last"], x["term"], x["rew"], x["val"] + 5.0, x["boot"], 0.997, 0.95)
    assert torch.equal(ret2, ret)
    with pytest.raises(ValueError):
        L.lambda_return(x["last"], x["term"], x["rew"][:, 1:], x["val"], x["boot"], 0.997, 0.95)


def test_t_ac_5_lambda_return_recursion_by_hand():
    """rets[t] = rew[t+1] + live[t] * ((1 - cont[t]) * boot[t+1] + cont[t] * rets[t+1]) with live = (1 - term[t+1]) disc,
    cont = (1 - last[t+1]) lam, rets[T-1] = boot[T-1], in float64."""
    gen = torch.Generator().manual_seed(5)
    B, T, disc, lam = 3, 9, 0.997, 0.95
    rew, boot = torch.randn(B, T, generator=gen, dtype=torch.float64), torch.randn(B, T, generator=gen, dtype=torch.float64)
    last = torch.rand(B, T, generator=gen) < 0.2
    term = last & (torch.rand(B, T, generator=gen) < 0.5)
    ret = L.lambda_return(last, term, rew, rew, boot, disc, lam)
    want = torch.zeros(B, T - 1, dtype=torch.float64)
    nxt = boot[:, -1]
    for t in reversed(range(T - 1)):
        live = (1 - term[:, t + 1].double()) * disc
        cont = (1 - last[:, t + 1].double()) * lam
        nxt = rew[:, t + 1] + live * ((1 - cont) * boot[:, t + 1] + cont * nxt)
        want[:, t] = nxt
    assert torch.allclose(ret, want, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------------------------- T-AC-4 (golden)
@pytest.mark.parametrize("case,debias", [("normalize_perc", False), ("normalize_perc_debias", True)])
def test_t_ac_4_return_normaliser_over_50_batches(case, debias):
    d = G.load(case)
    P = G.params(d)
    n = make_retnorm() if not debias else Normalize("perc", rate=0.01, limit=1.0, perclo=5.0, perchi=95.0, debias=True)
    n.lo.fill_(float(P["retnorm/lo/value"]))
    n.hi.fill_(float(P["retnorm/hi/value"]))
    if debias:
        n.corr.fill_(float(P["retnorm/corr/value"]))
    xs = torch.as_tensor(d["in.xs"])
    assert xs.shape[0] == 50
    stats = torch.stack([torch.stack(n(x, True)) for x in xs])
    res = [G.cmp_fwd("stats (offset, scale) per batch", stats, d["out.stats"]),
           G.cmp_fwd("lo after", n.lo, d["state_after.retnorm/lo/value"]),
           G.cmp_fwd("hi after", n.hi, d["state_after.retnorm/hi/value"])]
    if debias:
        res.append(G.cmp_fwd("corr after", n.corr, d["state_after.retnorm/corr/value"]))
    check_all(res)
    assert torch.all(stats[:, 1] >= 1.0)                                        # limit 1
    lo, hi = n.lo.clone(), n.hi.clone()
    n(xs[0] * 100, False)                                                       # update=False leaves the state
    assert torch.equal(n.lo, lo) and torch.equal(n.hi, hi)


# ------------------------------------------------------------------------------------------- T-RW-4 (indexing)
def test_t_rw_4_imag_loss_reads_the_reward_of_t_to_t_plus_1_at_t_plus_1():
    """The golden equality is test_t_ac_1_t_ac_6_imag_loss_golden. Here: rew[:, 0] (the start state's own reward) has
    exactly no effect; a change of rew[:, t] (t >= 1) changes ret[:, t - 1] by the same amount and no later return."""
    d = G.load("imag_loss_nd")
    P = G.params(d)
    hd = _ac_heads(P, ("pol", "val", "slowval"), torch.float32)
    feat, con = G.t(d["in.feat"]), G.t(d["in.con"])
    act = {"ego": torch.as_tensor(d["in.act.ego"]).long()}

    def go(rew):
        retnorm = make_retnorm()
        retnorm.lo.fill_(float(P["retnorm/lo/value"]))
        retnorm.hi.fill_(float(P["retnorm/hi/value"]))
        with torch.no_grad():
            return L.imag_loss(act, rew, con, hd["pol"](feat), hd["val"](feat), hd["slowval"](feat), retnorm,
                               make_valnorm(), make_advnorm(), True, **L.IMAG_LOSS_KW)
    rew = G.t(d["in.rew"])
    los0, out0, _ = go(rew)
    r = rew.clone()
    r[:, 0] += 7.0
    los1, out1, _ = go(r)
    assert torch.equal(out1["ret"], out0["ret"])
    assert all(torch.equal(los1[k], los0[k]) for k in los0)
    for t in range(1, rew.shape[1]):
        r = rew.clone()
        r[:, t] += 0.5
        _, out2, _ = go(r)
        assert torch.equal(out2["ret"][:, t:], out0["ret"][:, t:]), t
        assert torch.allclose(out2["ret"][:, t - 1] - out0["ret"][:, t - 1], torch.full((4,), 0.5), atol=1e-5), t


# --------------------------------------------------------------------------------------------------- T-AC-2
def test_t_ac_2_actor_probabilities_are_softmax_of_logits_without_unimix():
    torch.manual_seed(21)
    actor = H.Actor(80)
    with torch.no_grad():
        actor.head["ego"].logits.kernel.normal_(0, 1.0)
    x = torch.randn(64, 80)
    dist = actor(x)["ego"]
    raw = actor.head["ego"].logits(actor.mlp(x))
    assert isinstance(dist, D.CategoricalDist) and torch.equal(dist.logits, raw)    # no unimix transform
    probs = torch.softmax(raw, -1)
    assert float(probs.min()) < 0.01 / 6 * 0.5                                       # far below a 1% unimix floor
    a = torch.randint(0, 6, (64,))
    assert torch.equal(dist.logp(a), torch.log_softmax(raw, -1).gather(-1, a[:, None])[:, 0])
    assert torch.equal(dist.entropy(), -(torch.softmax(raw, -1) * torch.log_softmax(raw, -1)).sum(-1))
    gen = torch.Generator().manual_seed(4)
    ref = torch.multinomial(probs, 1, generator=torch.Generator().manual_seed(4))[:, 0]
    assert torch.equal(dist.sample(gen), ref)                                        # samples from softmax(logits)
    assert dist.classes == 6


# --------------------------------------------------------------------------------------------------- T-AC-3
def test_t_ac_3_imagination_weights_cumprod_of_the_constant_continuation():
    con = torch.full((5, 16), 1 - 1 / 333)
    w = L.imag_weight(con)
    want = (1 - 1 / 333) ** np.arange(1, 17, dtype=np.float64)
    assert np.abs(w.double().numpy() - want[None]).max() <= 1e-7
    assert torch.equal(w, torch.cumprod(con, 1))                                     # contdisc: disc = 1
    gen = torch.Generator().manual_seed(2)
    c = torch.rand(3, 9, generator=gen)
    assert torch.equal(L.imag_weight(c), torch.cumprod(c, 1))
    # without contdisc DV3 divides by disc = 1 - 1/horizon after the product (agent.py:401-402)
    disc = 1 - 1 / 333
    assert torch.allclose(L.imag_weight(c, contdisc=False), torch.cumprod(disc * c, 1) / disc, rtol=0, atol=1e-7)


# ------------------------------------------------------------------------------------------------ configuration
def test_actor_critic_configuration_equals_dv3_configs_yaml():
    """configs.yaml (e3f0224) lines 86-116: loss_scales, horizon, contdisc, imag_length, imag_last, imag_loss,
    repl_loss, slowvalue, retnorm, valnorm, advnorm, ac_grads False, repval_loss / repval_grad True."""
    assert L.AC_LOSS_SCALES == {"policy": 1.0, "value": 1.0, "repval": 0.3}
    assert L.HORIZON == 333 and L.CONTDISC is True and I.IMAG_HORIZON == 15
    assert L.IMAG_LOSS_KW == dict(contdisc=True, slowtar=False, horizon=333, lam=0.95, actent=3e-4, slowreg=1.0)
    assert L.REPL_LOSS_KW == dict(slowtar=False, horizon=333, lam=0.95, slowreg=1.0)
    r = make_retnorm()
    assert (r.impl, r.rate, r.limit, r.perclo, r.perchi, r.debias) == ("perc", 0.01, 1.0, 5.0, 95.0, False)
    for n in (make_valnorm(), make_advnorm()):
        assert (n.impl, n.rate, n.limit) == ("none", 0.01, 1e-8)
        assert [float(v) for v in n.stats()] == [0.0, 1.0]
    s = H.SlowCritic(H.Critic(80))
    assert (s.rate, s.every) == (0.02, 1)
    import inspect
    assert inspect.signature(I.imagine).parameters["nlast"].default == 0           # imag_last 0: all T starts
    assert inspect.signature(L.lambda_return).parameters.keys() == {"last", "term", "rew", "val", "boot", "disc",
                                                                     "lam"}


# -------------------------------------------------------------------------------------- ac_losses composition
def _small_setup(seed=0, B=3, T=7):
    from rssm.dv3.tests.test_imagine_v3 import make_batch, make_models
    wm, actor, critic, slow = make_models(seed)
    b = make_batch(B, T, seed + 1)
    mask = L.partner_ce_mask(b["is_last"])
    _, _, outs = L.wm_loss(wm, wm.rssm.initial(B), b["obs"], b["prevact"], b["is_first"], b["reward"],
                           b["action"]["partner"], mask, index=b["index"])
    return wm, actor, critic, slow, b, outs


def test_ac_losses_composition_start_order_boot_and_total():
    B, T = 3, 7
    wm, actor, critic, slow, b, wout = _small_setup(B=B, T=T)
    retnorm, valnorm, advnorm = make_retnorm(), make_valnorm(), make_advnorm()
    before = copy.deepcopy(retnorm)
    total, losses, outs = L.ac_losses(wm, actor, critic, slow, retnorm, valnorm, advnorm, wout["feat"],
                                      wout["entries"], b["reward"], b["is_last"], torch.zeros_like(b["is_last"]),
                                      generator=torch.Generator().manual_seed(9))
    img = outs["imagination"]
    assert img["shape"] == (B, T)
    assert losses["policy"].shape == losses["value"].shape == (B, T) and losses["repval"].shape == (B, T - 1)
    assert torch.equal(total, sum(L.AC_LOSS_SCALES[k] * v.mean() for k, v in losses.items()))
    # start order: imagined trajectory b * T + t starts at the posterior state (b, t)
    for k in ("deter", "stoch", "logit"):
        assert torch.equal(img["feat"][k][:, 0], wout["feat"][k].reshape(B * T, *wout["feat"][k].shape[2:]))
    # the imagination part recomputed from the returned trajectories (constant continuation: no continue head)
    con = torch.full((B * T, I.IMAG_HORIZON + 1), 1 - 1 / 333)
    inp = img["tensor"]
    los, iout, _ = L.imag_loss({"ego": img["action"]["ego"]}, img["reward"], con, actor(inp), critic(inp), slow(inp),
                               before, valnorm, advnorm, True, **L.IMAG_LOSS_KW)
    for k in ("policy", "value"):
        assert torch.equal(losses[k], los[k].mean(1).reshape(B, T)), k
    assert torch.equal(outs["imag_ret"], iout["ret"]) and torch.equal(outs["weight"], iout["weight"])
    assert torch.equal(retnorm.lo, before.lo) and torch.equal(retnorm.hi, before.hi)
    # replay part: boot[b, t] = imagination return of the trajectory that starts at (b, t), first step
    x = wm.rssm.feat2tensor(wout["feat"])
    boot = iout["ret"][:, 0].reshape(B, T)
    rl, rout, _ = L.repl_loss(b["is_last"], torch.zeros_like(b["is_last"]), b["reward"], boot, critic(x), slow(x), valnorm, True,
                              **L.REPL_LOSS_KW)
    assert torch.equal(losses["repval"], rl["repval"]) and torch.equal(outs["repl_ret"], rout["ret"])
    # scales
    t2, l2, _ = L.ac_losses(wm, actor, critic, slow, make_retnorm(), valnorm, advnorm, wout["feat"], wout["entries"],
                            b["reward"], b["is_last"], torch.zeros_like(b["is_last"]), generator=torch.Generator().manual_seed(9),
                            scales={"repval": 0.0, "policy": 2.0})
    assert torch.equal(t2, 2.0 * l2["policy"].mean() + l2["value"].mean())


def test_ac_losses_retnorm_update_flag():
    wm, actor, critic, slow, b, wout = _small_setup()
    for update in (True, False):
        retnorm = make_retnorm()
        L.ac_losses(wm, actor, critic, slow, retnorm, make_valnorm(), make_advnorm(), wout["feat"], wout["entries"],
                    b["reward"], b["is_last"], torch.zeros_like(b["is_last"]), update=update,
                    generator=torch.Generator().manual_seed(1))
        changed = bool(retnorm.lo != 0) or bool(retnorm.hi != 0)
        assert changed == update
