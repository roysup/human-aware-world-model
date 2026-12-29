"""Golden tests: RSSMv3 and the latent distributions against DreamerV3 e3f0224 (eager golden set).

Identical parameters are copied from the golden files; samples are teacher-forced from the JAX samples; scalars are
recomputed in torch with the golden weights and differentiated with autograd. Every forward output of a case and
every gradient (all parameters and all differentiated inputs) is compared (goldens.py tolerances).

T-CORE-1  _core on 50 (deter, stoch, action) triples, incl. an action entry of 2.5 (action / max(1, |action|))
T-CORE-3  observe / _observe, incl. reset rows (row 0 at t = 0, row 1 at t = 3)
T-CORE-4  _prior
T-KL-1    OneHot (unimix) mixed logits, logp, entropy, kl, straight-through sample and pred; Categorical logp / entropy / kl
T-KL-3    RSSM.loss dyn / rep with free nats 1 and 0, the dyn-only and rep-only gradients, exact zeros
also      imagine with action arrays and with a callable policy (sg(carry)), DictConcat with unavailable (-1) actions
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from tests.world_models.core import goldens as G  # noqa: E402
from world_models.core.distributions import CategoricalDist, OneHotDist  # noqa: E402
from world_models.core.rssm import RSSMv3                        # noqa: E402

CASES = ["rssm_core", "rssm_prior", "rssm_observe", "rssm_imagine", "rssm_imagine_policy", "rssm_loss_fn1",
         "rssm_loss_fn0", "rssm_loss_dyn_only", "rssm_loss_rep_only", "dictconcat", "outs"]


def _name(key):
    layer, leaf = key.split("/", 1)[1].rsplit("/", 1)
    return layer + "." + {"kernel": "kernel", "bias": "bias", "scale": "weight"}[leaf]


def build(d, free_nats=1.0):
    """RSSMv3 at the golden sizes with every golden dyn/* parameter copied in (each must have a torch counterpart)."""
    torch.manual_seed(0)
    m = RSSMv3(G.NTOK, **G.SMALL, free_nats=free_nats)
    own = dict(m.named_parameters())
    used = {}
    for k, v in G.params(d, "dyn/").items():
        name = _name(k)
        assert name in own, f"golden {k} has no torch parameter"
        assert tuple(own[name].shape) == v.shape, (k, own[name].shape, v.shape)
        with torch.no_grad():
            own[name].copy_(torch.as_tensor(v))
        used[k] = name
    return m, used


def check_all(results):
    bad = [msg for ok, msg in results if not ok]
    assert not bad, "\n".join(bad)
    assert results


def param_grads(m, used, d):
    own = dict(m.named_parameters())
    return [G.cmp_grad(k, own[n].grad, d["grad.param." + k]) for k, n in used.items()]


def test_golden_files_match_the_stage1_manifest():
    m = G.manifest()
    assert m["dv3_commit"] == "e3f02248693a79dc8b0ebd62c93683888ddaccfe" and m["mode"] == "eager" \
        and m["harness_version"] == "1.1"
    for c in CASES + ["init_stats"]:
        G.verify(c)


def test_t_core_1_core_50_triples():
    d = G.load("rssm_core")
    m, used = build(d)
    deter, stoch, action = (G.t(d[f"in.{k}"], True) for k in ("deter", "stoch", "action"))
    assert d["in.action"].max() == 2.5
    out = m.core(deter, stoch, action)
    s = (out * G.t(d["w.deter"])).sum()
    s.backward()
    r = [G.cmp_fwd("out", out, d["out."]), G.cmp_fwd("scalar", s, d["scalar"])]
    r += [G.cmp_grad(f"in.{k}", x.grad, d[f"grad.in.{k}"]) for k, x in
          (("deter", deter), ("stoch", stoch), ("action", action))]
    r += param_grads(m, used, d)
    assert len(used) == 14
    check_all(r)


def test_t_core_4_prior():
    d = G.load("rssm_prior")
    m, used = build(d)
    deter = G.t(d["in.deter"], True)
    out = m.prior(deter)
    s = (out * G.t(d["w.logit"])).sum()
    s.backward()
    check_all([G.cmp_fwd("logit", out, d["out."]), G.cmp_fwd("scalar", s, d["scalar"]),
               G.cmp_grad("in.deter", deter.grad, d["grad.in.deter"])] + param_grads(m, used, d))


def _seq(d):
    carry = {"deter": G.t(d["in.carry.deter"]), "stoch": G.t(d["in.carry.stoch"])}
    action = {"ego": G.t(d["in.action.ego"]), "partner": G.t(d["in.action.partner"])}
    return carry, G.t(d["in.tokens"], True), action, G.t(d["in.reset"])


def test_t_core_3_observe_with_resets():
    d = G.load("rssm_observe")
    m, used = build(d)
    carry, tokens, action, reset = _seq(d)
    assert reset[0, 0] and reset[1, 3] and reset.sum() == 2
    c, ent, feat = m.observe(carry, tokens, action, reset, index=G.onehot_index(d["out.feat.stoch"]))
    s = sum((feat[k] * G.t(d[f"w.{k}"])).sum() for k in ("deter", "logit", "stoch"))
    s.backward()
    r = [G.cmp_fwd(f"carry.{k}", c[k], d[f"out.carry.{k}"]) for k in ("deter", "stoch")]
    r += [G.cmp_fwd(f"entries.{k}", ent[k], d[f"out.entries.{k}"]) for k in ("deter", "stoch")]
    r += [G.cmp_fwd(f"feat.{k}", feat[k], d[f"out.feat.{k}"]) for k in ("deter", "logit", "stoch")]
    r += [G.cmp_fwd("scalar", s, d["scalar"]), G.cmp_grad("in.tokens", tokens.grad, d["grad.in.tokens"])]
    r += param_grads(m, used, d)
    assert len(used) == 19
    check_all(r)


def test_imagine_with_action_arrays():
    d = G.load("rssm_imagine")
    m, used = build(d)
    carry = {"deter": G.t(d["in.carry.deter"], True), "stoch": G.t(d["in.carry.stoch"], True)}
    policy = {"ego": G.t(d["in.policy.ego"]), "partner": G.t(d["in.policy.partner"])}
    c, feat, act = m.imagine(carry, policy, policy["ego"].shape[1], index=G.onehot_index(d["out.feat.stoch"]))
    s = sum((feat[k] * G.t(d[f"w.{k}"])).sum() for k in ("deter", "logit", "stoch"))
    s.backward()
    r = [G.cmp_fwd(f"carry.{k}", c[k], d[f"out.carry.{k}"]) for k in ("deter", "stoch")]
    r += [G.cmp_fwd(f"feat.{k}", feat[k], d[f"out.feat.{k}"]) for k in ("deter", "logit", "stoch")]
    r += [G.cmp_fwd(f"action.{k}", act[k].float(), d[f"out.action.{k}"]) for k in ("ego", "partner")]
    r += [G.cmp_fwd("scalar", s, d["scalar"])]
    r += [G.cmp_grad(f"in.carry.{k}", carry[k].grad, d[f"grad.in.carry.{k}"]) for k in ("deter", "stoch")]
    r += param_grads(m, used, d)
    check_all(r)


def test_imagine_with_a_callable_policy_sees_the_detached_carry():
    """rssm_imagine_policy: DV3 samples the joint action from a policy head on sg(carry). The policy head is not under test here; its
    sampled actions are teacher-forced here. The golden gradients of the policy-head parameters are exactly zero
    (discrete samples carry no gradient), and the dynamics gradients must match."""
    d = G.load("rssm_imagine_policy")
    m, used = build(d)
    carry = {"deter": G.t(d["in.carry.deter"], True), "stoch": G.t(d["in.carry.stoch"], True)}
    acts = {"ego": G.t(d["out.action.ego"]), "partner": G.t(d["out.action.partner"])}
    seen, step = [], [0]

    def policy(c):
        seen.append(all(not v.requires_grad for v in c.values()))
        i = step[0]; step[0] += 1
        return {k: v[:, i] for k, v in acts.items()}
    H = acts["ego"].shape[1]
    c, feat, act = m.imagine(carry, policy, H, index=G.onehot_index(d["out.feat.stoch"]))
    assert seen == [True] * H
    s = sum((feat[k] * G.t(d[f"w.{k}"])).sum() for k in ("deter", "logit", "stoch"))
    s.backward()
    r = [G.cmp_fwd(f"carry.{k}", c[k], d[f"out.carry.{k}"]) for k in ("deter", "stoch")]
    r += [G.cmp_fwd(f"feat.{k}", feat[k], d[f"out.feat.{k}"]) for k in ("deter", "logit", "stoch")]
    r += [G.cmp_fwd("scalar", s, d["scalar"])]
    r += [G.cmp_grad(f"in.carry.{k}", carry[k].grad, d[f"grad.in.carry.{k}"]) for k in ("deter", "stoch")]
    r += param_grads(m, used, d)
    pol = [k for k in d if k.startswith("grad.param.pol/")]
    assert len(pol) == 13 and all(np.all(d[k] == 0) for k in pol)
    check_all(r)


@pytest.mark.parametrize("case,free_nats", [("rssm_loss_fn1", 1.0), ("rssm_loss_fn0", 0.0),
                                            ("rssm_loss_dyn_only", 0.0), ("rssm_loss_rep_only", 0.0)])
def test_t_kl_3_loss(case, free_nats):
    d = G.load(case)
    wdyn, wrep = {"rssm_loss_dyn_only": (1.0, 0.0), "rssm_loss_rep_only": (0.0, 1.0)}.get(case, (1.0, 0.1))
    m, used = build(d, free_nats)
    carry, tokens, action, reset = _seq(d)
    c, ent, losses, feat, mets, prior = m.loss(carry, tokens, action, reset, index=G.onehot_index(d["out.feat.stoch"]))
    s = losses["dyn"].mean() * wdyn + losses["rep"].mean() * wrep
    s.backward()
    r = [G.cmp_fwd(f"losses.{k}", losses[k], d[f"out.losses.{k}"]) for k in ("dyn", "rep")]
    r += [G.cmp_fwd(f"metrics.{k}", mets[k], d[f"out.metrics.{k}"]) for k in ("dyn_ent", "rep_ent")]
    r += [G.cmp_fwd("prior_logit", prior, d["out.prior_logit"])]
    r += [G.cmp_fwd(f"feat.{k}", feat[k], d[f"out.feat.{k}"]) for k in ("deter", "logit", "stoch")]
    r += [G.cmp_fwd("scalar", s, d["scalar"]), G.cmp_grad("in.tokens", tokens.grad, d["grad.in.tokens"])]
    r += param_grads(m, used, d)
    assert len(used) == 27
    check_all(r)
    own = dict(m.named_parameters())
    prior_params = [n for n in own if n.startswith(("prior", "priorlogit"))]
    if case == "rssm_loss_rep_only":                     # rep never reaches the prior (sg(prior)): exact zeros
        assert all(own[n].grad is None or torch.all(own[n].grad == 0) for n in prior_params)
        assert all(np.all(d["grad.param.dyn/" + n.rsplit(".", 1)[0].replace(".", "/") + "/" +
                            {"kernel": "kernel", "bias": "bias", "weight": "scale"}[n.rsplit(".", 1)[1]]] == 0)
                   for n in prior_params)
    if case == "rssm_loss_dyn_only":                     # dyn reaches the posterior through the samples
        assert all(float(own[n].grad.abs().max()) > 0 for n in own if n.startswith(("obs0.", "obslogit.")))


def test_t_kl_3_free_nats_clip_gives_exact_zero_gradient():
    d = G.load("rssm_loss_fn1")
    m, _ = build(d, 1.0)
    carry, tokens, action, reset = _seq(d)
    _, _, losses, _, _, _ = m.loss(carry, tokens, action, reset, index=G.onehot_index(d["out.feat.stoch"]))
    raw_d = np.asarray(d["out.losses.dyn"])
    clipped = np.argwhere(raw_d == 1.0)
    free = np.argwhere(raw_d > 1.0)
    assert len(clipped) and len(free)
    for (b, t_), expect_zero in ((clipped[0], True), (free[0], False)):
        m.zero_grad()
        tok = tokens.detach().clone().requires_grad_(True)
        _, _, l2, _, _, _ = m.loss(carry, tok, action, reset, index=G.onehot_index(d["out.feat.stoch"]))
        l2["dyn"][b, t_].backward()
        gmax = max(float(p.grad.abs().max()) for p in m.parameters() if p.grad is not None)
        assert (gmax == 0.0 and float(tok.grad.abs().max()) == 0.0) if expect_zero else gmax > 0


def test_t_kl_1_onehot_and_categorical():
    d = G.load("outs")
    lg, lg2 = G.t(d["in.lg"], True), G.t(d["in.lg2"], True)
    ev = G.t(d["in.ev"])
    a, b, c = OneHotDist(lg, 0.01), OneHotDist(lg2, 0.01), CategoricalDist(lg, 0.0)
    smp = a.sample(index=G.onehot_index(d["out.onehot_sample"]))
    o = {"onehot_logits_mixed": a.logits, "onehot_logp": a.logp(ev), "onehot_entropy": a.entropy(),
         "onehot_kl": a.kl(b), "onehot_sample": smp, "onehot_pred": a.pred(),
         "cat_logp": c.logp(ev.argmax(-1)), "cat_entropy": c.entropy(), "cat_kl": c.kl(CategoricalDist(lg2))}
    r = [G.cmp_fwd(k, v, d[f"out.{k}"]) for k, v in o.items()]
    # the golden scalar adds a twohot term (input tl, tested in test_heads_v3.py) that does not depend on lg / lg2
    s = o["onehot_logp"].sum() + o["onehot_entropy"].sum() + o["onehot_kl"].sum() + (smp * torch.arange(5.0)).sum()
    s.backward()
    r += [G.cmp_grad("in.lg", lg.grad, d["grad.in.lg"]), G.cmp_grad("in.lg2", lg2.grad, d["grad.in.lg2"])]
    check_all(r)


def test_dictconcat_joint_action_with_unavailable_entries():
    d = G.load("dictconcat")
    m = RSSMv3(G.NTOK, **G.SMALL)
    emb = m.embed_action({"partner": G.t(d["in.x.partner"]), "ego": G.t(d["in.x.ego"])})
    assert torch.equal(emb, G.t(d["out."]))
    assert list(m.act_space) == ["ego", "partner"]                 # sorted keys, as DictConcat
