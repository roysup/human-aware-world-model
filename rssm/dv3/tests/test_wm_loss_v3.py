"""Tests of the world-model loss: T-RW-3, T-RW-5, T-JA-2, T-JA-3, T-GRAD-1 (WM part),
T-PERF-1 (encoder / heads part), the loss scales and the incoming-reward indexing.

Sequences follow the replay convention: obs[t] is observed, ego_action[t] / partner_action[t] are taken after
observing obs[t], reward[t] is the INCOMING reward of obs[t], and the RSSM receives prevact[t] = action[t - 1]
(agent.py _apply_replay_context). Latent samples are teacher-forced (index) where exact comparisons are made.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from rssm.dv3.tests import goldens as G                                          # noqa: E402
from rssm.dv3 import losses as L                                           # noqa: E402
from rssm.dv3.dists import TwoHotDist                                      # noqa: E402
from rssm.dv3.obs import ObsSpec                                           # noqa: E402

SPEC = ObsSpec()
B, T = 3, 7


def rand_obs(gen, *lead):
    o = torch.zeros(*lead, 26, 5, 4)
    for c in SPEC.binary:
        o[..., c, :, :] = torch.randint(0, 2, (*lead, 5, 4), generator=gen).float()
    for c, k in SPEC.count.items():
        o[..., c, :, :] = torch.randint(0, k, (*lead, 5, 4), generator=gen).float()
    return o


def make_wm(seed=0):
    torch.manual_seed(seed)
    wm = L.WorldModel(rssm_kw=dict(G.SMALL))
    with torch.no_grad():                         # the zero-initialised reward output would hide reward paths
        wm.reward_head.head.logits.kernel.normal_(0, 0.05)
    return wm


def make_batch(seed=1):
    gen = torch.Generator().manual_seed(seed)
    act = {"ego": torch.randint(0, 6, (B, T), generator=gen), "partner": torch.randint(0, 6, (B, T), generator=gen)}
    ctx = {k: torch.randint(0, 6, (B,), generator=gen) for k in act}           # action before the window
    batch = {
        "obs": rand_obs(gen, B, T),
        "action": act,
        "prevact": {k: torch.cat([ctx[k][:, None], v[:, :-1]], 1) for k, v in act.items()},
        "is_first": torch.zeros(B, T, dtype=torch.bool),
        "is_last": torch.zeros(B, T, dtype=torch.bool),
        "reward": torch.randn(B, T, generator=gen) * 3,
        "index": torch.randint(0, G.SMALL["classes"], (B, T, G.SMALL["stoch"]), generator=gen),
    }
    batch["is_first"][:, 0] = True
    batch["is_first"][1, 4] = True                # an episode boundary inside row 1: is_last at 3, is_first at 4
    batch["is_last"][1, 3] = True
    batch["is_last"][2, T - 1] = True
    return batch


def run(wm, b, scales=None):
    mask = L.partner_ce_mask(b["is_last"])
    return L.wm_loss(wm, wm.rssm.initial(B), b["obs"], b["prevact"], b["is_first"], b["reward"],
                     b["action"]["partner"], mask, scales=scales, index=b["index"])


def heads(wm, outs):
    x = wm.rssm.feat2tensor(outs["feat"])
    return {"post": outs["feat"]["logit"], "deter": outs["feat"]["deter"], "stoch": outs["feat"]["stoch"],
            "rew": wm.reward_head(x).pred(), "partner": wm.partner_head(x).logits, "dec": wm.decoder(x)}


# ----------------------------------------------------------------------------------------------- scales and totals
def test_loss_scales_and_total():
    assert L.WM_LOSS_SCALES == {"rec": 1.0, "rew": 1.0, "dyn": 1.0, "rep": 0.1, "partner": 1.0}
    wm = make_wm()
    assert wm.rssm.free_nats == 1.0
    total, losses, outs = run(wm, make_batch())
    terms = outs["terms"]
    assert set(terms) == set(losses) == {"rec", "rew", "dyn", "rep", "partner"}         # no continue term (no continue head)
    assert all(v.shape == (B, T) for v in losses.values())
    for k in ("rec", "rew", "dyn", "rep"):
        assert torch.equal(terms[k], losses[k].mean())
    assert torch.equal(total, sum(L.WM_LOSS_SCALES[k] * terms[k] for k in terms))
    assert torch.all(losses["dyn"] >= 1.0) and torch.all(losses["rep"] >= 1.0)          # free nats 1
    total2, _, outs2 = run(wm, make_batch(), scales={"rep": 0.0, "partner": 2.0})
    assert all(torch.equal(outs2["terms"][k], terms[k]) for k in terms)
    assert torch.equal(total2, sum({**L.WM_LOSS_SCALES, "rep": 0.0, "partner": 2.0}[k] * terms[k] for k in terms))


def test_reward_loss_uses_the_incoming_reward_of_the_same_step():
    wm = make_wm()
    b = make_batch()
    _, losses, outs = run(wm, b)
    x = wm.rssm.feat2tensor(outs["feat"])
    ref = TwoHotDist(wm.reward_head(x).logits, wm.reward_head.head.bins).loss(b["reward"])
    assert torch.equal(losses["rew"], ref)
    shifted = TwoHotDist(wm.reward_head(x).logits[:, :-1], wm.reward_head.head.bins).loss(b["reward"][:, 1:])
    assert not torch.allclose(losses["rew"][:, :-1], shifted)


# --------------------------------------------------------------------------------------------------------- T-RW-3
@pytest.mark.parametrize("t", [0, 2, 5])
def test_t_rw_3_no_leakage_from_future_inputs(t):
    wm = make_wm()
    b = make_batch()
    _, losses, outs = run(wm, b)
    ref = heads(wm, outs)
    gen = torch.Generator().manual_seed(100 + t)
    p = {k: (v.clone() if torch.is_tensor(v) else {kk: vv.clone() for kk, vv in v.items()}) for k, v in b.items()}
    p["obs"][:, t + 1:] = rand_obs(gen, B, T - t - 1)
    for k in ("ego", "partner"):
        p["prevact"][k][:, t + 1:] = torch.randint(0, 6, (B, T - t - 1), generator=gen)
        p["action"][k][:, t + 1:] = torch.randint(0, 6, (B, T - t - 1), generator=gen)
    p["is_first"][:, t + 1:] = torch.rand(B, T - t - 1, generator=gen) < 0.5
    p["is_last"][:, t + 1:] = torch.rand(B, T - t - 1, generator=gen) < 0.5
    p["reward"][:, t + 1:] = torch.randn(B, T - t - 1, generator=gen) * 10
    p["index"][:, t + 1:] = torch.randint(0, G.SMALL["classes"], (B, T - t - 1, G.SMALL["stoch"]), generator=gen)
    _, losses2, outs2 = run(wm, p)
    new = heads(wm, outs2)
    for k in ref:
        assert torch.equal(ref[k][:, :t + 1], new[k][:, :t + 1]), k                        # exact, steps <= t
    for k in losses:                                                                       # and every loss term
        assert torch.equal(losses[k][:, :t + 1], losses2[k][:, :t + 1]), k
    assert not torch.equal(ref["deter"][:, t + 1:], new["deter"][:, t + 1:])             # the perturbation is live


# --------------------------------------------------------------------------------------------------------- T-RW-5
def test_t_rw_5_reward_head_reads_feat_only():
    wm = make_wm()
    b = make_batch()
    seen = []
    hook = wm.reward_head.register_forward_hook(lambda m, inp, out: seen.append(inp))
    _, _, outs = run(wm, b)
    hook.remove()
    assert len(seen) == 1 and len(seen[0]) == 1                                            # one input tensor
    assert torch.equal(seen[0][0], wm.rssm.feat2tensor(outs["feat"]))
    assert wm.reward_head.mlp.linear0.in_features == wm.feat_dim == G.SMALL["deter"] + 4 * 4
    # perturbing actions at fixed feat leaves the reward prediction and the reward loss unchanged (exact)
    real = wm.rssm.loss
    fixed = real(wm.rssm.initial(B), wm.encode(b["obs"]), b["prevact"], b["is_first"], b["index"])
    wm.rssm.loss = lambda *a, **k: fixed
    try:
        _, l1, _ = run(wm, b)
        p = dict(b)
        p["prevact"] = {k: (v + 1) % 6 for k, v in b["prevact"].items()}
        p["action"] = {k: (v + 2) % 6 for k, v in b["action"].items()}
        _, l2, _ = run(wm, p)
    finally:
        wm.rssm.loss = real
    assert torch.equal(l1["rew"], l2["rew"]) and torch.equal(l1["rec"], l2["rec"])
    assert not torch.equal(l1["partner"], l2["partner"])                                  # its target changed


# --------------------------------------------------------------------------------------------------------- T-JA-2
@pytest.mark.parametrize("t", [1, 4])
def test_t_ja_2_partner_logits_at_t_do_not_see_the_partner_action_at_t(t):
    wm = make_wm()
    b = make_batch()
    b["is_first"][1, 4] = False                                       # no reset at t + 1, so a'_t enters the core
    b["is_last"][1, 3] = False
    _, losses, outs = run(wm, b)
    ref = heads(wm, outs)["partner"]
    p = {k: (v.clone() if torch.is_tensor(v) else {kk: vv.clone() for kk, vv in v.items()}) for k, v in b.items()}
    p["action"]["partner"][:, t] = (b["action"]["partner"][:, t] + 3) % 6                  # a'_t ...
    p["prevact"]["partner"][:, t + 1] = p["action"]["partner"][:, t]                       # ... enters at t + 1
    _, _, outs2 = run(wm, p)
    new = heads(wm, outs2)["partner"]
    assert torch.equal(ref[:, :t + 1], new[:, :t + 1])                                     # exact
    assert not torch.equal(ref[:, t + 1], new[:, t + 1])
    # the loss path: with the CE target a'_t kept and only its effect on the dynamics changed, the partner CE of
    # steps <= t is unchanged (the predictor of step t cannot read a later feat)
    q = {k: (v.clone() if torch.is_tensor(v) else {kk: vv.clone() for kk, vv in v.items()}) for k, v in b.items()}
    q["prevact"]["partner"][:, t + 1] = (b["prevact"]["partner"][:, t + 1] + 3) % 6
    _, losses3, _ = run(wm, q)
    assert torch.equal(losses["partner"][:, :t + 1], losses3["partner"][:, :t + 1])
    assert not torch.equal(losses["partner"][:, t + 1], losses3["partner"][:, t + 1])


# --------------------------------------------------------------------------------------------------------- T-JA-3
def test_t_ja_3_partner_ce_excludes_is_last_steps_exact_count():
    wm = make_wm()
    b = make_batch()
    mask = L.partner_ce_mask(b["is_last"])
    assert int(mask.sum()) == B * T - 2
    _, losses, outs = run(wm, b)
    assert float(outs["partner_count"]) == B * T - 2
    assert float(losses["partner"][1, 3]) == 0.0 and float(losses["partner"][2, T - 1]) == 0.0
    assert torch.all(losses["partner"][mask] > 0)
    assert torch.equal(outs["terms"]["partner"], losses["partner"].sum() / (B * T - 2))
    # targets at masked steps are never read; act_valid narrows the mask further
    p = dict(b)
    p["action"] = {k: v.clone() for k, v in b["action"].items()}
    p["action"]["partner"][1, 3] = 5 - p["action"]["partner"][1, 3]
    p["action"]["partner"][2, T - 1] = 5 - p["action"]["partner"][2, T - 1]
    _, l2, o2 = run(wm, p)
    assert torch.equal(l2["partner"], losses["partner"]) and torch.equal(o2["terms"]["partner"], outs["terms"]["partner"])
    valid = torch.ones(B, T, dtype=torch.bool)
    valid[0, 2] = False
    assert int(L.partner_ce_mask(b["is_last"], valid).sum()) == B * T - 3
    # gradient: a masked step contributes nothing to the partner head
    wm.zero_grad()
    m0 = torch.zeros(B, T, dtype=torch.bool)
    m0[1, 3] = True                                                                         # only a masked step
    _, l3, o3 = L.wm_loss(wm, wm.rssm.initial(B), b["obs"], b["prevact"], b["is_first"], b["reward"],
                          b["action"]["partner"], m0 & mask, index=b["index"])
    assert float(o3["partner_count"]) == 0.0 and float(o3["terms"]["partner"]) == 0.0
    o3["terms"]["partner"].backward()
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in wm.partner_head.parameters())


# ------------------------------------------------------------------------------------------------ T-GRAD-1 (WM)
def _grads(wm, term):
    wm.zero_grad()
    _, losses, outs = run(wm, make_batch())
    outs["terms"][term].backward()
    return {n: (0.0 if p.grad is None else float(p.grad.abs().max())) for n, p in wm.named_parameters()}


def test_t_grad_1_world_model_paths():
    wm = make_wm()
    g = {k: _grads(wm, k) for k in ("rec", "rew", "partner", "dyn", "rep")}
    enc = [n for n in g["rec"] if n.startswith("encoder.")]
    for k in ("rec", "rew", "partner"):                       # reach the encoder (reward_grad True: no stop-gradient)
        assert all(g[k][n] > 0 for n in enc), (k, [n for n in enc if g[k][n] == 0])
        assert g[k]["rssm.obs0.kernel"] > 0 and g[k]["rssm.dyngru.kernel"] > 0, k
    own = {"rec": "decoder.", "rew": "reward_head.", "partner": "partner_head."}
    for k, prefix in own.items():                             # each term trains its own head and no other head
        assert all(v > 0 for n, v in g[k].items() if n.startswith(prefix)), k
        for other in set(own.values()) - {prefix}:
            assert all(v == 0.0 for n, v in g[k].items() if n.startswith(other)), (k, other)
    # at initialisation every KL is below the free nats, so dyn / rep give exactly zero gradient everywhere (T-KL-3)
    for k in ("dyn", "rep"):
        assert all(v == 0.0 for v in g[k].values()), k
    # without the clip (free nats 0): the KL terms train no head; rep gives exactly zero gradient to the prior
    torch.manual_seed(0)
    wm0 = L.WorldModel(rssm_kw=dict(G.SMALL, free_nats=0.0))
    g0 = {k: _grads(wm0, k) for k in ("dyn", "rep")}
    for k in ("dyn", "rep"):
        assert all(v == 0.0 for n, v in g0[k].items() if n.startswith(tuple(own.values()))), k
    prior = [n for n in g0["rep"] if n.startswith("rssm.prior")]
    assert prior and all(g0["rep"][n] == 0.0 for n in prior)      # sg(prior) in rep
    assert all(g0["dyn"][n] > 0 for n in prior if n.endswith("kernel"))
    assert all(g0["rep"][n] > 0 for n in g0["rep"] if n.startswith("encoder.") and n.endswith("weight")
               and "conv" in n)                                    # rep trains the posterior and the encoder


def test_t_grad_1_world_model_at_12m_size_is_finite():
    torch.manual_seed(0)
    wm = L.WorldModel()
    gen = torch.Generator().manual_seed(3)
    obs = rand_obs(gen, 2, 3)
    act = {k: torch.randint(0, 6, (2, 3), generator=gen) for k in ("ego", "partner")}
    first = torch.zeros(2, 3, dtype=torch.bool)
    first[:, 0] = True
    total, losses, outs = L.wm_loss(wm, wm.rssm.initial(2), obs, act, first, torch.zeros(2, 3), act["partner"],
                                    torch.ones(2, 3, dtype=torch.bool), generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(total)
    assert torch.equal(losses["rew"], losses["rew"][0, 0].expand(2, 3))  # zero-init reward head: same loss everywhere
    total.backward()
    assert all(torch.isfinite(p.grad).all() for p in wm.parameters() if p.grad is not None)


# ------------------------------------------------------------------------------------- T-PERF-1 (encoder and heads)
def test_t_perf_1_batched_encoder_and_heads_equal_a_per_step_reference():
    """wm_loss runs the encoder on all (B, T) before the scan and the decoder and heads on all (B, T) after it; the
    reference applies them one time step at a time. (1) The loss terms are exactly the batched modules applied to the
    batched tokens / feat. (2) Batched == per-step is compared in float64 copies of the modules on the same inputs
    (obs; the batched run's feat), with the bound 1e-6. In float32, a matmul over B*T rows and one over B rows
    may round differently depending on the BLAS kernel (a float32 comparison can differ by ~1.2e-6, e.g. with torch
    2.5.1 and MKL, for partner logits of order 1); that rounding is not what the test checks. The RSSM part (the scan
    equals the per-step loop, exactly) is T-PERF-1 in test_rssm_props.py."""
    import copy
    wm = make_wm()
    b = make_batch()
    total, losses, outs = run(wm, b)
    x = wm.rssm.feat2tensor(outs["feat"])
    assert torch.equal(outs["tokens"], wm.encode(b["obs"]))
    assert torch.equal(losses["rec"], wm.likelihood.nll(wm.decoder(x), b["obs"]))
    assert torch.equal(losses["rew"], wm.reward_head(x).loss(b["reward"]))
    enc, dec, rew, par = (copy.deepcopy(m).double() for m in (wm.encoder, wm.decoder, wm.reward_head, wm.partner_head))
    obs, x64 = b["obs"].double(), x.detach().double()

    def outputs(o, xx, o_raw):
        return {"tokens": enc(SPEC.normalize(o)), "rec": wm.likelihood.nll(dec(xx), o_raw),
                "rew_logits": rew.head.logits(rew.mlp(xx)), "partner_logits": par.head.logits(par.mlp(xx))}
    with torch.no_grad():
        batched = outputs(obs, x64, b["obs"])
        steps = [outputs(obs[:, t], x64[:, t], b["obs"][:, t]) for t in range(T)]
    for k, v in batched.items():
        ref = torch.stack([s[k] for s in steps], 1)
        assert v.dtype == torch.float64 and v.shape == ref.shape, k
        assert float((v - ref).abs().max()) <= 1e-6, k
