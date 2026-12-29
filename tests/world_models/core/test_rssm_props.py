"""Structural and exact-property tests of RSSMv3.

T-CORE-2  hand-set block weights: the core equals a closed-form, loop-based block GRU (reset / cand / update,
          update = sigmoid(u - 1)) computed independently in float64 (1e-7)
T-CORE-5  block locality. The BlockLinear layers are block-diagonal: perturbing input block k changes only output
          block k (exact). In the core, deter block k reaches the other blocks through exactly two shared paths of
          DV3's architecture: dynin0 (a dense layer on the whole deter) and the RMS statistic of dynhid0norm (one scalar
          per sample over all blocks). With dynin0 removed, a block-k perturbation changes the dynhid0 output only in
          block k, and the normalised other blocks only by one common factor
T-EP-1    rows after is_first equal a fresh start from the initial state; perturbing the previous episode changes
          nothing after the reset (exact)
T-EP-3    a sequence with is_last then is_first: states after the reset are independent of everything before it
          (exact zero gradients, exact equality under perturbation)
T-JA-1    both action keys (ego, partner) change deter; their gradients are non-zero
T-ACT-1   d deter_{t+1} / d action_t at initialisation (12M sizes): non-zero norm for both keys
T-KL-2    straight-through: forward one-hot; gradient = (1 - unimix) * softmax Jacobian times upstream (1e-6)
T-PERF-1  the scanned observe equals a per-step reference; the batched prior over (B, T) equals per-step priors (1e-6)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from world_models.core.distributions import OneHotDist             # noqa: E402
from world_models.core.rssm import RSSMv3, SIZE12M         # noqa: E402

SMALL = dict(deter=16, hidden=4, stoch=3, classes=4, blocks=4)


def small(seed=0, **kw):
    torch.manual_seed(seed)
    return RSSMv3(5, **{**SMALL, **kw})


def seq(m, B=2, T=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    carry = {"deter": torch.randn(B, m.deter, generator=g) * 0.5,
             "stoch": torch.nn.functional.one_hot(torch.randint(0, m.classes, (B, m.stoch), generator=g),
                                                  m.classes).float()}
    tokens = torch.randn(B, T, m.token_dim, generator=g)
    action = {"ego": torch.randint(0, 6, (B, T), generator=g), "partner": torch.randint(0, 6, (B, T), generator=g)}
    index = torch.randint(0, m.classes, (B, T, m.stoch), generator=g)
    return carry, tokens, action, index


def test_t_core_2_closed_form_block_gru():
    m = small(3).double()
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.3)
    N, D, G_, H = 5, m.deter, m.blocks, m.hidden
    deter = torch.randn(N, D, generator=g, dtype=torch.float64)
    stoch = torch.nn.functional.one_hot(torch.randint(0, m.classes, (N, m.stoch), generator=g), m.classes).double()
    action = torch.cat([torch.nn.functional.one_hot(torch.randint(0, 6, (N,), generator=g), 6),
                        torch.nn.functional.one_hot(torch.randint(0, 6, (N,), generator=g), 6)], -1).double()
    out = m.core(deter, stoch, action).detach().numpy()
    # independent reference: explicit loops over blocks and units (NumPy float64)
    P = {k: v.detach().numpy() for k, v in m.named_parameters()}
    silu = lambda x: x / (1 + np.exp(-x))
    rms = lambda x, s: x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-4) * s
    sig = lambda x: 1 / (1 + np.exp(-x))
    dn, st, ac = deter.numpy(), stoch.numpy().reshape(N, -1), action.numpy()
    x0 = silu(rms(dn @ P["dynin0.kernel"] + P["dynin0.bias"], P["dynin0norm.weight"]))
    x1 = silu(rms(st @ P["dynin1.kernel"] + P["dynin1.bias"], P["dynin1norm.weight"]))
    x2 = silu(rms(ac @ P["dynin2.kernel"] + P["dynin2.bias"], P["dynin2norm.weight"]))
    emb = np.concatenate([x0, x1, x2], -1)
    Db = D // G_
    hid = np.zeros((N, D))
    for k in range(G_):
        inp = np.concatenate([dn[:, k * Db:(k + 1) * Db], emb], -1)            # block k: its deter slice + embeddings
        hid[:, k * Db:(k + 1) * Db] = inp @ P["dynhid0.kernel"][k]
    hid = silu(rms(hid + P["dynhid0.bias"], P["dynhid0norm.weight"]))
    gates = np.zeros((N, 3 * D))
    for k in range(G_):
        gates[:, k * 3 * Db:(k + 1) * 3 * Db] = hid[:, k * Db:(k + 1) * Db] @ P["dyngru.kernel"][k]
    gates += P["dyngru.bias"]
    new = np.zeros((N, D))
    for k in range(G_):
        blk = gates[:, k * 3 * Db:(k + 1) * 3 * Db]                              # per block: [reset | cand | update]
        r, c, u = blk[:, :Db], blk[:, Db:2 * Db], blk[:, 2 * Db:]
        r = sig(r); c = np.tanh(r * c); u = sig(u - 1)
        new[:, k * Db:(k + 1) * Db] = u * c + (1 - u) * dn[:, k * Db:(k + 1) * Db]
    assert np.abs(out - new).max() <= 1e-7


def _capture(m, deter, stoch, action):
    cap = {}
    hooks = [getattr(m, n).register_forward_hook(lambda mod, i, o, n=n: cap.__setitem__(n, o.detach().clone()))
             for n in ("dynhid0", "dynhid0norm", "dyngru")]
    m.core(deter, stoch, action)
    for h in hooks:
        h.remove()
    return cap


def test_t_core_5_block_locality():
    m = small(5)
    N = 3
    deter = torch.randn(N, m.deter)
    stoch = torch.nn.functional.one_hot(torch.randint(0, m.classes, (N, m.stoch)), m.classes).float()
    action = torch.zeros(N, m.act_dim); action[:, 2] = 1; action[:, 9] = 1
    Db, G_ = m.deter // m.blocks, m.blocks
    # (a) BlockLinear itself is block-diagonal (dyngru: input block k -> its 3 * Db outputs only)
    x = torch.randn(N, m.deter)
    y = m.dyngru(x).detach()
    for k in range(G_):
        x2 = x.clone(); x2[:, k * Db:(k + 1) * Db] += 1.0
        diff = (m.dyngru(x2).detach() - y).reshape(N, G_, 3 * Db).abs().amax((0, 2))
        assert diff[k] > 0 and all(diff[j] == 0 for j in range(G_) if j != k), (k, diff)
    # (b) the core: with dynin0 present, a block-k perturbation reaches every block
    base_full = _capture(m, deter, stoch, action)
    d2 = deter.clone(); d2[:, :Db] += 1.0
    full = _capture(m, d2, stoch, action)
    assert (full["dyngru"] - base_full["dyngru"]).reshape(N, G_, 3 * Db).abs().amax((0, 2)).min() > 0
    # (c) without dynin0, the only remaining coupling is the common RMS factor of dynhid0norm
    with torch.no_grad():
        m.dynin0.kernel.zero_()
    base = _capture(m, deter, stoch, action)
    for k in range(G_):
        d2 = deter.clone(); d2[:, k * Db:(k + 1) * Db] += 1.0
        c = _capture(m, d2, stoch, action)
        pre = (c["dynhid0"] - base["dynhid0"]).reshape(N, G_, Db).abs().amax((0, 2))
        assert pre[k] > 0 and all(pre[j] == 0 for j in range(G_) if j != k), (k, pre)
        others = [j for j in range(G_) if j != k]
        new = c["dynhid0norm"].reshape(N, G_, Db)[:, others].reshape(N, -1).double()
        old = base["dynhid0norm"].reshape(N, G_, Db)[:, others].reshape(N, -1).double()
        ratio = new / old
        assert ((ratio - ratio[:, :1]).abs() <= 1e-5 * ratio[:, :1].abs()).all()           # one factor per sample
        expect = (base["dynhid0"].double().pow(2).mean(-1) + 1e-4).sqrt() / \
            (c["dynhid0"].double().pow(2).mean(-1) + 1e-4).sqrt()
        assert ((ratio[:, 0] - expect).abs() <= 1e-5 * expect).all()                      # = rms_old / rms_new


def test_t_ep_1_reset_rows_equal_a_fresh_start():
    m = small(6)
    carry, tokens, action, index = seq(m, B=2, T=6)
    reset = torch.zeros(2, 6, dtype=torch.bool); reset[0, 3] = True
    _, _, feat = m.observe(carry, tokens, action, reset, index=index)
    # fresh start from the initial state at t = 3 (reset at its first step)
    r2 = torch.zeros(1, 3, dtype=torch.bool); r2[0, 0] = True
    _, _, f2 = m.observe(m.initial(1), tokens[:1, 3:], {k: v[:1, 3:] for k, v in action.items()}, r2,
                         index=index[:1, 3:])
    for k in feat:
        assert torch.equal(feat[k][0, 3:], f2[k][0])
    # perturbing the previous episode (carry, tokens, actions at t < 3) changes nothing from t = 3 on
    c3 = {k: v + 1.0 for k, v in carry.items()}
    tok3 = tokens.clone(); tok3[:, :3] += 5.0
    act3 = {k: v.clone() for k, v in action.items()}; act3["ego"][:, :3] = (act3["ego"][:, :3] + 1) % 6
    _, _, f3 = m.observe(c3, tok3, act3, reset, index=index)
    for k in feat:
        assert torch.equal(feat[k][0, 3:], f3[k][0, 3:])
        assert not torch.equal(feat[k][1, 3:], f3[k][1, 3:]) or k == "stoch"      # row 1 has no reset: it changes


def test_t_ep_3_cross_episode_sequence_is_independent_after_the_reset():
    m = small(7)
    carry, tokens, action, index = seq(m, B=1, T=8)
    reset = torch.zeros(1, 8, dtype=torch.bool); reset[0, 5] = True         # step 4 is the episode's last step
    tokens = tokens.clone().requires_grad_(True)
    c = {k: v.clone().requires_grad_(True) for k, v in carry.items()}
    _, _, feat = m.observe(c, tokens, action, reset, index=index)
    after = feat["deter"][:, 5:].sum() + feat["logit"][:, 5:].sum() + feat["stoch"][:, 5:].sum()
    after.backward(retain_graph=True)
    assert torch.all(tokens.grad[:, :5] == 0) and tokens.grad[:, 5:].abs().max() > 0
    assert all(torch.all(v.grad == 0) for v in c.values())
    before = feat["deter"][:, :5].sum()
    tokens.grad = None
    g = torch.autograd.grad(before, tokens, retain_graph=True)[0]
    assert g[:, :5].abs().max() > 0


def test_t_ja_1_and_t_act_1_both_action_keys_condition_the_dynamics():
    for kw in (SMALL, SIZE12M):
        torch.manual_seed(11)
        m = RSSMv3(384 if kw is SIZE12M else 5, **kw)          # initialisation, no training
        B = 4
        deter = torch.randn(B, m.deter) * 0.5
        stoch = torch.nn.functional.one_hot(torch.randint(0, m.classes, (B, m.stoch)), m.classes).float()
        base = {"ego": torch.tensor([0, 1, 2, 3]), "partner": torch.tensor([5, 4, 3, 2])}
        emb = m.embed_action(base).requires_grad_(True)
        out = m.core(deter, stoch, emb)
        w = torch.randn(out.shape, generator=torch.Generator().manual_seed(2))
        (out * w).sum().backward()
        g_ego, g_partner = emb.grad[:, :6].norm(), emb.grad[:, 6:].norm()
        assert g_ego > 0 and g_partner > 0, (g_ego, g_partner)
        for key in ("ego", "partner"):                          # forward: each key alone changes deter
            alt = {k: v.clone() for k, v in base.items()}
            alt[key] = (alt[key] + 1) % 6
            assert (m.core(deter, stoch, m.embed_action(alt)) - out).abs().max() > 0


def test_t_kl_2_straight_through_gradient():
    torch.manual_seed(12)
    logits = torch.randn(5, 3, 7, dtype=torch.float64, requires_grad=True)
    u = torch.randn(5, 3, 7, dtype=torch.float64)
    d = OneHotDist(logits, 0.01)
    s = d.sample(generator=torch.Generator().manual_seed(1))
    assert torch.equal(s.detach(), torch.nn.functional.one_hot(s.detach().argmax(-1), 7).to(s.dtype))
    (s * u).sum().backward()
    p = torch.softmax(logits.detach(), -1)
    jac_t_u = p * (u - (p * u).sum(-1, keepdim=True))                    # softmax Jacobian (symmetric) times u
    assert (logits.grad - 0.99 * jac_t_u).abs().max() <= 1e-6


def test_t_perf_1_scan_equals_per_step_reference():
    m = small(13)
    carry, tokens, action, index = seq(m, B=3, T=7)
    reset = torch.zeros(3, 7, dtype=torch.bool); reset[1, 2] = True
    c, ent, feat = m.observe(carry, tokens, action, reset, index=index)
    cc, steps = carry, []
    for t in range(7):
        cc, _, f = m.observe_step(cc, tokens[:, t], {k: v[:, t] for k, v in action.items()}, reset[:, t],
                                  index=index[:, t])
        steps.append(f)
    for k in feat:
        ref = torch.stack([s[k] for s in steps], 1)
        assert (feat[k] - ref).abs().max() <= 1e-6
    batched = m.prior(feat["deter"])
    per_step = torch.stack([m.prior(feat["deter"][:, t]) for t in range(7)], 1)
    assert (batched - per_step).abs().max() <= 1e-6


def test_architecture_metadata():
    m = RSSMv3(384, **SIZE12M)
    assert m.config["arch_family"] == "dv3" and m.config["deter"] == 2048 and m.config["blocks"] == 8
    assert m.deter // m.blocks == 256 and (m.stoch, m.classes) == (32, 16)
    assert tuple(m.dyngru.kernel.shape) == (8, 256, 768)
