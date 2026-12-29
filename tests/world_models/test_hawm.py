"""Tests of HAWM (world_models). CPU, tiny preset unless stated.

H1   parameter counts and feature layout of the real preset equal the expected values: WM = `--model wm` (joint-action
     world model with a teammate head, internal variant) 9,838,212; HAWM 10,626,436; HAWM-noCond (`hawm --ac-input env`,
     internal ablation) 10,560,900; WM-cap (`wmcap`, internal ablation) 10,100,612; feat 2560 / 2688;
     z_env = feat[2048:2560], z_team = feat[2560:].
H2   head routing: the decoder reads only [h, z_env], the ToM head only z_team, reward / actor / critic the full feat
     (noCond: actor / critic only [h, z_env]) -- checked by perturbing each part of the feature.
H3   per-factor KL: the loss's dyn / rep equal max(1, KL_env) + max(1, KL_team) computed independently, and the two
     factors' posteriors / priors are distinct networks with the specified shapes.
H4   gradients: one combined_step gives every optimised parameter a finite gradient (HAWM, noCond, WM-cap); the
     team posterior / prior receive gradient; the ToM CE alone reaches the team posterior, the core and the encoder but
     not the decoder or the env posterior / prior.
H5   causality (training path): perturbing a'_t (the target), a'_{t+1}, a_t and x_{t+1} leaves the posterior state,
     ToM logits, actor and critic outputs at steps <= t bitwise unchanged (the replay window convention: prevact[t] =
     a_{t-1}).
H6   causality (policy path) and training-policy equivalence: RSSMStateV3 step by step gives the training observe's
     posterior (same random stream); perturbing the partner action recorded AFTER step t does not change step t.
H7   imagination: with scripted actions and latent indices, world_models.core.imagination equals a manual recurrence of the shared
     core over [z_env, z_team] and the joint action; the policy's teammate action depends only on z_team.
H8   coupling: z_team_t changes h_{t+1}, the env prior at t+1 and the decoder output at t+1 (perturbation and gradient).
"""
from __future__ import annotations

import copy

import pytest
import torch

from world_models.core.imagination import imagine, make_policy
from world_models.core.losses import ac_losses, partner_ce_mask, wm_loss
from world_models.core.training import build_modules, combined_step

OBS = (26, 5, 4)


def modules(model="hawm", ac_input="full", preset="tiny", seed=0):
    torch.manual_seed(seed)
    return build_modules(preset, OBS, "cpu", model=model, ac_input=ac_input)


def batch(B=2, L=9, seed=1):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, 2, (B, L) + OBS, generator=g).float()
    obs[:, :, 16:21] = torch.randint(0, 3, (B, L, 5, 5, 4), generator=g).float()
    b = {"obs": obs, "reward": torch.randn(B, L, generator=g),
         "is_first": torch.zeros(B, L, dtype=torch.bool), "is_last": torch.zeros(B, L, dtype=torch.bool),
         "is_terminal": torch.zeros(B, L, dtype=torch.bool),
         "ego_action": torch.randint(0, 6, (B, L), generator=g), "partner_action": torch.randint(0, 6, (B, L), generator=g),
         "act_valid": torch.ones(B, L, dtype=torch.bool), "deter": torch.zeros(B, L, 0), "stoch": None}
    b["is_first"][:, 1] = True
    return b


def with_latents(m, b):
    r = m.wm.rssm
    B, L = b["obs"].shape[:2]
    b = dict(b)
    b["deter"] = torch.zeros(B, L, r.deter).half()
    b["stoch"] = torch.zeros(B, L, r.stoch, dtype=torch.long)
    return b


def observe_feat(m, b, index):
    wm = m.wm
    carry = wm.rssm.initial(b["obs"].shape[0])
    tokens = wm.encode(b["obs"])
    prevact = {"ego": torch.cat([torch.zeros_like(b["ego_action"][:, :1]), b["ego_action"][:, :-1]], 1),
               "partner": torch.cat([torch.zeros_like(b["partner_action"][:, :1]), b["partner_action"][:, :-1]], 1)}
    _, _, feat = wm.rssm.observe(carry, tokens, prevact, b["is_first"], index=index)
    return wm.rssm.feat2tensor(feat), feat


# ------------------------------------------------------------------------------------------------------------------ H1
def test_h1_parameter_counts_real_preset():
    want = {("wm", "full"): 9_838_212, ("hawm", "full"): 10_626_436, ("hawm", "env"): 10_560_900,
            ("wmcap", "full"): 10_100_612}
    for (model, aci), n in want.items():
        m = modules(model, aci, preset="dv3-12m-coop")
        assert sum(p.numel() for p in m.params) == n, (model, aci)
    m = modules("hawm", preset="dv3-12m-coop")
    r = m.wm.rssm
    assert (r.deter, r.env_stoch, r.team_stoch, r.classes) == (2048, 32, 8, 16)
    assert (m.wm.env_feat_dim, m.wm.feat_dim, m.wm.team_dim) == (2560, 2688, 128)
    assert m.wm.decoder.start == 0 and m.wm.decoder.stop == 2560
    assert m.wm.partner_head.start == 2560 and m.wm.partner_head.stop == 2688
    assert m.wm.rssm.dynin1.in_features == 640


# ------------------------------------------------------------------------------------------------------------------ H2
@pytest.mark.parametrize("aci", ["full", "env"])
def test_h2_head_routing(aci):
    m = modules("hawm", aci)
    wm, r = m.wm, m.wm.rssm
    x = torch.randn(5, wm.feat_dim)
    parts = {"h": slice(0, r.deter), "z_env": slice(r.deter, wm.env_feat_dim), "z_team": slice(wm.env_feat_dim, None)}
    heads = {"decoder": lambda y: wm.decoder(y), "tom": lambda y: wm.partner_head(y).logits,
             "reward": lambda y: wm.reward_head(y).pred(),
             "actor": lambda y: m.actor(y)["ego"].logits, "critic": lambda y: m.critic(y).pred()}
    with torch.no_grad():
        for p in m.wm.reward_head.parameters():
            p.normal_()                       # the zero-initialised heads would hide their inputs
        for p in m.critic.parameters():
            p.normal_()
    reads = {"decoder": {"h", "z_env"}, "tom": {"z_team"}, "reward": {"h", "z_env", "z_team"},
             "actor": {"h", "z_env", "z_team"} if aci == "full" else {"h", "z_env"},
             "critic": {"h", "z_env", "z_team"} if aci == "full" else {"h", "z_env"}}
    with torch.no_grad():
        for name, f in heads.items():
            base = f(x)
            base = base if isinstance(base, torch.Tensor) else torch.as_tensor(base)
            for part, s in parts.items():
                y = x.clone()
                y[:, s] += 1.0
                out = f(y)
                changed = not torch.equal(base, out)
                assert changed == (part in reads[name]), (name, part)


# ------------------------------------------------------------------------------------------------------------------ H3
def test_h3_per_factor_kl_and_networks():
    m = modules("hawm")
    r = m.wm.rssm
    names = dict(r.named_children())
    for k in ("obs0", "obslogit", "teamobs0", "teamobslogit", "prior0", "prior1", "priorlogit", "teamprior0",
              "teamprior1", "teampriorlogit"):
        assert k in names, k
    assert r.obslogit.units == r.env_stoch * r.classes and r.teamobslogit.units == r.team_stoch * r.classes
    assert r.priorlogit.units == r.env_stoch * r.classes and r.teampriorlogit.units == r.team_stoch * r.classes
    b = batch()
    tokens = m.wm.encode(b["obs"])
    prevact = {"ego": b["ego_action"], "partner": b["partner_action"]}
    carry = r.initial(2)
    torch.manual_seed(5)
    _, _, kl, feat, mets, prior = r.loss(carry, tokens, prevact, b["is_first"])
    pe, pt = r.split(feat["logit"])
    qe, qt = r.split(prior)
    clamp = lambda x: torch.clamp(x, min=1.0)
    dyn = clamp(r.dist(pe).kl(r.dist(qe))) + clamp(r.dist(pt).kl(r.dist(qt)))
    assert torch.allclose(kl["dyn"], dyn) and torch.allclose(kl["rep"], dyn)
    assert {"kl_env", "kl_team", "ent_post_env", "ent_post_team"} <= set(mets)


# ------------------------------------------------------------------------------------------------------------------ H4
@pytest.mark.parametrize("model,aci", [("hawm", "full"), ("hawm", "env"), ("wmcap", "full"), ("wm", "full")])
def test_h4_every_parameter_gets_a_gradient(model, aci):
    m = modules(model, aci)
    b = with_latents(m, batch())
    for p in m.params:
        p.grad = None
    loss_params = {id(p): n for n, p in list(m.wm.named_parameters()) + [("actor." + n, p) for n, p in
                                                                         m.actor.named_parameters()]
                   + [("critic." + n, p) for n, p in m.critic.named_parameters()]}
    # combined_step zeroes the grads before backward and steps the optimiser at lr; lr 0 keeps the parameters
    torch.manual_seed(3)
    combined_step(m, b, 0.0)
    missing = [loss_params[id(p)] for p in m.params if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing
    zero = [loss_params[id(p)] for p in m.params if p.grad is not None and float(p.grad.abs().sum()) == 0.0]
    # Allowed exact zeros: (i) layers upstream of the zero-initialised reward / critic outputs (DV3 outscale 0);
    # (ii) the team prior while KL_team is below its free nats (the clamp max(1, KL) has zero gradient there, the
    # designed per-factor free-nats behaviour; the next test checks the prior's gradient with the clamp inactive).
    assert all(("reward_head" in z or "critic" in z or "teamprior" in z) for z in zero), zero


def test_h4_team_prior_trained_when_kl_exceeds_free_nats():
    m = modules("hawm")
    m.wm.rssm.free_nats = 0.0
    b = with_latents(m, batch())
    torch.manual_seed(3)
    combined_step(m, b, 0.0)
    r = m.wm.rssm
    assert float(r.teampriorlogit.kernel.grad.abs().sum()) > 0 and float(r.teamprior0.kernel.grad.abs().sum()) > 0


def test_h4_tom_ce_routing():
    m = modules("hawm")
    wm, r = m.wm, m.wm.rssm
    b = batch()
    for p in m.params:
        p.grad = None
    tokens = wm.encode(b["obs"])
    prevact = {"ego": b["ego_action"], "partner": b["partner_action"]}
    torch.manual_seed(4)
    _, _, _, feat, _, _ = r.loss(r.initial(2), tokens, prevact, b["is_first"])
    x = r.feat2tensor(feat)
    ce = torch.nn.functional.cross_entropy(wm.partner_head(x).logits.reshape(-1, 6), b["partner_action"].reshape(-1))
    ce.backward()
    g = lambda mod: sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
    assert g(r.teamobs0) > 0 and g(r.teamobslogit) > 0 and g(wm.encoder) > 0 and g(r.dyngru) > 0
    # never: the decoder and both priors (they do not feed the ToM prediction)
    assert g(wm.decoder) == 0 and g(r.priorlogit) == 0 and g(r.teampriorlogit) == 0
    # the env posterior at t-1 does reach z_team_t through the shared core (designed coupling) ...
    assert g(r.obslogit) > 0
    # ... but not within a single step (no recurrent path): T = 1
    for p in m.params:
        p.grad = None
    torch.manual_seed(4)
    _, _, _, feat1, _, _ = r.loss(r.initial(2), wm.encode(b["obs"][:, :1]), {k: v[:, :1] for k, v in prevact.items()},
                                  b["is_first"][:, :1])
    ce1 = torch.nn.functional.cross_entropy(wm.partner_head(r.feat2tensor(feat1)).logits.reshape(-1, 6),
                                            b["partner_action"][:, :1].reshape(-1))
    ce1.backward()
    assert g(r.obslogit) == 0 and g(r.obs0) == 0 and g(r.teamobslogit) > 0


# ------------------------------------------------------------------------------------------------------------------ H5
def test_h5_causality_training_path():
    m = modules("hawm")
    b = batch(B=2, L=9)
    b["is_first"][:] = False
    b["is_first"][:, 0] = True
    T = b["obs"].shape[1]
    idx = torch.randint(0, m.wm.rssm.classes, (2, T, m.wm.rssm.stoch))
    with torch.no_grad():
        x0, _ = observe_feat(m, b, idx)
        out0 = (m.wm.partner_head(x0).logits, m.actor(x0)["ego"].logits, m.critic(x0).pred())
    for t in range(1, T - 1):
        for what in ("partner_t", "partner_t1", "ego_t", "obs_t1"):
            b2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
            if what == "partner_t":
                b2["partner_action"][:, t] = (b2["partner_action"][:, t] + 1) % 6
            elif what == "partner_t1":
                b2["partner_action"][:, t + 1] = (b2["partner_action"][:, t + 1] + 2) % 6
            elif what == "ego_t":
                b2["ego_action"][:, t] = (b2["ego_action"][:, t] + 1) % 6
            else:
                b2["obs"][:, t + 1] = 1.0 - b2["obs"][:, t + 1]
            with torch.no_grad():
                x1, _ = observe_feat(m, b2, idx)
                out1 = (m.wm.partner_head(x1).logits, m.actor(x1)["ego"].logits, m.critic(x1).pred())
            assert torch.equal(x0[:, :t + 1], x1[:, :t + 1]), (t, what)
            for a, c in zip(out0, out1):
                assert torch.equal(a[:, :t + 1], c[:, :t + 1]), (t, what)
            if what in ("partner_t", "ego_t"):           # the action at t does change step t + 1 (sanity)
                assert not torch.equal(x0[:, t + 1], x1[:, t + 1]), (t, what)


# ------------------------------------------------------------------------------------------------------------------ H6
def test_h6_policy_path_equals_training_and_is_causal():
    from world_models.core.state import RSSMStateV3
    m = modules("hawm")
    b = batch(B=1, L=8)
    b["is_first"][:] = False
    b["is_first"][:, 0] = True
    T = b["obs"].shape[1]
    torch.manual_seed(11)
    with torch.no_grad():
        x_train, _ = observe_feat(m, b, None)
    def run(partner_after=None):
        torch.manual_seed(11)
        st = RSSMStateV3(m.wm, 1, "cpu")
        feats = []
        with torch.no_grad():
            for t in range(T):
                f = st.posterior_step(b["obs"][:, t])
                feats.append(m.wm.rssm.feat2tensor(f))
                pa = b["partner_action"][:, t].clone()
                if partner_after is not None and t == partner_after:
                    pa = (pa + 1) % 6
                st.record_actions(b["ego_action"][:, t], pa)
        return torch.stack(feats, 1)
    x_pol = run()
    assert torch.allclose(x_pol, x_train, atol=1e-6, rtol=0)
    x_pert = run(partner_after=4)
    assert torch.equal(x_pol[:, :5], x_pert[:, :5])
    assert not torch.equal(x_pol[:, 5], x_pert[:, 5])


# ------------------------------------------------------------------------------------------------------------------ H7
def test_h7_imagination_manual_recurrence_and_tom_policy():
    m = modules("hawm")
    wm, r = m.wm, m.wm.rssm
    b = batch(B=2, L=4)
    tokens = wm.encode(b["obs"])
    prevact = {"ego": b["ego_action"], "partner": b["partner_action"]}
    with torch.no_grad():
        _, entries, feat = r.observe(r.initial(2), tokens, prevact, b["is_first"])
        H = 5
        N = 2 * 4
        acts = {"ego": torch.randint(0, 6, (N, H + 1)), "partner": torch.randint(0, 6, (N, H + 1))}
        index = torch.randint(0, r.classes, (N, H, r.stoch))
        img = imagine(r, m.actor, wm.partner_head, wm.reward_head, entries, feat, horizon=H, actions=acts, index=index)
        carry = r.starts(entries, 4)
        for k in range(H):
            emb = r.embed_action({"ego": acts["ego"][:, k], "partner": acts["partner"][:, k]})
            deter = r.core(carry["deter"], carry["stoch"], emb)
            stoch = torch.nn.functional.one_hot(index[:, k], r.classes).float()
            assert torch.allclose(img["feat"]["deter"][:, k + 1], deter, atol=1e-6)
            assert torch.allclose(img["feat"]["logit"][:, k + 1], r.prior(deter), atol=1e-6)
            carry = {"deter": deter, "stoch": stoch}
        # the policy's teammate action reads z_team only
        pol_x = r.feat2tensor({k: v[:, 1] for k, v in img["feat"].items() if k in ("deter", "stoch")})
        y = pol_x.clone()
        y[:, :wm.env_feat_dim] += 3.0
        assert torch.equal(wm.partner_head(pol_x).logits, wm.partner_head(y).logits)
        y[:, wm.env_feat_dim:] += 1.0
        assert not torch.equal(wm.partner_head(pol_x).logits, wm.partner_head(y).logits)


# ------------------------------------------------------------------------------------------------------------------ H8
def test_h8_team_latent_couples_into_future_env_predictions():
    m = modules("hawm")
    wm, r = m.wm, m.wm.rssm
    torch.manual_seed(2)
    deter = torch.randn(3, r.deter)
    stoch = torch.nn.functional.one_hot(torch.randint(0, r.classes, (3, r.stoch)), r.classes).float()
    act = r.embed_action({"ego": torch.tensor([1, 2, 3]), "partner": torch.tensor([0, 4, 5])})
    stoch2 = stoch.clone()
    stoch2[:, r.env_stoch:] = torch.roll(stoch2[:, r.env_stoch:], 1, -1)          # change z_team only
    with torch.no_grad():
        h1, h2 = r.core(deter, stoch, act), r.core(deter, stoch2, act)
        assert not torch.equal(h1, h2)
        assert not torch.equal(r.prior(h1)[:, :r.env_stoch], r.prior(h2)[:, :r.env_stoch])
        zenv = stoch[:, :r.env_stoch].reshape(3, -1)
        d1 = wm.decoder(torch.cat([h1, zenv, stoch[:, r.env_stoch:].reshape(3, -1)], -1))
        d2 = wm.decoder(torch.cat([h2, zenv, stoch[:, r.env_stoch:].reshape(3, -1)], -1))
        assert not torch.equal(d1, d2)
    s = stoch.clone().requires_grad_(True)
    h = r.core(deter, s, act)
    out = wm.decoder(torch.cat([h, s[:, :r.env_stoch].reshape(3, -1).detach(), s[:, r.env_stoch:].reshape(3, -1).detach()], -1))
    out.sum().backward()
    assert float(s.grad[:, r.env_stoch:].abs().sum()) > 0
