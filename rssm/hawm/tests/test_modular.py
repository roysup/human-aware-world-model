"""Tests of HAWM-Coupled (`--model hawmmod`) and HAWM-Decoupled (`--model hawmind`) (rssm/hawm/modular.py). CPU; tiny preset unless stated.

M1  parameter counts of the real preset on all three layouts, the module split (1536 / 512), identical tensors in
    Mod and Ind, and the masked (zero-gradient) parameter count; the feature layout [h_env, h_team, z_env, z_team].
M2  cross-conditioning: in HAWM-Decoupled, perturbing h_team / z_team never changes h_env' (and vice versa); in HAWM-Coupled it
    does. Both modules read only the previous step's states; the joint action enters both modules in both variants.
M3  prior / posterior locality: p_env and q_env read h_env only (plus e), p_team and q_team h_team only (plus e).
M4  head routing: decoder reads [h_env, z_env] only; ToM head z_team only; reward / actor / critic the full feat.
M5  gradients: one combined_step gives every non-masked parameter a finite non-zero gradient; in HAWM-Decoupled the masked
    cross rows get exactly zero gradient and the ToM CE alone never reaches the env module (only the encoder is
    shared); in HAWM-Coupled the ToM CE reaches the env module through the cross inputs over time.
M6  per-factor KL equals max(1, KL_env) + max(1, KL_team) (HAWM's rule, inherited).
M7  imagination equals a manual recurrence of ModularRSSM.core / prior with scripted actions and latent indices.
M8  causality (training path) and policy path == training observe (RSSMStateV3).
M9  strict determinism: identical seeds give bitwise identical initial parameters and two identical combined_steps.
"""
from __future__ import annotations

import json
import os

import pytest
import torch

from rssm.dv3.imagine import imagine
from rssm.dv3.train import build_modules, combined_step

OBS = (26, 5, 4)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def modules(model="hawmmod", preset="tiny", seed=0, obs=OBS):
    torch.manual_seed(seed)
    return build_modules(preset, obs, "cpu", model=model)


def batch(r, B=2, L=9, seed=1, obs=OBS):
    g = torch.Generator().manual_seed(seed)
    o = torch.randint(0, 2, (B, L) + obs, generator=g).float()
    o[:, :, 16:21] = torch.randint(0, 3, (B, L, 5) + obs[1:], generator=g).float()
    b = {"obs": o, "reward": torch.randn(B, L, generator=g),
         "is_first": torch.zeros(B, L, dtype=torch.bool), "is_last": torch.zeros(B, L, dtype=torch.bool),
         "is_terminal": torch.zeros(B, L, dtype=torch.bool),
         "ego_action": torch.randint(0, 6, (B, L), generator=g), "partner_action": torch.randint(0, 6, (B, L), generator=g),
         "act_valid": torch.ones(B, L, dtype=torch.bool),
         "deter": torch.zeros(B, L, r.deter).half(), "stoch": torch.zeros(B, L, r.stoch, dtype=torch.long)}
    b["is_first"][:, 1] = True
    return b


def n(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------------------------------------------------ M1
LAYOUT_OBS = {"cramped_room": (26, 5, 4)}


def _layout_obs():
    p = os.path.join(os.path.dirname(REPO), "layouts", "refs", "layout_expected_v2.json")
    out = dict(LAYOUT_OBS)
    if os.path.exists(p):
        d = json.load(open(p))
        for lay, v in d.get("layouts", {}).items():
            for arm in v.get("arms", {}).values():
                sh = (arm.get("config") or {}).get("wm", {}).get("obs_shape")
                if sh:
                    out[lay] = tuple(sh)
    return out


def test_m1_parameter_counts_and_split_real_preset():
    obs_by_layout = _layout_obs()
    assert {"cramped_room", "coordination_ring", "counter_circuit_o_1order"} <= set(obs_by_layout), obs_by_layout
    for lay, obs in obs_by_layout.items():
        mods = {k: modules(k, preset="dv3-12m-coop", obs=obs) for k in ("hawm", "hawmmod", "hawmind")}
        r = mods["hawmmod"].wm.rssm
        assert (r.deter_env, r.deter_team, r.env_blocks, r.team_blocks) == (1536, 512, 6, 2)
        assert mods["hawmmod"].wm.feat_dim == mods["hawm"].wm.feat_dim == 2688
        tot = {k: sum(p.numel() for p in m.params) for k, m in mods.items()}
        assert tot["hawmmod"] == tot["hawmind"]                      # identical tensors (masked cross inputs)
        # same shapes, parameter by parameter
        sm = [(k, tuple(v.shape)) for k, v in mods["hawmmod"].wm.state_dict().items()]
        si = [(k, tuple(v.shape)) for k, v in mods["hawmind"].wm.state_dict().items()]
        assert sm == si
        assert mods["hawmind"].wm.rssm.masked_parameter_count() == 256 * (512 + 128) + 256 * (1536 + 512) == 688_128
        assert mods["hawmmod"].wm.rssm.masked_parameter_count() == 0
        if lay == "cramped_room":                                     # the expected counts on Cramped Room
            assert tot["hawm"] == 10_626_436 and tot["hawmmod"] == 10_139_524


# ------------------------------------------------------------------------------------------------------------------ M2
@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m2_cross_conditioning(model):
    m = modules(model)
    r = m.wm.rssm
    g = torch.Generator().manual_seed(3)
    deter = torch.randn(4, r.deter, generator=g)
    stoch = torch.nn.functional.one_hot(torch.randint(0, r.classes, (4, r.stoch), generator=g), r.classes).float()
    act = r.embed_action({"ego": torch.randint(0, 6, (4,), generator=g), "partner": torch.randint(0, 6, (4,), generator=g)})
    with torch.no_grad():
        base = r.core(deter, stoch, act)
        d2 = deter.clone(); d2[:, r.deter_env:] += 1.0                      # perturb h_team
        s2 = stoch.clone(); s2[:, r.env_stoch:] = s2[:, r.env_stoch:].roll(1, -1)   # perturb z_team
        d3 = deter.clone(); d3[:, :r.deter_env] += 1.0                      # perturb h_env
        s3 = stoch.clone(); s3[:, :r.env_stoch] = s3[:, :r.env_stoch].roll(1, -1)   # perturb z_env
        env_from_team = [r.core(d2, stoch, act), r.core(deter, s2, act)]
        team_from_env = [r.core(d3, stoch, act), r.core(deter, s3, act)]
        a2 = r.embed_action({"ego": torch.zeros(4, dtype=torch.long), "partner": torch.full((4,), 5)})
        act_changed = r.core(deter, stoch, a2)
    E, T = slice(0, r.deter_env), slice(r.deter_env, r.deter)
    for out in env_from_team:
        same = torch.equal(out[:, E], base[:, E])
        assert same == (model == "hawmind"), "h_env' must ignore h_team / z_team iff HAWM-Ind"
    for out in team_from_env:
        same = torch.equal(out[:, T], base[:, T])
        assert same == (model == "hawmind"), "h_team' must ignore h_env / z_env iff HAWM-Ind"
    # the joint action conditions both modules in both variants
    assert not torch.equal(act_changed[:, E], base[:, E]) and not torch.equal(act_changed[:, T], base[:, T])


# ------------------------------------------------------------------------------------------------------------------ M3
@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m3_prior_posterior_locality(model):
    m = modules(model)
    r = m.wm.rssm
    g = torch.Generator().manual_seed(5)
    deter = torch.randn(3, r.deter, generator=g)
    tok = torch.randn(3, r.token_dim, generator=g)
    with torch.no_grad():
        p, q = r.prior(deter), r.posterior(deter, tok)
        d2 = deter.clone(); d2[:, r.deter_env:] += 2.0
        p2, q2 = r.prior(d2), r.posterior(d2, tok)
    ne = r.env_stoch
    assert torch.equal(p[:, :ne], p2[:, :ne]) and torch.equal(q[:, :ne], q2[:, :ne])           # env reads h_env only
    assert not torch.equal(p[:, ne:], p2[:, ne:]) and not torch.equal(q[:, ne:], q2[:, ne:])   # team reads h_team


# ------------------------------------------------------------------------------------------------------------------ M4
def test_m4_head_routing():
    m = modules("hawmmod")
    wm, r = m.wm, m.wm.rssm
    x = torch.randn(2, wm.feat_dim)
    ze = r.env_stoch * r.classes
    parts = {"h_env": slice(0, r.deter_env), "h_team": slice(r.deter_env, r.deter),
             "z_env": slice(r.deter, r.deter + ze), "z_team": slice(r.deter + ze, wm.feat_dim)}
    with torch.no_grad():
        for p in list(wm.reward_head.parameters()) + list(m.critic.parameters()):
            p.normal_()                       # the zero-initialised heads would hide their inputs
        base = {"dec": wm.decoder(x), "tom": wm.partner_head(x).logits, "rew": wm.reward_head(x).pred(),
                "act": m.actor(x)["ego"].logits, "crit": m.critic(x).pred()}
        reads = {k: set() for k in base}
        for name, sl in parts.items():
            y = x.clone(); y[:, sl] += 1.0
            out = {"dec": wm.decoder(y), "tom": wm.partner_head(y).logits, "rew": wm.reward_head(y).pred(),
                   "act": m.actor(y)["ego"].logits, "crit": m.critic(y).pred()}
            for k in base:
                if not torch.equal(base[k], out[k]):
                    reads[k].add(name)
    assert reads["dec"] == {"h_env", "z_env"}
    assert reads["tom"] == {"z_team"}
    assert reads["rew"] == reads["act"] == reads["crit"] == set(parts)


# ------------------------------------------------------------------------------------------------------------------ M5
def _grads_after(m, loss_fn):
    for p in m.params:
        p.grad = None
    loss_fn().backward()
    return {k: (None if p.grad is None else p.grad.detach().clone()) for k, p in m.wm.named_parameters()}


@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m5_gradients_combined_step(model):
    m = modules(model)
    r = m.wm.rssm
    b = batch(r)
    out = combined_step(m, b, 1e-4)
    assert float(out["metrics"]["finite/grads"]) == 1.0
    named = dict(m.wm.named_parameters())
    for k, p in named.items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), k
    # masked cross rows: exactly zero gradient in HAWM-Decoupled, non-zero in HAWM-Coupled
    de, dt, ze, zt = r.deter_env, r.deter_team, r.env_stoch * r.classes, r.team_stoch * r.classes
    cross_rows = [(r.env.dynin0.kernel, slice(de, de + dt)), (r.env.dynin1.kernel, slice(ze, ze + zt)),
                  (r.team.dynin0.kernel, slice(dt, dt + de)), (r.team.dynin1.kernel, slice(zt, zt + ze))]
    for kern, sl in cross_rows:
        g = kern.grad[sl]
        if model == "hawmind":
            assert torch.count_nonzero(g) == 0
        else:
            assert torch.count_nonzero(g) > 0
    # all other parameters get a non-zero gradient somewhere. The team prior is exempt here: with the tiny preset's
    # single team variable its KL stays below the free nats, so max(1, KL) has zero gradient (as in HAWM, test H4);
    # test_m5_team_prior_trained_when_kl_exceeds_free_nats covers it.
    for k, p in named.items():
        # (as HAWM test H4: layers upstream of the zero-initialised reward output are exact zeros at the first step)
        if "dynin0.kernel" in k or "dynin1.kernel" in k or k.startswith("rssm.team.prior") or k.startswith("reward_head"):
            continue
        assert torch.count_nonzero(p.grad) > 0, k


@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m5_team_prior_trained_when_kl_exceeds_free_nats(model):
    m = modules(model)
    r = m.wm.rssm
    r.free_nats = 0.0
    combined_step(m, batch(r), 1e-4)
    for k, p in m.wm.named_parameters():
        if k.startswith("rssm.team.prior") or k.startswith("rssm.env.prior"):
            assert p.grad is not None and torch.count_nonzero(p.grad) > 0, k


@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m5_tom_ce_routing(model):
    m = modules(model)
    wm, r = m.wm, m.wm.rssm
    b = batch(r)
    tokens_fn = lambda: wm.encode(b["obs"])
    prevact = {"ego": b["ego_action"], "partner": b["partner_action"]}

    def ce():
        torch.manual_seed(4)
        _, _, _, feat, _, _ = r.loss(r.initial(2), tokens_fn(), prevact, b["is_first"])
        x = r.feat2tensor(feat)
        return torch.nn.functional.cross_entropy(wm.partner_head(x).logits.reshape(-1, 6),
                                                 b["partner_action"].reshape(-1))
    for p in m.params:
        p.grad = None
    ce().backward()
    g = lambda mod: sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
    assert g(r.team) > 0 and g(wm.encoder) > 0
    assert g(wm.decoder) == 0 and g(r.env.priorlogit) == 0 and g(r.team.priorlogit) == 0
    if model == "hawmind":                     # never reaches the env module (shared encoder only)
        assert g(r.env) == 0
    else:                                      # reaches the env module through the cross inputs over time
        assert g(r.env) > 0


# ------------------------------------------------------------------------------------------------------------------ M6
def test_m6_per_factor_kl():
    m = modules("hawmmod")
    wm, r = m.wm, m.wm.rssm
    b = batch(r)
    torch.manual_seed(2)
    _, _, kl, feat, mets, prior = r.loss(r.initial(2), wm.encode(b["obs"]), {"ego": b["ego_action"],
                                         "partner": b["partner_action"]}, b["is_first"])
    pe, pt = r.split(feat["logit"]); qe, qt = r.split(prior)
    want = torch.clamp(r.dist(pe.detach()).kl(r.dist(qe)), min=1.0) + torch.clamp(r.dist(pt.detach()).kl(r.dist(qt)), min=1.0)
    assert torch.allclose(kl["dyn"], want)


# ------------------------------------------------------------------------------------------------------------------ M7
@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m7_imagination_manual_recurrence(model):
    m = modules(model)
    wm, r = m.wm, m.wm.rssm
    b = batch(r, B=2, L=4)
    with torch.no_grad():
        _, entries, feat = r.observe(r.initial(2), wm.encode(b["obs"]), {"ego": b["ego_action"],
                                     "partner": b["partner_action"]}, b["is_first"])
        H, N = 5, 8
        acts = {"ego": torch.randint(0, 6, (N, H + 1)), "partner": torch.randint(0, 6, (N, H + 1))}
        index = torch.randint(0, r.classes, (N, H, r.stoch))
        img = imagine(r, m.actor, wm.partner_head, wm.reward_head, entries, feat, horizon=H, actions=acts, index=index)
        carry = r.starts(entries, 4)
        for k in range(H):
            emb = r.embed_action({"ego": acts["ego"][:, k], "partner": acts["partner"][:, k]})
            deter = r.core(carry["deter"], carry["stoch"], emb)
            assert torch.allclose(img["feat"]["deter"][:, k + 1], deter, atol=1e-6)
            assert torch.allclose(img["feat"]["logit"][:, k + 1], r.prior(deter), atol=1e-6)
            carry = {"deter": deter, "stoch": torch.nn.functional.one_hot(index[:, k], r.classes).float()}


# ------------------------------------------------------------------------------------------------------------------ M8
@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m8_policy_path_equals_training_and_causality(model):
    from rssm.dv3.state import RSSMStateV3
    m = modules(model)
    wm, r = m.wm, m.wm.rssm
    b = batch(r, B=1, L=8)
    b["is_first"][:] = False
    b["is_first"][:, 0] = True
    T = b["obs"].shape[1]
    prevact = {"ego": torch.cat([torch.zeros_like(b["ego_action"][:, :1]), b["ego_action"][:, :-1]], 1),
               "partner": torch.cat([torch.zeros_like(b["partner_action"][:, :1]), b["partner_action"][:, :-1]], 1)}
    torch.manual_seed(11)
    with torch.no_grad():
        _, _, f = r.observe(r.initial(1), wm.encode(b["obs"]), prevact, b["is_first"])
        x_train = r.feat2tensor(f)

    def run(partner_after=None):
        torch.manual_seed(11)
        st = RSSMStateV3(wm, 1, "cpu")
        feats = []
        with torch.no_grad():
            for t in range(T):
                feats.append(r.feat2tensor(st.posterior_step(b["obs"][:, t])))
                pa = b["partner_action"][:, t].clone()
                if partner_after is not None and t == partner_after:
                    pa = (pa + 1) % 6
                st.record_actions(b["ego_action"][:, t], pa)
        return torch.stack(feats, 1)
    x_pol = run()
    assert torch.allclose(x_pol, x_train, atol=1e-6, rtol=0)
    x_pert = run(partner_after=4)
    assert torch.equal(x_pol[:, :5], x_pert[:, :5]) and not torch.equal(x_pol[:, 5], x_pert[:, 5])


# ------------------------------------------------------------------------------------------------------------------ M9
@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_m9_strict_repeatability(model):
    outs = []
    for _ in range(2):
        m = modules(model, seed=7)
        b = batch(m.wm.rssm, seed=9)
        init = {k: v.clone() for k, v in m.wm.state_dict().items()}
        torch.manual_seed(13)
        combined_step(m, b, 1e-4)
        outs.append((init, {k: v.clone() for k, v in m.wm.state_dict().items()},
                     {k: v.clone() for k, v in m.actor.state_dict().items()}))
    for a, c in zip(outs[0], outs[1]):
        assert a.keys() == c.keys()
        for k in a:
            assert torch.equal(a[k], c[k]), k
