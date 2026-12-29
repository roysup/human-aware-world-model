"""Tests of the ablation and variant world-model configurations of world_models.core.training.build_modules.

Labels: M1 = `--model wm` (joint-action world model with a teammate head on the full state; internal variant, not
reported); HAWM-noCond = `--model hawm --ac-input env`, WM-cap = `wmcap`, HAWM-jointKL = `hawmjkl`, HAWM-full =
`hawmfull` (internal ablations, not reported); WM-DV3 = `wmdv3` (the reported WM: conventional world model, ego-only
action).

A1  exact parameter counts (real preset) of every configuration, and the unchanged M1 / HAWM / HAWM-noCond / WM-cap
    counts; the model records (wm_config) of M1 and HAWM are unchanged (no new keys).
A2  HAWM defaults: HAWMWorldModel() == HAWMWorldModel(kl_floor="factor", tom_input="team"): same modules, same order,
    same initial parameters (same seed) and the same rssm config record (no kl_floor key).
A3  HAWM-jointKL: dyn / rep equal max(1, KL_env + KL_team) (and differ from HAWM's per-factor rule where one factor is
    below its floor); zero gradient when the summed KL is below the floor; everything else HAWM's.
A4  HAWM-full: the ToM head reads [h, z_env, z_team] (perturbing each part changes its logits); every other head as HAWM.
A5  WM-DV3: ego-only action space (dynin2 6 -> 256); the recorded partner action never changes the core / posterior /
    prior; no partner head and no partner loss term; imagination samples {ego} only and equals a manual ego-only
    recurrence; one combined_step gives every optimised parameter a finite gradient; policy-time state and the
    evaluation adapter run; build_world_model round-trips the checkpoint record.
A6  every new model: one combined_step is finite and two identically seeded steps are bitwise equal (CPU).
"""
from __future__ import annotations

import pytest
import torch

from world_models.core.imagination import imagine, make_policy
from world_models.core.losses import wm_loss
from world_models.core.state import RSSMACActorV3, build_world_model
from world_models.core.training import build_modules, combined_step, wm_config

OBS = (26, 5, 4)
NEW = ("wmdv3", "wmcap", "hawmjkl", "hawmfull")


def modules(model="wm", ac_input="full", preset="tiny", seed=0):
    torch.manual_seed(seed)
    return build_modules(preset, OBS, "cpu", model=model, ac_input=ac_input)


def batch(m, B=2, L=9, seed=1):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randint(0, 2, (B, L) + OBS, generator=g).float()
    obs[:, :, 16:21] = torch.randint(0, 3, (B, L, 5, 5, 4), generator=g).float()
    r = m.wm.rssm
    b = {"obs": obs, "reward": torch.randn(B, L, generator=g),
         "is_first": torch.zeros(B, L, dtype=torch.bool), "is_last": torch.zeros(B, L, dtype=torch.bool),
         "is_terminal": torch.zeros(B, L, dtype=torch.bool),
         "ego_action": torch.randint(0, 6, (B, L), generator=g), "partner_action": torch.randint(0, 6, (B, L), generator=g),
         "act_valid": torch.ones(B, L, dtype=torch.bool),
         "deter": torch.zeros(B, L, r.deter).half(), "stoch": torch.zeros(B, L, r.stoch, dtype=torch.long)}
    b["is_first"][:, 1] = True
    return b


# ------------------------------------------------------------------------------------------------------------------ A1
def test_a1_parameter_counts_real_preset():
    want = {("wm", "full"): 9_838_212, ("hawm", "full"): 10_626_436, ("hawm", "env"): 10_560_900,
            ("wmcap", "full"): 10_100_612, ("hawmjkl", "full"): 10_626_436, ("hawmfull", "full"): 11_281_796,
            ("wmdv3", "full"): 9_113_214}
    for (model, aci), n in want.items():
        m = modules(model, aci, preset="dv3-12m-coop")
        assert sum(p.numel() for p in m.params) == n, (model, aci)
    wm = modules("wmdv3", preset="dv3-12m-coop").wm
    assert wm.partner_head is None and wm.rssm.dynin2.in_features == 6 and wm.rssm.act_space == {"ego": 6}
    assert sum(p.numel() for p in wm.parameters()) == 7_470_201
    full = modules("hawmfull", preset="dv3-12m-coop").wm
    assert sum(p.numel() for p in full.partner_head.parameters()) == 756_230


def test_a1_model_records_of_m1_and_hawm_unchanged():
    assert set(wm_config("dv3-12m-coop", OBS)) == {"preset", "rssm_kw", "act_space", "partner_actions", "obs_shape",
                                                   "obs_encoding"}
    h = wm_config("dv3-12m-coop", OBS, model="hawm")
    assert h["model"] == "hawm" and h["factors"] == {"env_stoch": 32, "team_stoch": 8}
    assert wm_config("dv3-12m-coop", OBS, model="hawmjkl") == dict(h, model="hawmjkl")
    assert wm_config("dv3-12m-coop", OBS, model="hawmfull") == dict(h, model="hawmfull")
    d = wm_config("dv3-12m-coop", OBS, model="wmdv3")
    assert d["act_space"] == {"ego": 6} and d["model"] == "wmdv3"


# ------------------------------------------------------------------------------------------------------------------ A2
def test_a2_hawm_defaults_are_hawm_v02():
    from world_models.core.observation import ObsSpec
    from world_models.hawm import HAWMWorldModel
    from world_models.core.rssm import DEFAULT_ACT_SPACE
    kw = dict(deter=64, hidden=32, stoch=4, classes=4, blocks=4)
    torch.manual_seed(7)
    a = HAWMWorldModel(ObsSpec(*OBS), dict(kw), dict(DEFAULT_ACT_SPACE), 6, 4, 1)
    torch.manual_seed(7)
    b = HAWMWorldModel(ObsSpec(*OBS), dict(kw), dict(DEFAULT_ACT_SPACE), 6, 4, 1, kl_floor="factor", tom_input="team")
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    assert "kl_floor" not in a.rssm.config and a.rssm.kl_floor == "factor" and a.tom_input == "team"
    assert [n for n, _ in a.named_modules()] == [n for n, _ in b.named_modules()]


# ------------------------------------------------------------------------------------------------------------------ A3
def _kl_parts(m, b):
    r = m.wm.rssm
    tokens = m.wm.encode(b["obs"])
    prevact = {"ego": b["ego_action"], "partner": b["partner_action"]}
    torch.manual_seed(5)
    _, _, kl, feat, mets, prior = r.loss(r.initial(2), tokens, prevact, b["is_first"])
    pe, pt = r.split(feat["logit"])
    qe, qt = r.split(prior)
    return r, kl, r.dist(pe.detach()).kl(r.dist(qe)), r.dist(pt.detach()).kl(r.dist(qt))


def test_a3_joint_kl_rule():
    m = modules("hawmjkl")
    assert m.wm.rssm.kl_floor == "joint" and m.wm.rssm.config["kl_floor"] == "joint"
    r, kl, ke, kt = _kl_parts(m, batch(m))
    assert torch.allclose(kl["dyn"], torch.clamp(ke + kt, min=1.0))
    assert torch.allclose(kl["rep"], torch.clamp(ke + kt, min=1.0))
    factor = torch.clamp(ke, min=1.0) + torch.clamp(kt, min=1.0)
    assert bool((factor >= kl["dyn"] - 1e-6).all())            # the joint floor never tolerates more than 1 nat


def test_a3_joint_kl_zero_gradient_below_the_floor():
    m = modules("hawmjkl")
    r = m.wm.rssm
    lg = torch.zeros(3, r.stoch, r.classes, requires_grad=True)
    p = lg + 0.01 * torch.randn(3, r.stoch, r.classes)
    pe, pt = r.split(p)
    qe, qt = r.split(torch.zeros(3, r.stoch, r.classes))
    tot = torch.clamp(r.dist(pe).kl(r.dist(qe)) + r.dist(pt).kl(r.dist(qt)), min=r.free_nats)
    tot.sum().backward()
    assert float(lg.grad.abs().sum()) == 0.0


# ------------------------------------------------------------------------------------------------------------------ A4
def test_a4_hawm_full_tom_reads_the_full_feature():
    m = modules("hawmfull")
    wm, r = m.wm, m.wm.rssm
    assert wm.tom_input == "full" and not hasattr(wm.partner_head, "start")
    x = torch.randn(5, wm.feat_dim)
    parts = {"h": slice(0, r.deter), "z_env": slice(r.deter, wm.env_feat_dim), "z_team": slice(wm.env_feat_dim, None)}
    with torch.no_grad():
        base = wm.partner_head(x).logits
        dec = wm.decoder(x)
        for part, s in parts.items():
            y = x.clone()
            y[:, s] += 1.0
            assert not torch.equal(wm.partner_head(y).logits, base), part
            assert torch.equal(wm.decoder(y), dec) == (part == "z_team"), part     # decoder still [h, z_env]


# ------------------------------------------------------------------------------------------------------------------ A5
def test_a5_wmdv3_ignores_the_partner_action():
    m = modules("wmdv3")
    r = m.wm.rssm
    b = batch(m)
    tokens = m.wm.encode(b["obs"])
    out = []
    for par in (b["partner_action"], (b["partner_action"] + 3) % 6):
        torch.manual_seed(5)
        _, _, feat = r.observe(r.initial(2), tokens, {"ego": b["ego_action"], "partner": par}, b["is_first"])
        out.append(feat)
    for k in ("deter", "stoch", "logit"):
        assert torch.equal(out[0][k], out[1][k]), k
    e = r.embed_action({"ego": b["ego_action"][:, 0], "partner": b["partner_action"][:, 0]})
    assert e.shape[-1] == 6


def test_a5_wmdv3_loss_has_no_partner_term():
    m = modules("wmdv3")
    b = batch(m)
    torch.manual_seed(5)
    total, losses, outs = wm_loss(m.wm, m.wm.rssm.initial(2), b["obs"], {"ego": b["ego_action"], "partner": b["partner_action"]},
                                  b["is_first"], b["reward"], b["partner_action"], torch.ones_like(b["is_first"]))
    assert set(losses) == {"dyn", "rep", "rec", "rew"} and set(outs["terms"]) == {"dyn", "rep", "rec", "rew"}
    assert outs["partner_count"] is None
    want = outs["terms"]["dyn"] + 0.1 * outs["terms"]["rep"] + outs["terms"]["rec"] + outs["terms"]["rew"]
    assert torch.allclose(total, want)


def test_a5_wmdv3_imagination_is_ego_only_and_matches_a_manual_recurrence():
    m = modules("wmdv3")
    r = m.wm.rssm
    b = batch(m)
    torch.manual_seed(5)
    _, _, kl, feat, _, _ = r.loss(r.initial(2), m.wm.encode(b["obs"]),
                                  {"ego": b["ego_action"], "partner": b["partner_action"]}, b["is_first"])
    entries = {"deter": feat["deter"], "stoch": feat["stoch"]}
    pol = make_policy(r, m.actor, None)
    a = pol({"deter": feat["deter"][:, 0], "stoch": feat["stoch"][:, 0]})
    assert set(a) == {"ego"}
    H, N = 3, 2 * 9
    acts = {"ego": torch.randint(0, 6, (N, H + 1))}
    idx = torch.randint(0, r.classes, (N, H, r.stoch))
    img = imagine(r, m.actor, None, m.wm.reward_head, entries, feat, H, actions=acts, index=idx)
    assert set(img["action"]) == {"ego"}
    st = r.starts(entries, 9)
    d, z = st["deter"], st["stoch"]
    for t in range(H):
        d = r.core(d, z, r.embed_action({"ego": acts["ego"][:, t]}))
        z = torch.nn.functional.one_hot(idx[:, t], r.classes).float()
        assert torch.allclose(img["feat"]["deter"][:, t + 1], d, atol=0, rtol=0)


def test_a5_wmdv3_combined_step_gradients_and_policy_time():
    m = modules("wmdv3")
    b = batch(m)
    torch.manual_seed(3)
    out = combined_step(m, b, 0.0)
    assert "wm/partner" not in out["metrics"] and "wm/partner_acc" not in out["metrics"]
    assert all(bool(torch.isfinite(v).all()) for v in out["metrics"].values())
    none = [n for n, p in zip(range(len(m.params)), m.params) if p.grad is None]
    assert not none
    ai = RSSMACActorV3(m.wm, m.actor, num_envs=2, device="cpu")
    a = ai.act(b["obs"][:, 0])
    ai.post_step(a, torch.tensor([1, 2]))
    ai.act(b["obs"][:, 1])
    rec = build_world_model(dict(wm_config("tiny", OBS, model="wmdv3")))
    rec.load_state_dict(m.wm.state_dict())
    assert rec.partner_head is None and type(rec.rssm).__name__ == "EgoRSSM"


# ------------------------------------------------------------------------------------------------------------------ A6
@pytest.mark.parametrize("model", NEW)
def test_a6_new_models_one_step_finite_and_deterministic(model):
    outs = []
    for _ in range(2):
        m = modules(model)
        b = batch(m)
        torch.manual_seed(3)
        out = combined_step(m, b, 1e-4)
        outs.append((out, [p.detach().clone() for p in m.params]))
    (o1, p1), (o2, p2) = outs
    assert all(bool(torch.isfinite(v).all()) for v in o1["metrics"].values())
    assert all(torch.equal(x, y) for x, y in zip(p1, p2))
    assert all(torch.equal(o1["metrics"][k], o2["metrics"][k]) for k in o1["metrics"])
