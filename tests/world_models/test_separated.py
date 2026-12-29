"""Tests of HAWM-Separated (`--model hawmindsep`, world_models/separated.py). HAWM-Coupled-Separated is
HAWM-Coupled-Separated (`--model hawmmodsep`, supplementary variant). CPU; tiny preset unless stated.

I1 identical construction: with the same seed, every HAWM-Separated parameter equals the HAWM-Coupled-Separated parameter of the same name
   (same modules, same order, same draws); only rssm.cross differs (False) and the config records it.
I2 masked cross-conditioning: d h_env' / d (h_team, z_team) = 0 and d h_team' / d (h_env, z_env) = 0 exactly; the joint
   action still enters both modules; HAWM-Coupled-Separated's cross derivatives are non-zero.
I3 the cross rows of emb0 / emb1 receive exactly zero gradient after one combined_step; every other parameter that gets
   a gradient in HAWM-Coupled-Separated gets one here; the masked count of the real preset = 688,128.
I4 parameter count of the real preset (Cramped Room) = HAWM-Coupled-Separated's 10,580,990 (9,892,862 effectively trained).
I5 HAWM-Coupled-Separated's perception / reconstruction split is kept (encoder separation, token-split posteriors, rec_nll).
I6 strict repeatability: identical seeds -> bitwise identical parameters and two identical combined_steps.
I7 build_world_model round trip: a checkpoint config with model "hawmindsep" rebuilds an HAWM-Separated model (cross False),
   never a HAWM-Coupled-Separated one; HAWM-Coupled-Separated's build is bitwise unchanged by this tree.
"""
import torch

from world_models.core.state import build_world_model
from world_models.core.training import build_modules, combined_step, wm_config

OBS = (26, 5, 4)


def modules(model="hawmindsep", preset="tiny", seed=0, obs=OBS):
    torch.manual_seed(seed)
    return build_modules(preset, obs, "cpu", model=model)


def rand_obs(B, L, seed=1, obs=OBS):
    g = torch.Generator().manual_seed(seed)
    o = torch.randint(0, 2, (B, L) + obs, generator=g).float()
    o[:, :, 16:21] = torch.randint(0, 3, (B, L, 5) + obs[1:], generator=g).float()
    o[:, :, 1] = 0
    cell = torch.randint(0, obs[1] * obs[2], (B, L), generator=g)
    o[:, :, 1].view(B, L, -1).scatter_(-1, cell[..., None], 1.0)
    return o


def batch(r, B=2, L=9, seed=1):
    g = torch.Generator().manual_seed(seed)
    b = {"obs": rand_obs(B, L, seed), "reward": torch.randn(B, L, generator=g),
         "is_first": torch.zeros(B, L, dtype=torch.bool), "is_last": torch.zeros(B, L, dtype=torch.bool),
         "is_terminal": torch.zeros(B, L, dtype=torch.bool),
         "ego_action": torch.randint(0, 6, (B, L), generator=g), "partner_action": torch.randint(0, 6, (B, L), generator=g),
         "act_valid": torch.ones(B, L, dtype=torch.bool),
         "deter": torch.zeros(B, L, r.deter).half(), "stoch": torch.zeros(B, L, r.stoch, dtype=torch.long)}
    b["is_first"][:, 1] = True
    return b


def n(m):
    return sum(p.numel() for p in m.parameters())


def jmax(f, x):
    x = x.clone().requires_grad_(True)
    g = torch.autograd.grad(f(x).pow(2).sum(), x, allow_unused=True)[0]
    return 0.0 if g is None else float(g.abs().max())


def test_i1_identical_construction_to_modsep():
    i, s = modules(seed=4), modules("hawmmodsep", seed=4)
    pi, ps = dict(i.wm.named_parameters()), dict(s.wm.named_parameters())
    assert list(pi) == list(ps)
    assert all(torch.equal(pi[k], ps[k]) for k in pi)
    for a, b in zip(list(i.actor.parameters()) + list(i.critic.parameters()),
                    list(s.actor.parameters()) + list(s.critic.parameters())):
        assert torch.equal(a, b)
    assert i.wm.rssm.cross is False and s.wm.rssm.cross is True
    assert i.wm.rssm.config["modular"]["cross"] is False and s.wm.rssm.config["modular"]["cross"] is True
    assert i.wm.rssm.config["hawm_variant"] == "hawm-indsep-2026-12-16.1"


def _cross_jacobians(r):
    torch.manual_seed(0)
    d = torch.randn(2, r.deter); s = torch.softmax(torch.randn(2, r.stoch, r.classes), -1)
    a = r.embed_action({"ego": torch.tensor([1, 2]), "partner": torch.tensor([3, 4])})
    de, ze = r.deter_env, r.env_stoch
    return {"env<-hteam": jmax(lambda x: r.core(torch.cat([d[:, :de], x], -1), s, a)[:, :de], d[:, de:]),
            "env<-zteam": jmax(lambda x: r.core(d, torch.cat([s[:, :ze], x], 1), a)[:, :de], s[:, ze:]),
            "team<-henv": jmax(lambda x: r.core(torch.cat([x, d[:, de:]], -1), s, a)[:, de:], d[:, :de]),
            "team<-zenv": jmax(lambda x: r.core(d, torch.cat([x, s[:, ze:]], 1), a)[:, de:], s[:, :ze]),
            "env<-act": jmax(lambda x: r.core(d, s, x)[:, :de], a),
            "team<-act": jmax(lambda x: r.core(d, s, x)[:, de:], a)}


def test_i2_masked_cross_conditioning():
    ji = _cross_jacobians(modules().wm.rssm)
    js = _cross_jacobians(modules("hawmmodsep").wm.rssm)
    for k in ("env<-hteam", "env<-zteam", "team<-henv", "team<-zenv"):
        assert ji[k] == 0.0, (k, ji[k])
        assert js[k] > 0.0, (k, js[k])
    assert ji["env<-act"] > 0 and ji["team<-act"] > 0


def test_i3_cross_rows_zero_gradient():
    m = modules()
    combined_step(m, batch(m.wm.rssm), 1e-4)
    r = m.wm.rssm
    ze, zt = r.env_stoch * r.classes, r.team_stoch * r.classes
    # emb0 input = [h_self, h_other], emb1 input = [z_self, z_other]; Linear kernel (in, out)
    for mod, d_self, z_self in ((r.env, r.deter_env, ze), (r.team, r.deter_team, zt)):
        g0, g1 = mod.dynin0.kernel.grad, mod.dynin1.kernel.grad
        assert g0 is not None and g1 is not None
        assert torch.count_nonzero(g0[d_self:]) == 0 and torch.count_nonzero(g1[z_self:]) == 0
        assert torch.count_nonzero(g0[:d_self]) > 0 and torch.count_nonzero(g1[:z_self]) > 0
    ms = modules("hawmmodsep")
    combined_step(ms, batch(ms.wm.rssm), 1e-4)
    gi = {k: p.grad is not None for k, p in m.wm.named_parameters()}
    gs = {k: p.grad is not None for k, p in ms.wm.named_parameters()}
    assert gi == gs


def test_i4_parameter_count_real_preset():
    i = modules(preset="dv3-12m-coop")
    tot = n(i.wm) + n(i.actor) + n(i.critic)
    assert tot == 10_580_990
    assert i.wm.rssm.masked_parameter_count() == 688_128
    assert tot - i.wm.rssm.masked_parameter_count() == 9_892_862


def test_i5_separation_kept():
    wm = modules().wm
    assert hasattr(wm, "rec_nll") and hasattr(wm, "decoder_team") and hasattr(wm.encoder, "team")
    assert hasattr(wm.rssm, "token_each") and wm.separation == "K_min"


def test_i6_strict_repeatability():
    a, b = modules(seed=3), modules(seed=3)
    torch.manual_seed(9); oa = combined_step(a, batch(a.wm.rssm), 1e-4)
    torch.manual_seed(9); ob = combined_step(b, batch(b.wm.rssm), 1e-4)
    for k in oa["metrics"]:
        assert torch.equal(oa["metrics"][k], ob["metrics"][k]), k
    for pa, pb in zip(a.params, b.params):
        assert torch.equal(pa, pb)


def test_i7_build_world_model_round_trip():
    cfg = wm_config("tiny", OBS, model="hawmindsep")
    assert cfg["model"] == "hawmindsep" and "modules" in cfg
    wm = build_world_model(cfg)
    assert type(wm).__name__ == "HAWMIndSepWorldModel" and wm.rssm.cross is False and wm.model_name == "hawmindsep"
    cs = wm_config("tiny", OBS, model="hawmmodsep")
    ws = build_world_model(cs)
    assert type(ws).__name__ == "HAWMModSepWorldModel" and ws.rssm.cross is True
