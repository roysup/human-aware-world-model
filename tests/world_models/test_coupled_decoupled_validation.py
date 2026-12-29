"""Additional validation of HAWM-Coupled (`--model hawmmod`) / HAWM-Decoupled (`--model hawmind`). CPU, tiny preset.

V1  inherited methods operate on ModularRSSM: observe == a manual loop of core / posterior / sample (same class
    indices); FactorisedRSSM.loss returns per-factor KL terms on ModularRSSM; RSSMv3.imagine with a callable policy;
    initial / truncate / starts / carry_from_entry round trip.
V2  actor / critic in the actual trainer modules read the full feature (2688 on the real preset; every part); the
    trainer CLI refuses --ac-input env for hawmmod / hawmind (a contiguous [h, z_env] slice does not exist).
V3  previous-timestep inputs: the team module's new state is the team transition of the PREVIOUS env state (not the
    env module's new output), and vice versa; at step t the deterministic states do not depend on observation t.
V4  HAWM-Decoupled has no direct cross-conditioning in IMAGINATION either: with scripted actions and latent indices, a
    perturbation of the start env state (h_env, z_env) never changes the imagined h_team trajectory (and vice versa);
    in HAWM-Coupled it does.
V5  all three layouts (obs shapes 26x5x4, 26x5x5, 26x8x5): build, one combined_step with finite gradients, and
    imagination, for both models.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from world_models.core.imagination import imagine
from world_models.core.training import build_modules, combined_step

LAYOUT_OBS = {"cramped_room": (26, 5, 4), "coordination_ring": (26, 5, 5), "counter_circuit_o_1order": (26, 8, 5)}
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def modules(model, preset="tiny", seed=0, obs=(26, 5, 4)):
    torch.manual_seed(seed)
    return build_modules(preset, obs, "cpu", model=model)


def batch(r, obs=(26, 5, 4), B=2, L=9, seed=1):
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


MODELS = ["hawmmod", "hawmind"]


# ------------------------------------------------------------------------------------------------------------------ V1
@pytest.mark.parametrize("model", MODELS)
def test_v1_inherited_methods(model):
    m = modules(model)
    wm, r = m.wm, m.wm.rssm
    b = batch(r)
    B, T = b["obs"].shape[:2]
    tokens = wm.encode(b["obs"])
    prevact = {"ego": b["ego_action"], "partner": b["partner_action"]}
    index = torch.randint(0, r.classes, (B, T, r.stoch))
    with torch.no_grad():
        carry, entries, feat = r.observe(r.initial(B), tokens, prevact, b["is_first"], index=index)
        # manual loop of the same operations (observe_step: mask at resets, core, posterior, sample)
        d, s = r.initial(B)["deter"], r.initial(B)["stoch"]
        for t in range(T):
            keep = ~b["is_first"][:, t]
            d, s = d * keep[:, None], s * keep[:, None, None]
            act = {k: torch.where(keep, v[:, t], torch.zeros_like(v[:, t])) for k, v in prevact.items()}
            a = r.embed_action(act) * keep[:, None]
            d = r.core(d, s, a)
            logit = r.posterior(d, tokens[:, t])
            s = torch.nn.functional.one_hot(index[:, t], r.classes).float()
            assert torch.allclose(feat["deter"][:, t], d, atol=1e-6) and torch.allclose(feat["logit"][:, t], logit, atol=1e-6)
            assert torch.equal(feat["stoch"][:, t].argmax(-1), index[:, t])
        _, _, kl, _, mets, prior = r.loss(r.initial(B), tokens, prevact, b["is_first"])
        assert set(kl) == {"dyn", "rep"} and {"kl_env", "kl_team"} <= set(mets)
        assert prior.shape == (B, T, r.stoch, r.classes)
        tr = r.truncate(entries)
        assert tr["deter"].shape == (B, r.deter) and torch.equal(tr["deter"], entries["deter"][:, -1])
        st = r.starts(entries, 3)
        assert st["deter"].shape == (B * 3, r.deter)
        cf = r.carry_from_entry(entries["deter"][:, -1].half(), entries["stoch"][:, -1].argmax(-1).to(torch.int8))
        assert cf["deter"].shape == (B, r.deter) and cf["stoch"].shape == (B, r.stoch, r.classes)
        pol = lambda c: {"ego": torch.zeros(c["deter"].shape[0], dtype=torch.long),
                         "partner": torch.ones(c["deter"].shape[0], dtype=torch.long)}
        _, ifeat, iact = r.imagine(st, pol, 4)
        assert ifeat["deter"].shape == (B * 3, 4, r.deter) and set(iact) == {"ego", "partner"}


# ------------------------------------------------------------------------------------------------------------------ V2
@pytest.mark.parametrize("model", MODELS)
def test_v2_trainer_actor_critic_routing(model):
    m = modules(model, preset="dv3-12m-coop")
    assert m.wm.feat_dim == 2688
    first = lambda mod: next(p for n, p in mod.named_parameters() if n.endswith("kernel"))
    assert first(m.actor).shape[0] == 2688 and first(m.critic).shape[0] == 2688


def test_v2_cli_refuses_ac_input_env():
    for model in MODELS:
        r = subprocess.run([sys.executable, "-B", "-m", "world_models.core.training", "--layout", "cramped_room", "--partner-type",
                            "carroll_bc", "--partner-model", "x.npz", "--total-env-steps", "160", "--train-ratio", "16",
                            "--model", model, "--ac-input", "env", "--cpu"], cwd=REPO, capture_output=True, text=True)
        assert r.returncode != 0 and "ac-input" in (r.stdout + r.stderr), (model, r.stdout[-500:], r.stderr[-500:])


# ------------------------------------------------------------------------------------------------------------------ V3
@pytest.mark.parametrize("model", MODELS)
def test_v3_previous_timestep_inputs(model):
    m = modules(model)
    r = m.wm.rssm
    g = torch.Generator().manual_seed(2)
    deter = torch.randn(3, r.deter, generator=g)
    stoch = torch.nn.functional.one_hot(torch.randint(0, r.classes, (3, r.stoch), generator=g), r.classes).float()
    act = r.embed_action({"ego": torch.randint(0, 6, (3,), generator=g), "partner": torch.randint(0, 6, (3,), generator=g)})
    with torch.no_grad():
        new = r.core(deter, stoch, act)
        he, ht = r.split_deter(deter)
        ze, zt = (x.reshape(3, -1) for x in r.split(stoch))
        a = act / torch.clamp(act.abs(), min=1.0)
        want_t = r._module_core(r.team, ht, he, zt, ze, a)          # previous env state, not the new one
        want_e = r._module_core(r.env, he, ht, ze, zt, a)
    assert torch.equal(new[:, r.deter_env:], want_t) and torch.equal(new[:, :r.deter_env], want_e)
    if model == "hawmmod":
        he_new = new[:, :r.deter_env]
        with torch.no_grad():
            other = r._module_core(r.team, ht, he_new, zt, ze, a)
        assert not torch.equal(other, want_t)                      # the new env state would give a different result


# ------------------------------------------------------------------------------------------------------------------ V4
@pytest.mark.parametrize("model", MODELS)
def test_v4_imagination_cross_conditioning(model):
    m = modules(model)
    wm, r = m.wm, m.wm.rssm
    b = batch(r, B=2, L=4)
    with torch.no_grad():
        _, entries, feat = r.observe(r.initial(2), wm.encode(b["obs"]), {"ego": b["ego_action"],
                                     "partner": b["partner_action"]}, b["is_first"])
        H, N = 6, 8
        acts = {"ego": torch.randint(0, 6, (N, H + 1)), "partner": torch.randint(0, 6, (N, H + 1))}
        index = torch.randint(0, r.classes, (N, H, r.stoch))
        base = imagine(r, m.actor, wm.partner_head, wm.reward_head, entries, feat, horizon=H, actions=acts, index=index)
        E, T = slice(0, r.deter_env), slice(r.deter_env, r.deter)
        for target, other in (("env", T), ("team", E)):
            ent = {k: v.clone() for k, v in entries.items()}
            if target == "env":
                ent["deter"][..., E] += 1.0
                ent["stoch"][..., :r.env_stoch, :] = ent["stoch"][..., :r.env_stoch, :].roll(1, -1)
            else:
                ent["deter"][..., T] += 1.0
                ent["stoch"][..., r.env_stoch:, :] = ent["stoch"][..., r.env_stoch:, :].roll(1, -1)
            pert = imagine(r, m.actor, wm.partner_head, wm.reward_head, ent, feat, horizon=H, actions=acts, index=index)
            same = torch.equal(pert["feat"]["deter"][:, 1:, other], base["feat"]["deter"][:, 1:, other])
            assert same == (model == "hawmind"), (model, target)


# ------------------------------------------------------------------------------------------------------------------ V5
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("layout", list(LAYOUT_OBS))
def test_v5_layouts(model, layout):
    obs = LAYOUT_OBS[layout]
    m = modules(model, obs=obs)
    r = m.wm.rssm
    b = batch(r, obs=obs)
    out = combined_step(m, b, 1e-4)
    assert float(out["metrics"]["finite/grads"]) == 1.0 and float(out["metrics"]["finite/loss"]) == 1.0
    with torch.no_grad():
        _, entries, feat = r.observe(r.initial(2), m.wm.encode(b["obs"]), {"ego": b["ego_action"],
                                     "partner": b["partner_action"]}, b["is_first"])
        img = imagine(r, m.actor, m.wm.partner_head, m.wm.reward_head, entries, feat, horizon=5)
    assert img["feat"]["deter"].shape[-1] == r.deter and torch.isfinite(img["reward"]).all()
    rec = m.wm.decoder(r.feat2tensor(feat))
    assert rec.shape[-2:] == obs[1:]
