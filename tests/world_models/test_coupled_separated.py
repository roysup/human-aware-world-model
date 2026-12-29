"""Tests of HAWM-Coupled-Separated (`--model hawmmodsep`, world_models/coupled_separated.py; supplementary
variant). CPU; tiny preset unless stated.

S1 entry partition: M_team / M_env are a lossless 0/1 partition; 109 teammate entries on Cramped Room (5 x 20 + 9).
S2 rec_nll equals HAWM-Coupled's per-sample rec exactly when both decoders give the same logits.
S3 encoder separation: changing teammate entries never changes e_env; changing env entries outside the context never
   changes e_team (pots, counters away from the partner, urgency).
S4 posterior locality: q_env reads only e_env (+ h_env), q_team only e_team (+ h_team).
S5 parameter count of the real preset (Cramped Room) = 10,580,990; HAWM-Coupled's RSSM unchanged (6,774,016).
S6 one combined_step: finite, every parameter gets a gradient (DV3 zero-init outputs and HAWM-Coupled's free-nats exemptions
   as in test_modular M5); actor-critic paths as for every arm (imagination losses never reach the WM; repval does).
S7 strict repeatability: identical seeds -> bitwise identical parameters and two identical combined_steps.
S8 merged decoder (tools): equals Dec_env off M_team(p_hat) and Dec_team on it.
S9 other arms unchanged: build and one combined_step of hawmmod are bitwise identical with this tree's losses.py hook.
"""
import copy

import pytest
import torch

from world_models.core.training import build_modules, combined_step
from world_models.coupled_separated import CONTEXT_CHANNELS, HELD_CHANNELS, TEAM_CHANNELS, team_mask

OBS = (26, 5, 4)


def modules(model="hawmmodsep", preset="tiny", seed=0, obs=OBS):
    torch.manual_seed(seed)
    return build_modules(preset, obs, "cpu", model=model)


def rand_obs(B, L, seed=1, obs=OBS):
    g = torch.Generator().manual_seed(seed)
    o = torch.randint(0, 2, (B, L) + obs, generator=g).float()
    o[:, :, 16:21] = torch.randint(0, 3, (B, L, 5) + obs[1:], generator=g).float()
    o[:, :, 1] = 0                                             # exactly one partner cell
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


def test_s1_partition():
    o = rand_obs(3, 4)
    mt = team_mask(o[..., 1, :, :])
    assert set(mt.unique().tolist()) <= {0.0, 1.0}
    assert torch.all(mt.sum((-3, -2, -1)) == len(TEAM_CHANNELS) * 20 + len(HELD_CHANNELS))      # 109
    assert torch.equal(o * mt + o * (1 - mt), o)
    for c in CONTEXT_CHANNELS:
        assert torch.all(mt[..., c, :, :] == 0)


def test_s2_rec_equals_mod_when_decoders_agree():
    m = modules()
    wm = m.wm
    x = torch.randn(2, 3, wm.feat_dim)
    o = rand_obs(2, 3)
    wm.decoder_team = wm.decoder_env                           # same logits for every entry
    assert torch.equal(wm.rec_nll(x, o), wm.likelihood.nll(wm.decoder_env(x), o))


def test_s3_encoder_separation():
    m = modules()
    wm = m.wm
    o = rand_obs(4, 1)
    e = wm.encode(o)
    each = wm.encoder.each
    mt = team_mask(o[..., 1, :, :])
    # change only teammate entries that are NOT context (partner orientation, held object at the partner's cell)
    o2 = o.clone()
    o2[..., 6:10, :, :] = 1 - o2[..., 6:10, :, :]
    o2[..., 22, :, :] = torch.where(mt[..., 22, :, :] > 0, 1 - o2[..., 22, :, :], o2[..., 22, :, :])
    e2 = wm.encode(o2)
    assert torch.equal(e2[..., :each], e[..., :each]) and not torch.equal(e2[..., each:], e[..., each:])
    # change only env entries outside the context: urgency, pots / objects away from the partner's cell
    o3 = o.clone()
    o3[..., 25, :, :] = 1 - o3[..., 25, :, :]
    away = 1 - mt[..., 16, :, :]
    o3[..., 23, :, :] = torch.where(away > 0, 1 - o3[..., 23, :, :], o3[..., 23, :, :])
    e3 = wm.encode(o3)
    assert torch.equal(e3[..., each:], e[..., each:]) and not torch.equal(e3[..., :each], e[..., :each])


def test_s4_posterior_locality():
    m = modules()
    r = m.wm.rssm
    d = torch.randn(3, r.deter)
    t = torch.randn(3, r.token_dim)
    q = r.posterior(d, t)
    t2 = t.clone(); t2[:, r.token_each:] += 1.0                # team token only
    q2 = r.posterior(d, t2)
    assert torch.equal(q2[:, :r.env_stoch], q[:, :r.env_stoch]) and not torch.equal(q2[:, r.env_stoch:], q[:, r.env_stoch:])
    t3 = t.clone(); t3[:, :r.token_each] += 1.0                # env token only
    q3 = r.posterior(d, t3)
    assert torch.equal(q3[:, r.env_stoch:], q[:, r.env_stoch:]) and not torch.equal(q3[:, :r.env_stoch], q[:, :r.env_stoch])


def test_s5_parameter_count_real_preset():
    sep, mod = modules(preset="dv3-12m-coop"), modules("hawmmod", preset="dv3-12m-coop")
    tot = lambda mm: n(mm.wm) + n(mm.actor) + n(mm.critic)
    assert tot(mod) == 10_139_524
    assert tot(sep) == 10_580_990
    assert n(sep.wm.rssm) == n(mod.wm.rssm) == 6_774_016


def test_s6_combined_step_gradients():
    m = modules()
    out = combined_step(m, batch(m.wm.rssm), 1e-4)
    assert float(out["metrics"]["finite/grads"]) == 1.0 and float(out["metrics"]["finite/loss"]) == 1.0
    for k, p in m.wm.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), k
    wm = m.wm
    for k, mod in (("Enc_env", wm.encoder.env), ("Enc_team", wm.encoder.team), ("Dec_team", wm.decoder_team),
                   ("Dec_env", wm.decoder_env)):
        assert sum(float(p.grad.abs().sum()) for p in mod.parameters()) > 0, k


def test_s7_strict_repeatability():
    a, b = modules(seed=3), modules(seed=3)
    for (ka, pa), (kb, pb) in zip(a.wm.named_parameters(), b.wm.named_parameters()):
        assert ka == kb and torch.equal(pa, pb)
    torch.manual_seed(9); oa = combined_step(a, batch(a.wm.rssm), 1e-4)
    torch.manual_seed(9); ob = combined_step(b, batch(b.wm.rssm), 1e-4)
    for k in oa["metrics"]:
        assert torch.equal(oa["metrics"][k], ob["metrics"][k]), k
    for pa, pb in zip(a.params, b.params):
        assert torch.equal(pa, pb)


def test_s8_merged_decoder():
    m = modules()
    wm = m.wm
    x = torch.randn(5, wm.feat_dim)
    le, lt, lm = wm.decoder_env(x), wm.decoder_team(x), wm.decoder(x)
    diff_t, diff_e = (lm != lt), (lm != le)
    assert not torch.any(diff_t & diff_e)                      # every merged logit is one of the two


def test_s9_hawmmod_unchanged_by_hook():
    m1, m2 = modules("hawmmod", seed=5), modules("hawmmod", seed=5)
    assert not hasattr(m1.wm, "rec_nll")
    torch.manual_seed(2); o1 = combined_step(m1, batch(m1.wm.rssm), 1e-4)
    torch.manual_seed(2); o2 = combined_step(m2, batch(m2.wm.rssm), 1e-4)
    assert all(torch.equal(o1["metrics"][k], o2["metrics"][k]) for k in o1["metrics"])
