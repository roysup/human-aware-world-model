"""Tests of the observation model: T-OBS-1, T-OBS-4 and T-REC-1..5.

T-OBS-1  every one of the 26 channels is typed (21 binary, 5 count channels); the channel order is overcooked_ai's
         lossless encoding (checked functionally on cramped_room's start state); the supports cover every value in
         the recorded training replays (tests/data/replay_obs_values.json, 11 snapshots, 2.2M observations)
T-OBS-4  decoder shapes; every decoder parameter receives a non-zero gradient; init scales (fan-in rule)
T-REC-1  Bernoulli NLL = binary_cross_entropy_with_logits and DV3's Binary (golden head_continue), 1e-6
T-REC-2  categorical NLL = torch cross-entropy and DV3's Categorical (golden head_policy, head_policy_os1), 1e-6
T-REC-3  dNLL / dlogit = p - y for both families, 1e-6
T-REC-4  every recorded value maps to a class and back exactly; no out-of-support value
T-REC-5  reduction: sum over the observation entries per sample, mean over (B, T)
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from rssm.dv3.tests import goldens as G                                       # noqa: E402
from rssm.dv3 import obs as O                                           # noqa: E402
from rssm.dv3.losses import WorldModel, wm_loss                         # noqa: E402
from rssm.dv3.nets import TN_STD, WINIT_SCALE                           # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "replay_obs_values.json")
SPEC = O.ObsSpec()


def rand_obs(gen, *lead):
    """Random raw observation with every channel inside its support."""
    o = torch.zeros(*lead, 26, 5, 4)
    for c in SPEC.binary:
        o[..., c, :, :] = torch.randint(0, 2, (*lead, 5, 4), generator=gen).float()
    for c, k in SPEC.count.items():
        o[..., c, :, :] = torch.randint(0, k, (*lead, 5, 4), generator=gen).float()
    return o


def recorded():
    with open(DATA, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------- T-OBS-1
def test_t_obs_1_every_channel_typed_and_logit_layout():
    assert len(O.CHANNEL_NAMES) == 26 and SPEC.shape == (26, 5, 4)
    assert set(SPEC.binary) | set(SPEC.count) == set(range(26)) and not set(SPEC.binary) & set(SPEC.count)
    assert len(SPEC.binary) == 21 and SPEC.count == {16: 4, 17: 4, 18: 4, 19: 4, 20: 21}
    assert SPEC.n_logits == 21 + 4 * 4 + 21 == 58
    spans = [SPEC.offsets[c] for c in sorted(SPEC.count)]
    assert spans[0][0] == 21 and spans[-1][1] == 58
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))            # contiguous, non-overlapping
    # count supports equal the divisors' ranges (0..divisor): the scaled input and the classes describe the same values
    assert all(SPEC.count[c] == int(SPEC.divisors[c]) + 1 for c in SPEC.count)


def test_t_obs_1_channel_order_is_overcooked_lossless_encoding():
    from overcooked_ai_py.mdp.actions import Direction
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    mdp = OvercookedGridworld.from_layout_name("cramped_room")
    s = mdp.get_standard_start_state()
    for ego in (0, 1):
        x = np.transpose(np.asarray(mdp.lossless_state_encoding(s, horizon=400)[ego]), (2, 0, 1))
        assert x.shape == SPEC.shape

        def only(ch, locs):
            m = np.zeros(x.shape[1:])
            for p in locs:
                m[p] = 1
            assert np.array_equal(x[ch], m), O.CHANNEL_NAMES[ch]
        name = dict(enumerate(O.CHANNEL_NAMES))
        only(0, [s.players[ego].position]); only(1, [s.players[1 - ego].position])
        for i, pl in ((0, s.players[ego]), (1, s.players[1 - ego])):
            k = 2 + 4 * i + Direction.DIRECTION_TO_INDEX[pl.orientation]
            assert name[k].endswith(f"orientation_{Direction.DIRECTION_TO_INDEX[pl.orientation]}")
            only(k, [pl.position])
        only(10, mdp.get_pot_locations()); only(11, mdp.get_counter_locations())
        only(12, mdp.get_onion_dispenser_locations()); only(13, mdp.get_tomato_dispenser_locations())
        only(14, mdp.get_dish_dispenser_locations()); only(15, mdp.get_serving_locations())
        assert not x[16:25].any()                                          # empty pots, no objects at the start


def test_t_obs_1_supports_cover_every_recorded_value():
    r = recorded()
    assert len(r["files"]) == 11 and r["total_rows"] == 11 * 200_000
    assert sorted(r["values"], key=int) == [str(c) for c in range(26)]
    for c in range(26):
        vals = sorted(int(v) for v in r["values"][str(c)])
        k = SPEC.count.get(c, 2)
        assert vals and min(vals) >= 0 and max(vals) <= k - 1, (c, vals)
        assert sum(r["values"][str(c)].values()) == r["total_rows"] * 20  # 20 cells per observation


# ---------------------------------------------------------------------------------------------------------- T-OBS-4
def test_t_obs_4_decoder_shapes_and_every_parameter_gets_a_gradient():
    torch.manual_seed(4)
    dec = O.Decoder(2560, SPEC)
    gen = torch.Generator().manual_seed(4)
    feat = torch.randn(3, 5, 2560, generator=gen)
    logits = dec(feat)
    assert logits.shape == (3, 5, 58, 5, 4)
    assert dec(feat[0, 0]).shape == (58, 5, 4)
    O.ObsLikelihood(SPEC).nll(logits, rand_obs(gen, 3, 5)).mean().backward()
    for n, p in dec.named_parameters():
        assert p.grad is not None and float(p.grad.abs().max()) > 0, n
    n_params = sum(p.numel() for p in dec.parameters())
    assert n_params == 856_570                         # decoder 0.86M


def test_t_obs_4_conv_init_scales_pooled_over_10_seeds():
    """Encoder convs and decoder (transposed) convs and Linears: DV3's trunc-normal fan-in rule, within 2% pooled."""
    fan = {"encoder.conv1": 26 * 25, "encoder.conv2": 32 * 9, "encoder.conv3": 64 * 9,
           "decoder.proj1": 2560, "decoder.proj2": 256,
           "decoder.convt1": 64 * 9, "decoder.convt2": 64 * 9, "decoder.convt3": 32 * 25}
    vals = {k: [] for k in fan}
    for s in range(10):
        torch.manual_seed(s)
        mods = {"encoder": O.Encoder(SPEC), "decoder": O.Decoder(2560, SPEC)}
        for k in fan:
            part, name = k.split(".")
            m = getattr(mods[part], name)
            w = m.kernel if hasattr(m, "kernel") else m.weight
            vals[k].append(w.detach().double().numpy().ravel())
            assert float(m.bias.detach().abs().max()) == 0.0, k
        for m in list(mods["encoder"].modules()) + list(mods["decoder"].modules()):
            if isinstance(m, O.RMSNorm):
                assert torch.all(m.weight == 1)
    for k, chunks in vals.items():
        v = np.concatenate(chunks)
        expected = WINIT_SCALE * TN_STD / math.sqrt(fan[k])
        assert abs(v.std() / expected - 1) <= 0.02, (k, v.std() / expected - 1)
        assert np.abs(v).max() <= 2 * WINIT_SCALE / math.sqrt(fan[k]) * (1 + 1e-6), k


# --------------------------------------------------------------------------------------------------- T-REC-1, 2, 3
def test_t_rec_1_bernoulli_nll_equals_bce_and_dv3_binary():
    gen = torch.Generator().manual_seed(5)
    logits = 4 * torch.randn(3, 4, 58, 5, 4, generator=gen)
    obs = rand_obs(gen, 3, 4)
    lik = O.ObsLikelihood(SPEC)
    lb, _ = lik.split(logits)
    yb, _ = lik.targets(obs)
    got = lik.nll_parts(logits, obs)["binary"]
    ref = F.binary_cross_entropy_with_logits(lb, yb, reduction="none")
    assert float((got - ref).abs().max()) <= 1e-6
    d = G.load("head_continue")                                            # DV3 outs.Binary, soft target 1 - 1/333
    nll = O.bernoulli_nll(G.t(d["out.logit"]), G.t(d["in.target"]))
    assert float((nll.double() - torch.as_tensor(d["out.loss"]).double()).abs().max()) <= 1e-6
    prob1 = torch.exp(-O.bernoulli_nll(G.t(d["out.logit"]), torch.ones(7)))
    assert float((prob1.double() - torch.as_tensor(d["out.prob1"]).double()).abs().max()) <= 1e-6


@pytest.mark.parametrize("case", ["head_policy", "head_policy_os1"])
def test_t_rec_2_categorical_nll_equals_cross_entropy_and_dv3_categorical(case):
    gen = torch.Generator().manual_seed(6)
    logits = 4 * torch.randn(3, 4, 58, 5, 4, generator=gen)
    obs = rand_obs(gen, 3, 4)
    lik = O.ObsLikelihood(SPEC)
    _, lc = lik.split(logits)
    _, yc = lik.targets(obs)
    parts = lik.nll_parts(logits, obs)
    for c, k in SPEC.count.items():
        ref = F.cross_entropy(lc[c].reshape(-1, k, 5, 4), yc[c].reshape(-1, 5, 4), reduction="none")
        assert float((parts[f"count{c}"] - ref.reshape(3, 4, 5, 4)).abs().max()) <= 1e-6, c
    d = G.load(case)                                                        # DV3 outs.Categorical (no unimix)
    nll = O.categorical_nll(G.t(d["out.logits"]), torch.as_tensor(d["in.act"]).long(), -1)
    assert float((-nll.double() - torch.as_tensor(d["out.logp"]).double()).abs().max()) <= 1e-6


def test_t_rec_3_gradient_is_p_minus_y():
    gen = torch.Generator().manual_seed(7)
    logits = (3 * torch.randn(2, 3, 58, 5, 4, generator=gen)).requires_grad_(True)
    obs = rand_obs(gen, 2, 3)
    lik = O.ObsLikelihood(SPEC)
    lik.nll(logits, obs).sum().backward()
    g = logits.grad
    lb, lc = lik.split(logits.detach())
    yb, yc = lik.targets(obs)
    nb = len(SPEC.binary)
    assert float((g[..., :nb, :, :] - (torch.sigmoid(lb) - yb)).abs().max()) <= 1e-6
    for c, (a, b) in SPEC.offsets.items():
        p = torch.softmax(lc[c], dim=-3)
        y = F.one_hot(yc[c], b - a).permute(0, 1, 4, 2, 3).float()
        assert float((g[..., a:b, :, :] - (p - y)).abs().max()) <= 1e-6, c


# ---------------------------------------------------------------------------------------------------------- T-REC-4
def test_t_rec_4_recorded_values_map_to_a_class_and_back():
    r = recorded()
    for c in range(26):
        v = np.array(sorted(int(x) for x in r["values"][str(c)]), np.float32)
        k = SPEC.to_class(c, v)
        assert k.dtype == np.int64 and np.array_equal(SPEC.from_class(c, k), v), c
        # and through the likelihood: a one-entry observation with that value is accepted and its mode recovers it
        obs = torch.zeros(len(v), 26, 5, 4)
        obs[:, c, 2, 1] = torch.as_tensor(v)
        _, cats = O.ObsLikelihood(SPEC).targets(obs)
        if c in SPEC.count:
            assert torch.equal(cats[c][:, 2, 1].float(), torch.as_tensor(v)), c
    for c, k in SPEC.count.items():                                          # out-of-support values are refused
        for bad in (-1.0, float(k), 0.5):
            with pytest.raises(ValueError):
                SPEC.to_class(c, np.array([bad]))
            obs = torch.zeros(1, 26, 5, 4)
            obs[0, c, 0, 0] = bad
            with pytest.raises(ValueError):
                O.ObsLikelihood(SPEC).targets(obs)
    obs = torch.zeros(1, 26, 5, 4)
    obs[0, 3, 0, 0] = 2.0
    with pytest.raises(ValueError):
        O.ObsLikelihood(SPEC).targets(obs)


def test_t_rec_4_mode_round_trip_on_one_hot_logits():
    """Logits that put all mass on the observed classes decode (mode) to exactly the observation."""
    gen = torch.Generator().manual_seed(8)
    obs = rand_obs(gen, 6)
    lik = O.ObsLikelihood(SPEC)
    yb, yc = lik.targets(obs)
    logits = torch.zeros(6, 58, 5, 4)
    logits[:, :21] = 10 * (2 * yb - 1)
    for c, (a, b) in SPEC.offsets.items():
        logits[:, a:b] = 10 * F.one_hot(yc[c], b - a).permute(0, 3, 1, 2).float()
    assert torch.equal(lik.mode(logits), obs)


# ---------------------------------------------------------------------------------------------------------- T-REC-5
def test_t_rec_5_sum_over_entries_mean_over_batch_and_time():
    gen = torch.Generator().manual_seed(9)
    lik = O.ObsLikelihood(SPEC)
    logits = (2 * torch.randn(3, 4, 58, 5, 4, generator=gen)).double()
    obs = rand_obs(gen, 3, 4)
    nll = lik.nll(logits, obs)
    assert nll.shape == (3, 4)
    parts = lik.nll_parts(logits, obs)
    flat = torch.cat([parts["binary"].reshape(3, 4, -1)] + [parts[f"count{c}"].reshape(3, 4, -1)
                                                              for c in sorted(SPEC.count)], -1)
    assert flat.shape[-1] == 21 * 20 + 5 * 20 == 520                        # every observation entry, once
    assert float((nll - flat.sum(-1)).abs().max()) <= 1e-12 * float(flat.sum(-1).abs().max())
    # each sample's NLL depends only on its own logits and observation (exact)
    for b, t in ((0, 0), (2, 3)):
        assert torch.equal(lik.nll(logits[b, t], obs[b, t]), nll[b, t])
    # uniform logits: every binary entry costs log 2 and every count entry log K
    z = lik.nll(torch.zeros(2, 58, 5, 4, dtype=torch.float64), obs[0, :2])
    exp = 20 * (21 * math.log(2) + 4 * math.log(4) + math.log(21))
    assert float((z - exp).abs().max()) <= 1e-12 * exp
    # the world-model loss takes the mean over (B, T) of these per-sample sums, scale 1
    torch.manual_seed(9)
    wm = WorldModel(rssm_kw=dict(G.SMALL))
    B, T = 3, 4
    obs = rand_obs(gen, B, T)
    act = {"ego": torch.randint(0, 6, (B, T), generator=gen), "partner": torch.randint(0, 6, (B, T), generator=gen)}
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    total, losses, outs = wm_loss(wm, wm.rssm.initial(B), obs, act, first, torch.zeros(B, T),
                                  torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.bool),
                                  generator=torch.Generator().manual_seed(0))
    assert losses["rec"].shape == (B, T) and torch.equal(outs["terms"]["rec"], losses["rec"].mean())
    x = wm.rssm.feat2tensor(outs["feat"])
    assert torch.equal(losses["rec"], lik.nll(wm.decoder(x), obs))
