"""Tests of imagination: T-IM-1, T-JA-4, T-GRAD-1 (actor-critic part), the action / state
alignment of imagine() and a 12M-size check of the actor-critic losses.

T-IM-1   imagine() on the golden RSSM cases rssm_imagine (scripted actions) and rssm_imagine_policy (the golden's
         sampled joint actions, teacher-forced): first state, H imagined states, the actions and the closing action;
         rewards. The golden imagine cases contain no reward head, so the rewards are checked by composition:
         reward[:, i] is the reward head on imgfeat[:, i] (exactly), and on the golden's imagined states it agrees with
         the reward head applied to the golden states within the forward tolerance (head parameters from the
         head_reward_nd golden, itself verified in test_heads_v3.py).
align    with a callable policy, imgact[:, i] is the action taken at imgfeat[:, i] (agent.py:197-200), for the ego
         (actor) and the partner (partner head); imgfeat[:, i + 1] follows from imgfeat[:, i] and imgact[:, i]
T-JA-4   partner actions in imagination follow the partner head's distribution, and ego actions the actor's:
         chi-square over 10^5 samples, p > 0.01 (and a negative control that the test discriminates). The categorical
         draws inside imagine() come from a fixed, platform-independent random stream (SplitMix64, exact inverse-CDF
         sampling in float64) that replaces torch.multinomial for this test only, so the outcome is identical on every
         platform and torch version; with torch's own sampler a correct implementation would fail each of the two
         checks with probability 0.01 on any platform whose random stream has not been observed. The probabilities
         that imagine() hands to the sampler are checked to be the heads'
         softmax; that CategoricalDist.sample is torch.multinomial on exactly these probabilities is T-AC-2.
T-GRAD-1 imagination tensors carry no gradient; the policy and value losses give exactly zero gradient to every
         world-model parameter (encoder, RSSM, decoder, reward head, partner head); the actor gets gradient only from
         the policy loss and the critic only from the value and replay-value losses; the replay-value loss reaches the
         encoder (repval_grad True); the slow critic gets no gradient
"""
from __future__ import annotations

import contextlib
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from rssm.dv3.tests import goldens as G                                          # noqa: E402
from rssm.dv3 import heads as H                                            # noqa: E402
from rssm.dv3 import imagine as I                                          # noqa: E402
from rssm.dv3 import losses as L                                           # noqa: E402
from rssm.dv3.dists import CategoricalDist                                 # noqa: E402
from rssm.dv3.nets import load_dv3_params                                  # noqa: E402
from rssm.dv3.obs import ObsSpec                                           # noqa: E402
from rssm.dv3.rssm import RSSMv3                                           # noqa: E402
from rssm.normalize import make_advnorm, make_retnorm, make_valnorm       # noqa: E402

SPEC = ObsSpec()


def check_all(results):
    bad = [msg for ok, msg in results if not ok]
    assert not bad, "\n".join(bad)
    assert results


def chi2_sf_df5(x: float) -> float:
    """Survival function of the chi-square distribution with 5 degrees of freedom (closed form for odd df)."""
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 / math.pi) * math.exp(-x / 2) * (math.sqrt(x) + x ** 1.5 / 3)


def chi2_p(counts: torch.Tensor, probs: torch.Tensor) -> float:
    n = float(counts.sum())
    expected = probs.double() * n
    assert float(expected.min()) >= 5, "expected counts too small for the chi-square test"
    x = float(((counts.double() - expected) ** 2 / expected).sum())
    return chi2_sf_df5(x)


# ------------------------------------------------------------------------------------------------- fixtures
def rand_obs(gen, *lead):
    o = torch.zeros(*lead, 26, 5, 4)
    for c in SPEC.binary:
        o[..., c, :, :] = torch.randint(0, 2, (*lead, 5, 4), generator=gen).float()
    for c, k in SPEC.count.items():
        o[..., c, :, :] = torch.randint(0, k, (*lead, 5, 4), generator=gen).float()
    return o


def make_models(seed=0, rssm_kw=None):
    """World model (golden sizes unless given), actor, critic and slow critic with non-trivial output layers (the
    zero-initialised reward / critic outputs and the 0.01-scaled actor output would hide gradient paths)."""
    torch.manual_seed(seed)
    wm = L.WorldModel(rssm_kw=dict(rssm_kw or G.SMALL))
    actor, critic = H.Actor(wm.feat_dim), H.Critic(wm.feat_dim)
    with torch.no_grad():
        wm.reward_head.head.logits.kernel.normal_(0, 0.05)
        actor.head["ego"].logits.kernel.normal_(0, 0.1)
        critic.head.logits.kernel.normal_(0, 0.05)
    slow = H.SlowCritic(critic)
    with torch.no_grad():
        for p in slow.model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return wm, actor, critic, slow


def make_batch(B=3, T=7, seed=1):
    gen = torch.Generator().manual_seed(seed)
    act = {"ego": torch.randint(0, 6, (B, T), generator=gen), "partner": torch.randint(0, 6, (B, T), generator=gen)}
    ctx = {k: torch.randint(0, 6, (B,), generator=gen) for k in act}
    b = {"obs": rand_obs(gen, B, T), "action": act,
         "prevact": {k: torch.cat([ctx[k][:, None], v[:, :-1]], 1) for k, v in act.items()},
         "is_first": torch.zeros(B, T, dtype=torch.bool), "is_last": torch.zeros(B, T, dtype=torch.bool),
         "reward": torch.randn(B, T, generator=gen) * 3,
         "index": torch.randint(0, G.SMALL["classes"], (B, T, G.SMALL["stoch"]), generator=gen)}
    b["is_first"][:, 0] = True
    if B > 1 and T > 4:
        b["is_first"][1, 4] = True
        b["is_last"][1, 3] = True
    b["is_last"][B - 1, T - 1] = True
    return b


def _golden_rssm(d):
    torch.manual_seed(0)
    m = RSSMv3(G.NTOK, **G.SMALL)
    own = dict(m.named_parameters())
    used = set()
    for k, v in G.params(d, "dyn/").items():
        layer, leaf = k.split("/", 1)[1].rsplit("/", 1)
        name = layer + "." + {"kernel": "kernel", "bias": "bias", "scale": "weight"}[leaf]
        with torch.no_grad():
            own[name].copy_(torch.as_tensor(v))
        used.add(name)
    assert used and all(n.startswith("obs") for n in set(own) - used)   # imagination never uses the posterior layers
    return m


def _golden_reward_head():
    head = H.MLPHead(80, "symexp_twohot", layers=1, units=16, outscale=0.0)
    load_dv3_params(head, G.params(G.load("head_reward_nd")), "rew")
    return head


# ------------------------------------------------------------------------------------------------------- T-IM-1
@pytest.mark.parametrize("case", ["rssm_imagine", "rssm_imagine_policy"])
def test_t_im_1_imagine_states_actions_and_rewards_against_the_golden(case):
    d = G.load(case)
    rssm, rew_head = _golden_rssm(d), _golden_reward_head()
    gold_act = {k: torch.as_tensor(d["out.action." + k]).long() for k in ("ego", "partner")}
    B, Hh = gold_act["ego"].shape
    if case == "rssm_imagine":
        assert all(np.array_equal(d["out.action." + k], d["in.policy." + k]) for k in ("ego", "partner"))
    carry = {"deter": G.t(d["in.carry.deter"]), "stoch": G.t(d["in.carry.stoch"])}
    entries = {k: v[:, None] for k, v in carry.items()}                  # B sequences of length 1: K = 1
    gen = torch.Generator().manual_seed(0)
    feat = dict(entries, logit=torch.randn(B, 1, 4, 4, generator=gen))  # posterior feat of the start
    close = {"ego": torch.tensor([1, 4, 2]), "partner": torch.tensor([5, 0, 3])}
    actions = {k: torch.cat([gold_act[k], close[k][:, None]], 1) for k in gold_act}
    img = I.imagine(rssm, None, None, rew_head, entries, feat, horizon=Hh, actions=actions,
                    index=G.onehot_index(d["out.feat.stoch"]))
    assert img["shape"] == (B, 1)
    res = []
    for k in ("deter", "stoch", "logit"):
        assert img["feat"][k].shape[:2] == (B, Hh + 1)
        assert torch.equal(img["feat"][k][:, 0], feat[k][:, 0])                          # step 0 = the start
        res.append(G.cmp_fwd(f"feat.{k}", img["feat"][k][:, 1:], d[f"out.feat.{k}"]))  # H imagined states
    for k in ("ego", "partner"):
        assert torch.equal(img["action"][k][:, :Hh], gold_act[k]) and torch.equal(img["action"][k][:, Hh], close[k])
    # rewards: exactly the reward head on every imagined feat; on the golden states within the tolerance
    with torch.no_grad():
        assert torch.equal(img["reward"], rew_head(rssm.feat2tensor(img["feat"])).pred())
        gold_x = torch.cat([G.t(d["out.feat.deter"]), G.t(d["out.feat.stoch"]).reshape(B, Hh, -1)], -1)
        ref = rew_head(gold_x).pred()
    res.append(G.cmp_fwd("reward[:, 1:] vs reward head on the golden states", img["reward"][:, 1:], ref.numpy()))
    assert float(ref.abs().min()) > 0.05                                 # a non-degenerate reward head
    check_all(res)
    for v in list(img["feat"].values()) + [img["tensor"], img["reward"]]:
        assert not v.requires_grad


# --------------------------------------------------------------------------------------- action / state alignment
class _Deterministic(nn.Module):
    """Action = argmax of a fixed random projection of the state; logits 1e4 * one-hot, so the categorical sample is
    that action (the other classes have probability e^-1e4 = 0 in float32)."""

    def __init__(self, dim, seed, key=None):
        super().__init__()
        self.register_buffer("w", torch.randn(dim, 6, generator=torch.Generator().manual_seed(seed)))
        self.key, self.inputs = key, []

    def choose(self, x):
        return (x @ self.w).argmax(-1)

    def forward(self, x):
        self.inputs.append(x)
        dist = CategoricalDist(1e4 * F.one_hot(self.choose(x), 6).float())
        return {self.key: dist} if self.key else dist


def test_imagined_action_i_is_taken_at_imagined_state_i():
    wm, *_ = make_models(4)
    rssm = wm.rssm
    B, T, Hh = 2, 3, 6
    gen = torch.Generator().manual_seed(8)
    deter = torch.randn(B, T, rssm.deter, generator=gen)
    stoch = F.one_hot(torch.randint(0, rssm.classes, (B, T, rssm.stoch), generator=gen), rssm.classes).float()
    entries = {"deter": deter, "stoch": stoch}
    feat = dict(entries, logit=torch.randn(B, T, rssm.stoch, rssm.classes, generator=gen))
    actor, partner = _Deterministic(wm.feat_dim, 1, "ego"), _Deterministic(wm.feat_dim, 2)
    index = torch.randint(0, rssm.classes, (B * T, Hh, rssm.stoch), generator=gen)
    img = I.imagine(rssm, actor, partner, wm.reward_head, entries, feat, horizon=Hh, index=index)
    x = img["tensor"]
    assert x.shape == (B * T, Hh + 1, wm.feat_dim)
    assert len(actor.inputs) == len(partner.inputs) == Hh + 1          # H steps + the closing action
    for i in range(Hh + 1):
        assert torch.equal(actor.inputs[i], x[:, i]) and torch.equal(partner.inputs[i], x[:, i]), i
        assert torch.equal(img["action"]["ego"][:, i], actor.choose(x[:, i])), i
        assert torch.equal(img["action"]["partner"][:, i], partner.choose(x[:, i])), i
    assert not torch.equal(img["action"]["ego"], img["action"]["partner"])  # the two heads are distinguishable
    # the scripted path with these actions reproduces every state exactly: imgfeat[:, i + 1] = step(imgfeat[:, i], a_i)
    img2 = I.imagine(rssm, None, None, wm.reward_head, entries, feat, horizon=Hh, actions=img["action"], index=index)
    assert all(torch.equal(img2["feat"][k], img["feat"][k]) for k in img["feat"])
    # one step by hand from the start state
    with torch.no_grad():
        start = {"deter": deter.reshape(B * T, -1), "stoch": stoch.reshape(B * T, rssm.stoch, rssm.classes)}
        _, f1, _ = rssm.imagine_step(start, {k: v[:, 0] for k, v in img["action"].items()}, index[:, 0])
    assert all(torch.equal(f1[k], img["feat"][k][:, 1]) for k in f1)
    # nlast: only the last K steps of each sequence start trajectories
    img3 = I.imagine(rssm, actor, partner, wm.reward_head, entries, feat, horizon=2, nlast=1)
    assert img3["shape"] == (B, 1) and torch.equal(img3["feat"]["deter"][:, 0], deter[:, -1])


def test_sampling_is_reproducible_with_a_generator():
    wm, actor, *_ = make_models(5)
    b = make_batch(2, 4, 3)
    with torch.no_grad():
        _, _, outs = L.wm_loss(wm, wm.rssm.initial(2), b["obs"], b["prevact"], b["is_first"], b["reward"],
                               b["action"]["partner"], L.partner_ce_mask(b["is_last"]), index=b["index"])
    run = lambda s: I.imagine(wm.rssm, actor, wm.partner_head, wm.reward_head, outs["entries"], outs["feat"],
                              generator=torch.Generator().manual_seed(s))
    a, b2, c = run(1), run(1), run(2)
    assert all(torch.equal(a["feat"][k], b2["feat"][k]) for k in a["feat"])
    assert all(torch.equal(a["action"][k], b2["action"][k]) for k in a["action"])
    assert not all(torch.equal(a["action"][k], c["action"][k]) for k in a["action"])
    assert a["feat"]["deter"].shape == (8, I.IMAG_HORIZON + 1, wm.rssm.deter)


# ------------------------------------------------------------------------------------------------------- T-JA-4
T_JA_4_STREAM_SEED = 23          # fixed before any result was computed (the seed of the test's torch generator)
_GAMMA, _MIX1, _MIX2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def splitmix64(seed: int, start: int, n: int) -> np.ndarray:
    """Outputs start .. start + n - 1 of SplitMix64 (Steele, Lea and Flood 2014) seeded with `seed`. Pure 64-bit
    integer arithmetic (wrap-around), so the stream is identical on every platform and library version."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + _GAMMA * np.arange(start + 1, start + n + 1, dtype=np.uint64)
        z = (z ^ (z >> np.uint64(30))) * _MIX1
        z = (z ^ (z >> np.uint64(27))) * _MIX2
        return z ^ (z >> np.uint64(31))


def inverse_cdf(probs: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact categorical draw per row: the first class k with cdf_k >= u * cdf_K (float64; u in (0, 1]). A class of
    probability 0 is never drawn."""
    cdf = probs.double().cumsum(-1)
    return (cdf < (u.double() * cdf[:, -1])[:, None]).sum(-1).clamp(max=probs.shape[-1] - 1)


class ReferenceCategoricalSampler:
    """Stands in for torch.multinomial(probs (rows, K), 1, generator=...) inside T-JA-4: inverse-CDF sampling from the
    SplitMix64 stream (u = (z >> 11 + 1) * 2^-53). The torch generator argument is ignored. Records every call's
    probabilities, in call order."""

    def __init__(self, seed: int):
        self.seed, self.used, self.calls = seed, 0, []

    def __call__(self, probs, num_samples, replacement=False, *, generator=None, out=None):
        if num_samples != 1 or out is not None or probs.dim() != 2:
            raise NotImplementedError("only the call made by CategoricalDist.sample is supported")
        raw = splitmix64(self.seed, self.used, probs.shape[0])
        self.used += probs.shape[0]
        u = torch.from_numpy(((raw >> np.uint64(11)).astype(np.float64) + 1.0) * 2.0 ** -53)
        self.calls.append(probs.detach().double().clone())
        return inverse_cdf(probs.detach(), u)[:, None]


@contextlib.contextmanager
def reference_sampling(seed: int = T_JA_4_STREAM_SEED):
    sampler, real = ReferenceCategoricalSampler(seed), torch.multinomial
    torch.multinomial = sampler
    try:
        yield sampler
    finally:
        torch.multinomial = real


def t_ja_4_pvalues(stream: str = "reference"):
    """Chi-square p-values of 10^5 imagined first-step actions from one start state against the heads'
    distributions. stream 'reference': the platform-independent stream (asserted); 'torch': torch's own sampler
    (information only)."""
    wm, actor, _, _ = make_models(3)
    rssm, N = wm.rssm, 100_000
    gen = torch.Generator().manual_seed(17)
    deter = torch.randn(1, 1, rssm.deter, generator=gen)
    stoch = F.one_hot(torch.randint(0, rssm.classes, (1, 1, rssm.stoch), generator=gen), rssm.classes).float()
    entries = {"deter": deter.expand(N, 1, -1).contiguous(), "stoch": stoch.expand(N, 1, -1, -1).contiguous()}
    feat = dict(entries, logit=torch.zeros(N, 1, rssm.stoch, rssm.classes))
    run = lambda: I.imagine(rssm, actor, wm.partner_head, wm.reward_head, entries, feat, horizon=1,
                            generator=torch.Generator().manual_seed(23))
    with torch.no_grad():
        x0 = rssm.feat2tensor({"deter": deter[:, 0], "stoch": stoch[:, 0]})
        p_partner = torch.softmax(wm.partner_head(x0).logits, -1)[0]
        p_ego = torch.softmax(actor(x0)["ego"].logits, -1)[0]
    out = {"stream": stream, "n": N}
    if stream == "reference":
        with reference_sampling() as sampler:
            img = run()
        # call order in imagine(): step-0 policy (ego, then partner), the prior latent, the closing action (ego, partner)
        shapes = [tuple(c.shape) for c in sampler.calls]
        out["sampler_calls"] = shapes
        diff = lambda i, p: (float((sampler.calls[i] - p.double()).abs().max())
                             if len(sampler.calls) > i and sampler.calls[i].shape == (N, 6) else math.inf)
        out["input_diff_ego"], out["input_diff_partner"] = diff(0, p_ego), diff(1, p_partner)
        out["stream_values_used"] = sampler.used
    elif stream == "torch":
        img = run()
    else:
        raise ValueError(stream)
    n_partner = torch.bincount(img["action"]["partner"][:, 0], minlength=6)
    n_ego = torch.bincount(img["action"]["ego"][:, 0], minlength=6)
    out.update({"partner": chi2_p(n_partner, p_partner), "ego": chi2_p(n_ego, p_ego),
                "partner_vs_actor": chi2_p(n_partner, p_ego), "ego_vs_partner_head": chi2_p(n_ego, p_partner),
                "max_prob_difference": float((p_partner - p_ego).abs().max()),
                "counts_partner": n_partner.tolist(), "counts_ego": n_ego.tolist(),
                "p_partner": p_partner.tolist(), "p_ego": p_ego.tolist()})
    return out


def test_t_ja_4_imagined_partner_and_ego_actions_follow_their_heads():
    r = t_ja_4_pvalues("reference")
    N, S = r["n"], G.SMALL["stoch"]
    assert r["sampler_calls"] == [(N, 6), (N, 6), (N * S, G.SMALL["classes"]), (N, 6), (N, 6)]
    # the distributions imagine() samples from are the actor's and the partner head's, up to the float32 rounding of a
    # batch of N rows against one row (6e-8 measured; a wrong head differs by 0.11)
    assert r["input_diff_ego"] <= 1e-5 and r["input_diff_partner"] <= 1e-5
    assert r["partner"] > 0.01 and r["ego"] > 0.01
    # the test discriminates: the partner samples do not follow the actor, nor the ego samples the partner head
    assert r["max_prob_difference"] > 0.05
    assert r["partner_vs_actor"] < 1e-6 and r["ego_vs_partner_head"] < 1e-6


def test_t_ja_4_reference_stream_and_sampler():
    """The stream is SplitMix64 (published test vectors), and inverse_cdf draws exactly by the cumulative
    distribution; torch.multinomial is restored after use."""
    M = (1 << 64) - 1

    def scalar(seed, n):                                   # the reference algorithm in Python integers
        x, out = seed, []
        for _ in range(n):
            x = (x + 0x9E3779B97F4A7C15) & M
            z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
            out.append(z ^ (z >> 31))
        return out
    assert splitmix64(1234567, 0, 5).tolist() == [6457827717110365317, 3203168211198807973, 9817491932198370423,
                                                 4593380528125082431, 16408922859458223821]
    assert splitmix64(0, 0, 1).tolist() == [0xE220A8397B1DCDAF]
    assert splitmix64(T_JA_4_STREAM_SEED, 0, 1000).tolist() == scalar(T_JA_4_STREAM_SEED, 1000)
    assert splitmix64(T_JA_4_STREAM_SEED, 600, 400).tolist() == scalar(T_JA_4_STREAM_SEED, 1000)[600:]
    p = torch.tensor([[0.25, 0.0, 0.25, 0.5]]).expand(7, 4)                 # exact in float32 and float64
    u = torch.tensor([1e-16, 0.25, 0.25 + 1e-12, 0.5, 0.5 + 1e-12, 0.999999, 1.0], dtype=torch.float64)
    assert inverse_cdf(p, u).tolist() == [0, 0, 2, 2, 3, 3, 3]          # the class of probability 0 is never drawn
    real = torch.multinomial
    with reference_sampling(5) as s:
        assert torch.multinomial is s
        a = torch.multinomial(torch.full((3, 6), 1 / 6), 1)
    assert torch.multinomial is real and a.shape == (3, 1) and s.used == 3


# ------------------------------------------------------------------------------------------- T-GRAD-1 (AC part)
WM_PARTS = ("encoder.", "rssm.", "decoder.", "reward_head.", "partner_head.")


def _ac_grads(term):
    wm, actor, critic, slow = make_models(0)
    b = make_batch(3, 7, 1)
    _, _, wout = L.wm_loss(wm, wm.rssm.initial(3), b["obs"], b["prevact"], b["is_first"], b["reward"],
                           b["action"]["partner"], L.partner_ce_mask(b["is_last"]), index=b["index"])
    total, losses, outs = L.ac_losses(wm, actor, critic, slow, make_retnorm(), make_valnorm(), make_advnorm(),
                                      wout["feat"], wout["entries"], b["reward"], b["is_last"],
                                      torch.zeros_like(b["is_last"]), generator=torch.Generator().manual_seed(3))
    (total if term == "total" else losses[term].mean()).backward()
    g = lambda m: {n: (None if p.grad is None else float(p.grad.abs().max())) for n, p in m.named_parameters()}
    return {"wm": g(wm), "actor": g(actor), "critic": g(critic), "slow": g(slow.model)}, outs, slow


def test_t_grad_1_imagination_tensors_carry_no_gradient():
    _, outs, _ = _ac_grads("total")
    img = outs["imagination"]
    for v in list(img["feat"].values()) + list(img["action"].values()) + [img["tensor"], img["reward"]]:
        assert not v.requires_grad and v.grad_fn is None


@pytest.mark.parametrize("term", ["policy", "value"])
def test_t_grad_1_policy_and_value_losses_give_exactly_zero_world_model_gradient(term):
    g, _, _ = _ac_grads(term)
    assert all(v in (None, 0.0) for v in g["wm"].values()), [n for n, v in g["wm"].items() if v not in (None, 0.0)]
    assert set(n.split(".")[0] + "." for n in g["wm"]) == set(WM_PARTS)
    own, other = ("actor", "critic") if term == "policy" else ("critic", "actor")
    assert all(v is not None and v > 0 for v in g[own].values()), [n for n, v in g[own].items() if not v]
    assert all(v in (None, 0.0) for v in g[other].values())
    assert all(v is None for v in g["slow"].values())


def test_t_grad_1_replay_value_loss_reaches_the_encoder_and_trains_only_the_critic():
    g, _, slow = _ac_grads("repval")
    enc = [n for n in g["wm"] if n.startswith("encoder.")]
    assert enc and all(g["wm"][n] is not None and g["wm"][n] > 0 for n in enc), [n for n in enc if not g["wm"][n]]
    assert g["wm"]["rssm.obs0.kernel"] > 0 and g["wm"]["rssm.dyngru.kernel"] > 0
    for part in ("decoder.", "reward_head.", "partner_head."):
        assert all(v in (None, 0.0) for n, v in g["wm"].items() if n.startswith(part)), part
    assert all(v is not None and v > 0 for v in g["critic"].values())
    assert all(v in (None, 0.0) for v in g["actor"].values())
    assert all(v is None for v in g["slow"].values()) and not any(p.requires_grad for p in slow.parameters())


def test_ac_losses_at_12m_size_are_finite():
    wm, actor, critic, slow = make_models(0, rssm_kw=L.SIZE12M)
    gen = torch.Generator().manual_seed(3)
    B, T = 2, 3
    obs = rand_obs(gen, B, T)
    act = {k: torch.randint(0, 6, (B, T), generator=gen) for k in ("ego", "partner")}
    first = torch.zeros(B, T, dtype=torch.bool)
    first[:, 0] = True
    last = torch.zeros(B, T, dtype=torch.bool)
    wtotal, _, wout = L.wm_loss(wm, wm.rssm.initial(B), obs, act, first, torch.randn(B, T, generator=gen),
                                act["partner"], torch.ones(B, T, dtype=torch.bool), generator=gen)
    total, losses, outs = L.ac_losses(wm, actor, critic, slow, make_retnorm(), make_valnorm(), make_advnorm(),
                                      wout["feat"], wout["entries"], torch.randn(B, T, generator=gen), last, last,
                                      generator=gen)
    assert torch.isfinite(total) and outs["imagination"]["tensor"].shape == (B * T, I.IMAG_HORIZON + 1, wm.feat_dim)
    (wtotal + total).backward()
    for m in (wm, actor, critic):
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
