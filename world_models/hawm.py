"""HAWM: the human-aware world model (--model hawm), built on the DreamerV3 world model in world_models/core.

This module contains the factorized RSSM (FactorisedRSSM) and the world model around it (HAWMWorldModel, SliceInput).

FactorisedRSSM
--------------
FactorisedRSSM: world_models.core.RSSMv3 with a factorized stochastic latent z_t = [z_env_t, z_team_t] (HAWM).

One shared deterministic state h_t (RSSMv3's block GRU, unchanged). The stochastic latent is stored as ONE tensor of
env_stoch + team_stoch categorical variables (classes each): variables [0, env_stoch) are z_env, the rest z_team. Hence
the core reads [z_env, z_team] flattened (dynin1: (env_stoch + team_stoch) * classes -> hidden), feat2tensor gives
[h, z_env, z_team], and the replay cache, carry_from_entry, initial and imagine are RSSMv3's unchanged.

Differences from RSSMv3 (only these):
  posterior   two networks on the same input [h_t, e_t]: env (obs0 / obs0norm / obslogit, exactly RSSMv3's form with
              env_stoch variables) and team (teamobs0 / teamobs0norm / teamobslogit, the same form with team_stoch);
              the logits are concatenated along the variable axis.
  prior       two networks on h_t: env (prior0..prior{L-1} / priorlogit, RSSMv3's form) and team (teamprior0.. /
              teampriorlogit, the same form).
  loss        dyn = max(fn, KL_env(sg q || p)) + max(fn, KL_team(sg q || p)), rep likewise with the stop-gradient on the
              prior: each factor has its own free nats (fn = 1). With wm_loss's scales (dyn 1, rep 0.1) this is the
              env KL plus alpha * team KL with alpha_dyn = 1, alpha_rep = 0.1. Per-factor KLs are reported as
              metrics.
Sampling (straight-through one-hot with unimix) acts per variable, so the two factors are sampled independently given
their logits, as specified.

Internal ablation (kl_floor="joint", --model hawmjkl; not reported): ONE free-nats floor on the summed KL,
dyn = max(fn, KL_env(sg q || p) + KL_team(sg q || p)), rep likewise -- RSSMv3's KL rule over all
env_stoch + team_stoch variables. Everything else (factors, networks, heads, scales, metrics) is HAWM's. The default
kl_floor="factor" is HAWM exactly (same operations in the same order; kl_floor is then absent from the config record).

HAWMWorldModel and SliceInput
-----------------------------
HAWMWorldModel has the attribute interface of world_models.core.losses.WorldModel (spec, encoder, rssm, decoder, reward_head,
partner_head, likelihood, feat_dim, encode), so wm_loss, imagine, ac_losses, the trainer, the policy-time state and the
evaluation adapters use it unchanged. Every head receives the full feature feat = [h, z_env, z_team] (2688) and reads
its own part:
  decoder       C7  [h, z_env]      (2560: the DV3 decoder of the WM, same input width)
  reward_head   C8  [h, z_env, z_team]
  partner_head  C9  z_team          (the ToM head: 2 x 256 MLP, 6-way, the WM partner head's form; it replaces the WM
                                     partner head, so wm_loss's partner CE is the ToM CE and imagination samples the
                                     teammate action from it)
feat2tensor orders the flattened stochastic latent variable by variable, so z_env occupies feat[deter : deter + 512]
and z_team feat[deter + 512 :].

Internal ablations (not reported): tom_input="full" (--model hawmfull) gives the ToM head the full feature
[h, z_env, z_team] (a PartnerHead on feat_dim, as the WM's); kl_floor="joint" (--model hawmjkl) is FactorisedRSSM's
single KL floor. The defaults (tom_input="team", kl_floor="factor") build HAWM exactly: the same modules in the same
order.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from world_models.core import networks as nets
from world_models.core.rssm import RSSMv3
from world_models.core.heads import PartnerHead, RewardHead
from world_models.core.observation import Decoder, Encoder, ObsLikelihood, ObsSpec

HAWM_VARIANT = "hawm-factorised-2026-11-19.1"
FACTORS = dict(env_stoch=32, team_stoch=8)
KL_FLOORS = ("factor", "joint")           # "factor": HAWM (one floor per factor); "joint": internal ablation


class FactorisedRSSM(RSSMv3):
    def __init__(self, token_dim: int, act_space: Optional[Dict[str, int]] = None, env_stoch: int = 32,
                 team_stoch: int = 8, kl_floor: str = "factor", **kw):
        if "stoch" in kw:
            raise ValueError("FactorisedRSSM takes env_stoch and team_stoch, not stoch")
        if kl_floor not in KL_FLOORS:
            raise ValueError(f"kl_floor {kl_floor!r} not in {KL_FLOORS}")
        super().__init__(token_dim, act_space, stoch=env_stoch + team_stoch, **kw)
        self.env_stoch, self.team_stoch = int(env_stoch), int(team_stoch)
        c, hid, outscale = self.classes, self.hidden, kw.get("outscale", 1.0)
        norm = kw.get("norm", "rms")
        # env posterior / prior logits: RSSMv3's layers re-made for env_stoch variables (the hidden layers are RSSMv3's)
        self.obslogit = nets.Linear(hid if self.obslayers else self.deter + token_dim, self.env_stoch * c,
                                    outscale=outscale)
        self.priorlogit = nets.Linear(hid if self.imglayers else self.deter, self.env_stoch * c, outscale=outscale)
        # team posterior on [h, e] and team prior on h: the same forms as the env networks
        obs_in = token_dim if self.absolute else self.deter + token_dim
        for i in range(self.obslayers):
            self.add_module(f"teamobs{i}", nets.Linear(obs_in if i == 0 else hid, hid))
            self.add_module(f"teamobs{i}norm", nets.norm(norm, hid))
        self.teamobslogit = nets.Linear(hid if self.obslayers else obs_in, self.team_stoch * c, outscale=outscale)
        for i in range(self.imglayers):
            self.add_module(f"teamprior{i}", nets.Linear(self.deter if i == 0 else hid, hid))
            self.add_module(f"teamprior{i}norm", nets.norm(norm, hid))
        self.teampriorlogit = nets.Linear(hid if self.imglayers else self.deter, self.team_stoch * c,
                                          outscale=outscale)
        self.config.update(env_stoch=self.env_stoch, team_stoch=self.team_stoch, hawm_variant=HAWM_VARIANT)
        self.kl_floor = kl_floor
        if kl_floor != "factor":                 # the default (HAWM) records no kl_floor
            self.config.update(kl_floor=kl_floor)

    # ---- factor slices --------------------------------------------------------------------------------------------
    def split(self, x: torch.Tensor):
        """(..., env_stoch + team_stoch, classes) -> (env part, team part)."""
        return x[..., :self.env_stoch, :], x[..., self.env_stoch:, :]

    @property
    def env_feat_dim(self) -> int:
        return self.deter + self.env_stoch * self.classes

    # ---- posterior and prior --------------------------------------------------------------------------------------
    def _mlp(self, prefix: str, layers: int, x: torch.Tensor) -> torch.Tensor:
        for i in range(layers):
            x = self._act(getattr(self, f"{prefix}{i}norm")(getattr(self, f"{prefix}{i}")(x)))
        return x

    def prior(self, deter: torch.Tensor) -> torch.Tensor:
        lead = deter.shape[:-1]
        env = self.priorlogit(self._mlp("prior", self.imglayers, deter)).reshape(*lead, self.env_stoch, self.classes)
        team = self.teampriorlogit(self._mlp("teamprior", self.imglayers, deter)).reshape(
            *lead, self.team_stoch, self.classes)
        return torch.cat([env, team], -2)

    def posterior(self, deter: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.reshape(*deter.shape[:-1], -1)
        x = tokens if self.absolute else torch.cat([deter, tokens], -1)
        lead = deter.shape[:-1]
        env = self.obslogit(self._mlp("obs", self.obslayers, x)).reshape(*lead, self.env_stoch, self.classes)
        team = self.teamobslogit(self._mlp("teamobs", self.obslayers, x)).reshape(*lead, self.team_stoch, self.classes)
        return torch.cat([env, team], -2)

    # ---- loss -----------------------------------------------------------------------------------------------------
    def loss(self, carry, tokens, action, reset, index=None, generator=None):
        carry, entries, feat = self.observe(carry, tokens, action, reset, index, generator)
        prior = self.prior(feat["deter"])
        post = feat["logit"]
        pe, pt = self.split(post)
        qe, qt = self.split(prior)
        kl = {}
        for name, p_, q_ in (("env", pe, qe), ("team", pt, qt)):
            kl[f"dyn_{name}"] = self.dist(p_.detach()).kl(self.dist(q_))
            kl[f"rep_{name}"] = self.dist(p_).kl(self.dist(q_.detach()))
        clip = (lambda x: torch.clamp(x, min=self.free_nats)) if self.free_nats else (lambda x: x)
        if self.kl_floor == "factor":            # HAWM: one floor per factor
            dyn = clip(kl["dyn_env"]) + clip(kl["dyn_team"])
            rep = clip(kl["rep_env"]) + clip(kl["rep_team"])
        else:                                    # ablation: one floor on the summed KL (RSSMv3's rule)
            dyn = clip(kl["dyn_env"] + kl["dyn_team"])
            rep = clip(kl["rep_env"] + kl["rep_team"])
        metrics = {"dyn_ent": self.dist(prior).entropy().mean(), "rep_ent": self.dist(post).entropy().mean(),
                   "kl_env": kl["dyn_env"].detach().mean(), "kl_team": kl["dyn_team"].detach().mean(),
                   "ent_post_env": self.dist(pe).entropy().mean().detach(),
                   "ent_post_team": self.dist(pt).entropy().mean().detach(),
                   "ent_prior_team": self.dist(qt).entropy().mean().detach()}
        return carry, entries, {"dyn": dyn, "rep": rep}, feat, metrics, prior


TOM_INPUTS = ("team", "full")             # "team": HAWM (ToM on z_team); "full": internal ablation ([h, z_env, z_team])


class SliceInput(nn.Module):
    """A module applied to x[..., start:stop] (a head that reads one part of the feature)."""

    def __init__(self, module: nn.Module, start: int, stop: Optional[int] = None):
        super().__init__()
        self.module, self.start, self.stop = module, int(start), None if stop is None else int(stop)

    def forward(self, x: torch.Tensor):
        return self.module(x[..., self.start:self.stop])

    def extra_repr(self) -> str:
        return f"slice=[{self.start}:{self.stop}]"


class HAWMWorldModel(nn.Module):
    def __init__(self, spec: ObsSpec = None, rssm_kw: Optional[Dict] = None, act_space: Optional[Dict] = None,
                 partner_actions: int = 6, env_stoch: int = FACTORS["env_stoch"],
                 team_stoch: int = FACTORS["team_stoch"], kl_floor: str = "factor", tom_input: str = "team"):
        super().__init__()
        if tom_input not in TOM_INPUTS:
            raise ValueError(f"tom_input {tom_input!r} not in {TOM_INPUTS}")
        kw = dict(rssm_kw or {})
        kw.pop("stoch", None)
        if kl_floor != "factor":                 # passed only when not HAWM's default
            kw["kl_floor"] = kl_floor
        self.spec = spec or ObsSpec()
        self.encoder = Encoder(self.spec)
        self.rssm = FactorisedRSSM(self.encoder.out_dim, act_space, env_stoch=env_stoch, team_stoch=team_stoch, **kw)
        r = self.rssm
        self.env_feat_dim = r.env_feat_dim                                      # [h, z_env]
        self.feat_dim = r.deter + (r.env_stoch + r.team_stoch) * r.classes      # [h, z_env, z_team]
        self.team_dim = r.team_stoch * r.classes
        self.decoder = SliceInput(Decoder(self.env_feat_dim, self.spec), 0, self.env_feat_dim)
        self.reward_head = RewardHead(self.feat_dim)
        if tom_input == "team":                  # HAWM
            self.partner_head = SliceInput(PartnerHead(self.team_dim, partner_actions), self.env_feat_dim, self.feat_dim)
        else:                                    # ablation: the ToM head reads [h, z_env, z_team]
            self.partner_head = PartnerHead(self.feat_dim, partner_actions)
        self.tom_input = tom_input
        self.likelihood = ObsLikelihood(self.spec)

    def encode(self, obs_raw: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.spec.normalize(obs_raw))
