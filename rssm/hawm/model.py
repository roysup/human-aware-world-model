"""HAWMWorldModel and SliceInput (HAWM).

HAWMWorldModel has the attribute interface of rssm.dv3.losses.WorldModel (spec, encoder, rssm, decoder, reward_head,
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

from rssm.dv3.heads import PartnerHead, RewardHead
from rssm.dv3.obs import Decoder, Encoder, ObsLikelihood, ObsSpec

from .rssm import FACTORS, FactorisedRSSM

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
