"""WM (code identifier wmdv3): the conventional DreamerV3 world model (ego-action-only dynamics, no teammate model).

DreamerV3 used as one agent in a two-player environment conditions its dynamics on its OWN action and treats the
teammate as part of the environment: h_{t+1} = f(h_t, z_t, a_ego_t). The teammate's moves are environment
stochasticity, absorbed by the latent z (the posterior infers them from the observation; the prior predicts them).
There is no teammate-action head and no teammate cross-entropy, and imagination samples the ego action only (from the
actor). Training and imagination therefore use the same transition (coherent), unlike a joint-action model whose
teammate predictor has been removed.

Everything else is that of rssm.dv3.losses.WorldModel: encoder, RSSMv3 core / posterior / prior (deter 2048,
z 32 x 16), KL, decoder, reward head, actor-critic, replay, ratio, partner mixture.

  EgoRSSM        RSSMv3 with act_space {"ego": 6} (dynin2: 6 -> hidden). embed_action reads the ego action only, so
                 the callers that pass the recorded joint action {ego, partner} (the trainer's prevact, the policy-time
                 state, the evaluation probes) are unchanged: the partner action is ignored, never embedded.
  EgoWorldModel  the WorldModel interface (spec, encoder, rssm, decoder, reward_head, partner_head, likelihood,
                 feat_dim, encode) with partner_head = None; rssm.dv3.losses.wm_loss then has no partner term and
                 rssm.dv3.imagine.make_policy samples {ego} only.
Note for interpretation: this WM differs from the joint-action world model with a teammate head (--model wm) in BOTH
the teammate supervision and the joint-action conditioning of the dynamics / imagination; comparing the two is a
conventional-world-model baseline comparison, not an isolated auxiliary-head ablation.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .heads import RewardHead
from .obs import Decoder, Encoder, ObsLikelihood, ObsSpec
from .rssm import RSSMv3, SIZE12M

EGO_ACT_SPACE = {"ego": 6}
WMDV3_VARIANT = "wmdv3-ego-dynamics-2026-11-25.1"


class EgoRSSM(RSSMv3):
    def __init__(self, token_dim: int, act_space: Optional[Dict[str, int]] = None, **kw):
        act_space = dict(act_space or EGO_ACT_SPACE)
        if set(act_space) != {"ego"}:
            raise ValueError(f"EgoRSSM conditions on the ego action only; got act_space {act_space}")
        super().__init__(token_dim, act_space, **kw)
        self.config.update(wmdv3_variant=WMDV3_VARIANT)

    def embed_action(self, action: Dict[str, torch.Tensor]) -> torch.Tensor:
        """The ego action's one-hot (-1 -> zeros); any other key (the recorded partner action) is ignored."""
        if "ego" not in action:
            raise KeyError(f"action keys {sorted(action)} lack 'ego'")
        return super().embed_action({"ego": action["ego"]})


class EgoWorldModel(nn.Module):
    def __init__(self, spec: ObsSpec = None, rssm_kw: Optional[Dict] = None, act_space: Optional[Dict] = None,
                 partner_actions: int = 6):
        super().__init__()
        self.spec = spec or ObsSpec()
        self.encoder = Encoder(self.spec)
        self.rssm = EgoRSSM(self.encoder.out_dim, act_space or EGO_ACT_SPACE, **(rssm_kw or SIZE12M))
        self.feat_dim = self.rssm.deter + self.rssm.stoch * self.rssm.classes
        self.decoder = Decoder(self.feat_dim, self.spec)
        self.reward_head = RewardHead(self.feat_dim)
        self.partner_head = None                 # no teammate model (WM)
        self.likelihood = ObsLikelihood(self.spec)

    def encode(self, obs_raw: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.spec.normalize(obs_raw))
