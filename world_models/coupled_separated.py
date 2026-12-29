"""HAWM-Coupled-Separated (--model hawmmodsep; a supplementary variant) and the base of HAWM-Separated
(world_models/separated.py). Context mask K_min (below).

HAWM-Coupled (world_models/split_recurrent.py, cross-conditioned modules, UNCHANGED) with the observation split between the
modules:
  entry partition of the 26 x H x W observation (lossless):
    M_team(c, x, y) = 1[c in {1, 6, 7, 8, 9}] + 1[c in {16..24}] * 1[(x, y) = p_t]      p_t = the partner's cell (ch 1)
    M_env = 1 - M_team
    K(c, x, y)      = 1[c in {0, 2, 3, 4, 5, 10..15}]   (context for the teammate encoder; input only, never a target)
  encoders (the existing Encoder class, separate weights):
    e_env  = Enc_env (N(o) * M_env)            e_team = Enc_team(N(o) * max(M_team, K))
    tokens = [e_env, e_team] (768); the env posterior reads e_env, the team posterior reads e_team.
  decoders (the existing Decoder class):
    Dec_env  on [h_env, z_env]   (as HAWM-Coupled)      Dec_team on [h_team, z_team]   (added)
  reconstruction loss (training):  sum_entries M_env * l(Dec_env, o) + M_team * l(Dec_team, o)   (rec_nll; the true
    partner cell p_t from the observation). With identical logits from both decoders this equals HAWM-Coupled's rec exactly.
Everything else is HAWM-Coupled's: the modules, cross-conditioning through the t-1 states, the joint action into both modules,
priors, per-factor KL floors, the ToM head on z_team, reward / actor / critic on the full feat, one optimizer.

wm.decoder (diagnostic tools only) returns MERGED logits: Dec_env's, with Dec_team's on M_team(p_hat), p_hat = the argmax
over cells of Dec_team's channel-1 logit. A tool's reconstruction NLL therefore differs from the training rec whenever
p_hat != p_t.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from world_models.core.observation import Decoder, Encoder, ObsSpec

from .split_recurrent import GatherInput, HAWMModWorldModel, ModularRSSM

HAWMMODSEP_VARIANT = "hawm-modsep-2026-12-11.1"
TEAM_CHANNELS = (1, 6, 7, 8, 9)
HELD_CHANNELS = tuple(range(16, 25))          # object channels: teammate entries only at the partner's cell
CONTEXT_CHANNELS = (0, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15)
PARTNER_LOC_CHANNEL = 1


def team_mask(partner_loc: torch.Tensor, channels: int = 26) -> torch.Tensor:
    """partner_loc (..., H, W) one-hot (0 / 1) -> M_team (..., C, H, W) in {0, 1} (float, partner_loc's dtype)."""
    lead, (H, W) = partner_loc.shape[:-2], partner_loc.shape[-2:]
    m = torch.zeros(*lead, channels, H, W, dtype=partner_loc.dtype, device=partner_loc.device)
    m[..., list(TEAM_CHANNELS), :, :] = 1
    m[..., list(HELD_CHANNELS), :, :] = partner_loc.unsqueeze(-3).expand(*lead, len(HELD_CHANNELS), H, W)
    return m


def context_mask(like: torch.Tensor) -> torch.Tensor:
    """K (C, H, W) broadcastable: 1 on the context channels."""
    C, H, W = like.shape[-3:]
    k = torch.zeros(C, H, W, dtype=like.dtype, device=like.device)
    k[list(CONTEXT_CHANNELS)] = 1
    return k


class SepEncoder(nn.Module):
    """Normalized observation (..., C, H, W) -> [e_env, e_team] (..., 768). The masks use channel 1 (binary; identical
    raw and normalized)."""

    def __init__(self, spec: ObsSpec):
        super().__init__()
        self.env = Encoder(spec)
        self.team = Encoder(spec)
        self.out_dim = self.env.out_dim + self.team.out_dim
        self.each = self.env.out_dim

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        mt = team_mask(obs_norm[..., PARTNER_LOC_CHANNEL, :, :], obs_norm.shape[-3])
        x_env = obs_norm * (1 - mt)
        x_team = obs_norm * torch.maximum(mt, context_mask(obs_norm))
        return torch.cat([self.env(x_env), self.team(x_team)], -1)


class ModSepRSSM(ModularRSSM):
    """HAWM-Coupled's RSSM; the posterior of each module reads its own token half (env: [:each], team: [each:])."""

    def __init__(self, token_each: int, **kw):
        super().__init__(token_each, **kw)                      # each module's posterior input: d_m + token_each
        self.token_each = int(token_each)
        self.token_dim = 2 * self.token_each
        self.config.update(token_dim=self.token_dim, hawm_variant=HAWMMODSEP_VARIANT,
                           separation=dict(token_each=self.token_each, env_token="[:each]", team_token="[each:]",
                                       context="K_min"))

    def posterior(self, deter: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.reshape(*deter.shape[:-1], -1)
        lead = deter.shape[:-1]
        te, tt = tokens[..., :self.token_each], tokens[..., self.token_each:]
        he, ht = self.split_deter(deter)
        env = self.env.obslogit(self._head(self.env, "obs", self.obslayers, torch.cat([he, te], -1))).reshape(
            *lead, self.env_stoch, self.classes)
        team = self.team.obslogit(self._head(self.team, "obs", self.obslayers, torch.cat([ht, tt], -1))).reshape(
            *lead, self.team_stoch, self.classes)
        return torch.cat([env, team], -2)


class MergedDecoder(nn.Module):
    """feat -> merged logits (..., 58, H, W): Dec_env's, with Dec_team's on M_team(p_hat) (diagnostic tools only)."""

    def __init__(self, dec_env: nn.Module, dec_team: nn.Module, spec: ObsSpec):
        super().__init__()
        self.dec_env, self.dec_team, self.spec = dec_env, dec_team, spec
        nb = len(spec.binary)
        idx = torch.zeros(spec.n_logits, dtype=torch.long)       # logit channel -> observation channel
        for i, c in enumerate(spec.binary):
            idx[i] = c
        for c, (a, b) in spec.offsets.items():
            idx[a:b] = c
        self.register_buffer("logit_to_obs", idx, persistent=False)
        self.nb = nb

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        le, lt = self.dec_env(feat), self.dec_team(feat)
        ch1 = lt[..., list(self.spec.binary).index(PARTNER_LOC_CHANNEL), :, :]
        H, W = ch1.shape[-2:]
        p = torch.nn.functional.one_hot(ch1.reshape(*ch1.shape[:-2], -1).argmax(-1), H * W).reshape(ch1.shape).to(le.dtype)
        mt = team_mask(p, self.spec.channels).index_select(-3, self.logit_to_obs)
        return le * (1 - mt) + lt * mt


class HAWMModSepWorldModel(HAWMModWorldModel):
    """WorldModel interface of HAWM-Coupled plus rec_nll (training reconstruction with the true partner cell)."""

    def __init__(self, spec: ObsSpec = None, rssm_kw: Optional[Dict] = None, act_space: Optional[Dict] = None,
                 partner_actions: int = 6, env_stoch: int = 32, team_stoch: int = 8, team_blocks: Optional[int] = None):
        super().__init__(spec, rssm_kw, act_space, partner_actions, env_stoch, team_stoch, model="hawmmod",
                         team_blocks=team_blocks)
        kw = dict(rssm_kw or {})
        kw.pop("stoch", None)
        self.encoder = SepEncoder(self.spec)
        self.rssm = ModSepRSSM(self.encoder.each, act_space=act_space, env_stoch=env_stoch, team_stoch=team_stoch,
                               cross=True, team_blocks=team_blocks, **kw)
        r = self.rssm
        dec_env = self.decoder                                                      # HAWM-Coupled's: Decoder on [h_env, z_env]
        team_idx = torch.cat([torch.arange(r.deter_env, r.deter),
                              torch.arange(r.deter + r.env_stoch * r.classes, self.feat_dim)])
        self.decoder_team = GatherInput(Decoder(int(team_idx.numel()), self.spec), team_idx)
        self.decoder_env = dec_env
        self.decoder = MergedDecoder(self.decoder_env, self.decoder_team, self.spec)
        self.separation = "K_min"

    def rec_nll(self, x: torch.Tensor, obs_raw: torch.Tensor) -> torch.Tensor:
        """Training reconstruction NLL per sample: M_env entries from Dec_env, M_team entries from Dec_team."""
        s, lik = self.spec, self.likelihood
        mt = team_mask(obs_raw[..., PARTNER_LOC_CHANNEL, :, :].float(), s.channels)
        pe, pt = lik.nll_parts(self.decoder_env(x), obs_raw), lik.nll_parts(self.decoder_team(x), obs_raw)
        mb = mt[..., list(s.binary), :, :]
        total = (pe["binary"] * (1 - mb) + pt["binary"] * mb).sum((-3, -2, -1))
        for c in s.count:
            m = mt[..., c, :, :]
            total = total + (pe[f"count{c}"] * (1 - m) + pt[f"count{c}"] * m).sum((-2, -1))
        return total
