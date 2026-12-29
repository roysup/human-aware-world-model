"""Shared implementation of HAWM-Coupled (world_models/coupled.py, --model hawmmod) and HAWM-Decoupled
(world_models/decoupled.py, --model hawmind): ModularRSSM and HAWMModWorldModel.

Two recurrent modules instead of HAWM's shared state:
  env   h_env  (env_blocks  x 256)  z_env  (env_stoch  x classes)
  team  h_team (team_blocks x 256)  z_team (team_stoch x classes)
With the dv3-12m-coop preset (8 blocks of 256, z 32 + 8): h_env 1536 (6 blocks), h_team 512 (2 blocks).

Transition of module m (o = the other module), every input from the PREVIOUS step (no same-step circularity):
  x0 = emb0_m([h_m, h_o])   x1 = emb1_m([z_m, z_o])   x2 = emb2_m([a_AI, a_team])
  h_m' = block GRU_m([h_m block, x0, x1, x2])     (RSSMv3's core restricted to module m's blocks; DV3 update rule)
Prior p_m(z_m | h_m'); posterior q_m(z_m | h_m', e) (RSSMv3's forms on the module's own state).

cross=True  -> HAWM-Coupled: the other module's h and z enter emb0 / emb1.
cross=False -> HAWM-Decoupled: the SAME tensors, with the other module's h and z zeroed at the input of emb0 / emb1
               ("masked cross-conditioning"): identical shapes and initialization, and the masked weight rows receive exactly
               zero gradient. Joint-action conditioning is kept in both. NOT statistically independent (shared encoder
               and token, joint actions, shared losses, the policy): "no direct latent cross-conditioning".

State layout (so that replay, carries, feat2tensor, the actor / critic / reward head and the ToM slice are HAWM's):
  deter = [h_env, h_team] (one vector, 2048)   stoch = [z_env, z_team] (40 variables)   feat = [h_env, h_team, z_env, z_team]
Decoder on [h_env, z_env] (GatherInput of two slices); ToM head on z_team (feat[deter + env_stoch*classes :]);
reward / actor / critic on the full feat. KL: per factor with its own free nats, exactly HAWM's rule (inherited).
Every other method (embed_action, observe_step, observe, imagine_step, imagine, initial, carry_from_entry, feat2tensor,
dist, split, loss) is RSSMv3's / FactorisedRSSM's, unchanged.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from world_models.core import networks as nets
from world_models.core.heads import PartnerHead, RewardHead
from world_models.core.observation import Decoder, Encoder, ObsLikelihood, ObsSpec
from world_models.core.rssm import DEFAULT_ACT_SPACE

from .hawm import FACTORS, FactorisedRSSM, SliceInput

HAWMMOD_VARIANT = "hawm-modular-2026-12-08.1"
CROSS_MODES = {"hawmmod": True, "hawmind": False}


def default_team_blocks(blocks: int) -> int:
    """Blocks of the teammate module: a quarter of the preset's blocks (dv3-12m-coop: 2 of 8 -> 512 of 2048 units),
    at least 1 -- the deterministic split mirrors the stochastic split 32 : 8."""
    return max(1, blocks // 4)


class _Module(nn.Module):
    """One recurrent module: RSSMv3's core / prior / posterior restricted to its own deterministic state."""

    def __init__(self, d_self: int, d_other: int, z_self: int, z_other: int, act_dim: int, token_dim: int,
                 hidden: int, block: int, imglayers: int, obslayers: int, dynlayers: int, norm: str, outscale: float):
        super().__init__()
        if d_self % block:
            raise ValueError("module deter must be a multiple of the block size")
        self.g = d_self // block
        self.dynin0, self.dynin0norm = nets.Linear(d_self + d_other, hidden), nets.norm(norm, hidden)
        self.dynin1, self.dynin1norm = nets.Linear(z_self + z_other, hidden), nets.norm(norm, hidden)
        self.dynin2, self.dynin2norm = nets.Linear(act_dim, hidden), nets.norm(norm, hidden)
        width = d_self + self.g * 3 * hidden
        for i in range(dynlayers):
            self.add_module(f"dynhid{i}", nets.BlockLinear(width if i == 0 else d_self, d_self, self.g))
            self.add_module(f"dynhid{i}norm", nets.norm(norm, d_self))
        self.dyngru = nets.BlockLinear(d_self if dynlayers else width, 3 * d_self, self.g)
        for i in range(obslayers):
            self.add_module(f"obs{i}", nets.Linear(d_self + token_dim if i == 0 else hidden, hidden))
            self.add_module(f"obs{i}norm", nets.norm(norm, hidden))
        self.obslogit = nets.Linear(hidden if obslayers else d_self + token_dim, z_self, outscale=outscale)
        for i in range(imglayers):
            self.add_module(f"prior{i}", nets.Linear(d_self if i == 0 else hidden, hidden))
            self.add_module(f"prior{i}norm", nets.norm(norm, hidden))
        self.priorlogit = nets.Linear(hidden if imglayers else d_self, z_self, outscale=outscale)


class ModularRSSM(FactorisedRSSM):
    """HAWM-Coupled (cross=True) / HAWM-Decoupled (cross=False). Interface and state layout of FactorisedRSSM
    (see module doc)."""

    def __init__(self, token_dim: int, act_space: Optional[Dict[str, int]] = None, env_stoch: int = 32,
                 team_stoch: int = 8, cross: bool = True, team_blocks: Optional[int] = None, deter: int = 2048,
                 hidden: int = 256, classes: int = 16, act: str = "silu", norm: str = "rms", unimix: float = 0.01,
                 outscale: float = 1.0, imglayers: int = 2, obslayers: int = 1, dynlayers: int = 1,
                 absolute: bool = False, blocks: int = 8, free_nats: float = 1.0, stoch: Optional[int] = None):
        nn.Module.__init__(self)                 # NOT RSSMv3.__init__: no shared core / prior / posterior is built
        if stoch is not None:
            raise ValueError("ModularRSSM takes env_stoch and team_stoch, not stoch")
        if absolute:
            raise ValueError("ModularRSSM requires absolute=False (posteriors read [h_m, e])")
        if deter % blocks:
            raise ValueError("deter must be divisible by blocks")
        self.act_space = dict(sorted((act_space or DEFAULT_ACT_SPACE).items()))
        self.act_dim = sum(self.act_space.values())
        self.env_stoch, self.team_stoch = int(env_stoch), int(team_stoch)
        self.token_dim, self.deter, self.hidden, self.classes = token_dim, deter, hidden, classes
        self.stoch = self.env_stoch + self.team_stoch
        self.unimix, self.blocks, self.free_nats = unimix, blocks, free_nats
        self.imglayers, self.obslayers, self.dynlayers, self.absolute = imglayers, obslayers, dynlayers, absolute
        self._act = nets.act(act)
        self.kl_floor = "factor"                 # HAWM's per-factor floors (FactorisedRSSM.loss)
        self.cross = bool(cross)
        block = deter // blocks
        tb = default_team_blocks(blocks) if team_blocks is None else int(team_blocks)
        if not 0 < tb < blocks:
            raise ValueError("team_blocks must be in (0, blocks)")
        self.team_blocks, self.env_blocks = tb, blocks - tb
        self.deter_team, self.deter_env = tb * block, (blocks - tb) * block
        ze, zt = self.env_stoch * classes, self.team_stoch * classes
        common = dict(act_dim=self.act_dim, token_dim=token_dim, hidden=hidden, block=block, imglayers=imglayers,
                      obslayers=obslayers, dynlayers=dynlayers, norm=norm, outscale=outscale)
        self.env = _Module(self.deter_env, self.deter_team, ze, zt, **common)
        self.team = _Module(self.deter_team, self.deter_env, zt, ze, **common)
        self.config = dict(token_dim=token_dim, act_space=self.act_space, deter=deter, hidden=hidden,
                           stoch=self.stoch, classes=classes, act=act, norm=norm, unimix=unimix, outscale=outscale,
                           imglayers=imglayers, obslayers=obslayers, dynlayers=dynlayers, absolute=absolute,
                           blocks=blocks, free_nats=free_nats, arch_family="dv3", arch_version="2026-11-05.1",
                           env_stoch=self.env_stoch, team_stoch=self.team_stoch, hawm_variant=HAWMMOD_VARIANT,
                           modular=dict(cross=self.cross, deter_env=self.deter_env, deter_team=self.deter_team,
                                        env_blocks=self.env_blocks, team_blocks=self.team_blocks,
                                        cross_inputs="masked at the input of emb0 / emb1" if not self.cross else "on"))

    # ---- slices of the joint state ----------------------------------------------------------------------------------
    def split_deter(self, deter: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return deter[..., :self.deter_env], deter[..., self.deter_env:]

    @property
    def env_feat_dim(self) -> int:               # [h_env, z_env]
        return self.deter_env + self.env_stoch * self.classes

    def env_feat_index(self) -> torch.Tensor:
        """Indices of [h_env, z_env] in feat = [h_env, h_team, z_env, z_team]."""
        ze = self.env_stoch * self.classes
        return torch.cat([torch.arange(self.deter_env), torch.arange(self.deter, self.deter + ze)])

    # ---- core ---------------------------------------------------------------------------------------------------------
    def _module_core(self, m: _Module, h_self, h_other, z_self, z_other, action):
        if not self.cross:                       # HAWM-Decoupled: no direct latent cross-conditioning (masked inputs)
            h_other, z_other = torch.zeros_like(h_other), torch.zeros_like(z_other)
        g = m.g
        x0 = self._act(m.dynin0norm(m.dynin0(torch.cat([h_self, h_other], -1))))
        x1 = self._act(m.dynin1norm(m.dynin1(torch.cat([z_self, z_other], -1))))
        x2 = self._act(m.dynin2norm(m.dynin2(action)))
        x = torch.cat([x0, x1, x2], -1)[..., None, :].expand(*x0.shape[:-1], g, x0.shape[-1] * 3)
        x = torch.cat([h_self.reshape(*h_self.shape[:-1], g, -1), x], -1).reshape(*h_self.shape[:-1], -1)
        for i in range(self.dynlayers):
            x = self._act(getattr(m, f"dynhid{i}norm")(getattr(m, f"dynhid{i}")(x)))
        x = m.dyngru(x)
        gates = x.reshape(*x.shape[:-1], g, -1).chunk(3, -1)
        reset, cand, update = [y.reshape(*x.shape[:-1], -1) for y in gates]
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)
        return update * cand + (1 - update) * h_self

    def core(self, deter: torch.Tensor, stoch: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Both modules from the previous step's [h_env, h_team], [z_env, z_team] and the joint action."""
        stoch = stoch.reshape(stoch.shape[0], self.stoch, self.classes)
        ze, zt = (s.reshape(s.shape[0], -1) for s in self.split(stoch))
        action = action / torch.clamp(action.abs(), min=1.0).detach()
        he, ht = self.split_deter(deter)
        he_n = self._module_core(self.env, he, ht, ze, zt, action)
        ht_n = self._module_core(self.team, ht, he, zt, ze, action)
        return torch.cat([he_n, ht_n], -1)

    # ---- prior and posterior ----------------------------------------------------------------------------------------
    def _head(self, m: _Module, prefix: str, layers: int, x: torch.Tensor) -> torch.Tensor:
        for i in range(layers):
            x = self._act(getattr(m, f"{prefix}{i}norm")(getattr(m, f"{prefix}{i}")(x)))
        return x

    def prior(self, deter: torch.Tensor) -> torch.Tensor:
        lead = deter.shape[:-1]
        he, ht = self.split_deter(deter)
        env = self.env.priorlogit(self._head(self.env, "prior", self.imglayers, he)).reshape(
            *lead, self.env_stoch, self.classes)
        team = self.team.priorlogit(self._head(self.team, "prior", self.imglayers, ht)).reshape(
            *lead, self.team_stoch, self.classes)
        return torch.cat([env, team], -2)

    def posterior(self, deter: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.reshape(*deter.shape[:-1], -1)
        lead = deter.shape[:-1]
        he, ht = self.split_deter(deter)
        env = self.env.obslogit(self._head(self.env, "obs", self.obslayers, torch.cat([he, tokens], -1))).reshape(
            *lead, self.env_stoch, self.classes)
        team = self.team.obslogit(self._head(self.team, "obs", self.obslayers, torch.cat([ht, tokens], -1))).reshape(
            *lead, self.team_stoch, self.classes)
        return torch.cat([env, team], -2)

    # ---- bookkeeping ------------------------------------------------------------------------------------------------
    def masked_parameter_count(self) -> int:
        """Weights that receive exactly zero gradient in HAWM-Decoupled (the cross rows of emb0 / emb1); 0 for HAWM-Coupled."""
        if self.cross:
            return 0
        ze, zt = self.env_stoch * self.classes, self.team_stoch * self.classes
        return self.hidden * (self.deter_team + zt) + self.hidden * (self.deter_env + ze)


class GatherInput(nn.Module):
    """A module applied to x[..., index] (a head that reads several slices of the feature)."""

    def __init__(self, module: nn.Module, index: torch.Tensor):
        super().__init__()
        self.module = module
        self.register_buffer("index", index.long(), persistent=False)

    def forward(self, x: torch.Tensor):
        return self.module(x.index_select(-1, self.index))

    def extra_repr(self) -> str:
        return f"gather={int(self.index.numel())} features"


class HAWMModWorldModel(nn.Module):
    """WorldModel interface (spec, encoder, rssm, decoder, reward_head, partner_head, likelihood, feat_dim, encode)."""

    def __init__(self, spec: ObsSpec = None, rssm_kw: Optional[Dict] = None, act_space: Optional[Dict] = None,
                 partner_actions: int = 6, env_stoch: int = FACTORS["env_stoch"],
                 team_stoch: int = FACTORS["team_stoch"], model: str = "hawmmod", team_blocks: Optional[int] = None):
        super().__init__()
        if model not in CROSS_MODES:
            raise ValueError(f"model {model!r} not in {tuple(CROSS_MODES)}")
        kw = dict(rssm_kw or {})
        kw.pop("stoch", None)
        self.spec = spec or ObsSpec()
        self.encoder = Encoder(self.spec)
        self.rssm = ModularRSSM(self.encoder.out_dim, act_space, env_stoch=env_stoch, team_stoch=team_stoch,
                                cross=CROSS_MODES[model], team_blocks=team_blocks, **kw)
        r = self.rssm
        self.feat_dim = r.deter + (r.env_stoch + r.team_stoch) * r.classes      # [h_env, h_team, z_env, z_team]
        self.env_feat_dim = r.env_feat_dim                                      # [h_env, z_env]
        self.team_dim = r.team_stoch * r.classes
        self.decoder = GatherInput(Decoder(self.env_feat_dim, self.spec), r.env_feat_index())
        self.reward_head = RewardHead(self.feat_dim)
        self.partner_head = SliceInput(PartnerHead(self.team_dim, partner_actions), self.feat_dim - self.team_dim,
                                       self.feat_dim)
        self.tom_input = "team"
        self.likelihood = ObsLikelihood(self.spec)

    def encode(self, obs_raw: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.spec.normalize(obs_raw))
