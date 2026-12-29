"""RSSMv3: DreamerV3's recurrent state-space model in PyTorch.

Reference: dreamerv3/rssm.py (RSSM) and embodied/jax/nets.py (DictConcat, mask) of DreamerV3 at e3f0224. Each method
names the function it ports. Parameter names equal DV3's ninjax names (dynin0, dynin0norm, ..., dyngru, obs0, obslogit,
prior0, priorlogit), so golden parameters load one to one (nets.load_dv3_params).

Configuration (configs.yaml defaults with size12m): deter 2048 in 8 blocks of 256,
hidden 256, stoch 32 x classes 16, act silu, norm rms, unimix 0.01, outscale 1.0, imglayers 2, obslayers 1,
dynlayers 1, absolute False, free nats 1.0.

Adaptation for Overcooked: the action space has two discrete keys, the ego's and the partner's
action (6 each). As DV3's DictConcat, the action input is the concatenation of their one-hot codes in sorted key
order ("ego", "partner"), with -1 meaning "not available" (all zeros). Both enter the dynamics through dynin2.

Sampling: OneHot with unimix 0.01 and straight-through gradients. Every sampling call accepts `index` (class
indices) in place of a random draw: the golden tests use the JAX samples (teacher forcing); the trainer draws with a
torch.Generator.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import nets
from .dists import Agg, OneHotDist

ARCH_FAMILY = "dv3"
ARCH_VERSION = "2026-11-05.1"
DEFAULT_ACT_SPACE = {"ego": 6, "partner": 6}
SIZE12M = dict(deter=2048, hidden=256, stoch=32, classes=16, blocks=8)


def _mask(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """nets.mask: x where keep, else 0 (keep broadcast over trailing dims)."""
    k = keep.reshape(keep.shape + (1,) * (x.dim() - keep.dim()))
    return torch.where(k, x, torch.zeros_like(x))


class RSSMv3(nn.Module):
    def __init__(self, token_dim: int, act_space: Optional[Dict[str, int]] = None, deter: int = 2048,
                 hidden: int = 256, stoch: int = 32, classes: int = 16, act: str = "silu", norm: str = "rms",
                 unimix: float = 0.01, outscale: float = 1.0, imglayers: int = 2, obslayers: int = 1,
                 dynlayers: int = 1, absolute: bool = False, blocks: int = 8, free_nats: float = 1.0):
        super().__init__()
        if deter % blocks:
            raise ValueError("deter must be divisible by blocks")
        self.act_space = dict(sorted((act_space or DEFAULT_ACT_SPACE).items()))
        self.act_dim = sum(self.act_space.values())
        self.token_dim, self.deter, self.hidden, self.stoch, self.classes = token_dim, deter, hidden, stoch, classes
        self.unimix, self.blocks, self.free_nats = unimix, blocks, free_nats
        self.imglayers, self.obslayers, self.dynlayers, self.absolute = imglayers, obslayers, dynlayers, absolute
        self._act = nets.act(act)
        self.config = dict(token_dim=token_dim, act_space=self.act_space, deter=deter, hidden=hidden, stoch=stoch,
                           classes=classes, act=act, norm=norm, unimix=unimix, outscale=outscale,
                           imglayers=imglayers, obslayers=obslayers, dynlayers=dynlayers, absolute=absolute,
                           blocks=blocks, free_nats=free_nats, arch_family=ARCH_FAMILY, arch_version=ARCH_VERSION)
        g, z = blocks, stoch * classes
        # _core (rssm.py:135-159)
        self.dynin0, self.dynin0norm = nets.Linear(deter, hidden), nets.norm(norm, hidden)
        self.dynin1, self.dynin1norm = nets.Linear(z, hidden), nets.norm(norm, hidden)
        self.dynin2, self.dynin2norm = nets.Linear(self.act_dim, hidden), nets.norm(norm, hidden)
        width = deter + g * 3 * hidden                 # per block: its deter slice and the three embeddings
        for i in range(dynlayers):
            self.add_module(f"dynhid{i}", nets.BlockLinear(width if i == 0 else deter, deter, g))
            self.add_module(f"dynhid{i}norm", nets.norm(norm, deter))
        self.dyngru = nets.BlockLinear(deter if dynlayers else width, 3 * deter, g)
        # posterior (rssm.py:81-86) and prior (rssm.py:161-166); logits (rssm.py:168-171)
        obs_in = token_dim if absolute else deter + token_dim
        for i in range(obslayers):
            self.add_module(f"obs{i}", nets.Linear(obs_in if i == 0 else hidden, hidden))
            self.add_module(f"obs{i}norm", nets.norm(norm, hidden))
        self.obslogit = nets.Linear(hidden if obslayers else obs_in, z, outscale=outscale)
        for i in range(imglayers):
            self.add_module(f"prior{i}", nets.Linear(deter if i == 0 else hidden, hidden))
            self.add_module(f"prior{i}norm", nets.norm(norm, hidden))
        self.priorlogit = nets.Linear(hidden if imglayers else deter, z, outscale=outscale)

    # ---- state ------------------------------------------------------------------------------------------------------
    def initial(self, batch: int, device=None) -> Dict[str, torch.Tensor]:
        """rssm.py:45-49."""
        return {"deter": torch.zeros(batch, self.deter, device=device),
                "stoch": torch.zeros(batch, self.stoch, self.classes, device=device)}

    @staticmethod
    def truncate(entries: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """rssm.py:51-54: the last entry of each sequence is the next carry."""
        return {k: v[:, -1] for k, v in entries.items()}

    @staticmethod
    def starts(entries: Dict[str, torch.Tensor], nlast: int) -> Dict[str, torch.Tensor]:
        """rssm.py:56-59: the last nlast entries of every sequence, flattened to B * nlast imagination starts."""
        return {k: v[:, -nlast:].reshape(v.shape[0] * nlast, *v.shape[2:]) for k, v in entries.items()}

    def carry_from_entry(self, deter: torch.Tensor, stoch_index: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Replay-context carry from a stored entry (ReplayV3: float16 deter, int8 class indices)."""
        return {"deter": deter.float(), "stoch": F.one_hot(stoch_index.long(), self.classes).float()}

    # ---- pieces -------------------------------------------------------------------------------------------------------
    def embed_action(self, action: Dict[str, torch.Tensor]) -> torch.Tensor:
        """nets.DictConcat(act_space, 1): sorted keys, one-hot of each discrete key, -1 (unavailable) -> zeros."""
        if set(action) != set(self.act_space):
            raise KeyError(f"action keys {sorted(action)} != {sorted(self.act_space)}")
        parts = []
        for key, n in self.act_space.items():
            a = action[key].long()
            avail = a != -1
            if ((a < -1) | (a >= n)).any():
                raise ValueError(f"action {key} outside [-1, {n})")
            parts.append(_mask(F.one_hot(torch.where(avail, a, torch.zeros_like(a)), n).float(), avail))
        return torch.cat(parts, -1)

    def core(self, deter: torch.Tensor, stoch: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """rssm.py:135-159 (_core): block GRU with update = sigmoid(u - 1)."""
        stoch = stoch.reshape(stoch.shape[0], -1)
        action = action / torch.clamp(action.abs(), min=1.0).detach()
        g = self.blocks
        x0 = self._act(self.dynin0norm(self.dynin0(deter)))
        x1 = self._act(self.dynin1norm(self.dynin1(stoch)))
        x2 = self._act(self.dynin2norm(self.dynin2(action)))
        x = torch.cat([x0, x1, x2], -1)[..., None, :].expand(*x0.shape[:-1], g, x0.shape[-1] * 3)
        x = torch.cat([deter.reshape(*deter.shape[:-1], g, -1), x], -1).reshape(*deter.shape[:-1], -1)
        for i in range(self.dynlayers):
            x = self._act(getattr(self, f"dynhid{i}norm")(getattr(self, f"dynhid{i}")(x)))
        x = self.dyngru(x)
        gates = x.reshape(*x.shape[:-1], g, -1).chunk(3, -1)
        reset, cand, update = [y.reshape(*x.shape[:-1], -1) for y in gates]
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)
        return update * cand + (1 - update) * deter

    def prior(self, deter: torch.Tensor) -> torch.Tensor:
        """rssm.py:161-166 (_prior) and 168-171 (_logit) -> logits (..., stoch, classes)."""
        x = deter
        for i in range(self.imglayers):
            x = self._act(getattr(self, f"prior{i}norm")(getattr(self, f"prior{i}")(x)))
        return self.priorlogit(x).reshape(*x.shape[:-1], self.stoch, self.classes)

    def posterior(self, deter: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """rssm.py:81-86 (the posterior part of _observe) -> logits (..., stoch, classes)."""
        tokens = tokens.reshape(*deter.shape[:-1], -1)
        x = tokens if self.absolute else torch.cat([deter, tokens], -1)
        for i in range(self.obslayers):
            x = self._act(getattr(self, f"obs{i}norm")(getattr(self, f"obs{i}")(x)))
        return self.obslogit(x).reshape(*x.shape[:-1], self.stoch, self.classes)

    def dist(self, logits: torch.Tensor) -> Agg:
        """rssm.py:173-176 (_dist): Agg(OneHot(logits, unimix), 1, sum)."""
        return Agg(OneHotDist(logits, self.unimix), 1)

    def _sample(self, logits, index=None, generator=None):
        return self.dist(logits).sample(generator=generator, index=index)

    # ---- sequences ----------------------------------------------------------------------------------------------------
    def observe_step(self, carry, tokens, action, reset, index=None, generator=None):
        """rssm.py:75-92 (_observe): mask carry and action at resets, core, posterior, straight-through sample."""
        keep = ~reset.bool()
        deter, stoch = _mask(carry["deter"], keep), _mask(carry["stoch"], keep)
        action = {k: torch.where(keep, v.long(), torch.zeros_like(v.long())) for k, v in action.items()}
        a = _mask(self.embed_action(action), keep)
        deter = self.core(deter, stoch, a)
        logit = self.posterior(deter, tokens)
        stoch = self._sample(logit, index, generator)
        return {"deter": deter, "stoch": stoch}, {"deter": deter, "stoch": stoch}, \
            {"deter": deter, "stoch": stoch, "logit": logit}

    def observe(self, carry, tokens, action, reset, index=None, generator=None):
        """rssm.py:61-73 (observe, scan over axis 1). action[:, t] is the action that led into step t (prevact). tokens (B, T, N); action {key: (B, T)}; reset (B, T) bool;
        index (B, T, stoch) optional class indices of the samples. Returns carry, entries, feat ((B, T, ...))."""
        T = tokens.shape[1]
        ents, feats = [], []
        for t in range(T):
            carry, e, f = self.observe_step(carry, tokens[:, t], {k: v[:, t] for k, v in action.items()}, reset[:, t],
                                            None if index is None else index[:, t], generator)
            ents.append(e); feats.append(f)
        stack = lambda xs: {k: torch.stack([x[k] for x in xs], 1) for k in xs[0]}
        return carry, stack(ents), stack(feats)

    def imagine_step(self, carry, action, index=None, generator=None):
        """rssm.py:94-104 (imagine, single=True): prior step from an action (dict of class indices or a callable policy
        that receives the detached carry, as DV3's policy(sg(carry)))."""
        if callable(action):
            action = action({k: v.detach() for k, v in carry.items()})
        emb = self.embed_action(action)
        deter = self.core(carry["deter"], carry["stoch"], emb)
        logit = self.prior(deter)
        stoch = self._sample(logit, index, generator)
        return {"deter": deter, "stoch": stoch}, {"deter": deter, "stoch": stoch, "logit": logit}, action

    def imagine(self, carry, policy: Union[Callable, Dict[str, torch.Tensor]], length: int, index=None,
                generator=None):
        """rssm.py:105-118 (imagine). policy: callable (sampled each step) or {key: (B, length)} action indices."""
        feats, acts = [], []
        for t in range(length):
            a = policy if callable(policy) else {k: v[:, t] for k, v in policy.items()}
            carry, f, a = self.imagine_step(carry, a, None if index is None else index[:, t], generator)
            feats.append(f); acts.append(a)
        feat = {k: torch.stack([f[k] for f in feats], 1) for k in feats[0]}
        action = {k: torch.stack([a[k] for a in acts], 1) for k in acts[0]}
        return carry, feat, action

    def loss(self, carry, tokens, action, reset, index=None, generator=None):
        """rssm.py:120-133 (loss): dyn = KL(sg(post) || prior), rep = KL(post || sg(prior)), each clipped below at free nats
        (gradient exactly zero where clipped). Returns carry, entries, losses {(B, T)}, feat, metrics and, in addition
        to DV3's five outputs, the prior logits (B, T, stoch, classes) that the losses used."""
        carry, entries, feat = self.observe(carry, tokens, action, reset, index, generator)
        prior = self.prior(feat["deter"])
        post = feat["logit"]
        dyn = self.dist(post.detach()).kl(self.dist(prior))
        rep = self.dist(post).kl(self.dist(prior.detach()))
        if self.free_nats:
            dyn = torch.clamp(dyn, min=self.free_nats)
            rep = torch.clamp(rep, min=self.free_nats)
        metrics = {"dyn_ent": self.dist(prior).entropy().mean(), "rep_ent": self.dist(post).entropy().mean()}
        return carry, entries, {"dyn": dyn, "rep": rep}, feat, metrics, prior

    @staticmethod
    def feat2tensor(feat: Dict[str, torch.Tensor]) -> torch.Tensor:
        """agent.py:51-53: concat(deter, flattened stoch)."""
        return torch.cat([feat["deter"], feat["stoch"].reshape(*feat["stoch"].shape[:-2], -1)], -1)
