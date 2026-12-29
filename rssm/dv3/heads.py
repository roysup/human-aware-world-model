"""Prediction heads of the DreamerV3-aligned model.

Reference: embodied/jax/heads.py (MLPHead, DictHead, Head) and embodied/jax/utils.py (SlowModel) of DreamerV3 at
e3f0224; sizes from configs.yaml with size12m (units 256).

  MLPHead      nets.MLP (layers x [Linear, RMSNorm, SiLU], names mlp.linear{i} / mlp.norm{i}) followed by Head:
               'symexp_twohot' (Linear 'logits' -> 255 bins), 'binary' (Linear 'logit'), 'categorical' (Linear
               'logits', no unimix, as DV3's Head.categorical). The output Linear carries outscale. A dict of outputs
               gives DV3's DictHead (head.<key>.logits).
  RewardHead   1 x 256, symexp_twohot, outscale 0 (zero-initialised: prediction exactly 0)     configs.yaml rewhead
  PartnerHead  2 x 256 on feat, 6-way categorical, outscale 1 (no DV3 counterpart)
  Actor        3 x 256, {ego: categorical} without unimix, outscale 0.01                    configs.yaml policy
  Critic       3 x 256, symexp_twohot, outscale 0 (zero-initialised)                             configs.yaml value
  SlowCritic   a copy of the critic that starts equal to it and moves by slow = rate*src + (1-rate)*slow, applied when
               its update counter % every == 0 (rate 0.02, every 1)                              configs.yaml slowvalue
No continue head (no terminal states; constant discount).
"""
from __future__ import annotations

import copy
from typing import Dict, Union

import torch
import torch.nn as nn

from . import nets
from .dists import BernoulliDist, CategoricalDist, TwoHotDist, twohot_bins

UNITS = 256


class Head(nn.Module):
    def __init__(self, in_features: int, impl: str, classes: int = None, bins: int = 255, outscale: float = 1.0):
        super().__init__()
        self.impl = impl
        if impl == "symexp_twohot":
            self.logits = nets.Linear(in_features, bins, outscale=outscale)
            self.register_buffer("bins", twohot_bins(bins), persistent=False)
        elif impl == "binary":
            self.logit = nets.Linear(in_features, 1, outscale=outscale)
        elif impl == "categorical":
            self.logits = nets.Linear(in_features, classes, outscale=outscale)
        else:
            raise NotImplementedError(impl)

    def forward(self, x):
        if self.impl == "symexp_twohot":
            return TwoHotDist(self.logits(x), self.bins)
        if self.impl == "binary":
            return BernoulliDist(self.logit(x)[..., 0])
        return CategoricalDist(self.logits(x))


class MLPHead(nn.Module):
    """heads.py MLPHead: MLP then Head (or a dict of Heads)."""

    def __init__(self, in_features: int, output: Union[str, Dict[str, str]], layers: int, units: int = UNITS,
                 classes: Union[int, Dict[str, int]] = None, bins: int = 255, outscale: float = 1.0,
                 act: str = "silu", norm: str = "rms"):
        super().__init__()
        self.mlp = nets.MLP(in_features, layers, units, act, norm)
        width = units if layers else in_features
        if isinstance(output, dict):
            classes = classes or {}
            self.head = nn.ModuleDict({k: Head(width, v, classes.get(k), bins, outscale) for k, v in output.items()})
        else:
            self.head = Head(width, output, classes, bins, outscale)

    def forward(self, x):
        h = self.mlp(x)
        if isinstance(self.head, nn.ModuleDict):
            return {k: m(h) for k, m in self.head.items()}
        return self.head(h)


def RewardHead(feat_dim: int) -> MLPHead:
    return MLPHead(feat_dim, "symexp_twohot", layers=1, outscale=0.0)


def PartnerHead(feat_dim: int, actions: int = 6) -> MLPHead:
    return MLPHead(feat_dim, "categorical", layers=2, classes=actions, outscale=1.0)


def Actor(feat_dim: int, actions: int = 6) -> MLPHead:
    return MLPHead(feat_dim, {"ego": "categorical"}, layers=3, classes={"ego": actions}, outscale=0.01)


def Critic(feat_dim: int) -> MLPHead:
    return MLPHead(feat_dim, "symexp_twohot", layers=3, outscale=0.0)


class SlowCritic(nn.Module):
    """utils.py SlowModel around a copy of the critic (source)."""

    def __init__(self, source: nn.Module, rate: float = 0.02, every: int = 1):
        super().__init__()
        if not (rate == 1 or rate < 0.5):
            raise ValueError(rate)
        self.model = copy.deepcopy(source)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.rate, self.every = rate, every
        self.register_buffer("count", torch.zeros((), dtype=torch.int64))
        self._source = [source]                   # not a submodule: its parameters belong to the critic

    def forward(self, x):
        return self.model(x)

    @torch.no_grad()
    def update(self) -> None:
        mix = self.rate if int(self.count) % self.every == 0 else 0.0
        src = dict(self._source[0].named_parameters())
        for name, p in self.model.named_parameters():
            p.copy_(mix * src[name] + (1 - mix) * p)
        self.count += 1
