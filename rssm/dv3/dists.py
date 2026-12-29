"""DreamerV3 output distributions in PyTorch.

Reference: embodied/jax/outs.py of DreamerV3 at e3f0224.

  CategoricalDist  outs.py Categorical: optional unimix -- probs = (1 - u) softmax(logits) + u / K, logits = log(probs)
  OneHotDist       outs.py OneHot: a Categorical whose events are one-hot vectors; samples and predictions carry
                   straight-through gradients: value = sg(onehot) + (probs - sg(probs)), probs = softmax(mixed logits)
  BernoulliDist    outs.py Binary
  Agg              outs.py Agg(dims, sum): sums logp / entropy / kl over the trailing event dimensions (the RSSM uses
                   Agg(OneHot, 1, sum): the 32 latent variables)

  TwoHotDist       outs.py TwoHot with heads.py symexp_twohot bins: bins = [symexp(linspace(-20, 0, 128)),
                   their negatives mirrored], so they are exactly antisymmetric; pred is DV3's symmetric sum (exactly 0 for
                   uniform probabilities); loss is DV3's two-hot cross-entropy (targets outside the bins go to the end bin)
  symlog, symexp   nets.py symlog / symexp

TwoHotDist ports DV3's own bin construction rather than reusing the project's earlier (non-dv3) two-hot helper
(rssm/distributions.py, not part of the dv3 package): its make_two_hot_bins
builds the bins with linspace(-20, 20, 255), whose antisymmetry depends on torch's linspace rounding (on torch 1.12 the
middle bin is -1.19e-7 and the halves are not exact negatives; on torch 2.5.1 they are exact), while DV3 mirrors one
half, which is exact on every version. test_heads_v3 checks that the helper's bins equal DV3's within a
tolerance and that its to_two_hot / from_two_hot agree with TwoHotDist on DV3's bins.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


class CategoricalDist:
    def __init__(self, logits: torch.Tensor, unimix: float = 0.0):
        logits = logits.float()
        if unimix:
            probs = torch.softmax(logits, -1)
            probs = (1 - unimix) * probs + unimix * (torch.ones_like(probs) / probs.shape[-1])
            logits = torch.log(probs)
        self.logits = logits

    @property
    def classes(self) -> int:
        return self.logits.shape[-1]

    def pred(self) -> torch.Tensor:
        return self.logits.argmax(-1)

    def sample(self, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        probs = torch.softmax(self.logits, -1)
        flat = probs.reshape(-1, probs.shape[-1])
        idx = torch.multinomial(flat.detach(), 1, generator=generator)[:, 0]
        return idx.reshape(probs.shape[:-1])

    def logp(self, index: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(index.long(), self.classes).float()
        return (torch.log_softmax(self.logits, -1) * onehot).sum(-1)

    def entropy(self) -> torch.Tensor:
        logprob = torch.log_softmax(self.logits, -1)
        return -(torch.softmax(self.logits, -1) * logprob).sum(-1)

    def kl(self, other: "CategoricalDist") -> torch.Tensor:
        logprob = torch.log_softmax(self.logits, -1)
        logother = torch.log_softmax(other.logits, -1)
        return (torch.softmax(self.logits, -1) * (logprob - logother)).sum(-1)


class OneHotDist:
    def __init__(self, logits: torch.Tensor, unimix: float = 0.0):
        self.dist = CategoricalDist(logits, unimix)

    @property
    def logits(self) -> torch.Tensor:          # the (mixed) logits, as outs.OneHot.dist.logits
        return self.dist.logits

    def _onehot_with_grad(self, index: torch.Tensor) -> torch.Tensor:
        value = F.one_hot(index.long(), self.dist.classes).float()
        probs = torch.softmax(self.dist.logits, -1)
        return value.detach() + (probs - probs.detach())

    def pred(self) -> torch.Tensor:
        return self._onehot_with_grad(self.dist.pred())

    def sample(self, generator: Optional[torch.Generator] = None, index: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Straight-through one-hot sample. `index` (class indices) replaces the random draw: teacher forcing for the
        golden comparisons and for replaying recorded latents; the gradient path is the same."""
        if index is None:
            index = self.dist.sample(generator)
        return self._onehot_with_grad(index)

    def logp(self, event: torch.Tensor) -> torch.Tensor:
        return (torch.log_softmax(self.dist.logits, -1) * event).sum(-1)

    def entropy(self) -> torch.Tensor:
        return self.dist.entropy()

    def kl(self, other: "OneHotDist") -> torch.Tensor:
        return self.dist.kl(other.dist)


class BernoulliDist:
    def __init__(self, logit: torch.Tensor):
        self.logit = logit.float()

    def pred(self) -> torch.Tensor:
        return self.logit > 0

    def logp(self, event: torch.Tensor) -> torch.Tensor:
        event = event.float()
        return event * F.logsigmoid(self.logit) + (1 - event) * F.logsigmoid(-self.logit)

    def sample(self, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        return torch.bernoulli(torch.sigmoid(self.logit).detach(), generator=generator).bool()

    def prob(self, event: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.logp(event))


class Agg:
    """outs.Agg(output, dims, sum)."""

    def __init__(self, output, dims: int):
        self.output = output
        self.axes = tuple(-i for i in range(1, dims + 1))

    def pred(self):
        return self.output.pred()

    def sample(self, *args, **kwargs):
        return self.output.sample(*args, **kwargs)

    def logp(self, event):
        return self.output.logp(event).sum(self.axes)

    def entropy(self):
        return self.output.entropy().sum(self.axes)

    def kl(self, other: "Agg"):
        if not isinstance(other, Agg):
            raise TypeError(other)
        return self.output.kl(other.output).sum(self.axes)


def symlog(x: torch.Tensor) -> torch.Tensor:
    """nets.symlog."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """nets.symexp: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * torch.expm1(torch.abs(x))


def twohot_bins(n: int = 255, device=None) -> torch.Tensor:
    """heads.py symexp_twohot bins (embodied/jax/heads.py:132-144)."""
    if n % 2 == 1:
        half = symexp(torch.linspace(-20.0, 0.0, (n - 1) // 2 + 1, dtype=torch.float32, device=device))
        return torch.cat([half, -half[:-1].flip(0)], 0)
    half = symexp(torch.linspace(-20.0, 0.0, n // 2, dtype=torch.float32, device=device))
    return torch.cat([half, -half.flip(0)], 0)


class TwoHotDist:
    """outs.py TwoHot (embodied/jax/outs.py:273-330) with identity squash (symexp_twohot)."""

    def __init__(self, logits: torch.Tensor, bins: torch.Tensor):
        logits = logits.float()
        if logits.shape[-1] != bins.shape[0]:
            raise ValueError((logits.shape, bins.shape))
        self.logits = logits
        self.probs = torch.softmax(logits, -1)
        self.bins = bins.to(logits.device)

    def pred(self) -> torch.Tensor:
        n = self.logits.shape[-1]
        p, b = self.probs, self.bins
        if n % 2 == 1:
            m = (n - 1) // 2
            p1, p2, p3 = p[..., :m], p[..., m:m + 1], p[..., m + 1:]
            b1, b2, b3 = b[:m], b[m:m + 1], b[m + 1:]
            return (p2 * b2).sum(-1) + ((p1 * b1).flip(-1) + (p3 * b3)).sum(-1)
        p1, p2, b1, b2 = p[..., :n // 2], p[..., n // 2:], b[:n // 2], b[n // 2:]
        return ((p1 * b1).flip(-1) + (p2 * b2)).sum(-1)

    def loss(self, target: torch.Tensor) -> torch.Tensor:
        target = target.float().detach()
        bins, n = self.bins, self.bins.shape[0]
        below = (bins <= target[..., None]).long().sum(-1) - 1
        above = n - (bins > target[..., None]).long().sum(-1)
        below, above = below.clamp(0, n - 1), above.clamp(0, n - 1)
        equal = below == above
        one = torch.ones_like(target)
        dist_to_below = torch.where(equal, one, (bins[below] - target).abs())
        dist_to_above = torch.where(equal, one, (bins[above] - target).abs())
        total = dist_to_below + dist_to_above
        weight_below, weight_above = dist_to_above / total, dist_to_below / total
        tgt = (F.one_hot(below, n) * weight_below[..., None] + F.one_hot(above, n) * weight_above[..., None])
        log_pred = self.logits - torch.logsumexp(self.logits, -1, keepdim=True)
        return -(tgt * log_pred).sum(-1)
