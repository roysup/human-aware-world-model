"""EMA-based running normalization for Dreamer-v3 actor-critic.

Mirrors `embodied/jax/utils.py:Normalize` in the official Dreamer v3 codebase.
Used for the three running normalizers that v3 keeps during AC training:

  - `retnorm`: percentile-based scale for the λ-returns. Default impl='perc'.
               Used to compute return-range normalized advantages
               (Dreamer v3 Eq. 6).
  - `valnorm`: meanstd normalization of the critic's target distribution
               before the two-hot encoding. Default impl='none' (disabled)
               in v3's released config.
  - `advnorm`: optional second normalization layer on the advantage itself.
               Default impl='none' in v3's released config.

Three implementations matched to v3:
  - 'none'    — no normalization. Returns (0, 1) — offset=0, scale=1.
  - 'meanstd' — EMA mean and EMA mean-of-squares → std. Returns (mean, std).
  - 'perc'    — EMA of low/high percentiles. Returns (lo, max(limit, hi-lo)).

All implementations include a "debias" Adam-style bias correction so the EMA
isn't pulled toward zero during the warmup steps.

Usage (matches v3):
    norm = Normalize(impl='perc', rate=0.01, perclo=5.0, perchi=95.0, limit=1.0)
    # During AC training:
    norm.update(returns)             # incorporate new batch
    offset, scale = norm.stats()     # use to normalize: (x - offset) / scale
    # Or one-line:
    offset, scale = norm(returns, update=True)
"""
from __future__ import annotations
from typing import Tuple

import torch
import torch.nn as nn


class Normalize(nn.Module):
    """Running normalizer for actor-critic targets.

    Args:
        impl: One of 'none', 'meanstd', 'perc'.
        rate: EMA mixing rate. Default 0.01 (v3 default for valnorm/advnorm).
              retnorm in v3 also uses 0.01.
        limit: Minimum scale (avoids division by zero / unstable normalization).
               Defaults to 1e-8; the perc variant in v3 uses 1.0 for retnorm.
        perclo, perchi: Percentile bounds for 'perc' impl. v3 retnorm uses (5, 95).
        debias: Whether to apply Adam-style bias correction. v3 defaults vary
                — meanstd uses debias=True, retnorm uses debias=False.

    The class registers persistent buffers for the running statistics so
    they're saved/loaded with the module's state_dict.
    """

    def __init__(self, impl: str = 'meanstd',
                 rate: float = 0.01,
                 limit: float = 1e-8,
                 perclo: float = 5.0,
                 perchi: float = 95.0,
                 debias: bool = True):
        super().__init__()
        assert impl in ('none', 'meanstd', 'perc'), f"unknown impl: {impl}"
        self.impl = impl
        self.rate = rate
        self.limit = limit
        self.perclo = perclo
        self.perchi = perchi
        self.debias = debias

        # Bias correction accumulator (matches v3's `corr` Variable).
        # Increments by `rate` on every update; bias correction = 1 / max(rate, corr).
        if debias and impl != 'none':
            self.register_buffer("corr", torch.zeros((), dtype=torch.float32))

        if impl == 'none':
            pass
        elif impl == 'meanstd':
            self.register_buffer("mean", torch.zeros((), dtype=torch.float32))
            self.register_buffer("sqrs", torch.zeros((), dtype=torch.float32))
        elif impl == 'perc':
            self.register_buffer("lo", torch.zeros((), dtype=torch.float32))
            self.register_buffer("hi", torch.zeros((), dtype=torch.float32))

        # Register a device-anchor buffer even for impl='none' so .to(device)
        # moves *something* and _device() returns the real device instead of
        # always CPU. Prevents CUDA/CPU divides if a caller enables
        # valnorm/advnorm and the impl='none' path is exercised before
        # update() (which populates real buffers).
        self.register_buffer("_dev_anchor", torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Incorporate a new batch's statistics via EMA.

        Args:
            x: Tensor to compute statistics on. Detached internally.

        Guards against NaN/Inf input. `torch.quantile`
        and mean/mean-square propagate NaN into the EMA buffers, which then
        stay NaN forever (no path to recover). A transient NaN in `traj.r_pred`
        (e.g. from a WM instability) would permanently kill retnorm and
        collapse advantage normalization for the rest of training. Silently
        skipping updates with non-finite inputs preserves the last-good
        statistics until the WM recovers.
        """
        x = x.detach().to(torch.float32)
        if self.impl == 'none':
            return
        # Skip non-finite inputs to protect the EMA buffers from permanent
        # NaN/Inf poisoning.
        if not torch.isfinite(x).all():
            return
        if self.impl == 'meanstd':
            self._ema_update(self.mean, x.mean())
            self._ema_update(self.sqrs, (x * x).mean())
        elif self.impl == 'perc':
            self._ema_update(self.lo, torch.quantile(x, self.perclo / 100.0))
            self._ema_update(self.hi, torch.quantile(x, self.perchi / 100.0))
        if self.debias:
            self.corr.add_(self.rate * (1.0 - self.corr))

    @torch.no_grad()
    def _ema_update(self, buffer: torch.Tensor, new_value: torch.Tensor) -> None:
        """In-place EMA update of a buffer."""
        buffer.mul_(1.0 - self.rate).add_(self.rate * new_value)

    @torch.no_grad()
    def stats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return current (offset, scale) for normalizing.

        For 'none': returns (0, 1) so `(x - offset) / scale == x`.
        For 'meanstd': returns (mean, max(limit, std)).
        For 'perc':    returns (lo, max(limit, hi - lo)).

        Bias correction applied to mean/sqrs/lo/hi via Adam-style 1/corr factor.
        """
        if self.impl == 'none':
            return (torch.zeros((), device=self._device()),
                    torch.ones((), device=self._device()))

        # Bias correction factor.
        if self.debias:
            corr = 1.0 / torch.clamp(self.corr, min=self.rate)
        else:
            corr = 1.0

        if self.impl == 'meanstd':
            mean = self.mean * corr
            sqrs = self.sqrs * corr
            var = torch.clamp(sqrs - mean * mean, min=0.0)
            std = torch.sqrt(var).clamp(min=self.limit)
            return mean, std
        elif self.impl == 'perc':
            lo = self.lo * corr
            hi = self.hi * corr
            scale = torch.clamp(hi - lo, min=self.limit)
            return lo.detach(), scale.detach()

    def forward(self, x: torch.Tensor, update: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience: update from x (if requested) and return current stats."""
        if update:
            self.update(x)
        return self.stats()

    def _device(self) -> torch.device:
        """Device of the running statistics buffers.

        Uses the always-present `_dev_anchor` buffer so the returned device
        stays in sync with .to(device) even for impl='none' (which has no
        other buffers); otherwise valnorm/advnorm could divide CUDA by CPU
        tensors.
        """
        return self._dev_anchor.device


# ===========================================================================
# Helper factories with the v3 default configurations
# ===========================================================================

def make_retnorm() -> Normalize:
    """Return-range normalizer per v3's retnorm config.

    impl='perc' with (5, 95) percentiles, rate=0.01, limit=1.0, debias=False.
    Used by AC to compute the advantage-normalization scale: adv / rscale.
    """
    return Normalize(impl='perc', rate=0.01, perclo=5.0, perchi=95.0,
                     limit=1.0, debias=False)


def make_valnorm() -> Normalize:
    """Value-target normalizer per v3's valnorm config (default disabled).

    impl='none' — in v3's released hyperparameters, valnorm is OFF by default
    (the critic targets are not normalized). Pass impl='meanstd' to enable.
    """
    return Normalize(impl='none', rate=0.01, limit=1e-8)


def make_advnorm() -> Normalize:
    """Advantage normalizer per v3's advnorm config (default disabled).

    impl='none' — in v3's released hyperparameters, advnorm is OFF by default.
    Pass impl='meanstd' to enable a second-stage advantage normalization.
    """
    return Normalize(impl='none', rate=0.01, limit=1e-8)
