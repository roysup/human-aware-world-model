"""Observation model of the DreamerV3-aligned world model.

The observation is overcooked_ai's 26-channel lossless encoding from the ego seat, (26, 5, 4) for cramped_room
(channels x grid). DreamerV3 has no route for it (its image path needs uint8 and >= 3 cells after four halvings; its
vector path one-hot encodes discrete entries), so this module adapts DV3's conventions:

  ObsSpec        every channel typed: 21 binary channels and 5 count channels (16-19: 0-3, 4 classes; 20: cook time
                 0-20, 21 classes); divisors 3 / 20 for the count channels (scaled scalars at the encoder input).
  normalize      obs / divisors, identical to RSSM.normalize_obs of the project's earlier (non-dv3) world model
                 (rssm/model.py); check_range identical to its RSSM.check_obs_range.
  Encoder        port of that model's ObsEncoder: 3 convs (26->32 k5 'same', 32->64 k3 'same', 64->64 k3 'valid'),
                 each followed by RMSNorm over channels per cell and SiLU; flattened to 384 tokens (DV3: the encoder
                 returns raw features and the RSSM applies one obs layer). Weight names equal that module's, so its
                 weights load one to one. Init: DV3 trunc-normal, fan-in = in_channels * k * k.
  Decoder        feat (deter 2048 + stoch 512) -> Linear 256 -> RMSNorm -> SiLU -> Linear 64*3*2 -> reshape
                 (64, 3, 2) -> RMSNorm (per cell, DV3's 'spacenorm' on (h, w, c)) -> SiLU -> ConvT 64->64 k3 'valid'
                 -> RMSNorm -> SiLU -> ConvT 64->32 k3 'same' -> RMSNorm -> SiLU -> ConvT 32->58 k5 'same' = likelihood
                 logits per cell. No sigmoid.
  ObsLikelihood  the 58 logit channels: 21 Bernoulli logits (binary channels; identical to DV3's 2-class
                 categorical), then 4 x 4 and 1 x 21 categorical logits (count channels; no unimix, as DV3's
                 'categorical' head). NLL summed over channels and cells; the trainer takes the mean over (B, T).
                 Targets are the raw integer values (class indices), not the scaled inputs.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rssm.norm import RMSNorm

from . import nets

CHANNEL_NAMES = (
    "player_ego_loc", "player_other_loc",
    "player_ego_orientation_0", "player_ego_orientation_1", "player_ego_orientation_2", "player_ego_orientation_3",
    "player_other_orientation_0", "player_other_orientation_1", "player_other_orientation_2",
    "player_other_orientation_3",
    "pot_loc", "counter_loc", "onion_disp_loc", "tomato_disp_loc", "dish_disp_loc", "serve_loc",
    "onions_in_pot", "tomatoes_in_pot", "onions_in_soup", "tomatoes_in_soup", "soup_cook_time_remaining",
    "soup_done", "dishes", "onions", "tomatoes", "urgency")
COUNT_CLASSES = {16: 4, 17: 4, 18: 4, 19: 4, 20: 21}       # values 0..K-1
COUNT_DIVISORS = {16: 3.0, 17: 3.0, 18: 3.0, 19: 3.0, 20: 20.0}   # = rssm.model.OBS_COUNT_DIVISORS (checked in tests)


class ObsSpec:
    """Typing, scaling and logit layout of the 26-channel observation."""

    def __init__(self, channels: int = 26, height: int = 5, width: int = 4):
        if channels != len(CHANNEL_NAMES):
            raise ValueError(f"the spec covers the 26-channel modern encoding, not {channels} channels")
        self.channels, self.height, self.width = channels, height, width
        self.count = dict(COUNT_CLASSES)
        self.divisors = dict(COUNT_DIVISORS)
        self.binary = tuple(c for c in range(channels) if c not in self.count)
        self.n_logits = len(self.binary) + sum(self.count.values())          # 21 + 16 + 21 = 58
        offsets, o = {}, len(self.binary)
        for c in sorted(self.count):
            offsets[c] = (o, o + self.count[c])
            o += self.count[c]
        self.offsets = offsets

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.channels, self.height, self.width)

    def divisor_tensor(self, device=None) -> torch.Tensor:
        d = torch.ones(self.channels, 1, 1, device=device)
        for c, v in self.divisors.items():
            d[c] = v
        return d

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        """Raw observation (..., 26, H, W) -> encoder input (count channels / 3 or / 20); = RSSM.normalize_obs."""
        return obs / self.divisor_tensor(obs.device)

    def check_range(self, obs) -> None:
        """= RSSM.check_obs_range: refuse a wrong channel count or a count channel outside [0, divisor]."""
        x = np.asarray(obs)
        if x.shape[-3] != self.channels:
            raise ValueError(f"observation has {x.shape[-3]} channels, the model expects {self.channels} (modern26)")
        for ch, d in self.divisors.items():
            mx, mn = float(x[..., ch, :, :].max()), float(x[..., ch, :, :].min())
            if mx > d or mn < 0:
                raise ValueError(f"observation channel {ch} has range [{mn}, {mx}], outside [0, {d}] assumed by the "
                                 f"count-channel scaling")

    def to_class(self, ch: int, values):
        """Raw value of channel ch -> class index (binary channels: 0/1). Refuses values outside the support."""
        v = np.asarray(values)
        k = self.count.get(ch, 2)
        if not (np.array_equal(v, np.round(v)) and v.min(initial=0) >= 0 and v.max(initial=0) <= k - 1):
            raise ValueError(f"channel {ch} ({CHANNEL_NAMES[ch]}): values outside the support 0..{k - 1}")
        return v.astype(np.int64)

    @staticmethod
    def from_class(ch: int, classes):
        return np.asarray(classes).astype(np.float32)


def _conv_init(conv: nn.Module, fan_in: int, outscale: float = 1.0) -> None:
    with torch.no_grad():
        nn.init.trunc_normal_(conv.weight, mean=0.0, std=1.0, a=-2.0, b=2.0)
        conv.weight.mul_(nets.WINIT_SCALE * math.sqrt(1.0 / fan_in) * outscale)
        if conv.bias is not None:
            conv.bias.zero_()


class Encoder(nn.Module):
    """Port of the earlier non-dv3 ObsEncoder (rssm/model.py); input: normalised observation (..., 26, H, W)."""

    def __init__(self, spec: ObsSpec = None, act: str = "silu"):
        super().__init__()
        self.spec = spec or ObsSpec()
        C, H, W = self.spec.shape
        self.conv1, self.ln1 = nn.Conv2d(C, 32, 5, padding=2), RMSNorm(32)
        self.conv2, self.ln2 = nn.Conv2d(32, 64, 3, padding=1), RMSNorm(64)
        self.conv3, self.ln3 = nn.Conv2d(64, 64, 3, padding=0), RMSNorm(64)
        self._act = nets.act(act)
        self.out_dim = 64 * (H - 2) * (W - 2)                  # 384 for 5 x 4
        for conv in (self.conv1, self.conv2, self.conv3):
            _conv_init(conv, conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1])

    def forward(self, obs_norm: torch.Tensor) -> torch.Tensor:
        C, H, W = self.spec.shape
        lead = obs_norm.shape[:-3]
        x = obs_norm.reshape(-1, C, H, W)
        x = self._act(self.ln1(self.conv1(x)))
        x = self._act(self.ln2(self.conv2(x)))
        x = self._act(self.ln3(self.conv3(x)))
        return x.reshape(*lead, self.out_dim)


class Decoder(nn.Module):
    """feat -> likelihood logits (..., 58, H, W)."""

    def __init__(self, feat_dim: int, spec: ObsSpec = None, units: int = 256, act: str = "silu",
                 outscale: float = 1.0):
        super().__init__()
        self.spec = spec or ObsSpec()
        C, H, W = self.spec.shape
        self.h0, self.w0 = H - 2, W - 2
        self._act = nets.act(act)
        self.proj1, self.proj1_norm = nets.Linear(feat_dim, units), RMSNorm(units)
        self.proj2, self.proj2_norm = nets.Linear(units, 64 * self.h0 * self.w0), RMSNorm(64)
        self.convt1, self.ln1 = nn.ConvTranspose2d(64, 64, 3, padding=0), RMSNorm(64)
        self.convt2, self.ln2 = nn.ConvTranspose2d(64, 32, 3, padding=1), RMSNorm(32)
        self.convt3 = nn.ConvTranspose2d(32, self.spec.n_logits, 5, padding=2)
        # each output cell of a stride-1 transposed conv receives in_channels * k * k inputs (= a conv's fan-in)
        _conv_init(self.convt1, 64 * 9)
        _conv_init(self.convt2, 64 * 9)
        _conv_init(self.convt3, 32 * 25, outscale)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        lead = feat.shape[:-1]
        x = feat.reshape(-1, feat.shape[-1])
        x = self._act(self.proj1_norm(self.proj1(x)))
        x = self.proj2(x).reshape(-1, 64, self.h0, self.w0)
        x = self._act(self.proj2_norm(x))
        x = self._act(self.ln1(self.convt1(x)))
        x = self._act(self.ln2(self.convt2(x)))
        x = self.convt3(x)
        return x.reshape(*lead, self.spec.n_logits, self.spec.height, self.spec.width)


def bernoulli_nll(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """-outs.Binary.logp(target) = -(y log sigmoid(l) + (1 - y) log sigmoid(-l)), elementwise."""
    target = target.to(logit.dtype)
    return -(target * F.logsigmoid(logit) + (1 - target) * F.logsigmoid(-logit))


def categorical_nll(logits: torch.Tensor, index: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """-outs.Categorical.logp(index) with the classes on axis `dim` (no unimix), elementwise over the other axes."""
    logp = torch.log_softmax(logits, dim=dim)
    return -logp.gather(dim, index.long().unsqueeze(dim)).squeeze(dim)


class ObsLikelihood:
    """Per-entry likelihood of the raw observation given decoder logits."""

    def __init__(self, spec: ObsSpec = None):
        self.spec = spec or ObsSpec()

    def split(self, logits: torch.Tensor):
        nb = len(self.spec.binary)
        return logits[..., :nb, :, :], {c: logits[..., a:b, :, :] for c, (a, b) in self.spec.offsets.items()}

    def targets(self, obs_raw: torch.Tensor):
        """Raw observation -> (binary targets (..., 21, H, W) float, {count channel: class indices (..., H, W)})."""
        s = self.spec
        b = obs_raw[..., list(s.binary), :, :]
        if not torch.all((b == 0) | (b == 1)):
            raise ValueError("a binary channel holds a value other than 0 / 1")
        cats = {}
        for c, k in s.count.items():
            v = obs_raw[..., c, :, :]
            if not torch.all((v == torch.round(v)) & (v >= 0) & (v <= k - 1)):
                raise ValueError(f"count channel {c} holds a value outside 0..{k - 1}")
            cats[c] = v.long()
        return b.float(), cats

    def nll_parts(self, logits: torch.Tensor, obs_raw: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Per-entry negative log-likelihoods: 'binary' (..., 21, H, W) and one (..., H, W) tensor per count channel."""
        lb, lc = self.split(logits)
        yb, yc = self.targets(obs_raw)
        out = {"binary": bernoulli_nll(lb, yb)}                                         # outs.Binary.logp
        for c, l in lc.items():
            out[f"count{c}"] = categorical_nll(l, yc[c], dim=-3)            # classes on the channel axis
        return out

    def nll(self, logits: torch.Tensor, obs_raw: torch.Tensor) -> torch.Tensor:
        """Reconstruction NLL per sample (...): summed over every channel and cell."""
        parts = self.nll_parts(logits, obs_raw)
        total = parts["binary"].sum((-3, -2, -1))
        for c in self.spec.count:
            total = total + parts[f"count{c}"].sum((-2, -1))
        return total

    def mode(self, logits: torch.Tensor) -> torch.Tensor:
        """Most likely raw observation (..., 26, H, W)."""
        s = self.spec
        lb, lc = self.split(logits)
        out = torch.zeros(*logits.shape[:-3], s.channels, s.height, s.width, device=logits.device)
        out[..., list(s.binary), :, :] = (lb > 0).float()
        for c, l in lc.items():
            out[..., c, :, :] = l.argmax(-3).float()
        return out
