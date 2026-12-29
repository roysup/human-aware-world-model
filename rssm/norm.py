"""RMSNorm + init helpers matching DreamerV3.

RMSNorm: matches `norm: rms` (configs.yaml). Root Mean Square Layer Normalization.
init_trunc_normal_in_: matches `winit: trunc_normal_in` (1.1368 / sqrt(fan_in)).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root-Mean-Square layer normalization, matches v3's `norm: rms`.

    Args:
        num_features: channel/feature dimension (the learnable scale's shape).
        eps:          small constant for numerical stability. Default 1e-4
                      to match JAX `embodied/jax/nets.py:364` (NORM_EPS=1e-4).
                      A smaller eps such as 1e-6 amplifies near-zero
                      activations 10x more (1/sqrt(1e-6)=1000 vs
                      1/sqrt(1e-4)=100) and can destabilize early training.

    Notes:
        - For 2D or 3D inputs (B, D) or (B, T, D): RMS taken over last dim.
        - For 4D inputs (B, C, H, W): RMS taken over channel dim at each
          spatial location (matches v3's NHWC RMSNorm).
    """
    def __init__(self, num_features: int, eps: float = 1e-4):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() <= 3:
            rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
            return self.weight * (x / rms)
        elif x.dim() == 4:
            # Per-location channel norm (matches v3 NHWC RMSNorm).
            rms = x.pow(2).mean(dim=1, keepdim=True).add(self.eps).sqrt()
            return self.weight.view(1, -1, 1, 1) * (x / rms)
        else:
            raise NotImplementedError(
                f"RMSNorm: unsupported input dim {x.dim()}"
            )


def init_trunc_normal_in_(module: nn.Module) -> None:
    """Match v3's `winit='trunc_normal_in'`.

    For every nn.Linear / nn.Conv2d / nn.ConvTranspose2d submodule, re-init
    the weight as `trunc_normal(-2,2) * (1.1368 / sqrt(fan_in))`. Bias = 0.

    Reference: dreamerv3/embodied/jax/nn.py — `truncated_normal(...) * 1.1368
    * sqrt(1/fan_in) * outscale`. We apply outscale=1.0 globally; explicit
    output-head outscales (0 for reward/critic, 0.01 for actor) are applied
    by the head's constructor AFTER this helper.

    PyTorch defaults give ~0.58/sqrt(fan_in) (kaiming_uniform a=sqrt(5)),
    which is ~2x smaller than v3's 1.1368/sqrt(fan_in). Compounded across
    5+ stacked Linears, initial activations are ~4-8x smaller — slows from-
    scratch training significantly.
    """
    for m in module.modules():
        if isinstance(m, nn.Linear):
            fan_in = m.weight.shape[1]
            std = 1.1368 / (fan_in ** 0.5)
            nn.init.trunc_normal_(m.weight, mean=0.0, std=std,
                                    a=-2.0 * std, b=2.0 * std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            kH, kW = (m.kernel_size if isinstance(m.kernel_size, tuple)
                        else (m.kernel_size, m.kernel_size))
            fan_in = m.in_channels * kH * kW
            std = 1.1368 / (fan_in ** 0.5)
            nn.init.trunc_normal_(m.weight, mean=0.0, std=std,
                                    a=-2.0 * std, b=2.0 * std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
