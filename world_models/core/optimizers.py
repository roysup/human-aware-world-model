"""DreamerV3-faithful optimizer: LaProp + per-tensor AGC.

Implements the exact optimizer chain from dreamerv3/embodied/jax/opt.py:
    clip_by_agc(0.3) -> scale_by_rms(0.999, eps=1e-20) -> scale_by_momentum(0.9) -> scale_by_lr

WHY THIS MATTERS (v3 paper, "robustness" pillar):

  - **AGC (Adaptive Gradient Clipping)** clips each parameter tensor's update
    proportional to its OWN weight L2 norm (default 30%). This is per-tensor
    rather than per-element (Adam) or global (clip_grad_norm_). Prevents single
    tensors from dominating the update.

  - **LaProp** computes RMS scaling of the gradient FIRST, then accumulates
    momentum on the scaled values. Adam does it the other way: momentum on
    raw gradients, then scale by RMS of raw gradients. LaProp's order is
    more numerically stable when gradient magnitudes vary across iterations.

The combination gives v3's reported "training stability across hyperparameters."

PORT NOTES (JAX -> PyTorch):
  - JAX's optax chains apply transforms in sequence; we implement each as a
    function that modifies .grad in-place (AGC) or as a torch.optim.Optimizer
    subclass that maintains its own state (LaProp).
  - bias_correction in v3 is `m / (1 - beta^t)`. Standard form, we replicate.
  - eps=1e-20 in v3 (vs PyTorch Adam default 1e-8). Critical because LaProp
    divides by sqrt(v) which can be tiny early in training; a too-large eps
    dampens the rescaling. v3 chose 1e-20 deliberately.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch.optim.optimizer import Optimizer


def agc_clip_(params: Iterable[torch.nn.Parameter],
              clip: float = 0.3, pmin: float = 1e-3) -> float:
    """Adaptive Gradient Clipping (per-tensor), in-place on .grad.

    For each parameter tensor with gradient g and weight w:
        upper = clip * max(pmin, ||w||_2)
        g <- g * (1 / max(1, ||g||_2 / upper))

    Mirrors dreamerv3/embodied/jax/opt.py:clip_by_agc.

    Args:
        params: iterable of parameters (must have .grad already populated).
        clip:   clip ratio (default 0.3, matches v3 config.opt.agc).
        pmin:   floor on weight norm to avoid division by zero (default 1e-3).

    Returns:
        Min per-tensor clip scale applied (for diagnostics). 1.0 means no
        clip was applied to any tensor; <1.0 means the tensor with the
        strongest clip was downscaled by that factor (the value only
        decreases from 1.0, so it tracks the minimum). The caller logs it
        as `agc_min_scale`.
    """
    if clip <= 0:
        return 1.0
    min_clip_scale = 1.0
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                continue
            unorm = p.grad.detach().norm(2)
            pnorm = p.detach().norm(2)
            upper = clip * torch.clamp(pnorm, min=pmin)
            # Clamp scale to <= 1.0 (only clips, never expands)
            scale = torch.clamp(upper / torch.clamp(unorm, min=1e-12), max=1.0)
            p.grad.mul_(scale)
            ratio = float(scale.item())
            if ratio < min_clip_scale:
                min_clip_scale = ratio
    return min_clip_scale


class LaProp(Optimizer):
    """LaProp optimizer (Ziyin et al. 2020) matching DreamerV3's implementation.

    Update rule (per parameter):
        v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2          # RMS of gradient
        v_hat = v_t / (1 - beta2^t)                          # bias correction
        u_t = g_t / (sqrt(v_hat) + eps)                      # SCALE gradient first
        m_t = beta1 * m_{t-1} + (1 - beta1) * u_t            # then momentum
        m_hat = m_t / (1 - beta1^t)                          # bias correction
        theta_{t+1} = theta_t - lr * m_hat                   # parameter update

    Difference from Adam:
        Adam:    m on g, v on g^2, output = m_hat / (sqrt(v_hat) + eps)
        LaProp:  v on g^2, u = g / sqrt(v_hat), m on u, output = m_hat

    LaProp's order means the moment is in "normalized update" space, which is
    invariant to the gradient magnitude scaling — more stable when gradients
    vary across iterations (e.g., rare reward events in a sparse-reward task).

    Args:
        params:        iterable of parameters
        lr:            learning rate (default 4e-5, matches v3 config.opt.lr)
        betas:         (beta1 for momentum, beta2 for RMS) (default (0.9, 0.999))
        eps:           denominator stability constant (default 1e-20 for v3 parity)
        weight_decay:  L2 penalty added to gradients before scaling (default 0)
    """

    def __init__(self, params, lr: float = 4e-5,
                 betas: tuple = (0.9, 0.999),
                 eps: float = 1e-20,
                 weight_decay: float = 0.0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("LaProp does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["v"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["m"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                step = state["step"]
                v = state["v"]
                m = state["m"]

                # 1) RMS scaling: v_t = beta2 * v + (1 - beta2) * g^2
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                # bias correction
                bc2 = 1 - beta2 ** step
                v_hat = v / bc2
                # scaled gradient: u = g / (sqrt(v_hat) + eps)
                u = grad / (v_hat.sqrt() + eps)

                # 2) Momentum on scaled gradient: m_t = beta1 * m + (1 - beta1) * u
                m.mul_(beta1).add_(u, alpha=1 - beta1)
                # bias correction
                bc1 = 1 - beta1 ** step
                m_hat = m / bc1

                # 3) Apply weight decay AFTER momentum,
                # BEFORE LR scaling, matching JAX chain:
                #     scale_by_rms → scale_by_momentum → add_decayed_weights → scale_by_lr
                # (dreamerv3/embodied/jax/opt.py:126-164 and agent.py:357-378)
                # Adding wd to the raw gradient before RMS scaling would give it
                # an effective 1/sqrt(v_hat) rescaling. No-op at the default wd=0.
                if wd != 0.0:
                    m_hat = m_hat + wd * p

                # 4) Parameter update: p -= lr * (m_hat + wd * p)
                p.add_(m_hat, alpha=-lr)

        return loss
