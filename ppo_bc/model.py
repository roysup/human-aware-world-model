"""Carroll's PPO network and optimizer, in PyTorch.

Network: baselines_utils.conv_network_fn ("conv_and_mlp", human_aware_rl/baselines_utils.py:96-145)
inside baselines' build_policy / PolicyWithValue (baselines/common/policies.py):
    conv_initial  25 filters 5x5, padding "same", leaky_relu
    conv_0        25 filters 3x3, padding "same", leaky_relu
    conv_1        25 filters 3x3, padding "valid", leaky_relu       (NUM_CONV_LAYERS = 3)
    flatten -> 3 x dense 64, leaky_relu                               (NUM_HIDDEN_LAYERS, SIZE_HIDDEN_LAYERS)
    pi: linear 64 -> 6, orthogonal init scale 0.01 (policies.py:49)
    vf: linear 64 -> 1, orthogonal init scale 1.0 (policies.py:68); one shared trunk (value_network=None)
tf.nn.leaky_relu has slope 0.2; tf.layers conv2d/dense use Glorot-uniform kernels and zero
biases. The released cramped_room model (data/web_models/ppo_bc_test_simple_seed4467) has
exactly this structure: conv kernels [5,5,20,25], [3,3,25,25] x2, dense [150,64], [64,64] x2,
pi [64,6] -- 42,199 policy parameters (the export also lists a 2-value flatten shape
constant), +65 for the value head (not exported).

Input: a lossless encoding of the learner's seat, as (C, W, H) with (W, H) = mdp.shape; C = 20 for
Carroll's encoding, 26 for the modern encoding (the 2019 code feeds (W, H, 20) to an NHWC conv; same
spatial layout).

Optimizer: tf.train.AdamOptimizer(learning_rate, epsilon=1e-5) (ppo2/model.py), whose update is
    lr_t = lr * sqrt(1 - b2^t) / (1 - b1^t);   p -= lr_t * m / (sqrt(v) + eps)
(epsilon added to the un-corrected sqrt(v); torch.optim.Adam adds it to the corrected one).
Gradient clipping: tf.clip_by_global_norm(grads, MAX_GRAD_NORM).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

LEAKY_SLOPE = 0.2           # tf.nn.leaky_relu default alpha


class CarrollPPONet(nn.Module):
    def __init__(self, in_channels: int = 20, width: int = 5, height: int = 4, num_actions: int = 6,
                 num_filters: int = 25, num_convs: int = 3, hidden: int = 64, num_hidden: int = 3):
        super().__init__()
        assert num_convs >= 2
        convs = [nn.Conv2d(in_channels, num_filters, 5, padding=2)]              # conv_initial, "same"
        for i in range(num_convs - 1):
            same = i < num_convs - 2
            convs.append(nn.Conv2d(num_filters, num_filters, 3, padding=1 if same else 0))
        self.convs = nn.ModuleList(convs)
        flat = num_filters * (width - 2) * (height - 2)
        dims = [flat] + [hidden] * num_hidden
        self.dense = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_hidden)])
        self.pi = nn.Linear(hidden, num_actions)
        self.vf = nn.Linear(hidden, 1)
        self.in_shape = (in_channels, width, height)
        for m in list(self.convs) + list(self.dense):
            nn.init.xavier_uniform_(m.weight)             # Glorot uniform (tf.layers default)
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.pi.weight, gain=0.01)    # baselines fc(init_scale=0.01)
        nn.init.zeros_(self.pi.bias)
        nn.init.orthogonal_(self.vf.weight, gain=1.0)     # baselines fc(init_scale=1.0)
        nn.init.zeros_(self.vf.bias)

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        for c in self.convs:
            x = F.leaky_relu(c(x), LEAKY_SLOPE)
        x = torch.flatten(x, 1)
        for d in self.dense:
            x = F.leaky_relu(d(x), LEAKY_SLOPE)
        return x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.latent(x)
        return self.pi(h), self.vf(h)[:, 0]

    @torch.no_grad()
    def step(self, x: torch.Tensor):
        """Sample actions (baselines act_model.step): actions, values, neglogp."""
        logits, v = self(x)
        a = torch.distributions.Categorical(logits=logits).sample()
        neglogp = F.cross_entropy(logits, a, reduction="none")
        return a, v, neglogp


def neglogp_entropy(logits: torch.Tensor, actions: torch.Tensor):
    logp = F.log_softmax(logits, dim=-1)
    neglogp = -logp.gather(1, actions[:, None])[:, 0]
    entropy = -(logp.exp() * logp).sum(-1)
    return neglogp, entropy


class TFAdam:
    """tf.train.AdamOptimizer semantics (epsilon on the un-corrected second moment)."""

    def __init__(self, params, eps: float = 1e-5, beta1: float = 0.9, beta2: float = 0.999):
        self.params: List[nn.Parameter] = list(params)
        self.eps, self.b1, self.b2 = eps, beta1, beta2
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self, lr: float) -> None:
        self.t += 1
        lr_t = lr * math.sqrt(1 - self.b2 ** self.t) / (1 - self.b1 ** self.t)
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            p.sub_(lr_t * m / (v.sqrt() + self.eps))

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def state_dict(self) -> Dict:
        return {"t": self.t, "m": [x.clone() for x in self.m], "v": [x.clone() for x in self.v],
                "eps": self.eps, "b1": self.b1, "b2": self.b2}

    def load_state_dict(self, d: Dict) -> None:
        self.t = int(d["t"])
        for dst, src in zip(self.m, d["m"]):
            dst.copy_(src)
        for dst, src in zip(self.v, d["v"]):
            dst.copy_(src)


@torch.no_grad()
def clip_by_global_norm_(params, clip_norm: float) -> float:
    """tf.clip_by_global_norm: g *= clip_norm / max(global_norm, clip_norm). Returns the norm."""
    grads = [p.grad for p in params if p.grad is not None]
    norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
    scale = clip_norm / max(float(norm), clip_norm)
    if scale < 1.0:
        for g in grads:
            g.mul_(scale)
    return float(norm)
