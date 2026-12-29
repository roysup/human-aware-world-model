"""DreamerV3 network building blocks in PyTorch.

Reference: embodied/jax/nets.py of DreamerV3 at e3f02248693a79dc8b0ebd62c93683888ddaccfe.

  Linear       nets.py:230-251   x @ kernel + bias; kernel stored as (in, out) as in DV3 (ninjax "kernel")
  BlockLinear  nets.py:254-281   kernel (blocks, in/blocks, out/blocks), einsum '...ki,kio->...ko'
  MLP          nets.py:565-587   [Linear, Norm, act] x layers
  init_dv3_    nets.py:144-197   trunc_normal(-2, 2) * 1.1368 * sqrt(1 / fan) * outscale, biases 0. Fans follow
                                 Initializer.compute_fans: for the 3-D BlockLinear kernel the fan-in is
                                 (in/blocks) * blocks = the FULL input width, not the per-block width.
  act()        nets.py:26-39     'silu' (configs.yaml), 'gelu' = jax.nn.gelu (tanh approximation), ...
  Norm         nets.py:361-409   'rms': rssm/norm.py RMSNorm (eps 1e-4, learnable scale), reused unchanged

All parameters are float32; there is no mixed precision (DV3 computes in bfloat16; see precision.py).
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from rssm.norm import RMSNorm

TN_STD = 0.8796256610342398      # standard deviation of a standard normal truncated to [-2, 2]
WINIT_SCALE = 1.1368             # DV3 Initializer('trunc_normal'): 1.1368 * sqrt(1 / fan) restores unit variance


def act(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if name == "none":
        return lambda x: x
    if name == "silu":
        return F.silu
    if name == "gelu":                      # jax.nn.gelu defaults to approximate=True
        return lambda x: F.gelu(x, approximate="tanh")
    if name == "relu":
        return F.relu
    if name == "tanh":
        return torch.tanh
    if name == "mish":
        return lambda x: x * torch.tanh(F.softplus(x))
    raise NotImplementedError(name)


def norm(impl: str, units: int) -> nn.Module:
    if impl == "rms":
        return RMSNorm(units, eps=1e-4)
    if impl == "none":
        return nn.Identity()
    raise NotImplementedError(impl)


def compute_fans(shape):
    """embodied/jax/nets.py Initializer.compute_fans."""
    shape = tuple(shape)
    if len(shape) == 0:
        return 1, 1
    if len(shape) == 1:
        return 1, shape[0]
    if len(shape) == 2:
        return shape[0], shape[1]
    space = math.prod(shape[:-2])
    return shape[-2] * space, shape[-1] * space


@torch.no_grad()
def trunc_normal_dv3_(t: torch.Tensor, fan: str = "in", scale: float = 1.0, generator=None) -> torch.Tensor:
    """In place: trunc_normal(-2, 2) * 1.1368 * sqrt(1 / fan) * scale (DV3 Initializer('trunc_normal', fan))."""
    fanin, fanout = compute_fans(t.shape)
    f = {"in": fanin, "out": fanout, "avg": (fanin + fanout) / 2, "none": 1}[fan]
    if scale == 0.0:
        return t.zero_()
    if generator is None:
        nn.init.trunc_normal_(t, mean=0.0, std=1.0, a=-2.0, b=2.0)
    else:
        # inverse-CDF sampling with an explicit generator (as nn.init.trunc_normal_, which has no generator argument)
        lo, hi = 0.5 * (1 + math.erf(-2 / math.sqrt(2))), 0.5 * (1 + math.erf(2 / math.sqrt(2)))
        u = torch.rand(t.shape, generator=generator, dtype=torch.float64) * (hi - lo) + lo
        t.copy_((torch.erfinv(2 * u - 1) * math.sqrt(2)).clamp_(-2.0, 2.0).to(t.dtype))
    return t.mul_(WINIT_SCALE * math.sqrt(1.0 / f) * scale)


class Linear(nn.Module):
    """nets.py Linear: x @ kernel + bias, kernel (in, out). winit trunc_normal fan-in (configs.yaml winit
    'trunc_normal_in'), times outscale; bias zeros."""

    def __init__(self, in_features: int, units: int, bias: bool = True, outscale: float = 1.0, fan: str = "in"):
        super().__init__()
        self.in_features, self.units, self.outscale, self.fan = in_features, units, outscale, fan
        self.kernel = nn.Parameter(torch.empty(in_features, units))
        self.bias = nn.Parameter(torch.zeros(units)) if bias else None
        self.reset_parameters()

    def reset_parameters(self, generator=None):
        trunc_normal_dv3_(self.kernel.data, self.fan, self.outscale, generator)
        if self.bias is not None:
            self.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.kernel
        return y + self.bias if self.bias is not None else y


class BlockLinear(nn.Module):
    """nets.py BlockLinear: the input is split into `blocks` groups; group k is mapped by kernel[k] only."""

    def __init__(self, in_features: int, units: int, blocks: int, bias: bool = True, outscale: float = 1.0,
                 fan: str = "in"):
        super().__init__()
        if not (blocks <= units and units % blocks == 0 and in_features % blocks == 0):
            raise ValueError((in_features, units, blocks))
        self.in_features, self.units, self.blocks, self.outscale, self.fan = in_features, units, blocks, outscale, fan
        self.kernel = nn.Parameter(torch.empty(blocks, in_features // blocks, units // blocks))
        self.bias = nn.Parameter(torch.zeros(units)) if bias else None
        self.reset_parameters()

    def reset_parameters(self, generator=None):
        trunc_normal_dv3_(self.kernel.data, self.fan, self.outscale, generator)   # fan-in = in_features
        if self.bias is not None:
            self.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x = x.reshape(*lead, self.blocks, self.in_features // self.blocks)
        y = torch.einsum("...ki,kio->...ko", x, self.kernel).reshape(*lead, self.units)
        return y + self.bias if self.bias is not None else y


class MLP(nn.Module):
    """nets.py MLP: layers x (Linear, Norm, act); names linear{i} / norm{i} as in DV3."""

    def __init__(self, in_features: int, layers: int, units: int, act_name: str = "silu", norm_impl: str = "rms"):
        super().__init__()
        self.layers, self.units = layers, units
        self._act = act(act_name)
        for i in range(layers):
            self.add_module(f"linear{i}", Linear(in_features if i == 0 else units, units))
            self.add_module(f"norm{i}", norm(norm_impl, units))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        for i in range(self.layers):
            x = self._act(getattr(self, f"norm{i}")(getattr(self, f"linear{i}")(x)))
        return x.reshape(*shape, x.shape[-1])


@torch.no_grad()
def init_dv3_(module: nn.Module, generator=None) -> nn.Module:
    """Re-initialise every Linear / BlockLinear of `module` with DV3's rule (own outscale and fan); norms to scale 1."""
    for m in module.modules():
        if isinstance(m, (Linear, BlockLinear)):
            m.reset_parameters(generator)
        elif isinstance(m, RMSNorm):
            m.weight.fill_(1.0)
    return module


def load_dv3_params(module: nn.Module, params: dict, prefix: str) -> list:
    """Copy ninjax parameters ('<prefix>/<layer>/kernel|bias|scale', NumPy) into the matching torch parameters.
    Returns the list of torch parameter names that were set; raises on any shape mismatch or missing entry."""
    own = dict(module.named_parameters())
    used = []
    for name, p in own.items():
        layer, leaf = name.rsplit(".", 1)
        key = f"{prefix}/{layer.replace('.', '/')}/" + {"kernel": "kernel", "bias": "bias", "weight": "scale"}[leaf]
        if key not in params:
            raise KeyError(f"{key} missing for {name}")
        v = torch.as_tensor(params[key], dtype=torch.float32)
        if tuple(v.shape) != tuple(p.shape):
            raise ValueError(f"{key}: {tuple(v.shape)} vs {name}: {tuple(p.shape)}")
        with torch.no_grad():
            p.copy_(v)
        used.append(name)
    extra = [k for k in params if k.startswith(prefix + "/") and
             k[len(prefix) + 1:].rsplit("/", 1)[0].replace("/", ".") not in {n.rsplit(".", 1)[0] for n in own}]
    if extra:
        raise KeyError(f"golden parameters without a torch counterpart: {extra}")
    return used
