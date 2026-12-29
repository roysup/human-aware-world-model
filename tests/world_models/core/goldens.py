"""Access to the DreamerV3 golden references (official DreamerV3 code at commit e3f0224, eager mode) for the PyTorch port.

The files in tests/world_models/core/golden/ are byte copies of <case>.npz files of the reference harness's eager golden set
(and init_stats_12m.json); MANIFEST.json is the harness's manifest of that set (SHA-256 per file). verify() checks
every copied file against it before use.

Tolerances: forward |torch - golden| <= 1e-5 + 1e-4 |golden| elementwise; gradients
max |torch - golden| <= 1e-4 * max |golden| per tensor, and a golden gradient that is exactly zero must be exactly
zero in torch.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Tuple

import numpy as np
import torch

GOLDEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden")   # tests/world_models/core/golden
FWD_ATOL, FWD_RTOL, GRAD_RTOL = 1e-5, 1e-4, 1e-4
# RSSM_KW of the harness (cases.py:58): the golden sizes
SMALL = dict(deter=64, hidden=16, stoch=4, classes=4, act="silu", norm="rms", unimix=0.01, outscale=1.0,
             imglayers=2, obslayers=1, dynlayers=1, absolute=False, blocks=4)
NTOK = 24


def manifest() -> Dict:
    with open(os.path.join(GOLDEN_DIR, "MANIFEST.json"), encoding="utf-8") as f:
        return json.load(f)


def verify(case: str) -> None:
    m = manifest()
    entry = m["cases"][case]
    path = os.path.join(GOLDEN_DIR, entry["file"])
    with open(path, "rb") as f:
        h = hashlib.sha256(f.read()).hexdigest()
    if h != entry["sha256"]:
        raise ValueError(f"golden {entry['file']}: sha256 {h} != manifest {entry['sha256']}")


def load(case: str) -> Dict[str, np.ndarray]:
    verify(case)
    with np.load(os.path.join(GOLDEN_DIR, f"{case}.npz")) as z:
        return {k: z[k] for k in z.files}


def params(d: Dict[str, np.ndarray], prefix: str = "") -> Dict[str, np.ndarray]:
    return {k[len("param."):]: v for k, v in d.items() if k.startswith("param." + prefix)}


def t(x, requires_grad: bool = False) -> torch.Tensor:
    y = torch.as_tensor(np.asarray(x))
    if y.dtype == torch.float64:
        y = y.float()
    return y.clone().requires_grad_(requires_grad) if requires_grad else y.clone()


def cmp_fwd(name: str, got: torch.Tensor, gold: np.ndarray) -> Tuple[bool, str]:
    g = np.asarray(gold, np.float64)
    x = got.detach().double().numpy()
    if x.shape != g.shape:
        return False, f"{name}: shape {x.shape} != {g.shape}"
    excess = np.abs(x - g) - (FWD_ATOL + FWD_RTOL * np.abs(g))
    worst = float(np.abs(x - g).max()) if x.size else 0.0
    ok = bool((excess <= 0).all())
    return ok, f"{name}: max |d| {worst:.3g} ({'ok' if ok else 'FAIL'})"


def cmp_grad(name: str, got, gold: np.ndarray) -> Tuple[bool, str]:
    g = np.asarray(gold, np.float64)
    x = np.zeros_like(g) if got is None else got.detach().double().numpy()
    if x.shape != g.shape:
        return False, f"{name}: shape {x.shape} != {g.shape}"
    scale = float(np.abs(g).max())
    d = float(np.abs(x - g).max())
    if scale == 0.0:
        ok = float(np.abs(x).max()) == 0.0
        return ok, f"{name}: golden exactly 0, torch max |g| {float(np.abs(x).max()):.3g} ({'ok' if ok else 'FAIL'})"
    ok = d <= GRAD_RTOL * scale
    return ok, f"{name}: max |d| / max |g| = {d / scale:.3g} ({'ok' if ok else 'FAIL'})"


def onehot_index(stoch: np.ndarray) -> torch.Tensor:
    """Class indices of golden one-hot samples (teacher forcing)."""
    s = np.asarray(stoch)
    if not (np.isin(s, (0.0, 1.0)).all() and (s.sum(-1) == 1).all()):
        raise ValueError("golden samples are not exactly one-hot")
    return torch.as_tensor(s.argmax(-1))
