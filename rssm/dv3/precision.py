"""Numerics policy of the DreamerV3-aligned model: strict float32, TF32 disabled, for the dv3 training and evaluation
paths, including resumed runs.

The dv3 model computes in float32 (DreamerV3's configs.yaml:74 uses compute_dtype bfloat16, so float32 is a
documented deviation of equal or better precision). PyTorch may instead use TF32 (10-bit mantissa) on Ampere and later
GPUs: its defaults (torch 2.5.1) leave TF32 on for cuDNN convolutions (torch.backends.cudnn.allow_tf32 = True)
and off for matrix products (torch.backends.cuda.matmul.allow_tf32 = False; float32_matmul_precision "highest"). GPU
results matched the reference (golden) outputs within tolerance only with both off. STRICT_FLOAT32 is that setting.

  apply_strict_float32()   sets all three, checks them (check_strict_float32) and returns precision_record(). The flags
                           are process-global; the dv3 trainer (rssm/dv3/train.py main, fresh and resumed) and the dv3
                           loaders and evaluation adapter (rssm/dv3/state.py) call it. Non-dv3 code never does.
  precision_record()       the values read back from torch, plus the environment variables that can override them.
  check_strict_float32()   raises RuntimeError if any read-back value differs from STRICT_FLOAT32. The read-back is
                           what torch uses. TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 differs by version: in torch 1.12 it
                           forces TF32 for matrix products whatever the setting (Context::allowTF32CuBLAS ORs it in), so
                           apply_strict_float32() refuses; in torch 2.5.1 (the training interpreter) it only sets
                           the initial float32_matmul_precision to "high" (aten/src/ATen/Context.h), which
                           apply_strict_float32() overrides with "highest": strict float32 is then in force and read back.

The flags do not change CPU arithmetic. They are not a determinism setting: GPU results stay non-bitwise-reproducible
(see determinism.py).
"""
from __future__ import annotations

import os
from typing import Dict

import torch

STRICT_FLOAT32: Dict[str, object] = {
    "cuda.matmul.allow_tf32": False,
    "cudnn.allow_tf32": False,
    "float32_matmul_precision": "highest",
}
# Recorded in the run configuration (rssm/dv3/train.py run_config): float32 compute with STRICT_FLOAT32.
PRECISION_CONFIG: Dict[str, object] = {"dtype": "float32", "tf32": "disabled", **STRICT_FLOAT32}
OVERRIDE_ENV = ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE")


def precision_record() -> Dict[str, object]:
    """The current settings as torch reports them, and any overriding environment variables."""
    return {"cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "float32_matmul_precision": str(torch.get_float32_matmul_precision()),
            "env": {k: os.environ.get(k) for k in OVERRIDE_ENV}}


def check_strict_float32() -> Dict[str, object]:
    """Raise RuntimeError unless every setting equals STRICT_FLOAT32; return the record."""
    rec = precision_record()
    bad = {k: rec[k] for k, v in STRICT_FLOAT32.items() if rec[k] != v}
    if bad:
        raise RuntimeError(f"[dv3] strict float32 required (TF32 disabled; {STRICT_FLOAT32}), but torch reports {bad}"
                           f" (environment {rec['env']})")
    return rec


def apply_strict_float32() -> Dict[str, object]:
    """Set STRICT_FLOAT32 (idempotent), check it and return the record."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return check_strict_float32()
