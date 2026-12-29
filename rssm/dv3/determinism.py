"""Determinism policy of the dv3 trainer (optional strict GPU determinism, applied by the trainer itself).

Two modes, chosen by rssm.dv3.train --deterministic and recorded in every run's config.json, checkpoint and resume.pt:

  default   the GPU kernels PyTorch chooses. Nothing is changed; the read-back values are recorded. GPU runs in this
            mode are not bitwise reproducible.
  strict    before CUDA is initialised: CUBLAS_WORKSPACE_CONFIG=:4096:8 (deterministic cuBLAS workspaces),
            torch.use_deterministic_algorithms(True) (an operation without a deterministic implementation raises),
            torch.backends.cudnn.deterministic = True, torch.backends.cudnn.benchmark = False; PYTHONHASHSEED must be
            "0" in the environment the interpreter started with (hash randomisation cannot be changed afterwards: the
            launcher sets it). Fresh WM and HAWM runs in this mode were measured to be bitwise identical, at
            about 2.2x the time per update of the default mode on a consumer GPU.

The settings change GPU kernels, so a strict run's numbers differ from a default run's at rounding level from the first
updates. A run never changes mode: resuming under the other mode is refused, and a
strict run is resumed only on the same software / GPU stack (runtime_environment: torch, CUDA, cuDNN, GPU, driver),
because bitwise identity holds only on one stack.

  apply_determinism(strict)   sets (strict) or reads (default) the settings; returns the record (refuses if CUDA is
                              already initialised or PYTHONHASHSEED is not "0" in strict mode)
  determinism_record()        the settings as torch / the environment report them
  check_determinism(mode)     raises RuntimeError if the read-back settings no longer match the mode
  runtime_environment()       Python, NumPy, torch, CUDA, cuDNN, GPU name and capability, NVIDIA driver, platform
"""
from __future__ import annotations

import os
import platform
import subprocess
import sys
from typing import Dict, Optional

import torch

CUBLAS_WORKSPACE = ":4096:8"
STRICT_SETTINGS: Dict[str, object] = {"use_deterministic_algorithms": True, "cudnn.deterministic": True,
                                      "cudnn.benchmark": False, "CUBLAS_WORKSPACE_CONFIG": CUBLAS_WORKSPACE,
                                      "PYTHONHASHSEED": "0"}
MODES = ("default", "strict")


def determinism_record(mode: Optional[str] = None) -> Dict[str, object]:
    rec = {"use_deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
           "cudnn.deterministic": bool(torch.backends.cudnn.deterministic),
           "cudnn.benchmark": bool(torch.backends.cudnn.benchmark),
           "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
           "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
           "hash_randomization": int(sys.flags.hash_randomization)}
    if mode is not None:
        rec = {"mode": mode, **rec}
    return rec


def check_determinism(mode: str) -> Dict[str, object]:
    rec = determinism_record(mode)
    if mode == "strict":
        bad = {k: rec[k] for k, v in STRICT_SETTINGS.items() if rec[k] != v}
        if bad:
            raise RuntimeError(f"[dv3] strict determinism required ({STRICT_SETTINGS}), but found {bad}")
    elif rec["use_deterministic_algorithms"] or rec["cudnn.deterministic"]:
        raise RuntimeError(f"[dv3] default mode, but deterministic settings are active: {rec}")
    return rec


def apply_determinism(strict: bool) -> Dict[str, object]:
    if not strict:
        return check_determinism("default")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("[dv3] FATAL: --deterministic needs PYTHONHASHSEED=0 in the environment the interpreter "
                         "starts with (scripts/run_carroll_experiment.py --deterministic sets it; directly: set "
                         "PYTHONHASHSEED=0 before starting Python)")
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        raise SystemExit("[dv3] FATAL: --deterministic must be applied before CUDA is initialised")
    cur = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if cur not in (None, CUBLAS_WORKSPACE):
        raise SystemExit(f"[dv3] FATAL: CUBLAS_WORKSPACE_CONFIG={cur!r} is set; strict mode uses {CUBLAS_WORKSPACE!r}")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return check_determinism("strict")


def _nvidia_driver() -> Optional[str]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def runtime_environment(device: Optional[torch.device] = None) -> Dict[str, object]:
    import numpy
    cuda = device is not None and device.type == "cuda"
    env = {"python": platform.python_version(), "platform": platform.platform(), "numpy": numpy.__version__,
           "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
           "device": str(device) if device is not None else None,
           "gpu": torch.cuda.get_device_name(device) if cuda else None,
           "gpu_capability": list(torch.cuda.get_device_capability(device)) if cuda else None,
           "nvidia_driver": _nvidia_driver() if cuda else None}
    try:
        import importlib.metadata as md
        env["overcooked_ai"] = md.version("overcooked_ai")
    except Exception:
        env["overcooked_ai"] = None
    return env


# keys of runtime_environment that must be equal to resume a strict run (bitwise identity holds on one stack only)
STACK_KEYS = ("python", "numpy", "torch", "torch_cuda", "cudnn", "device", "gpu", "gpu_capability", "nvidia_driver",
              "overcooked_ai")
