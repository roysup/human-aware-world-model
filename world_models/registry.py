"""Public model names, released configurations and run helpers used by train.py and evaluate.py.

Each public model name maps to its configs/ directory and to the internal model identifier that the trainer's
--model flag takes and that every checkpoint records (wm_config["model"]). The internal identifiers are kept
unchanged so that existing checkpoints load; the public names are the ones used in the paper.

    WM                       wmdv3       world_models/wm.py
    HAWM                     hawm        world_models/hawm.py
    HAWM-Coupled             hawmmod     world_models/coupled.py            (shared code: world_models/split_recurrent.py)
    HAWM-Decoupled           hawmind     world_models/decoupled.py          (shared code: world_models/split_recurrent.py)
    HAWM-Separated           hawmindsep  world_models/separated.py
    HAWM-Coupled-Separated   hawmmodsep  world_models/coupled_separated.py  (supplementary variant)
    PPO-BC                   --          ppo_bc/
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAYOUTS = ("cramped_room", "coordination_ring", "counter_circuit_o_1order")
SEEDS = (9456, 1887, 5578, 5987, 516)

# public name -> (configs/ directory, internal --model identifier)
MODELS = {
    "WM": ("wm", "wmdv3"),
    "HAWM": ("hawm", "hawm"),
    "HAWM-Coupled": ("hawm_coupled", "hawmmod"),
    "HAWM-Decoupled": ("hawm_decoupled", "hawmind"),
    "HAWM-Separated": ("hawm_separated", "hawmindsep"),
    "HAWM-Coupled-Separated": ("hawm_coupled_separated", "hawmmodsep"),   # supplementary variant
}
PPO_BC = "PPO-BC"
INTERNAL_TO_PUBLIC = {internal: public for public, (_, internal) in MODELS.items()}

TRAINER_MODULE = "world_models.core.training"
EVALUATOR_MODULE = "world_models.core.final_evaluation"
PPO_BC_TRAINER_MODULE = "ppo_bc.train"


def resolve_model(name: str) -> str:
    """Public model name (case-insensitive; '_' and '-' interchangeable) or internal identifier -> public name."""
    if name in INTERNAL_TO_PUBLIC:
        return INTERNAL_TO_PUBLIC[name]
    key = name.strip().lower().replace("_", "-")
    for pub in list(MODELS) + [PPO_BC]:
        if pub.lower() == key:
            return pub
    raise SystemExit(f"unknown model {name!r}; choose one of {list(MODELS) + [PPO_BC]}")


def load_config(model: str, layout: str) -> dict:
    if layout not in LAYOUTS:
        raise SystemExit(f"--layout must be one of {LAYOUTS}")
    d = MODELS[model][0] if model in MODELS else "ppo_bc"
    path = os.path.join(ROOT, "configs", d, f"{layout}.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def reexec_with_deterministic_env() -> None:
    """Strict determinism requires PYTHONHASHSEED=0 when the interpreter starts (world_models/core/determinism.py).
    If it is not set, restart this script once with PYTHONHASHSEED=0 and CUBLAS_WORKSPACE_CONFIG=:4096:8."""
    if os.environ.get("PYTHONHASHSEED") == "0":
        return
    env = dict(os.environ, PYTHONHASHSEED="0")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import subprocess
    sys.exit(subprocess.call([sys.executable] + sys.argv, env=env))


def prepare_imports() -> None:
    """Run from the repository root so the packages and the relative partner paths resolve."""
    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
