"""Shared helpers for the public command-line wrappers (train.py, evaluate.py).

The wrappers do not change any training or evaluation logic. They

* map the public model names to the internal model identifiers stored in checkpoints,
* read the exact trainer flags of each reported configuration from configs/<model>/<layout>.json, and
* register the Counter Circuit partner models in memory before the unchanged trainer or evaluator runs.

Counter Circuit: rssm/partners.py and rssm/final_eval.py list counter_circuit_o_1order as a deferred layout without
pinned partner models. In the reported experiments the selected partners were registered in memory at run time, with
the values below; register_counter_circuit_partners() does the same, so the code files themselves stay unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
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

CC = "counter_circuit_o_1order"
CC_MODEL_SET = "carroll_recipe_counter_circuit_o_1order"
CC_BC_TRAIN = {"file": "bc_train_seed6440.npz",
               "sha256": "c83c9e0bdadd61d46379cc028572e892c25e09c12f5c4085da85b110bcb9d4ab"}
CC_H_PROXY = {"file": "h_proxy_seed5415.npz",
              "sha256": "7ab17853cd1205c71d602a4d397c940a23251ac680bc8781920dc6f54f302c70"}
CC_PARK_TILE = (2, 1)


def resolve_model(name: str) -> str:
    """Public model name (case-insensitive; '_' and '-' interchangeable) -> canonical public name."""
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


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reexec_with_deterministic_env() -> None:
    """Strict determinism requires PYTHONHASHSEED=0 when the interpreter starts (rssm/dv3/determinism.py).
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


def register_counter_circuit_partners(eval_pins: bool = False) -> dict:
    """Register the Counter Circuit BC_train (and, for evaluation, H_proxy) models in memory.

    Must run before the trainer, the PPO-BC trainer or the evaluator module is imported. Checks the partner files
    against their SHA-256 and that the unchanged partner-mixture geometry picks the park tile used in the experiments.
    """
    prepare_imports()
    from rssm import partners as P
    bc_path = os.path.join(ROOT, "bc_models", CC_MODEL_SET, CC_BC_TRAIN["file"])
    if _sha256(bc_path) != CC_BC_TRAIN["sha256"]:
        raise SystemExit(f"{bc_path} does not match the expected SHA-256")
    if CC not in P.SELECTED_BC_TRAIN_BY_LAYOUT:
        P.PINNED_MODEL_SET[CC] = CC_MODEL_SET
        P.SELECTED_BC_TRAIN_BY_LAYOUT[CC] = dict(CC_BC_TRAIN)
        P.DEFERRED_LAYOUTS = tuple(x for x in P.DEFERRED_LAYOUTS if x != CC)
    from rssm.partner_mix import Geometry
    from human_proxy.features import make_mdp
    park = tuple(Geometry(make_mdp(CC)).park)
    if park != CC_PARK_TILE:
        raise SystemExit(f"partner-mixture park tile on {CC} is {park}, expected {CC_PARK_TILE}")
    out = {"bc_train": CC_BC_TRAIN["file"], "park_tile": list(park)}
    if eval_pins:
        hp_path = os.path.join(ROOT, "bc_models", CC_MODEL_SET, CC_H_PROXY["file"])
        if _sha256(hp_path) != CC_H_PROXY["sha256"]:
            raise SystemExit(f"{hp_path} does not match the expected SHA-256")
        from rssm import final_eval as F
        F.SELECTED_H_PROXY_BY_LAYOUT.setdefault(CC, dict(CC_H_PROXY))
        out["h_proxy"] = CC_H_PROXY["file"]
    return out
