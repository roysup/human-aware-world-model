"""Shared paths and data loading for the coordination analysis (500k evaluation games with H_proxy).

Data: results/coordination/replays/<model>_<layout>_s<seed>_500k_replays.json.gz (WM and HAWM, 3 layouts, 5 seeds;
conditions h_proxy|P0 and h_proxy|P1, 40 games each). The replay tool is diagnostics/coordination/coord_layout.py; it
imports overcooked.environment from the repository root. overcooked_ai must be importable (pip install, or PYTHONPATH=<overcooked_ai>/src).
"""
import gzip
import hashlib
import json
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
REPLAYS = os.path.join(REPO, "results", "coordination", "replays")
DERIVED = os.path.join(REPO, "results", "coordination", "derived")
OUTPUT = os.path.join(REPO, "analysis", "output")
TOOL_DIR = os.path.join(REPO, "diagnostics", "coordination")

SEEDS = [9456, 1887, 5578, 5987, 516]            # Runs 1-5, in this order
MODELS = ("HAWM", "WM")
LAYOUTS = ("cramped_room", "coordination_ring", "counter_circuit_o_1order")


def load_coord_layout():
    """Import diagnostics/coordination/coord_layout.py with overcooked.environment taken from the repository root."""
    if TOOL_DIR not in sys.path:
        sys.path.insert(0, TOOL_DIR)
    import coord_layout as C
    C.install(REPO)
    return C


def replay_path(replay_dir, model, layout, seed):
    return os.path.join(replay_dir, f"{model}_{layout}_s{seed}_500k_replays.json.gz")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_replay(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def iter_games(replay_dir, files=None):
    """Yield (layout, model, seed, game_row) for every H_proxy game, in the order of the original analysis
    (layout, then model HAWM/WM, then seed, then seat P0/P1, then game index). If `files` is a dict, fill it with
    '<layout>|<model>|<seed>' -> [repo-relative path, sha256]."""
    for lay in LAYOUTS:
        for model in MODELS:
            for s in SEEDS:
                p = replay_path(replay_dir, model, lay, s)
                if files is not None:
                    files[f"{lay}|{model}|{s}"] = [os.path.relpath(p, REPO).replace(os.sep, "/"), sha(p)]
                dd = load_replay(p)
                for seat in (0, 1):
                    for r in dd["conditions"][f"h_proxy|P{seat}"]["episodes"]:
                        yield lay, model, s, r
