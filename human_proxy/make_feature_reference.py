"""Compute the 2019 reference features with the ORIGINAL pinned featurizer.

Runs the 2019 `OvercookedGridworld.featurize_state` (human_aware_rl's pinned
overcooked_ai submodule, commit 6eaceb0) on the 2019 states of the paper games
of one layout (--layout, default cramped_room), exactly as the 2019 BC pipeline did (`json_state_to_python_state` +
`MediumLevelPlanner(mdp, NO_COUNTERS_PARAMS)`), and stores the result in
human_proxy/data/features_2019_reference.npz.

`features.py` (mode="2019") is then checked against this file on the modern
states of the same games; see `python -m human_proxy.features --verify`.

This script needs the 2019 code importable. It only needs `numpy`, `scipy`,
`tqdm`, `pandas`; `gym` is imported by the 2019 package __init__ but unused
here, so a stub is installed if gym is missing. The reference .npz files are
included in the repository, so the script does not need to be re-run.
"""
from __future__ import annotations

import ast
import os
import sys
import types

import numpy as np
import pandas as pd

from . import paths


def _install_stubs():
    if not hasattr(np, "Inf"):
        np.Inf = np.inf  # 2019 code uses np.Inf (removed in numpy 2)
    try:
        import gym  # noqa: F401
    except ImportError:
        gym = types.ModuleType("gym")
        gym.Env = object
        envs = types.ModuleType("gym.envs")
        reg = types.ModuleType("gym.envs.registration")
        reg.register = lambda *a, **k: None
        sys.modules.update({"gym": gym, "gym.envs": envs, "gym.envs.registration": reg})


def main(harl_overcooked=paths.HARL_2019_OVERCOOKED, harl_data=paths.HARL_2019_DATA,
         layout: str = "cramped_room"):
    """layout: modern layout id; the 2019 layout and the human-data name come from carroll.layouts."""
    sys.path.insert(0, paths.REPO_ROOT)
    from carroll.layouts import get_layout
    lay = get_layout(layout)
    _install_stubs()
    sys.path.insert(0, harl_overcooked)
    from overcooked_ai_py.mdp.overcooked_mdp import (OvercookedGridworld, OvercookedState,
                                                     PlayerState, ObjectState)
    from overcooked_ai_py.planning.planners import MediumLevelPlanner, NO_COUNTERS_PARAMS
    import overcooked_ai_py
    assert os.path.abspath(overcooked_ai_py.__file__).startswith(os.path.abspath(harl_overcooked)), \
        "not importing the pinned 2019 overcooked_ai"

    mdp = OvercookedGridworld.from_layout_name(lay.layout_2019, start_order_list=None)
    mlp = MediumLevelPlanner(mdp, NO_COUNTERS_PARAMS)

    def obj(d):  # copy of 2019 json_obj_to_python_obj_state
        pos = tuple(d["position"])
        st = None
        if "state" in d:
            t, n, c = tuple(d["state"])
            st = (t, n, min(c, mdp.soup_cooking_time))
        return ObjectState(d["name"], pos, st)

    def to_state(s):  # copy of 2019 json_state_to_python_state
        s = ast.literal_eval(s)
        ps = []
        for p in s["players"]:
            ps.append(PlayerState(tuple(p["position"]), tuple(p["orientation"]),
                                  obj(p["held_object"]) if "held_object" in p else None))
        objects = {}
        for o in s["objects"].values():
            os_ = obj(o)
            objects[os_.position] = os_
        return OvercookedState(players=tuple(ps), objects=objects, order_list=None)

    feats, sess_col, t_col = [], [], []
    for fname in ("clean_train_trials.pkl", "clean_test_trials.pkl"):
        df = pd.read_pickle(os.path.join(harl_data, fname))
        df = df[df.layout_name == lay.human_data]
        for sess in sorted(df.workerid_num.unique()):
            g = df[df.workerid_num == sess].sort_values("cur_gameloop")
            for t, s in enumerate(g.state):
                f0, f1 = mdp.featurize_state(to_state(s), mlp)
                feats.append(np.stack([f0, f1]))
                sess_col.append(int(sess))
                t_col.append(t)
            print(f"[ref] session {int(sess):2d}: {len(g)} states, dim {feats[-1].shape[-1]}")
    feats = np.asarray(feats, dtype=np.float32)
    os.makedirs(paths.DATA_DIR, exist_ok=True)
    out = paths.feature_reference(lay.modern)
    np.savez_compressed(out, features=feats, session=np.asarray(sess_col), t=np.asarray(t_col))
    print(f"[ref] wrote {out}  shape {feats.shape}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="cramped_room")
    main(layout=ap.parse_args().layout)
