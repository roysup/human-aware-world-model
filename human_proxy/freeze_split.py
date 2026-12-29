"""Freeze the paper's exact BC / H_proxy split of one layout (Carroll et al. 2019).

Default layout cramped_room (its frozen files keep their original names); --layout
selects any of Carroll's five layouts (carroll.layouts). The procedure is the same for
every layout; only the reward filter (Carroll's min_hh_rew_per_scenario) and the modern
trial-id offset differ.

Authoritative membership comes from the ORIGINAL 2019 repo:
    human_aware_rl/data/human/anonymized/clean_train_trials.pkl  -> BC_train games
    human_aware_rl/data/human/anonymized/clean_test_trials.pkl   -> H_proxy games
These were produced by `Human-Human data wrangling (Anonymized).ipynb`
(reward filter >= 220 on cramped_room, session-level split, seed 1884). This
script re-derives that split from the raw CSV and asserts it matches.

States are taken in MODERN overcooked_ai format (so the live modern env and the
training data share one featurizer). Each paper game is matched to its modern
trial (trial_id = 5 * session) and checked timestep by timestep: identical
joint actions, player positions/orientations/held objects, and world objects
(soup ingredients and cook time clipped to 20, as the 2019 converter does).

Outputs (never regenerate unless the manifest check fails):
    human_proxy/data/cramped_room_2019_paper_split.jsonl.gz
        one JSON line per joint timestep: [split, session, trial_id, t, state_json, a0, a1]
        (plain text, so it loads under any numpy / pandas version)
    human_proxy/data/cramped_room_2019_paper_split.manifest.json
        per-game length / reward / sha256 of actions and states, file sha256

Usage:
    python -m human_proxy.freeze_split            # build + verify + write
    python -m human_proxy.freeze_split --check    # verify existing files only
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import random
import sys

import numpy as np
import pandas as pd

from . import paths

LAYOUT = "cramped_room"   # default; human-data layout name (see carroll.layouts.CarrollLayout.human_data)
MIN_REWARD = 220          # min_hh_rew_per_scenario("cramped_room", clip_400=False)
# Modern overcooked_ai 2019_hh_trials_all: trial_id = 5 * session + offset, offset by layout
# (verified game by game below: identical joint actions and states).
MODERN_TRIAL_OFFSET = {"cramped_room": 0, "asymmetric_advantages": 1, "coordination_ring": 2,
                       "random3": 3, "random0": 4}
SPLIT_SEED = 1884         # set_global_seed(1884) in the 2019 notebook
SOUP_COOK_TIME = 20       # 2019 mdp.soup_cooking_time; converter clips to this

# SHA-256 of an equivalent pandas-pickle encoding of the Cramped Room frozen split (same per-game
# hashes, same content_sha256 as the gzip JSON lines file). Model metadata whose "frozen_data_sha256"
# is this hash refers to the same dataset.
LEGACY_PICKLE_SHA = "58c3af42ebb76946c4b756c58efe79154227057369d7912fc8508a9863b3cd2e"

# 6-way action index, identical in 2019 and modern overcooked_ai:
# Action.ALL_ACTIONS = [NORTH, SOUTH, EAST, WEST, STAY, INTERACT]
_ACTION_INDEX = {(0, -1): 0, (0, 1): 1, (1, 0): 2, (-1, 0): 3, (0, 0): 4, "interact": 5}


def _action_to_index(a) -> int:
    if isinstance(a, str):
        assert a.lower() == "interact", a
        return 5
    return _ACTION_INDEX[(int(a[0]), int(a[1]))]


def _parse_joint(ja):
    if isinstance(ja, str):
        ja = json.loads(ja.replace("'", '"'))
    return tuple(_action_to_index(a) for a in ja)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------
# State equivalence (old 2019 dict-repr  vs  modern JSON)
# --------------------------------------------------------------------------
def _norm_old_state(s_str):
    s = ast.literal_eval(s_str) if isinstance(s_str, str) else s_str
    players = []
    for p in s["players"]:
        held = p.get("held_object")
        players.append((tuple(p["position"]), tuple(p["orientation"]),
                        None if held is None else held["name"]))
    objs = {}
    for o in s["objects"].values():
        if "state" in o:
            _, n, cook = o["state"]
            objs[tuple(o["position"])] = (o["name"], int(n), int(min(cook, SOUP_COOK_TIME)))
        else:
            objs[tuple(o["position"])] = (o["name"], None, None)
    return tuple(players), objs


def _norm_modern_state(s_str):
    s = json.loads(s_str)
    players = []
    for p in s["players"]:
        held = p.get("held_object")
        players.append((tuple(p["position"]), tuple(p["orientation"]),
                        None if held is None else held["name"]))
    objs = {}
    for o in s["objects"]:
        if o["name"] == "soup":
            n = len(o["_ingredients"])
            tick = o.get("cooking_tick", o.get("_cooking_tick", -1))
            cook = 0 if tick is None or tick < 0 else int(tick)
            objs[tuple(o["position"])] = ("soup", n, int(min(cook, SOUP_COOK_TIME)))
        else:
            objs[tuple(o["position"])] = (o["name"], None, None)
    return tuple(players), objs


# --------------------------------------------------------------------------
# Re-derive the paper split from the raw CSV (mirrors the 2019 notebook)
# --------------------------------------------------------------------------
_MIN_REW_ALL = {"cramped_room": 220, "asymmetric_advantages": 280,
                "coordination_ring": 150, "random0": 160, "random3": 180}


def rederive_paper_split(raw_csv: str, layout: str = LAYOUT):
    d = pd.read_csv(raw_csv)
    m = d[d["is_leader"]].copy()
    m["reward_norm"] = np.where(m["reward"] != 0.0, m["reward"] * 4.0, 0.0)
    m = m.join(m.groupby(["workerid_num", "round_num", "layout_name"])["reward_norm"].sum(),
               on=["workerid_num", "round_num", "layout_name"], rsuffix="_total")
    parts = [m[(m.layout_name == L) & (m.reward_norm_total >= _MIN_REW_ALL[L])]
             for L in np.unique(m.layout_name)]
    clean = pd.concat(parts)
    random.seed(SPLIT_SEED)
    np.random.seed(SPLIT_SEED)
    out = {}
    for L in np.unique(clean.layout_name):       # same layout order as the notebook
        t = clean[clean.layout_name == L]
        w = list(t.drop_duplicates("workerid_num")["workerid_num"])
        random.shuffle(w)
        mid = int(np.ceil(len(w) / 2))
        out[L] = (sorted(int(x) for x in w[:mid]), sorted(int(x) for x in w[mid:]))
    return out[layout]


# --------------------------------------------------------------------------
def build(harl_data: str, modern_all: str, layout: str = LAYOUT):
    """layout: human-data layout name (cramped_room, asymmetric_advantages, coordination_ring,
    random0, random3)."""
    old_tr = pd.read_pickle(os.path.join(harl_data, "clean_train_trials.pkl"))
    old_te = pd.read_pickle(os.path.join(harl_data, "clean_test_trials.pkl"))
    old_tr = old_tr[old_tr.layout_name == layout]
    old_te = old_te[old_te.layout_name == layout]
    train_sessions = sorted(int(x) for x in old_tr.workerid_num.unique())
    proxy_sessions = sorted(int(x) for x in old_te.workerid_num.unique())
    if layout == "cramped_room":
        assert len(train_sessions) == 8 and len(proxy_sessions) == 8, (train_sessions, proxy_sessions)
    assert train_sessions and proxy_sessions and not set(train_sessions) & set(proxy_sessions)

    re_tr, re_te = rederive_paper_split(os.path.join(harl_data, "trials_hh.csv"), layout)
    assert re_tr == train_sessions and re_te == proxy_sessions, \
        f"raw re-derivation {re_tr}/{re_te} != released {train_sessions}/{proxy_sessions}"
    print(f"[freeze] paper split re-derived from raw CSV: train={train_sessions} proxy={proxy_sessions}")

    modern = pd.read_pickle(modern_all)
    modern = modern[modern.layout_name == layout]

    rows, games = [], []
    for split, old_df, sessions in (("bc_train", old_tr, train_sessions),
                                    ("h_proxy", old_te, proxy_sessions)):
        for sess in sessions:
            og = old_df[old_df.workerid_num == sess].sort_values("cur_gameloop")
            trial_id = 5 * sess + MODERN_TRIAL_OFFSET[layout]
            mg = modern[modern.trial_id == trial_id].sort_values("cur_gameloop")
            assert len(og) == len(mg), (sess, len(og), len(mg))
            a_old = [_parse_joint(x) for x in og.joint_action]
            a_new = [_parse_joint(x) for x in mg.joint_action]
            assert a_old == a_new, f"joint actions differ for session {sess}"
            for t, (so, sn) in enumerate(zip(og.state, mg.state)):
                po, oo = _norm_old_state(so)
                pn, on = _norm_modern_state(sn)
                assert po == pn, f"players differ: session {sess} t={t}\n{po}\n{pn}"
                assert oo == on, f"objects differ: session {sess} t={t}\n{oo}\n{on}"
            reward = float(og.reward_norm_total.iloc[0])
            states = list(mg.state)
            games.append({
                "split": split, "session": sess, "modern_trial_id": trial_id,
                "length": len(og), "reward_20_per_soup": reward,
                "sha256_joint_actions": _sha(a_old),
                "sha256_modern_states": _sha(states),
            })
            for t, (s, (a0, a1)) in enumerate(zip(states, a_old)):
                rows.append((split, sess, trial_id, t, s, a0, a1))
            print(f"[freeze] {split:8s} session {sess:2d} -> trial {trial_id:3d}  "
                  f"len {len(og)}  reward {reward:.0f}  verified")
    df = pd.DataFrame(rows, columns=["split", "session", "trial_id", "t", "state_json", "a0", "a1"])
    return df, games


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_COLUMNS = ["split", "session", "trial_id", "t", "state_json", "a0", "a1"]


def write_frozen(df, path):
    """Gzipped JSON lines: plain text, readable by any numpy/pandas version (no pickle)."""
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        for row in df[_COLUMNS].itertuples(index=False):
            rec = [row.split, int(row.session), int(row.trial_id), int(row.t), row.state_json,
                   int(row.a0), int(row.a1)]
            gz.write((json.dumps(rec, separators=(",", ":")) + "\n").encode())


def read_frozen(path=paths.FROZEN_DATA):
    with gzip.open(path, "rt") as f:
        recs = [json.loads(line) for line in f]
    return pd.DataFrame(recs, columns=_COLUMNS)


def content_sha(games):
    """Format-independent identity of the dataset: hash of every game's action and state hashes."""
    return _sha([[g["split"], g["session"], g["sha256_joint_actions"], g["sha256_modern_states"]]
                 for g in games])


def check(frozen=paths.FROZEN_DATA, manifest=paths.MANIFEST):
    with open(manifest) as f:
        man = json.load(f)
    assert _file_sha(frozen) == man["frozen_data_sha256"], "frozen data file changed"
    assert content_sha(man["games"]) == man["content_sha256"], "manifest game hashes changed"
    df = read_frozen(frozen)
    for g in man["games"]:
        sub = df[df.session == g["session"]].sort_values("t")
        acts = [(int(a0), int(a1)) for a0, a1 in zip(sub.a0, sub.a1)]
        assert len(sub) == g["length"]
        assert _sha(acts) == g["sha256_joint_actions"], g["session"]
        assert _sha(list(sub.state_json)) == g["sha256_modern_states"], g["session"]
        assert (sub.split == g["split"]).all()
    print(f"[freeze] check OK: {len(man['games'])} games, {len(df)} joint timesteps")
    return df, man


def check_layout(layout: str = "cramped_room"):
    """check() for one layout, by modern layout id."""
    return check(paths.frozen_data(layout), paths.manifest(layout))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--harl-data", default=paths.HARL_2019_DATA)
    p.add_argument("--modern-all", default=paths.MODERN_2019_ALL)
    p.add_argument("--layout", default="cramped_room", help="modern layout id (carroll.layouts)")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, paths.REPO_ROOT)
    from carroll.layouts import get_layout
    lay = get_layout(args.layout)
    frozen_path, manifest_path = paths.frozen_data(lay.modern), paths.manifest(lay.modern)
    if args.check:
        check(frozen_path, manifest_path)
        return
    if os.path.exists(manifest_path):
        raise SystemExit(f"{manifest_path} exists: the split is frozen. Use --check.")
    df, games = build(args.harl_data, args.modern_all, lay.human_data)
    os.makedirs(paths.DATA_DIR, exist_ok=True)
    write_frozen(df, frozen_path)
    man = {
        "description": f"Carroll et al. 2019 {lay.modern} BC_train / H_proxy split (paper split, exact).",
        "layout": lay.modern, "layout_2019": lay.layout_2019, "human_data_layout": lay.human_data,
        "source_membership": "human_aware_rl@55c37ae data/human/anonymized/clean_{train,test}_trials.pkl",
        "source_states": f"overcooked_ai cleaned/2019_hh_trials_all.pickle (trial_id = 5*session + "
                         f"{MODERN_TRIAL_OFFSET[lay.human_data]})",
        "filter": f"leader records, reward_norm_total >= {lay.min_hh_reward} (20 per soup, full ~1200-step game)",
        "split_rule": f"session-level, random.shuffle after seed {SPLIT_SEED}, ceil(n/2) train",
        "action_index": "0 N, 1 S, 2 E, 3 W, 4 STAY, 5 INTERACT",
        "frozen_data_file": os.path.basename(frozen_path),
        "frozen_data_format": "gzip JSON lines: [split, session, trial_id, t, state_json, a0, a1]",
        "frozen_data_sha256": _file_sha(frozen_path),
        "content_sha256": content_sha(games),
        **({"legacy_pickle_sha256": LEGACY_PICKLE_SHA} if lay.modern == "cramped_room" else {}),
        "n_joint_timesteps": {s: int((df.split == s).sum()) for s in ("bc_train", "h_proxy")},
        "games": games,
    }
    with open(manifest_path, "w") as f:
        json.dump(man, f, indent=2)
    print(f"[freeze] wrote {frozen_path}\n[freeze] wrote {manifest_path}")
    check(frozen_path, manifest_path)


if __name__ == "__main__":
    sys.exit(main())
