"""Review material for the MANUAL choice of BC_train / H_proxy.

Nothing here selects, ranks for selection, or pins a model. It only describes the Carroll-recipe
candidates (bc_models/carroll_recipe_<layout>/) so that the pair can be chosen by hand, as Carroll did.
Everything is computed from the human models themselves (100-game self-play of every candidate; the
40-game evaluation of a chosen pair); no PPO_BC, WM or HAWM result is used.

    python -m human_proxy.review_candidates selfplay --layout cramped_room          # all 10, resumable
    python -m human_proxy.review_candidates paireval --layout cramped_room --pair 1965 5415   # a chosen pair
    python -m human_proxy.review_candidates build                                   # HTML + SUMMARY.md

Evaluation counts (Carroll's released protocol, retained exactly): 100 self-play games per candidate for the
manual choice (bc_experiments.py:105-108, seed 64); 40 games per condition for a chosen pair (NB cell 14, seed 8).
All 25 BC_train x H_proxy pairings of a layout are eligible; same-seed pairs share their initial weights
(RNG scheme seed_only_v1, a documented deviation from Carroll's implementation), which is reported, not used
to exclude anything.

selfplay   replays each candidate's stored 100-game self-play (human_proxy.eval_bc: eval seed 64, one
           agent per seat with its own RNG stream per (model, seat, game)) EXACTLY -- every game's
           return, action counts and unstuck triggers must equal the stored record, or the run stops --
           and adds, per game and per seat, overcooked_ai's own event log (onion pickups, potting,
           dish pickups, plating, deliveries, counter drops, ...). It also keeps full state
           trajectories of three games per candidate: the median-scoring, best and worst game.
paireval   Carroll's evaluation of a chosen pair (NB cell 14 / bc_experiments.evaluate_bc_models), 40 games
           per condition: BC_train self-play, H_proxy self-play, BC_train in P0 + H_proxy in P1, H_proxy in
           P0 + BC_train in P1; eval seed 8 (Carroll's number; the RNG streams here are per (model, seat, game)).
           Per-seat events for every game; the median-scoring, best and worst game of each condition as
           trajectories (re-played exactly).
build      docs/human_model_review/index.html and <layout>.html (self-contained: tables, score charts,
           a side-by-side replay viewer) and docs/human_model_review/SUMMARY.md.

Outputs: bc_models/carroll_recipe_<layout>/review/{selfplay,paireval}_*.json (new files only; the
candidate models, their stored self-play and selection records are never modified).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import glob
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv

from . import paths
from .bc import MLP, CarrollBCAgent, N_ACTIONS
from .eval_bc import EVAL_SEED, HORIZON, N_GAMES, _agent_rng
from .features import CarrollFeaturizer, make_mdp
from .train_bc_carroll import SEEDS

LAYOUTS = ["cramped_room", "asymmetric_advantages", "coordination_ring", "forced_coordination",
           "counter_circuit_o_1order"]
EVENTS = ["onion_pickup", "useful_onion_pickup", "potting_onion", "onion_drop", "useful_onion_drop",
          "dish_pickup", "useful_dish_pickup", "dish_drop", "useful_dish_drop",
          "soup_pickup", "soup_delivery", "soup_drop",
          "optimal_onion_potting", "viable_onion_potting", "catastrophic_onion_potting", "useless_onion_potting"]
ACTION_NAMES = ["N", "S", "E", "W", "STAY", "INTERACT"]
_DIR = {(0, -1): 0, (0, 1): 1, (1, 0): 2, (-1, 0): 3}
REVIEW_DIR = os.path.join(paths.REPO_ROOT, "docs", "human_model_review")


def review_dir(layout):
    return os.path.join(paths.carroll_recipe_dir(layout), "review")


# ----------------------------------------------------------------------------------- state capture
def _held(obj):
    if obj is None:
        return ""
    return {"onion": "o", "dish": "d", "soup": "s", "tomato": "t"}.get(obj.name, "?")


def _frame(state, acts=None, stuck=None, reward_by=None):
    pl = [[int(p.position[0]), int(p.position[1]), _DIR[tuple(p.orientation)], _held(p.held_object)]
          for p in state.players]
    objs = []
    for pos, o in state.objects.items():
        if o.name == "soup":
            n = len(o.ingredients)
            if o.is_ready:
                st = -2
            elif o.is_cooking:
                st = int(o.cook_time_remaining)
            else:
                st = -1
            objs.append([int(pos[0]), int(pos[1]), "s", n, st])
        else:
            objs.append([int(pos[0]), int(pos[1]), _held(o)])
    f = {"p": pl, "o": objs}
    if acts is not None:
        f["a"] = [int(a) for a in acts]
        f["u"] = [int(x) for x in stuck]
        f["r"] = [int(x) for x in reward_by]
    return f


PAIR_EVAL_GAMES = 40      # Carroll NB cell 14: 40 games per condition for the chosen pair
PAIR_EVAL_SEED = 8        # NB cell 14: set_global_seed(8)


def play_with_records(model_a, model_b, tag_a, tag_b, n_games=N_GAMES, record=(), feature_mode="corrected",
                      mdp=None, expected=None, eval_seed=EVAL_SEED):
    """Exactly human_proxy.eval_bc.play (same env, agents, RNG streams, order of calls), plus the
    per-seat event log of every game and full frames of the games in `record`. If `expected` (the
    stored games) is given, every replayed game must equal it (return, action counts, unstuck)."""
    mdp = mdp or make_mdp()
    feat = CarrollFeaturizer(mdp, feature_mode)
    with contextlib.redirect_stdout(io.StringIO()):
        env = OvercookedEnv.from_mdp(mdp, horizon=HORIZON, info_level=0)
    games, trajs = [], {}
    record = set(record)
    for gi in range(n_games):
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset()
        ag = [CarrollBCAgent(model_a, rng=_agent_rng(eval_seed, tag_a, 0, gi)),
              CarrollBCAgent(model_b, rng=_agent_rng(eval_seed, tag_b, 1, gi))]
        sparse = 0.0
        sparse_by = np.zeros(2)
        shaped_by = np.zeros(2)
        counts = np.zeros((2, N_ACTIONS), dtype=np.int64)
        frames = [] if gi in record else None
        done = False
        while not done:
            s = env.state
            f = feat(s)
            st0 = [ag[0].n_stuck, ag[1].n_stuck]
            acts = [ag[i].act(f[i], s.players[i].pos_and_or) for i in range(2)]
            for i in range(2):
                counts[i, acts[i]] += 1
            _, r, done, info = env.step((Action.INDEX_TO_ACTION[acts[0]], Action.INDEX_TO_ACTION[acts[1]]))
            sparse += r
            sb = np.asarray(info["sparse_r_by_agent"], dtype=float)
            sparse_by += sb
            shaped_by += np.asarray(info["shaped_r_by_agent"], dtype=float)
            if frames is not None:
                frames.append(_frame(s, acts, [ag[0].n_stuck - st0[0], ag[1].n_stuck - st0[1]], sb))
        if frames is not None:
            frames.append(_frame(env.state))
            trajs[gi] = frames
        ev = {e: [len(env.game_stats[e][i]) for i in range(2)] for e in EVENTS}
        g = {"sparse": sparse, "sparse_by_seat": sparse_by.tolist(), "shaped_by_seat": shaped_by.tolist(),
             "action_counts": counts.tolist(), "stuck_triggers": [ag[0].n_stuck, ag[1].n_stuck],
             "policy_entropy_sum": [ag[0].entropy_sum, ag[1].entropy_sum],
             "model_p_stay_sum": [ag[0].p_stay_sum, ag[1].p_stay_sum],
             "steps": int(counts[0].sum()), "events": ev}
        if expected is not None:
            e = expected[gi]
            if (e["sparse"], e["action_counts"], e["stuck_triggers"]) != (g["sparse"], g["action_counts"], g["stuck_triggers"]):
                raise RuntimeError(f"replay of game {gi} ({tag_a} + {tag_b}) differs from the stored record")
        games.append(g)
    return games, trajs


# ----------------------------------------------------------------------------------- summaries
def _se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def summarize_games(games):
    """Team and per-seat statistics of a set of games (seat 0 = P0)."""
    r = np.array([g["sparse"] for g in games])
    n = len(games)
    steps = sum(g["steps"] for g in games)
    counts = np.array([g["action_counts"] for g in games]).sum(0)
    stuck = np.array([g["stuck_triggers"] for g in games]).sum(0)
    ent = np.array([g["policy_entropy_sum"] for g in games]).sum(0)
    pst = np.array([g["model_p_stay_sum"] for g in games]).sum(0)
    by = np.array([g["sparse_by_seat"] for g in games])
    shaped = np.array([g["shaped_by_seat"] for g in games])
    ev = {e: np.array([g["events"][e] for g in games]) for e in EVENTS}
    seats = []
    for i in range(2):
        seats.append({
            "deliveries_per_game": float(ev["soup_delivery"][:, i].mean()),
            "onions_potted_per_game": float(ev["potting_onion"][:, i].mean()),
            "onion_pickups_per_game": float(ev["onion_pickup"][:, i].mean()),
            "dish_pickups_per_game": float(ev["dish_pickup"][:, i].mean()),
            "useful_dish_pickups_per_game": float(ev["useful_dish_pickup"][:, i].mean()),
            "soups_plated_per_game": float(ev["soup_pickup"][:, i].mean()),
            "counter_drops_per_game": float((ev["onion_drop"][:, i] + ev["dish_drop"][:, i] + ev["soup_drop"][:, i]).mean()),
            "catastrophic_or_useless_pottings_per_game": float((ev["catastrophic_onion_potting"][:, i] + ev["useless_onion_potting"][:, i]).mean()),
            "shaped_per_game": float(shaped[:, i].mean()),
            "delivery_reward_per_game": float(by[:, i].mean()),
            "action_dist": {a: float(counts[i, k] / counts[i].sum()) for k, a in enumerate(ACTION_NAMES)},
            "move_frac": float(counts[i, :4].sum() / counts[i].sum()),
            "unstuck_rate": float(stuck[i] / steps),
            "policy_entropy": float(ent[i] / steps),
            "model_p_stay": float(pst[i] / steps),
        })
    tot = by.sum()
    return {"n_games": n, "mean": float(r.mean()), "se": _se(r), "sd": float(r.std(ddof=1)) if n > 1 else 0.0,
            "median": float(np.median(r)), "min": float(r.min()), "max": float(r.max()),
            "q25": float(np.quantile(r, 0.25)), "q75": float(np.quantile(r, 0.75)),
            "frac_zero": float((r == 0).mean()), "soups_per_game": float(r.mean() / 20.0),
            "p0_delivery_share": float(by[:, 0].sum() / tot) if tot > 0 else float("nan"),
            "games_both_seats_deliver": float(((by[:, 0] > 0) & (by[:, 1] > 0)).mean()),
            "seat": seats, "returns": r.tolist()}


def representative_games(returns):
    """(median-scoring, best, worst) game indices; ties -> the lowest index."""
    r = np.asarray(returns, float)
    med = float(np.median(r))
    i_med = int(np.argmin(np.abs(r - med)))
    return {"median": i_med, "best": int(np.argmax(r)), "worst": int(np.argmin(r))}


def _fit(meta):
    keep = ("nll", "acc", "non_stay_acc", "entropy", "mean_p_stay")
    return {"train": {k: meta["final_train_fit"][k] for k in keep},
            "val_timestep_leaky": {k: meta["final_val_fit_timestep_leaky"][k] for k in keep},
            "other_group_games": {k: meta["other_group_fit"][k] for k in keep},
            "val_curve_min_epoch": int(np.argmin([c["val_nll"] for c in meta["curve"]])) + 1,
            "epochs": meta["epochs"]}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------- commands
def cmd_selfplay(layout, tags=None, time_budget=None):
    d = paths.carroll_recipe_dir(layout)
    out_dir = review_dir(layout)
    os.makedirs(out_dir, exist_ok=True)
    mdp = make_mdp(layout)
    t_start = time.time()
    tags = tags or [f"{ds}_seed{s}" for ds in ("bc_train", "h_proxy") for s in SEEDS]
    for tag in tags:
        out = os.path.join(out_dir, f"selfplay_{tag}.json")
        if os.path.exists(out):
            continue
        if time_budget is not None and time.time() - t_start > time_budget:
            print("[review] time budget reached; run again to continue")
            return False
        model_path = os.path.join(d, f"{tag}.npz")
        m, meta = MLP.load(model_path)
        stored = json.load(open(os.path.join(d, "selfplay", f"{tag}.json")))
        rep = representative_games([g["sparse"] for g in stored["games"]])
        t0 = time.time()
        games, trajs = play_with_records(m, m, tag, tag, len(stored["games"]), record=set(rep.values()),
                                         feature_mode=meta["feature_mode"], mdp=mdp, expected=stored["games"])
        rec = {"layout": layout, "tag": tag, "dataset": meta["dataset"], "seed": meta["seed"],
               "model_sha256": _sha256(model_path), "pairing": "self-play (the model in both seats)",
               "eval_seed": EVAL_SEED, "n_games": len(games),
               "replay_verified_against": os.path.relpath(os.path.join(d, "selfplay", f"{tag}.json"), paths.REPO_ROOT),
               "summary": summarize_games(games), "fit": _fit(meta), "representative": rep,
               "trajectories": {str(k): v for k, v in trajs.items()},
               "games": [{k: g[k] for k in ("sparse", "sparse_by_seat", "events")} for g in games],
               "created": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(out + ".tmp", "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        os.replace(out + ".tmp", out)
        s = rec["summary"]
        print(f"[review] {layout} {tag}: {s['mean']:.1f} ± {s['se']:.1f} (replay identical to the stored 100 games) "
              f"[{time.time() - t0:.0f}s]", flush=True)
    return True


def cmd_paireval(layout, pairs, n_games=PAIR_EVAL_GAMES, eval_seed=PAIR_EVAL_SEED):
    """pairs: [(bc_train seed, h_proxy seed)], any of the 25 pairings. Carroll's chosen-pair evaluation."""
    d = paths.carroll_recipe_dir(layout)
    out_dir = review_dir(layout)
    os.makedirs(out_dir, exist_ok=True)
    mdp = make_mdp(layout)
    for b, h in pairs:
        tb, th = f"bc_train_seed{b}", f"h_proxy_seed{h}"
        out = os.path.join(out_dir, f"paireval_{tb}__{th}.json")
        if os.path.exists(out):
            print(f"[review] {out} exists")
            continue
        mb, meta_b = MLP.load(os.path.join(d, tb + ".npz"))
        mh, meta_h = MLP.load(os.path.join(d, th + ".npz"))
        if not (meta_b["dataset"] == "bc_train" and meta_h["dataset"] == "h_proxy"):
            raise SystemExit("a pair is (BC_train, H_proxy)")
        conds = {"bc_train_selfplay": (mb, mb, tb, tb), "h_proxy_selfplay": (mh, mh, th, th),
                 "bc_train_P0": (mb, mh, tb, th), "h_proxy_P0": (mh, mb, th, tb)}
        res = {}
        for name, (x, y, tx, ty) in conds.items():
            g0, _ = play_with_records(x, y, tx, ty, n_games, feature_mode=meta_b["feature_mode"], mdp=mdp,
                                      eval_seed=eval_seed)
            rep = representative_games([g["sparse"] for g in g0])
            _, trajs = play_with_records(x, y, tx, ty, max(rep.values()) + 1, record=set(rep.values()),
                                         feature_mode=meta_b["feature_mode"], mdp=mdp, expected=g0, eval_seed=eval_seed)
            res[name] = {"seat0": tx, "seat1": ty, "summary": summarize_games(g0), "representative": rep,
                         "trajectories": {str(k): v for k, v in trajs.items()},
                         "games": [{k: g[k] for k in ("sparse", "sparse_by_seat", "events")} for g in g0]}
            sm = res[name]["summary"]
            print(f"[review] {layout} {name}: {tx} (P0) + {ty} (P1): {sm['mean']:.1f} ± {sm['se']:.1f} "
                  f"({n_games} games)", flush=True)
        rec = {"layout": layout, "bc_train": tb, "h_proxy": th, "eval_seed": eval_seed, "n_games_per_condition": n_games,
               "protocol": "Carroll NB cell 14 / bc_experiments.evaluate_bc_models: each model in self-play, then "
                           "BC_train in P0 and in P1 with H_proxy",
               "same_seed_pair": b == h,
               "model_sha256": {tb: _sha256(os.path.join(d, tb + ".npz")), th: _sha256(os.path.join(d, th + ".npz"))},
               "conditions": res, "created": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(out + ".tmp", "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        os.replace(out + ".tmp", out)


def load_review(layout):
    rd = review_dir(layout)
    sp = {}
    for p in sorted(glob.glob(os.path.join(rd, "selfplay_*.json"))):
        r = json.load(open(p))
        sp[r["tag"]] = r
    xp = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(rd, "paireval_*.json")))]
    return sp, xp


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("selfplay")
    a.add_argument("--layout", required=True)
    a.add_argument("--tags", nargs="*", default=None)
    a.add_argument("--time-budget", type=float, default=None, help="seconds; stop before starting a new candidate")
    b = sub.add_parser("paireval")
    b.add_argument("--layout", required=True)
    b.add_argument("--pair", nargs=2, type=int, action="append", required=True, metavar=("BC_SEED", "H_SEED"))
    b.add_argument("--n-games", type=int, default=PAIR_EVAL_GAMES, help="per condition (Carroll: 40)")
    c = sub.add_parser("build")
    c.add_argument("--layouts", nargs="*", default=LAYOUTS)
    c.add_argument("--out-dir", default=REVIEW_DIR)
    args = p.parse_args(argv)
    sys.path.insert(0, paths.REPO_ROOT)
    from carroll.layouts import get_layout
    if args.cmd == "selfplay":
        cmd_selfplay(get_layout(args.layout).modern, args.tags, args.time_budget)
    elif args.cmd == "paireval":
        cmd_paireval(get_layout(args.layout).modern, [tuple(x) for x in args.pair], args.n_games)
    else:
        from .review_html import build
        build([get_layout(l).modern for l in args.layouts], args.out_dir)


if __name__ == "__main__":
    main()
