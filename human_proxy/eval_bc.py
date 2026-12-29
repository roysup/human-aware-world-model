"""Evaluate human-model candidates in the real environment (no WM/HAWM involved).

Protocol:
  environment   modern overcooked_ai, --layout (default cramped_room), old_dynamics=True, horizon 400,
                standard start state (same env as WM/HAWM training)
  agents        CarrollBCAgent: stochastic sampling + 2019 unstuck rule (stuck_time=3),
                one independent agent instance (own history, own RNG stream) per seat
  self-play     every candidate paired with itself, 100 games x 400 steps
  cross-play    selected BC_train x selected H_proxy, 100 games in EACH seat order
  RNG           fixed: eval seed 64 (as the 2019 BC evaluation), streams derived per
                (model, seat, game) so results do not depend on evaluation order

Recorded per pairing: sparse team return (20 / soup) per game, soups delivered by
each seat, shaped reward by seat, action distribution by seat, and how often the
unstuck rule fired.

Usage:
  python -m human_proxy.eval_bc --selfplay                     # all candidates in --model-dir
  python -m human_proxy.eval_bc --pair A.npz B.npz             # A in seat 0 then seat 1
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import os
import time

import numpy as np

from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv

from . import paths
from .bc import MLP, CarrollBCAgent, N_ACTIONS
from .features import CarrollFeaturizer, make_mdp

EVAL_SEED = 64
N_GAMES = 100
HORIZON = 400


def _agent_rng(eval_seed, model_tag, seat, game):
    key = [eval_seed, seat, game] + [ord(c) for c in model_tag]
    return np.random.default_rng(np.random.SeedSequence(key))


def play(model_a: MLP, model_b: MLP, tag_a: str, tag_b: str, n_games=N_GAMES,
         eval_seed=EVAL_SEED, feature_mode="corrected", mdp=None):
    """model_a plays seat 0 (player 0), model_b seat 1."""
    mdp = mdp or make_mdp()
    feat = CarrollFeaturizer(mdp, feature_mode)
    with contextlib.redirect_stdout(io.StringIO()):
        env = OvercookedEnv.from_mdp(mdp, horizon=HORIZON, info_level=0)
    games = []
    for gi in range(n_games):
        with contextlib.redirect_stdout(io.StringIO()):
            env.reset()
        ag = [CarrollBCAgent(model_a, rng=_agent_rng(eval_seed, tag_a, 0, gi)),
              CarrollBCAgent(model_b, rng=_agent_rng(eval_seed, tag_b, 1, gi))]
        sparse = 0.0
        sparse_by = np.zeros(2)
        shaped_by = np.zeros(2)
        counts = np.zeros((2, N_ACTIONS), dtype=np.int64)
        done = False
        while not done:
            s = env.state
            f = feat(s)
            acts = [ag[i].act(f[i], s.players[i].pos_and_or) for i in range(2)]
            for i in range(2):
                counts[i, acts[i]] += 1
            _, r, done, info = env.step((Action.INDEX_TO_ACTION[acts[0]], Action.INDEX_TO_ACTION[acts[1]]))
            sparse += r
            sparse_by += np.asarray(info["sparse_r_by_agent"], dtype=float)
            shaped_by += np.asarray(info["shaped_r_by_agent"], dtype=float)
        games.append({"sparse": sparse, "sparse_by_seat": sparse_by.tolist(),
                      "shaped_by_seat": shaped_by.tolist(), "action_counts": counts.tolist(),
                      "stuck_triggers": [ag[0].n_stuck, ag[1].n_stuck],
                      "policy_entropy_sum": [ag[0].entropy_sum, ag[1].entropy_sum],
                      "model_p_stay_sum": [ag[0].p_stay_sum, ag[1].p_stay_sum],
                      "steps": int(counts[0].sum())})
    return games


def summarize(games):
    r = np.array([g["sparse"] for g in games])
    by = np.array([g["sparse_by_seat"] for g in games])
    counts = np.array([g["action_counts"] for g in games]).sum(0)
    steps = sum(g["steps"] for g in games)
    stuck = np.array([g["stuck_triggers"] for g in games]).sum(0)
    names = ["N", "S", "E", "W", "STAY", "INTERACT"]
    extra = {}
    if all("policy_entropy_sum" in g for g in games):   # absent in results files written by earlier versions of this script
        ent = np.array([g["policy_entropy_sum"] for g in games]).sum(0)
        pst = np.array([g["model_p_stay_sum"] for g in games]).sum(0)
        extra = {"policy_entropy_seat0": float(ent[0] / steps), "policy_entropy_seat1": float(ent[1] / steps),
                 "model_p_stay_seat0": float(pst[0] / steps), "model_p_stay_seat1": float(pst[1] / steps),
                 "sampled_stay_both": float((counts[0][4] + counts[1][4]) / (2 * steps))}
    return {
        **extra,
        "n_games": len(games),
        "sparse_mean": float(r.mean()),
        "sparse_se": float(r.std(ddof=1) / np.sqrt(len(r))),
        "sparse_sd": float(r.std(ddof=1)),
        "soups_mean": float(r.mean() / 20.0),
        "frac_games_zero": float((r == 0).mean()),
        "deliveries_share_seat0": float(by[:, 0].sum() / max(by.sum(), 1e-9)),
        "action_dist_seat0": dict(zip(names, (counts[0] / counts[0].sum()).round(4).tolist())),
        "action_dist_seat1": dict(zip(names, (counts[1] / counts[1].sum()).round(4).tolist())),
        "stuck_rate_seat0": float(stuck[0] / steps),
        "stuck_rate_seat1": float(stuck[1] / steps),
    }


def load(path):
    m, meta = MLP.load(path)
    tag = os.path.splitext(os.path.basename(path))[0]
    return m, meta, tag


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default="cramped_room", help="modern layout id (carroll.layouts)")
    p.add_argument("--model-dir", default=None, help="default: bc_models/carroll_paper_split_<layout>/ (removed 13 Nov 2026: pass bc_models/carroll_recipe_<layout>)")
    p.add_argument("--selfplay", action="store_true")
    p.add_argument("--pair", nargs=2, metavar=("SEAT0_FIRST", "OTHER"))
    p.add_argument("--n-games", type=int, default=N_GAMES)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    args.model_dir = args.model_dir or paths.model_dir(args.layout)
    if not os.path.isdir(args.model_dir):          # the default model_dir() folder is not shipped; the models live in carroll_recipe_<layout>
        raise SystemExit(f"{args.model_dir} does not exist; pass --model-dir (e.g. bc_models/carroll_recipe_{args.layout})")
    mdp = make_mdp(args.layout)
    results = {}
    if args.selfplay:
        # One file per model so the evaluation can be run in chunks (skips finished models).
        sp_dir = os.path.join(args.model_dir, "selfplay")
        os.makedirs(sp_dir, exist_ok=True)
        for path in sorted(glob.glob(os.path.join(args.model_dir, "*_seed*.npz"))):
            m, meta, tag = load(path)
            if meta.get("layout", "cramped_room") != args.layout:
                raise SystemExit(f"{path} was trained on {meta.get('layout', 'cramped_room')}, not {args.layout}")
            out_m = os.path.join(sp_dir, f"{tag}.json")
            if os.path.exists(out_m):
                continue
            t0 = time.time()
            games = play(m, m, tag, tag, args.n_games, feature_mode=meta["feature_mode"], mdp=mdp)
            s = summarize(games)
            with open(out_m + ".tmp", "w") as f:          # atomic: an interrupted run leaves no partial file
                json.dump({"tag": tag, "summary": s, "games": games, "meta": meta,
                           "eval_seed": EVAL_SEED}, f)
            os.replace(out_m + ".tmp", out_m)
            print(f"[eval] {tag:22s} self-play {s['sparse_mean']:6.1f} ± {s['sparse_se']:4.1f} "
                  f"(soups {s['soups_mean']:.2f}, zero-games {s['frac_games_zero']:.2f}, "
                  f"STAY {s['action_dist_seat0']['STAY']:.2f}, stuck {s['stuck_rate_seat0']:.3f}) "
                  f"[{time.time() - t0:.0f}s]")
        print(f"[eval] self-play results in {sp_dir}")
        return
    elif args.pair:
        (ma, meta_a, ta), (mb, meta_b, tb) = load(args.pair[0]), load(args.pair[1])
        assert meta_a["feature_mode"] == meta_b["feature_mode"]
        for order, (x, y, tx, ty) in {"A_seat0": (ma, mb, ta, tb), "A_seat1": (mb, ma, tb, ta)}.items():
            games = play(x, y, tx, ty, args.n_games, feature_mode=meta_a["feature_mode"], mdp=mdp)
            s = summarize(games)
            results[order] = {"seat0": tx, "seat1": ty, "summary": s, "games": games}
            print(f"[eval] {tx} (P0) + {ty} (P1): {s['sparse_mean']:.1f} ± {s['sparse_se']:.1f}")
        out = args.out or os.path.join(args.model_dir, f"crossplay_{ta}__{tb}.json")
    else:
        p.error("choose --selfplay or --pair")
    with open(out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
