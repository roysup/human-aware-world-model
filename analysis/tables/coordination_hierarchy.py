"""Action-accounting hierarchy of the 500k H_proxy evaluation games (WM and HAWM, 3 layouts, 5 seeds, both seats,
40 games per seat; 2,400 games). CPU only, read-only.

Re-simulates every recorded H_proxy game with diagnostics/coordination/coord_layout.py and, for BOTH players (agent = evaluated seat, partner =
H_proxy), classifies every one of the 400 actions. Nothing is inferred about intention.

Level 1 (mutually exclusive, sums to 400 per player): STAY | MOVE (N/S/E/W) | INTERACT.
Level 2a MOVE (exclusive): moved (position changed) | failed into a non-floor tile (wall, counter or station), split by
  whether the orientation changed ('turn': in overcooked_ai a move into a non-floor tile turns the player to face it,
  which is how a player faces a station) or not | failed into the teammate (target cell = teammate's cell at t or t+1,
  coord_layout's collision rule) | failed, other (e.g. two players moving into the same free cell).
Level 2b INTERACT (exclusive): effective (own held object changes; under the 2019 dynamics used here every INTERACT
  effect changes the presser's held object) | ineffective (coord_layout.classify_player functions: wait_pot_unavailable,
  wait_for_soup, blocked_by_teammate, no_op_error).
Level 3 effective INTERACT (exclusive, by faced tile and held-object change): onion from dispenser | dish from dispenser
  | onion into pot | soup from pot (dish -> soup) | soup delivered | put-down on counter (by object) | pick-up from
  counter (by object) | other (residual; expected 0).
Task-advancing = onion potting, soup pickup from the pot, soup delivery, and dispenser pickups (bring a new item into
  play). Counter put-downs and pick-ups change the state (object relocated) without advancing the recipe by themselves;
  they can be part of a handoff, so they are NOT called unproductive.
Overlapping (derived, not part of the partition): STAY runs (idle periods), steps with no change in own position,
  orientation or held object, collision steps/runs/deadlocks/recovery (joint, coord_layout definitions), corridor
  blocking, counter handoffs, progress_events (coord_layout: any held-object change of either player, a delivery or a
  potting, so it includes counter moves).
Validation: game_stats onion/dish/soup_pickup = dispenser/pot pickups + counter pickups of that object; potting and
  delivery counts equal game_stats; failed-into-teammate moves = coord_layout collisions_ego/_par; ineffective counts
  = coord_layout ineffective_ego/_par; all games exact.

Ported from the analysis record coord_hierarchy_v2.py; only paths, I/O and naming changed (analysis/verification/VERIFICATION_coordination.md).
Outputs: <derived>/coord_hierarchy.json (per-seed means of every count) and <derived>/coord_hierarchy_per_seed.csv
(the same values, one row per layout, model and seed).

    python analysis/tables/coordination_hierarchy.py [--replays DIR] [--out-dir DIR] [--workers N]
"""
import argparse, csv, os, json, math, collections
import numpy as np
from multiprocessing import Pool
import coordination_common as CC
C = CC.load_coord_layout()
OBJ = {1: "onion", 2: "dish", 3: "soup"}
_ENV = {}

def player(acts, me, other, geo, d):
    o = collections.Counter()
    pos, ori, held = d["pos"], d["ori"], d["held"]
    for t in range(C.H):
        a = int(acts[t])
        if a == C.STAY:
            o["L1_stay"] += 1
        elif a in C.MOVES:
            o["L1_move"] += 1
            dx, dy = C.MOVES[a]
            p0 = (int(pos[me, t, 0]), int(pos[me, t, 1])); tgt = (p0[0] + dx, p0[1] + dy)
            if (pos[me, t + 1] != pos[me, t]).any():
                o["mv_moved"] += 1
            elif tgt not in geo.fset:
                o["mv_fail_terrain_turn" if (ori[me, t + 1] != ori[me, t]).any() else "mv_fail_terrain_noturn"] += 1
            elif tgt == tuple(int(v) for v in pos[other, t]) or tgt == tuple(int(v) for v in pos[other, t + 1]):
                o["mv_fail_teammate"] += 1
            else:
                o["mv_fail_other"] += 1
        elif a == C.INTERACT:
            o["L1_interact"] += 1
        # no-change step (derived, overlapping)
        if (pos[me, t + 1] == pos[me, t]).all() and (ori[me, t + 1] == ori[me, t]).all() and held[me, t] == held[me, t + 1]:
            o["nochange_steps"] += 1
    for r in C.classify_player(acts, me, other, geo, d):
        t = r["t"]; h0, h1 = int(held[me, t]), int(held[me, t + 1]); k = r["kind"]
        if not r["eff"]:
            o["ia_ineffective"] += 1; o[f"ineff_{r['function']}"] += 1
            continue
        o["ia_effective"] += 1
        if k == "onion_disp" and h0 == 0 and h1 == 1: c = "eff_onion_from_dispenser"
        elif k == "dish_disp" and h0 == 0 and h1 == 2: c = "eff_dish_from_dispenser"
        elif k == "pot" and h0 == 1 and h1 == 0: c = "eff_onion_potted"
        elif k == "pot" and h0 == 2 and h1 == 3: c = "eff_soup_from_pot"
        elif k == "serve" and h0 == 3 and h1 == 0: c = "eff_soup_delivered"
        elif k == "counter" and h0 and not h1: c = f"eff_putdown_{OBJ.get(h0, 'other')}"
        elif k == "counter" and h1 and not h0: c = f"eff_counterpick_{OBJ.get(h1, 'other')}"
        else: c = f"eff_other_{k}_{h0}_{h1}"
        o[c] += 1
    # idle periods (STAY runs)
    runs = C._runs(acts == C.STAY)
    L = [e - s for s, e in runs]
    o["stay_runs"] = len(L); o["stay_runs_ge5"] = sum(x >= 5 for x in L); o["stay_runs_ge20"] = sum(x >= 20 for x in L)
    o["stay_steps_in_runs_ge5"] = sum(x for x in L if x >= 5); o["stay_longest_run"] = max(L) if L else 0
    return o

def game(a):
    lay, row = a
    if lay not in _ENV:
        env = C.make_env(lay); _ENV[lay] = (env, C.LayoutGeometry(env.mdp, lay))
    env, geo = _ENV[lay]
    ep = C.reconstruct(row, lay, env); m = C.metrics(ep, geo)
    gs = ep["events"]   # game_stats captured by reconstruct (env.envs[0].game_stats is replaced at the episode's auto-reset)
    d = C.decode_states(ep["states"], geo); seat, par = ep["seat"], 1 - ep["seat"]
    acts = {seat: ep["ego_action"], par: ep["partner_action"]}
    out = {"exact": bool(ep["exact"])}
    for who, p in (("ag", seat), ("pa", par)):
        for k, v in player(acts[p], p, 1 - p, geo, d).items():
            out[f"{who}|{k}"] = float(v)
        for k in ("onion_pickup", "dish_pickup", "soup_pickup", "potting_onion", "soup_delivery"):
            out[f"{who}|gs_{k}"] = float(len(gs[k][p])) if k in gs else float("nan")
    sfx = {"ag": "ego", "pa": "par"}
    for who in ("ag", "pa"):
        for k in ("ineffective", "collisions", "corridor_block", "counter_place", "counter_pick", "blocked_interact"):
            out[f"{who}|cl_{k}"] = float(m[f"{k}_{sfx[who]}"])
    for k in ("collision_steps", "deadlock_spells", "deadlock_steps", "recovery_mean", "progress_events", "coverage_states",
              "handoffs_ego_to_par", "handoffs_par_to_ego", "team"):
        out[f"jt|{k}"] = float(m[k])
    # collision runs (joint), coord_layout rule
    pos = d["pos"]
    def coll(a_, me, oth):
        c = np.zeros(C.H, bool)
        for t in range(C.H):
            if a_[t] in C.MOVES:
                dx, dy = C.MOVES[int(a_[t])]; tg = (int(pos[me, t, 0]) + dx, int(pos[me, t, 1]) + dy)
                if tg in geo.fset and (pos[me, t + 1] == pos[me, t]).all() and (
                        tg == tuple(int(v) for v in pos[oth, t]) or tg == tuple(int(v) for v in pos[oth, t + 1])):
                    c[t] = True
        return c
    cb = coll(acts[seat], seat, par) | coll(acts[par], par, seat)
    out["jt|collision_runs"] = float(len(C._runs(cb)))
    return out

def nm(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(x)) if x else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replays", default=CC.REPLAYS)
    ap.add_argument("--out-dir", default=CC.DERIVED)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs, idx, files = [], [], {}
    for lay, arm, s, r in CC.iter_games(a.replays, files):
        jobs.append((lay, r)); idx.append((lay, arm, s))
    with Pool(a.workers) as pool:
        res = pool.map(game, jobs, chunksize=8)
    per = {}
    for k, r in zip(idx, res): per.setdefault(k, []).append(r)
    keys = sorted(set().union(*[r.keys() for r in res]) - {"exact"})
    cells = {}
    for (lay, arm, s), rs in per.items():
        c = {"n_games": len(rs), "n_exact": sum(r["exact"] for r in rs)}
        for k in keys:
            c[k] = nm([r.get(k, 0.0) if not k.startswith(("ag|eff_", "pa|eff_", "ag|ineff_", "pa|ineff_", "ag|mv_", "pa|mv_")) else r.get(k, 0.0) for r in rs])
        cells[f"{lay}|{arm}|{s}"] = c
    json.dump({"tool": "analysis/tables/coordination_hierarchy.py", "coord_layout_sha256": CC.sha(C.__file__), "files": files, "cells": cells},
              open(os.path.join(a.out_dir, "coord_hierarchy.json"), "w"), indent=1)
    cols = ["layout", "model", "seed", "n_games", "n_exact"] + keys
    with open(os.path.join(a.out_dir, "coord_hierarchy_per_seed.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for k, c in cells.items():
            lay, arm, s = k.split("|")
            w.writerow([lay, arm, s, c["n_games"], c["n_exact"]] + [repr(c[x]) for x in keys])
    print("games", len(res), "inexact", sum(not r["exact"] for r in res), "keys", len(keys))
if __name__ == "__main__":
    main()
