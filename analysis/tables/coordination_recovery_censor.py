"""Recovery-time check.
coord_layout.metrics: after each run of joint collision steps ending at e, recovery = steps to the next progress event
(any held-object change of either player, a delivery or a potting); if none follows before step 400 it is H - e
(censored). This tool recomputes recovery per game exactly as coord_layout does, and also (a) the mean over uncensored
runs only, (b) the share of runs that are censored, (c) the mean censored value. Per seed = mean over 80 games (games
with no qualifying run -> NaN, skipped), as in coordination_hierarchy.py.

Ported from the analysis record recovery_censor_check_v1.py; only paths, I/O and naming changed (analysis/verification/VERIFICATION_coordination.md).
Output: <derived>/recovery_censor_check.json.

    python analysis/tables/coordination_recovery_censor.py [--replays DIR] [--out-dir DIR] [--workers N]
"""
import argparse, os, json
import numpy as np
from multiprocessing import Pool
import coordination_common as CC
C = CC.load_coord_layout()
_ENV = {}
def game(job):
    lay, row = job
    if lay not in _ENV:
        env = C.make_env(lay); _ENV[lay] = (env, C.LayoutGeometry(env.mdp, lay))
    env, geo = _ENV[lay]
    ep = C.reconstruct(row, lay, env); m = C.metrics(ep, geo)
    d = C.decode_states(ep["states"], geo); seat, par = ep["seat"], 1 - ep["seat"]
    pos_e, pos_p = d["pos"][seat], d["pos"][par]
    ea, pa = ep["ego_action"], ep["partner_action"]
    def coll(a, me, other):          # = coord_layout.metrics collisions()
        c = np.zeros(C.H, bool)
        for t in range(C.H):
            if a[t] in C.MOVES:
                dx, dy = C.MOVES[int(a[t])]; tg = (int(me[t, 0]) + dx, int(me[t, 1]) + dy)
                if tg in geo.fset and (me[t + 1] == me[t]).all() and (tg == tuple(int(v) for v in other[t]) or tg == tuple(int(v) for v in other[t + 1])):
                    c[t] = True
        return c
    cb = coll(ea, pos_e, pos_p) | coll(pa, pos_p, pos_e)
    eh, ph = d["held"][seat].astype(int), d["held"][par].astype(int)
    prog = np.zeros(C.H, bool)
    for h_ in (eh, ph): prog |= (h_[:-1] != h_[1:])
    for t, _, _ in ep["deliveries"]: prog[t] = True
    for s_ in (0, 1):
        for t in ep.get("events", {}).get("potting_onion", [[], []])[s_]:
            if 0 <= t < C.H: prog[t] = True
    unc, cen = [], []
    for s, e in C._runs(cb):
        nxt = np.flatnonzero(prog[e:])
        (unc if len(nxt) else cen).append(float(nxt[0] + 1) if len(nxt) else float(C.H - e))
    allr = unc + cen
    rm = float(np.mean(allr)) if allr else float("nan")
    same = (rm == m["recovery_mean"]) or (rm != rm and m["recovery_mean"] != m["recovery_mean"])
    return {"rec_all": rm, "rec_unc": float(np.mean(unc)) if unc else float("nan"), "n_runs": len(allr), "n_cens": len(cen),
            "cens_sum": float(sum(cen)), "same": bool(same)}
def nm(x):
    x = [v for v in x if v == v]; return float(np.mean(x)) if x else float("nan")
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replays", default=CC.REPLAYS)
    ap.add_argument("--out-dir", default=CC.DERIVED)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs, idx = [], []
    for lay, arm, s, r in CC.iter_games(a.replays):
        jobs.append((lay, r)); idx.append((lay, arm, s))
    with Pool(a.workers) as pool:
        res = pool.map(game, jobs, chunksize=8)
    per = {}
    for k, r in zip(idx, res): per.setdefault(k, []).append(r)
    out = {}
    for (lay, arm, s), rs in per.items():
        nr = sum(r["n_runs"] for r in rs); nc = sum(r["n_cens"] for r in rs)
        out[f"{lay}|{arm}|{s}"] = {"games": len(rs), "matches_coord_layout": sum(r["same"] for r in rs),
            "recovery_mean": nm([r["rec_all"] for r in rs]), "recovery_uncensored_mean": nm([r["rec_unc"] for r in rs]),
            "runs": nr, "censored_runs": nc, "censored_share": nc / nr if nr else float("nan"),
            "mean_censored_value": (sum(r["cens_sum"] for r in rs) / nc) if nc else float("nan")}
    json.dump({"tool": "analysis/tables/coordination_recovery_censor.py", "cells": out}, open(os.path.join(a.out_dir, "recovery_censor_check.json"), "w"), indent=1)
    print("games", len(res), "mismatch", sum(not r["same"] for r in res))
if __name__ == "__main__":
    main()
