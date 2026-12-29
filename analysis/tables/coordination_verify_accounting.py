"""Verification of the action-accounting rules against the simulator.
Replays all 2,400 recorded 500k H_proxy games (as coordination_hierarchy.py) and checks, for BOTH players:
 V1 joint-action codes are 0..5 (N,S,E,W,STAY,INTERACT = overcooked_ai Action.INDEX_TO_ACTION) and STAY+MOVE+INTERACT = 400.
 V2 STAY never changes position, orientation or held object.
 V3 a move that changed position ended exactly on its target cell.
 V4 failed moves: terrain (target not floor) / teammate (target = teammate's cell at t or t+1) / same free cell (other):
    for 'other', the teammate also attempted a move into the same target cell (simulator rule: both players ending on
    the same cell -> both stay); teammate cases split into target = teammate's current cell vs t+1 only, swap
    (both moving into each other's cell), and whether the orientation changed.
 V5 INTERACT never changes position or orientation; effective (held changed) vs ineffective.
 V6 no-change steps = STAY + terrain no-turn + teammate no-turn + same-cell no-turn + ineffective INTERACT, exactly.

Ported from the analysis record verify_accounting_v1.py; only paths, I/O and naming changed (analysis/verification/VERIFICATION_coordination.md).
Output: <derived>/verify_accounting.json.

    python analysis/tables/coordination_verify_accounting.py [--replays DIR] [--out-dir DIR] [--workers N]
"""
import argparse, os, json, collections
import numpy as np
from multiprocessing import Pool
import coordination_common as CC
C = CC.load_coord_layout()
_ENV = {}
def game(a):
    lay, row = a
    if lay not in _ENV:
        env = C.make_env(lay); _ENV[lay] = (env, C.LayoutGeometry(env.mdp, lay))
    env, geo = _ENV[lay]
    ep = C.reconstruct(row, lay, env); d = C.decode_states(ep["states"], geo)
    pos, ori, held = d["pos"], d["ori"], d["held"]
    seat = ep["seat"]; acts = {seat: ep["ego_action"], 1 - seat: ep["partner_action"]}
    o = collections.Counter(); o["games"] = 1; o["exact"] = int(ep["exact"])
    for me in (0, 1):
        who = "ag" if me == seat else "pa"; ot = 1 - me; A = acts[me]; B = acts[ot]
        if not (np.all((A >= 0) & (A <= 5))): o[f"{who}|V1_bad_code"] += 1
        n1 = collections.Counter()
        for t in range(C.H):
            a_ = int(A[t]); p0, p1 = tuple(pos[me, t]), tuple(pos[me, t + 1]); r0, r1 = tuple(ori[me, t]), tuple(ori[me, t + 1])
            h0, h1 = int(held[me, t]), int(held[me, t + 1]); same = p0 == p1 and r0 == r1 and h0 == h1
            if same: o[f"{who}|nochange"] += 1
            if a_ == C.STAY:
                n1["stay"] += 1
                if not same: o[f"{who}|V2_stay_changed"] += 1
                o[f"{who}|nc_stay"] += 1
            elif a_ in C.MOVES:
                n1["move"] += 1; dx, dy = C.MOVES[a_]; tgt = (p0[0] + dx, p0[1] + dy); turned = r0 != r1
                if h0 != h1: o[f"{who}|V_move_changed_held"] += 1
                if p0 != p1:
                    o[f"{who}|mv_moved"] += 1
                    if p1 != tgt: o[f"{who}|V3_moved_off_target"] += 1
                    if same: o[f"{who}|V_bad"] += 1
                    continue
                if tgt not in geo.fset:
                    o[f"{who}|mv_terrain_{'turn' if turned else 'noturn'}"] += 1
                    if not turned: o[f"{who}|nc_terrain_noturn"] += 1
                    continue
                q0, q1 = tuple(pos[ot, t]), tuple(pos[ot, t + 1])
                if tgt == q0 or tgt == q1:
                    k = "cur" if tgt == q0 else "next_only"
                    o[f"{who}|mv_teammate_{k}"] += 1
                    o[f"{who}|mv_teammate_{'turn' if turned else 'noturn'}"] += 1
                    if not turned: o[f"{who}|nc_teammate_noturn"] += 1
                    if int(B[t]) in C.MOVES:
                        bx, by = C.MOVES[int(B[t])]
                        if (q0[0] + bx, q0[1] + by) == p0: o[f"{who}|mv_teammate_swap"] += 1
                    else:
                        o[f"{who}|mv_teammate_partner_not_moving"] += 1
                else:
                    o[f"{who}|mv_other"] += 1
                    o[f"{who}|mv_other_{'turn' if turned else 'noturn'}"] += 1
                    if not turned: o[f"{who}|nc_other_noturn"] += 1
                    if int(B[t]) in C.MOVES:
                        bx, by = C.MOVES[int(B[t])]
                        o[f"{who}|mv_other_partner_same_target" if (q0[0] + bx, q0[1] + by) == tgt else f"{who}|V4_other_unexplained"] += 1
                    else:
                        o[f"{who}|V4_other_unexplained"] += 1
            elif a_ == C.INTERACT:
                n1["interact"] += 1
                if p0 != p1 or r0 != r1: o[f"{who}|V5_interact_moved"] += 1
                o[f"{who}|ia_{'eff' if h0 != h1 else 'ineff'}"] += 1
                if h0 == h1: o[f"{who}|nc_ineff"] += 1
        if n1["stay"] + n1["move"] + n1["interact"] != C.H: o[f"{who}|V1_sum_not_400"] += 1
        for k, v in n1.items(): o[f"{who}|L1_{k}"] += v
    return dict(o)
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replays", default=CC.REPLAYS)
    ap.add_argument("--out-dir", default=CC.DERIVED)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [(lay, r) for lay, _, _, r in CC.iter_games(a.replays)]
    tot = collections.Counter()
    with Pool(a.workers) as p:
        for r in p.map(game, jobs, chunksize=8): tot.update(r)
    tot = dict(tot)
    for w in ("ag", "pa"):
        g = lambda k: tot.get(f"{w}|{k}", 0)
        tot[f"{w}|V6_nochange_identity_residual"] = g("nochange") - (g("nc_stay") + g("nc_terrain_noturn") + g("nc_teammate_noturn") + g("nc_other_noturn") + g("nc_ineff"))
    json.dump(dict(sorted(tot.items())), open(os.path.join(a.out_dir, "verify_accounting.json"), "w"), indent=1)
    for k, v in sorted(tot.items()): print(f"{k:45s} {v}")
if __name__ == "__main__":
    main()
