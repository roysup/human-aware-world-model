"""Paired-seed summary of coord_hierarchy.json (WM vs HAWM, 5 matched seeds). Exploratory; no multiplicity
correction; 'consistent' = same sign in all 5 seeds. Per measure and layout: per-seed values, means, paired difference
HAWM - WM with a t 95% CI over the 5 seeds, and the number of seeds in each direction.

Ported from the analysis record hierarchy_stats_v1.py; only paths, I/O and naming changed (analysis/verification/VERIFICATION_coordination.md).
Input <derived>/coord_hierarchy.json; outputs <derived>/hierarchy_stats.json and <derived>/hierarchy_stats.csv.

    python analysis/tables/coordination_stats.py [--derived-dir DIR]
"""
import argparse, json, sys, csv, numpy as np
import coordination_common as CC
from scipy import stats
_ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); _ap.add_argument("--derived-dir", default=CC.DERIVED)
D = _ap.parse_args().derived_dir; c = json.load(open(f"{D}/coord_hierarchy.json"))["cells"]
S = [9456, 1887, 5578, 5987, 516]
LAY = [("cramped_room", "CRm"), ("coordination_ring", "CoR"), ("counter_circuit_o_1order", "CC")]
def G(L, a, s, k):
    v = c[f"{L}|{a}|{s}"]
    if callable(k): return k(v)
    return v.get(k, 0.0)
g = lambda k: (lambda v: v.get(k, 0.0))
def ssum(*ks): return lambda v: sum(v.get(k, 0.0) for k in ks)
def ratio(a, b): return lambda v: (a(v) / b(v)) if b(v) else float("nan")
def pct(k): return lambda v: 100 * v.get(k, 0.0) / 400
TA = lambda w: ssum(*[f"{w}|eff_{k}" for k in ("onion_from_dispenser", "dish_from_dispenser", "onion_potted", "soup_from_pot", "soup_delivered")])
RL = lambda w: ssum(*[f"{w}|eff_{k}_{o}" for k in ("putdown", "counterpick") for o in ("onion", "dish", "soup")])
M = []  # (section, name, unit, fn)
for w, who in (("ag", "agent"), ("pa", "H_proxy")):
    sec = "1 action distribution" if w == "ag" else "S1 partner action distribution"
    M += [(sec, f"{who}: STAY", "% steps", pct(f"{w}|L1_stay")), (sec, f"{who}: MOVE", "% steps", pct(f"{w}|L1_move")),
          (sec, f"{who}: INTERACT", "% steps", pct(f"{w}|L1_interact"))]
w = "ag"
M += [("2 execution", "moves that changed position", "/ep", g("ag|mv_moved")),
      ("2 execution", "moves into wall/counter/station, turned", "/ep", g("ag|mv_fail_terrain_turn")),
      ("2 execution", "moves into wall/counter/station, no change", "/ep", g("ag|mv_fail_terrain_noturn")),
      ("2 execution", "moves blocked by teammate", "/ep", g("ag|mv_fail_teammate")),
      ("2 execution", "moves failed, same free cell (by elimination)", "/ep", g("ag|mv_fail_other")),
      ("2 execution", "share of moves that changed position", "%", lambda v: 100 * v.get("ag|mv_moved", 0) / v["ag|L1_move"]),
      ("2 execution", "effective INTERACT", "/ep", g("ag|ia_effective")),
      ("2 execution", "ineffective INTERACT", "/ep", g("ag|ia_ineffective")),
      ("2 execution", "share of INTERACT that were effective", "%", lambda v: 100 * v.get("ag|ia_effective", 0) / v["ag|L1_interact"]),
      ("3 productivity", "onion from dispenser", "/ep", g("ag|eff_onion_from_dispenser")),
      ("3 productivity", "onion into pot", "/ep", g("ag|eff_onion_potted")),
      ("3 productivity", "dish from dispenser", "/ep", g("ag|eff_dish_from_dispenser")),
      ("3 productivity", "soup from pot", "/ep", g("ag|eff_soup_from_pot")),
      ("3 productivity", "soup delivered", "/ep", g("ag|eff_soup_delivered")),
      ("3 productivity", "put-down on counter (any object)", "/ep", ssum("ag|eff_putdown_onion", "ag|eff_putdown_dish", "ag|eff_putdown_soup")),
      ("3 productivity", "pick-up from counter (any object)", "/ep", ssum("ag|eff_counterpick_onion", "ag|eff_counterpick_dish", "ag|eff_counterpick_soup")),
      ("3 productivity", "task-advancing interactions (sum of 5)", "/ep", TA("ag")),
      ("3 productivity", "object relocations (counter put-down + pick-up)", "/ep", RL("ag")),
      ("3 productivity", "ineffective: holding onion, no pot accepts", "/ep", g("ag|ineff_wait_pot_unavailable")),
      ("3 productivity", "ineffective: holding dish, soup not ready", "/ep", g("ag|ineff_wait_for_soup")),
      ("3 productivity", "ineffective: blocked by teammate", "/ep", g("ag|ineff_blocked_by_teammate")),
      ("3 productivity", "ineffective: no possible effect", "/ep", g("ag|ineff_no_op_error")),
      ("4 inactivity/interference", "steps with no change in own position, orientation or held object", "/ep", g("ag|nochange_steps")),
      ("4 inactivity/interference", "STAY runs of >= 5 steps", "/ep", g("ag|stay_runs_ge5")),
      ("4 inactivity/interference", "STAY steps in runs of >= 5", "/ep", g("ag|stay_steps_in_runs_ge5")),
      ("4 inactivity/interference", "longest STAY run", "steps", g("ag|stay_longest_run")),
      ("4 inactivity/interference", "collision steps (either player, joint)", "/ep", g("jt|collision_steps")),
      ("4 inactivity/interference", "collision runs (joint)", "/ep", g("jt|collision_runs")),
      ("4 inactivity/interference", "deadlock spells (runs >= 5)", "/ep", g("jt|deadlock_spells")),
      ("4 inactivity/interference", "deadlock steps", "/ep", g("jt|deadlock_steps")),
      ("4 inactivity/interference", "recovery time after a collision run", "steps", g("jt|recovery_mean")),
      ("4 inactivity/interference", "agent's path lengthened by teammate in a corridor", "steps/ep", g("ag|cl_corridor_block")),
      ("4 inactivity/interference", "counter handoffs agent -> H_proxy", "/ep", g("jt|handoffs_ego_to_par")),
      ("4 inactivity/interference", "counter handoffs H_proxy -> agent", "/ep", g("jt|handoffs_par_to_ego"))]
for k, nmk in (("onion_from_dispenser", "onions from dispenser"), ("onion_potted", "onions potted"), ("dish_from_dispenser", "dishes from dispenser"),
               ("soup_from_pot", "soups from pot"), ("soup_delivered", "soups delivered")):
    M += [("5 division of labour", f"{nmk}: agent", "/ep", g(f"ag|eff_{k}")), ("5 division of labour", f"{nmk}: H_proxy", "/ep", g(f"pa|eff_{k}")),
          ("5 division of labour", f"{nmk}: agent share", "share",
           (lambda k: lambda v: v.get(f"ag|eff_{k}", 0) / (v.get(f"ag|eff_{k}", 0) + v.get(f"pa|eff_{k}", 0)) if (v.get(f"ag|eff_{k}", 0) + v.get(f"pa|eff_{k}", 0)) else float("nan"))(k))]
M += [("6 team", "task-advancing interactions, both players", "/ep", lambda v: TA("ag")(v) + TA("pa")(v)),
      ("6 team", "progress events (coord_layout, both players)", "/ep", g("jt|progress_events")),
      ("6 team", "team reward", "/ep", g("jt|team"))]
rows = []
for sec, name, unit, fn in M:
    for L, l in LAY:
        w_ = np.array([G(L, "WM", s, fn) for s in S]); h_ = np.array([G(L, "HAWM", s, fn) for s in S]); dd = h_ - w_
        ok = ~np.isnan(dd); n = ok.sum()
        md = float(np.nanmean(dd)); se = float(np.nanstd(dd, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        tq = stats.t.ppf(0.975, n - 1) if n > 1 else float("nan")
        up, dn = int((dd[ok] > 1e-12).sum()), int((dd[ok] < -1e-12).sum())
        cons = "yes" if (n == 5 and (up == 5 or dn == 5)) else ""
        rows.append({"section": sec, "measure": name, "unit": unit, "layout": l, "WM_mean": float(np.nanmean(w_)), "HAWM_mean": float(np.nanmean(h_)),
                     "diff": md, "ci_lo": md - tq * se, "ci_hi": md + tq * se, "HAWM_higher": up, "HAWM_lower": dn, "n": int(n), "consistent_5of5": cons,
                     "WM_seeds": [round(x, 4) for x in w_], "HAWM_seeds": [round(x, 4) for x in h_]})
with open(f"{D}/hierarchy_stats.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); [wr.writerow(r) for r in rows]
json.dump(rows, open(f"{D}/hierarchy_stats.json", "w"), indent=1)
cur = None
for r in rows:
    if r["section"] != cur: cur = r["section"]; print("\n##", cur)
    print(f"{r['measure'][:58]:58s} {r['layout']:4s} WM {r['WM_mean']:7.2f} HAWM {r['HAWM_mean']:7.2f} d {r['diff']:+7.2f} [{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}] {r['HAWM_higher']}/{r['HAWM_lower']} {'*' if r['consistent_5of5'] else ''}")
