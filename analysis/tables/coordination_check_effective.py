"""Check what an 'effective' INTERACT changes. For every agent INTERACT in the 2,400 recorded
500k H_proxy games (same replay as coordination_hierarchy.py), record (i) whether the agent's held object changed and
(ii) whether the object on the faced tile changed (pot soup ingredients / readiness, counter object, ignoring the cooking
timer), plus whether the team's sparse reward or the delivery list changed at that step by the agent. Tabulates by
faced-tile kind.

Ported from the analysis record check_effective_def_v2.py; only paths, I/O and naming changed (analysis/verification/VERIFICATION_coordination.md).
Output: <derived>/check_effective_def.json.

    python analysis/tables/coordination_check_effective.py [--replays DIR] [--out-dir DIR] [--workers N]
"""
import argparse, os, json, collections
from multiprocessing import Pool
import coordination_common as CC
C = CC.load_coord_layout()
_ENV = {}
def sig(state, cell):
    o = state.objects.get(cell)
    if o is None: return None
    ing = tuple(sorted(getattr(o, "ingredients", []) and [i for i in o.ingredients] or []))
    return (o.name, ing)   # v2: readiness excluded (it changes with the cooking timer, not with INTERACT)
def game(a):
    lay, row = a
    if lay not in _ENV:
        env = C.make_env(lay); _ENV[lay] = (env, C.LayoutGeometry(env.mdp, lay))
    env, geo = _ENV[lay]
    ep = C.reconstruct(row, lay, env); d = C.decode_states(ep["states"], geo); st = ep["states"]
    seat, par = ep["seat"], 1 - ep["seat"]; ea, pa = ep["ego_action"], ep["partner_action"]
    dl = {(t, s_) for t, s_, _ in ep["deliveries"]}
    cnt = collections.Counter()
    for t in range(C.H):
        if ea[t] != C.INTERACT: continue
        x, y = (int(v) for v in d["pos"][seat, t]); f = (x + int(d["ori"][seat, t, 0]), y + int(d["ori"][seat, t, 1]))
        kind = geo.kind(f)
        hc = int(d["held"][seat, t]) != int(d["held"][seat, t + 1])
        # same tile also targeted by partner's INTERACT at t? (ambiguous attribution)
        px, py = (int(v) for v in d["pos"][par, t]); pf = (px + int(d["ori"][par, t, 0]), py + int(d["ori"][par, t, 1]))
        shared = pa[t] == C.INTERACT and pf == f
        tc = sig(st[t], f) != sig(st[t + 1], f) if kind in ("pot", "counter") else False
        dv = (t, seat) in dl
        cnt[f"{kind}|held{int(hc)}|tile{int(tc)}|deliv{int(dv)}|shared{int(shared)}"] += 1
    return dict(cnt)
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
    json.dump(dict(sorted(tot.items())), open(os.path.join(a.out_dir, "check_effective_def.json"), "w"), indent=1)
    for k, v in sorted(tot.items()): print(f"{k:55s} {v}")
if __name__ == "__main__":
    main()
