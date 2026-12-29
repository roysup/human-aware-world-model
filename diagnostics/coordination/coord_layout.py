"""Replay reconstruction and coordination metrics for Overcooked-AI games (any layout with onion-only orders).

Used for the coordination analysis of the paper (cramped_room, coordination_ring, counter_circuit_o_1order). CPU only and
read-only: no model or partner file is opened and no planner is built (compute_potential=False; the potential does not
change the dynamics).

Reconstruction. A game record (replay format cp1_replay_v2: joint-action string, start state, delivery timeline) is
re-simulated with overcooked.environment.VectorizedOvercooked(layout, old_dynamics=True) (2019 dynamics) from the layout's reset
state. overcooked/environment.py is imported from the repository root (see install()). The 401 OvercookedState objects (start, after
each of the 400 joint actions; the last one is overcooked.environment' last_terminal_states) are decoded directly (players'
positions, orientations and held objects; every pot's soup; counter objects), so nothing is layout-shaped. 'exact' =
the record's start state equals the reset state AND the re-simulated team sparse return equals the record AND (if
recorded) the delivery timeline [step, seat, reward] is identical.

Players: ego = the evaluated seat (row['ego_seat']), par = the other seat. Cells are numbered x * height + y. Held
codes: 0 none, 1 onion, 2 dish, 3 soup (4 tomato: unused). Pot states: empty (no soup object), filling (idle soup with
>= 1 onion), cooking (not idle, not ready), ready.

A. Core metrics (KEYS):
  team, deliveries_ego/_par, delivery_share_ego, potting_share_ego, cook_role / serve_role (share >= 2/3),
  collisions_ego/_par (move into a floor tile, player stays in place, tile is / becomes the teammate's position),
  collision_steps, deadlock_spells (runs >= 5 collision steps), deadlock_steps, recovery_mean (steps from the end of a
  collision run to the next progress event), dup_dish_steps (both hold a dish), dup_onion_steps (both hold an onion
  while exactly ONE more onion fits into all pots together: sum over non-cooking/non-ready pots of 3 - onions == 1;
  on one pot this is "pot holds 2 idle onions"), idle_ego/_par/_both (STAY shares), ineffective_ego/_par
  (INTERACT that does not change the presser's held object; under the 2019 dynamics every INTERACT effect changes it),
  blocked_interact_ego (ineffective ego INTERACT whose function is blocked_by_teammate, below), coverage_states
  (distinct (ego cell, partner cell, ego held, partner held, pot state(s)) over the 401 states; several pots: the pot
  states joined with '|'), progress_events (steps with a held-object change of either player, a delivery or a potting).
  Ineffective-INTERACT function (classify_player):
    wait_pot_unavailable  holding an onion and NO pot accepts an onion (every pot cooking or ready),
    wait_for_soup         holding a dish, no pot ready, and some pot filling or cooking,
    blocked_by_teammate   otherwise: the teammate stands on an access tile of a NEEDED station and no other needed
                          access tile is reachable for the presser with the teammate as an obstacle. Needed: onion ->
                          the pots that accept onions; dish -> the ready pots (all pots if none is ready); soup -> the
                          serving window(s); empty hand -> nothing (never blocked). With one needed access tile (Cramped
                          Room) this reduces to "the teammate stands on the only access tile".
    no_op_error           every other ineffective press.

B. Layout-generic metrics (NEW_KEYS, plus the per-pot keys of pot_keys(layout)):
  pot<x><y>_potting_ego/_par   onions potted into that pot by each player (pot = the cell the potting player faces);
  pot<x><y>_share_ego          ego share of that pot's pottings (role allocation per pot);
  pot<x><y>_soup_pickup_ego/_par  soups picked up from that pot by each player;
  pot_division                 1 if both players potted >= 2 onions and each put >= 2/3 of its own pottings into a
                               DIFFERENT pot (division of labour by pot), 0 if both potted >= 2 onions otherwise; NaN else;
  split_fill_steps             steps on which >= 2 pots are filling at the same time (work split over pots: no pot reaches
                               3 onions as early as one shared pot would) - multi-pot duplicated work;
  dup_dish_excess_steps        steps on which both players hold a dish while fewer than 2 pots are cooking or ready (only
                               one dish can be used);
  parallel_cook_steps          steps on which >= 2 pots are cooking or ready (multi-pot throughput);
  ev_<event>_ego/_par          overcooked_ai game_stats task-progress events per player: onion_pickup, potting_onion,
                               dish_pickup, soup_pickup, soup_delivery (counts);
  first_delivery_step          0-based step of the first delivery (NaN if none);
  start_ok                     1 if the record's start state equals the layout's reset state (0 otherwise);
  corridor_block_ego/_par      steps t (0..399) on which the player's shortest floor path to its next task target is
                               lengthened or cut by the teammate standing in a 1-wide corridor cell. Exact rule: target
                               tiles by held object (onion -> access tiles of pots accepting onions; dish -> access tiles
                               of ready pots, else of pots filling/cooking, else of all pots; soup -> serving access;
                               empty hand -> onion- and dish-dispenser access tiles); d0 = BFS distance over floor
                               ignoring the teammate, d1 = with the teammate's cell removed; blocked iff the player is
                               not already on a target (d0 > 0), d1 > d0 (or no target reachable) and the teammate's cell
                               is a corridor cell (a floor cell with <= 2 floor neighbours). In Coordination Ring every
                               floor cell is a corridor cell (the ring), so this counts every path blocking there;
                               this is structural: in a ring the players cannot pass each other, so a teammate anywhere
                               on the shorter arc counts;
  corridor_contact_ego/_par    the subset of blocked steps on which the teammate is adjacent (immediate obstruction);
  corridor_block_both          steps on which both players are corridor-blocked by each other (head-on);
  corridor_cutoff_ego/_par     the subset of blocked steps with no target reachable at all (d1 = infinity);
  counter_place_ego/_par       objects put down on a counter (INTERACT facing a counter, held -> none);
  counter_pick_ego/_par        objects picked up from a counter (INTERACT facing a counter, none -> held);
  handoffs_ego_to_par / handoffs_par_to_ego  counter handoffs: an object put on a counter by one player and picked up
                               later by the other (pickups of objects present at the start count for neither);
  handoffs                     the sum; handoff_onion / handoff_dish / handoff_soup by object type;
  handoff_latency_mean         mean steps from placement to the other player's pickup (NaN without handoffs);
  counter_self_ego/_par        objects a player put on a counter and picked up again itself;
  counter_left_end             objects put on counters during the game and still there at the end.
  Structured (not averaged): '_handoffs' = [[t_place, t_pick, 'ego'|'par' (placer), object, [x, y]], ...],
  '_pottings' = {pot: [[t, 'ego'|'par'], ...]}, '_states' (coverage set, for the union).
Layout-specific reading: corridor blocking is the Coordination Ring metric, counter handoffs the Counter Circuit metric
(the centre counters between the two corridors). Both are computed on every layout (Cramped Room: few corridor cells,
handoffs are rare).
"""
from __future__ import annotations

import collections
import contextlib
import io
import json
import math
import os
import sys
from typing import Dict, List

import numpy as np

sys.dont_write_bytecode = True
H = 400
MOVES = {0: (0, -1), 1: (0, 1), 2: (1, 0), 3: (-1, 0)}          # overcooked_ai Action.ALL_ACTIONS: N, S, E, W
STAY, INTERACT = 4, 5
COORD_LAYOUT_VERSION = "2026-12-08.1"
EVENT_KEYS = ("onion_pickup", "potting_onion", "dish_pickup", "soup_pickup", "soup_delivery")
HELD_CODE = {None: 0, "onion": 1, "dish": 2, "soup": 3, "tomato": 4}
HELD_NAME = ("none", "onion", "dish", "soup", "tomato")
LAYOUTS = ("cramped_room", "coordination_ring", "counter_circuit_o_1order")

KEYS = ("team", "deliveries_ego", "deliveries_par", "delivery_share_ego", "potting_share_ego", "cook_role", "serve_role",
        "collisions_ego", "collisions_par", "collision_steps", "deadlock_spells", "deadlock_steps", "recovery_mean",
        "dup_dish_steps", "dup_onion_steps", "idle_ego", "idle_par", "idle_both", "ineffective_ego", "ineffective_par",
        "blocked_interact_ego", "coverage_states", "progress_events")
NEW_KEYS = ("pot_division", "split_fill_steps", "dup_dish_excess_steps", "parallel_cook_steps",
            *[f"ev_{k}_{w}" for k in EVENT_KEYS for w in ("ego", "par")], "first_delivery_step", "start_ok",
            "corridor_block_ego", "corridor_block_par", "corridor_contact_ego", "corridor_contact_par", "corridor_block_both", "corridor_cutoff_ego", "corridor_cutoff_par",
            "counter_place_ego", "counter_place_par", "counter_pick_ego", "counter_pick_par", "handoffs_ego_to_par",
            "handoffs_par_to_ego", "handoffs", "handoff_onion", "handoff_dish", "handoff_soup", "handoff_latency_mean",
            "counter_self_ego", "counter_self_par", "counter_left_end")
_TREE = {"path": None}


def install(tree: str) -> None:
    """Put the directory that contains overcooked/environment.py (the repository root) on sys.path."""
    tree = os.path.abspath(tree)
    if tree not in sys.path:
        sys.path.insert(0, tree)
    _TREE["path"] = tree


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def make_env(layout: str):
    from overcooked.environment import VectorizedOvercooked
    with quiet():
        env = VectorizedOvercooked(layout, num_envs=1, horizon=H, old_dynamics=True, obs_encoding="modern26",
                                   compute_potential=False)
    return env


def norm(x):
    return json.loads(json.dumps(x))


# ============================================================================================================ geometry
class LayoutGeometry:
    """Floor graph, station access tiles, corridor cells and BFS helpers of a layout (from the mdp only)."""

    def __init__(self, mdp, layout: str):
        self.layout = layout
        self.mdp = mdp
        self.X, self.Y = int(mdp.width), int(mdp.height)
        self.floor = sorted(tuple(p) for p in mdp.get_valid_player_positions())
        self.fset = set(self.floor)
        self.dirs = [(0, -1), (0, 1), (1, 0), (-1, 0)]
        self.terrain = mdp.terrain_mtx                                   # [y][x]
        self.pots = [tuple(p) for p in mdp.get_pot_locations()]
        self.serve = [tuple(p) for p in mdp.get_serving_locations()]
        self.dish = [tuple(p) for p in mdp.get_dish_dispenser_locations()]
        self.onion = [tuple(p) for p in mdp.get_onion_dispenser_locations()]
        self.counters = set(tuple(p) for p in mdp.get_counter_locations())
        self.access = {L: [t for t in ((L[0] - d[0], L[1] - d[1]) for d in self.dirs) if t in self.fset]
                       for L in self.pots + self.serve + self.dish + self.onion}
        self.nbrs = {c: [(c[0] + d[0], c[1] + d[1]) for d in self.dirs if (c[0] + d[0], c[1] + d[1]) in self.fset]
                     for c in self.floor}
        self.corridor = set(c for c in self.floor if len(self.nbrs[c]) <= 2)
        self._bfs = {}

    def kind(self, cell) -> str:
        x, y = cell
        if not (0 <= x < self.X and 0 <= y < self.Y):
            return "outside"
        return {"X": "counter", "P": "pot", "O": "onion_disp", "T": "tomato_disp", "D": "dish_disp", "S": "serve",
                " ": "floor"}.get(self.terrain[y][x], "floor")

    def tiles(self, stations) -> set:
        return set(t for L in stations for t in self.access[L])

    def dist(self, src, blocked=None) -> Dict:
        key = (src, blocked)
        if key not in self._bfs:
            seen = {src: 0}
            q = collections.deque([src])
            while q:
                c = q.popleft()
                for nb in self.nbrs[c]:
                    if nb != blocked and nb not in seen:
                        seen[nb] = seen[c] + 1
                        q.append(nb)
            self._bfs[key] = seen
        return self._bfs[key]


def pot_keys(layout_or_geo) -> List[str]:
    pots = layout_or_geo.pots if isinstance(layout_or_geo, LayoutGeometry) else _POTS.get(layout_or_geo, [])
    out = []
    for (x, y) in pots:
        p = f"pot{x}{y}"
        out += [f"{p}_potting_ego", f"{p}_potting_par", f"{p}_share_ego", f"{p}_soup_pickup_ego", f"{p}_soup_pickup_par"]
    return out


_POTS = {"cramped_room": [(2, 0)], "coordination_ring": [(3, 0), (4, 1)], "counter_circuit_o_1order": [(3, 0), (4, 0)]}


def all_keys(layout_or_geo) -> List[str]:
    return list(KEYS) + list(NEW_KEYS) + pot_keys(layout_or_geo)


# ====================================================================================================== reconstruction
def joint_array(s: str) -> np.ndarray:
    j = np.frombuffer(s.encode("ascii"), np.uint8).astype(np.int64) - 48
    return j.reshape(-1, 2)


def _as_struct(x):
    """Records sometimes hold Python-literal strings; parse them (never eval)."""
    if isinstance(x, str):
        import ast
        return ast.literal_eval(x)
    return x


def reconstruct(row: Dict, layout: str, env=None) -> Dict:
    """Re-simulate one game. Returns the 401 states, both players' actions, per-step team sparse reward, the per-seat
    delivery timeline, the game_stats events and 'exact' / 'start_ok'."""
    from overcooked_ai_py.mdp.actions import Action  # noqa: F401  (overcooked.environment imports it too)
    seat = int(row["ego_seat"])
    env = env or make_env(layout)
    env.reset()
    start = norm(env.states()[0].to_dict())
    rec_start = row.get("start_state")
    start_ok = rec_start is None or start == norm(_as_struct(rec_start))
    j = joint_array(row["joint_actions"])
    if len(j) != H:
        raise RuntimeError(f"game has {len(j)} steps")
    states, rew, deliv = [env.states()[0]], np.zeros(H, np.float32), []
    stats = env.envs[0].game_stats
    with quiet():
        for t in range(H):
            _, team, _, _, dones = env.step(j[t:t + 1])
            rew[t] = float(team[0])
            by = env.last_sparse_by_agent[0]
            for s_ in (0, 1):
                if by[s_] > 0:
                    deliv.append([t, s_, float(by[s_])])
            states.append(env.last_terminal_states[0] if dones[0] else env.states()[0])
    rec_deliv = row.get("deliveries")
    rec_deliv = _as_struct(rec_deliv) if rec_deliv is not None else None
    rec_ret = row.get("sparse_return", row.get("team"))
    exact = bool(start_ok and (rec_ret is None or abs(float(rew.sum()) - float(rec_ret)) < 1e-6)
                 and (rec_deliv is None or [list(map(float, x)) for x in rec_deliv] == [list(map(float, x)) for x in deliv]))
    return {"states": states, "ego_action": j[:, seat].copy(), "partner_action": j[:, 1 - seat].copy(), "seat": seat,
            "reward": rew, "deliveries": deliv, "exact": exact, "start_ok": bool(start_ok),
            "return_checked": rec_ret is not None, "start_checked": rec_start is not None,
            "events": {k: [[int(x) for x in stats[k][s_]] for s_ in (0, 1)] for k in EVENT_KEYS if k in stats}}


def pot_status(state, pot):
    obj = state.objects.get(pot)
    if obj is None:
        return "empty", 0
    n = len(obj.ingredients)
    if obj.is_ready:
        return "ready", n
    if obj.is_idle:
        return ("filling" if n > 0 else "empty"), n
    return "cooking", n


def decode_states(states, geo: LayoutGeometry) -> Dict:
    """Per-seat arrays (length 401) from OvercookedState objects."""
    T = len(states)
    pos = np.zeros((2, T, 2), np.int64)
    ori = np.zeros((2, T, 2), np.int64)
    held = np.zeros((2, T), np.int8)
    pst = [[None] * T for _ in geo.pots]
    pn = np.zeros((len(geo.pots), T), np.int64)
    for t, s in enumerate(states):
        for p in (0, 1):
            pl = s.players[p]
            pos[p, t] = pl.position
            ori[p, t] = pl.orientation
            held[p, t] = HELD_CODE[pl.held_object.name if pl.held_object is not None else None]
        for k, L in enumerate(geo.pots):
            pst[k][t], pn[k, t] = pot_status(s, L)
    return {"pos": pos, "ori": ori, "held": held, "pot_state": pst, "pot_n": pn, "T": T}


# ============================================================================================================= metrics
def _runs(mask: np.ndarray) -> List[tuple]:
    out, t = [], 0
    n = len(mask)
    while t < n:
        if mask[t]:
            s = t
            while t < n and mask[t]:
                t += 1
            out.append((s, t))
        else:
            t += 1
    return out


def _needed_tiles(geo, d, t, h):
    """Access tiles of the stations the held object h needs at state t (blocked-INTERACT rule)."""
    pst = [d["pot_state"][k][t] for k in range(len(geo.pots))]
    if h == 1:
        return geo.tiles([L for L, s in zip(geo.pots, pst) if s in ("empty", "filling")])
    if h == 2:
        ready = [L for L, s in zip(geo.pots, pst) if s == "ready"]
        return geo.tiles(ready if ready else geo.pots)
    if h == 3:
        return geo.tiles(geo.serve)
    return set()


def classify_player(acts, me, other, geo, d) -> List[Dict]:
    """One row per INTERACT press of seat `me`, with the ineffective-INTERACT function (module docstring)."""
    held = d["held"][me]
    rows = []
    for t in np.flatnonzero(acts == INTERACT):
        x, y = (int(v) for v in d["pos"][me, t])
        fx, fy = x + int(d["ori"][me, t, 0]), y + int(d["ori"][me, t, 1])
        o = tuple(int(v) for v in d["pos"][other, t])
        kind = "teammate" if (fx, fy) == o else geo.kind((fx, fy))
        h0, h1 = int(held[t]), int(held[t + 1])
        row = {"t": int(t), "kind": kind, "held": HELD_NAME[h0], "eff": h0 != h1}
        if h0 != h1:
            rows.append(row)
            continue
        pst = [d["pot_state"][k][t] for k in range(len(geo.pots))]
        need = _needed_tiles(geo, d, t, h0)
        if h0 == 1 and not any(s in ("empty", "filling") for s in pst):
            fn = "wait_pot_unavailable"
        elif h0 == 2 and not any(s == "ready" for s in pst) and any(s in ("cooking", "filling") for s in pst):
            fn = "wait_for_soup"
        elif o in need:
            reach = geo.dist((x, y), blocked=o)
            others = [n for n in need if n != o and n in reach]
            fn = "no_op_error" if others else "blocked_by_teammate"
        else:
            fn = "no_op_error"
        row["function"] = fn
        rows.append(row)
    return rows


def _targets(geo, d, t, h):
    pst = [d["pot_state"][k][t] for k in range(len(geo.pots))]
    if h == 1:
        return geo.tiles([L for L, s in zip(geo.pots, pst) if s in ("empty", "filling")])
    if h == 2:
        for want in (("ready",), ("cooking", "filling")):
            sel = [L for L, s in zip(geo.pots, pst) if s in want]
            if sel:
                return geo.tiles(sel)
        return geo.tiles(geo.pots)
    if h == 3:
        return geo.tiles(geo.serve)
    if h == 0:
        return geo.tiles(geo.onion + geo.dish)
    return set()


def corridor_blocking(geo, d):
    """Per seat: (blocked mask, cutoff mask, contact mask) over t = 0..H-1 (rule in the module docstring)."""
    out = {}
    for me in (0, 1):
        other = 1 - me
        blk, cut, con = np.zeros(H, bool), np.zeros(H, bool), np.zeros(H, bool)
        for t in range(H):
            p = tuple(int(v) for v in d["pos"][me, t])
            o = tuple(int(v) for v in d["pos"][other, t])
            if o not in geo.corridor:
                continue
            tg = _targets(geo, d, t, int(d["held"][me, t]))
            if not tg or p in tg:
                continue
            d0m = geo.dist(p)
            d0 = min((d0m[x] for x in tg if x in d0m), default=None)
            if d0 is None:
                continue
            d1m = geo.dist(p, blocked=o)
            d1 = min((d1m[x] for x in tg if x in d1m and x != o), default=None)
            if d1 is None:
                blk[t] = cut[t] = True
            elif d1 > d0:
                blk[t] = True
            if blk[t] and abs(p[0] - o[0]) + abs(p[1] - o[1]) == 1:
                con[t] = True
        out[me] = (blk, cut, con)
    return out


def counter_use(geo, d, acts):
    """Counter placements / pickups per seat and handoffs between players (processed P0 then P1 within a step, the
    order in which overcooked_ai resolves the two INTERACTs)."""
    on = {}                                   # cell -> (placer seat, object code, t)
    place, pick, selfuse = [0, 0], [0, 0], [0, 0]
    hand = []
    for t in range(H):
        for p in (0, 1):
            if acts[p][t] != INTERACT:
                continue
            x, y = (int(v) for v in d["pos"][p, t])
            c = (x + int(d["ori"][p, t, 0]), y + int(d["ori"][p, t, 1]))
            if c not in geo.counters:
                continue
            h0, h1 = int(d["held"][p, t]), int(d["held"][p, t + 1])
            if h0 and not h1:
                place[p] += 1
                on[c] = (p, h0, t)
            elif h1 and not h0:
                pick[p] += 1
                prev = on.pop(c, None)
                if prev is None:
                    continue
                if prev[0] == p:
                    selfuse[p] += 1
                else:
                    hand.append((prev[2], t, prev[0], prev[1], c))
    return place, pick, selfuse, hand, len(on)


def metrics(ep: Dict, geo: LayoutGeometry) -> Dict:
    """Coordination metrics of one reconstructed game (module docstring)."""
    d = decode_states(ep["states"], geo)
    ea, pa = ep["ego_action"], ep["partner_action"]
    seat = ep["seat"]
    par = 1 - seat
    pos_e, pos_p = d["pos"][seat], d["pos"][par]
    fset = geo.fset
    Y = geo.Y

    def collisions(a, me, other):
        c = np.zeros(H, bool)
        for t in range(H):
            if a[t] in MOVES:
                dx, dy = MOVES[int(a[t])]
                tgt = (int(me[t, 0]) + dx, int(me[t, 1]) + dy)
                if tgt in fset and (me[t + 1] == me[t]).all() and (
                        tgt == tuple(int(v) for v in other[t]) or tgt == tuple(int(v) for v in other[t + 1])):
                    c[t] = True
        return c
    ce, cp = collisions(ea, pos_e, pos_p), collisions(pa, pos_p, pos_e)
    cboth = ce | cp
    eh, ph = d["held"][seat].astype(int), d["held"][par].astype(int)
    prog = np.zeros(H, bool)
    for h_ in (eh, ph):
        prog |= (h_[:-1] != h_[1:])
    for t, _, _ in ep["deliveries"]:
        prog[t] = True
    for s_ in (0, 1):
        for t in ep.get("events", {}).get("potting_onion", [[], []])[s_]:
            if 0 <= t < H:
                prog[t] = True
    rec = []
    for s, e in _runs(cboth):
        nxt = np.flatnonzero(prog[e:])
        rec.append(float(nxt[0] + 1) if len(nxt) else float(H - e))
    spells = [(s, e) for s, e in _runs(cboth) if e - s >= 5]
    m = {"team": float(ep["reward"].sum())}
    dl = np.array([x[1] for x in ep["deliveries"]], int)
    m["deliveries_ego"] = float((dl == seat).sum())
    m["deliveries_par"] = float((dl == par).sum())
    tot = m["deliveries_ego"] + m["deliveries_par"]
    m["delivery_share_ego"] = m["deliveries_ego"] / tot if tot else float("nan")
    ev = ep.get("events", {})
    pot_e = float(len(ev["potting_onion"][seat])) if "potting_onion" in ev else float("nan")
    pot_p = float(len(ev["potting_onion"][par])) if "potting_onion" in ev else float("nan")
    m["potting_ego"], m["potting_par"] = pot_e, pot_p
    m["potting_share_ego"] = pot_e / (pot_e + pot_p) if pot_e + pot_p else float("nan")
    m["cook_role"] = float(m["potting_share_ego"] >= 2 / 3) if m["potting_share_ego"] == m["potting_share_ego"] else float("nan")
    m["serve_role"] = float(m["delivery_share_ego"] >= 2 / 3) if m["delivery_share_ego"] == m["delivery_share_ego"] else float("nan")
    m["collisions_ego"], m["collisions_par"] = float(ce.sum()), float(cp.sum())
    m["collision_steps"] = float(cboth.sum())
    m["deadlock_spells"] = float(len(spells))
    m["deadlock_steps"] = float(sum(e - s for s, e in spells))
    m["recovery_mean"] = float(np.mean(rec)) if rec else float("nan")
    m["dup_dish_steps"] = float(((eh == 2) & (ph == 2)).sum())
    npots = len(geo.pots)
    cap = np.zeros(d["T"], np.int64)
    for k in range(npots):
        st = d["pot_state"][k]
        cap += np.array([(3 - d["pot_n"][k, t]) if st[t] in ("empty", "filling") else 0 for t in range(d["T"])])
    m["dup_onion_steps"] = float(((eh == 1) & (ph == 1) & (cap == 1)).sum())
    m["idle_ego"] = float(np.mean(ea == STAY))
    m["idle_par"] = float(np.mean(pa == STAY))
    m["idle_both"] = float(np.mean((ea == STAY) & (pa == STAY)))
    ce_rows = classify_player(ea, seat, par, geo, d)
    cp_rows = classify_player(pa, par, seat, geo, d)
    m["ineffective_ego"] = float(sum(not r["eff"] for r in ce_rows))
    m["ineffective_par"] = float(sum(not r["eff"] for r in cp_rows))
    m["blocked_interact_ego"] = float(sum((not r["eff"]) and r["function"] == "blocked_by_teammate" for r in ce_rows))
    m["blocked_interact_par"] = float(sum((not r["eff"]) and r["function"] == "blocked_by_teammate" for r in cp_rows))
    pot_str = ([str(x) for x in d["pot_state"][0]] if npots == 1 else
               ["|".join(d["pot_state"][k][t] for k in range(npots)) for t in range(d["T"])])
    cell_e = pos_e[:, 0] * Y + pos_e[:, 1]
    cell_p = pos_p[:, 0] * Y + pos_p[:, 1]
    js = set(zip(cell_e.tolist(), cell_p.tolist(), eh.tolist(), ph.tolist(), pot_str))
    m["coverage_states"] = float(len(js))
    m["progress_events"] = float(prog.sum())
    m["_states"] = sorted((int(a), int(b), int(c), int(e), str(f)) for a, b, c, e, f in js)

    # ------------------------------------------------------------------ new: per pot, multi-pot duplication, events
    who = {seat: "ego", par: "par"}
    pottings = {L: [] for L in geo.pots}
    pick = {L: [0, 0] for L in geo.pots}

    def faced(p, t):
        return (int(d["pos"][p, t, 0] + d["ori"][p, t, 0]), int(d["pos"][p, t, 1] + d["ori"][p, t, 1]))
    for s_ in (0, 1):
        for t in ev.get("potting_onion", [[], []])[s_]:
            c = faced(s_, t)
            if c in pottings:
                pottings[c].append([int(t), who[s_]])
        for t in ev.get("soup_pickup", [[], []])[s_]:
            c = faced(s_, t)
            if c in pick:
                pick[c][0 if s_ == seat else 1] += 1
    own = {"ego": collections.Counter(), "par": collections.Counter()}
    for L in geo.pots:
        p = f"pot{L[0]}{L[1]}"
        ne = float(sum(1 for _, w in pottings[L] if w == "ego"))
        npar = float(sum(1 for _, w in pottings[L] if w == "par"))
        own["ego"][L] += ne
        own["par"][L] += npar
        m[f"{p}_potting_ego"], m[f"{p}_potting_par"] = ne, npar
        m[f"{p}_share_ego"] = ne / (ne + npar) if ne + npar else float("nan")
        m[f"{p}_soup_pickup_ego"], m[f"{p}_soup_pickup_par"] = float(pick[L][0]), float(pick[L][1])
    te, tp = sum(own["ego"].values()), sum(own["par"].values())
    if npots >= 2 and te >= 2 and tp >= 2:
        de, dp = own["ego"].most_common(1)[0], own["par"].most_common(1)[0]
        m["pot_division"] = float(de[0] != dp[0] and de[1] / te >= 2 / 3 and dp[1] / tp >= 2 / 3)
    else:
        m["pot_division"] = float("nan")
    states_t = [[d["pot_state"][k][t] for k in range(npots)] for t in range(H)]
    m["split_fill_steps"] = float(sum(sum(s == "filling" for s in st) >= 2 for st in states_t))
    busy = np.array([sum(s in ("cooking", "ready") for s in st) for st in states_t])
    m["dup_dish_excess_steps"] = float(((eh[:H] == 2) & (ph[:H] == 2) & (busy < 2)).sum())
    m["parallel_cook_steps"] = float((busy >= 2).sum())
    for k in EVENT_KEYS:
        m[f"ev_{k}_ego"] = float(len(ev[k][seat])) if k in ev else float("nan")
        m[f"ev_{k}_par"] = float(len(ev[k][par])) if k in ev else float("nan")
    m["first_delivery_step"] = float(min(x[0] for x in ep["deliveries"])) if ep["deliveries"] else float("nan")
    m["start_ok"] = float(ep.get("start_ok", True))
    cb = corridor_blocking(geo, d)
    m["corridor_block_ego"], m["corridor_block_par"] = float(cb[seat][0].sum()), float(cb[par][0].sum())
    m["corridor_contact_ego"], m["corridor_contact_par"] = float(cb[seat][2].sum()), float(cb[par][2].sum())
    m["corridor_block_both"] = float((cb[seat][0] & cb[par][0]).sum())
    m["corridor_cutoff_ego"], m["corridor_cutoff_par"] = float(cb[seat][1].sum()), float(cb[par][1].sum())
    acts = {seat: ea, par: pa}
    place, pk, selfuse, hand, left = counter_use(geo, d, acts)
    m["counter_place_ego"], m["counter_place_par"] = float(place[seat]), float(place[par])
    m["counter_pick_ego"], m["counter_pick_par"] = float(pk[seat]), float(pk[par])
    m["handoffs_ego_to_par"] = float(sum(1 for h in hand if h[2] == seat))
    m["handoffs_par_to_ego"] = float(sum(1 for h in hand if h[2] == par))
    m["handoffs"] = float(len(hand))
    for code, nm in ((1, "onion"), (2, "dish"), (3, "soup")):
        m[f"handoff_{nm}"] = float(sum(1 for h in hand if h[3] == code))
    m["handoff_latency_mean"] = float(np.mean([h[1] - h[0] for h in hand])) if hand else float("nan")
    m["counter_self_ego"], m["counter_self_par"] = float(selfuse[seat]), float(selfuse[par])
    m["counter_left_end"] = float(left)
    m["_handoffs"] = [[int(h[0]), int(h[1]), who[h[2]], HELD_NAME[h[3]], list(h[4])] for h in hand]
    m["_pottings"] = {f"{L[0]},{L[1]}": v for L, v in pottings.items()}
    return m


def score_row(row: Dict, layout: str, geo: LayoutGeometry = None, env=None) -> Dict:
    env = env or make_env(layout)
    geo = geo or LayoutGeometry(env.mdp, layout)
    ep = reconstruct(row, layout, env)
    m = metrics(ep, geo)
    m["exact"] = ep["exact"]
    m["exact_checks"] = {"start": ep["start_checked"], "return": ep["return_checked"]}
    return m


# =========================================================================================================== summaries
def mean_ci(x) -> List:
    x = np.asarray([v for v in x if v is not None and v == v], float)
    if len(x) == 0:
        return [None, None, None, None, 0]
    mu = float(x.mean())
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    se = sd / math.sqrt(len(x)) if len(x) > 1 else 0.0
    return [mu, mu - 1.96 * se, mu + 1.96 * se, sd, int(len(x))]


def summarise(ms: List[Dict], keys) -> Dict:
    out = {k: mean_ci([m.get(k) for m in ms]) for k in keys}
    union = set()
    for m in ms:
        union |= {tuple(s) for s in m.get("_states", [])}
    out["coverage_union"] = len(union)
    out["n_games"] = len(ms)
    cells = collections.Counter()
    for m in ms:
        for h in m.get("_handoffs", []):
            cells[f"{h[4][0]},{h[4][1]}"] += 1
    out["handoff_cells"] = dict(cells.most_common())
    return out


def layout_header(layout: str, geo: LayoutGeometry = None) -> Dict:
    env = make_env(layout) if geo is None else None
    geo = geo or LayoutGeometry(env.mdp, layout)
    if env is None:
        env = make_env(layout)
    env.reset()
    return {"layout": layout, "pots": [list(p) for p in geo.pots], "serve": [list(p) for p in geo.serve],
            "dish_dispensers": [list(p) for p in geo.dish], "onion_dispensers": [list(p) for p in geo.onion],
            "floor": [list(p) for p in geo.floor], "corridor_cells": sorted(list(c) for c in geo.corridor),
            "access_tiles": {f"{k[0]},{k[1]}": [list(t) for t in v] for k, v in geo.access.items()},
            "start_state": norm(env.states()[0].to_dict()), "coord_layout_version": COORD_LAYOUT_VERSION}
