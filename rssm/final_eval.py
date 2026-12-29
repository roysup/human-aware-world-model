"""Final evaluation of ONE fixed checkpoint against BC_train and the held-out H_proxy.

This is the ONLY code path allowed to load H_proxy (see the firewall in
rssm.partners). It is run once, on the checkpoint fixed in advance by rule
(the final checkpoint of each run), never to choose between checkpoints, runs
or hyperparameters. Every call is appended to
<checkpoint dir>/final_eval_ledger.jsonl, and a warning is printed if a run
directory has already been evaluated at a different checkpoint.

Protocol
--------
conditions   {BC_train, H_proxy} x {ego seat P0, ego seat P1}; the ego seat is
             fixed for all episodes of a condition
episodes     --num-episodes per condition (default 40, as in Carroll's released code: 40 games
             per seed per seat), horizon 400, --layout (a layout with a pinned BC_train and
             H_proxy; the Counter Circuit pins are registered at run time by the release's
             train / evaluate wrappers), old_dynamics=True (same env as training)
ego agent    --ckpt: WM/HAWM, RSSM posterior with SAMPLED categorical latents and sampled
             actions (as in collection, training, monitoring and DreamerV3;
             --latent-mode selects argmax latents instead and is recorded);
             --ppo-ckpt: PPO_BC policy, sampled actions.
             The observation encoding is the one the checkpoint was trained with
             (the common modern 26-channel encoding for the Carroll-protocol runs).
             --baseline stay: an ego that always STAYs (partner-alone floor);
             --baseline bc_train: the pinned BC_train as the ego, acting on the real state with
             the 2019 unstuck rule (Carroll's "BC + H_proxy" reference)
partner      CarrollBCAgent (stochastic, 2019 unstuck rule), one per (env, seat),
             reset at every episode boundary
seeds        each condition gets its own seed, derived from (--seed, partner, seat),
             for the torch RNG (the WM ego's latent and action samples) and the partner
             RNG streams, so a condition is reproducible on its own (same device and
             software) and does not depend on evaluation order; the seeds are recorded
records      every evaluated game of a --ckpt (WM/HAWM) or --ppo-ckpt (PPO_BC) evaluation,
             BC_train and H_proxy, both seats: <out-json stem>_replays.json (format
             cp1_replay_v2: start state, joint actions, scores, seats, learner seed, partner
             file + SHA-256, delivery timeline, partner unstuck steps); no video is rendered
reported     per condition: n, mean, sd, se, median, min, max of team sparse return,
             plus shaped and dense; delivery reward credited to the ego and to the
             partner seat (who delivered); action histograms; partner unstuck rate.
             Pooled per partner over both seats (2N episodes); the seat gap P0 - P1;
             the ego's share of all deliveries per partner

Usage:
    python -m rssm.final_eval \\
        --ckpt <run>/dreamer_actor_step500000.pt \\
        --layout cramped_room --num-episodes 40 --num-envs 10 --seed 2026 \\
        --out-json <run>/final_eval_step500000.json

    python -m rssm.final_eval --ppo-ckpt <run>/ppo_bc_final.pt --layout cramped_room \\
        --num-episodes 40 --num-envs 10 --seed 2026 --out-json <run>/final_eval_ppo_bc_final.json

    # partner-alone floor (ego always STAYs; no checkpoint), same protocol:
    python -m rssm.final_eval --baseline stay --num-episodes 40 --num-envs 10 --seed 2026 \\
        --out-json <out_dir>/final_eval_baseline_stay.json

    # BC_train as the ego (Carroll's BC + H_proxy reference), same protocol:
    python -m rssm.final_eval --baseline bc_train --num-episodes 40 --num-envs 10 --seed 2026 \\
        --out-json <out_dir>/final_eval_baseline_bc_train.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from .eval import ConstantActor, RSSMACActor, evaluate, load_wm, load_actor, _stats
from .partners import (CarrollBCPartner, sha256_file, model_dir, selected_bc_train,
                       selected_bc_train_path)

# Pinned H_proxy per layout (Carroll's released recipe, selected manually from the trained candidates; record:
# bc_models/carroll_recipe_<layout>/manual_selection.json). Known only to this module. Forced Coordination has no
# pinned H_proxy; the Counter Circuit pin is registered at run time by the release's train / evaluate wrappers.
SELECTED_H_PROXY_BY_LAYOUT = {
    "cramped_room": {"file": "h_proxy_seed2652.npz",
                     "sha256": "4518cc947e38eaf86a3419325c19a8f231422e2ce3245e3f1276305508ff0097"},
    "asymmetric_advantages": {"file": "h_proxy_seed1965.npz",
                              "sha256": "ede805929f4f03fcc311a62fbd9614d4cfc3be8f69af881b5c3bb149bc1593c4"},
    "coordination_ring": {"file": "h_proxy_seed6440.npz",
                          "sha256": "493debe42eacdcbb17d6df8099cf23acb18f56ff34e59b5bc86e6a7567e21903"},
}
# Superseded H_proxy pins (models of an earlier cross-validation recipe), kept for reference only; never loaded.
SUPERSEDED_H_PROXY_PINS = {
    "cramped_room": {"file": "h_proxy_seed1965.npz",
                     "sha256": "e4f200ef69d2a02f390806900e4dcb79c872c37217af66938e7a2a9946f3e8b1"},
    "asymmetric_advantages": {"file": "h_proxy_seed2652.npz",
                              "sha256": "ec75e075d754ec1aa855e1ae3a5c3ec0c30c52ad1c04fa611e00d5b09e94d8b9"},
    "coordination_ring": {"file": "h_proxy_seed2652.npz",
                          "sha256": "10a7ec6af47df02fcc29838cdecd916aa70ac8691fcd791d63d4bec28564bc0c"},
    "forced_coordination": {"file": "h_proxy_seed6647.npz",
                            "sha256": "ce03a18f3a551f13931ee8164ec40276821a9de443d950dc790292305aac36dc"},
    "counter_circuit_o_1order": {"file": "h_proxy_seed1965.npz",
                                 "sha256": "2f3a73756089b5afa892c5d2466840cf5e1791d49c7ba168cd5c2db6150b2e52"},
}
SELECTED_H_PROXY = SELECTED_H_PROXY_BY_LAYOUT["cramped_room"]       # back-compat


def selected_h_proxy(layout: str) -> Dict:
    if layout not in SELECTED_H_PROXY_BY_LAYOUT:
        raise SystemExit(f"[final_eval] no frozen H_proxy for layout {layout!r}")
    return SELECTED_H_PROXY_BY_LAYOUT[layout]


ROLES = ("bc_train", "h_proxy")
_ROLE_ID = {"bc_train": 0, "h_proxy": 1}
NUM_EPISODES_DEFAULT = 40       # as in Carroll's released code: 40 games per seed per seat
_EGO_STREAM = 7                 # SeedSequence tag for the BC_train ego's agents (distinct from the partner's)


class BCEgoActor:
    """BC_train as the EGO for the reference evaluation (Carroll's "BC + H_proxy" bar): one
    CarrollBCAgent per (env, seat) acting on the real OvercookedState, 2019 unstuck rule, reset every
    episode -- exactly like the partner, but in the ego seat and with its own RNG streams."""

    state_based = True

    def __init__(self, model_path: str, layout: str, num_envs: int, seed: int):
        ego_seed = int(np.random.SeedSequence([int(seed), _EGO_STREAM]).generate_state(1)[0])
        self.agent = CarrollBCPartner(model_path, layout, num_envs, seed=ego_seed, purpose="final_eval")
        if self.agent.dataset != "bc_train":
            raise SystemExit(f"[final_eval] FATAL: the reference ego must be a BC_train model, got {self.agent.dataset}")

    def act_states(self, states, ego_seat) -> torch.Tensor:
        return torch.from_numpy(self.agent.act(None, states, np.asarray(ego_seat)))

    def act(self, ai_obs):
        raise RuntimeError("BCEgoActor acts on states (evaluate() calls act_states)")

    def post_step(self, ai_action, partner_action) -> None:
        pass

    def reset_done(self, done_mask) -> None:
        self.agent.reset(done_mask)


def condition_seed(seed: int, role: str, seat: int) -> int:
    ss = np.random.SeedSequence([int(seed), _ROLE_ID[role], int(seat)])
    return int(ss.generate_state(1)[0])


def _verify(path: str, expected: Dict, role: str, allow_unselected: bool) -> str:
    sha = sha256_file(path)
    if sha != expected["sha256"]:
        msg = (f"{role} model {path} (sha256 {sha[:12]}...) is not the pinned "
               f"{expected['file']} ({expected['sha256'][:12]}...)")
        if not allow_unselected:
            raise SystemExit(f"[final_eval] FATAL: {msg}. Pass --allow-unselected-models to override.")
        print(f"[final_eval] WARNING: {msg}")
    return sha


def _ledger(ckpt_path: str, entry: Dict) -> None:
    path = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "final_eval_ledger.jsonl")
    previous = []
    if os.path.exists(path):
        with open(path) as f:
            previous = [json.loads(l) for l in f if l.strip()]
    others = sorted({p["ckpt_sha256"] for p in previous} - {entry["ckpt_sha256"]})
    if others:
        print(f"[final_eval] WARNING: this run directory was already evaluated on H_proxy at "
              f"{len(others)} other checkpoint(s) (see {path}). Choosing among them by H_proxy "
              f"score would be test-set selection.")
    same = [p for p in previous if p["ckpt_sha256"] == entry["ckpt_sha256"]
            and (p.get("seed"), p.get("num_episodes")) != (entry["seed"], entry["num_episodes"])]
    if same:
        print(f"[final_eval] WARNING: this checkpoint was already evaluated with a different "
              f"--seed / --num-episodes (see {path}). Report the fixed setting, not the best one.")
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


# Replay format: every evaluated game (BC_train and H_proxy, both seats), each row self-describing (learner seed,
# partner role / file / SHA-256, seats, index), with the delivery timeline and the partner's unstuck-rule steps.
# (Format v1 held the PPO_BC + H_proxy games only.)
REPLAY_FORMAT = "cp1_replay_v2"


def representative_games(returns):
    """(median-scoring, best, worst) episode indices; ties -> the lowest index. The same rule as
    human_proxy.review_candidates.representative_games (the human-model review pages)."""
    r = np.asarray(returns, float)
    med = float(np.median(r))
    return {"median": int(np.argmin(np.abs(r - med))), "best": int(np.argmax(r)), "worst": int(np.argmin(r))}


def _overcooked_version():
    try:
        from importlib.metadata import version
        for name in ("overcooked_ai", "overcooked-ai"):
            try:
                return version(name)
            except Exception:
                continue
    except Exception:
        pass
    return None


def write_replays(path: str, args, ckpt_info: Dict, partners: Dict, conditions: Dict, episodes: Dict) -> Dict:
    """Compact replay records of the recorded conditions (every game of a PPO_BC or WM/HAWM evaluation: BC_train and
    H_proxy, both seats), written AFTER the
    evaluation: every game's start state and joint actions (the 2019-dynamics environment is deterministic, so
    these reproduce the game exactly), its scores, and the representative games of each condition (median,
    best, worst; selected only now, from the finished evaluation). Never raises: the evaluation results do not
    depend on it."""
    try:
        conds = {}
        learner_seed = ckpt_info.get("seed")
        for k, eps in episodes.items():
            c = conditions[k]
            part = {"role": c["role"], "file": os.path.basename(partners[c["role"]]["path"]),
                    "sha256": partners[c["role"]]["sha256"]}
            rows = [{"index": j, "learner_seed": learner_seed, "partner_role": c["role"], "ego_seat": e["ego_seat"],
                     "partner_seat": 1 - e["ego_seat"], "sparse_return": c["sparse_returns"][j],
                     "ego_sparse_return": c["ego_sparse_returns"][j],
                     "partner_sparse_return": c["partner_sparse_returns"][j],
                     "shaped_return_ego": c["shaped_returns"][j],
                     "deliveries": e.get("deliveries"), "partner_unstuck_steps": e.get("partner_unstuck_steps"),
                     "start_state": e["start_state"], "joint_actions": e["joint_actions"]}
                    for j, e in enumerate(eps)]
            if len(rows) != c["n_episodes"]:
                raise RuntimeError(f"{k}: {len(rows)} records for {c['n_episodes']} episodes")
            conds[k] = {"role": c["role"], "partner": part, "ego_seat": c["ego_seat"], "partner_seat": c["partner_seat"],
                        "seed": c["seed"], "representative": representative_games(c["sparse_returns"]),
                        "episodes": rows}
        rec = {"format": REPLAY_FORMAT, "layout": args.layout, "horizon": args.horizon, "old_dynamics": True,
               "learner_seed": learner_seed,
               "deliveries_encoding": "[step, seat, reward]: step = 0-based index of the joint action whose transition "
                                      "earned the sparse reward; seat 0 = P0",
               "partner_unstuck_steps_encoding": "0-based steps at which the BC partner's unstuck rule fired",
               "overcooked_ai_version": _overcooked_version(),
               "joint_actions_encoding": "two digits per step, P0 then P1; overcooked_ai Action.ALL_ACTIONS "
                                         "indices: 0 N, 1 S, 2 E, 3 W, 4 STAY, 5 INTERACT",
               "selection": "after the evaluation, per condition: the median-scoring game (closest to the median), "
                            "the best and the worst game by team sparse return; ties -> the lowest index",
               "eval_seed": args.seed, "checkpoint": ckpt_info, "partners": partners, "conditions": conds,
               "ego_selection": {"latent_mode_argmax": bool(getattr(args, "latent_mode", False)),
                                 "ai_argmax": bool(getattr(args, "ai_argmax", False))},
               "time": datetime.datetime.now().isoformat(timespec="seconds")}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(rec, f, separators=(",", ":"))
        os.replace(tmp, path)
        print(f"[final_eval] wrote replay records {path}")
        return {"file": os.path.basename(path), "sha256": sha256_file(path),
                "representative": {k: v["representative"] for k, v in conds.items()}}
    except Exception as e:                       # noqa: BLE001 -- the evaluation itself is already complete
        print(f"[final_eval] WARNING: replay records not written ({type(e).__name__}: {e}); "
              f"the evaluation results are unaffected")
        return {"error": f"{type(e).__name__}: {e}"}


@torch.no_grad()
def run_condition(make_ego, model_path: str, role: str, seat: int, args, device, record: bool = False) -> Dict:
    s = condition_seed(args.seed, role, seat)
    torch.manual_seed(s)
    partner = CarrollBCPartner(model_path, args.layout, args.num_envs, seed=s, purpose="final_eval")
    if partner.dataset != role:
        raise SystemExit(f"[final_eval] FATAL: {model_path} has dataset {partner.dataset!r}, expected {role!r}")
    ai_actor = make_ego(s)          # fresh ego state per condition (s: the condition's seed)
    t0 = time.time()
    res = evaluate(ai_actor=ai_actor, partner=partner, layout=args.layout,
                   num_episodes=args.num_episodes, horizon=args.horizon,
                   num_envs=args.num_envs, seed=s, device=device, ego_seat=seat,
                   obs_encoding=getattr(args, "obs_encoding", "modern26"), record_episodes=record)
    if res["n_episodes"] != args.num_episodes or any(x != seat for x in res["ego_seat_per_episode"]):
        raise RuntimeError(f"condition {role}|P{seat}: wrong episode count or ego seat")
    stuck = sum(a.n_stuck for row in partner.agents for a in row)
    acts = sum(a.n_actions for row in partner.agents for a in row)
    extra = {"episodes": res["episodes"]} if record else {}      # popped before the JSON is written
    return {**extra, "role": role, "ego_seat": seat, "partner_seat": 1 - seat, "seed": s,
            "n_episodes": res["n_episodes"],
            "sparse": res["by_signal"]["sparse"], "shaped": res["by_signal"]["shaped"],
            "dense": res["by_signal"]["dense"],
            "sparse_returns": res["sparse_returns"], "shaped_returns": res["shaped_returns"],
            "ego_sparse_returns": res["ego_sparse_returns"],
            "partner_sparse_returns": res["partner_sparse_returns"],
            "ego_action_counts": res["ego_action_counts"],
            "partner_action_counts": res["partner_action_counts"],
            "partner_unstuck_rate": stuck / max(acts, 1), "seconds": time.time() - t0}


def aggregate(conditions: Dict):
    """Pooled stats over both seats, seat gap P0 - P1 (± SE), and the ego's share of deliveries."""
    pooled, seat_gap, ego_share = {}, {}, {}
    for role in ROLES:
        c0, c1 = conditions[f"{role}|P0"], conditions[f"{role}|P1"]
        a, b = np.array(c0["sparse_returns"], float), np.array(c1["sparse_returns"], float)
        pooled[role] = _stats(np.concatenate([a, b]))
        s0, s1 = _stats(a), _stats(b)
        seat_gap[role] = {"p0_minus_p1": s0["mean"] - s1["mean"],
                          "se": float(np.sqrt(s0["se"] ** 2 + s1["se"] ** 2))}
        ego = float(np.sum(c0["ego_sparse_returns"]) + np.sum(c1["ego_sparse_returns"]))
        tot = float(a.sum() + b.sum())
        ego_share[role] = ego / tot if tot > 0 else float("nan")
    return pooled, seat_gap, ego_share


def main(argv=None):
    p = argparse.ArgumentParser(description="Final evaluation (BC_train and H_proxy, P0 and P1).")
    who = p.add_mutually_exclusive_group(required=True)
    who.add_argument("--ckpt", help="ONE actor checkpoint (dreamer_actor_step{N}.pt).")
    who.add_argument("--ppo-ckpt", help="ONE PPO_BC policy checkpoint (ppo_bc_final.pt).")
    who.add_argument("--baseline", choices=["stay", "bc_train"],
                     help="No checkpoint. 'stay': an ego that always STAYs, i.e. what each partner achieves "
                          "alone (the floor for judging the ego's contribution). 'bc_train': the pinned "
                          "BC_train as the ego (Carroll's BC + H_proxy reference).")
    p.add_argument("--layout", default="cramped_room")
    p.add_argument("--num-episodes", type=int, default=NUM_EPISODES_DEFAULT,
                   help="per (partner, seat) condition (default 40, Carroll's released-code protocol)")
    p.add_argument("--num-envs", type=int, default=10)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bc-train", default=None, help="default: the layout's pinned BC_train")
    p.add_argument("--h-proxy", default=None, help="default: the layout's pinned H_proxy")
    p.add_argument("--allow-unselected-models", action="store_true")
    p.add_argument("--allow-nonfinal-checkpoint", action="store_true",
                   help="Permit a checkpoint whose step != the run's --total-env-steps. The "
                        "fixed protocol evaluates the final checkpoint only.")
    p.add_argument("--latent-mode", action=argparse.BooleanOptionalAction, default=False,
                   help="argmax posterior latents (option; default since 25 Oct 2026: sampled latents, as in "
                        "collection, training, monitoring and DreamerV3)")
    p.add_argument("--ai-argmax", action="store_true", help="argmax ego actions (default: sample)")
    p.add_argument("--out-json", default=None)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args(argv)
    if args.num_episodes % args.num_envs:
        raise SystemExit("--num-episodes must be a multiple of --num-envs (all envs finish together)")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    sel_bc, sel_hp = selected_bc_train(args.layout), selected_h_proxy(args.layout)
    args.bc_train = args.bc_train or selected_bc_train_path(args.layout)
    args.h_proxy = args.h_proxy or os.path.join(model_dir(args.layout), sel_hp["file"])
    paths = {"bc_train": args.bc_train, "h_proxy": args.h_proxy}
    shas = {"bc_train": _verify(args.bc_train, sel_bc, "BC_train", args.allow_unselected_models),
            "h_proxy": _verify(args.h_proxy, sel_hp, "H_proxy", args.allow_unselected_models)}

    if args.baseline == "stay":
        ckpt_info = {"baseline": "stay", "description": "ego always STAYs: partner-alone floor"}
        make_ego = lambda _s: ConstantActor(4, device)
        print("[final_eval] baseline: STAY ego (partner alone)")
    elif args.baseline == "bc_train":
        ckpt_info = {"baseline": "bc_train", "description": "ego = the pinned BC_train (Carroll's BC + H_proxy "
                                                            "reference; BC_train | P* rows are BC_train self-play)",
                     "path": os.path.abspath(args.bc_train), "sha256": shas["bc_train"]}
        make_ego = lambda s: BCEgoActor(args.bc_train, args.layout, args.num_envs, seed=s)
        print(f"[final_eval] baseline: BC_train ego ({os.path.basename(args.bc_train)})")
    elif args.ppo_ckpt:
        from ppo_bc.train import load_policy, PPOActorAdapter
        net, ck = load_policy(args.ppo_ckpt, device)
        args.obs_encoding = ck["obs_encoding"]
        ckpt_sha = sha256_file(args.ppo_ckpt)
        trained_with = ck.get("partner") or {}
        trained_with_selected = trained_with.get("sha256") == sel_bc["sha256"]
        if not trained_with_selected:
            print(f"[final_eval] WARNING: PPO_BC was not trained with the pinned BC_train "
                  f"(training partner: {trained_with}). Results are not main-experiment results.")
        overrides = ck["config"].get("overrides") or {}
        if overrides:
            print(f"[final_eval] WARNING: PPO_BC run used non-Carroll settings {overrides} (smoke/test run).")
        ckpt_info = {"path": os.path.abspath(args.ppo_ckpt), "sha256": ckpt_sha, "algo": "ppo_bc",
                     "step": ck["env_steps"], "iteration": ck["iteration"], "variant": "ppo_bc",
                     "layout": ck["layout"], "training_partner": trained_with,
                     "trained_with_selected_bc_train": trained_with_selected,
                     "total_env_steps": ck["total_env_steps"], "seed": ck["seed"],
                     "obs_encoding": ck["obs_encoding"], "seat_protocol": ck["seat_protocol"],
                     "partner_memory": ck["partner_memory"], "config_overrides": overrides,
                     "coef_source": ck.get("coef_source"), "effective": ck.get("effective")}
        if ck["layout"] != args.layout:
            raise SystemExit(f"[final_eval] FATAL: checkpoint layout {ck['layout']} != {args.layout}")
        if int(ck["env_steps"]) < int(ck["total_env_steps"]):
            msg = (f"checkpoint step {ck['env_steps']} is not the run's final step {ck['total_env_steps']}; "
                   f"the fixed protocol evaluates the final checkpoint only")
            if not args.allow_nonfinal_checkpoint:
                raise SystemExit(f"[final_eval] FATAL: {msg}. Pass --allow-nonfinal-checkpoint to override.")
            print(f"[final_eval] WARNING: {msg}.")
        print(f"[final_eval] PPO_BC checkpoint {ckpt_info['path']} (step {ck['env_steps']}, iteration {ck['iteration']})")
        _ledger(args.ppo_ckpt, {"time": datetime.datetime.now().isoformat(timespec="seconds"),
                                "ckpt": ckpt_info["path"], "ckpt_sha256": ckpt_sha, "seed": args.seed,
                                "num_episodes": args.num_episodes, "out_json": args.out_json})
        make_ego = lambda _s: PPOActorAdapter(net, device)
    else:
        ac_ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        rssm, wm_ckpt = load_wm(ac_ckpt, device, ac_path=args.ckpt)
        args.obs_encoding = rssm.obs_encoding
        actor, _ = load_actor(args.ckpt, rssm, device)
        rssm.eval(); actor.eval()
        ckpt_sha = sha256_file(args.ckpt)
        trained_with = ac_ckpt.get("partner") or {"type": ac_ckpt.get("args", {}).get("partner_type", "unknown")}
        trained_with_selected = trained_with.get("sha256") == sel_bc["sha256"]
        if not trained_with_selected:
            print(f"[final_eval] WARNING: checkpoint was not trained with the pinned BC_train "
                  f"(training partner: {trained_with}). Results are not main-experiment results.")
        targs = ac_ckpt.get("args", {}) or {}
        warm = {k: targs.get(k) for k in ("init_actor", "init_wm", "init_partner_policy", "seed_data")
                if targs.get(k)}
        ckpt_info = {"path": os.path.abspath(args.ckpt), "sha256": ckpt_sha,
                     "step": ac_ckpt.get("step", wm_ckpt.get("step")), "variant": ac_ckpt.get("variant"),
                     "layout": ac_ckpt.get("layout"), "training_partner": trained_with,
                     "trained_with_selected_bc_train": trained_with_selected,
                     "train_ego_seat": ac_ckpt.get("train_ego_seat", targs.get("train_ego_seat")),
                     "total_env_steps": targs.get("total_env_steps"), "seed": targs.get("seed"),
                     "warm_start_or_seed_data": warm}
        if ckpt_info["layout"] not in (None, args.layout):
            raise SystemExit(f"[final_eval] FATAL: checkpoint layout {ckpt_info['layout']} != {args.layout}")
        if warm:
            print(f"[final_eval] WARNING: the run was warm-started or seeded ({warm}).")
        total = ckpt_info["total_env_steps"]
        if total is None or ckpt_info["step"] is None:
            print("[final_eval] WARNING: cannot verify that this is the run's final checkpoint.")
        elif int(ckpt_info["step"]) < int(total):
            msg = (f"checkpoint step {ckpt_info['step']} is not the run's final step {total}; the "
                   f"fixed protocol evaluates the final checkpoint only")
            if not args.allow_nonfinal_checkpoint:
                raise SystemExit(f"[final_eval] FATAL: {msg}. Pass --allow-nonfinal-checkpoint to override.")
            print(f"[final_eval] WARNING: {msg}.")
        print(f"[final_eval] checkpoint {ckpt_info['path']} (step {ckpt_info['step']}, {ckpt_info['variant']})")
        _ledger(args.ckpt, {"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "ckpt": ckpt_info["path"], "ckpt_sha256": ckpt_sha, "seed": args.seed,
                            "num_episodes": args.num_episodes, "out_json": args.out_json})
        make_ego = lambda _s: RSSMACActor(rssm=rssm, actor=actor, num_envs=args.num_envs, device=device,
                                          ai_argmax=args.ai_argmax, latent_mode=args.latent_mode)

    conditions, partners = {}, {}
    # Replay records of every game of an agent evaluation, with BC_train and with H_proxy: PPO_BC (--ppo-ckpt) and
    # WM/HAWM (--ckpt). Recording changes no result (it draws no random numbers). The STAY / BC_train baselines are
    # not recorded.
    record_roles = {"bc_train", "h_proxy"} if (args.ppo_ckpt or args.ckpt) else set()
    for role in ROLES:
        for seat in (0, 1):
            r = run_condition(make_ego, paths[role], role, seat, args, device, record=role in record_roles)
            conditions[f"{role}|P{seat}"] = r
            print(f"[final_eval] {role:8s} ego P{seat}: sparse {r['sparse']['mean']:6.1f} ± "
                  f"{r['sparse']['se']:4.1f} (sd {r['sparse']['std']:5.1f}, n={r['n_episodes']}); "
                  f"soups ego {np.mean(r['ego_sparse_returns']) / 20:.2f} / partner "
                  f"{np.mean(r['partner_sparse_returns']) / 20:.2f}  [{r['seconds']:.0f}s]")
        partners[role] = {"path": os.path.abspath(paths[role]), "sha256": shas[role]}

    pooled, seat_gap, ego_share = aggregate(conditions)
    for role in ROLES:
        print(f"[final_eval] {role:8s} pooled  : sparse {pooled[role]['mean']:6.1f} ± "
              f"{pooled[role]['se']:4.1f} (n={pooled[role]['n']})   seat gap P0-P1 "
              f"{seat_gap[role]['p0_minus_p1']:+.1f} ± {seat_gap[role]['se']:.1f}   "
              f"ego share of deliveries {ego_share[role]:.2f}")

    episodes = {k: c.pop("episodes") for k, c in conditions.items() if "episodes" in c}
    replays = None
    if episodes and args.out_json:
        rpath = os.path.splitext(os.path.abspath(args.out_json))[0] + "_replays.json"
        replays = write_replays(rpath, args, ckpt_info, partners, conditions, episodes)
    out = {"protocol": {"layout": args.layout, "horizon": args.horizon, "num_episodes_per_condition":
                        args.num_episodes, "num_envs": args.num_envs, "seed": args.seed,
                        "latent_mode": args.latent_mode, "ai_argmax": args.ai_argmax,
                        "obs_encoding": getattr(args, "obs_encoding", "modern26"),
                        "partner_agent": "CarrollBCAgent stochastic, stuck_time=3, one per (env, seat)",
                        "device": str(device)},
           "checkpoint": ckpt_info, "partners": partners, "conditions": conditions,
           "pooled": pooled, "seat_gap": seat_gap, "ego_share_of_deliveries": ego_share,
           "replays": replays, "time": datetime.datetime.now().isoformat(timespec="seconds")}
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"[final_eval] wrote {args.out_json}")
    return out


if __name__ == "__main__":
    main()
