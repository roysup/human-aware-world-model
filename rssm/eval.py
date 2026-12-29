"""Real-environment evaluation for trained agents.

Plug an ego policy into a real Overcooked-AI env paired with a frozen partner (rssm.partners: carroll_bc). Roll out N
episodes, report mean ± std team-sparse return, overall and per ego seat. evaluate() is used by the DV3 trainer's
monitoring evaluation, by PPO_BC (ppo_bc/train.py) and by rssm.final_eval.

The DV3 actor consumes the DV3 posterior state, updated step by step by rssm.dv3.state.RSSMACActorV3 (encoder + RSSM
posterior). load_wm, load_actor and RSSMACActor accept DV3-family checkpoints / world models only and refuse
anything else, and the CLI refuses --ai-type bc / ppo (policy types not included in this release).

Usage (monitoring-type evaluation; BC_train only, see rssm.partners firewall):
    python -m rssm.eval --ac <dreamer_actor_stepN.pt> \\
        --partner-type carroll_bc \\
        --partner-model bc_models/carroll_recipe_cramped_room/bc_train_seed5415.npz \\
        --layout cramped_room --num-episodes 20 [--ego-seat random|0|1]

The held-out H_proxy evaluation is NOT done here: use rssm.final_eval.

Reports:
    mean / std / median / quartiles of episode team-sparse return,
    and (optionally) per-episode return breakdown to JSON.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Optional, Dict, List

import numpy as np
import torch

# We need access to repo-root modules (env_utils).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Architecture-family dispatch: checkpoints and world models of the family "dv3" (rssm.dv3, arch_family recorded in
# every checkpoint) are loaded and run by rssm.dv3.state. Every other checkpoint is refused.
DV3_ARCH_FAMILY = "dv3"
REMOVED_AI_TYPES = ("bc", "ppo")


def _refuse_non_dv3(what: str, family) -> None:
    raise SystemExit(f"[eval] {what} has architecture family {family!r}; this project loads only {DV3_ARCH_FAMILY!r} "
                     f"(the original WM / HAWM loaders were removed on 12 Nov 2026; use the code at 22cd833)")


# ===========================================================================
# Loading helpers
# ===========================================================================

def resolve_wm_path(ac_ckpt: Dict, ac_path: Optional[str] = None) -> str:
    """The WM path embedded in an actor checkpoint, or its sibling next to the actor file.

    The embedded path is the absolute path recorded at training time; if the
    run directory has been moved, fall back to the file of the same name next to ac_path.
    """
    wm_path = ac_ckpt["wm_path"]
    if os.path.exists(wm_path) or ac_path is None:
        return wm_path
    base = wm_path.replace("\\", "/").rsplit("/", 1)[-1]
    sibling = os.path.join(os.path.dirname(os.path.abspath(ac_path)), base)
    if os.path.exists(sibling):
        return sibling
    raise FileNotFoundError(f"WM checkpoint not found: {wm_path} (nor sibling {sibling})")


def load_wm(ac_ckpt: Dict, device: torch.device, ac_path: Optional[str] = None):
    """Load the frozen DV3 world model that the actor was trained with (rssm.dv3.state.load_wm_v3)."""
    if ac_ckpt.get("arch_family") == DV3_ARCH_FAMILY:
        from .dv3.state import load_wm_v3
        return load_wm_v3(ac_ckpt, device, ac_path)
    _refuse_non_dv3(ac_path or "checkpoint", ac_ckpt.get("arch_family"))


def load_actor(ac_path: str, rssm, device: torch.device):
    """Load the DV3 actor (rssm.dv3.state.load_actor_v3) for a DV3 world model."""
    if getattr(rssm, "arch_family", None) == DV3_ARCH_FAMILY:
        from .dv3.state import load_actor_v3
        return load_actor_v3(ac_path, rssm, device)
    _refuse_non_dv3("the world model", getattr(rssm, "arch_family", None))


# ===========================================================================
# AI-actor adapters — each wraps a particular policy type behind a uniform
# 3-method interface so `evaluate()` doesn't care what the AI is.
# ===========================================================================

class RSSMACActor:
    """World model + actor adapter for evaluate(). For a dv3 world model the constructor returns
    rssm.dv3.state.RSSMACActorV3 (interface: act, post_step, reset_done); any other world model is refused."""
    def __new__(cls, rssm=None, *args, **kwargs):
        if getattr(rssm, "arch_family", None) == DV3_ARCH_FAMILY:
            from .dv3.state import RSSMACActorV3
            return RSSMACActorV3(rssm, *args, **kwargs)
        _refuse_non_dv3("the world model", getattr(rssm, "arch_family", None))


class ConstantActor:
    """Ego that always plays one action (default STAY = 4). With it, evaluate() measures
    what the partner achieves alone: the floor against which an ego agent's
    contribution is judged."""
    def __init__(self, action: int = 4, device: torch.device = torch.device("cpu")):
        self.action = int(action)
        self.device = device

    @torch.no_grad()
    def act(self, ai_obs: torch.Tensor) -> torch.Tensor:
        return torch.full((ai_obs.shape[0],), self.action, dtype=torch.int64, device=self.device)

    def post_step(self, ai_action: torch.Tensor, partner_action: torch.Tensor) -> None:
        pass

    def reset_done(self, done_mask: np.ndarray) -> None:
        pass


# ===========================================================================
# Evaluation loop
# ===========================================================================

def _stats(x: np.ndarray) -> Dict:
    if len(x) == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "se": float("nan"),
                "median": float("nan"), "min": float("nan"), "max": float("nan")}
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return {
        "n":      int(len(x)),
        "mean":   float(x.mean()),
        "std":    sd,
        "se":     sd / float(np.sqrt(len(x))),
        "median": float(np.median(x)),
        "q25":    float(np.quantile(x, 0.25)),
        "q75":    float(np.quantile(x, 0.75)),
        "min":    float(x.min()),
        "max":    float(x.max()),
    }


@torch.no_grad()
def evaluate(ai_actor, partner, layout: str,
              num_episodes: int = 20, horizon: int = 400,
              num_envs: int = 5,
              bc_stochastic: bool = True,
              seed: int = 0,
              device: torch.device = torch.device("cpu"),
              ego_seat="random",
              obs_encoding: str = "modern26",
              record_episodes: bool = False,
              ) -> Dict:
    """Roll out `num_episodes` real env episodes pairing `ai_actor` with `partner`.

    Args:
        ai_actor:   object with .act(obs)->LongTensor, .post_step(a_ai, a_p), .reset_done(mask).
                    Any policy type that conforms to this interface can be evaluated. An actor with
                    state_based = True is called as .act_states(states, ego_seat_per_env) instead
                    (it acts on the real OvercookedState, like the carroll_bc partner).
        partner:    an rssm.partners partner (CarrollBCPartner) built with num_envs envs.
        layout:     Overcooked layout name (e.g., "cramped_room").
        num_episodes, horizon, num_envs: standard.
        bc_stochastic: passed to rssm.partners.as_partner (unused for a CarrollBCPartner).
        seed:       RNG seed for seat assignment (ego_seat="random").
        ego_seat:   "random" — the ego seat is drawn uniformly per env at the start and again
                    at every episode boundary (the monitoring protocol);
                    0 or 1    — the ego agent plays that seat in every episode.
        obs_encoding: the ego's observation, "modern26" or "carroll2019" (env_utils); must be
                    the encoding the ego was trained on.
        record_episodes: also return "episodes", one compact record per episode (same order as
                    sparse_returns): the start state (OvercookedState.to_dict()) and the joint actions
                    as a string of two digits per step (P0 then P1; Action.ALL_ACTIONS indices). The
                    2019-dynamics environment is deterministic, so this reproduces the game exactly.
                    Also "deliveries": [step, seat, reward] of every sparse reward (step = 0-based index of
                    the joint action whose transition earned it), and, for a state-based BC partner,
                    "partner_unstuck_steps": the steps at which its unstuck rule fired (the one per-step
                    quantity that the actions and states do not record directly).
                    Recording reads the state only: it draws no random numbers and changes no result.

    The ego agent always receives the lossless encoding from its own seat; the
    partner acts from the other seat (carroll_bc: from the real OvercookedState).
    The partner is reset at every episode boundary.

    Returns:
        dict with stats for team-sparse (the reported metric), the ego's own shaped
        and dense (sparse + ego-shaped) returns — diagnostics only; the training reward
        uses both agents' shaped rewards (--reward-shaping team) — the ego seat of
        every episode, and sparse stats per ego seat ("by_seat").
    """
    from env_utils import VectorizedOvercooked
    from .partners import as_partner

    if ego_seat not in ("random", 0, 1):
        raise ValueError(f"ego_seat must be 'random', 0 or 1; got {ego_seat!r}")
    partner = as_partner(partner, device, bc_stochastic)
    if getattr(partner, "num_envs", num_envs) != num_envs:
        raise ValueError(f"partner built for {partner.num_envs} envs, evaluate uses {num_envs}")

    env = VectorizedOvercooked(layout, num_envs=num_envs, horizon=horizon,
                                 old_dynamics=True, obs_encoding=obs_encoding)
    partner.check_env(env)
    rng = np.random.default_rng(seed)

    if ego_seat == "random":
        ai_is_p0 = rng.integers(0, 2, size=num_envs, dtype=np.int64).astype(bool)
    else:
        ai_is_p0 = np.full(num_envs, ego_seat == 0, dtype=bool)

    obs_np = env.reset()
    partner.reset()
    idx = np.arange(num_envs)

    ep_sparse: List[float] = []
    ep_shaped: List[float] = []
    ep_seat: List[int] = []
    run_sparse = np.zeros(num_envs, dtype=np.float32)
    run_shaped = np.zeros(num_envs, dtype=np.float32)
    ego_counts = np.zeros(6, dtype=np.int64)       # action histograms over all steps
    partner_counts = np.zeros(6, dtype=np.int64)
    ep_ego_sparse: List[float] = []                # delivery reward credited to each seat
    ep_partner_sparse: List[float] = []
    run_ego_sparse = np.zeros(num_envs, dtype=np.float32)
    run_partner_sparse = np.zeros(num_envs, dtype=np.float32)
    if record_episodes:
        ep_records: List[Dict] = []
        run_acts: List[List[str]] = [[] for _ in range(num_envs)]
        run_start = [s.to_dict() for s in env.states()]
        run_deliv: List[List] = [[] for _ in range(num_envs)]
        run_unstuck: List[List[int]] = [[] for _ in range(num_envs)]
        p_agents = getattr(partner, "agents", None)          # CarrollBCPartner: agents[env][seat], .n_stuck

    n_steps = 0
    while len(ep_sparse) < num_episodes:
        n_steps += 1
        ego = np.where(ai_is_p0, 0, 1)
        pseat = 1 - ego
        ai_obs = torch.from_numpy(np.ascontiguousarray(obs_np[idx, ego])).to(device)

        # Order matters for reproducibility: the ego samples first, then the partner.
        if getattr(ai_actor, "state_based", False):     # e.g. a BC human model as the ego (the rssm.final_eval reference)
            ai_action = ai_actor.act_states(env.states(), ego)
        else:
            ai_action = ai_actor.act(ai_obs)
        if record_episodes and p_agents is not None:
            stuck0 = [sum(a.n_stuck for a in row) for row in p_agents]
        p_np = partner.act(obs_np, env.states(), pseat)
        if record_episodes and p_agents is not None:
            for i, row in enumerate(p_agents):
                if sum(a.n_stuck for a in row) > stuck0[i]:
                    run_unstuck[i].append(len(run_acts[i]))           # index of this step's joint action

        ai_np = ai_action.cpu().numpy()
        joint = np.zeros((num_envs, 2), dtype=np.int64)
        joint[idx, ego] = ai_np
        joint[idx, pseat] = p_np
        ego_counts += np.bincount(ai_np, minlength=6)[:6]
        partner_counts += np.bincount(p_np, minlength=6)[:6]
        if record_episodes:
            for i in range(num_envs):
                run_acts[i].append(f"{int(joint[i, 0])}{int(joint[i, 1])}")

        # shaped: (N, 2) per-agent. Pick the AI's slot.
        next_obs, team_sparse, shaped, _, dones = env.step(joint)
        run_sparse += team_sparse
        run_shaped += shaped[idx, ego]
        by_agent = getattr(env, "last_sparse_by_agent", None)
        if by_agent is not None:
            run_ego_sparse += by_agent[idx, ego]
            run_partner_sparse += by_agent[idx, pseat]
            if record_episodes:
                for i, s in zip(*np.nonzero(by_agent > 0)):
                    run_deliv[i].append([len(run_acts[i]) - 1, int(s), float(by_agent[i, s])])

        ai_actor.post_step(ai_action, torch.from_numpy(p_np).to(ai_action.device))

        for i in np.where(dones)[0]:
            ep_sparse.append(float(run_sparse[i]))
            ep_shaped.append(float(run_shaped[i]))
            ep_seat.append(int(ego[i]))
            ep_ego_sparse.append(float(run_ego_sparse[i]))
            ep_partner_sparse.append(float(run_partner_sparse[i]))
            if record_episodes:
                rec_i = {"ego_seat": int(ego[i]), "start_state": run_start[i],
                         "joint_actions": "".join(run_acts[i]), "deliveries": run_deliv[i]}
                if p_agents is not None:
                    rec_i["partner_unstuck_steps"] = run_unstuck[i]
                ep_records.append(rec_i)
                run_acts[i], run_deliv[i], run_unstuck[i] = [], [], []
            run_sparse[i] = 0.0
            run_shaped[i] = 0.0
            run_ego_sparse[i] = 0.0
            run_partner_sparse[i] = 0.0
            if ego_seat == "random":
                ai_is_p0[i] = bool(rng.integers(0, 2))
        ai_actor.reset_done(dones)
        partner.reset(dones)
        if record_episodes and dones.any():             # finished envs were reset: next episode's start
            st = env.states()
            for i in np.where(dones)[0]:
                run_start[i] = st[i].to_dict()

        obs_np = next_obs

        if n_steps > num_episodes * horizon * 2:
            break

    sparse = np.array(ep_sparse[:num_episodes], dtype=np.float64)
    shaped_arr = np.array(ep_shaped[:num_episodes], dtype=np.float64)
    seats = np.array(ep_seat[:num_episodes], dtype=np.int64)
    dense = sparse + shaped_arr

    # Backward-compatible top-level keys = sparse stats (what older callers expect).
    # Detailed per-signal stats are nested under 'by_signal'.
    returns = sparse
    out = {
        "ego_seat_mode": str(ego_seat),
        "ego_seat_per_episode": seats.tolist(),
        "by_seat": {str(s): _stats(sparse[seats == s]) for s in (0, 1)},
        "partner": partner.describe(),
        "ego_action_counts": ego_counts.tolist(),       # N, S, E, W, STAY, INTERACT
        "partner_action_counts": partner_counts.tolist(),
        # Who delivered: per-episode delivery reward credited to the ego / partner seat
        # (sums to the team sparse return). "Does the ego agent do real work?"
        "ego_sparse_returns": ep_ego_sparse[:num_episodes],
        "partner_sparse_returns": ep_partner_sparse[:num_episodes],
        "n_episodes": int(len(returns)),
        "mean":       float(returns.mean()),
        "std":        float(returns.std(ddof=1)) if len(returns) > 1 else 0.0,
        "median":     float(np.median(returns)),
        "q25":        float(np.quantile(returns, 0.25)),
        "q75":        float(np.quantile(returns, 0.75)),
        "min":        float(returns.min()),
        "max":        float(returns.max()),
        "returns":    returns.tolist(),
        # Per-signal breakdown.
        "by_signal": {
            "sparse":  _stats(sparse),
            "shaped":  _stats(shaped_arr),
            "dense":   _stats(dense),  # = sparse + ego shaped (diagnostic, not the training reward)
        },
        "sparse_returns": sparse.tolist(),
        "shaped_returns": shaped_arr.tolist(),
        "dense_returns":  dense.tolist(),
    }
    if record_episodes:
        out["episodes"] = ep_records[:num_episodes]
    return out


# ===========================================================================
# CLI
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-env evaluation against a BC partner.")
    p.add_argument("--ai-type",     choices=["rssm_ac", "stay"] + list(REMOVED_AI_TYPES), default="rssm_ac",
                    help="What policy to use for the AI slot: rssm_ac (a DV3 actor checkpoint) or 'stay' = always "
                         "STAY (partner-alone baseline). 'bc' and 'ppo' were removed on 12 Nov 2026 and are refused "
                         "(PPO_BC is evaluated by ppo_bc/train.py and rssm.final_eval).")
    p.add_argument("--ac",          help="Path to AC checkpoint .pt (required if ai-type=rssm_ac).")
    p.add_argument("--partner-type", required=True, choices=["carroll_bc", "torch_bc"],
                    help="carroll_bc: Carroll-style .npz human model. torch_bc (the retired Stage-1 CNN BC) is "
                         "refused (removed on 12 Nov 2026).")
    p.add_argument("--partner-model", "--bc", dest="partner_model", required=True,
                    help="Partner model path (.npz). H_proxy is refused here; use rssm.final_eval.")
    p.add_argument("--ego-seat",    default="random", choices=["random", "0", "1"],
                    help="Ego seat: random per episode (default) or fixed 0 / 1.")
    p.add_argument("--layout",      required=True, help="Overcooked layout name")
    p.add_argument("--num-episodes", type=int, default=20)
    p.add_argument("--num-envs",     type=int, default=5)
    p.add_argument("--horizon",      type=int, default=400)
    p.add_argument("--ai-argmax",    action="store_true",
                    help="Use argmax actions for AI (default: sample).")
    p.add_argument("--bc-argmax",    action="store_true",
                    help="Passed to rssm.partners.make_partner (carroll_bc partners always sample).")
    p.add_argument("--latent-mode",  action="store_true",
                    help="Use the mode of the posterior at each step "
                         "(only affects rssm_ac runs). Removes the categorical "
                         "sampling noise that gets injected into the actor's input.")
    p.add_argument("--seed",         type=int, default=0)
    p.add_argument("--cpu",          action="store_true")
    p.add_argument("--out-json",     type=str, default=None,
                    help="Optional path to dump per-episode returns to JSON.")
    return p


def main():
    args = build_parser().parse_args()
    if args.ai_type in REMOVED_AI_TYPES:
        raise SystemExit(f"[eval] --ai-type {args.ai_type} was removed on 12 Nov 2026 (the retired torch BC and the "
                         f"old PPO); PPO_BC is evaluated by ppo_bc/train.py and rssm.final_eval")
    from .partners import check_partner_allowed
    check_partner_allowed(args.partner_type, args.partner_model, purpose="monitor")  # firewall first
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    # Build the AI actor.
    if args.ai_type == "rssm_ac":
        if not args.ac:
            raise SystemExit("--ac is required when --ai-type=rssm_ac")
        print(f"[eval] loading AC checkpoint: {args.ac}")
        ac_ckpt = torch.load(args.ac, map_location=device, weights_only=False)
        rssm, _wm_ckpt = load_wm(ac_ckpt, device, ac_path=args.ac)
        actor, _ = load_actor(args.ac, rssm, device)
        ai_actor = RSSMACActor(rssm=rssm, actor=actor, num_envs=args.num_envs,
                                device=device, ai_argmax=args.ai_argmax,
                                latent_mode=args.latent_mode)
        ai_desc = f"rssm_ac({args.ac})" + (" [latent_mode=argmax]" if args.latent_mode else "")
    elif args.ai_type == "stay":
        ai_actor = ConstantActor(4, device)
        ai_desc = "stay (partner-alone baseline)"
    else:
        raise SystemExit(f"unknown ai_type: {args.ai_type}")

    # Load the partner (firewalled: BC_train only).
    from .partners import make_partner
    torch.manual_seed(args.seed)
    partner = make_partner(args.partner_type, args.partner_model, layout=args.layout,
                           num_envs=args.num_envs, seed=args.seed, device=device,
                           purpose="monitor", bc_argmax=args.bc_argmax)
    ego_seat = args.ego_seat if args.ego_seat == "random" else int(args.ego_seat)

    print(f"[eval] AI = {ai_desc}  partner = {args.partner_type}({args.partner_model})  "
          f"ego_seat = {ego_seat}  layout = {args.layout}")

    # The ego plays with the observation encoding its world model was trained with.
    obs_encoding = rssm.obs_encoding if args.ai_type == "rssm_ac" else "modern26"
    result = evaluate(
        ai_actor=ai_actor, partner=partner, layout=args.layout,
        num_episodes=args.num_episodes, horizon=args.horizon,
        num_envs=args.num_envs,
        seed=args.seed, device=device, ego_seat=ego_seat, obs_encoding=obs_encoding,
    )

    print(f"\n[eval] {args.layout}  n={result['n_episodes']}")
    for s in ("0", "1"):
        b = result["by_seat"][s]
        print(f"  ego seat P{s}: n={b['n']}  sparse mean={b['mean']:.2f}  se={b['se']:.2f}")
    es, ps = np.array(result["ego_sparse_returns"]), np.array(result["partner_sparse_returns"])
    print(f"  soups delivered per episode: ego {es.mean() / 20:.2f}  partner {ps.mean() / 20:.2f}")
    print(f"  signal  mean    std     median   q25     q75     min     max")
    for name in ("sparse", "shaped", "dense"):
        s = result["by_signal"][name]
        label = {
            "sparse": "sparse  ",  # team deliveries only (canonical reported number)
            "shaped": "shaped  ",  # AI's own shaping reward
            "dense ": "dense   ",  # = sparse + ego shaped (diagnostic)
        }.get(name, name + "    ")
        print(f"  {name:<7} {s['mean']:>6.2f}  {s['std']:>6.2f}  "
              f"{s['median']:>6.2f}   {s['q25']:>6.2f}  {s['q75']:>6.2f}  "
              f"{s['min']:>6.2f}  {s['max']:>6.2f}")
    print(f"  range = [{result['min']:.2f}, {result['max']:.2f}]")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n[eval] saved per-episode returns to {args.out_json}")


if __name__ == "__main__":
    main()
