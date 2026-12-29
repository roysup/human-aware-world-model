"""PPO_BC trainer: Carroll et al. (2019)'s procedure on one layout, resumable.

    python -m ppo_bc.train --layout cramped_room --seed 0 --out-dir runs/cramped_room/ppo_bc_s0

Procedure (each line: Carroll's source in human_aware_rl@neurips2019; deviations in docs/DETAILS.md)
---------------------------------------------------------------------------------------------
iterations   NUM_UPDATES = PPO_RUN_TOT_TIMESTEPS // 12000 (ppo2.py:135); each iteration simulates
             30 envs x 400 steps = exactly one episode per env (ppo.py:82-89). cramped_room: 666
             iterations = 7,992,000 environment transitions (one transition = one joint step).
seats        the learner's seat is drawn per episode, the SAME for all 30 envs, from Carroll's
             fixed sequence (overcooked.seats; overcooked_env.py:249, 302)
observation  --obs-encoding: "modern26" (default; the modern overcooked_ai 26-channel lossless encoding
             of the learner's seat, as used by the world-model agents) or "carroll2019" (Carroll's 20 channels,
             bit-identical to his encoder, including its object-shadowing defect; overcooked.encoding).
             Carroll's PPO used the 2019 encoder; the default departs from it to avoid the defect.
partner      per environment: self-play with probability p (drawn per env per episode,
             runner.py:34), else the frozen BC_train. Self-play partner = the current policy on
             the partner seat's observation, sampled; its transitions are not trained on
             (runner.py:62-70, 111). BC_train: Carroll's stochastic agent with the 2019 unstuck
             rule, ONE INDEPENDENT AGENT PER (ENV, SEAT) RESET EVERY EPISODE -- an intentional
             correction of Carroll's training code, which shared one unstuck history across
             all envs (see partners.loading).
reward       sparse team reward + f * (both players' shaped rewards) (RewardShapingEnv,
             baselines_utils.py:22-61); f annealed by overcooked.schedules.shaping_factor
schedules    f and p are re-computed after every update from x = update * 12000 and used by
             the next iteration (ppo2.py:255-323); LR anneals linearly from LR to LR/LR_ANNEALING
             (ppo2.py:84-88); clip range constant
PPO          GAE(gamma, lambda) with the episode end treated as terminal (runner.py:149-163);
             8 epochs x MINIBATCHES minibatches, indices reshuffled every epoch; advantages
             normalized per minibatch; clipped surrogate; value clipped to +-CLIPPING around the
             old value; loss = pg - ENTROPY * H + VF_COEF * vf; global-norm clip MAX_GRAD_NORM;
             tf Adam eps 1e-5 (ppo2/model.py). --coef-source selects ENTROPY / VF_COEF / MAX_GRAD_NORM:
             "as_run" (default, used for the reported runs: what Carroll's TF graph executed, entropy 0,
             VF 0.5, clip 0.5 on every layout; overcooked.layouts.AS_RUN_COEFS) or "configured" (Carroll's
             configuration and the paper's Table 3, e.g. VF 0.1 on Forced Coordination and Counter Circuit).
effective    the settings actually passed to the loss, the gradient clip, the optimizer, GAE and the
             minibatch loop are captured in every iteration and must not change during the run (or across
             a resume); they are written to effective.json, every checkpoint and resume.pt
             (overcooked.layouts.effective_expected gives the values a configuration implies).
             Per iteration the log records the pre-clip global gradient norm (mean, max), the fraction
             of minibatch updates that were clipped, and the run stops if a loss or norm is not finite.
best model   Carroll's "best" rule (ppo2.py:277-289): saved when the training mean sparse return
             over the last 100 episodes exceeds both the previous best and 50, and the iteration
             had no self-play. Saved for reference only; the PRIMARY EVALUATION USES THE FINAL
             CHECKPOINT and H_proxy is never used here.

Outputs in --out-dir: config.json, train_log.csv (one row per iteration), eval_log.csv
(BC_train monitoring evaluations), ppo_bc_iter{NNNN}_step{N}.pt policy checkpoints (milestones
500k / 1M / 3M, every --save-every iterations, final), ppo_bc_best.pt, resume.pt (full state:
model, optimizer, every RNG stream, partner agents, seat sequence, counters, episode buffer).
--resume continues from resume.pt; rows logged after it are discarded first.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import json
import os
import sys
import time
import zipfile
from typing import Dict, List

import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from overcooked.layouts import ppo_bc_config, get_layout                     # noqa: E402
from overcooked.seats import CarrollSeatSequence                             # noqa: E402
from overcooked import schedules  # noqa: E402
from ppo_bc.model import CarrollPPONet, TFAdam, neglogp_entropy, clip_by_global_norm_, LEAKY_SLOPE   # noqa: E402

PPO_BC_VERSION = "2026-10-20.3"
DEFAULT_OBS_ENCODING = "modern26"         # avoids the 2019 encoder's object-shadowing defect
SEAT_PROTOCOL = "carroll_sync"            # overcooked.seats: synchronized, fixed sequence
PARTNER_MEMORY = "per_env"                # intentional correction (partners.loading)
MILESTONES = (500_000, 1_000_000, 3_000_000)

TRAIN_COLUMNS = [
    "iteration", "env_steps", "wall_s", "fps", "lr", "cliprange", "shaping_factor", "self_play_prob",
    "n_self_play_envs", "learner_seat",
    "sparse_bc_mean", "sparse_sp_mean", "shaped_mean", "train_return_mean", "n_bc_episodes", "n_sp_episodes",
    "eprewmean_100", "ep_sparse_rew_mean_100", "ep_dense_rew_mean_100",
    "policy_loss", "value_loss", "policy_entropy", "approxkl", "clipfrac", "explained_variance",
    "entropy_term", "value_term", "total_loss", "value_clipfrac", "value_mean", "return_mean",
    "grad_norm_mean", "grad_norm_max", "grad_clip_frac", "grad_norm_pg", "grad_norm_entropy", "grad_norm_value",
    "partner_unstuck_rate", "partner_stay_rate", "learner_stay_rate", "best_saved"]
EVAL_COLUMNS = ["iteration", "env_steps", "sparse_mean", "sparse_std", "sparse_max", "sparse_min",
                "n_episodes", "sparse_mean_p0", "n_p0", "sparse_mean_p1", "n_p1"]


# ----------------------------------------------------------------------------------------------
def build_config(args) -> Dict:
    cfg = ppo_bc_config(args.layout, args.coef_source)
    over = {}
    if args.num_envs is not None:
        over["sim_threads"] = args.num_envs
        cfg["sim_threads"] = args.num_envs
        cfg["TOTAL_BATCH_SIZE"] = args.num_envs * cfg["horizon"]
    if args.total_env_steps is not None:
        over["PPO_RUN_TOT_TIMESTEPS"] = cfg["PPO_RUN_TOT_TIMESTEPS"] = args.total_env_steps
    if args.minibatches is not None:
        over["MINIBATCHES"] = cfg["MINIBATCHES"] = args.minibatches
    if args.epochs is not None:
        over["STEPS_PER_UPDATE"] = cfg["STEPS_PER_UPDATE"] = args.epochs
    if args.shaping_horizon is not None:
        over["REW_SHAPING_HORIZON"] = cfg["REW_SHAPING_HORIZON"] = args.shaping_horizon
    if args.sp_horizon is not None:
        sp = None if args.sp_horizon == ["none"] else [float(x) for x in args.sp_horizon]
        over["SELF_PLAY_HORIZON"] = cfg["SELF_PLAY_HORIZON"] = sp
    nbatch = cfg["TOTAL_BATCH_SIZE"]
    if nbatch % cfg["MINIBATCHES"]:
        raise SystemExit("batch size must be divisible by the number of minibatches")
    cfg["BATCH_SIZE"] = nbatch // cfg["sim_threads"]
    cfg["MINIBATCH_SIZE"] = nbatch // cfg["MINIBATCHES"]
    cfg["NUM_UPDATES"] = int(cfg["PPO_RUN_TOT_TIMESTEPS"]) // nbatch
    cfg["TOTAL_ENV_STEPS"] = cfg["NUM_UPDATES"] * nbatch
    cfg["overrides"] = over
    cfg.update({"ppo_bc_version": PPO_BC_VERSION, "obs_encoding": args.obs_encoding,
                "seat_protocol": SEAT_PROTOCOL, "partner_memory": PARTNER_MEMORY, "seed": args.seed})
    return cfg


def config_hash(cfg: Dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


def atomic_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise IOError(f"corrupt checkpoint written to {tmp}")
    os.replace(tmp, path)


def explained_variance(ypred: np.ndarray, y: np.ndarray) -> float:
    vary = np.var(y)
    return float("nan") if vary == 0 else float(1 - np.var(y - ypred) / vary)


def gae(rewards, values, dones_before, last_dones, last_values, gamma, lam):
    """baselines runner.py:149-163. dones_before[t] = done flag of the step before t."""
    T = rewards.shape[0]
    advs = np.zeros_like(rewards)
    lastgaelam = 0
    for t in reversed(range(T)):
        if t == T - 1:
            nextnonterminal = 1.0 - last_dones
            nextvalues = last_values
        else:
            nextnonterminal = 1.0 - dones_before[t + 1]
            nextvalues = values[t + 1]
        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        advs[t] = lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
    return advs, advs + values


def sf01(a: np.ndarray) -> np.ndarray:
    s = a.shape
    return a.swapaxes(0, 1).reshape(s[0] * s[1], *s[2:])


def ppo_minibatch_loss(net, obs, actions, returns, values, neglogpacs, cliprange, ent_coef, vf_coef):
    """baselines ppo2/model.py:train for one minibatch (advantages normalized here)."""
    advs = returns - values
    advs = (advs - advs.mean()) / (advs.std(unbiased=False) + 1e-8)
    logits, vpred = net(obs)
    neglogpac, ent = neglogp_entropy(logits, actions)
    entropy = ent.mean()
    vpredclipped = values + torch.clamp(vpred - values, -cliprange, cliprange)
    vf_loss = 0.5 * torch.mean(torch.max((vpred - returns) ** 2, (vpredclipped - returns) ** 2))
    ratio = torch.exp(neglogpacs - neglogpac)
    pg_loss = torch.mean(torch.max(-advs * ratio, -advs * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)))
    approxkl = 0.5 * torch.mean((neglogpac - neglogpacs) ** 2)
    clipfrac = torch.mean((torch.abs(ratio - 1.0) > cliprange).float())
    # Share of samples whose value loss is the clipped branch (no value gradient for them).
    vf_clipfrac = torch.mean(((vpredclipped - returns) ** 2 > (vpred - returns) ** 2).float())
    loss = pg_loss - entropy * ent_coef + vf_loss * vf_coef      # entropy is a bonus: it lowers the loss
    return loss, (pg_loss, vf_loss, entropy, approxkl, clipfrac, vf_clipfrac)


def component_grad_norms(net, pg_loss, entropy, vf_loss, ent_coef, vf_coef):
    """Global gradient norms of the three loss terms (policy gradient, -ENTROPY*H, VF_COEF*vf) on one
    minibatch, before clipping. Diagnostic only: the graph is kept for the training backward pass."""
    params = list(net.parameters())

    def norm(term):
        g = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        return float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))
    return norm(pg_loss), norm(-ent_coef * entropy), norm(vf_coef * vf_loss)


def effective_block(net, opt, used: Dict, cfg: Dict) -> Dict:
    """The settings one iteration ACTUALLY used, read from the call arguments recorded in the update loop
    (`used`) and from the instantiated network and optimizer. Compared with
    overcooked.layouts.effective_expected(cfg) by tests."""
    calls = used["loss_calls"]
    if len(calls) != 1:
        raise RuntimeError(f"loss / clip arguments changed within an iteration: {sorted(calls)}")
    ent, vf, clip, max_norm = next(iter(calls))
    if len(used["minibatch_sizes"]) != 1:
        raise RuntimeError(f"unequal minibatch sizes {sorted(used['minibatch_sizes'])}")
    n_pi = sum(p.numel() for n, p in net.named_parameters() if not n.startswith("vf"))
    return {"ENTROPY": float(ent), "VF_COEF": float(vf), "MAX_GRAD_NORM": float(max_norm),
            "CLIPPING": float(clip), "value_clip_range": float(clip),
            "GAMMA": float(used["gamma"]), "LAM": float(used["lam"]),
            "LR": float(cfg["LR"]), "LR_ANNEALING": cfg["LR_ANNEALING"], "num_updates": int(cfg["NUM_UPDATES"]),
            "epochs_per_iteration": int(used["epochs"]), "minibatch_size": int(next(iter(used["minibatch_sizes"]))),
            "minibatches_per_epoch": int(used["n_minibatches"] // used["epochs"]),
            "num_envs": int(used["num_envs"]), "steps_per_env": int(used["steps_per_env"]),
            "hidden": [int(d.out_features) for d in net.dense], "conv_filters": int(net.convs[0].out_channels),
            "num_convs": len(net.convs), "in_channels": int(net.convs[0].in_channels),
            "activation": f"leaky_relu({LEAKY_SLOPE})", "policy_params": int(n_pi),
            "value_params": int(sum(p.numel() for p in net.vf.parameters())),
            "adam_eps": float(opt.eps), "adam_beta1": float(opt.b1), "adam_beta2": float(opt.b2),
            "adam_semantics": "tf.train.AdamOptimizer", "advantage_normalisation": "per minibatch",
            "obs_encoding": cfg["obs_encoding"]}


class PPOActorAdapter:
    """world_models.core.evaluation.evaluate interface for a CarrollPPONet (sampled actions, as Carroll evaluates)."""

    def __init__(self, net, device):
        self.net, self.device = net, device

    @torch.no_grad()
    def act(self, ai_obs: torch.Tensor) -> torch.Tensor:
        logits, _ = self.net(ai_obs.to(self.device))
        return torch.distributions.Categorical(logits=logits).sample().cpu()

    def post_step(self, a, p):
        pass

    def reset_done(self, mask):
        pass


def load_policy(path: str, device=torch.device("cpu")):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("algo") != "ppo_bc":
        raise ValueError(f"{path} is not a PPO_BC checkpoint")
    c, w, h = ck["obs_shape"]
    cfg = ck["config"]
    from overcooked.environment import OBS_CHANNELS
    enc = ck.get("obs_encoding")
    if enc not in OBS_CHANNELS or OBS_CHANNELS[enc] != c or cfg.get("obs_encoding") != enc:
        raise ValueError(f"{path}: inconsistent observation record (obs_encoding={enc!r}, "
                         f"config obs_encoding={cfg.get('obs_encoding')!r}, input channels={c})")
    net = CarrollPPONet(c, w, h, ck.get("num_actions", 6), cfg["NUM_FILTERS"], cfg["NUM_CONV_LAYERS"],
                        cfg["SIZE_HIDDEN_LAYERS"], cfg["NUM_HIDDEN_LAYERS"]).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, ck


def _truncate_csv(path: str, max_iteration: int) -> None:
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    keep = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= max_iteration]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(keep)


def _append_csv(path: str, columns: List[str], row: Dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(columns)
        w.writerow([("" if row.get(c) is None else
                     (f"{row[c]:.8g}" if isinstance(row[c], float) else row[c])) for c in columns])


# ----------------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PPO_BC (Carroll et al. 2019), resumable.")
    p.add_argument("--layout", default="cramped_room")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--partner-model", default=None, help="default: the layout's pinned BC_train")
    p.add_argument("--allow-unselected-partner", action="store_true")
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    p.add_argument("--resume", action="store_true", help="continue from <out-dir>/resume.pt")
    p.add_argument("--stop-after-iterations", type=int, default=None,
                   help="stop cleanly after this many iterations (resume.pt is written); for testing")
    p.add_argument("--eval-every", type=int, default=10, help="BC_train monitoring evaluation, iterations")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-envs", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50, help="policy snapshot, iterations")
    p.add_argument("--resume-every", type=int, default=5, help="full resume checkpoint, iterations")
    p.add_argument("--obs-encoding", choices=["modern26", "carroll2019"], default=DEFAULT_OBS_ENCODING,
                   help="learner observation: modern26 (default; modern overcooked_ai, as WM/HAWM) or "
                        "carroll2019 (Carroll's 2019 encoder, including its object-shadowing defect)")
    p.add_argument("--coef-source", choices=["configured", "as_run"], default="as_run",
                   help="ENTROPY / VF_COEF / MAX_GRAD_NORM: 'as_run' (default; decision 6 of 20 Oct 2026) = the "
                        "values Carroll's TF graph actually used (0.0 / 0.5 / 0.5 on every layout; "
                        "overcooked.layouts.AS_RUN_COEFS); 'configured' = his configuration and the paper's Table 3 "
                        "(e.g. 0.1 / 0.5 / 0.1 on cramped_room)")
    # Overrides of Carroll's settings: for smoke tests only (recorded in config.json "overrides").
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--total-env-steps", type=float, default=None)
    p.add_argument("--minibatches", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--shaping-horizon", type=float, default=None)
    p.add_argument("--sp-horizon", nargs="+", default=None, help="two numbers, or 'none'")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from overcooked.environment import VectorizedOvercooked
    from partners.loading import (check_partner_allowed, check_selected_bc_train, make_partner,
                               selected_bc_train_path)
    from world_models.core.evaluation import evaluate

    lay = get_layout(args.layout)
    args.layout = lay.modern
    cfg = build_config(args)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    N, T, nbatch = cfg["sim_threads"], cfg["horizon"], cfg["TOTAL_BATCH_SIZE"]
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    paths = {k: os.path.join(out, v) for k, v in {"config": "config.json", "train": "train_log.csv",
                                                  "eval": "eval_log.csv", "resume": "resume.pt",
                                                  "effective": "effective.json"}.items()}

    # ---- Partner firewall (H_proxy can never be loaded here; BC_train must be the frozen one).
    partner_path = args.partner_model or selected_bc_train_path(lay.modern)
    check_partner_allowed("carroll_bc", partner_path, purpose="train")
    if not check_selected_bc_train(partner_path, lay.modern) and not args.allow_unselected_partner:
        raise SystemExit(f"[ppo_bc] FATAL: {partner_path} is not the pinned BC_train for {lay.modern}")

    if args.resume and os.path.exists(os.path.join(out, "run_complete.json")):
        print(f"[ppo_bc] {out}: run already complete (run_complete.json); nothing to do")
        return
    if args.resume:
        if not os.path.exists(paths["resume"]):
            raise SystemExit(f"[ppo_bc] --resume: {paths['resume']} not found")
        saved_cfg = json.load(open(paths["config"]))
        if config_hash(saved_cfg["config"]) != config_hash(cfg):
            raise SystemExit("[ppo_bc] FATAL: --resume with a different configuration")
    elif any(os.path.exists(paths[k]) for k in ("train", "resume", "config")):
        raise SystemExit(f"[ppo_bc] FATAL: {out} already holds a run; use --resume or a new --out-dir "
                         f"(existing outputs are never overwritten)")

    env = VectorizedOvercooked(lay.modern, num_envs=N, horizon=T, old_dynamics=True,
                               obs_encoding=cfg["obs_encoding"], compute_potential=False)
    partner = make_partner("carroll_bc", partner_path, layout=lay.modern, num_envs=N, seed=args.seed,
                           device=torch.device("cpu"), purpose="train")
    partner.check_env(env)
    C, W, H = env.channels, env.height, env.width          # overcooked.environment: obs (N, 2, C, W, H)
    torch.manual_seed(args.seed)
    net = CarrollPPONet(C, W, H, env.num_actions, cfg["NUM_FILTERS"], cfg["NUM_CONV_LAYERS"],
                        cfg["SIZE_HIDDEN_LAYERS"], cfg["NUM_HIDDEN_LAYERS"]).to(device)
    opt = TFAdam(net.parameters(), eps=1e-5)
    seats = CarrollSeatSequence()
    sp_rng = np.random.default_rng([args.seed, 11])        # self-play env selection (runner.py:34)
    shuffle_rng = np.random.default_rng([args.seed, 12])   # minibatch shuffling (ppo2.py:183)
    it, env_steps, bestrew, wall0 = 0, 0, 0.0, 0.0
    epinfobuf = collections.deque(maxlen=100)              # ppo2.py:120
    meta = {"algo": "ppo_bc", "layout": lay.modern, "layout_2019": lay.layout_2019, "obs_shape": (C, W, H),
            "num_actions": env.num_actions, "coef_source": cfg["coef_source"],
            "obs_encoding": cfg["obs_encoding"], "seat_protocol": SEAT_PROTOCOL, "partner_memory": PARTNER_MEMORY,
            "ppo_bc_version": PPO_BC_VERSION, "config": cfg, "partner": partner.describe(),
            "total_env_steps": cfg["TOTAL_ENV_STEPS"], "seed": args.seed}

    if args.resume:
        # map to the CPU: torch.set_rng_state needs CPU ByteTensors; weights are copied into place
        r = torch.load(paths["resume"], map_location="cpu", weights_only=False)
        if r["iteration"] >= cfg["NUM_UPDATES"]:
            print(f"[ppo_bc] run already complete ({r['iteration']} iterations); nothing to do")
            return
        net.load_state_dict(r["model"])
        opt.load_state_dict(r["opt"])
        torch.set_rng_state(r["torch_rng"].cpu())
        if device.type == "cuda" and r.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(r["cuda_rng"].cpu(), device)
        sp_rng.bit_generator.state = r["sp_rng"]
        shuffle_rng.bit_generator.state = r["shuffle_rng"]
        partner.load_state_dict(r["partner"])
        seats.load_state_dict(r["seats"])
        it, env_steps, bestrew, wall0 = r["iteration"], r["env_steps"], r["bestrew"], r["wall_s"]
        epinfobuf.extend(r["epinfobuf"])
        _truncate_csv(paths["train"], it)
        _truncate_csv(paths["eval"], it)
        best = os.path.join(out, "ppo_bc_best.pt")              # saved after the resume point: set aside
        if os.path.exists(best) and torch.load(best, map_location="cpu", weights_only=False)["iteration"] > it:
            os.replace(best, os.path.join(out, f"ppo_bc_best_discarded_{datetime.datetime.now():%Y%m%d_%H%M%S}.pt"))
        print(f"[ppo_bc] resumed at iteration {it} ({env_steps:,} env steps)")
    else:
        with open(paths["config"], "w") as f:
            json.dump({"config": cfg, "args": vars(args), "partner": partner.describe(),
                       "started": datetime.datetime.now().isoformat(timespec="seconds")}, f, indent=1, default=str)
    print(f"[ppo_bc] {lay.modern} ({lay.paper}) seed {args.seed}: {cfg['NUM_UPDATES']} iterations x {nbatch} "
          f"= {cfg['TOTAL_ENV_STEPS']:,} env steps; {N} envs; device {device}; overrides {cfg['overrides']}")
    print(f"[ppo_bc] loss coefficients ({cfg['coef_source']}): entropy {cfg['ENTROPY']}  vf {cfg['VF_COEF']}  "
          f"max_grad_norm {cfg['MAX_GRAD_NORM']}  (configured: {cfg['configured_coefs']})")

    milestone_iters = sorted({next(k for k in range(1, cfg["NUM_UPDATES"] + 1) if k * nbatch >= m)
                              for m in MILESTONES if m <= cfg["TOTAL_ENV_STEPS"]})

    def save_policy(name: str, extra: Dict = None):
        atomic_save({**meta, "model": net.state_dict(), "iteration": it, "env_steps": env_steps,
                     "step": env_steps, **(extra or {})}, os.path.join(out, name))

    def save_resume():
        atomic_save({"model": net.state_dict(), "opt": opt.state_dict(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                     "sp_rng": sp_rng.bit_generator.state, "shuffle_rng": shuffle_rng.bit_generator.state,
                     "partner": partner.state_dict(), "seats": seats.state_dict(), "iteration": it,
                     "env_steps": env_steps, "bestrew": bestrew, "wall_s": wall0 + time.time() - t_start,
                     "epinfobuf": list(epinfobuf), "config_sha": config_hash(cfg), "effective": effective},
                    paths["resume"])

    idx = np.arange(N)
    effective, effective_checks = None, 0
    t_start = time.time()
    while it < cfg["NUM_UPDATES"]:
        if args.stop_after_iterations is not None and it >= args.stop_after_iterations:
            break
        it += 1
        t_it = time.time()
        f_shape = schedules.shaping_for_iteration(it, nbatch, cfg["REW_SHAPING_HORIZON"])
        p_sp = schedules.self_play_for_iteration(it, nbatch, cfg["SELF_PLAY_HORIZON"])
        lr = schedules.learning_rate(it, cfg["NUM_UPDATES"], cfg["LR"], cfg["LR_ANNEALING"])
        clip = cfg["CLIPPING"]
        seat = seats.next()
        pseat_arr = np.full(N, 1 - seat)
        sp_envs = sp_rng.random(N) < p_sp
        obs = env.reset()
        partner.reset()

        mb_obs = np.zeros((T, N, C, W, H), np.float32)
        mb_act = np.zeros((T, N), np.int64)
        mb_val = np.zeros((T, N), np.float32)
        mb_nlp = np.zeros((T, N), np.float32)
        mb_rew = np.zeros((T, N), np.float32)
        mb_done = np.zeros((T, N), np.float32)
        prev_done = np.zeros(N, np.float32) if it == 1 else np.ones(N, np.float32)
        ep_sparse, ep_shaped = np.zeros(N), np.zeros(N)
        n_stuck0 = sum(a.n_stuck for row in partner.agents for a in row)
        n_act0 = sum(a.n_actions for row in partner.agents for a in row)
        partner_stays = learner_stays = 0
        for t in range(T):
            o_l = np.ascontiguousarray(obs[idx, seat])
            a, v, nlp = net.step(torch.from_numpy(o_l).to(device))
            a_np = a.cpu().numpy()
            other = np.empty(N, np.int64)
            if (~sp_envs).any():
                bc = partner.act(obs, env.states(), pseat_arr, active=~sp_envs)
                other[~sp_envs] = bc[~sp_envs]
                partner_stays += int((bc[~sp_envs] == 4).sum())
            if sp_envs.any():
                a_sp, _, _ = net.step(torch.from_numpy(np.ascontiguousarray(obs[idx, 1 - seat])).to(device))
                other[sp_envs] = a_sp.cpu().numpy()[sp_envs]
            joint = np.empty((N, 2), np.int64)
            joint[:, seat] = a_np
            joint[:, 1 - seat] = other
            mb_obs[t], mb_act[t], mb_val[t], mb_nlp[t] = o_l, a_np, v.cpu().numpy(), nlp.cpu().numpy()
            mb_done[t] = prev_done
            obs, sparse, shaped, _, dones = env.step(joint)
            team_shaped = shaped.sum(axis=1)
            mb_rew[t] = sparse + f_shape * team_shaped
            ep_sparse += sparse
            ep_shaped += team_shaped
            prev_done = dones.astype(np.float32)
            learner_stays += int((a_np == 4).sum())
        assert prev_done.all(), "every environment must finish its episode at the end of the iteration"
        epinfos = [{"r": float(ep_sparse[i] + ep_shaped[i] * f_shape), "ep_sparse_r": float(ep_sparse[i]),
                    "ep_shaped_r": float(ep_shaped[i]), "ep_length": T, "self_play": bool(sp_envs[i])}
                   for i in range(N)]
        epinfobuf.extend(epinfos)

        # ---- GAE (episode end is terminal: last_values multiplied by 0)
        with torch.no_grad():
            _, last_v = net(torch.from_numpy(np.ascontiguousarray(obs[idx, seat])).to(device))
        gamma_used, lam_used = cfg["GAMMA"], cfg["LAM"]
        advs, rets = gae(mb_rew, mb_val, mb_done, prev_done, last_v.cpu().numpy(), gamma_used, lam_used)
        b_obs, b_ret, b_act, b_val, b_nlp = map(sf01, (mb_obs, rets, mb_act, mb_val, mb_nlp))
        t_obs = torch.from_numpy(b_obs).to(device)
        t_ret, t_val, t_nlp = (torch.from_numpy(x).to(device) for x in (b_ret, b_val, b_nlp))
        t_act = torch.from_numpy(b_act).to(device)

        # ---- PPO update
        net.train()
        inds = np.arange(nbatch)
        stats, gnorms, comp = [], [], None
        used = {"loss_calls": set(), "minibatch_sizes": set(), "n_minibatches": 0, "epochs": 0,
                "gamma": gamma_used, "lam": lam_used, "num_envs": N, "steps_per_env": T}
        if lr != schedules.learning_rate(it, cfg["NUM_UPDATES"], cfg["LR"], cfg["LR_ANNEALING"]):
            raise SystemExit("[ppo_bc] FATAL: learning rate does not follow the schedule")
        for _ in range(cfg["STEPS_PER_UPDATE"]):
            used["epochs"] += 1
            shuffle_rng.shuffle(inds)
            for start in range(0, nbatch, cfg["MINIBATCH_SIZE"]):
                mb = torch.from_numpy(inds[start:start + cfg["MINIBATCH_SIZE"]]).to(device)
                ent_coef, vf_coef, max_norm = cfg["ENTROPY"], cfg["VF_COEF"], cfg["MAX_GRAD_NORM"]
                loss, st = ppo_minibatch_loss(net, t_obs[mb], t_act[mb], t_ret[mb], t_val[mb], t_nlp[mb],
                                              clip, ent_coef, vf_coef)
                if comp is None:              # first minibatch of the iteration: per-term gradient norms
                    comp = component_grad_norms(net, st[0], st[2], st[1], ent_coef, vf_coef)
                opt.zero_grad()
                loss.backward()
                gnorm = clip_by_global_norm_(net.parameters(), max_norm)
                used["loss_calls"].add((ent_coef, vf_coef, clip, max_norm))
                used["minibatch_sizes"].add(int(len(mb)))
                used["n_minibatches"] += 1
                if not (np.isfinite(gnorm) and torch.isfinite(loss)):
                    raise SystemExit(f"[ppo_bc] FATAL: non-finite loss ({float(loss)}) or gradient norm "
                                     f"({gnorm}) in iteration {it}; stopping (the last resume.pt is intact)")
                gnorms.append(gnorm)
                opt.step(lr)
                stats.append([float(x) for x in st] + [float(loss)])
        net.eval()
        env_steps += nbatch
        lossvals = np.mean(stats, axis=0)

        # ---- effective settings: captured every iteration, constant over the run and across resumes
        eff = effective_block(net, opt, used, cfg)
        if effective is None:
            if os.path.exists(paths["effective"]):
                stored = json.load(open(paths["effective"]))["effective"]
                if stored != eff:
                    diff = {k: (stored.get(k), eff.get(k)) for k in set(stored) | set(eff) if stored.get(k) != eff.get(k)}
                    raise SystemExit(f"[ppo_bc] FATAL: effective settings differ from {paths['effective']}: {diff}")
            else:
                with open(paths["effective"], "w") as f:
                    json.dump({"effective": eff, "captured_at_iteration": it,
                               "note": "values actually passed to the loss, clip, optimiser, GAE and minibatch "
                                       "loop; re-checked every iteration"}, f, indent=1)
            effective = eff
            meta["effective"] = eff
            print(f"[ppo_bc] effective: entropy {eff['ENTROPY']} vf {eff['VF_COEF']} max_grad_norm "
                  f"{eff['MAX_GRAD_NORM']} clip {eff['CLIPPING']} (value clip {eff['value_clip_range']}) "
                  f"adam eps {eff['adam_eps']} hidden {eff['hidden']} minibatch {eff['minibatch_size']} x "
                  f"{eff['minibatches_per_epoch']} x {eff['epochs_per_iteration']} epochs", flush=True)
        elif eff != effective:
            raise SystemExit(f"[ppo_bc] FATAL: effective settings changed in iteration {it}")
        effective_checks += 1

        # ---- logging (Carroll's 100-episode means) and his "best" rule
        buf_sparse = float(np.mean([e["ep_sparse_r"] for e in epinfobuf]))
        best_saved = 0
        sp_active = cfg["SELF_PLAY_HORIZON"] is not None and p_sp > 0    # ppo2.py:281
        if buf_sparse > bestrew and buf_sparse > cfg["SAVE_BEST_THRESH"] and not sp_active:
            bestrew = buf_sparse
            best_saved = 1
            save_policy("ppo_bc_best.pt", {"best_rule": "Carroll ppo2.py:277-289 (reference only)",
                                           "best_train_sparse_mean_100": bestrew})
        bc_eps = [e for e in epinfos if not e["self_play"]]
        sp_eps = [e for e in epinfos if e["self_play"]]
        n_stuck = sum(a.n_stuck for row in partner.agents for a in row) - n_stuck0
        n_act = sum(a.n_actions for row in partner.agents for a in row) - n_act0
        row = {"iteration": it, "env_steps": env_steps, "wall_s": wall0 + time.time() - t_start,
               "fps": nbatch / (time.time() - t_it), "lr": lr, "cliprange": clip, "shaping_factor": float(f_shape),
               "self_play_prob": float(p_sp), "n_self_play_envs": int(sp_envs.sum()), "learner_seat": seat,
               "sparse_bc_mean": float(np.mean([e["ep_sparse_r"] for e in bc_eps])) if bc_eps else None,
               "sparse_sp_mean": float(np.mean([e["ep_sparse_r"] for e in sp_eps])) if sp_eps else None,
               "shaped_mean": float(ep_shaped.mean()), "train_return_mean": float(np.mean([e["r"] for e in epinfos])),
               "n_bc_episodes": len(bc_eps), "n_sp_episodes": len(sp_eps),
               "eprewmean_100": float(np.mean([e["r"] for e in epinfobuf])),
               "ep_sparse_rew_mean_100": buf_sparse,
               "ep_dense_rew_mean_100": float(np.mean([e["ep_shaped_r"] for e in epinfobuf])),
               "policy_loss": lossvals[0], "value_loss": lossvals[1], "policy_entropy": lossvals[2],
               "approxkl": lossvals[3], "clipfrac": lossvals[4], "value_clipfrac": lossvals[5],
               "entropy_term": cfg["ENTROPY"] * lossvals[2], "value_term": cfg["VF_COEF"] * lossvals[1],
               "total_loss": lossvals[6], "value_mean": float(b_val.mean()), "return_mean": float(b_ret.mean()),
               "grad_norm_pg": comp[0], "grad_norm_entropy": comp[1], "grad_norm_value": comp[2],
               "explained_variance": explained_variance(b_val, b_ret),
               "grad_norm_mean": float(np.mean(gnorms)), "grad_norm_max": float(np.max(gnorms)),
               "grad_clip_frac": float(np.mean(np.asarray(gnorms) > cfg["MAX_GRAD_NORM"])),
               "partner_unstuck_rate": n_stuck / n_act if n_act else None,
               "partner_stay_rate": partner_stays / max(1, len(bc_eps) * T) if bc_eps else None,
               "learner_stay_rate": learner_stays / (N * T), "best_saved": best_saved}
        row = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in row.items()}
        _append_csv(paths["train"], TRAIN_COLUMNS, row)
        print(f"[ppo_bc] it {it:4d}/{cfg['NUM_UPDATES']} steps {env_steps:>10,} seat P{seat} f {f_shape:.3f} "
              f"p_sp {p_sp:.3f} ({int(sp_envs.sum())} SP) sparse(BC) {row['sparse_bc_mean'] or float('nan'):6.1f} "
              f"sparse100 {buf_sparse:6.1f} ent {lossvals[2]:.3f} ev {row['explained_variance']:.2f} "
              f"|g| {row['grad_norm_mean']:.3g} clip {row['grad_clip_frac']:.2f} "
              f"[{time.time() - t_it:.1f}s]", flush=True)

        # ---- BC_train monitoring evaluation (never H_proxy)
        if it % args.eval_every == 0 or it == cfg["NUM_UPDATES"]:
            mon = partner.spawn(num_envs=args.eval_envs, seed=args.seed + it, purpose="monitor")
            res = evaluate(PPOActorAdapter(net, device), mon, lay.modern, num_episodes=args.eval_episodes,
                           num_envs=args.eval_envs, seed=args.seed + it, device=device, ego_seat="random",
                           obs_encoding=cfg["obs_encoding"])
            s, bs = res["by_signal"]["sparse"], res.get("by_seat", {})
            _append_csv(paths["eval"], EVAL_COLUMNS, {
                "iteration": it, "env_steps": env_steps, "sparse_mean": s["mean"], "sparse_std": s["std"],
                "sparse_max": s["max"], "sparse_min": s["min"], "n_episodes": res["n_episodes"],
                "sparse_mean_p0": bs.get("0", {}).get("mean"), "n_p0": bs.get("0", {}).get("n"),
                "sparse_mean_p1": bs.get("1", {}).get("mean"), "n_p1": bs.get("1", {}).get("n")})
            print(f"[ppo_bc] eval (BC_train) it {it}: sparse {s['mean']:.1f} ± {s['std']:.1f}", flush=True)

        # ---- checkpoints
        if it in milestone_iters or it % args.save_every == 0 or it == cfg["NUM_UPDATES"]:
            save_policy(f"ppo_bc_iter{it:04d}_step{env_steps}.pt")
        if it == cfg["NUM_UPDATES"]:
            save_policy("ppo_bc_final.pt")
        if it % args.resume_every == 0 or it == cfg["NUM_UPDATES"]:
            save_resume()
    if args.stop_after_iterations is not None and it < cfg["NUM_UPDATES"]:
        save_resume()
        print(f"[ppo_bc] stopped after iteration {it}; continue with --resume")
        return
    with open(os.path.join(out, "run_complete.json"), "w") as f:
        json.dump({"iterations": it, "env_steps": env_steps, "effective": effective,
                   "effective_checked_iterations_last_process": effective_checks,
                   "time": datetime.datetime.now().isoformat(timespec="seconds")}, f)
    print(f"[ppo_bc] DONE: {it} iterations, {env_steps:,} env steps")


if __name__ == "__main__":
    main()
