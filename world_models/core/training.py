"""Trainer of the DreamerV3-aligned cooperative world model.

    python -m world_models.core.training --layout cramped_room --partner-type carroll_bc --partner-model <BC_train .npz>
        --out-dir <run> --total-env-steps N --train-ratio R --replay-capacity C [protocol options]

The trainer has no default for the replay ratio (--train-ratio) or the replay capacity (--replay-capacity) and needs
both on the command line. The reported experiments use train ratio 128 and replay capacity 200,000 stored steps
(configs/), which differ from DreamerV3's reference settings (replay size 5e6; train ratio set per benchmark).

Numerics: strict float32, TF32 disabled (world_models/core/precision.py). main() applies it before seeding and building
anything, in fresh and resumed runs alike, and checks it again before the first update and at every checkpoint and
resume point; the resolved configuration records it (config['precision']; config.json also the flags read back at the
start), so a resume.pt recorded under other settings is refused by the configuration check.

Reference: dreamerv3/agent.py:137-240 (Agent.train / Agent.loss), 312-340 (_apply_replay_context), 342-379
(_make_opt) and embodied/run/train.py:24-25, 70-81 (Ratio, trainfn) of DreamerV3 at e3f0224.

One update (combined_step), in DV3's order:
  replay context   the stored entry of position 0 of each 65-step window is the start carry; positions 1..64 are
                   trained (obs, is_first, rewards); prevact[t] = the joint action stored at t - 1 (agent.py:312-340)
  world model      wm_loss (world_models/core/losses.py): encoder, RSSM observe with resets, decoder, reward head on the
                   INCOMING reward sparse + c * shaped (c: the shaping schedule at the current env step), partner head
  actor-critic     ac_losses: imagination from all B * T posterior states in (B, T) order, H = 15; imag_loss; repl_loss
                   with boot = the imagination return at each start
  sum              loss = sum_k scale_k * mean(loss_k) (rec 1, rew 1, dyn 1, rep 0.1, partner 1, policy 1, value 1,
                   repval 0.3) -> one backward
  optimiser        world_models/core/optimizers.py unchanged: agc_clip_(0.3, pmin 1e-3) -> LaProp(beta1 0.9, beta2 0.999,
                   eps 1e-20, wd 0) with the learning rate of DV3's schedule for this update (lr_at: linear 0 -> 4e-5
                   over 1,000 updates, then constant; optax's float32 arithmetic, so update 0 has lr exactly 0)
  slow critic      SlowCritic.update() after the optimiser step (agent.py:142)
  write-back       the training posterior entries of positions 1..64 are written to the replay at their step ids
                   (agent.py:144-150; ReplayV3.update_entries), before the next batch is drawn
combined_step keeps every metric on the device: the loop accumulates them (DeviceMetrics) and copies them to the
host once per log row. Host synchronisations remain inside reused, unchanged code: agc_clip_ reads each tensor's clip
scale (.item(), optimizers.py), SlowCritic.update reads its counter (heads.py) and Normalize.update checks finiteness
(normalize.py); the write-back copies the entries to the host, as DV3's replay.update does.

Schedule (DV3 embodied/run/train.py:70-81). Updates are due by world_models.core.train_common.ReplayRatioScheduler
(reused unchanged: DV3's Ratio with an exact fractional accumulator; first call 1), called once per collection cycle
with the number of STORED steps: DV3's step counter counts driver steps, and a 400-step episode is 401 driver steps
(obs_0 .. obs_400), which is what the collector stores. Training starts at the first cycle at which the
replay holds batch_size * batch_length items (len(replay), DV3's condition). The budget (--total-env-steps) and the
log, evaluation, checkpoint and resume cadences count executed env transitions (the protocol's env steps).

Protocol: partner firewall first (pinned BC_train only);
ego seats random / Carroll / fixed; reward-shaping team or ego; shaping schedules constant / linear / window applied
when a batch is sampled; monitoring evaluation every --eval-every env
steps with fresh BC_train agents and a random ego seat per episode (world_models.core.evaluation.evaluate, sampled latents and actions);
records config.json, partner.json, train_metrics.csv, eval_log.csv, episode_log.csv, run_complete.json.

Checkpoints (every --save-every env steps and at the final step; atomic): dreamer_step{N}.pt (everything except the
replay), dreamer_wm_step{N}.pt (world model incl. the partner head), dreamer_actor_step{N}.pt (actor; carries wm_path).
Every checkpoint carries arch_family 'dv3', arch_version (world_models/core/rssm.py), the resolved configuration and the code
provenance (git commit of the working tree and SHA-256 of every code file the trainer imports) (T-CK-4). Non-dv3 code
refuses them (world_models.core.evaluation.check_arch_version); world_models/core/state.py refuses checkpoints of other families (T-CK-3).

Resume: resume.pt (models, optimiser, normalisers, slow critic, counters, collector and partner state, scheduler,
metric accumulators, every RNG state) and the replay in a separate file resume_replay_step{N}.npz written by
ReplayV3.save (streamed: no copy of the replay in host RAM). The replay file is written first, then resume.pt (which
names it and records its size), then the previous replay file is removed. Resume points are episode boundaries
(--resume-every, a multiple of num_envs * env_horizon). Every argument must match the run's (except --resume,
--stop-at-env-steps, --resume-every, --cpu); log rows written after the resume point are dropped. On the CPU a resumed
run is bit-identical to an uninterrupted one (T-CK-2).

Disabled options: DV3 self-play (--self-play-horizon) is kept in the parser with its default (absent) so that the
recorded arguments keep their keys; any value is refused in check_args. resume.pt files that record the
ego-interaction oversampling or actor-critic-row options (not part of this code) are refused.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from world_models.core.normalize import make_advnorm, make_retnorm, make_valnorm          # noqa: E402
from world_models.core.optimizers import LaProp, agc_clip_                                # noqa: E402
from world_models.core.train_common import (EPISODE_LOG_COLUMNS, SHAPING_SCHEDULES,  # noqa: E402
                               ReplayRatioScheduler, _silence, atomic_save, shaping_coefficient)

from .collector import REWARD_SHAPING_MODES, CollectorV3, make_replay_for  # noqa: E402
from .heads import Actor, Critic, SlowCritic                                 # noqa: E402
from .imagination import IMAG_HORIZON                                            # noqa: E402
from .losses import (AC_LOSS_SCALES, CONTDISC, HORIZON, IMAG_LOSS_KW, REPL_LOSS_KW,  # noqa: E402
                     WM_LOSS_SCALES, WorldModel, ac_losses, partner_ce_mask, wm_loss)
from .observation import ObsSpec                                                     # noqa: E402
from .determinism import STACK_KEYS, apply_determinism, check_determinism, runtime_environment  # noqa: E402
from .precision import PRECISION_CONFIG, apply_strict_float32, check_strict_float32  # noqa: E402
from .rssm import ARCH_FAMILY, ARCH_VERSION, DEFAULT_ACT_SPACE, SIZE12M     # noqa: E402
from .state import OBS_ENCODING, PolicyV3, RSSMACActorV3, check_dv3_ckpt, torch_load    # noqa: E402

TRAINER_VERSION = "2026-11-07.1"       # recorded in every checkpoint's provenance
# The optional --partner-mix (partners.mixture) does not change TRAINER_VERSION: without it the code path and the
# recorded arguments are unchanged (the argument is not recorded when absent); with it, the run records partner_mix in
# its arguments and the mixture (with its version) in partner.json.
RESUME_FORMAT = "dv3-resume-1"
# Model presets. "dv3-12m-coop": DV3's size12m RSSM (deter 2048). "tiny" is for tests and the CPU smoke run only (never
# a training run of record).
PRESETS = {
    "dv3-12m-coop": {"rssm": dict(SIZE12M)},
    "tiny": {"rssm": dict(deter=64, hidden=32, stoch=4, classes=4, blocks=4)},
}
OPT = {"lr": 4e-5, "agc": 0.3, "agc_pmin": 1e-3, "eps": 1e-20, "beta1": 0.9, "beta2": 0.999, "wd": 0.0,
       "warmup": 1000, "schedule": "const"}                                  # configs.yaml agent.opt
SLOWVALUE = {"rate": 0.02, "every": 1}                                       # configs.yaml slowvalue
REPLAY_CONTEXT = 1                                                           # configs.yaml replay_context
PARTNER_ACTIONS = 6
REPLAY_STREAM = 21                     # SeedSequence tag of the replay sampler (partners 1, seats 2, self-play 13)
EVAL_LOG_COLUMNS = ("env_steps,sparse_mean,sparse_std,sparse_max,sparse_min,shaped_mean,n_episodes,"
                    "sparse_mean_p0,n_p0,sparse_mean_p1,n_p1,train_eps_p0,train_eps_p1")
PROGRESS_COLUMNS = ("env_steps", "stored_steps", "grad_steps", "n_updates", "wall_time_s", "env_steps_per_s",
                    "replay_items", "lr", "train_eps_p0", "train_eps_p1", "shaping_factor", "replay_ratio",
                    "agc_min_scale")
EVAL_COLUMNS = ("eval_env_steps", "eval_sparse_mean", "eval_sparse_std", "eval_sparse_p0", "eval_sparse_p1",
                "eval_shaped_mean")
# Settings a resumed run may change
RESUME_FREE_ARGS = ("resume", "stop_at_env_steps", "resume_every", "cpu")


# ============================================================================================= learning-rate schedule
def lr_at(update: int, lr: float = OPT["lr"], warmup: int = OPT["warmup"]) -> float:
    """DV3's learning rate for the update with optimiser count `update` (0 for the first update): optax
    join_schedules([linear_schedule(0, lr, warmup), constant_schedule(lr)], [warmup]) as built by _make_opt
    (agent.py:375-378), evaluated as optax does in float32: (init - end) * (1 - count / warmup) + end."""
    k = int(update)
    if k < 0:
        raise ValueError(update)
    if not warmup or k >= warmup:
        return float(np.float32(lr))
    f32 = np.float32
    frac = f32(1) - f32(k) / f32(warmup)
    return float(f32(f32(f32(0.0) - f32(lr)) * frac) + f32(lr))


# =============================================================================================== modules and update
class TrainModules:
    """Everything one update touches: world model (incl. partner head), actor, critic, slow critic, normalisers, the
    single optimiser and its parameter list (wm, actor, critic; the slow critic is not optimised)."""

    def __init__(self, wm, actor, critic, slow_critic, retnorm, valnorm, advnorm, device):
        self.wm, self.actor, self.critic, self.slow_critic = wm, actor, critic, slow_critic
        self.retnorm, self.valnorm, self.advnorm = retnorm, valnorm, advnorm
        self.params = list(wm.parameters()) + list(actor.parameters()) + list(critic.parameters())
        if len({id(p) for p in self.params}) != len(self.params):
            raise RuntimeError("a parameter is listed twice")
        self.opt = LaProp(self.params, lr=0.0, betas=(OPT["beta1"], OPT["beta2"]), eps=OPT["eps"],
                          weight_decay=OPT["wd"])
        self.device = device

    def state_dict(self) -> Dict:
        return {"wm": self.wm.state_dict(), "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                "slow_critic": self.slow_critic.state_dict(), "retnorm": self.retnorm.state_dict(),
                "valnorm": self.valnorm.state_dict(), "advnorm": self.advnorm.state_dict(),
                "opt": self.opt.state_dict()}

    def load_state_dict(self, d: Dict) -> None:
        for k in ("wm", "actor", "critic", "slow_critic", "retnorm", "valnorm", "advnorm"):
            getattr(self, k).load_state_dict(d[k])
        self.opt.load_state_dict(d["opt"])


# --model. "wm" (default): joint-action world model with a teammate head on the full state (internal variant);
# "hawm": HAWM; "wmcap": "wm" with a wider latent (internal capacity control).
MODELS = ("wm", "hawm", "wmcap")
# "hawmjkl" (one KL floor on the summed KL) and "hawmfull" (ToM head on [h, z_env, z_team]): internal HAWM ablations.
# "wmdv3": WM, the conventional DreamerV3 world model (ego-only dynamics, no teammate head; world_models/wm.py).
MODELS = MODELS + ("hawmjkl", "hawmfull", "wmdv3")
# "hawmmod" / "hawmind": HAWM-Coupled / HAWM-Decoupled (world_models/split_recurrent.py): separate env / team recurrent modules
# with (hawmmod) or without (hawmind, masked inputs) direct latent cross-conditioning.
MODELS = MODELS + ("hawmmod", "hawmind")
# "hawmmodsep": HAWM-Coupled-Separated (world_models/coupled_separated.py): HAWM-Coupled with the observation split between the
# modules (separate encoders / decoders; K_min context).
MODELS = MODELS + ("hawmmodsep",)
# "hawmindsep": HAWM-Separated (world_models/separated.py): HAWM-Coupled-Separated with HAWM-Decoupled's masked
# cross-conditioning.
MODELS = MODELS + ("hawmindsep",)


def model_factors(preset: str) -> Dict[str, int]:
    """HAWM factor sizes: z_env = the preset's latent (32 for dv3-12m-coop, as the WM), z_team 8 x classes (the
    tiny test preset: a quarter of its latent, at least 1)."""
    env = int(PRESETS[preset]["rssm"]["stoch"])
    return {"env_stoch": env, "team_stoch": 8 if preset == "dv3-12m-coop" else max(1, env // 4)}


def wm_config(preset: str, obs_shape, obs_encoding: str = OBS_ENCODING, model: str = "wm") -> Dict:
    """What the world model is built from (recorded in every checkpoint; world_models/core/state.build_world_model). The "wm"
    model's record has no "model" key; HAWM records its factors, "wmcap" its wider latent."""
    cfg = {"preset": preset, "rssm_kw": dict(PRESETS[preset]["rssm"]), "act_space": dict(DEFAULT_ACT_SPACE),
           "partner_actions": PARTNER_ACTIONS, "obs_shape": [int(x) for x in obs_shape], "obs_encoding": obs_encoding}
    if model == "hawm":
        cfg["model"], cfg["factors"] = "hawm", model_factors(preset)
    elif model in ("hawmjkl", "hawmfull"):     # HAWM ablations: HAWM's record plus the model name
        cfg["model"], cfg["factors"] = model, model_factors(preset)
    elif model in ("hawmmod", "hawmind", "hawmmodsep", "hawmindsep"):   # HAWM-Coupled / -Decoupled, Separated variants
        from world_models.split_recurrent import default_team_blocks
        blocks = int(PRESETS[preset]["rssm"]["blocks"])
        tb = default_team_blocks(blocks)
        cfg["model"], cfg["factors"] = model, model_factors(preset)
        cfg["modules"] = {"team_blocks": tb, "env_blocks": blocks - tb}
    elif model == "wmdv3":                     # WM (wmdv3): the record with the ego-only action space
        cfg["model"], cfg["act_space"] = "wmdv3", {"ego": DEFAULT_ACT_SPACE["ego"]}
    elif model == "wmcap":
        f = model_factors(preset)
        cfg["model"] = "wmcap"
        cfg["rssm_kw"]["stoch"] = f["env_stoch"] + f["team_stoch"]
    elif model != "wm":
        raise ValueError(model)
    return cfg


def build_modules(preset: str, obs_shape, device, model: str = "wm", ac_input: str = "full") -> TrainModules:
    """Construct every module of a preset (global torch generator: seed it first). model / ac_input: --model and
    --ac-input (the defaults build the "wm" modules, always in the same order)."""
    from .state import build_world_model, make_actor, make_critic
    wm = build_world_model(wm_config(preset, obs_shape, model=model), device)
    actor = make_actor(wm, PARTNER_ACTIONS, ac_input).to(device)
    critic = make_critic(wm, ac_input).to(device)
    slow = SlowCritic(critic, rate=SLOWVALUE["rate"], every=SLOWVALUE["every"]).to(device)
    return TrainModules(wm, actor, critic, slow, make_retnorm().to(device), make_valnorm().to(device),
                        make_advnorm().to(device), device)


def batch_to_device(batch: Dict[str, np.ndarray], coef: float, device) -> Dict[str, torch.Tensor]:
    """A ReplayV3 batch (B, L = T + 1, ...) as tensors; reward = sparse + coef * shaped (the training reward of the
    shaping schedule at the current env step, composed at sampling time)."""
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
    reward = batch["sparse"] + np.float32(coef) * batch["shaped"]
    return {"obs": t(batch["obs"]).float(), "reward": t(reward.astype(np.float32)), "is_first": t(batch["is_first"]),
            "is_last": t(batch["is_last"]), "is_terminal": t(batch["is_terminal"]),
            "ego_action": t(batch["ego_action"]).long(), "partner_action": t(batch["partner_action"]).long(),
            "act_valid": t(batch["act_valid"]), "deter": t(batch["deter"]), "stoch": t(batch["stoch"]).long()}


def combined_step(m: TrainModules, b: Dict[str, torch.Tensor], lr: float) -> Dict:
    """One update (module docstring). b: batch_to_device output; lr: lr_at(optimiser count). Returns device tensors:
    metrics {name: 0-dim}, entries {deter (B, T, D) float16, stoch (B, T, S) int8} of positions 1..T, and the AGC
    diagnostic agc_min_scale (a host float computed by the unchanged agc_clip_). The world model and the actor-critic
    both use every row of the batch."""
    K = REPLAY_CONTEXT
    wm = m.wm
    carry = wm.rssm.carry_from_entry(b["deter"][:, K - 1], b["stoch"][:, K - 1])        # agent.py:325-331
    rhs = lambda x: x[:, K:]
    obs, is_first, is_last, is_term, reward = (rhs(b[k]) for k in ("obs", "is_first", "is_last", "is_terminal",
                                                                    "reward"))
    prevact = {"ego": b["ego_action"][:, K - 1:-1], "partner": b["partner_action"][:, K - 1:-1]}   # agent.py:333
    pmask = partner_ce_mask(is_last, rhs(b["act_valid"]))
    pact = rhs(b["partner_action"])
    wm_total, wl, wo = wm_loss(wm, carry, obs, prevact, is_first, reward, pact, pmask)
    hit = None
    if wm.partner_head is not None:               # (WM / wmdv3 has no teammate head)
        with torch.no_grad():                     # partner-head accuracy on the counted steps (metric only)
            hit = (wm.partner_head(wm.rssm.feat2tensor(wo["feat"])).logits.argmax(-1) == pact) & pmask
    ac_total, al, ao = ac_losses(wm, m.actor, m.critic, m.slow_critic, m.retnorm, m.valnorm, m.advnorm, wo["feat"],
                                 wo["entries"], reward, is_last, is_term, update=True)
    loss = wm_total + ac_total
    m.opt.zero_grad(set_to_none=True)
    loss.backward()
    agc_min = agc_clip_(m.params, clip=OPT["agc"], pmin=OPT["agc_pmin"])
    finite_grads = torch.stack([torch.isfinite(p.grad).all() for p in m.params if p.grad is not None]).all()
    for g in m.opt.param_groups:
        g["lr"] = lr
    m.opt.step()
    m.slow_critic.update()
    with torch.no_grad():
        mets = {f"wm/{k}": v.detach() for k, v in wo["terms"].items()}
        mets["wm/total"] = wm_total.detach()
        mets.update({f"wm/{k}": v.detach() for k, v in wo["metrics"].items()})
        if hit is not None:
            mets["wm/partner_acc"] = hit.float().sum() / wo["partner_count"].clamp(min=1.0)
        mets.update({f"ac/{k}": v.detach().mean() for k, v in al.items()})
        mets["ac/total"] = ac_total.detach()
        mets.update({f"imag/{k}": v.detach().float() for k, v in ao["metrics"].items()})
        mets["imag/retnorm_scale"] = m.retnorm.stats()[1].detach().float()
        mets["loss/total"] = loss.detach()
        mets["finite/loss"] = torch.isfinite(loss.detach()).float()
        mets["finite/grads"] = finite_grads.float()
        ent = wo["entries"]
        entries = {"deter": ent["deter"].detach().to(torch.float16), "stoch": ent["stoch"].detach().argmax(-1).to(torch.int8)}
    return {"metrics": mets, "entries": entries, "agc_min_scale": agc_min}


def write_back(replay, batch: Dict[str, np.ndarray], out: Dict) -> int:
    """agent.py:144-150: the entries of positions 1..T to the replay at their step ids (host copy of the entries)."""
    return replay.update_entries(batch["env"], batch["stepid"][:, REPLAY_CONTEXT:],
                                 out["entries"]["deter"].cpu().numpy(), out["entries"]["stoch"].cpu().numpy())


class DeviceMetrics:
    """Sums of the per-update metrics, kept on the device; one host copy per row."""

    def __init__(self):
        self.sums: Dict[str, torch.Tensor] = {}
        self.n = 0
        self.agc_min = None

    def add(self, out: Dict) -> None:
        mets = out["metrics"]
        if self.sums and set(mets) != set(self.sums):
            raise KeyError(sorted(set(mets) ^ set(self.sums)))
        for k, v in mets.items():
            self.sums[k] = self.sums[k] + v if k in self.sums else v.clone()
        self.n += 1
        a = float(out["agc_min_scale"])
        self.agc_min = a if self.agc_min is None else min(self.agc_min, a)

    def means(self, keys: List[str]) -> Dict[str, Optional[float]]:
        if not self.n:
            return {k: None for k in keys}
        vals = torch.stack([self.sums[k].float() for k in keys]).cpu().tolist()   # the row's single host copy
        return {k: v / self.n for k, v in zip(keys, vals)}

    def reset(self) -> None:
        self.sums, self.n, self.agc_min = {}, 0, None

    def state_dict(self) -> Dict:
        return {"sums": {k: v.detach().cpu() for k, v in self.sums.items()}, "n": self.n, "agc_min": self.agc_min}

    def load_state_dict(self, d: Dict, device) -> None:
        self.sums = {k: v.to(device) for k, v in d["sums"].items()}
        self.n, self.agc_min = int(d["n"]), d["agc_min"]


METRIC_KEYS = None          # fixed on the first update of a run (sorted metric names); recorded in config.json


class MetricsLog:
    """train_metrics.csv: progress columns, the means of every metric over the updates since the previous row, and
    the most recent monitoring evaluation. The column set is the sorted metric names of combined_step, so the file is
    created at the first update: rows start at the first log tick after training has started (no rows with
    n_updates = 0; eval_log.csv has every evaluation from the first one)."""

    def __init__(self, path: str, metric_keys: List[str]):
        self.path, self.metric_keys = path, list(metric_keys)
        self.columns = list(PROGRESS_COLUMNS) + self.metric_keys + list(EVAL_COLUMNS)
        header = ",".join(self.columns)
        if os.path.exists(path):
            with open(path) as f:
                if f.readline().strip() != header:
                    raise SystemExit(f"[dv3] {path} has a different header; not appended to")
        else:
            with open(path, "w") as f:
                f.write(header + "\n")
        self.dev = DeviceMetrics()
        self.last_eval = {k: None for k in EVAL_COLUMNS}

    def row(self, **progress) -> Dict:
        r = {**progress, "n_updates": self.dev.n, "agc_min_scale": self.dev.agc_min, **self.dev.means(self.metric_keys)}
        self.dev.reset()
        return r

    def set_eval(self, env_steps, stats, by_seat, shaped_mean) -> None:
        self.last_eval = {"eval_env_steps": env_steps, "eval_sparse_mean": stats["mean"], "eval_sparse_std": stats["std"],
                          "eval_sparse_p0": by_seat["0"]["mean"], "eval_sparse_p1": by_seat["1"]["mean"],
                          "eval_shaped_mean": shaped_mean}

    def write(self, r: Dict) -> None:
        r = {**r, **self.last_eval}
        fmt = lambda v: "" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))
        with open(self.path, "a") as f:
            f.write(",".join(fmt(r.get(k)) for k in self.columns) + "\n")

    def state_dict(self) -> Dict:
        return {"dev": self.dev.state_dict(), "last_eval": dict(self.last_eval)}

    def load_state_dict(self, d: Dict, device) -> None:
        self.dev.load_state_dict(d["dev"], device)
        self.last_eval = dict(d["last_eval"])


# ================================================================================================ records, provenance
def code_files() -> List[str]:
    """The code a world-model run executes: world_models/ and the partner and environment modules it uses."""
    own = []
    for sub in ("world_models/core", "world_models"):
        d = os.path.join(_REPO_ROOT, *sub.split("/"))
        own += sorted(f"{sub}/{n}" for n in os.listdir(d) if n.endswith(".py"))
    reused = ["partners/__init__.py", "partners/loading.py", "partners/mixture.py", "partners/bc.py",
              "partners/features.py", "overcooked/__init__.py", "overcooked/environment.py", "overcooked/encoding.py",
              "overcooked/seats.py"]
    return own + [f for f in reused if os.path.exists(os.path.join(_REPO_ROOT, f))]


def provenance() -> Dict:
    """Git commit of the working tree (and whether the code files differ from it) and SHA-256 of each code file."""
    files = code_files()
    sha = {}
    for rel in files:
        with open(os.path.join(_REPO_ROOT, *rel.split("/")), "rb") as f:
            sha[rel] = hashlib.sha256(f.read()).hexdigest()
    h = hashlib.sha256()
    for rel in files:
        h.update(rel.encode()); h.update(sha[rel].encode())
    rec = {"code_files_sha256": sha, "code_digest": h.hexdigest(), "trainer_version": TRAINER_VERSION}
    try:
        git = ["git", "--no-optional-locks", "-C", _REPO_ROOT]
        rec["git_commit"] = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True,
                                           check=True, timeout=60).stdout.strip()
        st = subprocess.run(git + ["status", "--porcelain", "--untracked-files=all", "--"] + files,
                            capture_output=True, text=True, check=True, timeout=60).stdout
        rec["code_files_differ_from_commit"] = sorted(l[3:] for l in st.splitlines() if l.strip())
    except Exception as e:                       # no git: the file hashes are the provenance
        rec["git_commit"], rec["git_error"] = None, f"{type(e).__name__}: {e}"
    return rec


def run_config(args, obs_shape, n_actions: int) -> Dict:
    """The resolved configuration (T-CFG-1 compares it with DreamerV3's configs.yaml)."""
    model = getattr(args, "model", "wm")
    extra = {} if getattr(args, "ac_input", "full") == "full" else {"ac_input": args.ac_input}
    cfg = {"preset": args.preset, "wm": wm_config(args.preset, obs_shape, model=model), **extra,
            "loss_scales": {**WM_LOSS_SCALES, **AC_LOSS_SCALES}, "imag_loss": dict(IMAG_LOSS_KW),
            "repl_loss": dict(REPL_LOSS_KW), "horizon": HORIZON, "contdisc": CONTDISC, "imag_length": IMAG_HORIZON,
            "imag_last": 0, "ac_grads": False, "reward_grad": True, "repval_grad": True, "continue_head": False,
            "opt": dict(OPT), "slowvalue": dict(SLOWVALUE), "replay_context": REPLAY_CONTEXT,
            "replay": {"capacity": int(args.replay_capacity), "online": True, "length": args.batch_length + REPLAY_CONTEXT,
                       "stored_dtypes": "obs uint8, deter float16, stoch int8 class indices"},
            "batch_size": args.batch_size, "batch_length": args.batch_length, "train_ratio": float(args.train_ratio),
            "actor": {"layers": 3, "units": 256, "unimix": 0.0, "outscale": 0.01, "actions": int(n_actions)},
            "critic": {"layers": 3, "units": 256, "bins": 255, "outscale": 0.0},
            "reward_head": {"layers": 1, "units": 256, "bins": 255, "outscale": 0.0},
            "partner_head": {"layers": 2, "units": 256, "classes": PARTNER_ACTIONS},
            "retnorm": {"impl": "perc", "rate": 0.01, "perclo": 5.0, "perchi": 95.0, "limit": 1.0, "debias": False},
            "valnorm": {"impl": "none"}, "advnorm": {"impl": "none"}, "precision": dict(PRECISION_CONFIG)}
    if model == "wmdv3":                       # WM (wmdv3) has no teammate head (recorded)
        cfg["partner_head"] = None
    return cfg


def _resume_keys(args) -> Dict:
    return {k: v for k, v in vars(args).items() if k not in RESUME_FREE_ARGS}


# ===================================================================================================== evaluation
def monitor_eval(wm, actor, partner, layout, num_episodes, num_envs, horizon, device, seed):
    """Monitoring evaluation: a fresh BC_train partner (spawn, purpose
    'monitor'), ego seat random per episode, sampled latents and actions (RSSMACActorV3)."""
    from world_models.core.evaluation import evaluate
    eval_partner = partner.spawn(num_envs=num_envs, seed=seed, purpose="monitor")
    if eval_partner.kind == "carroll_bc" and eval_partner.dataset != "bc_train":
        raise RuntimeError("monitoring evaluation must use BC_train")
    ai = RSSMACActorV3(wm, actor, num_envs=num_envs, device=device)
    return evaluate(ai_actor=ai, partner=eval_partner, layout=layout, num_episodes=num_episodes, horizon=horizon,
                    num_envs=num_envs, seed=seed, device=device, ego_seat="random", obs_encoding=OBS_ENCODING)


# =========================================================================================================== main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Trainer of the DreamerV3-aligned cooperative world model (world_models.core).")
    p.add_argument("--layout", required=True)
    p.add_argument("--partner-type", required=True, choices=["carroll_bc"],
                   help="the training partner: the pinned BC_train .npz (partners.loading firewall)")
    p.add_argument("--partner-model", required=True)
    p.add_argument("--allow-unselected-partner", action="store_true")
    p.add_argument("--partner-mix", default=None, choices=[None, "bc3"],
                   help="M1 (17 Nov 2026): per (environment, episode) a partner condition drawn uniformly from BC_train, "
                        "BC_train without cooking, BC_train without serving (partners.mixture); default: BC_train only")
    p.add_argument("--model", default="wm", choices=list(MODELS),
                   help="19 Nov 2026: 'hawm' = HAWM v0.2 (world_models: factorised z_env / z_team, ToM head on z_team); "
                        "'wmcap' = the WM with a 40 x 16 latent (capacity control); 25 Nov 2026 ablations: 'hawmjkl' "
                        "= HAWM with one KL floor on the summed KL, 'hawmfull' = HAWM with the ToM head on "
                        "[h, z_env, z_team], 'wmdv3' = conventional DreamerV3 (ego-only dynamics, no teammate head); "
                        "default: the WM (not recorded)")
    p.add_argument("--ac-input", default="full", choices=["full", "env"],
                   help="'env' (HAWM-noCond, --model hawm only): actor and critic read [h, z_env]; default: the full "
                        "feature (not recorded)")
    p.add_argument("--train-ego-seat", default="random", choices=["random", "carroll", "0", "1"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--preset", default="dv3-12m-coop", choices=list(PRESETS),
                   help="model size; 'tiny' is for tests and the CPU smoke run only")
    p.add_argument("--total-env-steps", type=int, required=True, help="budget in executed env transitions")
    p.add_argument("--train-ratio", type=float, required=True,
                   help="replayed steps per stored step (DV3 train_ratio). No default: the launcher supplies decision "
                        "D5 (32)")
    p.add_argument("--replay-capacity", type=int, required=True,
                   help="stored steps over all envs. No default: the launcher supplies decision D4 (200,000)")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--env-horizon", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--batch-length", type=int, default=64)
    p.add_argument("--reward-shaping", default="team", choices=list(REWARD_SHAPING_MODES))
    p.add_argument("--shaping-schedule", default="constant", choices=list(SHAPING_SCHEDULES))
    p.add_argument("--shaping-horizon", type=float, default=None)
    p.add_argument("--shaping-window", type=float, nargs=2, default=None, metavar=("START", "END"))
    p.add_argument("--self-play-horizon", type=float, nargs=2, default=None, metavar=("START", "END"),
                   help="REMOVED (12 Nov 2026): DV3 self-play; only the default (absent) is accepted")
    p.add_argument("--obs-encoding", default=OBS_ENCODING, choices=[OBS_ENCODING],
                   help="the dv3 observation model covers the 26-channel modern encoding only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-envs", type=int, default=5)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-every", type=int, default=51200)
    p.add_argument("--stop-at-env-steps", type=int, default=None)
    p.add_argument("--deterministic", action="store_true",
                   help="strict GPU determinism (world_models/core/determinism.py; 22 Nov 2026): deterministic algorithms, "
                        "cuDNN deterministic, CUBLAS_WORKSPACE_CONFIG=:4096:8, PYTHONHASHSEED=0 required. Recorded; "
                        "a run never changes mode on resume. Absent: the default GPU kernels (all earlier runs)")
    return p


def check_args(p, args) -> None:
    if args.shaping_schedule == "linear" and not args.shaping_horizon:
        p.error("--shaping-schedule linear needs --shaping-horizon")
    if args.shaping_schedule == "window":
        if args.shaping_window is None:
            p.error("--shaping-schedule window needs --shaping-window START END")
        if args.shaping_horizon is not None:
            p.error("--shaping-horizon belongs to --shaping-schedule linear, not window")
        if not 0 <= args.shaping_window[0] < args.shaping_window[1]:
            p.error(f"--shaping-window: need 0 <= START < END (got {args.shaping_window})")
    elif args.shaping_window is not None:
        p.error("--shaping-window needs --shaping-schedule window")
    if args.self_play_horizon is not None:
        p.error(f"--self-play-horizon was removed on 12 Nov 2026 (DV3 self-play is not part of this project; its code is "
                f"in Git history at 22cd833); got {args.self_play_horizon!r}")
    if args.train_ratio <= 0 or args.total_env_steps <= 0:
        p.error("--train-ratio and --total-env-steps must be positive")
    if args.ac_input != "full" and args.model != "hawm":
        p.error("--ac-input env (HAWM-noCond) needs --model hawm")
    if args.replay_capacity // args.num_envs < args.batch_length + REPLAY_CONTEXT:
        p.error("--replay-capacity / --num-envs must hold at least one window of batch_length + 1 steps")
    rnd = args.num_envs * args.env_horizon
    if args.resume_every and args.resume_every % rnd:
        p.error(f"--resume-every must be a multiple of num_envs * env_horizon = {rnd}")
    if args.stop_at_env_steps is not None and args.stop_at_env_steps % rnd:
        p.error(f"--stop-at-env-steps must be a multiple of num_envs * env_horizon = {rnd}")


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    check_args(p, args)
    if args.partner_mix is None:           # defaults are not recorded (see TRAINER_VERSION)
        del args.partner_mix
    if args.model == "wm":                 # the default model is not recorded
        del args.model
    if args.ac_input == "full":
        del args.ac_input
    if not args.deterministic:             # default mode is not recorded
        del args.deterministic
    det_mode = "strict" if getattr(args, "deterministic", False) else "default"
    model, ac_input = getattr(args, "model", "wm"), getattr(args, "ac_input", "full")
    out = args.out_dir
    resume_path = os.path.join(out, "resume.pt")
    if args.resume and os.path.exists(os.path.join(out, "run_complete.json")):
        print(f"[dv3] {out}: run already complete (run_complete.json); nothing to do")
        return
    if args.resume and not os.path.exists(resume_path):
        raise SystemExit(f"[dv3] --resume: {resume_path} not found")

    def _has_rows(name):
        path = os.path.join(out, name)
        return os.path.exists(path) and sum(1 for _ in open(path)) > 1
    if not args.resume and (os.path.exists(resume_path) or os.path.exists(os.path.join(out, "run_complete.json"))
                            or glob.glob(os.path.join(out, "dreamer_*step*.pt"))
                            or glob.glob(os.path.join(out, "resume_replay_step*.npz"))
                            or _has_rows("eval_log.csv") or _has_rows("train_metrics.csv")):
        raise SystemExit(f"[dv3] FATAL: {out} already holds (part of) a run; use --resume or a new --out-dir "
                         f"(existing outputs are never overwritten)")

    # ---- partner firewall first (before any env or model is built)
    from partners.loading import (SELECTED_BC_TRAIN_BY_LAYOUT, check_partner_allowed, check_selected_bc_train,
                               make_partner)
    check_partner_allowed(args.partner_type, args.partner_model, purpose="train")
    if not check_selected_bc_train(args.partner_model, args.layout):
        if not args.allow_unselected_partner:
            raise SystemExit(f"[dv3] FATAL: {args.partner_model} is not the pinned BC_train for {args.layout} "
                             f"({SELECTED_BC_TRAIN_BY_LAYOUT.get(args.layout, {}).get('file')}). Pass "
                             f"--allow-unselected-partner to override.")
        print("[dv3] WARNING: training partner is NOT the pinned BC_train.")
    seat = args.train_ego_seat if args.train_ego_seat in ("random", "carroll") else int(args.train_ego_seat)

    determinism = apply_determinism(det_mode == "strict")   # before CUDA is initialised (fresh and resumed alike)
    precision = apply_strict_float32()      # before seeding and before any module is built (fresh and resumed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)                  # unused by the training path; seeded and saved for completeness
    os.makedirs(out, exist_ok=True)
    runtime_env = runtime_environment(device)
    print(f"[dv3] device={device}  out_dir={out}  arch {ARCH_FAMILY} {ARCH_VERSION}  preset {args.preset}")
    print(f"[dv3] precision: strict float32, TF32 disabled: {precision}")
    print(f"[dv3] determinism: {determinism}")
    print(f"[dv3] runtime environment: {runtime_env}")

    from overcooked.environment import VectorizedOvercooked
    probe = VectorizedOvercooked(args.layout, num_envs=1, horizon=args.env_horizon, old_dynamics=True,
                                 obs_encoding=args.obs_encoding, compute_potential=False)
    obs_shape, n_actions = (probe.channels, probe.height, probe.width), int(probe.num_actions)
    del probe
    if n_actions != PARTNER_ACTIONS:
        raise SystemExit(f"[dv3] the action space has {n_actions} actions; the model is built for {PARTNER_ACTIONS}")
    ObsSpec(*obs_shape)                                  # refuses anything but the 26-channel encoding
    m = build_modules(args.preset, obs_shape, device, model=model, ac_input=ac_input)
    counts = {"world_model": sum(p.numel() for p in m.wm.parameters()),
              "partner_head": 0 if m.wm.partner_head is None else sum(p.numel() for p in m.wm.partner_head.parameters()),
              "actor": sum(p.numel() for p in m.actor.parameters()),
              "critic": sum(p.numel() for p in m.critic.parameters())}
    counts["total_optimised"] = sum(p.numel() for p in m.params)
    print(f"[dv3] parameters: {counts}")

    partner = make_partner(args.partner_type, args.partner_model, layout=args.layout, num_envs=args.num_envs,
                           seed=args.seed, device=device, purpose="train", bc_argmax=False)
    if getattr(args, "partner_mix", None) is not None:
        from partners.mixture import MixedBCPartner
        partner = MixedBCPartner(partner, args.partner_mix, seed=args.seed)
    partner_info = partner.describe()
    policy = PolicyV3(m.wm, m.actor, args.num_envs, device)
    collector = CollectorV3(args.layout, partner, policy, args.num_envs, args.env_horizon, initial_ep_id=0,
                            ego_seat_mode=seat, seat_seed=args.seed, reward_shaping=args.reward_shaping,
                            obs_encoding=args.obs_encoding)
    replay_seed = int(np.random.SeedSequence([args.seed, REPLAY_STREAM]).generate_state(1)[0])
    replay = make_replay_for(collector, capacity=args.replay_capacity, batch_length=args.batch_length,
                             replay_context=REPLAY_CONTEXT, deter=m.wm.rssm.deter, stoch=m.wm.rssm.stoch,
                             online=True, seed=replay_seed)
    ratio = ReplayRatioScheduler(args.train_ratio, args.batch_size, args.batch_length)
    bt = args.batch_size * args.batch_length
    training_reward = {"reward": "sparse + c * shaped (incoming reward of each stored step)",
                       "reward_shaping": args.reward_shaping, "shaping_schedule": args.shaping_schedule,
                       "shaping_horizon": args.shaping_horizon, "shaping_window": args.shaping_window}
    partner_json = os.path.join(out, "partner.json")
    if not args.resume or not os.path.exists(partner_json):      # a resumed run's records are not rewritten
        with open(partner_json, "w") as f:
            json.dump({"partner": partner_info, "train_ego_seat": seat,
                       "monitor_eval": "same model, fresh agents per eval, ego seat random per episode",
                       "training_reward": training_reward, "obs_encoding": args.obs_encoding,
                       "layout": args.layout, "arch_family": ARCH_FAMILY}, f, indent=1)
    cfg = run_config(args, obs_shape, n_actions)
    prov = provenance()
    print(f"[dv3] replay ratio {args.train_ratio} with batch {bt} time steps: {ratio.updates_per_step} updates per "
          f"stored step (DV3 driver step; 401 per 400-step episode), exact fractional accumulator (DV3 Ratio); "
          f"training starts when the replay holds {bt} items")
    print(f"[dv3] code commit {prov.get('git_commit')} (files differing: {prov.get('code_files_differ_from_commit')}); "
          f"code digest {prov['code_digest'][:16]}")

    config_path = os.path.join(out, "config.json")
    if not args.resume or not os.path.exists(config_path):
        with open(config_path, "w") as f:
            json.dump({"args": vars(args), "arch_family": ARCH_FAMILY, "arch_version": ARCH_VERSION,
                       "trainer_version": TRAINER_VERSION, "config": cfg, "parameter_counts": counts,
                       "obs_shape": list(obs_shape), "n_actions": n_actions,
                       "schedule": {"definition": "replay ratio = replayed time steps per stored step (DV3 driver "
                                                  "step; 401 per 400-step episode)",
                                    "train_ratio": args.train_ratio, "batch_steps": bt,
                                    "updates_per_stored_step": str(ratio.updates_per_step),
                                    "start": f"first collection cycle with len(replay) >= {bt} items (DV3)",
                                    "lr": "DV3 _make_opt: linear 0 -> 4e-5 over 1000 updates, then constant"},
                       "imagination": {"starts_per_update": bt, "horizon": IMAG_HORIZON},
                       "evaluation_latents": "sampled", "collection_latents": "sampled",
                       "training_reward": training_reward, "partner": partner_info, "train_ego_seat": seat,
                       "device": str(device), "torch": torch.__version__, "precision_applied": precision,
                       "determinism": determinism, "runtime_environment": runtime_env,
                       "provenance": prov, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1, default=str)

    eval_log = os.path.join(out, "eval_log.csv")
    if not os.path.exists(eval_log):
        with open(eval_log, "w") as f:
            f.write(EVAL_LOG_COLUMNS + "\n")
    episode_log = os.path.join(out, "episode_log.csv")
    if not os.path.exists(episode_log):
        with open(episode_log, "w") as f:
            f.write(",".join(EPISODE_LOG_COLUMNS) + "\n")
    metrics_path = os.path.join(out, "train_metrics.csv")
    mlog: Optional[MetricsLog] = None            # created at the first update (its columns are the metric names)

    env_steps = grad_steps = 0
    last_log = last_eval = last_save = 0
    t0 = time.time()
    pending_row = None
    keys = _resume_keys(args)
    common = {"arch_family": ARCH_FAMILY, "arch_version": ARCH_VERSION, "trainer_version": TRAINER_VERSION,
              "config": cfg, "provenance": prov, "layout": args.layout, "partner": partner_info,
              "train_ego_seat": seat, "obs_shape": list(obs_shape), "n_actions": n_actions,
              "obs_encoding": args.obs_encoding, "determinism": determinism, "runtime_environment": runtime_env}

    def save_resume():
        check_strict_float32()               # the resume point's recorded precision held throughout
        check_determinism(det_mode)          # the run's determinism mode held throughout
        rp_name = f"resume_replay_step{env_steps}.npz"
        size = replay.save(os.path.join(out, rp_name))
        ok = atomic_save({"format": RESUME_FORMAT, **common, "args": keys, "env_steps": env_steps,
                          "grad_steps": grad_steps, "last_log": last_log, "last_eval": last_eval,
                          "last_save": last_save, "wall_time_s": time.time() - t0, "modules": m.state_dict(),
                          "collector": collector.state_dict(), "ratio_scheduler": ratio.state_dict(),
                          "metrics": None if mlog is None else mlog.state_dict(),
                          "metric_keys": None if mlog is None else mlog.metric_keys,
                          "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                                  "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                                  "python": random.getstate()},
                          "replay_file": rp_name, "replay_bytes": size}, resume_path, "resume")
        if not ok:
            raise SystemExit("[dv3] FATAL: resume.pt could not be written (see the warning above)")
        for old in glob.glob(os.path.join(out, "resume_replay_step*.npz")):
            if os.path.basename(old) != rp_name:
                os.remove(old)
        print(f"[dv3] resume checkpoint @ env_steps={env_steps} (replay {size / 2**20:.1f} MiB; update credit carried: "
              f"{ratio.remainder(collector.stored_steps):.3f})")

    def save_checkpoints():
        check_strict_float32()               # the checkpoint's recorded precision held throughout
        check_determinism(det_mode)
        wm_path = os.path.join(out, f"dreamer_wm_step{env_steps}.pt")
        base = {**common, "env_steps": env_steps, "step": env_steps, "grad_steps": grad_steps, "args": vars(args),
                "variant": "dv3", "train_seat_counts": collector.seat_counts.tolist()}
        big = {**base, "modules": m.state_dict(), "ratio_scheduler": ratio.state_dict(), "wm_path": wm_path}
        if not atomic_save(big, os.path.join(out, f"dreamer_step{env_steps}.pt"), "big ckpt"):
            atomic_save(big, os.path.join(out, f"dreamer_step{env_steps}.pt"), "big ckpt (retry)")
        atomic_save({**base, "model": m.wm.state_dict(), "wm_config": cfg["wm"]}, wm_path, "wm ckpt")
        atomic_save({**base, "actor": m.actor.state_dict(), "actions": n_actions, "wm_path": wm_path,
                     **({} if ac_input == "full" else {"ac_input": ac_input})},
                    os.path.join(out, f"dreamer_actor_step{env_steps}.pt"), "actor ckpt")
        print(f"[dv3] saved checkpoint @ env_steps={env_steps}")

    if args.resume:
        r = torch_load(resume_path, "cpu")
        check_dv3_ckpt(r, resume_path)
        if r.get("format") != RESUME_FORMAT:
            raise SystemExit(f"[dv3] FATAL: {resume_path} has format {r.get('format')!r}, not {RESUME_FORMAT!r}")
        rmode = (r.get("determinism") or {}).get("mode", "default")     # no record: default mode
        if rmode != det_mode:
            raise SystemExit(f"[dv3] FATAL: the run was trained in determinism mode {rmode!r}; resuming in "
                             f"{det_mode!r} is refused (a run never changes mode)")
        if det_mode == "strict":
            renv = r.get("runtime_environment") or {}
            stack = {k: (renv.get(k), runtime_env.get(k)) for k in STACK_KEYS if renv.get(k) != runtime_env.get(k)}
            if stack:
                raise SystemExit(f"[dv3] FATAL: strict run recorded on another software / GPU stack {stack}; bitwise "
                                 f"identity holds on one stack only, resume refused")
        diff = {k: (r["args"].get(k), v) for k, v in keys.items() if r["args"].get(k) != v}
        for k in ("ego_oversample_rows", "ac_rows"):          # a run with options not in this code: refused
            if r["args"].get(k):
                diff[k] = (r["args"][k], "removed")
        if diff:
            raise SystemExit(f"[dv3] FATAL: --resume with different settings: {diff}")
        if r["config"] != cfg:
            raise SystemExit("[dv3] FATAL: the resolved configuration differs from the run's; not resumed")
        rp = os.path.join(out, r["replay_file"])
        if not os.path.exists(rp) or os.path.getsize(rp) != r["replay_bytes"]:
            raise SystemExit(f"[dv3] FATAL: {rp} is missing or has the wrong size; not resumed")
        m.load_state_dict(r["modules"])
        collector.load_state_dict(r["collector"])
        ratio.load_state_dict(r["ratio_scheduler"])
        replay.load(rp)
        if r["metric_keys"] is not None:
            mlog = MetricsLog(metrics_path, r["metric_keys"])
            mlog.load_state_dict(r["metrics"], device)
        torch.set_rng_state(r["rng"]["torch"].cpu())
        np.random.set_state(r["rng"]["numpy"])
        if device.type == "cuda" and r["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(r["rng"]["cuda"].cpu(), device)
        if r["rng"].get("python") is not None:                       # absent in resume points of older trainer builds
            random.setstate(r["rng"]["python"])
        env_steps, grad_steps = int(r["env_steps"]), int(r["grad_steps"])
        last_log, last_eval, last_save = r["last_log"], r["last_eval"], r["last_save"]
        t0 = time.time() - r["wall_time_s"]
        for path in (eval_log, metrics_path, episode_log):           # drop rows logged after the resume point
            if not os.path.exists(path):
                continue
            with open(path) as f:
                lines = f.readlines()
            keep = lines[:1] + [ln for ln in lines[1:] if ln.strip() and int(float(ln.split(",")[0])) <= env_steps]
            with open(path, "w") as f:
                f.writelines(keep)
        del r
        print(f"[dv3] resumed from {resume_path} at env_steps={env_steps} grad_steps={grad_steps}")

    check_strict_float32()                   # still strict after loading (resume) and before the first update
    print(f"[dv3] starting online training: target={args.total_env_steps} env steps")
    while env_steps < args.total_env_steps:
        info = collector.step(replay)
        env_steps += args.num_envs
        coef = shaping_coefficient(args.shaping_schedule, env_steps, args.shaping_horizon, args.shaping_window)
        if info["episodes"]:
            with open(episode_log, "a") as f:
                for e in info["episodes"]:
                    f.write(",".join(str(env_steps if k == "env_steps" else e[k]) for k in EPISODE_LOG_COLUMNS) + "\n")
        if ratio.started or len(replay) >= bt:
            if not ratio.started:
                print(f"[dv3] replay ready at env_steps={env_steps} (stored {collector.stored_steps}, items "
                      f"{len(replay)}): first update")
            n_due = ratio(collector.stored_steps)
        else:
            n_due = 0
        for _ in range(n_due):
            batch = replay.sample(args.batch_size)
            res = combined_step(m, batch_to_device(batch, coef, device), lr_at(grad_steps))
            write_back(replay, batch, res)
            if mlog is None:
                mlog = MetricsLog(metrics_path, sorted(res["metrics"]))
            mlog.dev.add(res)
            grad_steps += 1

        if env_steps - last_log >= args.log_every:
            el = time.time() - t0
            tr0, tr1 = (int(x) for x in collector.seat_counts)
            prog = dict(env_steps=env_steps, stored_steps=collector.stored_steps, grad_steps=grad_steps,
                        wall_time_s=el, env_steps_per_s=env_steps / max(el, 1e-6), replay_items=len(replay),
                        lr=lr_at(max(grad_steps - 1, 0)) if grad_steps else 0.0, train_eps_p0=tr0, train_eps_p1=tr1,
                        shaping_factor=coef, replay_ratio=grad_steps * bt / max(collector.stored_steps, 1))
            if mlog is not None:
                pending_row = mlog.row(**prog)
                g = lambda k: pending_row.get(k) if pending_row.get(k) is not None else float("nan")
                print(f"[dv3] env={env_steps:>7} grad={grad_steps:>6} n_upd={pending_row['n_updates']:>3} "
                      f"rr={prog['replay_ratio']:.1f} items={len(replay):>7} loss={g('loss/total'):.3f} "
                      f"rec={g('wm/rec'):.3f} rew={g('wm/rew'):.4f} dyn={g('wm/dyn'):.3f} rep={g('wm/rep'):.3f} "
                      f"partner={g('wm/partner'):.3f} acc={g('wm/partner_acc'):.3f} ent={g('imag/ent/ego'):.3f} "
                      f"ret={g('imag/ret'):.3f} finite={g('finite/loss'):.0f}/{g('finite/grads'):.0f} "
                      f"({prog['env_steps_per_s']:.0f} env/s)")
            else:
                print(f"[dv3] env={env_steps:>7} grad=0 (replay {len(replay)} items, training starts at {bt})")
            last_log = env_steps

        if env_steps - last_eval >= args.eval_every:
            m.actor.eval(); m.wm.eval()
            with _silence():
                ev = monitor_eval(m.wm, m.actor, partner, args.layout, args.eval_episodes, args.eval_envs,
                                  args.env_horizon, device, args.seed + env_steps)
            m.actor.train(); m.wm.train()
            st, shaped_mean = ev["by_signal"]["sparse"], ev["by_signal"]["shaped"]["mean"]
            b0, b1 = ev["by_seat"]["0"], ev["by_seat"]["1"]
            tr0, tr1 = (int(x) for x in collector.seat_counts)
            print(f"[eval] env_steps={env_steps:<7d} sparse_mean={st['mean']:.2f} std={st['std']:.2f} "
                  f"P0 {b0['mean']:.2f} (n={b0['n']}) P1 {b1['mean']:.2f} (n={b1['n']}) n_eps={ev['n_episodes']}")
            with open(eval_log, "a") as f:
                f.write(f"{env_steps},{st['mean']},{st['std']},{st['max']},{st['min']},{shaped_mean},"
                        f"{ev['n_episodes']},{b0['mean']},{b0['n']},{b1['mean']},{b1['n']},{tr0},{tr1}\n")
            if mlog is not None:
                mlog.set_eval(env_steps, st, ev["by_seat"], shaped_mean)
            last_eval = env_steps
        if pending_row is not None:
            mlog.write(pending_row)
            pending_row = None
        if env_steps - last_save >= args.save_every:
            save_checkpoints()
            last_save = env_steps
        if args.resume_every and env_steps % args.resume_every == 0 and env_steps < args.total_env_steps:
            save_resume()
        if args.stop_at_env_steps is not None and args.stop_at_env_steps <= env_steps < args.total_env_steps:
            if not (args.resume_every and env_steps % args.resume_every == 0):
                save_resume()
            print(f"[dv3] stopped at env_steps={env_steps}; continue with --resume")
            return

    if mlog is not None and mlog.dev.n:
        el = time.time() - t0
        tr0, tr1 = (int(x) for x in collector.seat_counts)
        mlog.write(mlog.row(env_steps=env_steps, stored_steps=collector.stored_steps, grad_steps=grad_steps,
                            wall_time_s=el, env_steps_per_s=env_steps / max(el, 1e-6), replay_items=len(replay),
                            lr=lr_at(max(grad_steps - 1, 0)), train_eps_p0=tr0, train_eps_p1=tr1,
                            shaping_factor=shaping_coefficient(args.shaping_schedule, env_steps, args.shaping_horizon,
                                                               args.shaping_window),
                            replay_ratio=grad_steps * bt / max(collector.stored_steps, 1)))
    if last_save != env_steps:
        save_checkpoints()
    with open(os.path.join(out, "run_complete.json"), "w") as f:
        json.dump({"env_steps": env_steps, "stored_steps": collector.stored_steps, "grad_steps": grad_steps,
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "wall_time_s": time.time() - t0,
                   "replay_ratio_per_stored_step": grad_steps * bt / max(collector.stored_steps, 1),
                   "first_update_stored_steps": ratio.start_step,
                   "updates_per_stored_step": str(ratio.updates_per_step),
                   "train_seat_counts": collector.seat_counts.tolist(), "arch_family": ARCH_FAMILY,
                   "arch_version": ARCH_VERSION}, f)
    print(f"[dv3] DONE. env_steps={env_steps} grad_steps={grad_steps}")


if __name__ == "__main__":
    main()
