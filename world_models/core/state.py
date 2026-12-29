"""Policy-time state, checkpoint loading and evaluation adapter of the DreamerV3-aligned model.

Reference: dreamerv3/agent.py:115-135 (Agent.policy) at e3f0224. At every environment step DV3 runs
    carry, entry, feat = dyn.observe(carry, tokens, prevact, reset=obs['is_first'], single=True)
    act = sample(pol(feat2tensor(feat)))
and keeps (carry, act) for the next step. The latent is sampled (OneHot with unimix, rssm.py:87) and the action is
sampled in every mode (there is no argmax policy in DV3). On is_first the carry and the previous action are masked to
zero inside observe (rssm.py:75-80), which equals the initial state.

  RSSMStateV3    per-environment carry {deter, stoch}, the previous joint action {ego, partner} (class indices) and a
                 pending-reset flag per environment (True at construction and after reset_done). posterior_step encodes
                 the raw observation (WorldModel.encode) and calls RSSMv3.observe_step -- the training code's step --
                 for all or a subset of the environments. latent_mode=True (an evaluation option of the eval interface,
                 off by default and never used in training) takes the posterior's most likely class instead of a sample.
  PolicyV3       the collector's policy interface (world_models/core/collector.py): act(obs, is_first, env_idx) returns the
                 sampled ego action and the replay entry {deter, stoch class indices} of the posterior after obs;
                 record_actions stores the executed joint action as the next step's prevact.
  RSSMACActorV3  the evaluate() adapter (world_models/core/evaluation.py interface act / post_step / reset_done); ai_argmax=True (an
                 evaluation option of the world_models/core/evaluation.py interface, off by default) takes the actor's most likely action.
  load_wm_v3 / load_actor_v3   loaders for world_models/core/evaluation.py's dispatch by arch_family; both refuse checkpoints of any other
                 architecture family or version (T-CK-3).

All sampling uses the global torch random generator, whose state the trainer saves in resume.pt.

Numerics (world_models/core/precision.py): strict float32 on the GPU, TF32 disabled.
load_wm_v3, load_actor_v3 and RSSMACActorV3 apply it (apply_strict_float32), so every dv3 evaluation -- world_models.core.evaluation's
dispatch by arch_family, evaluation scripts on dv3 checkpoints, the trainer's monitoring evaluation -- runs
under it. Non-dv3 code paths never import this module and keep PyTorch's settings unchanged.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .precision import apply_strict_float32
from .rssm import ARCH_FAMILY, ARCH_VERSION, _mask

OBS_ENCODING = "modern26"          # the only encoding ObsSpec covers (26 channels)


def torch_load(path: str, map_location=None):
    """torch.load of a full (pickled) checkpoint: weights_only=False on torch >= 1.13 (where the argument exists; the
    default changed to True in torch 2.6), plain torch.load before that."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError as e:
        if "weights_only" not in str(e):
            raise
        return torch.load(path, map_location=map_location)


def check_dv3_ckpt(ckpt: Dict, path: str = "") -> None:
    """Refuse a checkpoint that is not of this architecture family and version (T-CK-3)."""
    fam, ver = ckpt.get("arch_family"), ckpt.get("arch_version")
    if fam != ARCH_FAMILY or ver != ARCH_VERSION:
        raise SystemExit(f"[dv3] {path or 'checkpoint'} has architecture family {fam!r} version {ver!r}; this code is "
                         f"{ARCH_FAMILY!r} {ARCH_VERSION!r}. Checkpoints of the old world model (rssm.model) are loaded "
                         f"by the old code path only.")


class RSSMStateV3:
    """Per-environment posterior state at policy time (module docstring)."""

    def __init__(self, wm, num_envs: int, device, latent_mode: bool = False):
        self.wm = wm
        self.rssm = wm.rssm
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.latent_mode = bool(latent_mode)
        self.carry = self.rssm.initial(self.num_envs, self.device)
        z = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prevact = {"ego": z.clone(), "partner": z.clone()}
        self.is_first = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def _index(self, env_idx):
        if env_idx is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(np.asarray(env_idx), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def posterior_step(self, obs: torch.Tensor, env_idx=None, is_first=None) -> Dict[str, torch.Tensor]:
        """One observe step for the listed environments (all if env_idx is None). obs (n, C, H, W) raw values;
        is_first (n,) overrides the pending-reset flags. Returns feat {deter, stoch (one-hot), logit} of those envs."""
        idx = self._index(env_idx)
        reset = self.is_first[idx] if is_first is None else torch.as_tensor(
            np.asarray(is_first), dtype=torch.bool, device=self.device)
        carry = {k: v[idx] for k, v in self.carry.items()}
        act = {k: v[idx] for k, v in self.prevact.items()}
        tokens = self.wm.encode(obs.to(self.device).float())
        if not self.latent_mode:
            new, _, feat = self.rssm.observe_step(carry, tokens, act, reset)
        else:                                    # observe_step with the posterior's mode instead of a sample
            r = self.rssm
            keep = ~reset
            deter, stoch = _mask(carry["deter"], keep), _mask(carry["stoch"], keep)
            a = {k: torch.where(keep, v.long(), torch.zeros_like(v.long())) for k, v in act.items()}
            deter = r.core(deter, stoch, _mask(r.embed_action(a), keep))
            logit = r.posterior(deter, tokens)
            stoch = F.one_hot(logit.argmax(-1), r.classes).float()
            new, feat = {"deter": deter, "stoch": stoch}, {"deter": deter, "stoch": stoch, "logit": logit}
        for k in self.carry:
            self.carry[k][idx] = new[k]
        self.is_first[idx] = False
        return feat

    def record_actions(self, own_action: torch.Tensor, other_action: torch.Tensor, env_idx=None) -> None:
        """The joint action executed at this step, seen from this agent's seat: own -> "ego", other -> "partner"."""
        idx = self._index(env_idx)
        self.prevact["ego"][idx] = torch.as_tensor(own_action, device=self.device).long()
        self.prevact["partner"][idx] = torch.as_tensor(other_action, device=self.device).long()

    def reset_done(self, done_mask) -> None:
        """Mark finished environments: their next posterior_step starts from the initial state (DV3 is_first)."""
        m = np.asarray(done_mask, dtype=bool)
        if m.any():
            self.is_first[torch.from_numpy(m).to(self.device)] = True


class PolicyV3:
    """CollectorV3's policy interface on the learner's world model and actor (sampled latents and actions)."""

    def __init__(self, wm, actor, num_envs: int, device):
        self.wm, self.actor = wm, actor
        self.state = RSSMStateV3(wm, num_envs, device, latent_mode=False)
        self.device = torch.device(device)

    @torch.no_grad()
    def act(self, obs: np.ndarray, is_first: np.ndarray, env_idx: np.ndarray):
        feat = self.state.posterior_step(torch.from_numpy(np.ascontiguousarray(obs)), env_idx, is_first)
        a = self.actor(self.wm.rssm.feat2tensor(feat))["ego"].sample()
        entry = {"deter": feat["deter"].cpu().numpy(), "stoch": feat["stoch"].argmax(-1).cpu().numpy()}
        return a.cpu().numpy().astype(np.int64), entry

    def record_actions(self, env_idx, ego_action, partner_action) -> None:
        self.state.record_actions(torch.from_numpy(np.asarray(ego_action, dtype=np.int64)),
                                  torch.from_numpy(np.asarray(partner_action, dtype=np.int64)), env_idx)


class RSSMACActorV3:
    """world_models.core.evaluation.evaluate() adapter: sampled latents and actions by default (as DV3)."""

    def __init__(self, rssm, actor, num_envs: int, device, ai_argmax: bool = False, latent_mode: bool = False):
        apply_strict_float32()                    # TF32 disabled for every dv3 evaluation
        self.rssm = rssm                          # the WorldModel (the eval interface calls it rssm)
        self.actor = actor
        self.state = RSSMStateV3(rssm, num_envs, device, latent_mode=latent_mode)
        self.ai_argmax = bool(ai_argmax)

    @torch.no_grad()
    def act(self, ai_obs: torch.Tensor) -> torch.Tensor:
        feat = self.state.posterior_step(ai_obs)
        pol = self.actor(self.rssm.rssm.feat2tensor(feat))["ego"]
        return pol.pred() if self.ai_argmax else pol.sample()

    def post_step(self, ai_action: torch.Tensor, partner_action: torch.Tensor) -> None:
        self.state.record_actions(ai_action, partner_action)

    def reset_done(self, done_mask) -> None:
        self.state.reset_done(done_mask)


# ================================================================================================== model and loaders
def build_world_model(wm_config: Dict, device=None):
    """WorldModel from a checkpoint's wm_config (the trainer's record of what it built). wm_config["model"]
    (absent: "wm", the joint-action world model with a teammate head, an internal variant): "hawm" builds
    world_models.hawm.HAWMWorldModel (HAWM, factors from wm_config["factors"]); "wmcap" is the "wm" model with the wider
    latent recorded in rssm_kw (an internal capacity control). "hawmjkl" and "hawmfull" (internal ablations) build
    HAWMWorldModel with kl_floor="joint" / tom_input="full"; "hawmmod" / "hawmind" build HAWM-Coupled /
    HAWM-Decoupled; "hawmindsep" builds HAWM-Separated; "hawmmodsep" builds HAWM-Coupled-Separated; "wmdv3" builds
    world_models.wm.EgoWorldModel (WM)."""
    from .losses import WorldModel
    from .observation import ObsSpec
    C, H, W = wm_config["obs_shape"]
    model = wm_config.get("model", "wm")
    if model == "hawm":
        from world_models.hawm import HAWMWorldModel
        f = wm_config["factors"]
        wm = HAWMWorldModel(ObsSpec(C, H, W), dict(wm_config["rssm_kw"]), dict(wm_config["act_space"]),
                            int(wm_config["partner_actions"]), env_stoch=int(f["env_stoch"]),
                            team_stoch=int(f["team_stoch"]))
        wm.model_name = "hawm"
        wm.arch_family, wm.arch_version, wm.obs_encoding = ARCH_FAMILY, ARCH_VERSION, wm_config["obs_encoding"]
        return wm.to(device) if device is not None else wm
    if model in ("hawmjkl", "hawmfull"):        # internal ablations (joint KL floor, full ToM input)
        from world_models.hawm import HAWMWorldModel
        f = wm_config["factors"]
        wm = HAWMWorldModel(ObsSpec(C, H, W), dict(wm_config["rssm_kw"]), dict(wm_config["act_space"]),
                            int(wm_config["partner_actions"]), env_stoch=int(f["env_stoch"]),
                            team_stoch=int(f["team_stoch"]),
                            kl_floor="joint" if model == "hawmjkl" else "factor",
                            tom_input="full" if model == "hawmfull" else "team")
        wm.model_name = model
        wm.arch_family, wm.arch_version, wm.obs_encoding = ARCH_FAMILY, ARCH_VERSION, wm_config["obs_encoding"]
        return wm.to(device) if device is not None else wm
    if model in ("hawmmod", "hawmind"):           # HAWM-Coupled / HAWM-Decoupled (shared code: world_models/split_recurrent.py)
        from world_models import coupled, decoupled
        f = wm_config["factors"]
        wm = (coupled if model == coupled.MODEL_ID else decoupled).build(
            ObsSpec(C, H, W), dict(wm_config["rssm_kw"]), dict(wm_config["act_space"]),
            int(wm_config["partner_actions"]), env_stoch=int(f["env_stoch"]), team_stoch=int(f["team_stoch"]),
            team_blocks=int(wm_config["modules"]["team_blocks"]))
        wm.model_name = model
        wm.arch_family, wm.arch_version, wm.obs_encoding = ARCH_FAMILY, ARCH_VERSION, wm_config["obs_encoding"]
        return wm.to(device) if device is not None else wm
    if model == "hawmmodsep":                     # HAWM-Coupled-Separated (world_models/coupled_separated.py)
        from world_models.coupled_separated import HAWMModSepWorldModel
        f = wm_config["factors"]
        wm = HAWMModSepWorldModel(ObsSpec(C, H, W), dict(wm_config["rssm_kw"]), dict(wm_config["act_space"]),
                                  int(wm_config["partner_actions"]), env_stoch=int(f["env_stoch"]),
                                  team_stoch=int(f["team_stoch"]), team_blocks=int(wm_config["modules"]["team_blocks"]))
        wm.model_name = model
        wm.arch_family, wm.arch_version, wm.obs_encoding = ARCH_FAMILY, ARCH_VERSION, wm_config["obs_encoding"]
        return wm.to(device) if device is not None else wm
    if model == "hawmindsep":                     # HAWM-Separated (world_models/separated.py)
        from world_models.separated import HAWMIndSepWorldModel
        f = wm_config["factors"]
        wm = HAWMIndSepWorldModel(ObsSpec(C, H, W), dict(wm_config["rssm_kw"]), dict(wm_config["act_space"]),
                                  int(wm_config["partner_actions"]), env_stoch=int(f["env_stoch"]),
                                  team_stoch=int(f["team_stoch"]), team_blocks=int(wm_config["modules"]["team_blocks"]))
        wm.model_name = model
        wm.arch_family, wm.arch_version, wm.obs_encoding = ARCH_FAMILY, ARCH_VERSION, wm_config["obs_encoding"]
        return wm.to(device) if device is not None else wm
    if model == "wmdv3":                          # WM (ego-only dynamics, no teammate head)
        from world_models.wm import EgoWorldModel
        wm = EgoWorldModel(ObsSpec(C, H, W), dict(wm_config["rssm_kw"]), dict(wm_config["act_space"]),
                           int(wm_config["partner_actions"]))
        wm.model_name = "wmdv3"
        wm.arch_family, wm.arch_version, wm.obs_encoding = ARCH_FAMILY, ARCH_VERSION, wm_config["obs_encoding"]
        return wm.to(device) if device is not None else wm
    if model not in ("wm", "wmcap"):
        raise SystemExit(f"[dv3] unknown world model {model!r} in wm_config")
    wm = WorldModel(ObsSpec(C, H, W), dict(wm_config["rssm_kw"]), dict(wm_config["act_space"]),
                    int(wm_config["partner_actions"]))
    wm.arch_family, wm.arch_version, wm.obs_encoding = ARCH_FAMILY, ARCH_VERSION, wm_config["obs_encoding"]
    return wm.to(device) if device is not None else wm


def _freeze(m):
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_wm_v3(ac_ckpt: Dict, device, ac_path: Optional[str] = None) -> Tuple[object, Dict]:
    """The world model an actor checkpoint was trained with (its wm_path, or the sibling file of that name)."""
    from world_models.core.evaluation import resolve_wm_path
    apply_strict_float32()                        # TF32 disabled for every dv3 evaluation
    check_dv3_ckpt(ac_ckpt, ac_path or "actor checkpoint")
    wm_path = resolve_wm_path(ac_ckpt, ac_path)
    print(f"[eval] loading dv3 world model: {wm_path}")
    wm_ckpt = torch_load(wm_path, device)
    check_dv3_ckpt(wm_ckpt, wm_path)
    wm = build_world_model(wm_ckpt["wm_config"], device)
    wm.load_state_dict(wm_ckpt["model"])
    return _freeze(wm), wm_ckpt


def make_actor(wm, actions: int, ac_input: str = "full"):
    """The actor on the world model's feature: "full" = feat ([h, z] for the WM models;
    [h, z_env, z_team] for HAWM); "env" (an internal ablation): the actor reads [h, z_env] only
    (world_models.hawm.SliceInput)."""
    from .heads import Actor
    if ac_input == "full":
        return Actor(wm.feat_dim, actions)
    if ac_input == "env":
        from world_models.hawm import SliceInput
        return SliceInput(Actor(wm.env_feat_dim, actions), 0, wm.env_feat_dim)
    raise ValueError(ac_input)


def make_critic(wm, ac_input: str = "full"):
    from .heads import Critic
    if ac_input == "full":
        return Critic(wm.feat_dim)
    if ac_input == "env":
        from world_models.hawm import SliceInput
        return SliceInput(Critic(wm.env_feat_dim), 0, wm.env_feat_dim)
    raise ValueError(ac_input)


def load_actor_v3(ac_path: str, wm, device):
    apply_strict_float32()                        # TF32 disabled for every dv3 evaluation
    print(f"[eval] loading dv3 actor: {ac_path}")
    ac_ckpt = torch_load(ac_path, device)
    check_dv3_ckpt(ac_ckpt, ac_path)
    actor = make_actor(wm, int(ac_ckpt["actions"]), ac_ckpt.get("ac_input", "full")).to(device)
    actor.load_state_dict(ac_ckpt["actor"])
    return _freeze(actor), ac_ckpt


def is_dv3(obj) -> bool:
    """A dv3 checkpoint dict or a dv3 world model."""
    if isinstance(obj, dict):
        return obj.get("arch_family") == ARCH_FAMILY
    return getattr(obj, "arch_family", None) == ARCH_FAMILY
