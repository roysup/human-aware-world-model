"""Partner (human-model) interface for data collection and evaluation (world-model trainers, PPO_BC, final evaluation).

Partner type
------------
carroll_bc  The Carroll et al. (2019)-style human models from `human_proxy/`
            (numpy MLP, `.npz`). The partner acts on the real OvercookedState
            through the 64-d corrected Carroll featurizer and the 2019 unstuck
            rule (`human_proxy.bc.CarrollBCAgent`). Used for the main experiment.
torch_bc    refused: a CNN BC partner type that is not part of this release; the name
            is kept so that check_partner_allowed refuses it explicitly.

The ego agent sees only its own seat's encoding (--obs-encoding: the modern 26 channels in the Carroll protocol;
Carroll's 20 channels stay available). The partner acts on the real state.

Per-step interface
------------------
    partner.reset(mask=None)                       episode boundary (mask: (N,) bool)
    partner.act(obs_np, states, partner_seat)  ->  (N,) int64 action indices
        obs_np        (N, 2, C, H, W) lossless encodings of both seats (unused by carroll_bc)
        states        list of N OvercookedState (carroll_bc)
        partner_seat  (N,) int, the seat the partner occupies in each env

carroll_bc keeps ONE independent CarrollBCAgent per (env, seat). Each agent has
its own unstuck history and its own RNG stream, SeedSequence([seed, 1],
spawn_key=(env, seat)), so one env's history or random draws never affect
another env's. All agents of the envs in `mask` are reset at each episode
boundary. This is used for training (PPO_BC, WM and HAWM) and for evaluation.

Intentional correction to Carroll et al. (2019): in Carroll's PPO training code one
BC agent served all parallel environments; its unstuck history was shared across
them and never reset at episode boundaries (behavioural_cloning.py:262-269 with
baselines/ppo2/runner.py:39-45), which almost disables the unstuck rule. We keep
Carroll's unstuck rule (stuck_time 3) with per-environment histories reset every
episode, as in Carroll's own evaluation.
The featurizer (with its motion planner) is built once per (layout, feature
mode) per process and shared.

H_proxy firewall
----------------
Every partner is constructed for a declared `purpose`:
    "train"       data collection inside the trainers (rssm.dv3.train, ppo_bc.train)
    "monitor"     monitoring evaluation during training, rssm.eval CLI, visualisation
    "final_eval"  rssm.final_eval only
For "train" and "monitor" a carroll_bc model must have meta dataset == "bc_train"
(whitelist). Files whose name contains "h_proxy" are rejected before they are
opened. Only rssm.final_eval passes purpose="final_eval", and only that module
knows the H_proxy file name and hash. Tests (rssm/tests/test_partners.py) check that
no other rssm module contains an H_proxy literal, file name or hash, or the
final-eval purpose, and that the training import graph excludes final_eval.

The selected BC_train file of each layout is pinned by SHA-256 below. Training refuses
any other carroll_bc model unless --allow-unselected-partner is given.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

PARTNER_TYPES = ("carroll_bc", "torch_bc")      # torch_bc: not in this release, refused by check_partner_allowed
PURPOSES = ("train", "monitor", "final_eval")

# Pinned human models (Carroll's released recipe, selected manually from the trained candidates). The record of
# each choice -- files, SHA-256, the 100-game self-play and the 40-game pair evaluation -- is
# bc_models/carroll_recipe_<layout>/manual_selection.json. A layout is usable for training only once listed here.
# Forced Coordination has no pinned human models. Counter Circuit's pins are not listed here; they are registered
# at run time by the release's train / evaluate wrappers.
PINNED_MODEL_SET = {"cramped_room": "carroll_recipe_cramped_room",
                    "asymmetric_advantages": "carroll_recipe_asymmetric_advantages",
                    "coordination_ring": "carroll_recipe_coordination_ring"}
DEFERRED_LAYOUTS = ("forced_coordination", "counter_circuit_o_1order")


def model_dir(layout: str = "cramped_room") -> str:
    """Directory of the layout's pinned human models."""
    if layout not in PINNED_MODEL_SET:
        why = "deferred (no approved human models)" if layout in DEFERRED_LAYOUTS else "unknown"
        raise ValueError(f"no pinned human models for layout {layout!r}: {why}; pinned: {list(PINNED_MODEL_SET)}")
    return os.path.join(_REPO_ROOT, "bc_models", PINNED_MODEL_SET[layout])


SELECTED_BC_TRAIN_BY_LAYOUT = {
    "cramped_room": {"file": "bc_train_seed5415.npz",
                     "sha256": "38187a92cab8373a9c7c219597b6aa3b2008c5406659a00e6c5746d48a7c2cc6"},
    "asymmetric_advantages": {"file": "bc_train_seed1965.npz",
                              "sha256": "444d2366936cfb802a7d07feb306b7c457513243d6138ee21e65c52491126419"},
    "coordination_ring": {"file": "bc_train_seed5415.npz",
                          "sha256": "94266723af91590b0490eb34e3ec204de04fb408a0053991148614b79182d5ab"},
}
# Superseded BC_train pins (models of an earlier cross-validation recipe, not included in this release). Kept for
# reference only; nothing loads them as partners.
SUPERSEDED_BC_TRAIN_PINS = {
    "cramped_room": {"file": "bc_train_seed2652.npz",
                     "sha256": "6bf63eba668c897588fba276ab1b014781cf81029a282a2fb53db93f1d7dd0ba"},
    "asymmetric_advantages": {"file": "bc_train_seed1965.npz",
                              "sha256": "1eb7086cef4d17aa22cb142148ee10ef267627fdb4c56cc566240d41fa0d358b"},
    "coordination_ring": {"file": "bc_train_seed1965.npz",
                          "sha256": "032c638e7657c920e7c05f494fb373477a68b0e3172dae2a52ff991214d26640"},
    "forced_coordination": {"file": "bc_train_seed2652.npz",
                            "sha256": "3a1de658e368cdc315d2a42ddc355f4b09eedb90613eb93004c2f02b43fafec2"},
    "counter_circuit_o_1order": {"file": "bc_train_seed6647.npz",
                                 "sha256": "d6ed6a3833f3a4102fb51e55e128fd3c3d5989049444c4c76a441b25b188be46"},
}
MODEL_DIR = model_dir("cramped_room")                        # back-compat: cramped_room
SELECTED_BC_TRAIN = SELECTED_BC_TRAIN_BY_LAYOUT["cramped_room"]
# Models trained before the layout was recorded in their metadata are cramped_room models.
MODEL_LAYOUT_DEFAULT = "cramped_room"

_PARTNER_STREAM = 1   # SeedSequence tag for partner RNG streams
SEAT_STREAM = 2       # SeedSequence tag for the training ego-seat stream (used by the collector)


class HProxyFirewallError(RuntimeError):
    """Raised when H_proxy (or any non-BC_train human model) is requested outside final evaluation."""


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def selected_bc_train(layout: str = "cramped_room") -> Dict:
    if layout not in SELECTED_BC_TRAIN_BY_LAYOUT:
        raise ValueError(f"no frozen BC_train for layout {layout!r} (have {list(SELECTED_BC_TRAIN_BY_LAYOUT)})")
    return SELECTED_BC_TRAIN_BY_LAYOUT[layout]


def selected_bc_train_path(layout: str = "cramped_room") -> str:
    return os.path.join(model_dir(layout), selected_bc_train(layout)["file"])


def read_npz_meta(path: str) -> Dict:
    """Read only the `meta` entry of a human-model .npz (weights are not touched)."""
    with np.load(path, allow_pickle=False) as d:
        return json.loads(str(d["meta"]))


def check_partner_allowed(partner_type: str, path: str, purpose: str) -> Dict:
    """Firewall. Returns the model meta (carroll_bc); raises if not allowed (torch_bc: always refused)."""
    if partner_type not in PARTNER_TYPES:
        raise ValueError(f"partner_type must be one of {PARTNER_TYPES}, got {partner_type!r}")
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}, got {purpose!r}")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    base = os.path.basename(path).lower()
    if purpose != "final_eval" and "h_proxy" in base:          # any type, before the file is opened
        raise HProxyFirewallError(
            f"refusing {path!r} for purpose={purpose!r}: H_proxy may only be loaded by rssm.final_eval.")
    if partner_type == "torch_bc":
        raise ValueError("torch_bc (the retired Stage-1 CNN BC, bc_train.py) was removed on 12 Nov 2026; "
                         "use --partner-type carroll_bc (its code is in Git history at 22cd833)")
    if not base.endswith(".npz"):
        raise ValueError(f"{path!r}: carroll_bc expects a .npz human model")
    meta = read_npz_meta(path)
    ds = meta.get("dataset")
    if purpose in ("train", "monitor") and ds != "bc_train":
        raise HProxyFirewallError(
            f"refusing {path!r} (meta dataset={ds!r}) for purpose={purpose!r}: training and monitoring "
            f"may only use a BC_train model. H_proxy is reachable only through rssm.final_eval.")
    if purpose == "final_eval" and ds not in ("bc_train", "h_proxy"):
        raise ValueError(f"{path!r}: unknown dataset {ds!r}")
    return meta


def check_selected_bc_train(path: str, layout: str = "cramped_room") -> bool:
    """True iff `path` is byte-identical to the pinned BC_train model of `layout`."""
    return layout in SELECTED_BC_TRAIN_BY_LAYOUT and sha256_file(path) == selected_bc_train(layout)["sha256"]


# ----------------------------------------------------------------------------
# Featurizer cache (one per layout and feature mode per process)
# ----------------------------------------------------------------------------
_FEATURIZERS: Dict = {}


def get_featurizer(layout: str, mode: str):
    from human_proxy.features import CarrollFeaturizer, make_mdp
    key = (layout, mode)
    if key not in _FEATURIZERS:
        _FEATURIZERS[key] = CarrollFeaturizer(make_mdp(layout), mode)
    return _FEATURIZERS[key]


# ----------------------------------------------------------------------------
# Partners
# ----------------------------------------------------------------------------
class CarrollBCPartner:
    """Carroll-style BC partner, state-based, one CarrollBCAgent per (env, seat)."""

    kind = "carroll_bc"

    def __init__(self, model_path: str, layout: str, num_envs: int, seed: int, purpose: str,
                 stuck_time: int = 3, _loaded=None):
        from human_proxy.bc import MLP
        from human_proxy.features import FEATURE_DIM
        meta = check_partner_allowed("carroll_bc", model_path, purpose)
        if _loaded is None:
            model, meta_loaded = MLP.load(model_path)
            sha = sha256_file(model_path)
        else:
            model, meta_loaded, sha = _loaded
        assert meta_loaded == meta
        mode = meta["feature_mode"]
        if model.in_dim != FEATURE_DIM[mode]:
            raise ValueError(f"{model_path}: input dim {model.in_dim} != feature dim {FEATURE_DIM[mode]} ({mode})")
        model_layout = meta.get("layout", MODEL_LAYOUT_DEFAULT)
        if model_layout != layout:
            raise ValueError(f"{model_path} was trained on {model_layout!r}, env layout is {layout!r}")
        self.model, self.meta, self.sha256 = model, meta, sha
        self.path = os.path.abspath(model_path)
        self.dataset = meta["dataset"]
        self.purpose = purpose
        self.layout = layout
        self.num_envs = int(num_envs)
        self.seed = int(seed)
        self.stuck_time = stuck_time
        self.featurizer = get_featurizer(layout, mode)
        self._build_agents()

    def _build_agents(self):
        from human_proxy.bc import CarrollBCAgent
        self.agents: List[List] = []
        for i in range(self.num_envs):
            row = []
            for s in (0, 1):
                ss = np.random.SeedSequence([self.seed, _PARTNER_STREAM], spawn_key=(i, s))
                row.append(CarrollBCAgent(self.model, stuck_time=self.stuck_time,
                                          rng=np.random.default_rng(ss), stochastic=True))
            self.agents.append(row)

    def spawn(self, num_envs: int, seed: int, purpose: str) -> "CarrollBCPartner":
        """Fresh partner (new agents, new RNG streams) sharing this model and featurizer."""
        return CarrollBCPartner(self.path, self.layout, num_envs, seed, purpose, self.stuck_time,
                                _loaded=(self.model, self.meta, self.sha256))

    def check_env(self, env) -> None:
        """The featurizer's MDP must be the env's MDP (same terrain)."""
        if self.featurizer.mdp.terrain_mtx != env.mdp.terrain_mtx:
            raise ValueError("featurizer layout does not match the environment layout")

    def reset(self, mask: Optional[np.ndarray] = None) -> None:
        idx = range(self.num_envs) if mask is None else np.flatnonzero(mask)
        for i in idx:
            for ag in self.agents[i]:
                ag.reset()

    def act(self, obs_np, states: Sequence, partner_seat: np.ndarray,
            active: Optional[np.ndarray] = None) -> np.ndarray:
        """active: optional (N,) bool; envs where it is False are skipped (action -1, agent
        untouched), e.g. PPO_BC environments that run in self-play this episode."""
        assert len(states) == self.num_envs == len(partner_seat)
        out = np.full(self.num_envs, -1, dtype=np.int64)
        for i, st in enumerate(states):
            if active is not None and not active[i]:
                continue
            s = int(partner_seat[i])
            feats = self.featurizer(st)
            out[i] = self.agents[i][s].act(feats[s], st.players[s].pos_and_or)
        return out

    memory = "per_env"          # independent per-(env, seat) histories, reset every episode

    def describe(self) -> Dict:
        return {"type": self.kind, "path": self.path, "sha256": self.sha256, "dataset": self.dataset,
                "model_seed": self.meta.get("seed"), "epochs": self.meta.get("epochs"),
                "feature_mode": self.meta.get("feature_mode"), "stuck_time": self.stuck_time,
                "is_selected_bc_train": self.sha256 == SELECTED_BC_TRAIN_BY_LAYOUT.get(self.layout, {}).get("sha256"),
                "layout": self.layout,
                "memory": self.memory}

    # Resumable state: every agent's history, RNG stream and counters.
    def state_dict(self) -> Dict:
        return {"memory": self.memory, "sha256": self.sha256,
                "agents": [[a.state_dict() for a in row] for row in self.agents]}

    def load_state_dict(self, d: Dict) -> None:
        if d["memory"] != self.memory or len(d["agents"]) != len(self.agents) or d["sha256"] != self.sha256:
            raise ValueError("partner state does not match this partner (model, memory or number of envs)")
        for row, rd in zip(self.agents, d["agents"]):
            for a, ad in zip(row, rd):
                a.load_state_dict(ad)


def make_partner(partner_type: str, path: str, *, layout: str, num_envs: int, seed: int,
                 device: torch.device, purpose: str, bc_argmax: bool = False):
    if partner_type == "carroll_bc":
        if bc_argmax:
            raise ValueError("carroll_bc partners are always stochastic (Carroll et al. 2019)")
        return CarrollBCPartner(path, layout, num_envs, seed, purpose)
    check_partner_allowed(partner_type, path, purpose)       # refuses torch_bc and unknown types
    raise ValueError(partner_type)


def as_partner(obj, device: torch.device, bc_stochastic: bool = True):
    """Accept a partner object. A bare torch BC module (torch_bc, not in this release) is refused."""
    if isinstance(obj, CarrollBCPartner):
        return obj
    raise TypeError(f"not a partner: {type(obj)} (only rssm.partners.CarrollBCPartner; torch_bc was removed)")
