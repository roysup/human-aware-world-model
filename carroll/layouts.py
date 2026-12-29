"""Carroll et al. (2019) layouts and per-layout PPO_BC settings.

Layout identity. The 2019 code names layouts after its layout files; the human data
(Amazon Turk) and the modern overcooked_ai use other names. The mapping below was
verified by comparing the layout files: grids, start positions, onion-only 3-item
soups, cook time 20 and delivery reward 20 are identical (2019:
overcooked_ai/overcooked_ai_py/data/layouts/<id>.layout; modern: <modern>.layout). The
modern "counter_circuit" is a DIFFERENT, tomato-based layout; Carroll's Counter Circuit
is the modern "counter_circuit_o_1order".

PPO_BC settings: human_aware_rl/experiments/ppo_bc_experiments.sh (the bc_train lines),
with the defaults of human_aware_rl/ppo/ppo.py:31-145 for everything the script does not
set. They agree with the paper's Table 3 (Appendix C) except where noted in
docs/DETAILS.md (the paper gives hidden size 32; the code and the released
models use 64).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class CarrollLayout:
    modern: str                 # overcooked_ai layout id used by this repo
    layout_2019: str            # Carroll's layout file / experiment id
    paper: str                  # name in the paper's figures
    human_data: str             # layout_name in Carroll's human-human data
    min_hh_reward: int          # human-game reward filter (human/process_dataframes.py:191-206)
    ppo_bc: Dict = field(default_factory=dict)


# ppo/ppo.py defaults that the PPO_BC script does not override.
PPO_DEFAULTS = {
    "sim_threads": 30,                 # ppo.py:65   parallel environments
    "TOTAL_BATCH_SIZE": 12000,         # ppo.py:82   env steps per PPO iteration (400 per env)
    "STEPS_PER_UPDATE": 8,             # ppo.py:92   optimization epochs per iteration
    "ENTROPY": 0.1,                    # ppo.py:101
    "GAMMA": 0.99,                     # ppo.py:107
    "LAM": 0.98,                       # ppo.py:110
    "MAX_GRAD_NORM": 0.1,              # ppo.py:113
    "CLIPPING": 0.05,                  # ppo.py:116  (also the value-clipping range, ppo2/model.py)
    "TRAJECTORY_SELF_PLAY": True,      # ppo.py:128
    "NETWORK_TYPE": "conv_and_mlp",
    "NUM_HIDDEN_LAYERS": 3,            # ppo.py:139
    "SIZE_HIDDEN_LAYERS": 64,          # ppo.py:140 (paper Appendix B says 32; code + released models: 64)
    "NUM_FILTERS": 25,                 # ppo.py:141
    "NUM_CONV_LAYERS": 3,              # ppo.py:142
    "SAVE_BEST_THRESH": 50,            # ppo.py:68
    "VIZ_FREQUENCY": 50,               # ppo.py:71   (resets the embedded BC agent's memory; irrelevant here)
    "horizon": 400,                    # ppo.py:163
    "rew_shaping_params": {"PLACEMENT_IN_POT_REW": 3, "DISH_PICKUP_REWARD": 3, "SOUP_PICKUP_REWARD": 5,
                           "DISH_DISP_DISTANCE_REW": 0, "POT_DISTANCE_REW": 0, "SOUP_DISTANCE_REW": 0},
}


# The loss coefficients Carroll's runs ACTUALLY used. baselines_utils.create_model() builds the PPO
# Model through ppo2.learn() without ent_coef / vf_coef / max_grad_norm, so ppo2.learn's defaults
# (ppo2.py:20-21: ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5) are baked into the TF loss graph
# (ppo2/model.py:91, 107-109). update_model() later passes ENTROPY / VF_COEF / MAX_GRAD_NORM to
# learn(), but its model_fn ignores them and returns the existing model (baselines_utils.py:317-334).
# So the configured values (and the paper's Appendix C) never took effect. LR, CLIPPING, GAMMA, LAM,
# MINIBATCHES and STEPS_PER_UPDATE do take effect (placeholders / runner / loop).
AS_RUN_COEFS = {"ENTROPY": 0.0, "VF_COEF": 0.5, "MAX_GRAD_NORM": 0.5}
COEF_SOURCES = ("configured", "as_run")


def _ppo_bc(total, shaping_horizon, lr, vf, minibatches, lr_annealing, sp_horizon):
    """One bc_train line of ppo_bc_experiments.sh."""
    return {"PPO_RUN_TOT_TIMESTEPS": total, "REW_SHAPING_HORIZON": shaping_horizon, "LR": lr,
            "VF_COEF": vf, "MINIBATCHES": minibatches, "LR_ANNEALING": lr_annealing,
            "SELF_PLAY_HORIZON": sp_horizon, "OTHER_AGENT_TYPE": "bc_train"}


LAYOUTS: Dict[str, CarrollLayout] = {
    "cramped_room": CarrollLayout(          # ppo_bc_experiments.sh:1
        "cramped_room", "simple", "Cramped Room", "cramped_room", 220,
        _ppo_bc(8e6, 1e6, 1e-3, 0.5, 10, 3, [5e5, 3e6])),
    "asymmetric_advantages": CarrollLayout(  # ppo_bc_experiments.sh:4
        "asymmetric_advantages", "unident_s", "Asymmetric Advantages", "asymmetric_advantages", 280,
        _ppo_bc(1e7, 6e6, 1e-3, 0.5, 12, 3, [1e6, 7e6])),
    "coordination_ring": CarrollLayout(      # ppo_bc_experiments.sh:7
        "coordination_ring", "random1", "Coordination Ring", "coordination_ring", 150,
        _ppo_bc(1.6e7, 5e6, 1e-3, 0.5, 15, 1.5, [2e6, 6e6])),
    "forced_coordination": CarrollLayout(    # ppo_bc_experiments.sh:10 (no self-play phase)
        "forced_coordination", "random0", "Forced Coordination", "random0", 160,
        _ppo_bc(9e6, 4e6, 1.5e-3, 0.1, 15, 2, None)),
    "counter_circuit_o_1order": CarrollLayout(  # ppo_bc_experiments.sh:13
        "counter_circuit_o_1order", "random3", "Counter Circuit", "random3", 180,
        _ppo_bc(1.2e7, 4e6, 1.5e-3, 0.1, 15, 3, [1e6, 4e6])),
}
LAYOUT_ORDER: List[str] = list(LAYOUTS)             # the paper's figure order

# Behavior-cloning epochs per layout for the human models (Carroll's Table 1; identical in the
# released code, experiments/bc_experiments.py:95-99 and the NeurIPS notebook cell 6). The final
# epoch is kept (imitation/behavioural_cloning.py:66-74). Used by human_proxy.train_bc_carroll.
BC_EPOCHS: Dict[str, int] = {"cramped_room": 100, "asymmetric_advantages": 120, "coordination_ring": 120,
                             "forced_coordination": 90, "counter_circuit_o_1order": 110}
BY_2019 = {v.layout_2019: v for v in LAYOUTS.values()}


def get_layout(name: str) -> CarrollLayout:
    """Accepts a modern id or a 2019 id; refuses the modern tomato 'counter_circuit'."""
    if name == "counter_circuit":
        raise ValueError("'counter_circuit' is a different (tomato) layout in modern overcooked_ai; "
                         "Carroll's Counter Circuit is 'counter_circuit_o_1order' (2019 id 'random3').")
    if name in LAYOUTS:
        return LAYOUTS[name]
    if name in BY_2019:
        return BY_2019[name]
    raise ValueError(f"not one of Carroll's five layouts: {name!r} (known: {LAYOUT_ORDER})")


def ppo_bc_config(name: str, coef_source: str = "configured") -> Dict:
    """Full PPO_BC configuration for a layout: ppo.py defaults + the layout's script line,
    plus derived quantities with Carroll's accounting (ppo2.py:135: nupdates = total // nbatch).

    coef_source "configured": ENTROPY / VF_COEF / MAX_GRAD_NORM as configured (= paper Table 3);
                "as_run":     the values Carroll's TF graph actually used (AS_RUN_COEFS). This is the
                              source used for the reported PPO_BC runs (APPROVED_COEF_SOURCE)."""
    if coef_source not in COEF_SOURCES:
        raise ValueError(f"coef_source must be one of {COEF_SOURCES}")
    lay = get_layout(name)
    cfg = dict(PPO_DEFAULTS)
    cfg.update(lay.ppo_bc)
    cfg["configured_coefs"] = {k: cfg[k] for k in AS_RUN_COEFS}
    if coef_source == "as_run":
        cfg.update(AS_RUN_COEFS)
    cfg["coef_source"] = coef_source
    nbatch = cfg["TOTAL_BATCH_SIZE"]
    assert nbatch % cfg["sim_threads"] == 0 and nbatch % cfg["MINIBATCHES"] == 0
    cfg["BATCH_SIZE"] = nbatch // cfg["sim_threads"]            # ppo.py:89  steps per env per iteration
    cfg["MINIBATCH_SIZE"] = nbatch // cfg["MINIBATCHES"]
    cfg["NUM_UPDATES"] = int(cfg["PPO_RUN_TOT_TIMESTEPS"]) // nbatch
    cfg["TOTAL_ENV_STEPS"] = cfg["NUM_UPDATES"] * nbatch        # transitions actually simulated
    assert cfg["BATCH_SIZE"] == cfg["horizon"], "one PPO iteration must be exactly one episode per env"
    cfg["layout"] = lay.modern
    cfg["layout_2019"] = lay.layout_2019
    return cfg


# PPO_BC coefficient source used for the reported runs: the coefficients Carroll's TF graph executed
# (AS_RUN_COEFS). ppo_bc_config's own default stays "configured" so that it describes Carroll's
# configuration; the trainer passes this source explicitly.
APPROVED_COEF_SOURCE = "as_run"
TF_ADAM_EPS = 1e-5                          # baselines ppo2/model.py:96-100


def effective_expected(cfg: Dict) -> Dict:
    """What ppo_bc.train's runtime `effective` block must contain for a configuration `cfg` (a
    ppo_bc_config result, possibly with the trainer's smoke-test overrides and "obs_encoding")."""
    return {"ENTROPY": float(cfg["ENTROPY"]), "VF_COEF": float(cfg["VF_COEF"]),
            "MAX_GRAD_NORM": float(cfg["MAX_GRAD_NORM"]), "CLIPPING": float(cfg["CLIPPING"]),
            "value_clip_range": float(cfg["CLIPPING"]), "GAMMA": float(cfg["GAMMA"]), "LAM": float(cfg["LAM"]),
            "LR": float(cfg["LR"]), "LR_ANNEALING": cfg["LR_ANNEALING"], "num_updates": int(cfg["NUM_UPDATES"]),
            "epochs_per_iteration": int(cfg["STEPS_PER_UPDATE"]), "minibatch_size": int(cfg["MINIBATCH_SIZE"]),
            "minibatches_per_epoch": int(cfg["MINIBATCHES"]), "num_envs": int(cfg["sim_threads"]),
            "steps_per_env": int(cfg["horizon"]),
            "hidden": [int(cfg["SIZE_HIDDEN_LAYERS"])] * int(cfg["NUM_HIDDEN_LAYERS"]),
            "conv_filters": int(cfg["NUM_FILTERS"]), "num_convs": int(cfg["NUM_CONV_LAYERS"]),
            "adam_eps": TF_ADAM_EPS, "adam_beta1": 0.9, "adam_beta2": 0.999,
            "adam_semantics": "tf.train.AdamOptimizer", "advantage_normalisation": "per minibatch",
            **({"obs_encoding": cfg["obs_encoding"]} if "obs_encoding" in cfg else {})}


def effective_mismatches(effective: Dict, cfg: Dict) -> Dict:
    """{key: (expected, actual)} for every expected key whose runtime value differs."""
    exp = effective_expected(cfg)
    return {k: (v, effective.get(k)) for k, v in exp.items() if effective.get(k) != v}
