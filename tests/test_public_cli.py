"""Tests of the public command-line layer: model-name mapping, released configurations and Counter Circuit partners."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cli_common as C  # noqa: E402

EXPECTED = {"WM": "wmdv3", "HAWM": "hawm", "HAWM-Coupled": "hawmmod", "HAWM-Decoupled": "hawmind",
            "HAWM-Separated": "hawmindsep", "HAWM-Coupled-Separated": "hawmmodsep"}


def test_public_to_internal_mapping():
    assert {k: v[1] for k, v in C.MODELS.items()} == EXPECTED
    for name in ("hawm_coupled", "hawm-COUPLED", "HAWM-Coupled"):
        assert C.resolve_model(name) == "HAWM-Coupled"
    with pytest.raises(SystemExit):
        C.resolve_model("Mod")


@pytest.mark.parametrize("model", list(EXPECTED))
@pytest.mark.parametrize("layout", C.LAYOUTS)
def test_configs_parse_with_the_trainer_and_name_the_model(model, layout):
    from rssm.dv3.train import build_parser
    cfg = C.load_config(model, layout)
    assert cfg["model"] == model and cfg["internal_model"] == EXPECTED[model] and cfg["layout"] == layout
    ns = build_parser().parse_args(cfg["trainer_flags"] + ["--seed", "0", "--out-dir", "x"])
    assert ns.model == EXPECTED[model] and ns.layout == layout
    assert (ns.preset, ns.train_ratio, ns.replay_capacity, ns.total_env_steps) == ("dv3-12m-coop", 128.0, 200000, 1000000)
    assert (ns.num_envs, ns.env_horizon, ns.batch_size, ns.batch_length) == (16, 400, 16, 64)
    assert (ns.reward_shaping, ns.shaping_schedule, ns.shaping_window, ns.partner_mix) == ("team", "window", [0.0, 1e6], "bc3")
    assert cfg["seeds"] == list(C.SEEDS)


@pytest.mark.parametrize("layout", C.LAYOUTS)
def test_ppo_bc_configs(layout):
    cfg = C.load_config(C.PPO_BC, layout)
    assert cfg["trainer_flags"] == ["--layout", layout, "--obs-encoding", "modern26", "--coef-source", "as_run"]


def test_dry_run_commands():
    for model, internal in EXPECTED.items():
        out = subprocess.run([sys.executable, os.path.join(ROOT, "train.py"), "--model", model, "--layout",
                              "cramped_room", "--seed", "9456", "--out-dir", "x", "--dry-run"],
                             capture_output=True, text=True, check=True).stdout
        cmd = json.loads(out.strip().splitlines()[-1])["command"]
        assert cmd[cmd.index("--model") + 1] == internal and "--deterministic" in cmd


def test_counter_circuit_partners_are_registered_with_the_reported_files():
    # in a subprocess: registration changes module state, which other tests check in its unregistered form
    code = ("import cli_common as C; C.register_counter_circuit_partners(eval_pins=True)\n"
            "from rssm import final_eval as F, partners as P\n"
            "assert P.SELECTED_BC_TRAIN_BY_LAYOUT[C.CC]['file'] == 'bc_train_seed6440.npz'\n"
            "assert F.SELECTED_H_PROXY_BY_LAYOUT[C.CC]['file'] == 'h_proxy_seed5415.npz'\n"
            "assert C.CC not in P.DEFERRED_LAYOUTS\n"
            "from rssm.partners import model_dir; print(model_dir(C.CC))\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("carroll_recipe_counter_circuit_o_1order")
