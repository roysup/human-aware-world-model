"""The Carroll et al. (2019) protocol shared by PPO_BC and the DV3 world-model runs: the experiment launcher's commands
and run checks, PPO_BC's effective settings, the aggregation of final evaluations, the pinned human models and the
deferred layouts; Carroll's 20-channel encoding (an option) on real play.

The DV3 trainer's own tests are in rssm/dv3/tests (test_collector_v3, test_resume_v3, test_train_v3). The launcher test
covers PPO_BC, the DV3 world-model arm and the explicit refusal of removed experiments.

H_proxy: test_ppo_bc_s9_and_final_eval_use_the_same_pinned_partners hashes the pinned H_proxy file; the other tests open
no H_proxy file.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from carroll.encoding import lossless_state_encoding_2019              # noqa: E402

CPU = torch.device("cpu")
BC = __import__("rssm.partners", fromlist=["x"]).selected_bc_train_path("cramped_room")   # the pinned BC_train


def test_2019_encoding_respects_count_divisors_on_real_play():
    """On the fixture trajectories (Carroll's BC models, all five layouts) channels 15/16 stay
    within [0, 3] and [0, 20] and every other channel is binary."""
    import gzip, json
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.mdp.actions import Action
    from carroll.layouts import LAYOUT_ORDER
    for layout in LAYOUT_ORDER:
        fx = json.load(gzip.open(os.path.join(REPO, "carroll", "fixtures", f"encoding_2019_{layout}.json.gz"), "rt"))
        mdp = OvercookedGridworld.from_layout_name(layout, old_dynamics=True)
        mx = np.zeros(20)
        for game in fx["actions"][:3]:
            s = mdp.get_standard_start_state()
            for ja in game:
                s, _ = mdp.get_state_transition(s, tuple(Action.ALL_ACTIONS[a] for a in ja))
                e = lossless_state_encoding_2019(mdp, s)
                mx = np.maximum(mx, e.reshape(-1, 20).max(0))
        assert mx[15] <= 3 and mx[16] <= 20 and mx[16] == 20, (layout, mx)
        assert all(mx[c] <= 1 for c in range(20) if c not in (15, 16)), (layout, mx)


def test_carroll_launcher_commands(tmp_path, monkeypatch):
    """The launcher: one observation encoding (modern26); PPO_BC with the as_run loss coefficients and Carroll's
    settings; the DV3 world-model arm (--arm dv3bcteamann1m) with the protocol of the 1M-step BC_train-only
    team-shaping arm (preset dv3-12m-coop, replay capacity 200,000; this test uses train ratio 32, the reported runs 128); full training is enabled only for
    PPO_BC (main seeds, three layouts), the DV3 arm (Cramped Room, seeds 0, 9456, 1887) and the ratio-128 arm (Cramped
    Room, seeds 9456, 1887); every algorithm is refused while a required setting is unset or the human models are not
    pinned; removed experiments (the earlier generic world models, their arms, the unused dv3 arms, the oversampling and
    actor-critic-row variants) are refused explicitly."""
    import argparse
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import run_carroll_experiment as rce
    from rssm.partners import SELECTED_BC_TRAIN_BY_LAYOUT
    assert rce.OBS_ENCODING == "modern26" and rce.PPO_BC_COEF_SOURCE == "as_run"
    assert rce.HUMAN_MODELS_APPROVED is True and rce.FINAL_EVAL_GAMES == 40
    assert rce.MAIN_SEEDS == (9456, 1887, 5578, 5987, 516) and rce.PRELIMINARY_SEEDS == (0,)
    lays = ("cramped_room", "asymmetric_advantages", "coordination_ring")
    assert rce.IN_SCOPE_LAYOUTS == lays
    assert rce.FULL_TRAINING_APPROVED == {"ppo_bc": {L: rce.MAIN_SEEDS for L in lays}}
    assert rce.DV3_ARM_TRAINING_APPROVED == {"dv3bcteamann1m": {"wm": {"cramped_room": (0, 9456, 1887)}},
                                             "dv3bcteamann1mr128": {"wm": {"cramped_room": (9456, 1887)}}}
    assert rce.DV3_FIRST_ONLINE_RUN_APPROVED is True and rce.DV3_FINAL_STAGE_APPROVED is False
    assert (rce.DV3_PRESET, rce.DV3_TRAIN_RATIO, rce.DV3_REPLAY_CAPACITY) == ("dv3-12m-coop", 32.0, 200_000)
    assert all(rce.training_approved("ppo_bc", s, L) for s in rce.MAIN_SEEDS for L in lays)
    assert not any(rce.training_approved("ppo_bc", s, L) for s in (0, 1) for L in lays)
    assert rce.training_approved("wm", 0, "cramped_room", "dv3bcteamann1m")
    assert not any(rce.training_approved("wm", s, L, "dv3bcteamann1m") for s in rce.MAIN_SEEDS + (0, 1, 2) for L in lays
                   if not (L == "cramped_room" and s in (0, 9456, 1887)))
    assert not any(rce.training_approved(a, s, L) for a in ("wm", "hawm") for s in rce.MAIN_SEEDS + (0,) for L in lays)
    for layout in ("cramped_room", "asymmetric_advantages"):
        args = argparse.Namespace(python="py", layout=layout, seed=0, smoke=False, arm="dv3bcteamann1m")
        a = rce.train_cmd(args, "wm", "OUT_WM")
        assert a[:4] == ["py", "-u", "-m", "rssm.dv3.train"]
        val = lambda flag: a[a.index(flag) + 1]
        assert (val("--batch-size"), val("--batch-length"), val("--save-every"), val("--resume-every")) == \
            ("16", "64", "50000", "51200")
        assert (val("--preset"), val("--train-ratio"), val("--replay-capacity")) == ("dv3-12m-coop", "32.0", "200000")
        assert val("--num-envs") == "16" and val("--env-horizon") == "400" and val("--total-env-steps") == "1000000"
        assert (val("--eval-every"), val("--eval-episodes"), val("--eval-envs"), val("--log-every")) == \
            ("5000", "20", "5", "500")
        assert val("--layout") == layout and val("--partner-type") == "carroll_bc"
        assert val("--partner-model").replace("\\", "/").endswith(
            f"carroll_recipe_{layout}/{SELECTED_BC_TRAIN_BY_LAYOUT[layout]['file']}")
        assert val("--train-ego-seat") == "carroll" and val("--obs-encoding") == "modern26"
        assert val("--reward-shaping") == "team" and val("--shaping-schedule") == "window"
        assert a[a.index("--shaping-window") + 1:a.index("--shaping-window") + 3] == ["0", "1000000"]
        assert not any(f in a for f in ("--self-play-horizon", "--ego-oversample-rows", "--ac-rows", "--variant"))
        assert all(a.count(f) == 1 for f in ("--batch-size", "--shaping-schedule", "--reward-shaping", "--obs-encoding",
                                             "--train-ratio", "--seed", "--out-dir"))
        args.arm = "team"
        p = rce.train_cmd(args, "ppo_bc", "OUT_P")
        pv = lambda flag: p[p.index(flag) + 1]
        assert pv("--layout") == layout and pv("--obs-encoding") == "modern26" and pv("--coef-source") == "as_run"
        assert all(p.count(f) == 1 for f in ("--obs-encoding", "--coef-source", "--seed", "--out-dir"))
        assert not any(f in p for f in ("--num-envs", "--total-env-steps", "--minibatches", "--shaping-horizon",
                                        "--sp-horizon", "--epochs"))        # Carroll's settings, no overrides
        with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
            rce.train_cmd(args, "wm", "OUT")                                 # the team arm has no world model
    # removed experiments: refused by the launcher before anything is created
    root = str(tmp_path / "runs")
    base = ["--layout", "cramped_room", "--seed", "0", "--runs-root", root, "--python", "py", "--stage", "train"]
    for extra in (["--algos", "wm"], ["--algos", "hawm"], ["--algos", "ppo_bc", "wm"],
                  ["--algos", "wm", "--arm", "ego1m"], ["--algos", "wm", "--arm", "bcteamann1m"],
                  ["--algos", "wm", "--arm", "dv3sp1m"], ["--algos", "wm", "--arm", "dv3ann1m"],
                  ["--algos", "wm", "--arm", "dv3bcteamann1m", "--ego-oversample-rows", "8"],
                  ["--algos", "wm", "--arm", "dv3bcteamann1m", "--ac-rows", "8"]):
        with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
            rce.main(base + extra)
    assert not os.path.exists(root)
    args = argparse.Namespace(python="py", layout="cramped_room", seed=0, smoke=False, resume=False,
                              runs_root=str(tmp_path), sequential=False, arm="dv3bcteamann1m")
    for layout, seed in (("asymmetric_advantages", 0), ("coordination_ring", 0), ("cramped_room", 5578),
                         ("cramped_room", 3)):                               # DV3 arm: no other layout or seed
        args.algos, args.layout, args.seed = ["wm"], layout, seed
        with pytest.raises(SystemExit, match="full training is not approved"):
            rce.stage_train(args, {"train": {}})
    args.arm, args.layout, args.seed = "team", "cramped_room", 0
    monkeypatch.setattr(rce, "OBS_ENCODING", None)
    args.algos = ["ppo_bc"]
    with pytest.raises(SystemExit, match="observation encoding not chosen"):
        rce.stage_train(args, {"train": {}})
    monkeypatch.setattr(rce, "OBS_ENCODING", "modern26")
    monkeypatch.setattr(rce, "PPO_BC_COEF_SOURCE", None)
    with pytest.raises(SystemExit, match="coefficient source not chosen"):
        rce.stage_train(args, {"train": {}})
    monkeypatch.setattr(rce, "PPO_BC_COEF_SOURCE", "as_run")
    args.seed = 1                                                            # only the main seeds are enabled
    with pytest.raises(SystemExit, match="full training is not approved"):
        rce.stage_train(args, {"train": {}})
    args.seed = 0
    monkeypatch.setattr(rce, "HUMAN_MODELS_APPROVED", False)
    with pytest.raises(SystemExit, match="human models"):
        rce.stage_train(args, {"train": {}})


def test_launcher_checks_the_effective_ppo_settings(tmp_path):
    """verify/preflight compare effective.json with the run's configuration and, for a real run, with the
    reference table (as_run coefficients, Carroll's per-layout settings, modern26)."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import run_carroll_experiment as rce
    from carroll.layouts import effective_expected
    cfg = rce.approved_ppo_bc_cfg("forced_coordination")
    assert (cfg["ENTROPY"], cfg["VF_COEF"], cfg["MAX_GRAD_NORM"], cfg["CLIPPING"]) == (0.0, 0.5, 0.5, 0.05)
    d = tmp_path / "run"; d.mkdir()
    json.dump({"config": cfg}, open(d / "config.json", "w"))
    assert rce.ppo_effective_problems(str(d), "forced_coordination") == ["missing effective.json"]
    eff = {**effective_expected(cfg), "policy_params": 1, "in_channels": 26}
    json.dump({"effective": eff}, open(d / "effective.json", "w"))
    assert rce.ppo_effective_problems(str(d), "forced_coordination") == []
    bad = {**eff, "VF_COEF": 0.1}
    json.dump({"effective": bad}, open(d / "effective.json", "w"))
    pr = rce.ppo_effective_problems(str(d), "forced_coordination")
    assert len(pr) == 2 and all("VF_COEF" in x for x in pr)
    # a smoke run (overrides) is compared with its own configuration only
    small = {**cfg, "MINIBATCHES": 2, "MINIBATCH_SIZE": 400}
    json.dump({"config": small}, open(d / "config.json", "w"))
    json.dump({"effective": effective_expected(small)}, open(d / "effective.json", "w"))
    assert rce.ppo_effective_problems(str(d), "forced_coordination", smoke=True) == []
    assert rce.ppo_effective_problems(str(d), "forced_coordination", smoke=False) != []


def _fe(seed, means, n=40, layout="cramped_room", **proto):
    conds = {}
    for j, (c, m) in enumerate(means.items()):            # n games with mean m (n even)
        conds[c] = {"sparse_returns": [float(m + (20 + 20 * ((seed + j) % 2)) * (1 if i % 2 else -1))
                                       for i in range(n)]}
    return {"protocol": {"layout": layout, "horizon": 400, "num_episodes_per_condition": n,
                         "obs_encoding": "modern26", "seed": 2026, **proto},
            "checkpoint": {"seed": seed, "step": 10, "total_env_steps": 10}, "conditions": conds}


def test_aggregate_final_eval_over_seeds(tmp_path):
    """Aggregation: per seed and seat the mean of 40 games, then the mean over 5 seeds; SE with ddof 1,
    Carroll's ddof 0 recorded separately."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import aggregate_final_eval as A
    assert A.MAIN_SEEDS == (9456, 1887, 5578, 5987, 516) and A.PRELIMINARY_SEEDS == (0,)
    means = dict(zip(A.MAIN_SEEDS, (100, 110, 90, 120, 105)))
    res = [_fe(s, {"bc_train|P0": m, "bc_train|P1": m - 10, "h_proxy|P0": m - 20, "h_proxy|P1": m - 30})
           for s, m in means.items()]
    agg = A.aggregate_seeds(res)
    # aggregate_seeds reports the seeds in ascending order, with per_seed_mean aligned to agg["seeds"]
    assert agg["seeds"] == sorted(A.MAIN_SEEDS)
    res = sorted(res, key=lambda r: r["checkpoint"]["seed"])
    c = agg["conditions"]["h_proxy|P1"]
    per = np.array([np.mean(r["conditions"]["h_proxy|P1"]["sparse_returns"]) for r in res])
    assert c["per_seed_mean"] == per.tolist() and c["mean"] == pytest.approx(per.mean())
    assert c["se"] == pytest.approx(per.std(ddof=1) / np.sqrt(5))
    assert c["se_carroll_ddof0"] == pytest.approx(per.std(ddof=0) / np.sqrt(5))
    assert c["se_carroll_ddof0"] < c["se"] and agg["games_per_seed_per_condition"] == 40 and agg["n_seeds"] == 5
    pooled = agg["pooled_over_seats"]["h_proxy"]["per_seed_mean"]
    assert pooled[0] == pytest.approx((np.mean(res[0]["conditions"]["h_proxy|P0"]["sparse_returns"]) +
                                       np.mean(res[0]["conditions"]["h_proxy|P1"]["sparse_returns"])) / 2)
    with pytest.raises(ValueError, match="seeds, expected 5"):
        A.aggregate_seeds(res[:4])
    with pytest.raises(ValueError, match="different training seed"):
        A.aggregate_seeds(res[:4] + [res[0]])
    with pytest.raises(ValueError, match="games per condition"):
        A.aggregate_seeds([_fe(s, {k: 50 for k in A.CONDITIONS}, n=100) for s in range(5)])
    with pytest.raises(ValueError, match="differs"):
        A.aggregate_seeds(res[:4] + [_fe(4, {k: 50 for k in A.CONDITIONS}, horizon=200)])
    nonfinal = _fe(4, {k: 50 for k in A.CONDITIONS}); nonfinal["checkpoint"]["step"] = 5
    with pytest.raises(ValueError, match="final checkpoint"):
        A.aggregate_seeds(res[:4] + [nonfinal])
    # CLI over run folders
    for r in res:
        d = tmp_path / f"cp1_ppo_bc_s{r['checkpoint']['seed']}"; d.mkdir()
        json.dump(r, open(d / "final_eval_ppo_bc_final.json", "w"))
        json.dump({"format": "cp1_replay_v1"}, open(d / "final_eval_ppo_bc_final_replays.json", "w"))  # skipped
    out = A.main(["--layout", "cramped_room", "--algo", "ppo_bc", "--runs-root", str(tmp_path),
                  "--out-json", str(tmp_path / "agg.json")])                 # default: the five main seeds
    assert out["seeds"] == sorted(A.MAIN_SEEDS) and json.load(open(tmp_path / "agg.json"))["n_seeds"] == 5
    with pytest.raises(SystemExit):                                          # seed 0 is preliminary (not a main seed)
        A.main(["--layout", "cramped_room", "--algo", "ppo_bc", "--runs-root", str(tmp_path),
                "--seeds", "0", "9456", "1887", "5578", "5987"])
    with pytest.raises(SystemExit, match="expected exactly one"):            # a missing seed: no aggregate
        A.main(["--layout", "cramped_room", "--algo", "ppo_bc", "--runs-root", str(tmp_path),
                "--seeds", "9456", "1887", "5578", "5987", "77"])


@pytest.mark.parametrize("layout", ["cramped_room", "asymmetric_advantages", "coordination_ring"])
def test_ppo_bc_s9_and_final_eval_use_the_same_pinned_partners(layout):
    """For each in-scope layout, PPO_BC and the DV3 world model train with the same pinned BC_train (launcher
    commands and trainer defaults), the final evaluation uses that BC_train and the pinned H_proxy, and both match the
    recorded manual selection. (Hashes the pinned H_proxy file.)"""
    import argparse
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import run_carroll_experiment as rce
    from rssm import partners as P
    from rssm import final_eval as F
    rec = json.load(open(os.path.join(P.model_dir(layout), "manual_selection.json")))
    bc = P.selected_bc_train_path(layout)
    assert P.sha256_file(bc) == P.SELECTED_BC_TRAIN_BY_LAYOUT[layout]["sha256"] == rec["bc_train"]["sha256"]
    hp = os.path.join(P.model_dir(layout), F.selected_h_proxy(layout)["file"])
    assert P.sha256_file(hp) == F.selected_h_proxy(layout)["sha256"] == rec["h_proxy"]["sha256"]
    args = argparse.Namespace(python="py", layout=layout, seed=0, smoke=False, arm="dv3bcteamann1m")
    cmd = rce.train_cmd(args, "wm", "OUT")
    assert os.path.abspath(os.path.join(REPO, cmd[cmd.index("--partner-model") + 1])) == os.path.abspath(bc)
    args.arm = "team"
    ppo = rce.train_cmd(args, "ppo_bc", "OUT")
    assert "--partner-model" not in ppo                                  # ppo_bc.train's default: the pinned one
    from ppo_bc import train as TR
    src = open(TR.__file__, encoding="utf-8").read()
    assert "args.partner_model or selected_bc_train_path(lay.modern)" in src
    assert rce.training_approved("ppo_bc", rce.MAIN_SEEDS[0], layout) and rce.HUMAN_MODELS_APPROVED is True
    assert rce.training_approved("wm", 0, layout, "dv3bcteamann1m") == (layout == "cramped_room")


def test_deferred_layouts_are_refused():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import run_carroll_experiment as rce
    from rssm import partners as P
    assert set(P.DEFERRED_LAYOUTS) == {"forced_coordination", "counter_circuit_o_1order"}
    for L in P.DEFERRED_LAYOUTS:
        with pytest.raises(ValueError, match="deferred"):
            P.model_dir(L)
        with pytest.raises(ValueError):
            P.selected_bc_train(L)
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "run_carroll_experiment.py"), "--layout",
                        "forced_coordination", "--stage", "preflight", "--smoke"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "deferred" in (r.stderr + r.stdout)
