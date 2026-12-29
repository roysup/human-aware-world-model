"""HAWM-Coupled (`--model hawmmod`) / HAWM-Decoupled (`--model hawmind`) through the real trainer (CPU, tiny preset).

MR1  for --model hawmmod and --model hawmind: a run interrupted at 80 env steps and continued with --resume in a fresh
     process is bit-identical to the uninterrupted run (every model / optimiser / normaliser tensor of the final
     checkpoints, training-metric / evaluation / episode logs); the checkpoint records model, factors and module split;
     build_world_model rebuilds the world model from the checkpoint and loads its state exactly.
MR2  two fresh runs with the same seed are bit-identical (same-seed reproducibility).
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from world_models.core.state import build_world_model, torch_load       # noqa: E402
from partners.loading import selected_bc_train_path                # noqa: E402

BC = selected_bc_train_path("cramped_room")
TINY = ["--layout", "cramped_room", "--partner-type", "carroll_bc", "--partner-model", BC, "--preset", "tiny",
        "--total-env-steps", "160", "--train-ratio", "16", "--replay-capacity", "400", "--num-envs", "2",
        "--env-horizon", "20", "--batch-size", "2", "--batch-length", "8", "--log-every", "30", "--eval-every", "80",
        "--eval-episodes", "2", "--eval-envs", "2", "--save-every", "80", "--resume-every", "40", "--cpu",
        "--train-ego-seat", "carroll", "--shaping-schedule", "window", "--shaping-window", "40", "120",
        "--seed", "1", "--allow-unselected-partner"]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def run(model, *a):
    r = subprocess.run([sys.executable, "-B", "-m", "world_models.core.training", *TINY, "--model", model, *a], cwd=REPO,
                       capture_output=True, text=True, encoding="utf-8", env=ENV)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def _rows(path, drop=("wall_time_s", "env_steps_per_s")):
    with open(path, newline="") as f:
        return [{k: v for k, v in r.items() if k not in drop} for r in csv.DictReader(f)]


def _tensors(x, prefix=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(_tensors(v, f"{prefix}/{k}"))
        return out
    return {prefix: x} if torch.is_tensor(x) else {}


def _same_run(a, b):
    for name, key in (("dreamer_step160.pt", "modules"), ("dreamer_wm_step160.pt", "model"),
                      ("dreamer_actor_step160.pt", "actor")):
        ta, tb = _tensors(torch_load(str(a / name))[key]), _tensors(torch_load(str(b / name))[key])
        assert ta.keys() == tb.keys() and len(ta) > 10
        bad = [k for k in ta if not torch.equal(ta[k], tb[k])]
        assert not bad, (name, bad[:5])
    for f in ("train_metrics.csv", "eval_log.csv", "episode_log.csv"):
        ra, rb = _rows(a / f), _rows(b / f)
        assert ra == rb and len(ra) >= 2, f


@pytest.mark.parametrize("model", ["hawmmod", "hawmind"])
def test_mr1_resume_bit_identical_and_checkpoint_record(model, tmp_path):
    full, split = tmp_path / "full", tmp_path / "split"
    run(model, "--out-dir", str(full))
    run(model, "--out-dir", str(split), "--stop-at-env-steps", "80")
    r = run(model, "--out-dir", str(split), "--resume")
    assert "resumed from" in r.stdout and "env_steps=80" in r.stdout
    _same_run(full, split)
    ck = torch_load(str(full / "dreamer_wm_step160.pt"))
    cfg = ck["wm_config"]
    assert cfg["model"] == model and cfg["factors"] == {"env_stoch": 4, "team_stoch": 1}
    assert cfg["modules"] == {"team_blocks": 1, "env_blocks": 3}
    wm = build_world_model(cfg)
    wm.load_state_dict(ck["model"])
    assert wm.rssm.cross == (model == "hawmmod")
    sd = wm.state_dict()
    assert all(torch.equal(sd[k], ck["model"][k]) for k in sd)


def test_mr2_same_seed_fresh_runs_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run("hawmind", "--out-dir", str(a))
    run("hawmind", "--out-dir", str(b))
    _same_run(a, b)
