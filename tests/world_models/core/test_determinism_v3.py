"""Strict determinism mode of the dv3 trainer (world_models/core/determinism.py, train.py --deterministic).
Tiny CPU runs of the real trainer. GPU checks (fresh runs and stop/resume bitwise identical on a GPU) are not part of
this suite."""
import json
import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TINY = ["--layout", "cramped_room", "--partner-type", "carroll_bc",
        "--partner-model", "partners/models/cramped_room/bc_train_seed5415.npz", "--preset", "tiny",
        "--total-env-steps", "80", "--train-ratio", "16", "--replay-capacity", "400", "--num-envs", "2",
        "--env-horizon", "20", "--batch-size", "2", "--batch-length", "8", "--log-every", "20", "--eval-every", "80",
        "--eval-episodes", "2", "--eval-envs", "2", "--save-every", "80", "--resume-every", "40", "--cpu",
        "--train-ego-seat", "carroll", "--shaping-schedule", "window", "--shaping-window", "20", "60",
        "--partner-mix", "bc3", "--seed", "3"]


def _run(out, extra, hashseed="0"):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    env.pop("PYTHONHASHSEED", None)
    if hashseed is not None:
        env["PYTHONHASHSEED"] = hashseed
    r = subprocess.run([sys.executable, "-B", "-m", "world_models.core.training"] + TINY + ["--out-dir", str(out)] + extra,
                       cwd=ROOT, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def _modules(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)["modules"]
    except TypeError:
        return torch.load(path, map_location="cpu")["modules"]


def _equal(x, y):
    if isinstance(x, dict):
        return set(x) == set(y) and all(_equal(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(_equal(a, b) for a, b in zip(x, y))
    if torch.is_tensor(x):
        return torch.is_tensor(y) and x.shape == y.shape and torch.equal(x, y)
    return x == y


@pytest.mark.parametrize("model", [[], ["--model", "hawm"]])
def test_strict_runs_are_identical_recorded_and_resumed_exactly(tmp_path, model):
    a, b, s = tmp_path / "a", tmp_path / "b", tmp_path / "s"
    assert _run(a, model + ["--deterministic"])[0] == 0
    assert _run(b, model + ["--deterministic"])[0] == 0
    assert _run(s, model + ["--deterministic", "--stop-at-env-steps", "40"])[0] == 0
    rc, log = _run(s, model + ["--deterministic", "--resume"])
    assert rc == 0 and "resumed from" in log
    for other in (b, s):
        for f in ("train_metrics.csv", "episode_log.csv", "eval_log.csv"):
            ra = [l for l in open(a / f) if True]
            rb = [l for l in open(other / f) if True]
            strip = lambda rows: [",".join(c for i, c in enumerate(r.split(",")) if i not in (4, 5)) for r in rows] \
                if f == "train_metrics.csv" else rows           # wall time / rate columns
            assert strip(ra) == strip(rb), (other, f)
        assert _equal(_modules(a / "dreamer_step80.pt"), _modules(other / "dreamer_step80.pt"))
    c = json.load(open(a / "config.json"))
    assert c["args"]["deterministic"] is True and c["determinism"]["mode"] == "strict"
    assert c["determinism"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and c["determinism"]["PYTHONHASHSEED"] == "0"
    assert {"torch", "torch_cuda", "cudnn", "nvidia_driver", "gpu"} <= set(c["runtime_environment"])


def test_default_mode_records_no_argument_and_mode_changes_are_refused(tmp_path):
    d, s = tmp_path / "d", tmp_path / "s"
    assert _run(d, ["--stop-at-env-steps", "40"], hashseed=None)[0] == 0
    c = json.load(open(d / "config.json"))
    assert "deterministic" not in c["args"] and c["determinism"]["mode"] == "default"
    rc, log = _run(d, ["--deterministic", "--resume"])
    assert rc != 0 and "determinism mode 'default'" in log
    assert _run(s, ["--deterministic", "--stop-at-env-steps", "40"])[0] == 0
    rc, log = _run(s, ["--resume"], hashseed=None)
    assert rc != 0 and "determinism mode 'strict'" in log
    rc, log = _run(tmp_path / "h", ["--deterministic"], hashseed=None)
    assert rc != 0 and "PYTHONHASHSEED" in log
