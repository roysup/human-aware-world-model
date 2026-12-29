"""Tests of the trainer's runs, checkpoints and evaluation dispatch.

T-CK-2    a run interrupted at a resume point (--stop-at-env-steps) and continued with --resume in a fresh process is
          bit-identical on the CPU to an uninterrupted run: every model, optimiser and normaliser tensor of the final
          checkpoints, the training-metric, evaluation and episode logs, and the streamed replay file of the last resume
          point. The run uses a shaping window so that its state crosses the resume point. A finished run is never
          retrained; a resume with different settings, without its replay file or from
          a resume.pt of another format or family is refused; a new run never overwrites an existing one.
T-CK-4    every checkpoint carries arch_family, arch_version, the resolved configuration (= config.json) and the code
          provenance (SHA-256 of each code file, equal to the files; the git commit or the reason it is missing).
T-EVAL-1  rssm/eval.py dispatches by architecture family: a dv3 actor checkpoint is loaded by rssm.dv3.state and
          evaluated by rssm.eval.evaluate; scripts/eval_bc_train_only.py evaluates it against BC_train with no H_proxy
          file opened and rssm.final_eval not imported; checkpoints of the earlier generic world model (no arch_family)
          are refused and rssm.dv3 is never called for them. The trainer's monitoring evaluation runs in
          these runs (eval_log.csv).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stdout

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from rssm.dv3 import train as TR                                         # noqa: E402
from rssm.dv3.rssm import ARCH_FAMILY, ARCH_VERSION                      # noqa: E402
from rssm.dv3.state import torch_load                                    # noqa: E402
from rssm.partners import selected_bc_train_path                         # noqa: E402

BC = selected_bc_train_path("cramped_room")
TINY = ["--layout", "cramped_room", "--partner-type", "carroll_bc", "--partner-model", BC, "--preset", "tiny",
        "--total-env-steps", "160", "--train-ratio", "16", "--replay-capacity", "400", "--num-envs", "2",
        "--env-horizon", "20", "--batch-size", "2", "--batch-length", "8", "--log-every", "30", "--eval-every", "80",
        "--eval-episodes", "2", "--eval-envs", "2", "--save-every", "80", "--resume-every", "40", "--cpu",
        "--train-ego-seat", "carroll", "--shaping-schedule", "window", "--shaping-window", "40", "120",
        "--seed", "1"]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def run(*a, check=True):
    return subprocess.run([sys.executable, "-B", "-m", "rssm.dv3.train", *TINY, *a], cwd=REPO, check=check,
                          capture_output=True, text=True, encoding="utf-8", env=ENV)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("dv3runs")
    full, split, stopped = d / "full", d / "split", d / "stopped"
    run("--out-dir", str(full))
    run("--out-dir", str(split), "--stop-at-env-steps", "80")
    assert sorted(p.name for p in split.glob("resume_replay_step*.npz")) == ["resume_replay_step80.npz"]
    r = run("--out-dir", str(split), "--resume")
    run("--out-dir", str(stopped), "--stop-at-env-steps", "40")
    return {"full": full, "split": split, "stopped": stopped, "resume_stdout": r.stdout}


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


# ========================================================================================================== T-CK-2
def test_t_ck_2_resumed_run_is_bit_identical_to_the_uninterrupted_run(runs):
    full, split = runs["full"], runs["split"]
    assert "resumed from" in runs["resume_stdout"] and "env_steps=80" in runs["resume_stdout"]
    for name, key in (("dreamer_step160.pt", "modules"), ("dreamer_wm_step160.pt", "model"),
                      ("dreamer_actor_step160.pt", "actor")):
        a, b = _tensors(torch_load(str(full / name))[key]), _tensors(torch_load(str(split / name))[key])
        assert a.keys() == b.keys() and len(a) > 10
        assert all(torch.equal(a[k], b[k]) for k in a), name
    for f in ("train_metrics.csv", "eval_log.csv", "episode_log.csv"):
        ra, rb = _rows(full / f), _rows(split / f)
        assert ra == rb and len(ra) >= 2, f
    assert {r["partner"] for r in _rows(full / "episode_log.csv")} == {"bc_train"}
    # the streamed replay of the last resume point (120) has identical members (the zip headers carry the write
    # time); older replay files were removed
    import zipfile
    with zipfile.ZipFile(full / "resume_replay_step120.npz") as za, zipfile.ZipFile(split / "resume_replay_step120.npz") as zb:
        assert za.namelist() == zb.namelist() and len(za.namelist()) > 10
        assert all(za.read(n) == zb.read(n) for n in za.namelist())
    assert sorted(p.name for p in split.glob("resume_replay_step*.npz")) == ["resume_replay_step120.npz"]
    da, db = (json.load(open(p / "run_complete.json")) for p in (full, split))
    for k in ("time", "wall_time_s"):
        da.pop(k); db.pop(k)
    assert da == db and da["env_steps"] == 160 and da["grad_steps"] > 100
    # schedule: DV3's start condition (len(replay) >= B * T = 16 items: 2 streams x 8 starts of 9-step windows = 16
    # stored steps per stream) and one update per STORED step (ratio 16 / (2 x 8)), the first one at the start
    assert da["first_update_stored_steps"] == 32 and da["updates_per_stored_step"] == "1"
    assert da["grad_steps"] == 1 + da["stored_steps"] - da["first_update_stored_steps"]
    assert da["stored_steps"] == 160 + 8                        # 8 terminal steps (4 episodes x 2 envs)
    big = torch_load(str(full / "dreamer_step160.pt"))
    opt = big["modules"]["opt"]
    assert opt["param_groups"][0]["lr"] == TR.lr_at(da["grad_steps"] - 1)          # the last update's lr
    assert {s["step"] for s in opt["state"].values()} == {da["grad_steps"]}
    from rssm.train_common import shaping_coefficient
    for r in _rows(full / "train_metrics.csv"):                 # the window 40-120 at each row's env step
        assert float(r["shaping_factor"]) == pytest.approx(
            shaping_coefficient("window", int(r["env_steps"]), window=(40, 120)), abs=1e-6)
    ea = _rows(full / "eval_log.csv")
    assert [int(r["env_steps"]) for r in ea] == [80, 160] and all(int(r["n_episodes"]) == 2 for r in ea)


def test_a_finished_run_is_never_retrained_and_a_run_is_never_overwritten(runs):
    full = runs["full"]
    before = (full / "dreamer_step160.pt").read_bytes()
    r = run("--out-dir", str(full), "--resume")
    assert "already complete" in r.stdout and (full / "dreamer_step160.pt").read_bytes() == before
    r = run("--out-dir", str(full), check=False)
    assert r.returncode != 0 and "never overwritten" in (r.stdout + r.stderr)


def test_resume_refuses_other_settings_a_missing_replay_and_foreign_resume_files(runs, tmp_path):
    """Every case starts from the same stopped run, restored in its own folder (the folder is a setting too)."""
    d, backup = runs["stopped"], tmp_path / "backup"
    shutil.copytree(d, backup)

    def copy():
        shutil.rmtree(d)
        shutil.copytree(backup, d)
        return d
    moved = tmp_path / "moved"
    shutil.copytree(backup, moved)
    r = run("--out-dir", str(moved), "--resume", check=False)                  # the run folder is a setting
    assert r.returncode != 0 and "different settings" in r.stdout + r.stderr and "out_dir" in r.stdout + r.stderr
    copy()
    r = subprocess.run([sys.executable, "-B", "-m", "rssm.dv3.train",
                        *[("8" if a == "16" and TINY[i - 1] == "--train-ratio" else a) for i, a in enumerate(TINY)],
                        "--out-dir", str(d), "--resume"], cwd=REPO, capture_output=True, text=True, env=ENV)
    assert r.returncode != 0 and "different settings" in r.stdout + r.stderr and "train_ratio" in r.stdout + r.stderr
    copy()
    (d / "resume_replay_step40.npz").unlink()
    r = run("--out-dir", str(d), "--resume", check=False)
    assert r.returncode != 0 and "missing or has the wrong size" in r.stdout + r.stderr
    d = copy()
    res = torch_load(str(d / "resume.pt"))
    res["config"] = {**res["config"], "loss_scales": {**res["config"]["loss_scales"], "dyn": 0.5}}
    torch.save(res, d / "resume.pt")
    r = run("--out-dir", str(d), "--resume", check=False)
    assert r.returncode != 0 and "configuration differs" in r.stdout + r.stderr
    for change in ({"format": "dv3-resume-0"}, {"arch_family": None}, {"arch_version": "2026-10-25.2"}):
        d = copy()
        res = torch_load(str(d / "resume.pt"))
        res.update(change)
        torch.save(res, d / "resume.pt")
        r = run("--out-dir", str(d), "--resume", check=False)
        assert r.returncode != 0 and ("format" in r.stdout + r.stderr or "architecture family" in r.stdout + r.stderr)
    # the unmodified copy resumes
    d = copy()
    r = run("--out-dir", str(d), "--resume")
    assert "resumed from" in r.stdout and (d / "run_complete.json").exists()


# ========================================================================================================== T-CK-4
def test_t_ck_4_checkpoints_carry_family_version_configuration_and_provenance(runs):
    full = runs["full"]
    cfg = json.load(open(full / "config.json"))
    assert cfg["arch_family"] == ARCH_FAMILY and cfg["arch_version"] == ARCH_VERSION
    for name in ("dreamer_step160.pt", "dreamer_wm_step160.pt", "dreamer_actor_step160.pt", "dreamer_actor_step80.pt",
                 "resume.pt"):
        ck = torch_load(str(full / name))
        assert ck["arch_family"] == ARCH_FAMILY and ck["arch_version"] == ARCH_VERSION, name
        assert json.loads(json.dumps(ck["config"])) == cfg["config"], name
        prov = ck["provenance"]
        assert prov == cfg["provenance"] and prov["trainer_version"] == TR.TRAINER_VERSION
        assert sorted(prov["code_files_sha256"]) == sorted(TR.code_files())
        for rel, sha in prov["code_files_sha256"].items():
            with open(os.path.join(REPO, *rel.split("/")), "rb") as f:
                assert hashlib.sha256(f.read()).hexdigest() == sha, rel
        assert prov["git_commit"] is None and prov["git_error"] or len(prov["git_commit"]) == 40
    wm = torch_load(str(full / "dreamer_wm_step160.pt"))
    assert wm["wm_config"] == cfg["config"]["wm"] and wm["obs_encoding"] == "modern26"
    ac = torch_load(str(full / "dreamer_actor_step160.pt"))
    assert ac["step"] == 160 and ac["args"]["total_env_steps"] == 160 and ac["variant"] == "dv3"
    assert ac["wm_path"].endswith("dreamer_wm_step160.pt")


# ========================================================================================================= T-EVAL-1
def _evaluate(ai_maker, seed=7):
    from rssm.eval import evaluate
    from rssm.partners import make_partner
    torch.manual_seed(seed)
    partner = make_partner("carroll_bc", BC, layout="cramped_room", num_envs=2, seed=seed, device=torch.device("cpu"),
                           purpose="monitor")
    with redirect_stdout(io.StringIO()):
        return evaluate(ai_actor=ai_maker(), partner=partner, layout="cramped_room", num_episodes=2, horizon=20,
                        num_envs=2, seed=seed, device=torch.device("cpu"), ego_seat="random", record_episodes=True)


def test_t_eval_1_dispatch_loads_and_evaluates_a_dv3_checkpoint(runs):
    from rssm import eval as E
    from rssm.dv3.heads import MLPHead
    from rssm.dv3.losses import WorldModel
    from rssm.dv3.state import RSSMACActorV3
    path = str(runs["full"] / "dreamer_actor_step160.pt")
    ac = torch_load(path)
    with redirect_stdout(io.StringIO()):
        wm, wm_ckpt = E.load_wm(ac, torch.device("cpu"), ac_path=path)
        actor, _ = E.load_actor(path, wm, torch.device("cpu"))
    assert isinstance(wm, WorldModel) and isinstance(actor, MLPHead) and wm.obs_encoding == "modern26"
    assert not any(p.requires_grad for p in list(wm.parameters()) + list(actor.parameters()))
    full = torch_load(str(runs["full"] / "dreamer_step160.pt"))["modules"]
    assert all(torch.equal(v, full["wm"][k]) for k, v in wm.state_dict().items())
    mk = lambda: E.RSSMACActor(rssm=wm, actor=actor, num_envs=2, device=torch.device("cpu"))
    assert isinstance(mk(), RSSMACActorV3)
    a, b = _evaluate(mk), _evaluate(mk)
    assert a["n_episodes"] == 2 and [e["joint_actions"] for e in a["episodes"]] == [e["joint_actions"] for e in b["episodes"]]
    assert isinstance(E.RSSMACActor(rssm=wm, actor=actor, num_envs=2, device="cpu", ai_argmax=True,
                                    latent_mode=True), RSSMACActorV3)


_OPENED, _AUDIT = [], {"on": False}


def _hook(event, args):
    if _AUDIT["on"] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        _OPENED.append(os.fsdecode(args[0]))


def test_t_eval_1_bc_train_only_evaluation_of_a_dv3_checkpoint_opens_no_h_proxy_file(runs, tmp_path, monkeypatch):
    import inspect
    if "weights_only" not in inspect.signature(torch.load).parameters:        # torch < 1.13
        real = torch.load
        monkeypatch.setattr(torch, "load", lambda *a, weights_only=None, **k: real(*a, **k))
    import eval_bc_train_only as EB
    sys.addaudithook(_hook)
    had_final = "rssm.final_eval" in sys.modules
    out = tmp_path / "bc.json"
    _OPENED.clear()
    _AUDIT["on"] = True
    try:
        with redirect_stdout(io.StringIO()):
            EB.main(["--ckpt", str(runs["full"] / "dreamer_actor_step160.pt"), "--endpoint", "primary",
                     "--num-episodes", "2", "--num-envs", "2", "--horizon", "20", "--out-json", str(out), "--cpu"])
    finally:
        _AUDIT["on"] = False
    res = json.load(open(out))
    assert set(res["conditions"]) == {"bc_train|P0", "bc_train|P1"}
    assert res["checkpoint"]["variant"] == "dv3" and res["checkpoint"]["step"] == 160
    low = [p.replace("\\", "/").lower() for p in _OPENED]
    assert not any(k in p for p in low for k in ("h_proxy", "hproxy", "heldout", "held_out"))
    assert any(p.endswith(os.path.basename(BC).lower()) for p in low)              # the pinned BC_train was read
    assert had_final or "rssm.final_eval" not in sys.modules


def test_t_eval_1_old_checkpoints_are_refused_without_calling_dv3(tmp_path, monkeypatch):
    """Checkpoints of the earlier generic world model (no arch_family) are refused by rssm.eval's dispatch
    (rssm.dv3 is never called for them)."""
    from rssm import eval as E
    import rssm.dv3.state as S

    def boom(*a, **k):
        raise AssertionError("rssm.dv3 must not be used for an old checkpoint")
    for name in ("load_wm_v3", "load_actor_v3", "RSSMACActorV3"):
        monkeypatch.setattr(S, name, boom)
    ac = {"actor": {}, "arch_version": "2026-10-25.2", "wm_path": str(tmp_path / "dreamer_wm_step1.pt"),
          "variant": "wm"}
    with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
        E.load_wm(ac, torch.device("cpu"), ac_path=str(tmp_path / "dreamer_actor_step1.pt"))
    old_wm = torch.nn.Linear(1, 1)                                   # no arch_family
    with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
        E.load_actor(str(tmp_path / "dreamer_actor_step1.pt"), old_wm, torch.device("cpu"))
    with pytest.raises(SystemExit, match="removed on 12 Nov 2026"):
        E.RSSMACActor(rssm=old_wm, actor=None, num_envs=2, device=torch.device("cpu"))
    assert E.DV3_ARCH_FAMILY == ARCH_FAMILY


# The argument names recorded by the reference WM training run (config.json "args", trainer commit 4937c48).
STAGE9_ARG_NAMES = {
    "allow_unselected_partner", "batch_length", "batch_size", "cpu", "env_horizon", "eval_envs", "eval_episodes",
    "eval_every", "layout", "log_every", "num_envs", "obs_encoding", "out_dir", "partner_model", "partner_type", "preset",
    "replay_capacity", "resume", "resume_every", "reward_shaping", "save_every", "seed", "self_play_horizon",
    "shaping_horizon", "shaping_schedule", "shaping_window", "stop_at_env_steps", "total_env_steps", "train_ego_seat",
    "train_ratio"}


def test_removed_options_are_refused_and_recorded_arguments_are_stage9s(runs, tmp_path):
    """Removed trainer options (DV3 self-play, ego oversampling, actor-critic rows) are refused: a self-play horizon
    is refused and the oversampling / actor-critic-row flags are unknown, before anything is created; the recorded
    arguments (config.json, checkpoints, resume.pt) have exactly the reference run's names, and the trainer version is
    the reference one; a resume.pt that records ego_oversample_rows or ac_rows is refused."""
    for extra, msg in ((["--self-play-horizon", "40", "120"], "removed on 12 Nov 2026"),
                       (["--ego-oversample-rows", "1"], "unrecognized arguments"),
                       (["--ego-oversample-min-events", "1"], "unrecognized arguments"),
                       (["--ac-rows", "1"], "unrecognized arguments")):
        r = run("--out-dir", str(runs["full"].parent / "refused"), *extra, check=False)
        assert r.returncode != 0 and msg in r.stdout + r.stderr, extra
        assert not (runs["full"].parent / "refused").exists()
    rec = json.load(open(runs["full"] / "config.json"))
    assert set(rec["args"]) == STAGE9_ARG_NAMES and rec["args"]["self_play_horizon"] is None
    assert rec["trainer_version"] == TR.TRAINER_VERSION == "2026-11-07.1"
    for ck in sorted(runs["full"].glob("dreamer*_step*.pt")):
        c = torch_load(str(ck))
        assert set(c["args"]) == STAGE9_ARG_NAMES and c["trainer_version"] == "2026-11-07.1", ck.name
    keys = torch_load(str(runs["stopped"] / "resume.pt"))["args"]
    assert set(keys) == STAGE9_ARG_NAMES - set(TR.RESUME_FREE_ARGS)
    cfg = rec["config"]
    assert "ego_oversample" not in cfg and "actor_critic_rows" not in cfg
    stopped = tmp_path / "stopped"                                     # own stopped run (other tests resume theirs)
    run("--out-dir", str(stopped), "--stop-at-env-steps", "40")
    for k in ("ego_oversample_rows", "ac_rows"):                     # a resume.pt recording a removed option
        d = tmp_path / k
        shutil.copytree(stopped, d)
        res = torch_load(str(d / "resume.pt"))
        res["args"] = {**res["args"], "out_dir": str(d), k: 8}
        torch.save(res, d / "resume.pt")
        r = run("--out-dir", str(d), "--resume", check=False)
        assert r.returncode != 0 and "different settings" in r.stdout + r.stderr and k in r.stdout + r.stderr, k
