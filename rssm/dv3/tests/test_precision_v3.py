"""Strict float32, TF32 disabled, for the dv3 training and evaluation paths including resumed runs. CPU tests: the
flags are process-global settings that torch keeps on any machine; they change GPU arithmetic only (GPU checks are not
part of this suite).

T-PREC-1  apply_strict_float32() from permissive flags sets all three (cuda.matmul.allow_tf32 False, cudnn.allow_tf32
          False, float32_matmul_precision "highest") and returns the read-back record; check_strict_float32() passes,
          and raises after any one is changed. Under TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 (fresh process) it refuses
          exactly when torch cannot be made strict (torch 1.12) and is strict otherwise (torch 2.5.1).
T-PREC-2  a tiny CPU run of rssm.dv3.train.main, started with permissive flags, ends with strict flags; config.json and
          every checkpoint (including resume.pt) record config['precision'] = PRECISION_CONFIG, and config.json the
          read-back flags. A change of the flags after the start is caught before the first update, and one made
          during training at the next checkpoint or resume point. The launcher's record check (dv3_verify) reports a
          run that recorded other precision settings.
T-PREC-3  resume: interrupted, then resumed in a fresh process started with permissive flags: strict again, and the
          resumed run is bit-identical on the CPU to an uninterrupted one (T-CK-2's comparison). A resume.pt recorded
          under other precision settings (e.g. a plain "float32" record) is refused.
T-PREC-4  the dv3 loaders and evaluation adapter (rssm.dv3.state.load_wm_v3, load_actor_v3, RSSMACActorV3; through
          rssm.eval's dispatch and scripts/eval_bc_train_only.py) leave the flags strict from permissive.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from rssm.dv3 import precision as P                                     # noqa: E402
from rssm.dv3 import train as TR                                         # noqa: E402
from rssm.dv3.state import torch_load                                    # noqa: E402
from rssm.partners import selected_bc_train_path                         # noqa: E402

BC = selected_bc_train_path("cramped_room")
TINY = ["--layout", "cramped_room", "--partner-type", "carroll_bc", "--partner-model", BC, "--preset", "tiny",
        "--total-env-steps", "160", "--train-ratio", "16", "--replay-capacity", "400", "--num-envs", "2",
        "--env-horizon", "20", "--batch-size", "2", "--batch-length", "8", "--log-every", "40", "--eval-every", "80",
        "--eval-episodes", "2", "--eval-envs", "2", "--save-every", "80", "--resume-every", "40", "--cpu",
        "--train-ego-seat", "carroll", "--seed", "3"]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
ENV.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
STRICT = {"cuda.matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}
# runs rssm.dv3.train.main in a fresh process after making every flag permissive; prints the flags afterwards
DRIVER = ("import json, sys, torch\n"
          "torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True\n"
          "torch.set_float32_matmul_precision('medium')\n"
          "from rssm.dv3 import train, precision\n"
          "before = precision.precision_record()\n"
          "train.main(sys.argv[1:])\n"
          "print('FLAGS ' + json.dumps({'before': before, 'after': precision.precision_record()}))\n")


def _flags():
    return {k: v for k, v in P.precision_record().items() if k != "env"}


def _permissive():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")
    assert _flags() == {"cuda.matmul.allow_tf32": True, "cudnn.allow_tf32": True, "float32_matmul_precision": "medium"}


@pytest.fixture(autouse=True)
def restore_flags():
    """Every test leaves the process's flags as it found them."""
    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.get_float32_matmul_precision())
    yield
    torch.backends.cuda.matmul.allow_tf32 = saved[0]
    torch.set_float32_matmul_precision(saved[2])            # last: it also sets matmul.allow_tf32 consistently
    torch.backends.cudnn.allow_tf32 = saved[1]


def _drive(*args, check=True):
    r = subprocess.run([sys.executable, "-B", "-c", DRIVER, *TINY, *args], cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8", env=ENV)
    if check:
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("FLAGS ")]
    return r, (json.loads(line[-1][6:]) if line else None)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("prec")
    full, split = d / "full", d / "split"
    r_full, f_full = _drive("--out-dir", str(full))
    r_stop, f_stop = _drive("--out-dir", str(split), "--stop-at-env-steps", "80")
    r_res, f_res = _drive("--out-dir", str(split), "--resume")
    return {"full": full, "split": split, "flags": {"full": f_full, "stop": f_stop, "resume": f_res},
            "stdout": {"full": r_full.stdout, "stop": r_stop.stdout, "resume": r_res.stdout}}


# ======================================================================================================== T-PREC-1
def test_t_prec_1_apply_sets_checks_and_records_strict_float32():
    assert P.STRICT_FLOAT32 == STRICT
    assert P.PRECISION_CONFIG == {"dtype": "float32", "tf32": "disabled", **STRICT}
    _permissive()
    with pytest.raises(RuntimeError, match="strict float32 required"):
        P.check_strict_float32()
    rec = P.apply_strict_float32()
    assert _flags() == STRICT and {k: rec[k] for k in STRICT} == STRICT
    assert set(rec["env"]) == {"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "NVIDIA_TF32_OVERRIDE"}
    assert P.check_strict_float32() == rec
    assert P.apply_strict_float32() == rec                                  # idempotent
    for flip in (lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", True),
                 lambda: setattr(torch.backends.cudnn, "allow_tf32", True),
                 lambda: torch.set_float32_matmul_precision("high"),
                 lambda: torch.set_float32_matmul_precision("medium")):
        P.apply_strict_float32()
        flip()
        with pytest.raises(RuntimeError, match="strict float32 required"):
            P.check_strict_float32()
    P.apply_strict_float32()
    torch.backends.cudnn.allow_tf32 = True                                  # one flag alone is caught too
    assert torch.backends.cuda.matmul.allow_tf32 is False
    with pytest.raises(RuntimeError, match="cudnn.allow_tf32"):
        P.check_strict_float32()


def test_t_prec_1_environment_override_is_refused_or_overridden_as_torch_allows():
    """TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 (fresh process). The override is visible before apply_strict_float32 in every
    torch version (matmul TF32 on). Then exactly one of two outcomes, each checked against torch's own state after an
    independent attempt to set "highest":
      - torch cannot be made strict (torch 1.12: the variable forces TF32 whatever the setting) -> REFUSED;
      - torch can (torch 2.5.1: the variable only sets the initial precision "high") -> APPLIED, the record is strict,
        torch itself reports TF32 off for matrix products, and the record names the variable."""
    code = ("import json, torch\n"
            "from rssm.dv3.precision import apply_strict_float32, precision_record\n"
            "before = precision_record()\n"
            "try:\n    rec = apply_strict_float32(); out = 'APPLIED'\n"
            "except RuntimeError as e:\n    rec = None; out = 'REFUSED ' + str(e)\n"
            "torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False\n"
            "print(json.dumps({'torch': torch.__version__, 'before': before, 'outcome': out, 'record': rec,\n"
            "                  'torch_can_be_strict': not torch.backends.cuda.matmul.allow_tf32}))\n")
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, capture_output=True, text=True,
                       env={**ENV, "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"})
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["before"]["cuda.matmul.allow_tf32"] is True                      # the override is in effect
    assert res["before"]["env"]["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] == "1"
    if res["torch_can_be_strict"]:
        assert res["outcome"] == "APPLIED", res
        assert {k: res["record"][k] for k in STRICT} == STRICT
        assert res["record"]["env"]["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] == "1"
    else:
        assert res["outcome"].startswith("REFUSED") and "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" in res["outcome"], res


# ======================================================================================================== T-PREC-2
def test_t_prec_2_training_applies_and_records_strict_float32(runs):
    f = runs["flags"]["full"]
    assert {k: f["before"][k] for k in STRICT} == {"cuda.matmul.allow_tf32": True, "cudnn.allow_tf32": True,
                                                   "float32_matmul_precision": "medium"}
    assert {k: f["after"][k] for k in STRICT} == STRICT
    assert "[dv3] precision: strict float32, TF32 disabled" in runs["stdout"]["full"]
    cfg = json.load(open(runs["full"] / "config.json"))
    assert cfg["config"]["precision"] == P.PRECISION_CONFIG
    assert {k: cfg["precision_applied"][k] for k in STRICT} == STRICT
    names = sorted(p.name for p in runs["full"].glob("dreamer_*step*.pt"))
    assert len(names) == 6                                                  # 3 kinds x steps 80, 160
    for name in names + (["resume.pt"] if (runs["full"] / "resume.pt").exists() else []):
        assert torch_load(str(runs["full"] / name))["config"]["precision"] == P.PRECISION_CONFIG, name
    assert torch_load(str(runs["split"] / "resume.pt"))["config"]["precision"] == P.PRECISION_CONFIG


def _in_process(tmp_path, monkeypatch, where):
    """rssm.dv3.train.main in this process with one flag made permissive after the start. 'build': once the modules
    are built, before the first update. 'checkpoint' / 'resume': at every update, with no monitoring evaluation (whose
    adapter would apply strict float32 again) and only that kind of save before the end of the run."""
    if where == "build":
        real = TR.build_modules

        def build(*a, **k):
            m = real(*a, **k)
            torch.backends.cudnn.allow_tf32 = True
            return m
        monkeypatch.setattr(TR, "build_modules", build)
        extra = []
    else:
        real = TR.combined_step

        def step(*a, **k):
            torch.backends.cudnn.allow_tf32 = True
            return real(*a, **k)
        monkeypatch.setattr(TR, "combined_step", step)
        extra = ["--eval-every", "1000"] + (["--resume-every", "0"] if where == "checkpoint" else
                                            ["--save-every", "1000"])
    argv = [a for a in TINY] + ["--out-dir", str(tmp_path / where)] + extra
    with redirect_stdout(io.StringIO()) as out, pytest.raises(RuntimeError, match="strict float32 required"):
        TR.main(argv)
    return out.getvalue()


def test_t_prec_2_a_flag_changed_after_the_start_is_caught_before_the_first_update(tmp_path, monkeypatch):
    out = _in_process(tmp_path, monkeypatch, "build")
    assert "starting online training" not in out
    assert not list((tmp_path / "build").glob("dreamer_*step*.pt"))


@pytest.mark.parametrize("where", ["checkpoint", "resume"])
def test_t_prec_2_a_flag_changed_during_training_is_caught_at_the_next_save(tmp_path, monkeypatch, where):
    out = _in_process(tmp_path, monkeypatch, where)
    assert "starting online training" in out and "saved checkpoint" not in out and "resume checkpoint" not in out
    assert not list((tmp_path / where).glob("dreamer_*step*.pt"))
    assert not (tmp_path / where / "resume.pt").exists()


def test_t_prec_2_launcher_verification_checks_the_recorded_precision(runs, tmp_path):
    """run_carroll_experiment.dv3_verify (the launcher's record check, used by the dv3 smoke-run check) reports a
    run whose config.json records other precision settings, or whose read-back flags were not strict."""
    import shutil
    import run_carroll_experiment as rce
    d = tmp_path / "copy"
    shutil.copytree(runs["full"], d, ignore=shutil.ignore_patterns("*.pt", "*.npz"))
    # the WM arm dv3bcteamann1m; only the precision problems are compared
    base = rce.dv3_verify(str(d), "cramped_room", "dv3bcteamann1m", expect_cuda=False, smoke=True)
    assert not any("precision" in p for p in base)
    cfg = json.load(open(d / "config.json"))
    for change in ({"config": {**cfg["config"], "precision": "float32"}},
                   {"precision_applied": {**cfg["precision_applied"], "cudnn.allow_tf32": True}}):
        json.dump({**cfg, **change}, open(d / "config.json", "w"))
        probs = rce.dv3_verify(str(d), "cramped_room", "dv3bcteamann1m", expect_cuda=False, smoke=True)
        new = [p for p in probs if p not in base]
        assert len(new) == 1 and "precision" in new[0], new


# ======================================================================================================== T-PREC-3
def test_t_prec_3_resume_applies_strict_float32_and_stays_bit_identical(runs):
    from rssm.dv3.tests.test_resume_v3 import _rows, _tensors
    for k in ("stop", "resume"):
        f = runs["flags"][k]
        assert f["before"]["cudnn.allow_tf32"] is True and {x: f["after"][x] for x in STRICT} == STRICT, k
    assert "resumed from" in runs["stdout"]["resume"] and "env_steps=80" in runs["stdout"]["resume"]
    assert "[dv3] precision: strict float32, TF32 disabled" in runs["stdout"]["resume"]
    full, split = runs["full"], runs["split"]
    for name, key in (("dreamer_step160.pt", "modules"), ("dreamer_wm_step160.pt", "model"),
                      ("dreamer_actor_step160.pt", "actor")):
        a, b = _tensors(torch_load(str(full / name))[key]), _tensors(torch_load(str(split / name))[key])
        assert a.keys() == b.keys() and len(a) > 10
        assert all(torch.equal(a[k], b[k]) for k in a), name
    for f in ("train_metrics.csv", "eval_log.csv", "episode_log.csv"):
        assert _rows(full / f) == _rows(split / f) and len(_rows(full / f)) >= 2, f


def test_t_prec_3_a_resume_file_recorded_under_other_precision_settings_is_refused(runs, tmp_path):
    import shutil
    d = tmp_path / "other"
    _drive("--out-dir", str(d), "--stop-at-env-steps", "40")
    res = torch_load(str(d / "resume.pt"))
    assert res["config"]["precision"] == P.PRECISION_CONFIG
    backup = tmp_path / "backup"
    shutil.copytree(d, backup)
    for other in ("float32", {**P.PRECISION_CONFIG, "cudnn.allow_tf32": True}):
        shutil.rmtree(d)
        shutil.copytree(backup, d)
        res["config"] = {**res["config"], "precision": other}            # e.g. a plain "float32" record
        torch.save(res, d / "resume.pt")
        r, _ = _drive("--out-dir", str(d), "--resume", check=False)
        assert r.returncode != 0 and "configuration differs" in r.stdout + r.stderr, other
        assert not (d / "run_complete.json").exists()


# ======================================================================================================== T-PREC-4
def test_t_prec_4_dv3_loaders_and_adapter_apply_strict_float32(runs):
    from rssm import eval as E
    import rssm.dv3.state as S
    path = str(runs["full"] / "dreamer_actor_step160.pt")
    ac = torch_load(path)
    cpu = torch.device("cpu")
    with redirect_stdout(io.StringIO()):
        _permissive()
        wm, _ = S.load_wm_v3(ac, cpu, ac_path=path)
        assert _flags() == STRICT
        _permissive()
        actor, _ = S.load_actor_v3(path, wm, cpu)
        assert _flags() == STRICT
        _permissive()
        S.RSSMACActorV3(wm, actor, num_envs=2, device=cpu)
        assert _flags() == STRICT
        for call in (lambda: E.load_wm(ac, cpu, ac_path=path), lambda: E.load_actor(path, wm, cpu),
                     lambda: E.RSSMACActor(rssm=wm, actor=actor, num_envs=2, device=cpu)):
            _permissive()
            call()                                                      # rssm.eval's dispatch by arch_family
            assert _flags() == STRICT


def test_t_prec_4_bc_train_only_evaluation_of_a_dv3_checkpoint_runs_strict(runs, tmp_path, monkeypatch):
    import inspect
    if "weights_only" not in inspect.signature(torch.load).parameters:        # torch < 1.13
        real = torch.load
        monkeypatch.setattr(torch, "load", lambda *a, weights_only=None, **k: real(*a, **k))
    import eval_bc_train_only as EB
    seen = []
    import rssm.eval as E
    real_eval = E.evaluate

    def spy(*a, **k):                                                   # the flags while the games are played
        seen.append(_flags())
        return real_eval(*a, **k)
    monkeypatch.setattr(E, "evaluate", spy)
    if hasattr(EB, "evaluate"):
        monkeypatch.setattr(EB, "evaluate", spy)
    _permissive()
    with redirect_stdout(io.StringIO()):
        EB.main(["--ckpt", str(runs["full"] / "dreamer_actor_step160.pt"), "--endpoint", "primary",
                 "--num-episodes", "2", "--num-envs", "2", "--horizon", "20", "--out-json", str(tmp_path / "bc.json"),
                 "--cpu"])
    assert seen and all(s == STRICT for s in seen) and _flags() == STRICT

