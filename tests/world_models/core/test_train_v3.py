"""Tests of the trainer's update and configuration.

T-OPT-2   the learning rate of update k (lr_at) equals DreamerV3's own schedule object (_make_opt with configs.yaml
          opt: linear 0 -> 4e-5 over 1,000 updates, then constant), bitwise in float32, at the golden's 1,100 steps and
          at its probe steps 0, 1, 2, 500, 999, 1000, 1001, 5000; the first update has lr exactly 0.
T-OPT-1   the trainer's optimiser is world_models/core/optimizers.py, unchanged (agc_clip_ 0.3 / pmin 1e-3, LaProp beta1 0.9, beta2
          0.999, eps 1e-20, wd 0), and it reproduces the golden optax chain: updates <= 2e-5 and parameters <= 1e-6
          relative per step over 10 steps (optimizer) and 1,100 steps with the trainer's own schedule (optimizer_long).
          Numerical compatibility within these tolerances, not bitwise equivalence (optax computes 1 - beta^t in
          float32, optimizers.py in float64).
T-SCH-1   world_models.core.train_common.ReplayRatioScheduler (reused unchanged) gives exactly the update steps and repeat
          counts of elements.when.Ratio over 1,000,000 steps for train ratios 32 / 64 / 128 with batch 16 x 64 and step
          increments 1 and 8 (golden ratio.npz, compared through SHA-256 digests: ratio_digest.json).
T-CFG-1   the resolved configuration equals DreamerV3's configs.yaml (e3f0224) except the documented deviations
          (no continue head, partner head, strict float32 with TF32 disabled; the replay capacity and the train ratio
          are supplied by the launcher: the trainer has no default for either).
T-PERF-2  combined_step contains no host synchronisation (static scan: no .item(), .cpu(), .numpy(), .tolist(), float(),
          int(), bool(), print()); the remaining synchronisations inside reused, unchanged code are exactly the
          documented ones (agc_clip_ .item(), SlowCritic.update int(count), Normalize.update isfinite check).
T-CK-1    every training state (world model, actor, critic, slow critic, normalisers, optimiser) survives a save / load
          round trip exactly, and the restored modules take the identical next update.
T-NUM-1   (in-process part) 200 consecutive updates on collected data keep every loss, metric and gradient finite;
          the latent distributions respect the 1% unimix floor, also for extreme logits. A longer CPU smoke run
          (2,000 updates) is not part of this suite.
Also: the replay context (carry from the stored entry of position 0; prevact[t] = action stored at t - 1; obs and
action of the context step otherwise unused), the write-back of exactly positions 1..T, the slow critic updated after
the optimiser step, one optimiser step per update, and update 0 leaving every parameter unchanged (lr 0).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
import sys
import textwrap

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)

from tests.world_models.core import goldens as G  # noqa: E402
from world_models.core import heads as H  # noqa: E402
from world_models.core import training as TR  # noqa: E402
from world_models.core.rssm import ARCH_FAMILY, ARCH_VERSION, SIZE12M             # noqa: E402

CPU = torch.device("cpu")
GOLDEN = G.GOLDEN_DIR
KEYS = ["a/kernel", "a/bias", "b/kernel", "n/scale"]
LAYOUT = "cramped_room"


# ============================================================================================== schedule, optimiser
def test_t_opt_2_lr_equals_dv3_schedule_object_bitwise():
    d = G.load("optimizer_long")
    lr = d["out.lr"]
    mine = np.array([TR.lr_at(i) for i in range(len(lr))], np.float32)
    assert mine.view(np.uint32).tolist() == lr.view(np.uint32).tolist()
    o = G.load("optimizer")
    probe = np.array([TR.lr_at(int(s)) for s in o["out.schedule_steps"]], np.float32)
    assert probe.view(np.uint32).tolist() == o["out.schedule_lr_warmup1000"].view(np.uint32).tolist()
    assert TR.lr_at(0) == 0.0 and TR.lr_at(1000) == TR.lr_at(10**7) == float(np.float32(4e-5))
    assert TR.OPT["warmup"] == 1000 and TR.OPT["lr"] == 4e-5 and TR.OPT["schedule"] == "const"


def _opt_run(p0, grads, lrs, gold_u, gold_p):
    from world_models.core import optimizers as O
    T = lambda a: torch.tensor(np.asarray(a, np.float64).tolist(), dtype=torch.float32)
    ps = [torch.nn.Parameter(T(p0[k])) for k in KEYS]
    opt = O.LaProp(ps, lr=0.0, betas=(TR.OPT["beta1"], TR.OPT["beta2"]), eps=TR.OPT["eps"], weight_decay=TR.OPT["wd"])
    ue, pe = [], []
    for i in range(len(grads)):
        for p, k in zip(ps, KEYS):
            p.grad = T(grads[i][k])
        O.agc_clip_(ps, TR.OPT["agc"], TR.OPT["agc_pmin"])
        for g in opt.param_groups:
            g["lr"] = float(lrs[i])
        opt.step()
        U = np.concatenate([np.asarray((opt.state[p]["m"] / (1 - 0.9 ** opt.state[p]["step"]) * -float(lrs[i])).tolist(),
                                       np.float64).ravel() for p in ps])
        P = np.concatenate([np.asarray(p.detach().tolist(), np.float64).ravel() for p in ps])
        GU = np.concatenate([np.asarray(gold_u[i][k], np.float64).ravel() for k in KEYS])
        GP = np.concatenate([np.asarray(gold_p[i][k], np.float64).ravel() for k in KEYS])
        ue.append((0.0 if not np.abs(U).max() else np.inf) if not np.abs(GU).max()
                  else float(np.abs(U - GU).max() / np.abs(GU).max()))
        pe.append(float(np.abs(P - GP).max() / np.abs(GP).max()))
    return ue, pe


def test_t_opt_1_unchanged_optimiser_matches_the_optax_chain():
    from world_models.core import optimizers as O
    assert TR.LaProp is O.LaProp and TR.agc_clip_ is O.agc_clip_
    assert (TR.OPT["agc"], TR.OPT["agc_pmin"], TR.OPT["eps"], TR.OPT["beta1"], TR.OPT["beta2"], TR.OPT["wd"]) == \
        (0.3, 1e-3, 1e-20, 0.9, 0.999, 0.0)
    d = G.load("optimizer")
    ue, pe = _opt_run({k: d[f"in.params0.{k}"] for k in KEYS}, [{k: d[f"in.grad{i}.{k}"] for k in KEYS} for i in range(10)],
                      [4e-5 * min(i, 4) / 4 for i in range(10)],
                      [{k: d[f"out.update{i}.{k}"] for k in KEYS} for i in range(10)],
                      [{k: d[f"out.param{i}.{k}"] for k in KEYS} for i in range(10)])
    assert max(ue) <= 2e-5 and max(pe) <= 1e-6, (max(ue), max(pe))
    e = G.load("optimizer_long")
    n = e["out.lr"].shape[0]
    ue, pe = _opt_run({k: e[f"in.params0.{k}"] for k in KEYS}, [{k: e[f"in.grads.{k}"][i] for k in KEYS} for i in range(n)],
                      [TR.lr_at(i) for i in range(n)],                     # the trainer's schedule (T-OPT-2: = golden)
                      [{k: e[f"out.updates.{k}"][i] for k in KEYS} for i in range(n)],
                      [{k: e[f"out.params.{k}"][i] for k in KEYS} for i in range(n)])
    assert max(ue) <= 2e-5 and max(pe) <= 1e-6, (max(ue), max(pe))


def test_t_sch_1_scheduler_equals_elements_ratio_over_1m_steps():
    from world_models.core.train_common import ReplayRatioScheduler
    assert TR.ReplayRatioScheduler is ReplayRatioScheduler
    with open(os.path.join(GOLDEN, "ratio_digest.json"), encoding="utf-8") as f:
        rec = json.load(f)
    assert rec["source_sha256"] == G.manifest()["cases"]["ratio"]["sha256"]
    assert rec["batch_steps"] == 16 * 64 and rec["last_step"] == 1_000_000
    for k, c in rec["cases"].items():
        s = ReplayRatioScheduler(c["train_ratio"], 16, 64)
        st, rp = [], []
        for step in range(0, rec["last_step"] + 1, c["increment"]):
            n = s(step)
            if n:
                st.append(step)
                rp.append(n)
        st, rp = np.asarray(st, "<i8"), np.asarray(rp, "<i4")
        assert (len(st), int(rp.sum()), int(st[0]), int(st[-1])) == (c["n"], c["repeats_sum"], c["first_step"],
                                                                      c["last_step"]), k
        assert hashlib.sha256(st.tobytes()).hexdigest() == c["update_steps_sha256"], k
        assert hashlib.sha256(rp.tobytes()).hexdigest() == c["repeats_sha256"], k


# ===================================================================================================== configuration
class _Args:
    preset, replay_capacity, batch_size, batch_length, train_ratio = "dv3-12m-coop", 1000, 16, 64, 32.0


def test_t_cfg_1_configuration_equals_dv3_configs_yaml():
    """configs.yaml (e3f0224): loss_scales (line 86) with dyn 1.0 (not 0.5) and rep 0.1; rssm (size12m: deter 2048,
    hidden 256, stoch 32, classes 16, blocks 8, unimix 0.01, free nats 1); policy (outscale 0.01, no unimix, entropy
    3e-4); value / reward heads (outscale 0, 255 bins); opt (lr 4e-5, agc 0.3, eps 1e-20, beta2 0.999, warm-up 1000);
    slowvalue (0.02, every 1); imag_length 15, imag_last 0, horizon 333, contdisc True, replay_context 1, batch 16 x 64;
    retnorm perc 5 / 95, rate 0.01, limit 1; valnorm / advnorm none; ac_grads False, reward_grad and repval_grad True."""
    c = TR.run_config(_Args, (26, 5, 4), 6)
    assert c["loss_scales"] == {"rec": 1.0, "rew": 1.0, "dyn": 1.0, "rep": 0.1, "partner": 1.0, "policy": 1.0,
                                "value": 1.0, "repval": 0.3}
    assert c["imag_loss"] == dict(contdisc=True, slowtar=False, horizon=333, lam=0.95, actent=3e-4, slowreg=1.0)
    assert c["repl_loss"] == dict(slowtar=False, horizon=333, lam=0.95, slowreg=1.0)
    assert (c["horizon"], c["contdisc"], c["imag_length"], c["imag_last"], c["replay_context"]) == (333, True, 15, 0, 1)
    assert (c["ac_grads"], c["reward_grad"], c["repval_grad"], c["continue_head"]) == (False, True, True, False)
    assert c["opt"] == {"lr": 4e-5, "agc": 0.3, "agc_pmin": 1e-3, "eps": 1e-20, "beta1": 0.9, "beta2": 0.999,
                        "wd": 0.0, "warmup": 1000, "schedule": "const"}
    assert c["slowvalue"] == {"rate": 0.02, "every": 1}
    assert c["wm"]["rssm_kw"] == dict(SIZE12M) == dict(deter=2048, hidden=256, stoch=32, classes=16, blocks=8)
    assert c["wm"]["act_space"] == {"ego": 6, "partner": 6} and c["wm"]["obs_encoding"] == "modern26"
    assert c["retnorm"] == {"impl": "perc", "rate": 0.01, "perclo": 5.0, "perchi": 95.0, "limit": 1.0, "debias": False}
    assert c["valnorm"] == {"impl": "none"} and c["advnorm"] == {"impl": "none"}
    assert c["precision"] == {"dtype": "float32", "tf32": "disabled", "cuda.matmul.allow_tf32": False,
                              "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}      # strict float32
    assert (c["batch_size"], c["batch_length"]) == (16, 64)
    assert c["actor"]["outscale"] == 0.01 and c["actor"]["unimix"] == 0.0 and c["critic"]["outscale"] == 0.0
    # the built modules carry these values (not only the record)
    wm = TR.build_modules("tiny", (26, 5, 4), CPU).wm
    r = wm.rssm
    assert (r.unimix, r.free_nats, r.imglayers, r.obslayers, r.dynlayers, r.absolute) == (0.01, 1.0, 2, 1, 1, False)
    m = TR.build_modules("tiny", (26, 5, 4), CPU)
    assert (m.slow_critic.rate, m.slow_critic.every) == (0.02, 1)
    assert m.opt.defaults["betas"] == (0.9, 0.999) and m.opt.defaults["eps"] == 1e-20 and m.opt.defaults["weight_decay"] == 0
    assert len(m.params) == len({id(p) for p in m.params}) == len(list(m.wm.parameters())) + len(
        list(m.actor.parameters())) + len(list(m.critic.parameters()))
    assert not any(p.requires_grad for p in m.slow_critic.parameters())
    assert not {id(p) for p in m.slow_critic.parameters()} & {id(p) for p in m.params}
    # the trainer has no default for the replay capacity and the train ratio: the launcher supplies them
    act = {a.dest: a for a in TR.build_parser()._actions}
    assert act["train_ratio"].required and act["replay_capacity"].required and act["total_env_steps"].required
    assert act["obs_encoding"].choices == ["modern26"] and act["preset"].default == "dv3-12m-coop"
    assert (act["batch_size"].default, act["batch_length"].default, act["num_envs"].default) == (16, 64, 16)


# ======================================================================================================== static scan
SYNC_ATTRS = {"item", "cpu", "numpy", "tolist"}
SYNC_CALLS = {"float", "int", "bool", "print"}


def _host_syncs(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and f.attr in SYNC_ATTRS:
                found.append(f".{f.attr}()")
            if isinstance(f, ast.Name) and f.id in SYNC_CALLS:
                found.append(f"{f.id}()")
    return found


def test_t_perf_2_combined_step_has_no_host_synchronisation():
    assert _host_syncs(TR.combined_step) == []
    # control: the scan finds what it looks for
    assert sorted(_host_syncs(TR.write_back)) == [".cpu()", ".cpu()", ".numpy()", ".numpy()"]
    # the residual synchronisations inside reused, unchanged code (documented)
    from world_models.core import normalize
    from world_models.core import optimizers
    assert sorted(_host_syncs(optimizers.agc_clip_)) == [".item()", "float()"]
    assert _host_syncs(H.SlowCritic.update) == ["int()"]
    src = inspect.getsource(normalize.Normalize.update)
    assert "if not torch.isfinite(x).all():" in src


# ===================================================================================================== data helpers
@pytest.fixture(scope="module")
def collected():
    """A short real collection: 2 envs, 20-step episodes, the tiny preset's policy, the pinned BC_train partner."""
    from partners.loading import make_partner, selected_bc_train_path
    from world_models.core.collector import CollectorV3, make_replay_for
    from world_models.core.state import PolicyV3
    torch.manual_seed(3)
    m = TR.build_modules("tiny", (26, 5, 4), CPU)
    partner = make_partner("carroll_bc", selected_bc_train_path(LAYOUT), layout=LAYOUT, num_envs=2, seed=3,
                           device=CPU, purpose="train")
    col = CollectorV3(LAYOUT, partner, PolicyV3(m.wm, m.actor, 2, CPU), 2, 20, ego_seat_mode="carroll", seat_seed=3)
    rp = make_replay_for(col, capacity=1000, batch_length=8, deter=m.wm.rssm.deter, stoch=m.wm.rssm.stoch, seed=5)
    for _ in range(60):                       # 3 episodes per env, 63 stored steps per stream
        col.step(rp)
    return m, rp


def _batch(rp, seed=0, B=3):
    st = rp.rng.bit_generator.state
    rp.rng = np.random.default_rng(seed)
    b = rp.sample(B, mode="report")               # uniform windows; the online queue is untouched
    rp.rng.bit_generator.state = st
    return b


def _step(m, b, lr, seed=11, coef=0.5):
    torch.manual_seed(seed)
    return TR.combined_step(m, TR.batch_to_device(b, coef, CPU), lr)


def _params(m):
    return [p.detach().clone() for p in m.params]


# ================================================================================================ update semantics
def test_update_zero_has_lr_zero_and_changes_no_parameter(collected):
    m0, rp = collected
    m = copy.deepcopy(m0)
    before = _params(m)
    slow_before = [p.clone() for p in m.slow_critic.parameters()]
    out = _step(m, _batch(rp), TR.lr_at(0))
    assert all(torch.equal(a, b) for a, b in zip(before, _params(m)))
    # slow = 0.02 * critic + 0.98 * slow with the (unchanged) critic: equal to it up to float32 rounding
    for s0, c, s1 in zip(slow_before, m.critic.parameters(), m.slow_critic.parameters()):
        assert torch.equal(s1, 0.02 * c.detach() + (1 - 0.02) * s0) and torch.allclose(s1, s0, rtol=1e-6, atol=0)
    assert all(m.opt.state[p]["step"] == 1 for p in m.params if p in m.opt.state)
    assert int(m.slow_critic.count) == 1
    assert set(out["entries"]) == {"deter", "stoch"} and out["entries"]["deter"].dtype == torch.float16


def test_one_optimiser_step_per_update_and_slow_critic_after_the_step(collected):
    m0, rp = collected
    m = copy.deepcopy(m0)
    for k in range(3):
        crit_before = [p.detach().clone() for p in m.critic.parameters()]
        slow_before = [p.detach().clone() for p in m.slow_critic.parameters()]
        _step(m, _batch(rp, k), TR.lr_at(k + 1000))                    # full lr: the critic moves
        crit_after = [p.detach() for p in m.critic.parameters()]
        assert any(not torch.equal(a, b) for a, b in zip(crit_before, crit_after))
        for s0, c1, s1 in zip(slow_before, crit_after, m.slow_critic.parameters()):
            assert torch.equal(s1, 0.02 * c1 + (1 - 0.02) * s0)        # the updated critic, not the old one
        assert m.opt.param_groups[0]["lr"] == TR.lr_at(k + 1000)
    assert all(m.opt.state[p]["step"] == 3 for p in m.params if p in m.opt.state)


def test_replay_context_carry_and_prevact_alignment(collected):
    """The stored entry of position 0 is the start carry; its observation, reward and flags are not trained on; the
    action stored at t - 1 is prevact[t]; the action stored at the last position is never an input (only the partner
    action there is a target)."""
    m0, rp = collected
    b = _batch(rp, 7)
    b["is_first"][:, 1:] = False                               # no reset inside the window: every input matters
    b["is_last"][:] = False
    b["act_valid"][:] = True
    loss = lambda bb: float(_step(copy.deepcopy(m0), bb, 0.0)["metrics"]["wm/total"])
    base = loss(b)
    same = copy.deepcopy(b)
    same["obs"][:, 0] = 3 - same["obs"][:, 0] % 2                  # context observation: unused
    same["sparse"][:, 0] += 5.0
    same["ego_action"][:, -1] = (same["ego_action"][:, -1] + 1) % 6  # last action: never an input
    assert loss(same) == base
    for key, sl in (("deter", (slice(None), 0)), ("ego_action", (slice(None), 0)), ("partner_action", (slice(None), 3))):
        d = copy.deepcopy(b)
        if key == "deter":
            d["deter"][sl] = np.float16(0.5) - d["deter"][sl]
        else:
            d[key][sl] = (d[key][sl] + 1) % 6
        assert loss(d) != base, key


def test_write_back_of_exactly_positions_1_to_T(collected):
    m0, rp0 = collected
    m, rp = copy.deepcopy(m0), copy.deepcopy(rp0)
    b = _batch(rp, 9, B=4)
    out = _step(m, b, 0.0)
    before = {k: rp.data[k].copy() for k in ("deter", "stoch")}
    assert TR.write_back(rp, b, out) == 4 * 8
    g = rp.gather(b["env"], b["stepid"])
    # positions 1..T hold the training posterior (of the LAST window that wrote a step, as DV3's update order)
    last = {}
    for i in range(4):
        for t in range(1, 9):
            last[(int(b["env"][i]), int(b["stepid"][i, t]))] = (i, t - 1)
    for (e, s), (i, t) in last.items():
        assert np.array_equal(rp.data["deter"][e, s % rp.cap], out["entries"]["deter"][i, t].numpy())
        assert np.array_equal(rp.data["stoch"][e, s % rp.cap], out["entries"]["stoch"][i, t].numpy())
    written = set(last)
    for e in range(rp.num_envs):
        for s in range(int(rp.oldest()[e]), int(rp.added[e])):
            if (e, s) not in written:
                assert np.array_equal(rp.data["deter"][e, s % rp.cap], before["deter"][e, s % rp.cap])
    assert g["deter"].shape == (4, 9, m.wm.rssm.deter)


def test_agc_then_laprop_once_per_update(collected, monkeypatch):
    """agc_clip_ (0.3, pmin 1e-3) on every optimised parameter's gradient of the summed loss, once per update, before
    the optimiser step (DV3 chain: clip_by_agc -> scale_by_rms -> scale_by_momentum -> learning rate)."""
    m0, rp = collected
    m = copy.deepcopy(m0)
    calls = []
    real = TR.agc_clip_

    def rec(params, clip, pmin):
        params = list(params)
        calls.append((len(params), clip, pmin, all(p.grad is not None for p in params),
                      [m.opt.state[p].get("step", 0) if p in m.opt.state else 0 for p in params[:1]][0]))
        return real(params, clip=clip, pmin=pmin)
    monkeypatch.setattr(TR, "agc_clip_", rec)
    for k in range(2):
        _step(m, _batch(rp, 40 + k), TR.lr_at(1000))
    assert calls == [(len(m.params), 0.3, 1e-3, True, 0), (len(m.params), 0.3, 1e-3, True, 1)]


def test_batch_reward_is_sparse_plus_coef_times_shaped(collected):
    _, rp = collected
    b = _batch(rp, 50)
    b["shaped"] = b["shaped"] + 1.0                             # every step has a shaped part
    for coef in (1.0, 0.25, 0.0):
        r = TR.batch_to_device(b, coef, CPU)["reward"].numpy()
        assert np.array_equal(r, (b["sparse"] + np.float32(coef) * b["shaped"]).astype(np.float32))


def test_metrics_stay_on_the_device_and_compose_the_loss(collected):
    m0, rp = collected
    out = _step(copy.deepcopy(m0), _batch(rp, 2), 0.0)
    mets = out["metrics"]
    assert all(torch.is_tensor(v) and v.dim() == 0 for v in mets.values())
    tot = mets["wm/total"] + mets["ac/total"]
    assert torch.allclose(mets["loss/total"], tot, rtol=1e-6, atol=1e-6)
    wm = sum(TR.WM_LOSS_SCALES[k] * mets[f"wm/{k}"] for k in ("rec", "rew", "dyn", "rep", "partner"))
    assert torch.allclose(mets["wm/total"], wm, rtol=1e-6, atol=1e-6)
    ac = mets["ac/policy"] + mets["ac/value"] + 0.3 * mets["ac/repval"]
    assert torch.allclose(mets["ac/total"], ac, rtol=1e-6, atol=1e-6)
    assert float(mets["finite/loss"]) == 1.0 and float(mets["finite/grads"]) == 1.0


# =========================================================================================================== T-CK-1
def test_t_ck_1_training_state_round_trip_is_exact(collected, tmp_path):
    m0, rp = collected
    m = copy.deepcopy(m0)
    for k in range(3):
        _step(m, _batch(rp, 20 + k), TR.lr_at(k + 1))
    path = tmp_path / "state.pt"
    torch.save(m.state_dict(), path)
    from world_models.core.state import torch_load
    torch.manual_seed(99)                                      # a different initialisation, then load
    n = TR.build_modules("tiny", (26, 5, 4), CPU)
    n.load_state_dict(torch_load(str(path), "cpu"))
    for k, (a, b) in enumerate(zip(m.state_dict().items(), n.state_dict().items())):
        if a[0] == "opt":
            continue
        for (ka, va), (kb, vb) in zip(a[1].items(), b[1].items()):
            assert ka == kb and torch.equal(va, vb), (a[0], ka)
    for p, q in zip(m.params, n.params):
        sa, sb = m.opt.state[p], n.opt.state[q]
        assert sa["step"] == sb["step"] and torch.equal(sa["m"], sb["m"]) and torch.equal(sa["v"], sb["v"])
    oa, ob = _step(m, _batch(rp, 30), TR.lr_at(4)), _step(n, _batch(rp, 30), TR.lr_at(4))
    assert all(torch.equal(oa["metrics"][k], ob["metrics"][k]) for k in oa["metrics"])
    assert all(torch.equal(p, q) for p, q in zip(m.params, n.params))
    assert all(torch.equal(p, q) for p, q in zip(m.slow_critic.parameters(), n.slow_critic.parameters()))


# ========================================================================================================== T-NUM-1
def test_t_num_1_two_hundred_updates_stay_finite_and_respect_the_unimix_floor(collected):
    m0, rp0 = collected
    m, rp = copy.deepcopy(m0), copy.deepcopy(rp0)
    torch.manual_seed(4)
    ok = torch.ones(())
    for k in range(200):
        b = rp.sample(2)
        out = TR.combined_step(m, TR.batch_to_device(b, 1.0, CPU), TR.lr_at(k + 990))   # through the warm-up's end
        TR.write_back(rp, b, out)
        ok = ok * torch.stack([torch.isfinite(v).all() for v in out["metrics"].values()]).all()
    assert bool(ok) and all(torch.isfinite(p).all() for p in m.params)
    # unimix floor: every class of the prior and posterior keeps probability >= 0.01 / classes
    r = m.wm.rssm
    b = TR.batch_to_device(rp.sample(2, mode="report"), 1.0, CPU)
    with torch.no_grad():
        tokens = m.wm.encode(b["obs"])
        carry = r.carry_from_entry(b["deter"][:, 0], b["stoch"][:, 0])
        _, _, feat = r.observe(carry, tokens[:, 1:], {"ego": b["ego_action"][:, :-1],
                                                      "partner": b["partner_action"][:, :-1]}, b["is_first"][:, 1:])
        for logit in (feat["logit"], r.prior(feat["deter"]), torch.tensor([[[1e4] + [-1e4] * (r.classes - 1)]])):
            p = torch.softmax(r.dist(logit).output.dist.logits, -1)
            assert float(p.min()) >= 0.01 / r.classes * (1 - 1e-5)


# ========================================================================================================== T-CK-3/4
def test_t_ck_3_dv3_code_refuses_old_checkpoints():
    from world_models.core.state import check_dv3_ckpt
    dv3 = {"arch_family": ARCH_FAMILY, "arch_version": ARCH_VERSION}
    OLD = "2026-10-25.2"                                       # the earlier generic world model's last architecture version
    for old in ({"arch_version": OLD, "variant": "wm"}, {"arch_family": "dv3", "arch_version": OLD},
                {"arch_family": "other", "arch_version": ARCH_VERSION}, {}):
        with pytest.raises(SystemExit):
            check_dv3_ckpt(old, "old.pt")
    check_dv3_ckpt(dv3)                                        # its own family and version: accepted
