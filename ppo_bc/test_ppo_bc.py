"""Tests for the PPO_BC re-implementation (ppo_bc/)."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from ppo_bc.model import CarrollPPONet, TFAdam, clip_by_global_norm_, neglogp_entropy   # noqa: E402
from ppo_bc import train as TR                                                       # noqa: E402
from carroll.seats import carroll_seat_sequence                                      # noqa: E402
from carroll import schedules as S                                                   # noqa: E402

TINY = ["--layout", "cramped_room", "--seed", "3", "--device", "cpu", "--num-envs", "2",
        "--total-env-steps", "3200", "--minibatches", "2", "--shaping-horizon", "1600",
        "--sp-horizon", "800", "2400", "--eval-every", "2", "--eval-episodes", "2", "--eval-envs", "2",
        "--save-every", "2", "--resume-every", "1"]


def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- network / optimiser
def test_network_matches_carroll_conv_and_mlp():
    """Same layer shapes as Carroll's released cramped_room PPO_BC model (42,199 policy parameters;
    the export also lists a 2-value flatten shape constant) + 65 value-head parameters, leaky-ReLU slope 0.2, baselines head initialisation."""
    torch.manual_seed(0)
    net = CarrollPPONet(20, 5, 4, 6)
    shapes = [tuple(p.shape) for p in net.parameters()]
    assert shapes == [(25, 20, 5, 5), (25,), (25, 25, 3, 3), (25,), (25, 25, 3, 3), (25,),
                      (64, 150), (64,), (64, 64), (64,), (64, 64), (64,), (6, 64), (6,), (1, 64), (1,)]
    n_pi = sum(p.numel() for n, p in net.named_parameters() if not n.startswith("vf"))
    assert n_pi == 42199 and sum(p.numel() for p in net.vf.parameters()) == 65
    w = net.pi.weight.detach()
    assert torch.allclose(w @ w.T, 1e-4 * torch.eye(6), atol=1e-6)          # orthogonal rows, scale 0.01
    v = net.vf.weight.detach()
    assert torch.allclose((v ** 2).sum(), torch.tensor(1.0), atol=1e-5)
    x = torch.randn(3, 20, 5, 4)
    assert torch.allclose(torch.nn.functional.leaky_relu(-x, 0.2), torch.where(-x > 0, -x, -0.2 * x))
    logits, val = net(x)
    assert logits.shape == (3, 6) and val.shape == (3,)


def test_tf_adam_and_global_norm_clip():
    """tf.train.AdamOptimizer update rule (epsilon on the uncorrected sqrt(v)) and
    tf.clip_by_global_norm."""
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    opt = TFAdam([p], eps=1e-5)
    m = np.zeros(3); v = np.zeros(3); x = np.array([1.0, -2.0, 3.0])
    rng = np.random.default_rng(0)
    for t in range(1, 6):
        g = rng.normal(size=3)
        p.grad = torch.tensor(g, dtype=torch.float32)
        opt.step(1e-2)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        x = x - 1e-2 * np.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t) * m / (np.sqrt(v) + 1e-5)
        assert np.allclose(p.detach().numpy(), x, atol=1e-6)
    a = torch.nn.Parameter(torch.zeros(2)); b = torch.nn.Parameter(torch.zeros(1))
    a.grad = torch.tensor([3.0, 0.0]); b.grad = torch.tensor([4.0])
    assert clip_by_global_norm_([a, b], 0.1) == pytest.approx(5.0)
    assert torch.allclose(a.grad, torch.tensor([0.06, 0.0])) and torch.allclose(b.grad, torch.tensor([0.08]))
    a.grad = torch.tensor([0.03, 0.0]); b.grad = torch.tensor([0.04])
    clip_by_global_norm_([a, b], 0.1)
    assert torch.allclose(a.grad, torch.tensor([0.03, 0.0]))                    # below the norm: unchanged


# ----------------------------------------------------------------------------- GAE and loss
def test_gae_matches_baselines_runner():
    rng = np.random.default_rng(1)
    T, N = 7, 3
    r, v = rng.normal(size=(T, N)).astype(np.float32), rng.normal(size=(T, N)).astype(np.float32)
    d = (rng.random((T, N)) < 0.3).astype(np.float32)
    last_d, last_v = (rng.random(N) < 0.5).astype(np.float32), rng.normal(size=N).astype(np.float32)
    adv, ret = TR.gae(r, v, d, last_d, last_v, 0.99, 0.98)
    # independent transcription of runner.py:153-163
    ref = np.zeros_like(r); last = 0
    for t in reversed(range(T)):
        nn_ = 1.0 - (last_d if t == T - 1 else d[t + 1])
        nv = last_v if t == T - 1 else v[t + 1]
        delta = r[t] + 0.99 * nv * nn_ - v[t]
        ref[t] = last = delta + 0.99 * 0.98 * nn_ * last
    assert np.allclose(adv, ref) and np.allclose(ret, ref + v)
    # one full episode per iteration (Carroll's case): equals discounted GAE with a terminal end
    d2 = np.zeros((T, N), np.float32); d2[0] = 1
    adv2, _ = TR.gae(r, v, d2, np.ones(N, np.float32), last_v, 0.99, 0.98)
    delta = r + 0.99 * np.vstack([v[1:], np.zeros((1, N))]) - v
    ref2 = np.zeros_like(r); acc = np.zeros(N)
    for t in reversed(range(T)):
        acc = delta[t] + 0.99 * 0.98 * acc
        ref2[t] = acc
    assert np.allclose(adv2, ref2, atol=1e-6)


def test_ppo_loss_matches_baselines_model():
    torch.manual_seed(2)
    net = CarrollPPONet(20, 5, 4, 6)
    B = 16
    obs = torch.randn(B, 20, 5, 4); act = torch.randint(0, 6, (B,))
    with torch.no_grad():
        logits0, v0 = net(obs)
    old_nlp, _ = neglogp_entropy(logits0 + 0.3 * torch.randn(B, 6), act)
    old_v = v0 + 0.2 * torch.randn(B)
    ret = torch.randn(B) * 5
    loss, (pg, vf, ent, kl, cf, vcf) = TR.ppo_minibatch_loss(net, obs, act, ret, old_v, old_nlp, 0.05, 0.1, 0.5)
    # transcription of ppo2/model.py with numpy
    with torch.no_grad():
        lg, vp = net(obs)
    lg, vp = lg.numpy().astype(np.float64), vp.numpy().astype(np.float64)
    R, OV, ONLP, A = ret.numpy(), old_v.numpy(), old_nlp.numpy(), act.numpy()
    adv = R - OV; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    logp = lg - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) - lg.max(1, keepdims=True)
    nlp = -logp[np.arange(B), A]
    entropy = -(np.exp(logp) * logp).sum(1).mean()
    vclip = OV + np.clip(vp - OV, -0.05, 0.05)
    vf_ref = 0.5 * np.mean(np.maximum((vp - R) ** 2, (vclip - R) ** 2))
    ratio = np.exp(ONLP - nlp)
    pg_ref = np.mean(np.maximum(-adv * ratio, -adv * np.clip(ratio, 0.95, 1.05)))
    assert float(pg) == pytest.approx(pg_ref, abs=1e-5) and float(vf) == pytest.approx(vf_ref, rel=1e-5)
    assert float(ent) == pytest.approx(entropy, rel=1e-5)
    assert float(loss) == pytest.approx(pg_ref - 0.1 * entropy + 0.5 * vf_ref, rel=1e-4, abs=1e-5)
    assert float(vcf) == pytest.approx(np.mean((vclip - R) ** 2 > (vp - R) ** 2))


def test_entropy_term_sign_and_magnitude():
    """The entropy enters the loss as -ENTROPY * H: exactly that amount, and a descent step on it
    raises the policy entropy (a bonus, not a penalty). At the near-uniform initial policy the entropy
    is at its maximum (ln 6) and the term has (almost) no gradient."""
    torch.manual_seed(5)
    B = 64
    obs = torch.randn(B, 26, 5, 4); act = torch.randint(0, 6, (B,))
    ret = torch.randn(B) * 3
    for sharpen in (0.0, 1.0, 3.0):
        net = CarrollPPONet(26, 5, 4, 6)
        with torch.no_grad():
            net.pi.weight.add_(sharpen * torch.randn_like(net.pi.weight))
            logits0, v0 = net(obs)
        old_nlp, _ = neglogp_entropy(logits0, act)
        l1, st1 = TR.ppo_minibatch_loss(net, obs, act, ret, v0, old_nlp, 0.05, 0.1, 0.5)
        l0, st0 = TR.ppo_minibatch_loss(net, obs, act, ret, v0, old_nlp, 0.05, 0.0, 0.5)
        assert float(l1 - l0) == pytest.approx(-0.1 * float(st1[2]), rel=1e-5, abs=1e-7)
        g = torch.autograd.grad(l1 - l0, list(net.parameters()), allow_unused=True)
        gnorm = float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))
        if sharpen == 0.0:
            assert float(st1[2]) == pytest.approx(np.log(6), abs=1e-4) and gnorm < 1e-4
            continue
        with torch.no_grad():
            for p, gi in zip(net.parameters(), g):
                if gi is not None:
                    p.sub_(1e-1 * gi)                                   # one descent step on -0.1 * H
            h_after = neglogp_entropy(net(obs)[0], act)[1].mean()
        assert float(h_after) > float(st1[2])


# ----------------------------------------------------------------------------- whole trainer
@pytest.fixture(scope="module")
def tiny_runs(tmp_path_factory):
    """Uninterrupted 4-iteration run, and the same run stopped after 2 iterations and resumed
    in a fresh process."""
    d = tmp_path_factory.mktemp("ppo_bc")
    env = dict(os.environ)
    run = lambda *a: subprocess.run([sys.executable, "-m", "ppo_bc.train", *TINY, *a], cwd=REPO, env=env,
                                    check=True, capture_output=True, text=True)
    run("--out-dir", str(d / "full"))
    run("--out-dir", str(d / "split"), "--stop-after-iterations", "2")
    r = run("--out-dir", str(d / "split"), "--resume")
    assert "resumed at iteration 2" in r.stdout
    before = open(d / "full" / "ppo_bc_final.pt", "rb").read()
    r = run("--out-dir", str(d / "full"), "--resume")                # a finished run is never retrained
    assert "already complete" in r.stdout and open(d / "full" / "ppo_bc_final.pt", "rb").read() == before
    run("--out-dir", str(d / "configured"), "--coef-source", "configured", "--stop-after-iterations", "1")
    run("--out-dir", str(d / "c2019"), "--obs-encoding", "carroll2019", "--stop-after-iterations", "1")
    return d


def test_resume_reproduces_uninterrupted_run(tiny_runs):
    a = torch.load(tiny_runs / "full" / "ppo_bc_final.pt", weights_only=False)
    b = torch.load(tiny_runs / "split" / "ppo_bc_final.pt", weights_only=False)
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    ra, rb = _rows(tiny_runs / "full" / "train_log.csv"), _rows(tiny_runs / "split" / "train_log.csv")
    assert len(ra) == len(rb) == 4
    for x, y in zip(ra, rb):
        for k in x:
            if k not in ("wall_s", "fps"):
                assert x[k] == y[k], (k, x[k], y[k])
    assert _rows(tiny_runs / "full" / "eval_log.csv") == _rows(tiny_runs / "split" / "eval_log.csv")
    ra_ = torch.load(tiny_runs / "full" / "resume.pt", weights_only=False)
    rb_ = torch.load(tiny_runs / "split" / "resume.pt", weights_only=False)
    assert ra_["opt"]["t"] == rb_["opt"]["t"] == 4 * 8 * 2
    assert ra_["seats"] == rb_["seats"] and ra_["sp_rng"] == rb_["sp_rng"]


def test_iteration_protocol(tiny_runs):
    """Seats follow Carroll's sequence (all envs share it), schedules are Carroll's with the one-
    iteration lag, every iteration is one full episode per env, and the logged training return is
    sparse + f * (both players' shaped rewards)."""
    rows = _rows(tiny_runs / "full" / "train_log.csv")
    cfg = json.load(open(tiny_runs / "full" / "config.json"))["config"]
    nb = cfg["TOTAL_BATCH_SIZE"]
    assert nb == 800 and cfg["NUM_UPDATES"] == 4 and cfg["TOTAL_ENV_STEPS"] == 3200
    assert [int(r["learner_seat"]) for r in rows] == carroll_seat_sequence(4).tolist()
    for k, r in enumerate(rows, start=1):
        assert int(r["env_steps"]) == k * nb
        assert float(r["shaping_factor"]) == pytest.approx(S.shaping_for_iteration(k, nb, 1600))
        assert float(r["self_play_prob"]) == pytest.approx(S.self_play_for_iteration(k, nb, [800, 2400]))
        assert float(r["lr"]) == pytest.approx(S.learning_rate(k, 4, 1e-3, 3))
        assert int(r["n_bc_episodes"]) + int(r["n_sp_episodes"]) == 2
        if float(r["self_play_prob"]) == 1.0:
            assert int(r["n_self_play_envs"]) == 2
        if float(r["self_play_prob"]) == 0.0:
            assert int(r["n_self_play_envs"]) == 0 and r["partner_unstuck_rate"] != ""
        n_bc, n_sp = int(r["n_bc_episodes"]), int(r["n_sp_episodes"])
        sparse = ((float(r["sparse_bc_mean"]) * n_bc if n_bc else 0) +
                  (float(r["sparse_sp_mean"]) * n_sp if n_sp else 0)) / 2
        assert float(r["train_return_mean"]) == pytest.approx(
            sparse + float(r["shaping_factor"]) * float(r["shaped_mean"]), abs=1e-4)
    ck = torch.load(tiny_runs / "full" / "ppo_bc_final.pt", weights_only=False)
    assert ck["algo"] == "ppo_bc" and ck["obs_encoding"] == "modern26" and ck["obs_shape"] == (26, 5, 4)
    assert ck["config"]["obs_encoding"] == "modern26" and ck["model"]["convs.0.weight"].shape == (25, 26, 5, 5)
    for r in rows:                         # gradient diagnostics are logged and sane
        assert 0.0 <= float(r["grad_clip_frac"]) <= 1.0
        assert 0.0 < float(r["grad_norm_mean"]) <= float(r["grad_norm_max"]) < float("inf")
    assert ck["seat_protocol"] == "carroll_sync" and ck["partner_memory"] == "per_env"
    assert ck["partner"]["is_selected_bc_train"] and ck["env_steps"] == ck["total_env_steps"] == 3200


def test_coefficient_source_recorded(tiny_runs):
    """The default is the as_run coefficient source (the coefficients Carroll's runs executed); configured stays available."""
    full = json.load(open(tiny_runs / "full" / "config.json"))["config"]
    assert full["coef_source"] == "as_run" and (full["ENTROPY"], full["VF_COEF"], full["MAX_GRAD_NORM"]) == (0.0, 0.5, 0.5)
    cfg = json.load(open(tiny_runs / "configured" / "config.json"))["config"]
    assert cfg["coef_source"] == "configured" and (cfg["ENTROPY"], cfg["MAX_GRAD_NORM"]) == (0.1, 0.1)
    net, ck = TR.load_policy(str(tiny_runs / "full" / "ppo_bc_final.pt"))
    assert ck["coef_source"] == "as_run" and isinstance(net, CarrollPPONet)
    from carroll.layouts import APPROVED_COEF_SOURCE
    assert APPROVED_COEF_SOURCE == "as_run"
    c19 = json.load(open(tiny_runs / "c2019" / "config.json"))["config"]          # the 2019 encoder stays available
    assert c19["obs_encoding"] == "carroll2019"
    r = torch.load(tiny_runs / "c2019" / "resume.pt", weights_only=False)
    assert r["model"]["convs.0.weight"].shape == (25, 20, 5, 5)


@pytest.mark.parametrize("source,expected", [("configured", (0.1, 0.5, 0.1)), ("as_run", (0.0, 0.5, 0.5))])
def test_loss_coefficients_are_applied(source, expected, monkeypatch, tmp_path):
    """The chosen ENTROPY / VF_COEF / MAX_GRAD_NORM reach every minibatch update: the loss is built
    with them, the gradient is clipped to the max norm before the optimiser step, and the logged
    clip fraction matches the pre-clip norms."""
    seen, norms, events = [], [], []
    real_loss, real_clip = TR.ppo_minibatch_loss, TR.clip_by_global_norm_
    real_step, real_zero = TFAdam.step, TFAdam.zero_grad

    def step_spy(self, lr):                  # the optimiser sees the clipped gradient
        g = float(torch.sqrt(sum((p.grad ** 2).sum() for p in self.params if p.grad is not None)))
        assert g <= expected[2] * (1 + 1e-5) + 1e-8
        events.append("step")
        return real_step(self, lr)

    def zero_spy(self):
        events.append("zero")
        return real_zero(self)
    monkeypatch.setattr(TFAdam, "step", step_spy)
    monkeypatch.setattr(TFAdam, "zero_grad", zero_spy)

    def loss_spy(net, obs, actions, returns, values, neglogpacs, cliprange, ent_coef, vf_coef):
        seen.append((ent_coef, vf_coef))
        events.append("loss")
        return real_loss(net, obs, actions, returns, values, neglogpacs, cliprange, ent_coef, vf_coef)

    def clip_spy(params, clip_norm):
        params = list(params)
        n = real_clip(params, clip_norm)
        after = float(torch.sqrt(sum((p.grad ** 2).sum() for p in params if p.grad is not None)))
        assert after <= clip_norm * (1 + 1e-5) + 1e-8 and (n <= clip_norm or after == pytest.approx(clip_norm, rel=1e-4))
        norms.append((n, clip_norm))
        events.append("clip")
        return n
    monkeypatch.setattr(TR, "ppo_minibatch_loss", loss_spy)
    monkeypatch.setattr(TR, "clip_by_global_norm_", clip_spy)
    TR.main(TINY + ["--out-dir", str(tmp_path / "r"), "--coef-source", source, "--stop-after-iterations", "1",
                    "--eval-every", "100"])
    ent, vf, mgn = expected
    assert len(seen) == len(norms) == 8 * 2                     # 8 epochs x 2 minibatches
    assert all(c == (ent, vf) for c in seen) and all(c == mgn for _, c in norms)
    row = _rows(tmp_path / "r" / "train_log.csv")[0]
    assert float(row["grad_clip_frac"]) == pytest.approx(np.mean([n > mgn for n, _ in norms]))
    assert float(row["grad_norm_max"]) == pytest.approx(max(n for n, _ in norms), rel=1e-6)
    # per minibatch: loss, zero the gradients, backward, clip the global norm, then the Adam step
    assert events == ["loss", "zero", "clip", "step"] * 16
    for c in ("policy_loss", "entropy_term", "value_term", "total_loss", "approxkl", "clipfrac", "value_clipfrac",
              "grad_norm_pg", "grad_norm_entropy", "grad_norm_value", "value_mean", "return_mean"):
        assert np.isfinite(float(row[c])), c
    assert float(row["entropy_term"]) == pytest.approx(ent * float(row["policy_entropy"]), rel=1e-6, abs=1e-12)
    assert float(row["total_loss"]) == pytest.approx(
        float(row["policy_loss"]) - float(row["entropy_term"]) + float(row["value_term"]), rel=1e-5, abs=1e-6)
    assert (float(row["grad_norm_entropy"]) == 0.0) == (ent == 0.0)


def test_nonfinite_loss_stops_the_run(monkeypatch, tmp_path):
    real_loss = TR.ppo_minibatch_loss

    def nan_loss(*a, **k):
        loss, st = real_loss(*a, **k)
        return loss * float("nan"), st
    monkeypatch.setattr(TR, "ppo_minibatch_loss", nan_loss)
    with pytest.raises(SystemExit, match="non-finite"):
        TR.main(TINY + ["--out-dir", str(tmp_path / "r"), "--stop-after-iterations", "1"])


def test_learner_and_self_play_observations_follow_the_seat(monkeypatch, tmp_path):
    """With the 26-channel observation, the learner's input is its own seat's view (channel 0 = own
    position) and the self-play partner's input is the other seat's view, on Carroll's seats."""
    calls = []
    real_step = CarrollPPONet.step

    def spy(self, x):
        calls.append(x.detach().cpu().numpy().copy())
        return real_step(self, x)
    monkeypatch.setattr(CarrollPPONet, "step", spy)
    TR.main(TINY + ["--out-dir", str(tmp_path / "r"), "--stop-after-iterations", "1", "--eval-every", "100"])
    from human_proxy.features import make_mdp
    start = make_mdp("cramped_room").start_player_positions
    seat = int(carroll_seat_sequence(1)[0])                    # iteration 1: all envs in self-play (p = 1)
    learner, partner = calls[0], calls[1]                      # t = 0: learner, then self-play partner
    assert learner.shape == (2, 26, 5, 4) and partner.shape == (2, 26, 5, 4)
    for x, me in ((learner, seat), (partner, 1 - seat)):
        for env in range(2):
            assert np.argwhere(x[env, 0] == 1).tolist() == [list(start[me])]
            assert np.argwhere(x[env, 1] == 1).tolist() == [list(start[1 - me])]
            assert x[env, 25].sum() == 0                       # urgency off at t = 0


def test_partner_used_only_outside_self_play(monkeypatch, tmp_path):
    """Self-play environments never query BC_train; BC environments always do, in the partner seat."""
    from rssm import partners as P
    calls = []
    real = P.CarrollBCPartner.act

    def spy(self, obs_np, states, partner_seat, active=None):
        if self.purpose == "train":
            calls.append((partner_seat.copy(), None if active is None else active.copy()))
        return real(self, obs_np, states, partner_seat, active)
    monkeypatch.setattr(P.CarrollBCPartner, "act", spy)
    TR.main(TINY + ["--out-dir", str(tmp_path / "r"), "--eval-every", "100"])
    rows = _rows(tmp_path / "r" / "train_log.csv")
    per_it = [calls[i * 400:(i + 1) * 400] for i in range(len(calls) // 400)]
    # iterations 1-2 are all self-play (p = 1): no calls; 3-4 (p = 0.5, 0) may call
    n_sp = [int(r["n_self_play_envs"]) for r in rows]
    n_calls_expected = sum(1 for k in n_sp if k < 2) * 400
    assert len(calls) == n_calls_expected
    seats = carroll_seat_sequence(4)
    it_with_bc = [k for k in range(4) if n_sp[k] < 2]
    for chunk, k in zip(per_it, it_with_bc):
        assert all((c[0] == 1 - seats[k]).all() for c in chunk)
        # only the BC environments are active: self-play environments' agents are never touched
        assert all(c[1] is not None and int(c[1].sum()) == 2 - n_sp[k] for c in chunk)


def test_firewall_and_no_overwrite(tmp_path):
    from rssm.partners import HProxyFirewallError, model_dir
    with pytest.raises(HProxyFirewallError):
        TR.main(TINY + ["--out-dir", str(tmp_path / "a"),
                        "--partner-model", os.path.join(model_dir("cramped_room"), "h_proxy_seed1965.npz")])
    with pytest.raises(SystemExit, match="pinned"):
        TR.main(TINY + ["--out-dir", str(tmp_path / "b"),
                        "--partner-model", os.path.join(model_dir("cramped_room"), "bc_train_seed2652.npz")])
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "train_log.csv").write_text("x\n")
    with pytest.raises(SystemExit, match="never overwritten"):
        TR.main(TINY + ["--out-dir", str(tmp_path / "c")])
    code = ("import sys, ppo_bc.train; assert 'rssm.final_eval' not in sys.modules, 'final_eval imported'")
    subprocess.run([sys.executable, "-c", code], cwd=REPO, check=True)


def test_final_eval_ppo_bc_path(tiny_runs, tmp_path):
    """rssm.final_eval evaluates the FINAL PPO_BC policy with BC_train and H_proxy, learner in P0 and
    in P1 separately, with the observation it was trained with (26 channels); a non-final checkpoint is refused."""
    from rssm import final_eval as F
    out = F.main(["--ppo-ckpt", str(tiny_runs / "full" / "ppo_bc_final.pt"), "--layout", "cramped_room",
                  "--num-episodes", "2", "--num-envs", "2", "--seed", "2026", "--cpu",
                  "--out-json", str(tmp_path / "fe.json")])
    assert set(out["conditions"]) == {"bc_train|P0", "bc_train|P1", "h_proxy|P0", "h_proxy|P1"}
    for k, c in out["conditions"].items():
        assert c["ego_seat"] == int(k[-1]) and c["n_episodes"] == 2
    assert out["protocol"]["obs_encoding"] == "modern26" and out["checkpoint"]["algo"] == "ppo_bc"
    assert out["checkpoint"]["trained_with_selected_bc_train"] and out["checkpoint"]["config_overrides"]
    assert os.path.exists(tiny_runs / "full" / "final_eval_ledger.jsonl")
    with pytest.raises(SystemExit, match="final checkpoint"):
        F.main(["--ppo-ckpt", str(tiny_runs / "full" / "ppo_bc_iter0002_step1600.pt"), "--layout",
                "cramped_room", "--num-episodes", "2", "--num-envs", "2", "--cpu"])


# ----------------------------------------------------------------------------- effective settings
def test_effective_block_recorded_everywhere(tiny_runs):
    """effective.json (captured from the actual call arguments) matches what the configuration implies, and
    the same block is in every checkpoint, resume.pt and run_complete.json; a resumed run captures the same."""
    from carroll.layouts import effective_mismatches
    full = tiny_runs / "full"
    eff = json.load(open(full / "effective.json"))["effective"]
    cfg = json.load(open(full / "config.json"))["config"]
    assert effective_mismatches(eff, cfg) == {}
    assert (eff["ENTROPY"], eff["VF_COEF"], eff["MAX_GRAD_NORM"], eff["CLIPPING"]) == (0.0, 0.5, 0.5, 0.05)
    assert eff["hidden"] == [64, 64, 64] and eff["adam_eps"] == 1e-5 and eff["value_clip_range"] == 0.05
    for name in ("ppo_bc_final.pt", "ppo_bc_iter0002_step1600.pt"):
        assert torch.load(full / name, weights_only=False)["effective"] == eff
    assert torch.load(full / "resume.pt", weights_only=False)["effective"] == eff
    rc = json.load(open(full / "run_complete.json"))
    assert rc["effective"] == eff and rc["effective_checked_iterations_last_process"] == 4
    assert json.load(open(tiny_runs / "split" / "effective.json"))["effective"] == eff
    conf = json.load(open(tiny_runs / "configured" / "effective.json"))["effective"]
    assert (conf["ENTROPY"], conf["MAX_GRAD_NORM"]) == (0.1, 0.1)


SMALL = ["--seed", "1", "--device", "cpu", "--num-envs", "2", "--total-env-steps", "800", "--minibatches", "2",
         "--eval-every", "100", "--eval-episodes", "2", "--eval-envs", "2", "--save-every", "100"]


@pytest.mark.parametrize("layout,source", [(l, "as_run") for l in
                                           ("cramped_room", "asymmetric_advantages", "coordination_ring",
                                            "forced_coordination", "counter_circuit_o_1order")]
                         + [("cramped_room", "configured")])
def test_effective_settings_are_the_values_applied_at_runtime(layout, source, monkeypatch, tmp_path):
    """Spies on the loss, the gradient clip and the optimiser record the arguments they actually receive;
    those equal effective.json, which equals the reference table for the layout."""
    from carroll.layouts import ppo_bc_config, effective_mismatches, AS_RUN_COEFS
    rec = {"loss": set(), "clip": set(), "eps": set(), "lr": []}
    real_loss, real_clip, real_step = TR.ppo_minibatch_loss, TR.clip_by_global_norm_, TFAdam.step

    def loss_spy(net, obs, actions, returns, values, neglogpacs, cliprange, ent_coef, vf_coef):
        rec["loss"].add((ent_coef, vf_coef, cliprange, len(actions)))
        return real_loss(net, obs, actions, returns, values, neglogpacs, cliprange, ent_coef, vf_coef)

    def clip_spy(params, clip_norm):
        rec["clip"].add(clip_norm)
        return real_clip(params, clip_norm)

    def step_spy(self, lr):
        rec["eps"].add((self.eps, self.b1, self.b2))
        rec["lr"].append(lr)
        return real_step(self, lr)
    monkeypatch.setattr(TR, "ppo_minibatch_loss", loss_spy)
    monkeypatch.setattr(TR, "clip_by_global_norm_", clip_spy)
    monkeypatch.setattr(TFAdam, "step", step_spy)
    out = tmp_path / "r"
    from rssm.partners import DEFERRED_LAYOUTS, SUPERSEDED_BC_TRAIN_PINS
    extra = []
    if layout in DEFERRED_LAYOUTS:            # no pinned partner: an unselected BC_train candidate, explicitly allowed
        # (a Carroll-recipe candidate)
        from human_proxy import paths as HP
        extra = ["--partner-model", os.path.join(HP.carroll_recipe_dir(layout), SUPERSEDED_BC_TRAIN_PINS[layout]["file"]),
                 "--allow-unselected-partner"]
    TR.main(["--layout", layout, "--coef-source", source, "--out-dir", str(out), *SMALL, *extra])
    eff = json.load(open(out / "effective.json"))["effective"]
    (ent, vf, clip, mb), = rec["loss"]
    assert (eff["ENTROPY"], eff["VF_COEF"], eff["CLIPPING"], eff["minibatch_size"]) == (ent, vf, clip, mb)
    assert rec["clip"] == {eff["MAX_GRAD_NORM"]}
    assert rec["eps"] == {(eff["adam_eps"], eff["adam_beta1"], eff["adam_beta2"])}
    assert len(rec["lr"]) == eff["epochs_per_iteration"] * eff["minibatches_per_epoch"] == 8 * 2
    cfg = json.load(open(out / "config.json"))["config"]
    assert effective_mismatches(eff, cfg) == {}
    approved = ppo_bc_config(layout, source)
    if source == "as_run":
        assert (eff["ENTROPY"], eff["VF_COEF"], eff["MAX_GRAD_NORM"]) == tuple(AS_RUN_COEFS.values()) == (0.0, 0.5, 0.5)
    assert (eff["ENTROPY"], eff["VF_COEF"], eff["MAX_GRAD_NORM"], eff["CLIPPING"]) == \
        (approved["ENTROPY"], approved["VF_COEF"], approved["MAX_GRAD_NORM"], approved["CLIPPING"])
    assert (eff["LR"], eff["LR_ANNEALING"], eff["GAMMA"], eff["LAM"]) == \
        (approved["LR"], approved["LR_ANNEALING"], approved["GAMMA"], approved["LAM"])
    assert eff["hidden"] == [64, 64, 64] and eff["obs_encoding"] == "modern26" and eff["in_channels"] == 26


def test_entropy_coefficient_zero_removes_the_entropy_gradient():
    """With ENTROPY = 0 the backpropagated loss is exactly pg + VF * vf (no entropy contribution)."""
    torch.manual_seed(0)
    net = CarrollPPONet(26, 5, 4, 6)
    obs = torch.randn(32, 26, 5, 4)
    actions = torch.randint(0, 6, (32,))
    returns, values = torch.randn(32), torch.randn(32)
    with torch.no_grad():
        logits, _ = net(obs)
        nlp, _ = neglogp_entropy(logits, actions)
    nlp = nlp + 0.01 * torch.randn(32)

    def grads(ent_coef, parts=False):
        net.zero_grad()
        loss, st = TR.ppo_minibatch_loss(net, obs, actions, returns, values, nlp, 0.05, ent_coef, 0.5)
        (st[0] + 0.5 * st[1] if parts else loss).backward()
        return [p.grad.clone() for p in net.parameters()]
    g0, gparts, g1 = grads(0.0), grads(0.0, parts=True), grads(0.1)
    assert all(torch.equal(a, b) for a, b in zip(g0, gparts))
    assert any(not torch.allclose(a, b) for a, b in zip(g0, g1))


def test_changed_effective_settings_refuse_to_resume(tmp_path):
    out = tmp_path / "r"
    TR.main(TINY + ["--out-dir", str(out), "--stop-after-iterations", "1", "--eval-every", "100"])
    e = json.load(open(out / "effective.json"))
    e["effective"]["MAX_GRAD_NORM"] = 0.1
    json.dump(e, open(out / "effective.json", "w"))
    with pytest.raises(SystemExit, match="effective settings differ"):
        TR.main(TINY + ["--out-dir", str(out), "--resume", "--eval-every", "100"])
