"""Integration tests: Carroll-style human models in the training and evaluation pipeline.

Covers
  * deterministic loading and pinned hashes of the selected human models
  * H_proxy firewall (loader, DV3 training CLI, eval CLI, DV3 collector, DV3 monitoring eval,
    static scan of the training code and the import graph)
  * one CarrollBCAgent per (env, seat): independent unstuck histories and RNG streams
  * partner reset at episode boundaries
  * evaluation with a fixed ego seat (P0 / P1) gives the right ego / partner roles
  * world_models.core.final_evaluation: 4 conditions + pooled, ledger (on a tiny DV3 checkpoint)
  * the retired torch_bc partner type is refused

The DV3 collector's seats, resets and ego-centric records are tested in tests/world_models/core/test_collector_v3.py; the
firewall tests target the DV3 trainer, collector and monitoring evaluation.

H_proxy: many tests here load or hash the pinned H_proxy model (the firewall must be exercised with it), so this file
belongs to the H_proxy-touching suite and is not part of routine development runs.

Run: python -m pytest tests/partners/test_loading.py -q
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from partners import loading as P
from partners.loading import (CarrollBCPartner, HProxyFirewallError,
                           check_partner_allowed, make_partner)

LAYOUT = "cramped_room"
BC = P.selected_bc_train_path()
HP = os.path.join(P.MODEL_DIR, __import__("world_models.core.final_evaluation", fromlist=["x"]).SELECTED_H_PROXY["file"])
TORCH_BC = os.path.join(REPO, "partners", "models", "bc_cramped_room.pt")
CPU = torch.device("cpu")
STAY, INTERACT, WEST = 4, 5, 3


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _vec_env(n, horizon=400):
    from overcooked.environment import VectorizedOvercooked
    return VectorizedOvercooked(LAYOUT, num_envs=n, horizon=horizon, old_dynamics=True)


def _two_states():
    """s_a = start state; s_b = after the seat-1 player moved West (different pos_and_or for seat 1)."""
    env = _vec_env(1)
    s_a = env.states()[0]
    env.step(np.array([[STAY, WEST]]))
    s_b = env.states()[0]
    assert s_a.players[1].pos_and_or != s_b.players[1].pos_and_or
    assert s_a.players[0].pos_and_or == s_b.players[0].pos_and_or
    return s_a, s_b


def _assert_ego_view(obs_chw, state, ego):
    """Lossless encoding is ego-centric: channel 0 marks the PRIMARY (ego) player's cell."""
    x, y = state.players[ego].position
    assert obs_chw[0].sum() == 1 and obs_chw[0, x, y] == 1
    xo, yo = state.players[1 - ego].position
    assert obs_chw[1].sum() == 1 and obs_chw[1, xo, yo] == 1


# =============================================================================
# Loading, hashes, determinism
# =============================================================================
def test_selected_models_pinned_and_deterministic_loading():
    from partners.bc import MLP
    from world_models.core.final_evaluation import SELECTED_H_PROXY
    assert P.sha256_file(BC) == P.SELECTED_BC_TRAIN["sha256"]
    assert P.sha256_file(HP) == SELECTED_H_PROXY["sha256"]
    sel = json.load(open(os.path.join(P.MODEL_DIR, "manual_selection.json")))     # the recorded manual selection
    assert sel["status"] == "approved"
    assert (sel["bc_train"]["file"], sel["bc_train"]["sha256"]) == (P.SELECTED_BC_TRAIN["file"], P.SELECTED_BC_TRAIN["sha256"])
    assert (sel["h_proxy"]["file"], sel["h_proxy"]["sha256"]) == (SELECTED_H_PROXY["file"], SELECTED_H_PROXY["sha256"])

    st = np.random.get_state()
    (m1, meta1), (m2, meta2) = MLP.load(BC), MLP.load(BC)
    assert all(np.array_equal(a, b) for a, b in zip(m1.W + m1.b, m2.W + m2.b))
    assert meta1 == meta2 and meta1["dataset"] == "bc_train" and meta1["feature_mode"] == "corrected"
    assert m1.in_dim == 64
    st2 = np.random.get_state()
    assert st[0] == st2[0] and np.array_equal(st[1], st2[1])        # loading uses no global RNG

    s_a, s_b = _two_states()
    seq = [s_a, s_b, s_a, s_a, s_b, s_b, s_a] * 10

    def run(seed):
        p = CarrollBCPartner(BC, LAYOUT, 2, seed=seed, purpose="train")
        return [tuple(p.act(None, [s, s], np.array([1, 0]))) for s in seq]

    assert run(7) == run(7)
    assert run(7) != run(8)


def test_featurizer_built_once_per_layout():
    p1 = CarrollBCPartner(BC, LAYOUT, 2, seed=0, purpose="train")
    p2 = CarrollBCPartner(BC, LAYOUT, 3, seed=1, purpose="train")
    p3 = p1.spawn(num_envs=4, seed=2, purpose="monitor")
    assert p1.featurizer is p2.featurizer is p3.featurizer
    assert p3.model is p1.model


# =============================================================================
# H_proxy firewall
# =============================================================================
def test_h_proxy_rejected_by_loader(tmp_path):
    for purpose in ("train", "monitor"):
        with pytest.raises(HProxyFirewallError):
            check_partner_allowed("carroll_bc", HP, purpose)
        with pytest.raises(HProxyFirewallError):
            CarrollBCPartner(HP, LAYOUT, 2, seed=0, purpose=purpose)
        with pytest.raises(HProxyFirewallError):
            make_partner("carroll_bc", HP, layout=LAYOUT, num_envs=2, seed=0, device=CPU, purpose=purpose)
    # renamed copy: rejected by content (meta dataset), not just by name
    renamed = tmp_path / "partner_model.npz"
    shutil.copy(HP, renamed)
    with pytest.raises(HProxyFirewallError):
        check_partner_allowed("carroll_bc", str(renamed), "train")
    # and a file NAMED h_proxy is refused before it is opened, whatever it contains
    named = tmp_path / "h_proxy_copy.npz"
    shutil.copy(BC, named)
    with pytest.raises(HProxyFirewallError, match="may only be loaded by world_models.core.final_evaluation"):
        check_partner_allowed("carroll_bc", str(named), "train")
    # every H_proxy candidate / diagnostic model in the repo is rejected for training
    others = glob.glob(os.path.join(REPO, "partners", "models", "**", "h_proxy_seed*.npz"), recursive=True)
    assert len(others) >= 15
    for path in others:
        with pytest.raises(HProxyFirewallError):
            check_partner_allowed("carroll_bc", path, "train")
    # allowed only for final evaluation
    assert check_partner_allowed("carroll_bc", HP, "final_eval")["dataset"] == "h_proxy"
    assert check_partner_allowed("carroll_bc", BC, "train")["dataset"] == "bc_train"
    with pytest.raises(ValueError):
        check_partner_allowed("carroll_bc", BC, "tuning")
    if os.path.exists(TORCH_BC):
        with pytest.raises(ValueError):
            check_partner_allowed("torch_bc", TORCH_BC, "final_eval")
    # the name check applies to every partner type, and types must match file formats
    for purpose in ("train", "monitor"):
        with pytest.raises(HProxyFirewallError):
            check_partner_allowed("torch_bc", HP, purpose)
    with pytest.raises(ValueError):
        check_partner_allowed("torch_bc", BC, "train")


def test_training_cli_rejects_h_proxy_before_building_anything(tmp_path):
    from world_models.core import training as T
    out = tmp_path / "run"
    base = ["--layout", LAYOUT, "--partner-type", "carroll_bc", "--out-dir", str(out), "--cpu",
            "--total-env-steps", "8", "--train-ratio", "16", "--replay-capacity", "400", "--preset", "tiny",
            "--num-envs", "2", "--batch-size", "2", "--batch-length", "8"]
    with pytest.raises(HProxyFirewallError):
        T.main(base + ["--partner-model", HP])
    assert not out.exists()
    # a BC_train model that is not the pinned one is refused too
    with pytest.raises(SystemExit):
        T.main(base + ["--partner-model", os.path.join(P.MODEL_DIR, "bc_train_seed2652.npz")])
    assert not out.exists()


def test_eval_cli_rejects_h_proxy(monkeypatch):
    from world_models.core import evaluation as E
    monkeypatch.setattr(sys, "argv", ["prog", "--ac", "unused.pt", "--partner-type", "carroll_bc",
                                      "--partner-model", HP, "--layout", LAYOUT])
    with pytest.raises(HProxyFirewallError):
        E.main()


def test_collector_and_monitoring_eval_refuse_non_bc_train():
    from world_models.core.collector import CollectorV3
    from tests.world_models.core.testing import ScriptedPolicy
    from world_models.core.training import monitor_eval
    hp = CarrollBCPartner(HP, LAYOUT, 2, seed=0, purpose="final_eval")
    with pytest.raises(RuntimeError):
        CollectorV3(LAYOUT, hp, ScriptedPolicy(2), 2, 400)
    with pytest.raises(RuntimeError):      # BC_train, but not built for training
        CollectorV3(LAYOUT, CarrollBCPartner(BC, LAYOUT, 2, seed=0, purpose="monitor"), ScriptedPolicy(2), 2, 400)
    with pytest.raises(HProxyFirewallError):
        monitor_eval(None, None, hp, LAYOUT, num_episodes=2, num_envs=2, horizon=5, device=CPU, seed=0)


def test_static_h_proxy_isolation():
    """Only partners/loading.py (the check) and world_models/core/final_evaluation.py may name H_proxy or the
    final-eval purpose."""
    allowed = {"partners/loading.py", "world_models/core/final_evaluation.py"}
    pats = [re.compile(r"""["']h_proxy"""), re.compile(r"h_proxy_seed"), re.compile(r"e4f200ef"),
            re.compile(r"ec75e075|10a7ec6a|ce03a18f|2f3a7375|ede80592"),   # H_proxy hashes of unused candidates
            re.compile(r"4518cc94|493debe4|7ab17853"),                    # the pinned H_proxy hashes
            re.compile(r"""["']final_eval["']"""), re.compile(r"\bfinal_eval\s+import|import\s+final_eval"),
            re.compile(r"\bfinal_evaluation\s+import|import\s+final_evaluation")]
    # the shared training and evaluation modules, the partner modules, PPO_BC and the Overcooked protocol modules
    files = [os.path.join(REPO, "world_models", "core", n) for n in
             ("evaluation.py", "train_common.py", "normalize.py", "optimizers.py", "norm.py")]
    files += [os.path.join(REPO, "partners", n) for n in ("loading.py", "mixture.py")]
    files += glob.glob(os.path.join(REPO, "ppo_bc", "*.py")) + glob.glob(os.path.join(REPO, "overcooked", "*.py"))
    for path in files:
        name = os.path.relpath(path, REPO).replace(os.sep, "/")
        if name in allowed:
            continue
        text = open(path, encoding="utf-8").read()
        for pat in pats:
            assert not pat.search(text), f"{name} matches {pat.pattern}"
    for name in ("train_common.py", "evaluation.py"):
        assert "final_eval" not in open(os.path.join(REPO, "world_models", "core", name), encoding="utf-8").read() \
            .replace("world_models.core.final_evaluation", "")


def test_training_import_graph_excludes_final_eval():
    code = ("import sys, world_models.core.training, world_models.core.collector, world_models.core.state, world_models.core.train_common, world_models.core.evaluation, "
            "partners.loading, ppo_bc.train, overcooked.encoding, overcooked.seats, overcooked.schedules; "
            "assert 'world_models.core.final_evaluation' not in sys.modules, 'final_eval imported'")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


# =============================================================================
# One agent per (env, seat): independent unstuck histories, RNG streams, resets
# =============================================================================
def test_independent_unstuck_histories_across_envs_and_seats():
    s_a, s_b = _two_states()
    # every (env, seat) has its own RNG stream
    fresh = CarrollBCPartner(BC, LAYOUT, 3, seed=0, purpose="train")
    draws = {tuple(a.rng.random(4)) for row in fresh.agents for a in row}
    assert len(draws) == 6
    # same states in two envs -> different action sequences (independent streams)
    twin = CarrollBCPartner(BC, LAYOUT, 2, seed=0, purpose="train")
    seqs = np.array([twin.act(None, [s, s], np.array([1, 1])) for s in [s_a, s_b] * 25])
    assert not np.array_equal(seqs[:, 0], seqs[:, 1])

    p = CarrollBCPartner(BC, LAYOUT, 3, seed=0, purpose="train")
    ags = [a for row in p.agents for a in row]
    assert len({id(a) for a in ags}) == 6
    assert len({id(a.history) for a in ags}) == 6 and len({id(a.rng) for a in ags}) == 6
    acts1 = []
    for t in range(10):
        states = [s_a, (s_a if t % 2 == 0 else s_b), s_a]       # env 1's partner keeps moving
        acts1.append(p.act(None, states, np.array([1, 1, 0]))[1])
    # env 0 seat 1 and env 2 seat 0 are pinned in place -> stuck from the 5th call on
    assert p.agents[0][1].n_stuck == 6 and p.agents[2][0].n_stuck == 6
    assert p.agents[1][1].n_stuck == 0
    # the seats that never acted are untouched
    assert p.agents[0][0].history == [None] * 4 and p.agents[2][1].history == [None] * 4
    assert p.agents[1][0].n_actions == 0
    # env 1's histories hold only env 1's positions
    assert {h[0] for h in p.agents[1][1].history} == {s_a.players[1].pos_and_or, s_b.players[1].pos_and_or}
    # env 1's RNG stream does not depend on the other envs: same actions in a 2-env partner
    q = CarrollBCPartner(BC, LAYOUT, 2, seed=0, purpose="train")
    acts2 = [q.act(None, [s_b, (s_a if t % 2 == 0 else s_b)], np.array([1, 1]))[1] for t in range(10)]
    assert acts1 == acts2

    # reset by mask: only the masked env's agents are cleared
    keep = list(p.agents[1][1].history)
    p.reset(np.array([True, False, True]))
    assert all(a.history == [None] * 4 for a in p.agents[0] + p.agents[2])
    assert p.agents[1][1].history == keep


# =============================================================================
# Evaluation roles
# =============================================================================
class _StubActor:
    def __init__(self, action=INTERACT):
        self.action, self.obs, self.posts, self.resets = action, [], [], []

    def act(self, obs):
        self.obs.append(obs.clone())
        return torch.full((obs.shape[0],), self.action, dtype=torch.int64)

    def post_step(self, a, p):
        self.posts.append((a.clone(), p.clone()))

    def reset_done(self, m):
        self.resets.append(m.copy())


@pytest.mark.parametrize("seat", [0, 1])
def test_eval_fixed_seat_roles(seat, monkeypatch):
    from world_models.core.evaluation import evaluate
    import overcooked.environment
    rec = {"joint": [], "shaped": [], "states": [], "by": []}
    real_step, real_states = overcooked.environment.VectorizedOvercooked.step, overcooked.environment.VectorizedOvercooked.states

    def spy_step(self, joint):
        out = list(real_step(self, joint))
        n, t = joint.shape[0], len(rec["joint"])
        out[2] = np.stack([np.arange(n) + 1.0, np.arange(n) + 100.0], axis=1).astype(np.float32)
        # synthetic deliveries: seat 0 "delivers" on even steps, seat 1 on steps divisible by 3,
        # so the per-seat credit is distinct and non-zero; team sparse = their sum
        by = np.zeros((n, 2), np.float32)
        by[:, 0] = 20.0 * (t % 2 == 0)
        by[:, 1] = 20.0 * (t % 3 == 0)
        self.last_sparse_by_agent = by
        out[1] = by.sum(1)
        rec["joint"].append(joint.copy()); rec["shaped"].append(out[2].copy()); rec["by"].append(by)
        return tuple(out)

    def spy_states(self):
        s = real_states(self)
        rec["states"].append(list(s))
        return s

    monkeypatch.setattr(overcooked.environment.VectorizedOvercooked, "step", spy_step)
    monkeypatch.setattr(overcooked.environment.VectorizedOvercooked, "states", spy_states)
    N, H = 3, 6
    partner = CarrollBCPartner(BC, LAYOUT, N, seed=1, purpose="monitor")
    p_rec, r_rec = [], []
    real_act, real_reset = partner.act, partner.reset

    def spy_act(o, s, ps):
        assert len(actor.obs) == len(p_rec) + 1          # the ego acted first at this step
        a = real_act(o, s, ps)
        p_rec.append((ps.copy(), a.copy()))
        return a

    def spy_reset(mask=None):
        r_rec.append(None if mask is None else mask.copy())
        real_reset(mask)

    actor = _StubActor()
    partner.act, partner.reset = spy_act, spy_reset
    res = evaluate(actor, partner, LAYOUT, num_episodes=2 * N, horizon=H, num_envs=N, seed=0,
                   device=CPU, ego_seat=seat)
    assert res["ego_seat_per_episode"] == [seat] * (2 * N)
    # partner reset at the start and at both episode boundaries; the run ends on a boundary
    assert r_rec[0] is None and sum(m.all() for m in r_rec[1:]) == 2
    assert all(a.history == [None] * 4 for row in partner.agents for a in row)
    assert all(partner.agents[i][1 - seat].n_actions == 2 * H and partner.agents[i][seat].n_actions == 0
               for i in range(N))
    assert res["by_seat"][str(seat)]["n"] == 2 * N and res["by_seat"][str(1 - seat)]["n"] == 0
    assert res["partner"]["dataset"] == "bc_train"
    exp_shaped, exp_ego, exp_partner = np.zeros(N), np.zeros(N), np.zeros(N)
    ep_shaped, ep_ego, ep_partner = [], [], []
    for t, (joint, shaped, states, (pseat, pa), by) in enumerate(
            zip(rec["joint"], rec["shaped"], rec["states"], p_rec, rec["by"])):
        assert (pseat == 1 - seat).all()
        assert (joint[:, seat] == INTERACT).all() and np.array_equal(joint[:, 1 - seat], pa)
        for i in range(N):
            _assert_ego_view(actor.obs[t][i].numpy(), states[i], seat)
        assert torch.equal(actor.posts[t][1], torch.from_numpy(pa))
        exp_shaped += shaped[:, seat]
        exp_ego += by[:, seat]
        exp_partner += by[:, 1 - seat]
        if (t + 1) % H == 0:
            ep_shaped += exp_shaped.tolist(); exp_shaped[:] = 0
            ep_ego += exp_ego.tolist(); exp_ego[:] = 0
            ep_partner += exp_partner.tolist(); exp_partner[:] = 0
    assert res["shaped_returns"] == pytest.approx(ep_shaped)
    # delivery credit: per seat, distinct and non-zero, and it splits the team return
    assert res["ego_sparse_returns"] == pytest.approx(ep_ego)
    assert res["partner_sparse_returns"] == pytest.approx(ep_partner)
    assert ep_ego != ep_partner and min(ep_ego) > 0
    assert np.allclose(np.add(res["ego_sparse_returns"], res["partner_sparse_returns"]), res["sparse_returns"])


@pytest.mark.parametrize("seat", [0, 1])
def test_stay_ego_delivers_nothing_and_credit_goes_to_partner(seat):
    from world_models.core.evaluation import evaluate, ConstantActor
    N = 2
    partner = CarrollBCPartner(BC, LAYOUT, N, seed=4, purpose="monitor")
    res = evaluate(ConstantActor(STAY), partner, LAYOUT, num_episodes=N, horizon=400, num_envs=N,
                   seed=0, device=CPU, ego_seat=seat)
    assert res["ego_action_counts"][STAY] == N * 400 and sum(res["ego_action_counts"]) == N * 400
    assert res["ego_sparse_returns"] == [0.0] * N
    assert res["partner_sparse_returns"] == res["sparse_returns"]
    if seat == 0:
        # P0 starts on (1, 2), the only tile from which the dish dispenser (1, 3) can be
        # used; a STAY ego in seat 0 therefore makes delivery impossible.
        assert res["sparse_returns"] == [0.0] * N


def test_eval_random_seat_matches_stage1_draws():
    from world_models.core.evaluation import evaluate
    N, H = 4, 3
    partner = CarrollBCPartner(BC, LAYOUT, N, seed=0, purpose="monitor")
    res = evaluate(_StubActor(), partner, LAYOUT, num_episodes=3 * N, horizon=H, num_envs=N, seed=11,
                   device=CPU, ego_seat="random")
    # seat rule: ai_is_p0 = rng.integers(0, 2, N).astype(bool), redrawn per done env in index order
    rng = np.random.default_rng(11)
    ai_is_p0 = rng.integers(0, 2, size=N, dtype=np.int64).astype(bool)
    expected = []
    for _ in range(3):
        expected += np.where(ai_is_p0, 0, 1).tolist()
        ai_is_p0 = np.array([bool(rng.integers(0, 2)) for _ in range(N)])
    assert res["ego_seat_per_episode"] == expected
    assert 0 < np.mean(expected) < 1


def test_torch_bc_partner_type_is_refused():
    """The retired torch BC partner type (bc_train.py) and bare torch modules are refused."""
    with pytest.raises(ValueError, match="removed on 12 Nov 2026"):
        make_partner("torch_bc", BC, layout=LAYOUT, num_envs=2, seed=0, device=CPU, purpose="train")
    with pytest.raises(TypeError):
        P.as_partner(torch.nn.Linear(1, 1), CPU)
    assert not hasattr(P, "TorchBCPartner")


# =============================================================================
# Final evaluation
# =============================================================================
def _tiny_checkpoint(tmp_path):
    """A tiny DV3 run of 16 env steps (BC_train partner, CPU): its final actor checkpoint dreamer_actor_step16.pt,
    whose recorded wm_path is moved away so that the loader's sibling fallback is exercised."""
    from world_models.core import training as T
    run = tmp_path                                     # the ledger is written next to the checkpoint
    with _quiet():
        T.main(["--out-dir", str(run), "--layout", LAYOUT, "--partner-type", "carroll_bc", "--partner-model", BC, "--cpu", "--seed", "0",
                "--preset", "tiny", "--total-env-steps", "16", "--num-envs", "2", "--env-horizon", "8",
                "--batch-size", "2", "--batch-length", "4", "--train-ratio", "8", "--replay-capacity", "400",
                "--log-every", "16", "--eval-every", "1000", "--save-every", "16", "--resume-every", "0"])
    ac_path = run / "dreamer_actor_step16.pt"
    ck = torch.load(ac_path, map_location="cpu", weights_only=False)
    ck["wm_path"] = "C:\\moved\\run\\dreamer_wm_step16.pt"
    torch.save(ck, ac_path)
    return ac_path


def test_final_eval_conditions_and_ledger(tmp_path):
    from world_models.core import final_evaluation as F
    ac_path = _tiny_checkpoint(tmp_path)
    out_json = tmp_path / "final.json"
    with _quiet():
        out = F.main(["--ckpt", str(ac_path), "--num-episodes", "4", "--num-envs", "2", "--horizon", "6",
                      "--seed", "5", "--cpu", "--out-json", str(out_json)])
    assert set(out["conditions"]) == {"bc_train|P0", "bc_train|P1", "h_proxy|P0", "h_proxy|P1"}
    for key, c in out["conditions"].items():
        role, seat = key.split("|")
        assert c["role"] == role and c["ego_seat"] == int(seat[1]) and c["partner_seat"] == 1 - int(seat[1])
        assert c["n_episodes"] == 4 and len(c["sparse_returns"]) == 4
    assert len({c["seed"] for c in out["conditions"].values()}) == 4
    for role in ("bc_train", "h_proxy"):
        assert out["pooled"][role]["n"] == 8
    assert out["checkpoint"]["trained_with_selected_bc_train"]
    assert out["partners"]["h_proxy"]["sha256"] == F.SELECTED_H_PROXY["sha256"]
    ledger = [json.loads(l) for l in open(tmp_path / "final_eval_ledger.jsonl")]
    assert len(ledger) == 1 and ledger[0]["ckpt_sha256"] == out["checkpoint"]["sha256"]
    # each condition is reproducible on its own
    with _quiet():
        out2 = F.main(["--ckpt", str(ac_path), "--num-episodes", "4", "--num-envs", "2", "--horizon", "6",
                       "--seed", "5", "--cpu"])
    for k in out["conditions"]:
        for f in ("shaped_returns", "ego_action_counts", "partner_action_counts"):
            assert out["conditions"][k][f] == out2["conditions"][k][f]
    assert out["conditions"]["bc_train|P0"]["ego_action_counts"] != out["conditions"]["bc_train|P1"]["ego_action_counts"]
    # partner-alone baseline: no checkpoint, STAY ego, same 4 conditions, no ledger entry
    with _quiet():
        base = F.main(["--baseline", "stay", "--num-episodes", "2", "--num-envs", "2", "--horizon", "6",
                       "--seed", "5", "--cpu"])
    assert set(base["conditions"]) == set(out["conditions"]) and base["checkpoint"]["baseline"] == "stay"
    for c in base["conditions"].values():
        assert c["ego_action_counts"][STAY] == sum(c["ego_action_counts"]) == 12
        assert c["ego_sparse_returns"] == [0.0, 0.0]
    assert len(open(tmp_path / "final_eval_ledger.jsonl").readlines()) == 2
    # a condition run on its own (no other condition before it) gives the same episodes
    from types import SimpleNamespace
    from world_models.core.evaluation import load_wm, load_actor, RSSMACActor
    ck = torch.load(ac_path, map_location=CPU, weights_only=False)
    with _quiet():
        rssm, _ = load_wm(ck, CPU, ac_path=str(ac_path))
        actor, _ = load_actor(str(ac_path), rssm, CPU)
    a = SimpleNamespace(seed=5, layout=LAYOUT, num_envs=2, num_episodes=4, horizon=6)
    alone = F.run_condition(lambda _s: RSSMACActor(rssm=rssm, actor=actor, num_envs=2, device=CPU,
                                                   latent_mode=False),     # final_eval's default
                            F.os.path.join(P.MODEL_DIR, F.SELECTED_H_PROXY["file"]), "h_proxy", 1, a, CPU)
    for f in ("shaped_returns", "ego_action_counts", "partner_action_counts"):
        assert alone[f] == out["conditions"]["h_proxy|P1"][f]


def test_final_eval_aggregation():
    from world_models.core.final_evaluation import aggregate
    c = {"bc_train|P0": {"sparse_returns": [20, 40], "ego_sparse_returns": [20, 20]},
         "bc_train|P1": {"sparse_returns": [0, 20], "ego_sparse_returns": [0, 0]},
         "h_proxy|P0": {"sparse_returns": [60, 60], "ego_sparse_returns": [40, 20]},
         "h_proxy|P1": {"sparse_returns": [40, 0], "ego_sparse_returns": [20, 0]}}
    pooled, gap, share = aggregate(c)
    assert pooled["bc_train"]["mean"] == 20.0 and pooled["bc_train"]["n"] == 4
    assert gap["bc_train"]["p0_minus_p1"] == 20.0
    assert gap["bc_train"]["se"] == pytest.approx(np.sqrt(2 * (np.std([20, 40], ddof=1) / np.sqrt(2)) ** 2))
    assert share["bc_train"] == pytest.approx(40 / 80) and share["h_proxy"] == pytest.approx(80 / 160)
    assert pooled["h_proxy"]["mean"] == 40.0 and gap["h_proxy"]["p0_minus_p1"] == 40.0


def test_final_eval_refuses_nonfinal_checkpoint(tmp_path):
    from world_models.core import final_evaluation as F
    ac_path = _tiny_checkpoint(tmp_path)
    ck = torch.load(ac_path, weights_only=False)
    ck["args"]["total_env_steps"] = 32                   # the run went to 32; this checkpoint is at 16
    torch.save(ck, ac_path)
    argv = ["--ckpt", str(ac_path), "--num-episodes", "2", "--num-envs", "2", "--horizon", "3", "--cpu"]
    with pytest.raises(SystemExit, match="not the run's final step"), _quiet():
        F.main(argv)
    with _quiet():
        out = F.main(argv + ["--allow-nonfinal-checkpoint"])
    assert out["checkpoint"]["total_env_steps"] == 32 and out["checkpoint"]["step"] == 16


# ---------------------------------------------------------------- evaluation protocol
def test_final_eval_default_is_carrolls_40_games_per_seat(monkeypatch):
    """Carroll's released-code protocol, 40 games per seed per seat (the default)."""
    from world_models.core import final_evaluation as F

    class _Stop(Exception):
        pass
    seen = []

    def fake(make_ego, path, role, seat, args, device, record=False):   # final_eval passes record= (game records)
        seen.append((args.num_episodes, role, seat))
        raise _Stop
    monkeypatch.setattr(F, "run_condition", fake)
    with _quiet(), pytest.raises(_Stop):
        F.main(["--baseline", "stay", "--cpu"])
    assert seen == [(40, "bc_train", 0)] and F.NUM_EPISODES_DEFAULT == 40


def test_final_eval_bc_train_reference():
    """Baseline: the pinned BC_train as the ego (state-based, unstuck rule, own RNG streams), paired with
    BC_train and with H_proxy in each seat."""
    from world_models.core import final_evaluation as F
    calls = []
    real = F.BCEgoActor.act_states

    def spy(self, states, ego_seat):
        calls.append(np.asarray(ego_seat).copy())
        return real(self, states, ego_seat)
    F.BCEgoActor.act_states = spy
    try:
        with _quiet():
            out = F.main(["--baseline", "bc_train", "--num-episodes", "2", "--num-envs", "2", "--horizon", "30",
                          "--seed", "5", "--cpu"])
    finally:
        F.BCEgoActor.act_states = real
    ck = out["checkpoint"]
    assert ck["baseline"] == "bc_train" and ck["sha256"] == P.SELECTED_BC_TRAIN["sha256"]
    assert set(out["conditions"]) == {"bc_train|P0", "bc_train|P1", "h_proxy|P0", "h_proxy|P1"}
    for k, c in out["conditions"].items():
        assert c["ego_seat"] == int(k[-1]) and c["n_episodes"] == 2
        assert sum(c["ego_action_counts"]) == 60 and c["ego_action_counts"][STAY] < 60
    assert len(calls) == 4 * 30 and {int(x) for c in calls for x in c} == {0, 1}
    # the ego's agents use their own streams: in BC_train self-play the two seats do not mirror each other
    c = out["conditions"]["bc_train|P0"]
    assert c["ego_action_counts"] != c["partner_action_counts"]
