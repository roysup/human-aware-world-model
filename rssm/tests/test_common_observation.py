"""The common observation of PPO_BC and the DV3 world models: the modern 26-channel encoding. For an equivalent
environment state and seat, every consumer receives the same tensor,
the library's lossless_state_encoding of that state for that seat, computed with the episode's own
horizon (the `urgency` channel), in the (C, W, H) layout:

  - PPO_BC's learner and its self-play partner (ppo_bc.train);
  - the DV3 collector's replay (rssm.dv3.collector.CollectorV3);
  - monitoring and final evaluation (rssm.eval.evaluate).

Also: DV3 checkpoints record the encoding and the monitoring CLI plays with it; the launcher's final stage refuses a run
with another encoding. (The DV3 model's 26-channel handling is tested in rssm/dv3/tests/test_obs_v3.py.)
"""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from env_utils import VectorizedOvercooked, OBS_CHANNELS              # noqa: E402
from carroll.seats import carroll_seat_sequence                       # noqa: E402
from rssm.partners import make_partner, selected_bc_train_path        # noqa: E402

CPU = torch.device("cpu")
BC = selected_bc_train_path("cramped_room")


def reference(mdp, state, seat, horizon):
    """(26, W, H): the library encoding of `state` for `seat`, with the episode's horizon."""
    x = np.asarray(mdp.lossless_state_encoding(state, horizon=horizon)[seat])
    return np.transpose(x, (2, 0, 1)).astype(np.float32)


@pytest.fixture
def record_states(monkeypatch):
    """Record every env's state just before each VectorizedOvercooked.step."""
    recorded = []
    real = VectorizedOvercooked.step

    def step(self, actions):
        recorded.append([s.deepcopy() for s in self.states()])
        return real(self, actions)
    monkeypatch.setattr(VectorizedOvercooked, "step", step)
    return recorded


class Recorder:
    """An ego that records its observations and acts at random."""
    def __init__(self, seed=0):
        self.obs, self.rng = [], np.random.default_rng(seed)

    def act(self, obs):
        self.obs.append(obs.detach().cpu().numpy().copy())
        return torch.from_numpy(self.rng.integers(0, 6, size=obs.shape[0]).astype(np.int64))

    def post_step(self, a, p):
        pass

    def reset_done(self, mask):
        pass


# ------------------------------------------------------------------ the environment's observation
@pytest.mark.parametrize("horizon", [400, 60])
def test_env_observation_is_the_library_encoding_with_the_episode_horizon(horizon):
    """urgency = 1 exactly when horizon - t < 40: it depends only on the step counter of the current
    episode and the known horizon, never on anything later in the episode."""
    vec = VectorizedOvercooked("cramped_room", num_envs=2, horizon=horizon, obs_encoding="modern26",
                               compute_potential=False)
    assert vec.channels == OBS_CHANNELS["modern26"] == 26
    rng = np.random.default_rng(0)
    obs = vec.reset()
    for t in range(horizon):
        for i, st in enumerate(vec.states()):
            assert st.timestep == t
            for k in (0, 1):
                assert np.array_equal(obs[i, k], reference(vec.mdp, st, k, horizon))
            assert (obs[i, :, 25] == float(horizon - t < 40)).all()
        obs, _, _, _, dones = vec.step(rng.integers(0, 6, size=(2, 2)))
    assert dones.all() and all(s.timestep == 0 for s in vec.states()) and not obs[:, :, 25].any()


def test_dv3_collector_records_the_common_observation(record_states):
    from rssm.dv3.collector import CollectorV3, make_replay_for
    from rssm.dv3.tests.testing import ScriptedPolicy
    N, H, T = 3, 400, 60
    partner = make_partner("carroll_bc", BC, layout="cramped_room", num_envs=N, seed=0, device=CPU,
                           purpose="train")
    pol = ScriptedPolicy(N)
    col = CollectorV3("cramped_room", partner, pol, N, H, ego_seat_mode="carroll", seat_seed=0,
                      obs_encoding="modern26")
    rp = make_replay_for(col, capacity=N * 500, deter=pol.deter, stoch=pol.stoch)
    seat = int(carroll_seat_sequence(1)[0])
    for _ in range(T):
        col.step(rp)
    for t in range(T):
        for i in range(N):
            assert np.array_equal(rp.data["obs"][i, t].astype(np.float32),
                                  reference(col.env.mdp, record_states[t][i], seat, H))


def test_ppo_bc_learner_and_self_play_partner_receive_the_common_observation(record_states, monkeypatch, tmp_path):
    from ppo_bc import train as TR
    from ppo_bc.model import CarrollPPONet
    calls = []
    real = CarrollPPONet.step

    def spy(self, x):
        calls.append(x.detach().cpu().numpy().copy())
        return real(self, x)
    monkeypatch.setattr(CarrollPPONet, "step", spy)
    TR.main(["--layout", "cramped_room", "--seed", "3", "--device", "cpu", "--num-envs", "2",
             "--total-env-steps", "3200", "--minibatches", "2", "--shaping-horizon", "1600",
             "--sp-horizon", "800", "2400", "--eval-every", "100", "--save-every", "100",
             "--out-dir", str(tmp_path / "r"), "--stop-after-iterations", "1"])
    from human_proxy.features import make_mdp
    mdp = make_mdp("cramped_room")
    seat = int(carroll_seat_sequence(1)[0])           # iteration 1 is all self-play (p = 1)
    assert len(record_states) == 400 and len(calls) == 800
    for t in range(400):
        learner, partner = calls[2 * t], calls[2 * t + 1]
        for i in range(2):
            assert np.array_equal(learner[i], reference(mdp, record_states[t][i], seat, 400))
            assert np.array_equal(partner[i], reference(mdp, record_states[t][i], 1 - seat, 400))


@pytest.mark.parametrize("ego_seat", [0, 1])
def test_evaluation_ego_receives_the_common_observation(ego_seat, record_states):
    from rssm.eval import evaluate
    rec = Recorder()
    partner = make_partner("carroll_bc", BC, layout="cramped_room", num_envs=2, seed=0, device=CPU,
                           purpose="monitor")
    with redirect_stdout(io.StringIO()):
        evaluate(rec, partner, "cramped_room", num_episodes=2, horizon=60, num_envs=2, seed=0,
                 ego_seat=ego_seat, obs_encoding="modern26")
    from human_proxy.features import make_mdp
    mdp = make_mdp("cramped_room")
    assert len(rec.obs) == len(record_states) == 60
    for t in range(60):
        for i in range(2):
            assert np.array_equal(rec.obs[t][i], reference(mdp, record_states[t][i], ego_seat, 60))


# ------------------------------------------------------------------ safeguards
def test_ppo_bc_checkpoint_with_inconsistent_observation_record_is_refused(tmp_path):
    from ppo_bc.train import load_policy
    from ppo_bc.model import CarrollPPONet
    from carroll.layouts import ppo_bc_config
    cfg = {**ppo_bc_config("cramped_room", "configured"), "obs_encoding": "modern26"}
    net = CarrollPPONet(26, 5, 4, 6)
    good = {"algo": "ppo_bc", "obs_shape": (26, 5, 4), "obs_encoding": "modern26", "config": cfg,
            "model": net.state_dict()}
    torch.save(good, tmp_path / "good.pt")
    load_policy(str(tmp_path / "good.pt"))
    for bad in ({**good, "obs_encoding": "carroll2019"}, {**good, "obs_shape": (20, 5, 4)},
                {**good, "config": {**cfg, "obs_encoding": "carroll2019"}}):
        torch.save(bad, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match="inconsistent observation"):
            load_policy(str(tmp_path / "bad.pt"))


TINY = ["--layout", "cramped_room", "--partner-type", "carroll_bc", "--partner-model", BC, "--cpu",
        "--seed", "1", "--preset", "tiny", "--total-env-steps", "40", "--num-envs", "2", "--env-horizon", "20",
        "--batch-size", "2", "--batch-length", "8", "--train-ratio", "16", "--replay-capacity", "400",
        "--log-every", "40", "--eval-every", "1000", "--save-every", "40", "--resume-every", "0",
        "--train-ego-seat", "carroll"]


def test_dv3_checkpoints_record_the_encoding_and_the_monitoring_cli_plays_with_it(tmp_path, monkeypatch):
    """A tiny DV3 run records modern26 (partner.json, checkpoints); rssm.eval (monitoring-type re-evaluation) loads
    its actor through the DV3 dispatch and plays with that encoding. The DV3 trainer accepts no other encoding."""
    from rssm.dv3 import train as T
    run = tmp_path / "run"
    with redirect_stdout(io.StringIO()):
        T.main(TINY + ["--obs-encoding", "modern26", "--out-dir", str(run)])
    assert json.load(open(run / "partner.json"))["obs_encoding"] == "modern26"
    wm = torch.load(run / "dreamer_wm_step40.pt", weights_only=False)
    assert wm["args"]["obs_encoding"] == "modern26" and tuple(wm["obs_shape"])[0] == 26
    with pytest.raises(SystemExit), __import__("contextlib").redirect_stderr(io.StringIO()):
        T.build_parser().parse_args(TINY + ["--obs-encoding", "carroll2019", "--out-dir", str(tmp_path / "x")])
    from rssm import eval as E
    monkeypatch.setattr(sys, "argv", ["prog", "--ac", str(run / "dreamer_actor_step40.pt"), "--partner-type",
                                      "carroll_bc", "--partner-model", BC, "--layout", "cramped_room",
                                      "--num-episodes", "2", "--num-envs", "2", "--horizon", "20", "--cpu",
                                      "--out-json", str(tmp_path / "e.json")])
    with redirect_stdout(io.StringIO()):
        E.main()
    assert json.load(open(tmp_path / "e.json"))["n_episodes"] == 2


def test_launcher_final_stage_refuses_a_run_with_another_encoding(tmp_path):
    import argparse
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import run_carroll_experiment as rce
    out = tmp_path / "cp1_ppo_bc_s0"
    out.mkdir()
    (out / "run_complete.json").write_text("{}")
    (out / "config.json").write_text(json.dumps({"config": {"obs_encoding": "carroll2019"}}))
    args = argparse.Namespace(python="py", layout="cramped_room", seed=0, smoke=False, runs_root=str(tmp_path),
                              algos=["ppo_bc"])
    assert rce.recorded_obs_encoding("ppo_bc", str(out)) == "carroll2019"
    with pytest.raises(SystemExit, match="common encoding is modern26"):
        rce.stage_final(args, {"final": {}})

