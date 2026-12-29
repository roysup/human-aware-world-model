"""Checks for the human-proxy pipeline.  Run:  python -m pytest human_proxy -q

Needs only the files committed in human_proxy/data and bc_models/carroll_recipe_cramped_room
(the original 2019 repo is NOT needed for these tests).
"""
import json
import os

import numpy as np
import pytest

from human_proxy import paths
from human_proxy.bc import MLP, CarrollBCAgent


def test_frozen_split_hashes():
    from human_proxy.freeze_split import check
    df, man = check()
    assert man["n_joint_timesteps"] == {"bc_train": 9564, "h_proxy": 9626}
    tr = sorted(g["session"] for g in man["games"] if g["split"] == "bc_train")
    hp = sorted(g["session"] for g in man["games"] if g["split"] == "h_proxy")
    assert tr == [1, 3, 4, 10, 11, 12, 18, 22]
    assert hp == [2, 13, 14, 15, 17, 19, 20, 23]


def test_features_match_original_2019_code():
    from human_proxy.features import verify
    assert verify()


def test_gradients():
    m = MLP(10, 0)
    for W in m.W:
        W *= 20
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((7, 10)), rng.integers(0, 6, 7)
    _, gW, _ = m.loss_and_grads(x, y)
    eps = 1e-6
    for i in range(3):
        m.W[i][0, 0] += eps
        lp, _, _ = m.loss_and_grads(x, y)
        m.W[i][0, 0] -= 2 * eps
        lm, _, _ = m.loss_and_grads(x, y)
        m.W[i][0, 0] += eps
        assert abs((lp - lm) / (2 * eps) - gW[i][0, 0]) < 1e-6


def test_unstuck_rule_matches_2019_semantics():
    m = MLP(4, 0)
    m.W[-1][:] = 0
    m.b[-1][:] = [10, 0, 0, 0, 0, 0]          # almost always NORTH
    ag = CarrollBCAgent(m, rng=np.random.default_rng(0))
    po = ((1, 1), (0, -1))                      # position never changes -> stuck from step 5
    acts = [ag.act(np.zeros(4), po) for _ in range(8)]
    assert acts[:4] == [0, 0, 0, 0]
    assert acts[4] != 0                         # last 3 actions (all NORTH) are excluded
    assert ag.n_stuck == 4


# ---------------------------------------------------------------- other Carroll layouts
# Released 2019 split (clean_{train,test}_trials.pkl): number of BC_train / H_proxy games.
SPLIT_GAMES = {"cramped_room": (8, 8), "asymmetric_advantages": (9, 8), "coordination_ring": (8, 8),
               "forced_coordination": (6, 6), "counter_circuit_o_1order": (8, 7)}
ALL_LAYOUTS = os.environ.get("HUMAN_PROXY_ALL_LAYOUTS") == "1"


@pytest.mark.parametrize("layout", list(SPLIT_GAMES))
def test_frozen_split_every_layout(layout):
    from human_proxy.freeze_split import check_layout
    df, man = check_layout(layout)
    n = [sum(g["split"] == s for g in man["games"]) for s in ("bc_train", "h_proxy")]
    assert tuple(n) == SPLIT_GAMES[layout]
    assert man.get("layout", "cramped_room") == layout
    tr = {g["session"] for g in man["games"] if g["split"] == "bc_train"}
    hp = {g["session"] for g in man["games"] if g["split"] == "h_proxy"}
    assert not tr & hp


@pytest.mark.parametrize("layout", ["asymmetric_advantages"] + (
    ["coordination_ring", "forced_coordination", "counter_circuit_o_1order"] if ALL_LAYOUTS else []))
def test_features_match_original_2019_code_other_layouts(layout):
    from human_proxy.features import verify
    assert verify(layout)


APPROVED = {"cramped_room": (5415, 2652), "asymmetric_advantages": (1965, 1965), "coordination_ring": (5415, 6440)}


@pytest.mark.parametrize("layout", list(SPLIT_GAMES))
def test_approved_manual_selections_are_the_pins(layout):
    """The manual selections are recorded with their hashes and evidence and are exactly the
    pinned partners; the two deferred layouts have no pins."""
    import sys
    sys.path.insert(0, paths.REPO_ROOT)
    from rssm.partners import SELECTED_BC_TRAIN_BY_LAYOUT, DEFERRED_LAYOUTS, model_dir, sha256_file
    from rssm.final_eval import SELECTED_H_PROXY_BY_LAYOUT
    if layout not in APPROVED:
        assert layout in DEFERRED_LAYOUTS and layout not in SELECTED_BC_TRAIN_BY_LAYOUT
        assert layout not in SELECTED_H_PROXY_BY_LAYOUT
        with pytest.raises(ValueError, match="deferred"):
            model_dir(layout)
        assert not os.path.exists(os.path.join(paths.carroll_recipe_dir(layout), "manual_selection.json"))
        return
    d = paths.carroll_recipe_dir(layout)
    assert os.path.abspath(model_dir(layout)) == os.path.abspath(d)
    rec = json.load(open(os.path.join(d, "manual_selection.json")))
    b, h = APPROVED[layout]
    assert rec["status"] == "approved" and rec["layout"] == layout
    assert (rec["bc_train"]["file"], rec["h_proxy"]["file"]) == (f"bc_train_seed{b}.npz", f"h_proxy_seed{h}.npz")
    for k, reg in (("bc_train", SELECTED_BC_TRAIN_BY_LAYOUT), ("h_proxy", SELECTED_H_PROXY_BY_LAYOUT)):
        assert reg[layout]["file"] == rec[k]["file"]
        assert sha256_file(os.path.join(d, rec[k]["file"])) == rec[k]["sha256"] == reg[layout]["sha256"]
        assert rec[k]["selfplay_100"]["n_games"] == 100 and rec[k]["selfplay_100"]["eval_seed"] == 64
        assert sha256_file(rec[k]["selfplay_100"]["record"]) == rec[k]["selfplay_100"]["record_sha256"]
    pe = rec["pair_evaluation_40"]
    assert pe["eval_seed"] == 8 and pe["n_games_per_condition"] == 40 and len(pe["conditions"]) == 4
    assert sha256_file(pe["record"]) == pe["record_sha256"]
    assert rec["same_seed_pair"] == (b == h)


# ---------------------------------------------------------------- Carroll's released recipe
def test_carroll_recipe_trainer_applies_the_recorded_settings(monkeypatch):
    """Tiny data: the trainer uses the 85/15 sample split, the fixed epochs, batch 64 with the partial last
    minibatch, TF-semantics Adam (lr 1e-3, eps 1e-8), the recorded RNG streams, and keeps the FINAL epoch."""
    import math
    from human_proxy import train_bc_carroll as T
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((203, 8)), rng.integers(0, 6, 203)
    sizes = []
    real = MLP.loss_and_grads

    def spy(self, xb, yb):
        sizes.append(len(yb))
        return real(self, xb, yb)
    monkeypatch.setattr(MLP, "loss_and_grads", spy)
    model, info = T.train_carroll(x, y, seed=5415, epochs=3, dataset="h_proxy")
    n_train = int(0.85 * 203)
    assert (info["n_train"], info["n_val"]) == (n_train, 203 - n_train)
    assert info["n_gradient_steps"] == len(sizes) == 3 * math.ceil(n_train / 64) == info["adam_steps"]
    assert set(sizes) == {64, n_train % 64} and info["epochs_run"] == 3 and len(info["curve"]) == 3
    assert info["rng"] == {"scheme": "seed_group_v2", "init": "SeedSequence([5415, 2, 1])",
                           "split": "SeedSequence([5415, 2, 2])", "shuffle": "SeedSequence([5415, 2, 3])", "group_id": 2}
    # final epoch kept: replaying the recorded recipe by hand gives the same weights
    monkeypatch.setattr(MLP, "loss_and_grads", real)
    (init_ss, split_ss, shuffle_ss), _ = T.rng_streams(5415, "h_proxy")
    tr, va = T.split_indices(203, split_ss)
    m2 = MLP(8, init_ss)
    opt = T.TFAdamNP(m2.params())
    assert (opt.lr, opt.eps, opt.b1, opt.b2) == (1e-3, 1e-8, 0.9, 0.999)
    r = np.random.default_rng(shuffle_ss)
    for _ in range(3):
        order = tr[r.permutation(len(tr))]
        for i in range(0, len(order), 64):
            _, gW, gb = m2.loss_and_grads(x[order[i:i + 64]], y[order[i:i + 64]])
            opt.step(gW + gb)
    for a, b in zip(model.params(), m2.params()):
        assert np.array_equal(a, b)


def test_rng_streams_are_independent_per_group_and_reproducible():
    """seed_group_v2: BC_train and H_proxy of the same seed share no stream (different initial weights, split
    and shuffling), every model is reproducible on its own and independent of training order;
    seed_only_v1 (used for the 50 earlier candidates) shared them."""
    from human_proxy import train_bc_carroll as T
    (ib, sb, fb), _ = T.rng_streams(2652, "bc_train")
    (ih, sh, fh), _ = T.rng_streams(2652, "h_proxy")
    wb, wh = MLP(64, ib).W[0], MLP(64, ih).W[0]
    assert not np.allclose(wb, wh) and abs(float((wb * wh).sum() / np.linalg.norm(wb) / np.linalg.norm(wh))) < 0.1
    assert list(T.split_indices(500, sb)[1]) != list(T.split_indices(500, sh)[1])
    assert not np.array_equal(np.random.default_rng(fb).permutation(400), np.random.default_rng(fh).permutation(400))
    assert np.array_equal(MLP(64, T.rng_streams(2652, "bc_train")[0][0]).W[0], wb)       # reproducible alone
    rng = np.random.default_rng(1)
    x, y = rng.standard_normal((150, 8)), rng.integers(0, 6, 150)
    h_first, _ = T.train_carroll(x, y, 2652, 2, dataset="h_proxy")
    T.train_carroll(x, y, 2652, 2, dataset="bc_train")
    h_second, _ = T.train_carroll(x, y, 2652, 2, dataset="h_proxy")
    assert all(np.array_equal(a, b) for a, b in zip(h_first.params(), h_second.params()))
    (lb, _, _), _ = T.rng_streams(2652, "bc_train", "seed_only_v1")
    (lh, _, _), _ = T.rng_streams(2652, "h_proxy", "seed_only_v1")
    assert np.array_equal(MLP(64, lb).W[0], MLP(64, lh).W[0])                           # the legacy sharing


def test_existing_candidates_match_the_legacy_rng_description():
    """The 50 earlier candidates were trained with seed_only_v1: their recorded validation indices are
    reproduced by that scheme's split stream (no training needed). They are never retrained."""
    import hashlib
    import sys
    from human_proxy import train_bc_carroll as T
    from human_proxy.train_bc_carroll import build_xy, _features
    d = paths.carroll_recipe_dir("cramped_room")
    if not os.path.exists(os.path.join(d, "features_corrected.npz")):
        pytest.skip("Carroll-recipe models not present")
    sys.path.insert(0, paths.REPO_ROOT)
    df, man, feats = _features(d, "corrected", "cramped_room")
    for ds in ("bc_train", "h_proxy"):
        _, y, _ = build_xy(df, feats, ds)
        _, meta = MLP.load(os.path.join(d, f"{ds}_seed5415.npz"))
        assert T.rng_scheme_of(meta) == "seed_only_v1"
        (_, split_ss, _), desc = T.rng_streams(5415, ds, "seed_only_v1")
        _, va = T.split_indices(len(y), split_ss)
        assert hashlib.sha256(np.sort(va).astype(np.int64).tobytes()).hexdigest() == meta["split"]["val_indices_sha256"]
        assert meta["split"]["stream"] == desc["split"]


def test_trainer_refuses_to_mix_rng_schemes(tmp_path):
    from human_proxy import train_bc_carroll as T
    d = tmp_path / "carroll_recipe_cramped_room"
    d.mkdir()
    MLP(64, 5415).save(str(d / "bc_train_seed5415.npz"), {"recipe": T.RECIPE, "dataset": "bc_train", "seed": 5415})
    with pytest.raises(SystemExit, match="mix schemes"):
        T.main(["--layout", "cramped_room", "--out-dir", str(d), "--datasets", "h_proxy", "--seeds", "5415"])


def test_tf_adam_numpy_matches_tf_semantics():
    from human_proxy.train_bc_carroll import TFAdamNP
    p = [np.array([1.0, -2.0])]
    opt = TFAdamNP(p, lr=0.1, eps=1e-8)
    g = [np.array([0.5, -1.0])]
    opt.step(g)
    lr_t = 0.1 * np.sqrt(1 - 0.999) / (1 - 0.9)
    m, v = 0.1 * g[0], 0.001 * g[0] ** 2
    assert np.allclose(p[0], np.array([1.0, -2.0]) - lr_t * m / (np.sqrt(v) + 1e-8))


def test_carroll_recipe_never_writes_the_cv_recipe_directory(tmp_path):
    from human_proxy import train_bc_carroll as T
    with pytest.raises(SystemExit, match="CV-recipe"):
        T.main(["--layout", "cramped_room", "--out-dir", paths.model_dir("cramped_room")])
    with pytest.raises(SystemExit, match="CV-recipe"):
        T.main(["--layout", "cramped_room", "--out-dir", str(tmp_path / "carroll_paper_split_x")])
    assert paths.carroll_recipe_dir("cramped_room") != paths.model_dir("cramped_room")


@pytest.mark.parametrize("layout", list(SPLIT_GAMES))
def test_carroll_recipe_models_and_selection_reproduce(layout):
    """Once the Carroll-recipe models exist: their metadata record the recipe actually applied. (The manual
    selections in force are checked by test_approved_manual_selections_are_the_pins.)"""
    import math
    import sys
    sys.path.insert(0, paths.REPO_ROOT)
    from carroll.layouts import BC_EPOCHS
    d = paths.carroll_recipe_dir(layout)
    if not os.path.exists(os.path.join(d, "models_manifest.json")):
        pytest.skip("Carroll-recipe models not trained for this layout")
    man = json.load(open(os.path.join(d, "models_manifest.json")))
    import hashlib
    _sha256 = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    for m in man["models"]:
        _, meta = MLP.load(os.path.join(d, m["file"]))
        assert _sha256(os.path.join(d, m["file"])) == m["sha256"]
        assert meta["recipe"] == "carroll_release_v1" and meta["layout"] == layout
        assert meta["epochs"] == BC_EPOCHS[layout] and meta["final_epoch_kept"]
        assert meta["feature_mode"] == "corrected" and meta["feature_dim"] == 64 and meta["batch"] == 64
        assert meta["adam"]["eps"] == 1e-8 and meta["lr"] == 1e-3
        sp = meta["split"]
        assert sp["train_fraction"] == 0.85 and sp["n_train"] == int(0.85 * meta["n_samples"])
        assert meta["n_gradient_steps"] == meta["epochs"] * math.ceil(sp["n_train"] / 64)
        assert len(meta["curve"]) == meta["epochs"]


# ---------------------------------------------------------------- review material for the manual choice
def test_review_replay_is_exactly_eval_bc_play():
    """review_candidates.play_with_records = eval_bc.play (same games), plus events and frames; the event
    log agrees with the rewards (20 per delivery, by seat); a tampered record is detected."""
    from human_proxy.eval_bc import play
    from human_proxy.features import make_mdp
    from human_proxy.review_candidates import play_with_records, summarize_games, representative_games
    m, meta = MLP.load(os.path.join(paths.DEFAULT_MODEL_DIR, "bc_train_seed2652.npz"))
    mdp = make_mdp("cramped_room")
    ref = play(m, m, "x", "x", 3, mdp=mdp)
    games, trajs = play_with_records(m, m, "x", "x", 3, record={1}, mdp=mdp, expected=ref)
    for a, b in zip(ref, games):
        assert {k: a[k] for k in a} == {k: b[k] for k in a}
        assert [20 * d for d in b["events"]["soup_delivery"]] == b["sparse_by_seat"]
    fr = trajs[1]
    assert len(fr) == 401 and set(trajs) == {1} and fr[0]["p"][0][:2] == list(mdp.start_player_positions[0])
    assert sum(sum(f["r"]) for f in fr[:-1]) == games[1]["sparse"] and "a" not in fr[-1]
    s = summarize_games(games)
    assert s["n_games"] == 3 and s["seat"][0]["deliveries_per_game"] * 20 == pytest.approx(np.mean([g["sparse_by_seat"][0] for g in games]))
    assert representative_games([20, 60, 0, 40, 40]) == {"median": 3, "best": 1, "worst": 2}
    bad = [dict(g) for g in ref]
    bad[2]["sparse"] = bad[2]["sparse"] + 20
    with pytest.raises(RuntimeError, match="differs"):
        play_with_records(m, m, "x", "x", 3, mdp=mdp, expected=bad)


@pytest.mark.parametrize("layout", list(SPLIT_GAMES))
def test_review_pages_and_records(layout):
    """Once built: every candidate's review record replays its stored self-play (checked when it was made)
    and the layout page embeds all 10 candidates with three trajectories each; nothing is selected."""
    from human_proxy.review_candidates import review_dir, REVIEW_DIR
    page = os.path.join(REVIEW_DIR, f"{layout}.html")
    if not os.path.exists(page):
        pytest.skip("review pages not built")
    import re
    html = open(page, encoding="utf-8").read()
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))
    assert len(data["candidates"]) == 10 and {c["dataset"] for c in data["candidates"]} == {"bc_train", "h_proxy"}
    for c in data["candidates"]:
        rec = json.load(open(os.path.join(review_dir(layout), f"selfplay_{c['tag']}.json")))
        stored = json.load(open(os.path.join(paths.carroll_recipe_dir(layout), "selfplay", f"{c['tag']}.json")))
        assert [g["sparse"] for g in rec["games"]] == [g["sparse"] for g in stored["games"]]
        assert set(c["trajectories"]) == {str(v) for v in c["representative"].values()}
        assert all(len(f) == 401 for f in c["trajectories"].values())
    assert "recommend" not in html.lower().replace("nothing here is a recommendation", "")
    assert len(data["pairs"]) == 25 and sum(p["same_seed"] for p in data["pairs"]) == 5
    assert "All 25 pairings are eligible" in html


def test_pair_evaluation_is_carrolls_40_game_protocol_for_any_pairing(tmp_path, monkeypatch):
    """paireval runs Carroll's chosen-pair evaluation (each model in self-play, BC_train in P0 and in P1) with
    40 games per condition by default and eval seed 8, for ANY of the 25 pairings, same-seed ones included."""
    import shutil
    from human_proxy import review_candidates as R
    src = paths.carroll_recipe_dir("cramped_room")
    if not os.path.exists(os.path.join(src, "bc_train_seed5415.npz")):
        pytest.skip("Carroll-recipe models not present")
    d = tmp_path / "carroll_recipe_cramped_room"
    d.mkdir()
    for n in ("bc_train_seed5415.npz", "h_proxy_seed5415.npz"):
        shutil.copy(os.path.join(src, n), d / n)
    monkeypatch.setattr(R.paths, "carroll_recipe_dir", lambda layout: str(d))
    assert R.PAIR_EVAL_GAMES == 40 and R.PAIR_EVAL_SEED == 8
    R.cmd_paireval("cramped_room", [(5415, 5415)], n_games=2)
    rec = json.load(open(d / "review" / "paireval_bc_train_seed5415__h_proxy_seed5415.json"))
    assert rec["same_seed_pair"] and rec["eval_seed"] == 8 and rec["n_games_per_condition"] == 2
    c = rec["conditions"]
    assert set(c) == {"bc_train_selfplay", "h_proxy_selfplay", "bc_train_P0", "h_proxy_P0"}
    assert (c["bc_train_P0"]["seat0"], c["bc_train_P0"]["seat1"]) == ("bc_train_seed5415", "h_proxy_seed5415")
    assert (c["h_proxy_P0"]["seat0"], c["h_proxy_P0"]["seat1"]) == ("h_proxy_seed5415", "bc_train_seed5415")
    assert all(v["summary"]["n_games"] == 2 and set(v["trajectories"]) == {str(i) for i in v["representative"].values()}
               for v in c.values())
