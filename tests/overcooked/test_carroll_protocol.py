"""Tests for the Carroll et al. (2019) protocol module (overcooked/)."""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from overcooked.layouts import LAYOUTS, LAYOUT_ORDER, get_layout, ppo_bc_config   # noqa: E402
from overcooked.seats import CarrollSeatSequence, carroll_seat_sequence             # noqa: E402
from overcooked import schedules as S  # noqa: E402
from overcooked.encoding import lossless_state_encoding_2019, NUM_CHANNELS          # noqa: E402
FIX_DIR = os.path.join(REPO, "tests", "overcooked", "fixtures")


def enc_hash(enc) -> str:
    """Hash of a (2, W, H, 20) encoding; values are small non-negative ints. (The same hash as the fixture
    generator's, which is not included.)"""
    a = np.asarray(enc)
    assert a.min() >= 0 and a.max() < 256
    return hashlib.sha1(a.astype(np.uint8).tobytes()).hexdigest()[:20]


HARL = os.path.join(os.path.dirname(REPO), "human_aware_rl")


def _mdp(layout):
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    return OvercookedGridworld.from_layout_name(layout, old_dynamics=True)


# ----------------------------------------------------------------------------- layouts
def test_layout_registry_and_ppo_bc_accounting():
    assert LAYOUT_ORDER == ["cramped_room", "asymmetric_advantages", "coordination_ring",
                            "forced_coordination", "counter_circuit_o_1order"]
    with pytest.raises(ValueError, match="tomato"):
        get_layout("counter_circuit")
    assert get_layout("random3").modern == "counter_circuit_o_1order"
    # Carroll's accounting (ppo2.py:135): nupdates = total // 12000; minibatch sizes = paper Table 3.
    want = {"cramped_room": (666, 7_992_000, 1200), "asymmetric_advantages": (833, 9_996_000, 1000),
            "coordination_ring": (1333, 15_996_000, 800), "forced_coordination": (750, 9_000_000, 800),
            "counter_circuit_o_1order": (1000, 12_000_000, 800)}
    for name, (nu, total, mb) in want.items():
        c = ppo_bc_config(name)
        assert (c["NUM_UPDATES"], c["TOTAL_ENV_STEPS"], c["MINIBATCH_SIZE"]) == (nu, total, mb)
        assert c["BATCH_SIZE"] == 400 and c["sim_threads"] == 30 and c["STEPS_PER_UPDATE"] == 8
        assert (c["ENTROPY"], c["GAMMA"], c["LAM"], c["CLIPPING"], c["MAX_GRAD_NORM"]) == (0.1, 0.99, 0.98, 0.05, 0.1)
    cr = ppo_bc_config("cramped_room")
    assert (cr["LR"], cr["LR_ANNEALING"], cr["VF_COEF"], cr["REW_SHAPING_HORIZON"], cr["SELF_PLAY_HORIZON"]) == \
        (1e-3, 3, 0.5, 1e6, [5e5, 3e6])
    assert ppo_bc_config("forced_coordination")["SELF_PLAY_HORIZON"] is None


@pytest.mark.parametrize("modern", LAYOUT_ORDER)
def test_layout_identical_to_2019_file(modern):
    """Grid (hence start positions and terrain) and soup rules equal Carroll's 2019 layout file."""
    path = os.path.join(HARL, "overcooked_ai", "overcooked_ai_py", "data", "layouts",
                        f"{get_layout(modern).layout_2019}.layout")
    if not os.path.exists(path):
        pytest.skip("Carroll's 2019 repository is not cloned next to this one")
    old = ast.literal_eval(open(path).read())
    grid_2019 = [r.strip() for r in old["grid"].split("\n")]
    mdp = _mdp(modern)
    terrain = ["".join(row) for row in mdp.terrain_mtx]
    starts = {int(c): (x, y) for y, r in enumerate(grid_2019) for x, c in enumerate(r) if c in "12"}
    assert [r.replace("1", " ").replace("2", " ") for r in grid_2019] == terrain
    assert [p.position for p in mdp.get_standard_start_state().players] == [starts[1], starts[2]]
    from overcooked_ai_py.mdp.overcooked_mdp import Recipe
    r = Recipe(("onion", "onion", "onion"))
    assert (old["cook_time"], old["num_items_for_soup"], old["delivery_reward"]) == (r.time, 3, r.value) == (20, 3, 20)
    assert old["start_order_list"] is None and [o["ingredients"] for o in mdp.start_all_orders] == [["onion"] * 3]


# ----------------------------------------------------------------------------- seats
def test_carroll_seat_sequence():
    """Learner seat per training episode: draws 3, 4, ... of RandomState(0).choice([0, 1])."""
    seq = carroll_seat_sequence(20)
    assert seq.tolist() == [1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1]
    rs = np.random.RandomState(0)
    raw = [int(rs.choice([0, 1])) for _ in range(702)]
    assert carroll_seat_sequence(700).tolist() == raw[2:]
    # unaffected by any other use of numpy's global RNG
    np.random.seed(123); np.random.random(10)
    assert carroll_seat_sequence(20).tolist() == seq.tolist()
    # resumable
    a = CarrollSeatSequence(); [a.next() for _ in range(37)]
    b = CarrollSeatSequence(); b.load_state_dict(json.loads(json.dumps(a.state_dict())))
    assert [a.next() for _ in range(50)] == [b.next() for _ in range(50)] and a.episodes_drawn == b.episodes_drawn


# ----------------------------------------------------------------------------- schedules
def test_schedules_match_carroll_ppo2():
    nb = 12000
    # reward shaping, cramped_room (horizon 1e6): batch 1 uses 1, batch k uses 1 - (k-1)*0.012
    assert S.shaping_for_iteration(1, nb, 1e6) == 1.0
    assert S.shaping_for_iteration(84, nb, 1e6) == pytest.approx(0.004)
    assert S.shaping_for_iteration(85, nb, 1e6) == 0
    assert S.shaping_factor(500_000, 1e6) == pytest.approx(0.5)
    # self-play, [5e5, 3e6]: 1 until 500k, then linear to 0 at 3M (evaluated after each update)
    sp = [5e5, 3e6]
    assert S.self_play_for_iteration(1, nb, sp) == 1.0
    assert S.self_play_for_iteration(42, nb, sp) == 1          # x = 492,000
    assert S.self_play_for_iteration(43, nb, sp) == pytest.approx(1 - 4000 / 2.5e6)
    assert S.self_play_for_iteration(250, nb, sp) == pytest.approx(1 - 2_488_000 / 2.5e6)
    assert S.self_play_for_iteration(251, nb, sp) == 0          # x = 3,000,000
    assert S.self_play_for_iteration(5, nb, None) == 0.0
    for x in np.arange(0, 4e6, 12000):
        p = S.self_play_probability(x, sp)
        assert p == (1 if x < 5e5 else max(1 - (x - 5e5) / 2.5e6, 0)) or abs(p - (1 - (x - 5e5) / 2.5e6)) < 1e-12
    # learning rate: 1e-3 at update 1, linear towards 1e-3/3 (frac = 1 - (u-1)/N)
    assert S.learning_rate(1, 666, 1e-3, 3) == pytest.approx(1e-3)
    assert S.learning_rate(666, 666, 1e-3, 3) == pytest.approx(1e-3 / 3 + (2e-3 / 3) / 666)
    assert S.learning_rate(334, 666, 1e-3, 3) == pytest.approx(1e-3 / 3 + (2e-3 / 3) * (1 - 333 / 666))


# ----------------------------------------------------------------------------- encoding
def _fixture(layout):
    path = os.path.join(FIX_DIR, f"encoding_2019_{layout}.json.gz")
    with gzip.open(path, "rt") as f:
        return json.load(f)


FIXTURE_LAYOUTS = ("cramped_room", "coordination_ring", "counter_circuit_o_1order")   # fixtures of this release


@pytest.mark.parametrize("layout", FIXTURE_LAYOUTS)
def test_encoding_and_dynamics_match_carroll_2019(layout):
    """Replaying the fixture's joint actions with the modern engine (old_dynamics) and encoding
    with our port reproduces, at every step, the hash of Carroll's 2019 encoding of both players
    and the 2019 sparse and shaped rewards (fixtures generated with the 2019 code)."""
    from overcooked_ai_py.mdp.actions import Action
    fx = _fixture(layout)
    mdp = _mdp(layout)
    n = 0
    for g, game in enumerate(fx["actions"]):
        s = mdp.get_standard_start_state()
        assert enc_hash(lossless_state_encoding_2019(mdp, s)) == fx["hash_start"][g]
        for t, ja in enumerate(game):
            s, info = mdp.get_state_transition(s, tuple(Action.ALL_ACTIONS[a] for a in ja))
            assert sum(info["sparse_reward_by_agent"]) == fx["sparse"][g][t], (g, t)
            assert sum(info["shaped_reward_by_agent"]) == fx["shaped"][g][t], (g, t)
            assert enc_hash(lossless_state_encoding_2019(mdp, s)) == fx["hash"][g][t], (g, t)
            n += 1
    ev = fx["events"]
    assert n == 1600 and ev["deliveries"] >= 5 and ev["steps_soup_held_and_pot_nonempty"] >= 10, ev


def test_encoding_quirk_held_object_hides_same_type():
    """2019 behaviour reproduced: while a player holds a soup, soups in pots are not encoded."""
    from overcooked_ai_py.mdp.overcooked_mdp import SoupState, ObjectState
    mdp = _mdp("asymmetric_advantages")
    s = mdp.get_standard_start_state()
    pot = mdp.get_pot_locations()[0]
    s.add_object(SoupState.get_soup(pot, num_onions=2, num_tomatoes=0, finished=False))
    e = lossless_state_encoding_2019(mdp, s)
    assert e[0][pot + (15,)] == 2
    s.players[0].set_object(SoupState.get_soup(s.players[0].position, num_onions=3, num_tomatoes=0,
                                               cooking_tick=20, finished=True))
    e = lossless_state_encoding_2019(mdp, s)
    assert e[0][pot + (15,)] == 0 and e[0][s.players[0].position + (17,)] == 1
    # the modern encoding would still show the pot
    assert mdp.lossless_state_encoding(s)[0].sum() > 0


@pytest.mark.parametrize("layout", ["cramped_room", "coordination_ring"])
def test_encoding_is_player_centric(layout):
    """Channel 0/1 = own/other position, 2-5/6-9 = own/other orientation for either player;
    swapping the players in a state swaps the two observations exactly."""
    from overcooked_ai_py.mdp.actions import Action, Direction
    fx = _fixture(layout)
    mdp = _mdp(layout)
    s = mdp.get_standard_start_state()
    for ja in fx["actions"][0][:200]:
        s, _ = mdp.get_state_transition(s, tuple(Action.ALL_ACTIONS[a] for a in ja))
        e = lossless_state_encoding_2019(mdp, s)
        assert e.shape == (2,) + mdp.shape + (NUM_CHANNELS,)
        for k in (0, 1):
            me, ot = s.players[k], s.players[1 - k]
            assert np.argwhere(e[k][..., 0]).tolist() == [list(me.position)]
            assert np.argwhere(e[k][..., 1]).tolist() == [list(ot.position)]
            assert e[k][me.position + (2 + Direction.DIRECTION_TO_INDEX[me.orientation],)] == 1
            assert e[k][ot.position + (6 + Direction.DIRECTION_TO_INDEX[ot.orientation],)] == 1
        t = s.deepcopy(); t.players = tuple(reversed(t.players))
        et = lossless_state_encoding_2019(mdp, t)
        assert np.array_equal(e[0], et[1]) and np.array_equal(e[1], et[0])


def test_as_run_loss_coefficients():
    """Carroll's runs used ppo2.learn's defaults for the loss coefficients (create_model does not pass
    them; update_model's model_fn returns the existing graph): entropy 0, VF 0.5, max-grad-norm 0.5."""
    from overcooked.layouts import AS_RUN_COEFS
    for name in LAYOUT_ORDER:
        c = ppo_bc_config(name, "as_run")
        assert (c["ENTROPY"], c["VF_COEF"], c["MAX_GRAD_NORM"]) == (0.0, 0.5, 0.5) and c["coef_source"] == "as_run"
        k = ppo_bc_config(name)
        assert k["coef_source"] == "configured" and k["configured_coefs"] == c["configured_coefs"]
        assert c["LR"] == k["LR"] and c["CLIPPING"] == k["CLIPPING"] and c["MINIBATCHES"] == k["MINIBATCHES"]
    assert ppo_bc_config("forced_coordination")["configured_coefs"] == {"ENTROPY": 0.1, "VF_COEF": 0.1, "MAX_GRAD_NORM": 0.1}
    with pytest.raises(ValueError):
        ppo_bc_config("cramped_room", "bogus")
    if os.path.exists(os.path.join(HARL, "human_aware_rl", "baselines_utils.py")):
        src = open(os.path.join(HARL, "human_aware_rl", "baselines_utils.py")).read()
        create = src[src.index("def create_model"):src.index("def save_baselines_model")]
        assert "ent_coef" not in create and "vf_coef" not in create and "max_grad_norm" not in create
        assert "def model_fn(**kwargs):\n        return model" in src
        ppo2 = open(os.path.join(HARL, "baselines", "baselines", "ppo2", "ppo2.py")).read()
        assert "ent_coef=0.0" in ppo2 and "vf_coef=0.5,  max_grad_norm=0.5" in ppo2


def test_2019_encoding_respects_count_divisors_on_real_play():
    """On the fixture trajectories (Carroll's BC models, the three layouts of this release) channels 15/16 stay
    within [0, 3] and [0, 20] and every other channel is binary."""
    import gzip, json
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    from overcooked_ai_py.mdp.actions import Action
    for layout in ("cramped_room", "coordination_ring", "counter_circuit_o_1order"):
        fx = json.load(gzip.open(os.path.join(REPO, "tests", "overcooked", "fixtures", f"encoding_2019_{layout}.json.gz"), "rt"))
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
