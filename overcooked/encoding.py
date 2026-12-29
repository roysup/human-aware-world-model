"""Carroll's 20-channel lossless observation, computed from modern overcooked_ai states.

Port of OvercookedGridworld.lossless_state_encoding in Carroll's 2019 overcooked_ai
(human_aware_rl/overcooked_ai/overcooked_ai_py/mdp/overcooked_mdp.py:990-1075). It is
verified bit-for-bit against the 2019 code on all five layouts (tests/overcooked/test_carroll_protocol.py,
against fixtures in tests/overcooked/fixtures/ generated from the 2019 code).

Channels (per player k; "self" = player k, "other" = player 1-k):
     0  self position                 1  other position
   2-5  self orientation (N, S, E, W) at its position
   6-9  other orientation (N, S, E, W)
    10  pot   11 counter   12 onion dispenser   13 dish dispenser   14 serving location
    15  onions_in_pot (0-3, soups in pots)
    16  onions_cook_time (0-20, elapsed cooking ticks of soups in pots)
    17  onion_soup_loc (soups not in a pot: on a counter or held)
    18  dishes   19  onions   (on counters or held)

Reproduced quirk of the 2019 code (see docs/DETAILS.md): objects are
gathered with OvercookedState.all_objects_by_type, which starts from the unowned objects
by type and then dict.update()s it with the player-held objects by type. The update
REPLACES the list of a type, so while a player holds an object of some type, the
unowned objects of that type (on counters or in pots) are absent from the encoding. For
example, while a player holds a soup, the soups in pots (channels 15-16) are not shown.
The modern overcooked_ai merges the lists; this port keeps the 2019 behavior.
"""
from __future__ import annotations

from collections import defaultdict
from typing import List

import numpy as np

from overcooked_ai_py.mdp.actions import Direction

NUM_CHANNELS = 20
CHANNELS: List[str] = (
    ["self_loc", "other_loc"]
    + [f"self_orientation_{i}" for i in range(4)] + [f"other_orientation_{i}" for i in range(4)]
    + ["pot_loc", "counter_loc", "onion_disp_loc", "dish_disp_loc", "serve_loc",
       "onions_in_pot", "onions_cook_time", "onion_soup_loc", "dishes", "onions"])
# Non-binary channels and their maxima (3 onions per soup; cook time 20 on all five layouts).
COUNT_CHANNEL_MAX = {15: 3.0, 16: 20.0}


def _soup_state_2019(soup):
    """(num_onions, cook_time) of a modern SoupState as the 2019 soup state (type, n, cook_time).

    2019 soups start cooking automatically when the third onion is added and count cook_time
    up to the cook time; modern old_dynamics soups do the same with _cooking_tick. A soup that
    is not cooking (fewer than 3 onions) has cook_time 0 in the 2019 representation."""
    ings = soup.ingredients
    if any(i != "onion" for i in ings):
        raise ValueError("Unrecognized soup")       # the 2019 encoder raises for non-onion soups
    cook = soup._cooking_tick if (soup.is_cooking or soup.is_ready) else 0
    return len(ings), int(cook)


def _all_objects_2019(state):
    """state.all_objects_list with 2019 semantics (held objects shadow unowned ones of a type)."""
    unowned = defaultdict(list)
    for obj in state.objects.values():
        unowned[obj.name].append(obj)
    owned = defaultdict(list)
    for p in state.players:
        if p.has_object():
            owned[p.get_object().name].append(p.get_object())
    by_type = dict(unowned)
    by_type.update(owned)
    out = []
    for lst in by_type.values():
        out.extend(lst)
    return out


def lossless_state_encoding_2019(mdp, state) -> np.ndarray:
    """(2, width, height, 20) int array; [k] is player k's observation (2019 layout, HWC)."""
    shape = mdp.shape                     # (width, height), as mdp.shape in 2019
    pots = set(mdp.get_pot_locations())
    base = np.zeros(shape + (5,), dtype=np.int64)
    for c, locs in enumerate((mdp.get_pot_locations(), mdp.get_counter_locations(),
                              mdp.get_onion_dispenser_locations(), mdp.get_dish_dispenser_locations(),
                              mdp.get_serving_locations())):
        for loc in locs:
            base[loc + (c,)] = 1
    var = np.zeros(shape + (5,), dtype=np.int64)
    for obj in _all_objects_2019(state):
        if obj.name == "soup":
            n, ct = _soup_state_2019(obj)
            if obj.position in pots:
                var[obj.position + (0,)] += n
                var[obj.position + (1,)] += ct
            else:
                var[obj.position + (2,)] += 1
        elif obj.name == "dish":
            var[obj.position + (3,)] += 1
        elif obj.name == "onion":
            var[obj.position + (4,)] += 1
        else:
            raise ValueError("Unrecognized object")
    out = np.zeros((2,) + shape + (NUM_CHANNELS,), dtype=np.int64)
    for k in (0, 1):
        for slot, i in enumerate((k, 1 - k)):
            p = state.players[i]
            out[(k,) + p.position + (slot,)] = 1
            o = Direction.DIRECTION_TO_INDEX[p.orientation]
            out[(k,) + p.position + (2 + 4 * slot + o,)] = 1
        out[k, :, :, 10:15] = base
        out[k, :, :, 15:20] = var
    return out


def encode_batch_chw(mdp, states) -> np.ndarray:
    """(N, 2, 20, height?, ...) float32 in the (C, W, H) layout used by overcooked.environment: for each
    state, both players' 2019 encodings transposed from (W, H, C) to (C, W, H)."""
    enc = np.stack([lossless_state_encoding_2019(mdp, s) for s in states], axis=0)   # (N, 2, W, H, C)
    return np.ascontiguousarray(np.transpose(enc, (0, 1, 4, 2, 3))).astype(np.float32)
