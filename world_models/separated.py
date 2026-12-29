"""HAWM-Separated (--model hawmindsep). Its Cramped Room seed-516 run (0 -> 204,800 env steps, evaluation at 200k)
was first run as a single-seed exploratory run, matched to one of HAWM-Coupled-Separated, and is reused in the
reported results.

HAWM-Coupled-Separated (world_models/coupled_separated.py, UNCHANGED) with HAWM-Decoupled's removal of direct latent
cross-conditioning (world_models/split_recurrent.py, UNCHANGED: ModularRSSM._module_core zeroes the other module's h and z at the
input of emb0 / emb1 when cross=False). Everything else is HAWM-Coupled-Separated's: the entry-partitioned encoders
(K_min context), the token-split posteriors, Dec_env / Dec_team with the partitioned reconstruction loss (rec_nll), the
joint action into both modules, priors, per-factor KL floors, the ToM head on z_team, reward / actor / critic on the
full feat, one optimizer.

Construction: HAWMModSepWorldModel is built EXACTLY as for HAWM-Coupled-Separated (same modules, same order, same
random draws, so the same seed gives the same initial parameters), then the RSSM's `cross` flag is set to False. `cross` is read
only by ModularRSSM._module_core (the mask) and masked_parameter_count(); no parameter is added, removed or re-drawn.
The 688,128 cross weights of emb0 / emb1 (dv3-12m-coop) then receive exactly zero gradient, as in HAWM-Decoupled.
Remaining coupling (NOT independent): joint action into both modules; policy-mediated coupling in imagination (ego
action from the actor on the full feat, partner action from the ToM head on z_team); the team encoder's context K (ego
position / orientation, static layout); reward head and critic replay-value gradients on the full feat; one optimizer.
"""
from __future__ import annotations

from typing import Dict, Optional

from world_models.core.observation import ObsSpec

from .coupled_separated import HAWMModSepWorldModel

HAWMINDSEP_VARIANT = "hawm-indsep-2026-12-16.1"


class HAWMIndSepWorldModel(HAWMModSepWorldModel):
    """HAWM-Coupled-Separated with masked cross-conditioning (HAWM-Decoupled's rule). Same interface (incl. rec_nll)."""

    def __init__(self, spec: ObsSpec = None, rssm_kw: Optional[Dict] = None, act_space: Optional[Dict] = None,
                 partner_actions: int = 6, env_stoch: int = 32, team_stoch: int = 8, team_blocks: Optional[int] = None):
        super().__init__(spec, rssm_kw, act_space, partner_actions, env_stoch, team_stoch, team_blocks=team_blocks)
        r = self.rssm
        r.cross = False                                   # HAWM-Decoupled's mask (ModularRSSM._module_core), nothing re-drawn
        r.config["modular"] = dict(r.config["modular"], cross=False,
                                   cross_inputs="masked at the input of emb0 / emb1")
        r.config.update(hawm_variant=HAWMINDSEP_VARIANT)
        self.separation = "K_min"
