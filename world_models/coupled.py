"""HAWM-Coupled (internal identifier "hawmmod").

The recurrent state is split into an environment module (1536 units, six blocks) and a teammate module (512 units,
two blocks). Each module is updated from both agents' actions and from the previous recurrent and stochastic states of
both modules (cross-conditioning). The environment latent (32 x 16) is inferred from the environment module and the
teammate latent (8 x 16) from the teammate module; the teammate-action head reads the teammate latent.

The implementation is shared with HAWM-Decoupled and lives in world_models/split_recurrent.py; this module names the
variant and builds it.
"""
from __future__ import annotations

from .split_recurrent import HAWMModWorldModel, ModularRSSM, default_team_blocks  # noqa: F401

MODEL_ID = "hawmmod"


def build(spec, rssm_kw, act_space, partner_actions, env_stoch, team_stoch, team_blocks):
    """HAWM-Coupled world model, as built by world_models.core.state.build_world_model."""
    return HAWMModWorldModel(spec, rssm_kw, act_space, partner_actions, env_stoch=env_stoch, team_stoch=team_stoch,
                             model=MODEL_ID, team_blocks=team_blocks)
