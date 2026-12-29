"""HAWM-Decoupled (internal identifier "hawmind").

The same network as HAWM-Coupled (world_models/coupled.py) with the inputs each recurrent module receives from the
other module's previous recurrent and stochastic states set to zero. The modules remain coupled through the joint
actions, the shared observation embedding, the shared losses and the actor and critic, which read the full state.

The implementation is shared with HAWM-Coupled and lives in world_models/split_recurrent.py; this module names the
variant and builds it.
"""
from __future__ import annotations

from .split_recurrent import HAWMModWorldModel, ModularRSSM, default_team_blocks  # noqa: F401

MODEL_ID = "hawmind"


def build(spec, rssm_kw, act_space, partner_actions, env_stoch, team_stoch, team_blocks):
    """HAWM-Decoupled world model, as built by world_models.core.state.build_world_model."""
    return HAWMModWorldModel(spec, rssm_kw, act_space, partner_actions, env_stoch=env_stoch, team_stoch=team_stoch,
                             model=MODEL_ID, team_blocks=team_blocks)
