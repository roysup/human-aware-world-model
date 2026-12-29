"""DreamerV3 in PyTorch: the foundation of every world model in this repository.

Follows the reference implementation of Hafner et al. (2025), github.com/danijar/dreamerv3 (commit e3f0224); the
modifications for this study are listed in docs/DETAILS.md ("Departures from DreamerV3").

    networks, distributions, norm   layers, initialisation and distributions (two-hot, one-hot with unimix)
    rssm                            RSSMv3: block-GRU recurrent state-space model
    observation, heads              encoder / decoder for the 26-channel grid; reward, critic, actor, teammate heads
    losses, imagination             world-model, actor and critic losses; imagined rollouts
    replay, collector               replay buffer with online queue; parallel data collection with the partner
    optimizers, normalize           LaProp with adaptive gradient clipping; return / value / advantage normalisers
    precision, determinism          strict float32 and deterministic-algorithm settings
    train_common                    reward shaping, shaping schedules, replay-ratio scheduler, episode-log columns
    state                           policy-time state, checkpoint loading and model construction by identifier
    training                        the trainer (python -m world_models.core.training)
    evaluation, final_evaluation    monitoring evaluation; final evaluation with BC_train and H_proxy
"""
