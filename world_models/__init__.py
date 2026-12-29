"""World models of the proof of concept: the conventional DreamerV3 world model (WM), the human-aware world model
(HAWM) and its architectural variants. All are built on the PyTorch DreamerV3 implementation in core/.

    core/                   DreamerV3 (Hafner et al., 2025) in PyTorch, following danijar/dreamerv3 (commit e3f0224):
                            networks, RSSM, heads, losses, imagination, replay, optimiser, trainer, evaluation
    wm.py                   WM: one 32 x 16 stochastic latent, transition conditioned on the ego action only
    hawm.py                 HAWM: shared recurrent state, environment latent (32 x 16) and teammate latent (8 x 16),
                            teammate-action head on the teammate latent, joint-action transition
    coupled.py              HAWM-Coupled: environment and teammate recurrent modules, cross-conditioned
    decoupled.py            HAWM-Decoupled: the same modules with the cross-module inputs set to zero
    split_recurrent.py      the shared implementation of HAWM-Coupled and HAWM-Decoupled
    separated.py            HAWM-Separated: HAWM-Decoupled with separate encoders and decoders
    coupled_separated.py    HAWM-Coupled-Separated (supplementary): HAWM-Coupled with separate encoders and decoders
    registry.py             public model names, internal identifiers and released configurations

The trainer is `python -m world_models.core.training --model <internal identifier>`; train.py and evaluate.py at the
repository root are the public entry points. Internal identifiers (wmdv3, hawm, hawmmod, hawmind, hawmindsep,
hawmmodsep) are stored in checkpoints and are kept unchanged (registry.MODELS).
"""
