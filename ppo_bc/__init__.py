"""PPO_BC: Carroll et al. (2019)'s PPO agent trained with an embedded BC_train partner.

A PyTorch re-implementation of human_aware_rl (neurips2019) ppo/ppo.py + its fork of
OpenAI baselines ppo2 (ppo2.py, runner.py, model.py) + baselines_utils.py, with Carroll's
per-layout settings (overcooked.layouts.ppo_bc_config). Shared experimental conditions come
from overcooked/ (observation encodings, synchronized seat sequence, schedules) and partners/
(the frozen human models and the H_proxy firewall). The intentional change to Carroll's
training procedure is the training partner's unstuck memory: one agent per (environment, seat),
reset every episode, where Carroll's code shared one unstuck history across all environments
(partners.loading). The default learner observation is the modern 26-channel encoding rather than
Carroll's 20-channel encoding (ppo_bc.train --obs-encoding). Deviations are listed in docs/DETAILS.md.

Modules
-------
model   CarrollPPONet (conv_and_mlp network, baselines heads/initialization) and TFAdam
train   the trainer (python -m ppo_bc.train), resumable
"""
