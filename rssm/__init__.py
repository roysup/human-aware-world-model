"""rssm: the DreamerV3-style world models and the code they share with PPO_BC.

  - dv3/:          the DreamerV3-aligned world model (WM), actor-critic and trainer (python -m rssm.dv3.train)
  - hawm/:         the human-aware world models (HAWM, HAWM-Coupled, HAWM-Decoupled, HAWM-Separated) built on dv3/
  - train_common:  training helpers of the DV3 trainer: reward-shaping modes, shaping schedules,
                   ReplayRatioScheduler (DreamerV3's Ratio), the episode-log columns, atomic_save.
  - normalize:     retnorm / valnorm / advnorm (DreamerV3's Normalize)
  - optimizers:    LaProp + per-tensor AGC
  - norm:          RMSNorm, trunc_normal_in initialization
  - partners:      the partner interface (carroll_bc: Carroll-style .npz human models acting on the real
                   OvercookedState) and the H_proxy firewall; the pinned BC_train selections
  - partner_mix:   MixedBCPartner, a training partner with one BC_train condition per episode
  - eval:          real-environment evaluation (evaluate(): ego seat random or fixed P0 / P1), the stay baseline, the
                   DV3 checkpoint dispatch, and the monitoring CLI; used by the DV3 trainer, PPO_BC and final_eval
  - final_eval:    the ONLY path that may load H_proxy (and the pinned H_proxy selections): one fixed checkpoint
                   x {BC_train, H_proxy} x {P0, P1}; never used to select checkpoints, runs or hyperparameters
"""
