"""DreamerV3-aligned cooperative world model and actor-critic trainer (architecture family "dv3").

Data model: replay.ReplayV3, collector.CollectorV3 (test doubles: tests/testing.py). Networks: nets, dists, rssm
(RSSMv3). World model: obs, heads, losses. Actor-critic: imagine, losses. Training: train (trainer), state (policy-time
state, checkpoint loaders, evaluation adapter). Numerics: precision (strict float32 on the GPU, TF32 disabled);
determinism (optional strict GPU determinism).
rssm/eval.py imports rssm.dv3.state for checkpoints of the architecture family "dv3". This package reuses, unchanged,
rssm.optimizers, rssm.normalize, rssm.partners and rssm.train_common (ReplayRatioScheduler, shaping_coefficient,
atomic_save and the episode-log columns).
"""
