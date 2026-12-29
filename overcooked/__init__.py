"""Carroll et al. (2019) experimental protocol, shared by PPO_BC, WM and HAWM.

Reference: Carroll, Shah, Ho, Griffiths, Seshia, Abbeel, Dragan, "On the Utility of
Learning about Humans for Human-AI Coordination", NeurIPS 2019 (arXiv:1910.05789), and
the code that produced its results: github.com/HumanCompatibleAI/human_aware_rl,
branch neurips2019. Every constant below was read from that code; file:line references are
to that branch.

Modules
-------
environment  VectorizedOvercooked, the parallel Overcooked-AI environment used by every agent, with the modern
           26-channel and Carroll's 20-channel observation encodings
layouts    the five layouts (modern overcooked_ai id <-> 2019 id <-> paper name) and
           Carroll's per-layout PPO_BC hyperparameters (ppo_bc_experiments.sh)
seats      Carroll's training seat sequence (synchronized across parallel envs,
           identical for every run; overcooked_env.py:249, 302)
schedules  reward-shaping annealing, self-play annealing and LR annealing, exactly as
           in baselines/ppo2/ppo2.py
encoding   Carroll's 20-channel lossless observation (overcooked_mdp.py:990-1075),
           computed from modern OvercookedState objects, bit-identical to the 2019 code

Known discrepancies from Carroll et al. are documented in docs/DETAILS.md.
"""
