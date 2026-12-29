# Training curves with BC_train

`eval_curves.csv`: `model`, `layout`, `seed`, `env_steps`, `mean_return` (mean sparse team reward with BC_train over
`n_episodes` episodes), `n_episodes`, `segment`. Restricted to env_steps <= 520,000 (the plotted window).

- WM, HAWM (`training_monitor`): evaluation during training, 20 episodes per point, about every 5k steps.
- PPO-BC: `rerun_early` = per-iteration evaluations (every 12k steps, up to 156k) from re-runs of the same recipe and seeds;
  `original_run` = monitoring evaluations of the original runs after 156k and before 504k (every 120k steps);
  `checkpoint_eval` = the 504k checkpoint evaluated with BC_train, both seats, 80 episodes (mean of the two seat means).
  The original PPO-BC study also had a seed 0 run, which is not used.
