# Cooperative performance (500k)

`episode_returns_500k.csv`: one row per evaluation episode. Columns: `model`, `layout`, `seed`,
`checkpoint_env_steps`, `partner` (BC_train or H_proxy), `seat` (P0/P1 = player position of the evaluated agent),
`episode` (0-39 within the seat), `sparse_return` (undiscounted sparse team reward, 400-step episode).

- WM and HAWM: checkpoint at 500,000 environment steps, five training seeds.
- PPO-BC: checkpoint at 504,000 environment steps (iteration 42, the checkpoint closest to 500k), five training seeds.
- BC_train+H_proxy: no learning agent; the frozen BC_train policy paired with H_proxy (H_proxy rows only). It is a single
  evaluation, so `seed` holds the evaluation seed (2026) and `checkpoint_env_steps` is empty.

All evaluations use 40 episodes per seat per partner and evaluation seed 2026. Raw sources: see `results/INDEX.csv`.
