# Role flexibility and generalization at 500k

Data behind the supplementary figure on role flexibility (`fig:supp_roles`); figure script
`analysis/figures/fig_supp_role_flexibility_500k.py`. All analyses are exploratory.

`role_flexibility_500k_per_condition.csv`: one row per layout, model (WM, HAWM; both trained with BC_train), training
seed (9456, 1887, 5578, 5987, 516 = Runs 1-5) and condition or partner, at the 500k checkpoint (390 rows).

| Column | Meaning |
|---|---|
| `group` | `restricted`: BC_train restricted to one subtask, with obstruction control (`nocook`, `noserve`); `heldout_ppo`: eight held-out PPO partners from two PPO seeds and four training stages (`ppo_s<seed>_<steps>`); `heldout_scripted`: held-out scripted partners (`scripted_cook_only`, `scripted_serve_only`); `passive`: a passive partner (BC_train passive condition of the same battery) |
| `team_mean` | Mean team (sparse) reward per episode over both seats |
| `n_episodes` | Episodes (100: 50 per seat) |
| `team_mean_seat0`, `team_mean_seat1` | Mean team reward with the agent in seat 0 and in seat 1 |

The figure averages the conditions within each group per seed (no-cook and no-serve; the eight PPO partners;
cook-only and serve-only), then shows the mean and standard error over the five seeds.

The held-out PPO partners are PPO_BC checkpoints of two PPO seeds (9456, 1887) at four training stages, which differ by
layout: 504k, 1008k, 3000k and 7992k steps in Cramped Room; 1008k, 1800k, 6000k and 15996k in Coordination Ring; 600k,
1800k, 4800k and 12000k in Counter Circuit (evaluated in a separate, later run with the same agents and protocol).

Reproduced from released data: the figure and every number in its caption. The per-condition values themselves come
from evaluation runs of the trained 500k agents (100 episodes per condition); reproducing them requires the trained
checkpoints and the evaluation scripts.
