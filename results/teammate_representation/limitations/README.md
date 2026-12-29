# Data supporting two statements in the Limitations section

These files are not shown in any figure or table. They support two statements in the main text's Limitations section
and are released so that the statements can be checked. All values are exploratory and descriptive.

## 1. "The teammate component carried no next-action information with the held-out PPO partners in Cramped Room and Coordination Ring"

`heldout_ppo_teammate_probe_500k.csv`: one row per HAWM run at 500k (5 seeds x Cramped Room and Coordination Ring;
Counter Circuit had no held-out PPO games in this diagnostic). Each run played 160 games with the eight held-out PPO
partners; the probe for the partner's next action was trained on 96 games, validated on 24 and tested on 40.

| Column | Meaning |
|---|---|
| `probe_nll_obs_hist`, `probe_nll_obs_hist_plus_zteam` | Held-out NLL of the probe from observation and history, without and with z_team |
| `probe_gain_zteam_nats` | Reduction in held-out NLL when z_team is added (positive = information about the next action) |
| `probe_gain_zteam_ci95_lo`, `_hi` | 95% interval of that reduction |
| `probe_gain_ctrl_env8_nats` (+ interval) | The same for a size-matched 8-variable slice of z_env |
| `head_acc`, `head_nll`, `marginal_nll` | Teammate-action predictor with the PPO partners, and the NLL of the marginal action distribution |

The gain from z_team ranges from -0.0032 to +0.0025 nats over the 10 runs and every 95% interval includes 0 (compare
0.06-0.14 nats with H_proxy, `../hproxy_games_500k/prediction_metrics_500k.csv`).

## 2. "Policy sensitivity to the teammate component was much smaller for replacements typical under the model's own posterior than for all replacements"

`latent_replacement_typical_vs_all_per_seed.csv`: open-loop latent replacement, one row per model, layout, checkpoint
(200k, 500k) and seed. In each pair, the teammate slice of a recipient state is replaced by the slice from a donor state of
a different game, and the change in the actor's action distribution (KL) is measured.

| Column | Meaning |
|---|---|
| `E_team` | Mean actor KL for between-game minus within-game replacements of the teammate slice (HAWM: z_team; WM: mean over two size-matched 8-variable slices) |
| `E_ctrl_env` | The same for a size-matched control slice of z_env (HAWM) |
| `U1_all_replacements` | E_team - E_ctrl_env over all replacement pairs (HAWM) |
| `U1_typical_replacements` | The same, restricted to replacements typical under the recipient's own posterior (donor slice z-score <= 2) |
| `typical_share` | Share of pairs that are typical |
| `ratio_typical_to_all` | `U1_typical_replacements / U1_all_replacements` |
| `spearman_postdiv_vs_effect` | Spearman correlation between the posterior divergence of the replacement and its effect |
| `U4_share` | Share of the total effect attributable to the teammate slice |

HAWM, mean over seeds (typical-set effect smaller in 5/5 seeds in every cell):

| Layout | Checkpoint | U1, all | U1, typical | Ratio | Typical share |
|---|---|---|---|---|---|
| Cramped Room | 200k | 0.035 | 0.006 | 0.16 | 0.59 |
| Cramped Room | 500k | 0.235 | 0.023 | 0.10 | 0.38 |
| Coordination Ring | 200k | 0.012 | 0.005 | 0.44 | 0.70 |
| Coordination Ring | 500k | 0.114 | 0.019 | 0.18 | 0.38 |
| Counter Circuit | 200k | 0.010 | 0.005 | 0.49 | 0.80 |
| Counter Circuit | 500k | 0.007 | 0.002 | 0.32 | 0.72 |

The Cramped Room 200k cells follow a pre-specified protocol; all other cells are exploratory. These values are released
as aggregated per seed; recomputing them requires the trained checkpoints and the latent-replacement diagnostic.
