# Teammate representation: data behind the supplementary representation figures

This folder holds the smallest data from which the supplementary representation figures and the numbers in their captions
and text can be regenerated. All analyses are exploratory and descriptive.

| Supplementary figure | Script (`analysis/figures/`) | Data |
|---|---|---|
| Own held object and time step, 200k (`fig:supp_umap_own`) | `fig_supp_umap_ownheld_time_200k.py` | `probe_games_200k/` |
| Partner profile, 200k (`fig:supp_umap_profile`) | `fig_supp_umap_partner_profile_200k.py` | `probe_games_200k/` |
| Architectural variants, 200k (`fig:supp_umap_variants`) | `fig_supp_umap_variants_200k.py` | `probe_games_200k/` |
| Teammate-action prediction with H_proxy, 500k (`fig:supp_hp_pred`) | `fig_supp_hproxy_prediction_500k.py` | `hproxy_games_500k/` |
| UMAP of z_team with H_proxy, 500k (`fig:supp_hp_umap`) | `fig_supp_hproxy_umap_500k_grid.py` | `hproxy_games_500k/` |
| Limitations statements (not shown in a figure) | none (CSV files) | `limitations/` (see its README) |

Run a script from the repository root, e.g. `python analysis/figures/fig_supp_umap_variants_200k.py`. Each script
writes `analysis/output/<name>.pdf`, `.png` and `<name>_numbers.json` (the caption numbers). Requirements: numpy,
scikit-learn, matplotlib, pandas; umap-learn only for `--recompute-umap`.

Models: WM, HAWM, HAWM-Coupled, HAWM-Decoupled and HAWM-Separated, all trained with BC_train. Training seeds 9456, 1887,
5578, 5987 and 516 are Runs 1-5. Layouts: `cramped_room`, `coordination_ring`, `counter_circuit_o_1order`.

## `probe_games_200k/` (200k checkpoints, 192 controlled probe games per layout)

The probe games were played by a scripted cook-and-serve agent with each BC_train profile (normal, never cooks, never
serves) under obstruction control; 16 games per profile, seat and ego type. The world models did not play these games;
they processed the recorded observations and joint actions to obtain their latent states (posterior samples).

| File | Contents |
|---|---|
| `labels_<layout>.npz` | `t_steps` (t = 5, 10, ..., 400), `partner_held` and `ego_held` (192 x 80; 0 empty-handed, 1 onion, 2 dish, 3 soup; read from the observation at each step), `profile` (0 normal, 1 never cooks, 2 never serves), `seat`, `ego_kind`, `last_steps` (t = 351..400), `partner_action_t350_399` (192 x 50, the partner's actions used by the partner's-actions control) |
| `latents_<layout>.npz` | Category indices (0..15) of the 8 categorical latent variables in the analysed slice: `<model>|s<seed>|t_steps` (192 x 80 x 8) for all five models, and `<model>|s<seed>|last_steps` (192 x 50 x 8) for WM and HAWM. HAWM and its variants: z_team (latent variables 32-39). WM: a size-matched 8-variable slice (variables 24-31). |
| `umap_steps_200k.npz` | 2-D UMAP embeddings (first training seed) for WM and HAWM, one point per (game, t_step), row order game-major; used by the own-held-object figure |
| `umap_profile_200k.npz` | 2-D UMAP embeddings (first training seed), one point per game; used by the partner-profile figure |
| `umap_variants_200k.npz` | 2-D UMAP embeddings (first training seed) for HAWM and its three variants; used by the variants figure. The HAWM embedding is identical to the one in `umap_steps_200k.npz`. |
| `recorded_scores_*.csv` | Per-seed scores as originally computed, for comparison. The scripts recompute every score from the latents and labels and report the largest difference (0 to floating-point precision). |

## `hproxy_games_500k/` (HAWM, 500k checkpoints, recorded H_proxy evaluation games)

80 games per run (40 per seat), all 400 steps; 15 runs (5 seeds x 3 layouts). These are the same games as the 500k
H_proxy evaluation replays released in `results/coordination/replays/` (identical joint actions).

| File | Contents |
|---|---|
| `hproxy_500k_umap_and_labels.npz` | Per `<layout>|s<seed>`: `emb` (32,000 x 2 UMAP embedding), `held` (the partner's actual held object at each state), `game`, `seat`, `t` (1..400), `exact` (all games re-simulated exactly), `par_act` (80 x 400, the partner's actions) |
| `hproxy_500k_zteam.npz` | Per `<layout>|s<seed>`: `z_team` (80 x 400 x 8 category indices, posterior samples), the input of the teammate-action predictor |
| `prediction_metrics_500k.csv` | Per run: predictor accuracy and NLL on all 80 x 400 steps, majority-class rate, marginal NLL, and the probe gains (reduction in held-out NLL of a probe for the partner's next action when z_team, or a size-matched 8-variable slice of z_env, is added to observation and history; probe trained on 48 games, validated on 12, tested on 20) |

## What is reproduced from released data, and what is not

Reproduced exactly from the files here:
- every k-nearest-neighbour score in the 200k figures (own held object, time-step R^2, partner profile, partner's held
  object for HAWM and its variants) and the partner's-actions control;
- the majority-class rate and the marginal NLL in the H_proxy prediction figure (recomputed from `par_act` and checked
  against the CSV);
- all figure panels, drawn from the released embeddings, and all caption numbers.

Released as computed, not recomputable from this folder:
- **UMAP embeddings.** UMAP output differs across library versions and platforms, so the computed embeddings are
  released. `--recompute-umap` refits them from the released latents with the stated settings (umap-learn 0.5.x); the
  refitted maps show the same data but their layout will not match the released one exactly.
- **Predictor accuracy and NLL and the probe gains** (H_proxy prediction figure, `prediction_metrics_500k.csv`), and the
  latent categories themselves. They come from posterior passes of the trained 500k and 200k world models over the
  recorded games; recomputing them requires the trained checkpoints and the diagnostic tool, which are not part of this
  folder.
- **Held-object labels in the H_proxy games** come from re-simulating the recorded games (all reproduced exactly). The
  replays are in `results/coordination/replays/`; the re-simulation uses the repository's environment code.
