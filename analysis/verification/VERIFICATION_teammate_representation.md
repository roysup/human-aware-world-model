# Verification: teammate-representation and role-flexibility figures (supplement)

Checked 28 Dec 2026 against `hawm_supplementary_full_v36_20261226.tex` and `main_v8_full_20261227.tex`. Every script in
`analysis/figures/fig_supp_*.py` was run from the repository root on the released data in `results/`; the values
below come from `analysis/output/*_numbers.json`. Rounding: two decimals, as in the manuscript.

Released data were built from the private records by a private builder. The builder ran 128 consistency checks, all
passed. Among them:
- labels recomputed from the probe-game observations equal those stored with the embeddings;
- the prediction metrics equal the recorded values;
- the Cramped Room role-flexibility values equal the recorded per-seed table (50 of 50);
- the Counter Circuit held-out PPO values equal the recorded ones;
- the 15 H_proxy replay files have the SHA-256 recorded by the diagnostic, and their joint actions equal those released
  in `results/coordination/replays/`.

## Scores recomputed from released latents vs recorded scores

| Figure | Scores recomputed | Max abs. difference |
|---|---|---|
| Own held object / time, 200k | 30 accuracies + 30 R^2 | 9e-17 (R^2 floating point); accuracies identical |
| Partner profile, 200k | 30 accuracies + 3 controls | 0 |
| Variants, 200k | 60 accuracies | 0 |
| H_proxy prediction, 500k | majority rate and marginal NLL, 15 runs | < 1e-6 (asserted) |

The 15-NN hamming scores use an exact brute-force equivalent of scikit-learn's `KNeighborsClassifier/Regressor(metric="hamming")`. It agreed exactly with scikit-learn on all runs tested (10 runs), and `--sklearn` runs scikit-learn directly. The fast path is needed because scikit-learn takes more than 10 minutes per figure.

## fig:supp_umap_own (`fig_supp_umap_ownheld_time_200k.py`)

| Caption statement | Output | Status |
|---|---|---|
| HAWM own-held 15-NN accuracy 0.45, 0.49, 0.49 | 0.446, 0.492, 0.486 | match |
| WM 0.59, 0.60, 0.54 | 0.586, 0.596, 0.540 | match |
| HAWM lower "in every layout and seed" | 5/5 seeds per layout. Highest HAWM < lowest WM in every layout (CR 0.463 < 0.559, CoR 0.502 < 0.577, CC 0.516 < 0.531) | match |
| Time step R^2 ≈ 0 | -0.054 to 0.013 over all 30 runs | match |
| Majority-class line | 0.311, 0.403, 0.407 (shown, not quoted) | n/a |

## fig:supp_umap_profile (`fig_supp_umap_partner_profile_200k.py`)

| Caption statement | Output | Status |
|---|---|---|
| HAWM 0.62, 0.60, 0.57 | 0.618, 0.604, 0.571 | match |
| WM 0.68, 0.56, 0.42 | 0.682, 0.558, 0.423 | match |
| Partner's-actions control 0.62, 0.52, 0.52 | 0.620, 0.516, 0.521 | match |
| Chance 1/3 | 1/3 | match |

## fig:supp_umap_variants (`fig_supp_umap_variants_200k.py`) and its text

| Caption statement (HAWM, Coupled, Decoupled, Separated) | Output | Status |
|---|---|---|
| Cramped Room 0.63, 0.61, 0.65, 0.75 | 0.628, 0.606, 0.645, 0.745 | match |
| Coordination Ring 0.78, 0.79, 0.80, 0.88 | 0.781, 0.785, 0.798, 0.880 | match |
| Counter Circuit 0.70, 0.71, 0.69, 0.81 | 0.697, 0.710, 0.693, 0.807 | match |
| Five seeds per model, folds split by episode, first-seed projection | 5 seeds per cell; GroupKFold by game; seed 9456 embeddings | match |

## fig:supp_hp_pred (`fig_supp_hproxy_prediction_500k.py`) and the paragraph before it

| Statement | Output | Status |
|---|---|---|
| 80 games per run, 40 per seat, all 400 steps | 80 games, seats 40/40, t = 1..400 | match |
| Accuracy CR 0.58-0.60 vs 0.52 | 0.581-0.604 vs 0.524 | match |
| CoR 0.47-0.49 vs 0.41 | 0.470-0.488 vs 0.407 | match |
| CC 0.48-0.51 vs 0.43 | 0.480-0.513 vs 0.427 | match |
| Above majority "in every layout and run" | 15/15 | match |
| NLL CR 1.60 vs 1.45 | 1.598 vs 1.446 | match |
| NLL CoR 1.81 vs 1.62 | 1.810 vs 1.621 | match |
| NLL CC 1.32 vs 1.58 (lower only in CC) | 1.324 vs 1.579; below marginal in 0/5, 0/5, 5/5 runs | match |
| Probe gain from z_team 0.14, 0.06, 0.10 nats | 0.140, 0.061, 0.099 | match |
| z_env slice -0.02 to 0.01 nats | per run -0.024 to 0.008 (layout means -0.019, -0.007, -0.007) | match |
| Probe trained on 48 games, tested on 20 | split 48/12/20 | match |

## fig:supp_hp_umap (`fig_supp_hproxy_umap_500k_grid.py`)

| Caption statement | Output | Status |
|---|---|---|
| Rows Runs 1-5, three layouts | 5 x 3 panels | match |
| 32,000 states per panel | 32,000 in all 15 panels | match |
| One-hot code of eight categorical variables, hamming, 30 neighbours, min_dist 0.15, random_state 0 | released embeddings computed with these settings; same settings in `--recompute-umap` | match (released embeddings; not refitted here) |

## fig:supp_roles (`fig_supp_role_flexibility_500k.py`)

| Caption statement | Output | Status |
|---|---|---|
| Restricted = mean of no-cook and no-serve | 2 conditions per seed | match |
| Eight held-out PPO partners | 8 per seed in every layout | match |
| Held-out scripted = mean of cook-only and serve-only | 2 per seed | match |
| Five seeds; 100 episodes per condition or partner, both seats | 5 seeds; all 390 rows n = 100 (50 per seat) | match |
| Main text line 491 (commented out): held-out PPO HAWM-WM CR -7.3 (SD 20.5), CoR +16.0 (19.6), CC +2.6 (49.3) | -7.30 (20.47), +15.99 (19.58), +2.55 (49.30) | match; the sentence is commented out in main_v8 |

Values are identical to the private figure inputs. The figure differs from the manuscript PDF only in font, because it uses matplotlib's default fonts.

## Limitations statements (`results/teammate_representation/limitations/`)

| Statement (main text, Limitations) | Data | Status |
|---|---|---|
| "no next-action information with the held-out PPO partners in Cramped Room and Coordination Ring" | z_team probe gain -0.0032 to +0.0025 nats in 10/10 runs. Every 95% interval includes 0; compare 0.06-0.14 with H_proxy | supported |
| "much smaller for replacements typical under the model's own posterior than for all replacements" | Typical-set effect is smaller in 30/30 HAWM seed-cells. Ratio typical/all (mean per cell): CR 0.16 / 0.10, CoR 0.44 / 0.18, CC 0.49 / 0.32 (200k / 500k) | supported. The reduction is largest at 500k in CR and CoR, and only about half at 200k in CoR and CC |

## Unresolved or noted items

1. **UMAP embeddings are released, not regenerated.** `--recompute-umap` refits them from the released latents, but the layouts depend on the umap-learn version. This was not run for the 500k grid, which takes several minutes per panel.
2. **Values from the trained checkpoints are released as computed.** These are the predictor accuracy and NLL, the probe gains, the latent categories, the latent-replacement effects and the per-condition rewards. Recomputing them requires the trained checkpoints and the private diagnostic and evaluation tools.
3. **Undefined reference.** The supplement caption of fig:supp_umap_own cites `fig:res_umap200k`, which is no longer in the main text (source map §13.3).
4. **Separate Counter Circuit PPO run.** The Counter Circuit held-out PPO partners (600k-12000k steps) come from a separate, later evaluation run. They differ from the Cramped Room and Coordination Ring partner sets, and the caption does not say so.
5. **Cosmetic difference.** In the variants figure, the panel letters are drawn at the top right of each panel instead of in circular badges.
