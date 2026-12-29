# Verification: cooperative performance, training curves, architectural variants

All values were recomputed with `bash analysis/reproduce_all.sh` from the CSVs in `results/`. "Exact" is the value before
rounding. Rounding: the manuscript rounds exact .x5 values inconsistently (sometimes down, sometimes up); the data are
not changed to match. A reported value is counted as a match if it equals the exact value rounded either way.

## Main text, Learning and Cooperative Performance (500k)

Paired HAWM - WM seed-level differences, both seats, five seeds (`paired_differences_500k.csv`).

| Partner | Layout | Reported mean (SD) | Exact mean (SD) | Status |
|---|---|---|---|---|
| BC_train | Cramped Room | +13.4 (6.5) | +13.45 (6.455) | match; .x5 rounded down |
| BC_train | Coordination Ring | +42.2 (11.7) | +42.25 (11.726) | match; .x5 rounded down |
| BC_train | Counter Circuit | +5.7 (36.7) | +5.70 (36.691) | match |
| H_proxy | Coordination Ring | +35.9 (6.4) | +35.90 (6.424) | match |
| H_proxy | Cramped Room | +5.5 (16.5) | +5.55 (16.545) | match; .x5 rounded down |
| H_proxy | Counter Circuit | +7.8 (39.7) | +7.75 (39.694) | match; .x5 rounded up |

H_proxy team reward, both seats, mean over seeds (`cooperative_performance_means.csv`).

| Model | Layout | Reported | Exact | Status |
|---|---|---|---|---|
| WM | Cramped Room | 166.9 | 166.95 | match; rounded down |
| HAWM | Cramped Room | 172.5 | 172.50 | match |
| PPO-BC (504k) | Cramped Room | 86.2 | 86.20 | match |
| WM | Coordination Ring | 134.4 | 134.45 | match; rounded down |
| HAWM | Coordination Ring | 170.3 | 170.35 | match; rounded down |
| PPO-BC (504k) | Coordination Ring | 38.0 | 38.00 | match |
| WM | Counter Circuit | 45.7 | 45.70 | match |
| HAWM | Counter Circuit | 53.5 | 53.45 | match; rounded up |
| PPO-BC (504k) | Counter Circuit | 15.9 | 15.95 | match; rounded down |

PPO-BC checkpoint: 504,000 environment steps in all 15 runs.

Qualitative claims checked against the data:

| Claim | Recomputed | Status |
|---|---|---|
| With H_proxy, HAWM > WM in all three layouts and both seats | P0/P1 HAWM vs WM: CR 170.3/174.7 vs 164.0/169.9; CoR 166.0/174.7 vs 132.3/136.6; CC 53.1/53.8 vs 46.2/45.2 | holds |
| Both world models generally better than BC_train+H_proxy in CR and CoR, not clearly in CC | BC_train+H_proxy: CR 111.0, CoR 75.75, CC 42.5 (WM 45.7, HAWM 53.45 in CC) | holds |
| Both lose about 15-25 points from BC_train to H_proxy | WM 15.00, 18.10, 23.85; HAWM 22.90, 24.45, 21.80 (CR, CoR, CC) | holds |
| Largest relative loss in Counter Circuit, "approximately 30-35%" | CC: WM (69.55 - 45.70)/69.55 = 34.3%; HAWM (75.25 - 53.45)/75.25 = 29.0%. Other layouts 8.2-12.6% | largest in CC holds; HAWM's 29.0% is just below the stated 30-35% range |
| Performance similar across seats | largest seat gap among WM/HAWM with H_proxy: 8.7 (HAWM CoR) | not a numeric claim |
| PPO below both world models over 0-500k in every layout (Fig. res_curves) | `training_curves_summary.csv` | holds visually; not a numeric claim |

## Main Table tab:arch200k_main and Supplementary Table tab:arch200k_all (200k, H_proxy, both seats, mean +/- SD)

| Model | CR reported / exact | CoR reported / exact | CC reported / exact | Status |
|---|---|---|---|---|
| HAWM | 169.6 +/- 13.1 / 169.60 +/- 13.130 | 146.5 +/- 49.3 / 146.45 +/- 49.327 | 24.9 +/- 6.0 / 24.85 +/- 5.965 | match (half up) |
| HAWM-Coupled | 175.5 +/- 5.6 / 175.50 +/- 5.573 | 115.5 +/- 45.2 / 115.50 +/- 45.213 | 21.4 +/- 8.2 / 21.35 +/- 8.183 | match (half up) |
| HAWM-Decoupled | 163.4 +/- 12.8 / 163.40 +/- 12.836 | 104.6 +/- 61.1 / 104.60 +/- 61.115 | 19.4 +/- 12.4 / 19.40 +/- 12.433 | match |
| HAWM-Separated | 159.0 +/- 19.2 / 158.95 +/- 19.232 | 90.5 +/- 48.9 / 90.50 +/- 48.903 | 25.1 +/- 12.2 / 25.05 +/- 12.244 | match (half up) |
| HAWM-Coupled-Separated (supp.) | 185.1 +/- 6.9 / 185.05 +/- 6.868 | 113.9 +/- 48.3 / 113.90 +/- 48.264 | 44.4 +/- 32.1 / 44.40 +/- 32.121 | match (half up) |

Bold entries in tab:arch200k_main (highest mean per layout: HAWM-Coupled CR, HAWM CoR, HAWM-Separated CC) match.
Main-text statements: "12.1 points lower than HAWM-Coupled across all five seeds" (Decoupled - Coupled, CR: -12.10,
5/5 negative): match. All other values quoted in the Architectural Variants paragraph are table values (match).
Per-seed values also equal the original per-seed CSV of the development analysis for all 150 model x layout x seed x
partner values (max abs difference 0).

## Supplementary Table tab:contrasts200k

`tab_contrasts200k.tex` reproduces all 15 rows (difference, 95% CI, same sign, Holm p, verdict) character for character
(apart from the `$-$` minus typography). The published difference/CI column rounds to 2 dp and then formats to 1 dp in
binary floating point, so exact halves round down for -30.95 and -1.95 but up for 79.15; the exact values are:

| Row | Reported | Exact | Note |
|---|---|---|---|
| Coupled - HAWM, Coordination Ring | -30.9 | -30.950 | half rounded down (half-up would give -31.0) |
| Decoupled - Coupled, Counter Circuit | -1.9 | -1.950 | half rounded down (half-up would give -2.0) |
| Separated - Decoupled, Coordination Ring, CI upper | 79.2 | 79.150 | half rounded up |
| Holm p, second family, 5/5 rows | 0.562 | 0.5625 | 3 significant digits, half to even |

All other cells match without rounding ambiguity. Holm p: first family 0.375 = 6 x 0.0625; second family
0.5625 = 9 x 0.0625; all other adjusted p = 1.

Supplement sentence: "the Separated - Coupled-Separated difference (-26.1) ... no longer established when [the pilot
runs] were excluded": without seed 516, -27.69, 95% CI [-57.41, 2.03], inconclusive (`contrasts200k_sensitivity.csv`);
identical to the development analysis. Holds.

## Figures

- `fig_cooperative_performance` (Fig. res_reward): bars are the means/SEs in `cooperative_performance_means.csv`
  (WM/HAWM 500k, PPO-BC 504k; BC_train+H_proxy SE over episodes, as in the original). Style differs from the published
  render (default fonts, plain-text labels). Which published render (v12 or v13, colours of PPO and BC_train+H_proxy
  only) is final is not recorded; the data are the same in both.
- `fig_training_curves_<layout>` (Fig. res_curves): same sources and same construction as the original (seed 0 of
  PPO-BC not used; PPO-BC early segment up to 156k from re-runs; 504k checkpoint point; window 0-520k; steps where all
  seeds have values). Cramped Room WM, HAWM and PPO-BC curve values equal the development pipeline's derived curve
  table (max abs difference 0).

## Mismatches

None in values. Two wording/rounding points: (1) inconsistent .x5 rounding in the main text and the contrast table
(listed above); (2) the "approximately 30-35%" relative loss in Counter Circuit is 34.3% for WM and 29.0% for HAWM.
