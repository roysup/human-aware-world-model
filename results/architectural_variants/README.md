# Architectural variants (200k)

`episode_returns_200k.csv`: same columns as `results/cooperative_performance/episode_returns_500k.csv`, plus
`inspected_during_development` (1/0). Models: HAWM, HAWM-Coupled, HAWM-Decoupled, HAWM-Separated and
HAWM-Coupled-Separated (supplementary variant), checkpoint at 200,000 environment steps, five seeds, partners BC_train
and H_proxy, 40 episodes per seat.

`inspected_during_development = 1` marks the Cramped Room seed 516 runs of HAWM-Separated and HAWM-Coupled-Separated.
These are pilot runs whose results were inspected before the separated-encoder variants were run on the remaining
seeds and layouts; they are included in the reported tables, as disclosed in the supplement. A sensitivity analysis
without them is written by `analysis/tables/architectural_variants.py` (`contrasts200k_sensitivity.csv`).
