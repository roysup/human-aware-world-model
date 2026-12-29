#!/usr/bin/env bash
# Regenerate every reported table and figure from the released results. Run from the repository root.
# Outputs go to analysis/output/. Requirements: environment.yml (numpy, pandas, scipy, matplotlib, scikit-learn);
# the coordination replay additionally needs the Overcooked-AI environment (installed by environment.yml).
set -euo pipefail

# Learning and cooperative performance (main text, Figs. res_reward and res_curves)
python analysis/tables/cooperative_performance.py         # paired HAWM-WM differences, PPO-BC, BC_train+H_proxy, relative loss
python analysis/figures/fig_cooperative_performance.py    # Fig. res_reward
python analysis/figures/fig_training_curves.py            # Fig. res_curves (one file per layout)

# Architectural variants (main-text table and supplement)
python analysis/tables/architectural_variants.py          # tab:arch200k_main, tab:arch200k_all, tab:contrasts200k

# Coordination (main text and supplementary tables); replays the 2,400 recorded H_proxy games (about 10 minutes)
python analysis/tables/coordination_hierarchy.py
python analysis/tables/coordination_recovery_censor.py
python analysis/tables/coordination_stats.py
python analysis/tables/coordination_supp_tables.py        # tab:supp_interactions, tab:supp_interference, tab:supp_stages
python analysis/tables/coordination_verify_accounting.py  # replay-verification paragraph (optional)
python analysis/tables/coordination_check_effective.py    # replay-verification paragraph (optional)

# Teammate representation and role flexibility (supplementary figures)
python analysis/figures/fig_supp_umap_ownheld_time_200k.py
python analysis/figures/fig_supp_umap_partner_profile_200k.py
python analysis/figures/fig_supp_umap_variants_200k.py
python analysis/figures/fig_supp_hproxy_prediction_500k.py
python analysis/figures/fig_supp_hproxy_umap_500k_grid.py
python analysis/figures/fig_supp_role_flexibility_500k.py
