"""Human-proxy pipeline (Carroll et al. 2019 BC / H_proxy, corrected).

Provides the BC_train training partner and a held-out H_proxy for evaluation, both trained on
the human-human data of Carroll et al. (2019) with the paper's BC_train / H_proxy data split.
Departures from Carroll's code are listed in docs/DETAILS.md.

Modules
-------
paths          default locations of the 2019 human_aware_rl repo and modern overcooked_ai data
freeze_split   export the paper's exact 8+8 cramped_room split with per-game hashes
features       Carroll's hand-crafted state features (2019-compatible and corrected modes)
bc             BC network + Carroll's stochastic agent with the 2019 unstuck rule
train_bc_carroll  Carroll's released recipe: random 85/15 train/validation split, fixed epochs
eval_bc        self-play / cross-play evaluation and diagnostics
review_candidates, review_html   review material (self-play, cross-play, rendered games) for the manual
               choice of one BC_train and one H_proxy among the five trained candidates of each kind,
               as Carroll et al. chose their models by hand
(The selected models are pinned in rssm/partners.py and rssm/final_eval.py and recorded in
bc_models/carroll_recipe_<layout>/manual_selection.json.)

rssm/partners.py imports `bc` and `features` to run the selected BC_train as the training partner of
the world-model agents and of PPO_BC. H_proxy is reachable from rssm/ only through rssm.final_eval.
"""
