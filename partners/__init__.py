"""Partners: behaviour-cloned human models after Carroll et al. (2019).

    loading            the partner interface used by the trainers and evaluators, the pinned BC_train of each layout and
                       the H_proxy firewall (H_proxy is reachable only through world_models.core.final_evaluation)
    mixture            the training partner: BC_train unmodified or with cooking or serving disabled, per episode
    bc, features       the BC network, Carroll's stochastic agent with the 2019 unstuck rule, the state featurizer
    training           Carroll's released BC recipe (random 85/15 split, fixed epochs)
    evaluation         self-play / cross-play evaluation of BC models
    data_split         export and check of the 2019 human-data train/test split
    feature_reference  reference features from the original 2019 code (used by the tests)
    candidate_review   self-play and pair-evaluation records for the manual choice of BC_train and H_proxy
    paths              default locations
    models/            the candidate and selected models of each layout (see models/README.md)
    data/              the human-human trajectories of the three layouts, with the original train/test split

Departures from Carroll et al.'s code are listed in docs/DETAILS.md.
"""
