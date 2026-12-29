# Human-Aware World Models (HAWM)

Code, configurations, partner models and results for the proof of concept in *Human-Aware World Models for
Astronaut-AI Teaming: A Conceptual Framework, Proof of Concept, and Research Agenda* (Roy, Palade, Brusey, Dazeley).

HAWM extends DreamerV3 with an environment-teammate factorization of the world model's latent state and is evaluated
in Overcooked-AI with partners cloned from human gameplay.

## Models

| Model | Description | Module |
|---|---|---|
| WM | Conventional DreamerV3-style world model | `world_models/wm.py` |
| HAWM | Shared recurrent state with separate environment and teammate latents | `world_models/hawm.py` |
| HAWM-Coupled | Separate environment and teammate recurrent modules, cross-conditioned | `world_models/coupled.py` |
| HAWM-Decoupled | HAWM-Coupled without cross-conditioning | `world_models/decoupled.py` |
| HAWM-Separated | HAWM-Decoupled with separate encoders and decoders | `world_models/separated.py` |
| HAWM-Coupled-Separated | Supplementary variant | `world_models/coupled_separated.py` |
| PPO-BC | Model-free baseline of Carroll et al. (2019) | `ppo_bc/` |

All world models build on a PyTorch implementation of DreamerV3 in `world_models/core/`. The behaviour-cloned
partners, their training code and the human data are in `partners/`; Overcooked-AI utilities (observation encoding,
layouts, schedules, seats) are in `overcooked/`.

## Installation

```
conda env create -f environment.yml
conda activate hawm
pytest -q
```

## Training and evaluation

```
python train.py --model HAWM --layout cramped_room --seed 9456 --out-dir runs/hawm_cr
python evaluate.py --run-dir runs/hawm_cr --checkpoint 500000 --layout cramped_room --out-json eval.json
```

`--model` takes any name in the table above; `--smoke` runs a short CPU check of the installation.

Layouts: `cramped_room`, `coordination_ring`, `counter_circuit_o_1order`. Seeds: 9456, 1887, 5578, 5987, 516.
The settings of each run are in `configs/<model>/<layout>.json`.

## Reproducing the results

Trained checkpoints are not included. To regenerate the tables and figures from `results/`:

```
bash analysis/reproduce_all.sh
```

Architectures, the mapping to the paper, and departures from DreamerV3 and Carroll et al. (2019) are described in
[docs/DETAILS.md](docs/DETAILS.md).

## Citation and license

If you use this code or the released results, please cite:

```bibtex
@unpublished{roy2026hawm,
  title  = {Human-Aware World Models for Astronaut-AI Teaming: A Conceptual Framework, Proof of Concept, and Research Agenda},
  author = {Roy, Supriya and Palade, Vasile and Brusey, James and Dazeley, Richard},
  year   = {2026},
  note   = {Code: https://github.com/roysup/human-aware-world-model}
}
```

This repository is released under the MIT License (`LICENSE`). It builds on the following MIT-licensed work:
DreamerV3 (Hafner et al., Nature 2025; https://github.com/danijar/dreamerv3, Copyright (c) 2024 Danijar Hafner), which
`world_models/core/` follows and partly ports; Overcooked-AI (https://github.com/HumanCompatibleAI/overcooked_ai, Copyright (c)
2019 Center for Human-Compatible AI), used as an installed dependency; and human_aware_rl and its 2019 human-human
gameplay data (Carroll et al., NeurIPS 2019; Copyright (c) Center for Human-Compatible AI), whose PPO-BC protocol is
re-implemented in `ppo_bc/` and `overcooked/`. `partners/data/` redistributes those trajectories, re-encoded with the
original train/test split and without participant identifiers, and `partners/models/` contains partner models we trained
on them. Please also cite Carroll et al. (2019) when using the human data.
