# Technical details

## Repository structure

| Path | Contents |
|---|---|
| `world_models/core/` | PyTorch implementation of DreamerV3 (Hafner et al., 2025) following `danijar/dreamerv3` (commit `e3f0224`): networks, distributions, RSSM, observation model, heads, losses, imagination, replay, optimiser, normalisers, trainer (`training.py`), checkpoint loading (`state.py`), evaluation (`evaluation.py`, `final_evaluation.py`) |
| `world_models/*.py` | the reported world models (WM, HAWM and the architectural variants) and `registry.py` (public names, internal identifiers, configurations) |
| `partners/` | partner loading and the H_proxy firewall (`loading.py`), the training-partner mixture (`mixture.py`), behaviour cloning (`bc.py`, `features.py`, `training.py`, `evaluation.py`, `data_split.py`, `candidate_review.py`), selected models (`models/`) and human data (`data/`) |
| `overcooked/` | experiment-specific Overcooked-AI utilities: the environment wrapper and observation encodings, Carroll et al.'s layouts, schedules and seat sequence |
| `ppo_bc/` | the model-free PPO-BC baseline of Carroll et al. (2019) |
| `configs/`, `results/`, `analysis/`, `diagnostics/` | run configurations, released results, scripts that regenerate the reported tables and figures, the coordination replay tool |
| `tests/` | test suite (`pytest -q`) |

Upstream Overcooked-AI is an installed dependency pinned to the commit used in the experiments (`environment.yml`).

### Model identifiers and checkpoints

The public names map to internal identifiers that the trainer's `--model` flag takes and that every checkpoint
records (`world_models/registry.py`). The identifiers and the checkpoint format are unchanged from the runs that
produced the results, so their checkpoints load with this code. Checkpoints also record the code files of the run in
their provenance field; runs made before the repository was reorganised list the former paths (`rssm/...`).

| Public name | Internal identifier | Module |
|---|---|---|
| WM | `wmdv3` | `world_models/wm.py` |
| HAWM | `hawm` | `world_models/hawm.py` |
| HAWM-Coupled | `hawmmod` | `world_models/coupled.py` |
| HAWM-Decoupled | `hawmind` | `world_models/decoupled.py` |
| HAWM-Separated | `hawmindsep` | `world_models/separated.py` |
| HAWM-Coupled-Separated | `hawmmodsep` | `world_models/coupled_separated.py` |

## Architectures

All world models are DreamerV3-style recurrent state-space models (RSSMs) trained online in Overcooked-AI, with the
same encoder family, decoder family, reward predictor, actor, critic, optimizer and training protocol
(`configs/`). Sizes below are for the reported preset `dv3-12m-coop`.

Notation: `h_t` deterministic recurrent state, `z_t` stochastic latent (categorical, straight-through gradients, 1%
uniform mixture), `e_t` encoder embedding of the observation, `a^ego`, `a^team` the two agents' actions.

### WM (`world_models/wm.py`, internal identifier `wmdv3`)

`h_t = f(h_{t-1}, z_{t-1}, a^ego_{t-1})`, a block GRU of 2048 units in 8 blocks. Posterior `q(z_t | h_t, e_t)` and prior
`p(z_t | h_t)` over one 32x16 latent. The decoder, reward predictor, actor and critic read `[h_t, z_t]`. There is no
teammate-action predictor; the teammate is part of the environment and enters only through the observations.

### HAWM (`world_models/hawm.py`, internal identifier `hawm`)

The same block GRU, conditioned on the joint action: `h_t = f(h_{t-1}, z_{t-1}, a^ego_{t-1}, a^team_{t-1})`. The latent
is split into `z^env_t` (32x16) and `z^team_t` (8x16), each with its own posterior and prior reading the full `h_t` (the
posteriors also read `e_t`). Each component has its own KL terms and its own free-nats floor (1 nat). The decoder reads
`[h_t, z^env_t]`; the teammate-action predictor `p_psi(a^team_t | z^team_t)` reads only `z^team_t` and is trained with
cross-entropy on the observed teammate action (no stop-gradient, so it shapes `z^team`); the reward predictor, actor and
critic read the full state `[h_t, z^env_t, z^team_t]`. In imagination, the ego action is sampled from the actor and the
teammate action from `p_psi`.

### HAWM-Coupled (`world_models/coupled.py`, internal identifier `hawmmod`)

Two block GRUs with separate weights: an environment module `h^env` (1536 units, 6 blocks) and a teammate module
`h^team` (512 units, 2 blocks). Each module is updated from its own previous `h` and `z`, the other module's previous
`h` and `z` (cross-conditioning at t-1) and the joint action. Each latent's prior reads only its own module's `h`; each
posterior reads its own module's `h` and the shared `e_t`. The decoder reads `[h^env_t, z^env_t]`; the teammate-action
predictor reads `z^team_t`; reward, actor and critic read the full state. HAWM-Coupled and HAWM-Decoupled share one
implementation (`world_models/split_recurrent.py`, `ModularRSSM` with `cross=True` / `cross=False`).

### HAWM-Decoupled (`world_models/decoupled.py`, internal identifier `hawmind`)

HAWM-Coupled with the other module's `h` and `z` set to zero at the input of each module's update (same tensors and
initialization; the masked input weights receive exactly zero gradient). The modules remain coupled through the joint
action, the shared encoder embedding, the shared losses and the policy.

### HAWM-Separated (`world_models/separated.py`, internal identifier `hawmindsep`)

HAWM-Decoupled with separate encoders and decoders: the teammate encoder receives the partner-related observation
entries and context, the environment encoder the remaining entries; each decoder reconstructs only its assigned
entries from its module's `h` and `z`.

### HAWM-Coupled-Separated (`world_models/coupled_separated.py`, internal identifier `hawmmodsep`; supplementary)

HAWM-Coupled with the separate encoders and decoders of HAWM-Separated. Reported only in the supplementary tables.
HAWM-Separated subclasses this model.

### Internal variants not reported

The trainer accepts further `--model` values used during development (`wm`: joint action with a teammate head on the
full state; `wmcap`, `hawmjkl`, `hawmfull`, and `hawm --ac-input env`). They share code paths with the reported models
and are kept so that the code is the code that produced the reported runs; no configuration or result for them is
released.

## Departures from DreamerV3

- **Replay.** Capacity 200,000 stored steps (DreamerV3: 5e6), counted per environment stream ring; replay ratio 128
  replayed steps per collected step; uniform replay with an online queue. The inferred model state of each stored step
  is kept in the replay and written back after each update, as in DreamerV3. The recurrent state is cached as float16
  (DreamerV3: bfloat16), latents as int8 indices, observations as uint8.
- **Numerics.** Strict float32 with TF32 disabled (DreamerV3 computes in bfloat16).
- **Heads.** No continuation predictor: the imagined continuation is the constant discount `1 - 1/333`. The actor
  distribution has no uniform mixture. The two-hot bins use DreamerV3's mirrored construction.
- **Teammate-action predictor** (teammate-aware models only; no DreamerV3 counterpart): loss scale 1, cross-entropy
  averaged over valid steps (masked at episode ends).
- **Observation model.** Encoder and decoder adapted to the 26-channel symbolic grid (Bernoulli likelihoods for binary
  channels, categorical likelihoods for count channels).
- **HAWM relative to the factorization proposed by Leroy-Stone.** See the paper's "Relation to prior work" paragraph:
  the decoder also reads `h_t`; actor and critic read the full state; per-component KL terms with per-component free
  nats; teammate actions sampled from the predictor in imagination.
- **WM is not an isolated ablation of HAWM.** WM (`wmdv3`) differs from HAWM in the latent partition, the
  teammate-action supervision and the joint-action conditioning together.

## Partners and PPO-BC relative to Carroll et al. (2019)

- **Human data.** The exact 2019 session-level train/test split of the human-human games, re-derived and checked game
  by game (`partners/`).
- **Behavior cloning.** Carroll et al.'s released recipe (random 85/15 time-step split, fixed epochs per layout, final
  epoch kept), two hidden layers of 64 units (as in their code; the paper text states 32), and a corrected 64-dimensional
  state featurizer. Five BC_train and five H_proxy candidates per layout (seeds 5415, 2652, 6440, 1965, 6647); one of each
  selected by hand from 100-game self-play and a 40-game pair evaluation, without using any learning-agent result
  (`partners/models/README.md`). Candidates with the same seed share initial weights.
- **Anti-stuck rule.** Carroll et al.'s stochastic BC agent (stuck time 3). One partner agent per environment and seat,
  reset every episode; Carroll et al.'s training code shared one history across environments.
- **PPO-BC** is a PyTorch re-implementation of Carroll et al.'s PPO-BC with their self-play-to-BC schedule. The loss
  coefficients are those their TensorFlow graph executed (`--coef-source as_run`: entropy 0, value-function 0.5,
  gradient clip 0.5 on every layout) rather than the configured values (entropy 0.1, gradient clip 0.1, value-function
  0.5, or 0.1 on Counter Circuit). The learner uses the same 26-channel observation as the world models. PPO-BC is
  reported at iteration 42 (504,000 environment steps), the checkpoint closest to the world models' budget.

## Protocol

- **Training partner.** Always the pinned BC_train, in each episode unmodified or with cooking or serving disabled
  (equal probability; the prohibited interact action gets probability zero and the others are renormalized). H_proxy is
  never used in training; the trainer refuses any other partner file.
- **Reward.** Sparse team reward plus both agents' shaping rewards, with the shaping weight annealed linearly from 1 to
  0 over 10^6 environment steps (applied when a batch is sampled). Evaluation uses the sparse team reward only. Both
  reported checkpoints (200k and 500k) are therefore taken while shaping is still active.
- **Seats.** The learning agent's player position follows the fixed seat sequence of Carroll et al.'s code; the
  sequence is the same in every run.
- **Checkpoints.** WM and HAWM are reported at 500,000 environment steps, the architectural variants at 200,000 steps.
- **Evaluation.** One evaluation of each reported checkpoint, 40 episodes per partner and seat, evaluation seed 2026,
  ego actions sampled from the actor. The coordination measures replay these recorded games.
- **Determinism.** All reported world-model runs used strict deterministic algorithms (recorded as `deterministic: true`
  in each run's arguments).
- **Pilot runs.** The Cramped Room seed-516 runs of HAWM-Separated and HAWM-Coupled-Separated were first run as
  single-seed exploratory runs and inspected before the separated-encoder variants were run on the other seeds and
  layouts. They are included in the reported tables; a sensitivity analysis without them is reported in the supplement
  and reproduced by `analysis/tables/architectural_variants.py`. The separated-encoder variants were added after the
  pre-specified HAWM-Coupled versus HAWM-Decoupled comparison.
- **Counter Circuit partners.** BC_train seed 6440 and H_proxy seed 5415, with the partner-mixture park tile (2, 1).
  In the reported runs these pins were registered in memory at run time by the release's command-line wrappers; they
  are now listed with the other layouts in `partners/loading.py` and `world_models/core/final_evaluation.py` (same
  files, same SHA-256).

## Reproducibility

### From paper item to data and script

Run all scripts from the repository root; outputs are written to `analysis/output/`. `bash analysis/reproduce_all.sh`
runs all of them.

| Paper item | Released data | Script |
|---|---|---|
| Fig. res_reward (team reward at 500k) | `results/cooperative_performance/episode_returns_500k.csv` | `analysis/figures/fig_cooperative_performance.py` |
| Paired HAWM-WM differences, PPO-BC and BC_train+H_proxy numbers (text) | same | `analysis/tables/cooperative_performance.py` |
| Fig. res_curves (training curves) | `results/training_curves/eval_curves.csv` | `analysis/figures/fig_training_curves.py` |
| Table arch200k_main; supplement tables arch200k_all, contrasts200k | `results/architectural_variants/episode_returns_200k.csv` | `analysis/tables/architectural_variants.py` |
| Coordination (text); supplement tables supp_interactions, supp_interference, supp_stages; replay verification | `results/coordination/replays/` (recorded H_proxy games at 500k) | `analysis/tables/coordination_*.py` (tool: `diagnostics/coordination/coord_layout.py`) |
| Supplement representation figures (UMAP, own held object, partner profile, variants) | `results/teammate_representation/probe_games_200k/` | `analysis/figures/fig_supp_umap_*.py` |
| Supplement teammate-action prediction and UMAP with H_proxy at 500k | `results/teammate_representation/hproxy_games_500k/` | `analysis/figures/fig_supp_hproxy_*.py` |
| Supplement role flexibility | `results/role_flexibility/role_flexibility_500k_per_condition.csv` | `analysis/figures/fig_supp_role_flexibility_500k.py` |
| Limitations: held-out PPO teammate-latent information; latent-replacement sensitivity | `results/teammate_representation/limitations/` | data only (see its README) |

`results/INDEX.csv` lists, for every released evaluation, the model, layout, seed, checkpoint, partner, internal run
name and configuration file. Each results folder has a README describing its columns.

### What is exact and what is statistical

- **Exact.** Every table, figure and in-text number is recomputed from the released results by the scripts above.
  The coordination measures are recomputed by replaying the recorded games in the simulator, which reproduces every
  game exactly. The UMAP embeddings are released as computed; scores derived from them are recomputed exactly
  (`--recompute-umap` refits them, but the layout depends on the umap-learn version).
- **Requires retraining.** The per-episode returns themselves, the training curves, the latent states behind the
  representation analyses, the teammate-action prediction metrics, the latent-replacement effects and the
  role-flexibility evaluations come from trained checkpoints, which are not released. Retraining with `train.py` and
  re-evaluating with `evaluate.py` replicates them statistically.

### Configurations

`configs/<model>/<layout>.json` holds the exact trainer flags of each reported configuration. They were generated from
the launcher that started the reported runs and checked against the recorded arguments of all 88 WM and HAWM run
records available (all matched; the architectural variants use the same flags with their own `--model`). The only
change since is the partner path (`partners/models/<layout>/...` instead of the former `bc_models/carroll_recipe_<layout>/...`);
the partner files are identical and the trainer verifies their SHA-256. Training seeds: 9456, 1887, 5578, 5987, 516.

### Determinism

The reported world-model runs used strict deterministic algorithms (`--deterministic`, `PYTHONHASHSEED=0`,
deterministic cuBLAS workspaces; `world_models/core/determinism.py`) on single NVIDIA A100 GPUs. The test suite checks that a
resumed run reproduces the uninterrupted run on the CPU. Bitwise reproduction requires the same GPU model, driver and library versions; on other hardware,
expect statistical rather than bitwise agreement. `train.py` sets the required environment variables itself.

### Tests

`pytest -q` runs the test suite: the DreamerV3 components against reference outputs computed with the original
implementation (`tests/world_models/core/golden/`), the world models and their variants, the trainer (including
bit-identical resume on the CPU), partners and the H_proxy firewall, the Overcooked utilities against fixtures from
Carroll et al.'s 2019 code, PPO-BC, and the command-line layer.
