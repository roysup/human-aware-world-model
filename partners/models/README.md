# Partner models

Behaviour-cloned partners trained with the released recipe of Carroll et al. (2019) on the 2019 human-human games
(`partners/data/`, their train/test split). For each layout, five `bc_train_seed*.npz` candidates were trained on the
training half and five `h_proxy_seed*.npz` candidates on the test half; one of each was selected by hand, as in
Carroll et al. The selected pairs are pinned by SHA-256 in `partners/loading.py` (BC_train) and
`world_models/core/final_evaluation.py` (H_proxy).

| Layout | BC_train | H_proxy |
|---|---|---|
| `cramped_room` | `bc_train_seed5415.npz` | `h_proxy_seed2652.npz` |
| `coordination_ring` | `bc_train_seed5415.npz` | `h_proxy_seed6440.npz` |
| `counter_circuit_o_1order` | `bc_train_seed6440.npz` | `h_proxy_seed5415.npz` |

Files in each layout folder:

- `*_seed*.npz`: the ten candidates (weights and training metadata); `models_manifest.json` lists their SHA-256.
- `features_corrected.npz`: the featurised training data the candidates were trained on.
- `selfplay/`: the stored 100-game self-play of every candidate (evaluation seed 64), used for the choice.
- `review/paireval_*.json`: the 40-game evaluation of the selected pair (evaluation seed 8).
- `manual_selection.json` (Cramped Room and Coordination Ring): the selection record with the files, hashes and the
  summaries above. No such file was written for Counter Circuit; its selected pair is the one in the table, and its
  records are `selfplay/` and `review/paireval_bc_train_seed6440__h_proxy_seed5415.json`.

The training partner during world-model training is BC_train, unmodified or with cooking or serving disabled
(`partners/mixture.py`). A restricted partner that cannot use a station walks to a park tile and waits there; the
park tile is derived from the layout, and on Counter Circuit it is (2, 1) (checked by `tests/partners/test_mixture.py`).
