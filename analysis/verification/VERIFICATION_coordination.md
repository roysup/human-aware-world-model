# Verification: coordination analysis (main text "Coordination", tab:supp_interactions, tab:supp_interference, tab:supp_stages, "Replay verification")

Date: 28 Dec 2026. Manuscript versions checked: main text v8 (27 Dec 2026), supplement v36 (26 Dec 2026).

**Result: every number checked matches (0 mismatches).**
- 348 of 348 table cells in the three supplement tables match.
- 25 of 25 statements in the main-text Coordination section match.
- 10 of 10 statements in the Replay verification paragraph match.
- All derived files are value-identical to the analysis record that produced the manuscript. hierarchy_stats.json/.csv, verify_accounting.json and check_effective_def.json are byte-identical to it. The LaTeX tables differ from the record only in the generator name on line 1.

## 1. Data

`results/coordination/replays/<model>_<layout>_s<seed>_500k_replays.json.gz`, 30 files, 946 KB in total.
- Models: WM and HAWM. Layouts: cramped_room, coordination_ring, counter_circuit_o_1order. Seeds: 9456, 1887, 5578, 5987, 516 (Runs 1–5).
- Each file holds the 500k checkpoint's evaluation games with H_proxy: conditions `h_proxy|P0` and `h_proxy|P1`, 40 games each. That gives 2,400 games in total.

The files were sanitised by a private builder; the sha256 of every raw input and every output is recorded in its log. The changes are:
- The `bc_train|P0/P1` conditions were dropped. The coordination analysis does not use them.
- Four absolute-path fields were reduced to the file name: `checkpoint.path`, `checkpoint.training_partner.path`, `partners.bc_train.path` and `partners.h_proxy.path`. They had held cluster user paths.
- A top-level `"model"` field ("WM" or "HAWM") was added.
- Everything else is unchanged: `joint_actions`, `start_state`, `deliveries`, returns, seeds and the encodings.

The builder asserts that the episode lists are JSON-identical to the raw ones. It also asserts that no string contains an absolute path, a user name or an internal run label.

The sanitised files drive the tool identically:
- All 2,400 games replay exactly.
- All derived values equal those that the record computed from the raw files (Section 3).

## 2. Code and changes to logic

**`diagnostics/coordination/coord_layout.py`**
- Copied from the development tree's `layouts/tools/coord_layout.py`. The original sha256 is `ef0bef17…`, the version the analysis record used.
- Only docstrings were changed: the module docstring and two function docstrings. Internal bundle and file names were removed.
- `check_code_equivalence.py` result: `compared 1, ast_equivalent_comments_or_docstrings_changed 1, mismatches 0`. The executable logic is unchanged.
- The copy's sha256 is `38b3a553…7eb`.
- env_utils is imported from the repository root. `coordination_common.load_coord_layout()` calls the tool's unchanged `install(REPO)`. The repo's `env_utils.py` is AST-equivalent to the development tree's version (checked with the same tool).

**Analysis scripts in `analysis/tables/`.** Each is ported from `coord_hierarchy_20261225/`:

| Port | Original | What changed |
|---|---|---|
| `coordination_common.py` | (new) | Repo-relative paths, list of seeds, models and layouts, loader for the gz replays, iteration in the original order (layout, HAWM/WM, seed, seat, game). |
| `coordination_hierarchy.py` | `coord_hierarchy_v2.py` | Uses argparse instead of `sys.argv`. Reads the released replays. `files` now holds the repo path and the sha256 of the .gz file. Output is renamed to `coord_hierarchy.json`, and a per-seed CSV with the same values is added. |
| `coordination_recovery_censor.py` | `recovery_censor_check_v1.py` | Same kind of change (argparse, released replays, renamed output). |
| `coordination_verify_accounting.py` | `verify_accounting_v1.py` | Same kind of change. |
| `coordination_check_effective.py` | `check_effective_def_v2.py` | Same kind of change. |
| `coordination_stats.py` | `hierarchy_stats_v1.py` | Adds a `--derived-dir` argument. Input and output files are renamed. |
| `coordination_supp_tables.py` | `make_supp_tables_v4.py` | Adds `--derived-dir` and `--out-dir` arguments. Input files are renamed. The comment on line 1 of the output names the new script. Adds a Markdown rendering of the same LaTeX rows (`tex_to_md`, formatting only). |

**No metric definition or statistic was changed.** An AST comparison confirms this. The following functions are identical to the originals:
- `player`, `game` and `nm` (hierarchy);
- `game` and `nm` (recovery);
- `game` (accounting);
- `sig` and `game` (effective check);
- `G`, `ssum`, `ratio` and `pct`, and the measure list (stats);
- `nlab`, `cell`, `v`, `sh` and `nlab2`, and all table-building statements (tables).

Only `main` and the path and I/O statements differ.

Run with `PYTHONPATH=<overcooked_ai>/src`, from the repo root. Run times are on 4 CPUs.
```
python analysis/tables/coordination_hierarchy.py        # ~4 min
python analysis/tables/coordination_recovery_censor.py  # ~4 min
python analysis/tables/coordination_stats.py
python analysis/tables/coordination_supp_tables.py
python analysis/tables/coordination_verify_accounting.py   # optional, ~4 min
python analysis/tables/coordination_check_effective.py     # optional, ~4 min
```

## 3. Outputs and their agreement with the analysis record

| Output | Record file | Agreement |
|---|---|---|
| `results/coordination/derived/coord_hierarchy.json` (103 KB) | `coord_hierarchy_v2.json` | All 2,880 cell values are identical, in the same order. Only `tool`, `files` and `coord_layout_sha256` differ. |
| `results/coordination/derived/coord_hierarchy_per_seed.csv` (21 KB) | none | The same values, one row per layout, model and seed. |
| `results/coordination/derived/recovery_censor_check.json` (9 KB) | `recovery_censor_check_v1.json` | All values are identical. |
| `results/coordination/derived/hierarchy_stats.json` / `.csv` (85 / 40 KB) | `hierarchy_stats_v1.*` | Byte-identical. |
| `results/coordination/derived/verify_accounting.json` | `verify_accounting_v1.json` | Byte-identical. |
| `results/coordination/derived/check_effective_def.json` | `check_effective_def_v2.json` | Byte-identical. |
| `analysis/output/coordination_supp_tables_500k.tex` | `supp_tables_coord_500k_v4.tex` | Identical except the comment on line 1. |
| `analysis/output/coordination_supp_tables_500k.md` | none | Markdown version of the same tables. |
| `analysis/verification/coordination_supp_tables_verification.csv` | none | Comparison of every table cell with supplement v36. |

## 4. Supplement tables against supplement v36

The full table blocks were compared: caption, label and every row.
- Each of the three blocks in v36 is character-identical to the generated output.
- The per-cell list is in `analysis/verification/coordination_supp_tables_verification.csv`. Each row gives the table, row, column, manuscript value, released value and match.

| Table | Cells compared | Match | Mismatch |
|---|---|---|---|
| tab:supp_interactions (10 rows × 9 cells: WM, HAWM and n/5 per layout) | 90 | 90 | 0 |
| tab:supp_interference (30 run rows, 6 mean rows and 3 n/5 rows, × 5 columns) | 195 | 195 | 0 |
| tab:supp_stages (7 rows × 9 cells) | 63 | 63 | 0 |
| **Total** | **348** | **348** | **0** |

## 5. Main text, Coordination section

The released values come from `hierarchy_stats.json`. "n/5" counts the seeds in which HAWM was higher or lower than WM.

| # | Manuscript statement | Released value | Result |
|---|---|---|---|
| 1 | Means over 5 seeds, 80 episodes per seed (40 per position) | 80 games per cell (2 × 40), 30 cells | match |
| 2 | CoR ineffective interactions: HAWM 5, WM 30 | 5.345 / 30.438 | match |
| 3 | CoR blocked by H_proxy: 0.8 vs 4.7 | 0.828 / 4.652 | match |
| 4 | CoR ineffective and blocked consistent in all 5 seeds | lower in 5/5 for both | match |
| 5 | CoR onion from dispenser higher in all 5 seeds | 19.22 / 12.37, 5/5 | match |
| 6 | CoR onion into pot higher in all 5 seeds | 18.82 / 11.94, 5/5 | match |
| 7 | CoR dish from dispenser higher in all 5 seeds | 7.10 / 5.98, 5/5 | match |
| 8 | CoR soup from pot higher in all 5 seeds | 6.86 / 5.68, 5/5 | match |
| 9 | CoR soup delivered higher in all 5 seeds | 6.69 / 5.53, 5/5 | match |
| 10 | CoR recovery 4.5 vs 6.9 steps, in all five seeds | 4.542 / 6.941, lower in 5/5 | match |
| 11 | CoR collision frequency varied across seeds | collision steps 51.55 / 47.23, 3/2 | match |
| 12 | CoR deadlock steps 16.5 vs 12.7, in four of five seeds | 16.495 / 12.725, higher in 4/5 | match |
| 13 | CR ineffective interactions 31 vs 63 (about half) | 31.328 / 62.990 (ratio 0.50) | match |
| 14 | CR ineffective consistent in all 5 seeds | lower in 5/5 | match |
| 15 | CR recipe-stage activity varied | stages 3/2, 3/2, 2/3, 2/3, 2/3; sum 4/1 | match |
| 16 | CR collisions varied | collision steps 2/3 | match |
| 17 | CR deadlocks varied | deadlock steps 2/3 | match |
| 18 | CR recovery 10.7 vs 6.9 | 10.714 / 6.896 (higher in 5/5) | match |
| 19 | CC onion-potting share 0.60 vs 0.43 | 0.603 / 0.430 | match |
| 20 | CC potting share consistent in all 5 seeds | higher in 5/5 | match |
| 21 | CC soup-delivery share generally lower | 0.17 / 0.52, lower in 3/5 (1 tie) | match |
| 22 | CC other effectiveness measures varied | ineffective 2/3, blocked 3/2, effective share 3/2 | match |
| 23 | CC physical-interference measures varied | collision steps 3/2, deadlock 2/3, recovery 3/2 | match |
| 24 | Overall: fewer ineffective interactions in CoR and CR consistently | 5/5 lower in both | match |
| 25 | Interference differences vary across layouts and measures | no collision or deadlock measure was 5/5 in any layout | match |

Definition note: the recovery wording in the text is "until either agent next made an effective interaction". The tool stops at the next held-object change of either player, a delivery or a potting. Under the 2019 dynamics every delivery and every potting also changes the held object, so the two definitions coincide.

## 6. Replay verification paragraph (supplement)

The released values come from `verify_accounting.json`, `check_effective_def.json`, `coord_hierarchy.json` and `recovery_censor_check.json`.

| # | Statement | Released value | Result |
|---|---|---|---|
| 1 | Every recorded game reproduced exactly | `exact` 2,400 of 2,400 | match |
| 2 | STAY, MOVE and INTERACT sum to 400 in every game | no `V1_*` violation, for both players | match |
| 3 | Move outcomes are mutually exclusive and exhaustive | no `V3`/`V4`/`V5` violation; `V6` residual 0 for both players | match |
| 4 | All 75,256 moves into the teammate's cell targeted its current cell | `ag|mv_teammate_cur` = 75,256; `next_only` = 0 | match |
| 5 | All 6,713 moves into a shared free cell were simultaneous attempts | `ag|mv_other` = `ag|mv_other_partner_same_target` = 6,713 | match |
| 6 | 189,352 agent interactions checked | `ag|L1_interact` = 189,352 (sum of the effective-check table, 189,352) | match |
| 7 | Every delivery and every pot or counter change coincided with a held change, except four shared-counter cases | the only exceptions are `counter|held0|tile1|shared1` = 3 and `counter|held1|tile0|shared1` = 1; all deliveries have `held1` | match |
| 8 | In 3 of them the counter changed through H_proxy's action and the agent's INTERACT counted as ineffective; in 1 it counted as effective | 3 and 1 | match |
| 9 | Effective interactions by type sum exactly to the effective count in every run | 0 of 30 cells differ; no `eff_other_*` category occurs | match |
| 10 | Recovery recomputed independently matched in all 2,400 games | `matches_coord_layout` sums to 2,400; mismatch 0 | match |

## 7. Unresolved or noted items

- `coord_layout_batch.py` and `diag_tools_v3/coord.py` were not ported. The coordination results do not use them.
- The released replays keep the training-partner and H_proxy file names (`bc_train_seed5415.npz`, `h_proxy_seed2652.npz`), the checkpoint sha256 and `checkpoint.variant` = `"dv3"`, which is the same for both models. Whether these partner files themselves are released is outside the scope of this check.
- The dropped `bc_train` conditions are still in the private records if they are needed later.
- The tables label the models `$\mathrm{WM}_{\mathrm{BC}}$` and `$\mathrm{HAWM}_{\mathrm{BC}}$`, exactly as in the supplement.
