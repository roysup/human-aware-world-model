"""Supplementary figure: UMAP projections of HAWM's teammate component z_team at 500k in its recorded H_proxy evaluation
games (rows: Runs 1-5, columns: layouts; 32,000 states per panel), coloured by the partner's actual held object
(fig:supp_hp_umap).

Data: results/teammate_representation/hproxy_games_500k/
  - hproxy_500k_umap_and_labels.npz: released 2-D embeddings, the partner's held object (from re-simulating the
    recorded games), game index, seat and time step for every state;
  - hproxy_500k_zteam.npz: the z_team categories (posterior samples, 8 variables x 16 classes) for every state.
By default the figure is drawn from the released embeddings. --recompute-umap refits every panel from z_team with the
settings in the caption (one-hot code, hamming, 30 neighbours, min_dist 0.15, random_state 0); UMAP output can differ
across library versions and the refit takes several minutes per panel.
Outputs: analysis/output/fig_supp_hproxy_umap_500k_grid.{pdf,png} and _numbers.json
Usage: python analysis/figures/fig_supp_hproxy_umap_500k_grid.py [--recompute-umap]
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "teammate_representation" / "hproxy_games_500k"
OUT = ROOT / "analysis" / "output"
PANEL, EDGE = "#F7F6FB", "#C9C6D6"
HELD_COL = ["#BDBBC9", "#E0A400", "#2F5F9E", "#1FA392"]; HELD_NAME = ["empty-handed", "onion", "dish", "soup"]
LAYOUTS = [("cramped_room", "Cramped Room"), ("coordination_ring", "Coordination Ring"), ("counter_circuit_o_1order", "Counter Circuit")]
SEEDS = [9456, 1887, 5578, 5987, 516]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute-umap", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    D = np.load(DATA / "hproxy_500k_umap_and_labels.npz"); Z = np.load(DATA / "hproxy_500k_zteam.npz")
    num = {"panels": {}, "umap": "recomputed" if a.recompute_umap else "released embeddings"}
    fig, axs = plt.subplots(5, 3, figsize=(7.2, 10.2))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.965, bottom=0.05, wspace=0.05, hspace=0.07)
    for r, seed in enumerate(SEEDS):
        for c, (L, name) in enumerate(LAYOUTS):
            ax = axs[r, c]; k = f"{L}|s{seed}"
            y = D[k + "|held"].astype(int); z = Z[k + "|z_team"]
            assert z.shape == (80, 400, 8) and len(y) == z.shape[0] * z.shape[1]
            if a.recompute_umap:
                import umap
                X = np.eye(16, dtype=np.float32)[z.astype(int)].reshape(-1, 128)
                E = umap.UMAP(n_neighbors=30, min_dist=0.15, metric="hamming", random_state=0).fit_transform(X)
            else:
                E = D[k + "|emb"]
            num["panels"][k] = {"states": int(len(y)), "games": int(len(np.unique(D[k + "|game"]))), "seat_counts_games": np.bincount(D[k + "|seat"][::400]).tolist(),
                                "t_range": [int(D[k + "|t"].min()), int(D[k + "|t"].max())], "held_counts": np.bincount(y, minlength=4).tolist(),
                                "all_games_exactly_resimulated": bool(D[k + "|exact"].all())}
            order = np.random.default_rng(0).permutation(len(y))
            ax.scatter(E[order, 0], E[order, 1], s=0.5, c=np.array(HELD_COL)[y[order]], alpha=0.55, linewidths=0, rasterized=True)
            ax.set_facecolor(PANEL); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="datalim")
            for sp in ax.spines.values(): sp.set_color(EDGE); sp.set_linewidth(0.7)
            if r == 0: ax.set_title(f"({'abc'[c]}) {name}", fontsize=10, loc="left", pad=4)
            if c == 0: ax.set_ylabel(f"Run {r + 1}", fontsize=10, labelpad=4)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=5.5, mfc=col, mec="none", label=n) for col, n in zip(HELD_COL, HELD_NAME)],
               title="Partner's held object", title_fontsize=8.5, loc="lower center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.6)
    fig.savefig(OUT / "fig_supp_hproxy_umap_500k_grid.pdf", dpi=600); fig.savefig(OUT / "fig_supp_hproxy_umap_500k_grid.png", dpi=110)
    json.dump(num, open(OUT / "fig_supp_hproxy_umap_500k_grid_numbers.json", "w"), indent=1)
    print(len(num["panels"]), "panels;", sorted({v["states"] for v in num["panels"].values()}), "states per panel")


if __name__ == "__main__":
    main()
