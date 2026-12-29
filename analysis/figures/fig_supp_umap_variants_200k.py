"""Supplementary figure: per-time-step projections of z_team at 200k for HAWM and its architectural variants, coloured by
the partner's held object, with the 15-nearest-neighbour accuracy for the partner's held object (fig:supp_umap_variants).

Data: results/teammate_representation/probe_games_200k/ (192 controlled probe games per layout, t = 5, 10, ..., 400).
  - the 15-NN accuracies (hamming, 5 folds split by episode) are recomputed here from the released latents;
  - the 2-D embeddings are the released UMAP outputs (first training seed); --recompute-umap refits them.
Outputs: analysis/output/fig_supp_umap_variants_200k.{pdf,png} and _numbers.json
Usage: python analysis/figures/fig_supp_umap_variants_200k.py [--recompute-umap] [--sklearn]
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "teammate_representation" / "probe_games_200k"
OUT = ROOT / "analysis" / "output"
LAYS = ["cramped_room", "coordination_ring", "counter_circuit_o_1order"]
LN = ["Cramped Room", "Coordination Ring", "Counter Circuit"]
SEEDS = [9456, 1887, 5578, 5987, 516]
MODELS = [("HAWM", "HAWM", "#F69545"), ("HAWM-Coupled", "Coupled", "#7B6BA8"), ("HAWM-Decoupled", "Decoupled", "#4E9A6B"),
          ("HAWM-Separated", "Separated", "#C4577A")]
INK, PANEL = "#2B2B33", "#F3F1FA"; HC = ["#C9C6D6", "#E0A400", "#3E7CB1", "#C0392B"]; HN = ["empty-handed", "onion", "dish", "soup"]


def knn_neighbours(Xte, Xtr, k=15, chunk=1024):
    """Brute-force k nearest neighbours under the hamming metric on one-hot codes (8 variables x 16 classes).
    For one-hot rows, hamming distance = 2 * (8 - matches) / 128, computed exactly; neighbours are selected with
    np.argpartition, as in scikit-learn's brute-force search. This is a fast equivalent of
    KNeighborsClassifier/Regressor(15, metric="hamming"); --sklearn uses scikit-learn directly (much slower)."""
    out = []
    for i in range(0, len(Xte), chunk):
        D = (2.0 * (8.0 - Xte[i:i + chunk] @ Xtr.T)) / 128.0
        out.append(np.argpartition(D, k - 1, axis=1)[:, :k])
    return np.concatenate(out)


def knn_acc(Xtr, ytr, Xte, yte, use_sklearn=False, I=None):
    if use_sklearn:
        return KNeighborsClassifier(15, metric="hamming", n_jobs=-1).fit(Xtr, ytr).score(Xte, yte)
    I = knn_neighbours(Xte, Xtr) if I is None else I
    pred = np.array([np.bincount(r, minlength=4).argmax() for r in ytr[I]])   # ties -> smallest label, as scikit-learn
    return float((pred == yte).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute-umap", action="store_true"); ap.add_argument("--sklearn", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = dict(np.load(DATA / "umap_variants_200k.npz"))
    rec = {(r["layout"], r["model"], int(r["seed"])): r for r in csv.DictReader(open(DATA / "recorded_scores_partner_held_200k.csv"))}
    res, lab, base = [], {}, {}
    for L in LAYS:
        lb = np.load(DATA / f"labels_{L}.npz"); lt = np.load(DATA / f"latents_{L}.npz")
        E, T = lb["partner_held"].shape; y = lb["partner_held"].ravel().astype(int); grp = np.repeat(np.arange(E), T)
        lab[L] = y; base[L] = np.bincount(y, minlength=4).max() / len(y)
        for m, _, _ in MODELS:
            for s in SEEDS:
                z = lt[f"{m}|s{s}|t_steps"]; X = np.eye(16, dtype=np.float64)[z.astype(int)].reshape(E * T, -1)
                acc = float(np.mean([knn_acc(X[tr], y[tr], X[te], y[te], a.sklearn) for tr, te in GroupKFold(5).split(X, y, grp)]))
                res.append({"layout": L, "model": m, "seed": s, "partner_held_knn15_acc": acc, "recorded_acc": float(rec[(L, m, s)]["partner_held_knn15_acc"])})
                print(L, m, s, round(acc, 4), flush=True)
                if a.recompute_umap and s == SEEDS[0]:
                    import umap
                    emb[f"{L}|{m}"] = umap.UMAP(n_neighbors=30, min_dist=0.15, metric="hamming", random_state=0).fit_transform(X.astype(np.float32)).astype(np.float32)
    num = {"per_seed": res, "majority": base, "layout_means": {L: {m: float(np.mean([r["partner_held_knn15_acc"] for r in res if r["layout"] == L and r["model"] == m]))
                                                                   for m, _, _ in MODELS} for L in LAYS},
           "umap": "recomputed" if a.recompute_umap else "released embeddings",
           "max_abs_diff_vs_recorded": max(abs(r["partner_held_knn15_acc"] - r["recorded_acc"]) for r in res)}
    json.dump(num, open(OUT / "fig_supp_umap_variants_200k_numbers.json", "w"), indent=1, default=float)
    fig = plt.figure(figsize=(13.2, 8.6)); gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.95], wspace=0.10, hspace=0.34); k = 0
    for i, L in enumerate(LAYS):
        y = lab[L]; order = np.random.default_rng(0).permutation(len(y))
        for j, (m, short, col) in enumerate(MODELS):
            ax = fig.add_subplot(gs[i, j]); ax.set_facecolor(PANEL); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            U = emb[f"{L}|{m}"][order]; ax.scatter(U[:, 0], U[:, 1], s=1.2, c=np.array(HC)[y[order]], lw=0, alpha=0.75, rasterized=True)
            if i == 0: ax.set_title(m, fontsize=10.5, color=col, fontweight="bold", pad=10)
            if j == 0: ax.set_ylabel(LN[i], fontsize=11)
            ax.text(0.98, 1.02, "abcdefghijklmno"[k], transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold"); k += 1
        ax = fig.add_subplot(gs[i, 4]); ax.set_facecolor(PANEL)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for j, (m, short, col) in enumerate(MODELS):
            v = np.array([r["partner_held_knn15_acc"] for r in res if r["layout"] == L and r["model"] == m])
            ax.scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, s=11, color=col, alpha=0.55, lw=0, zorder=3)
            ax.errorbar(j, v.mean(), v.std(ddof=1) / np.sqrt(len(v)), fmt="o", ms=7, color=col, mec="white", mew=0.9, elinewidth=1.6, zorder=5)
        ax.axhline(base[L], color=INK, lw=0.8, ls=(0, (3, 3))); ax.text(3.45, base[L], "majority\nclass", fontsize=6.5, color="#6A6A7E", va="center")
        ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.4, 0.9); ax.set_xticks(range(4))
        ax.set_xticklabels([s for _, s, _ in MODELS], fontsize=7, rotation=25, ha="right")
        ax.grid(axis="y", color="white", lw=1); ax.set_axisbelow(True)
        if i == 0: ax.set_title("Partner's held object read\nfrom $z^{team}$ (15-NN accuracy)", fontsize=9, loc="left", pad=10)
        ax.text(0.98, 1.02, "abcdefghijklmno"[k], transform=ax.transAxes, ha="right", va="bottom", fontsize=10, fontweight="bold"); k += 1
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, ms=6, color=HC[v], label=f"partner {HN[v]}") for v in range(4)],
               loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.42, 0.04))
    for e in ("pdf", "png"): fig.savefig(OUT / f"fig_supp_umap_variants_200k.{e}", dpi=200, bbox_inches="tight")
    print("max |recomputed - recorded| =", num["max_abs_diff_vs_recorded"])


if __name__ == "__main__":
    main()
