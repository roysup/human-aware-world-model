"""Supplementary figure: per-time-step projections at 200k coloured by the agent's own held object and by time in the
episode, with the 15-nearest-neighbour accuracy for the agent's own held object (fig:supp_umap_own).

Data: results/teammate_representation/probe_games_200k/ (192 controlled probe games per layout, t = 5, 10, ..., 400).
  - the 15-NN accuracy (own held object) and the 15-NN R^2 (time step) are recomputed here from the released latents;
  - the 2-D embeddings are the released UMAP outputs (first training seed). Use --recompute-umap to refit them from the
    released latents (UMAP output differs across library versions; the scores do not depend on it).
Outputs: analysis/output/fig_supp_umap_ownheld_time_200k.{pdf,png} and fig_supp_umap_ownheld_time_200k_numbers.json
Usage: python analysis/figures/fig_supp_umap_ownheld_time_200k.py [--recompute-umap] [--sklearn]
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "teammate_representation" / "probe_games_200k"
OUT = ROOT / "analysis" / "output"
LAYS = ["cramped_room", "coordination_ring", "counter_circuit_o_1order"]
LN = ["Cramped Room", "Coordination Ring", "Counter Circuit"]
SEEDS = [9456, 1887, 5578, 5987, 516]
MODELS = ["WM", "HAWM"]
TEAL, ORANGE, INK, PANEL = "#2C6676", "#F69545", "#2B2B33", "#F3F1FA"
HC = ["#C9C6D6", "#E0A400", "#3E7CB1", "#C0392B"]; HN = ["empty-handed", "onion", "dish", "soup"]
TCM = LinearSegmentedColormap.from_list("t", ["#F3E3C3", "#E39B5B", "#A33F63", "#3B1F4F"])


def onehot(idx):
    return np.eye(16, dtype=np.float64)[idx.astype(int)].reshape(idx.shape[0] * idx.shape[1], -1)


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


def scores(X, ye, yt, grp, use_sklearn=False):
    acc, r2 = [], []
    for tr, te in GroupKFold(5).split(X, ye, grp):
        if use_sklearn:
            acc.append(knn_acc(X[tr], ye[tr], X[te], ye[te], True))
            r2.append(KNeighborsRegressor(15, metric="hamming", n_jobs=-1).fit(X[tr], yt[tr]).score(X[te], yt[te]))
        else:
            I = knn_neighbours(X[te], X[tr])
            acc.append(knn_acc(X[tr], ye[tr], X[te], ye[te], I=I)); r2.append(r2_score(yt[te], yt[tr][I].mean(1)))
    return float(np.mean(acc)), float(np.mean(r2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute-umap", action="store_true"); ap.add_argument("--sklearn", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = dict(np.load(DATA / "umap_steps_200k.npz"))
    rec = {(r["layout"], r["model"], int(r["seed"])): r for r in csv.DictReader(open(DATA / "recorded_scores_ownheld_time_200k.csv"))}
    res, lab = [], {}
    for L in LAYS:
        lb = np.load(DATA / f"labels_{L}.npz"); lt = np.load(DATA / f"latents_{L}.npz")
        E, T = lb["ego_held"].shape
        ye = lb["ego_held"].ravel().astype(int); yt = np.tile(lb["t_steps"] / 400.0, E); grp = np.repeat(np.arange(E), T)
        base = np.bincount(ye, minlength=4).max() / len(ye)
        lab[L] = (ye, np.tile(lb["t_steps"], E))
        for m in MODELS:
            for s in SEEDS:
                X = onehot(lt[f"{m}|s{s}|t_steps"])
                acc, r2 = scores(X, ye, yt, grp, a.sklearn)
                r = rec[(L, m, s)]
                res.append({"layout": L, "model": m, "seed": s, "ego_held_knn15_acc": acc, "time_knn15_r2": r2, "majority": base,
                            "recorded_acc": float(r["ego_held_knn15_acc"]), "recorded_r2": float(r["time_knn15_r2"])})
                print(L, m, s, round(acc, 4), round(r2, 4), flush=True)
                if a.recompute_umap and s == SEEDS[0]:
                    import umap
                    emb[f"{L}|{m}"] = umap.UMAP(n_neighbors=30, min_dist=0.15, metric="hamming", random_state=0).fit_transform(X.astype(np.float32)).astype(np.float32)
    # ---- caption numbers
    num = {"per_seed": res, "layout_means": {}, "umap": "recomputed" if a.recompute_umap else "released embeddings"}
    for L in LAYS:
        g = lambda m, k: np.array([r[k] for r in res if r["layout"] == L and r["model"] == m])
        h, w = g("HAWM", "ego_held_knn15_acc"), g("WM", "ego_held_knn15_acc")
        num["layout_means"][L] = {"HAWM_acc": h.mean(), "WM_acc": w.mean(), "HAWM_lower_in_seeds": int((h < w).sum()),
                                  "HAWM_max_below_WM_min": bool(h.max() < w.min()), "majority": res[[r["layout"] for r in res].index(L)]["majority"],
                                  "time_r2_range": [float(min(g("HAWM", "time_knn15_r2").min(), g("WM", "time_knn15_r2").min())),
                                                    float(max(g("HAWM", "time_knn15_r2").max(), g("WM", "time_knn15_r2").max()))]}
    num["max_abs_diff_vs_recorded"] = max(max(abs(r["ego_held_knn15_acc"] - r["recorded_acc"]), abs(r["time_knn15_r2"] - r["recorded_r2"])) for r in res)
    json.dump(num, open(OUT / "fig_supp_umap_ownheld_time_200k_numbers.json", "w"), indent=1, default=float)
    # ---- figure
    fig = plt.figure(figsize=(13.4, 8.8)); gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, 0.8], wspace=0.10, hspace=0.20)
    cols = [("WM", "ego", r"WM$_{BC}$", TEAL), ("HAWM", "ego", r"HAWM$_{BC}$  $z^{team}$", ORANGE),
            ("WM", "t", r"WM$_{BC}$", TEAL), ("HAWM", "t", r"HAWM$_{BC}$  $z^{team}$", ORANGE)]
    k = 0
    for i, L in enumerate(LAYS):
        eg, t = lab[L]; order = np.random.default_rng(0).permutation(len(eg))
        for j, (m, what, nm, c) in enumerate(cols):
            ax = fig.add_subplot(gs[i, j]); ax.set_facecolor(PANEL); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            U = emb[f"{L}|{m}"][order]
            if what == "ego":
                ax.scatter(U[:, 0], U[:, 1], s=1.2, c=np.array(HC)[eg[order]], lw=0, alpha=0.75, rasterized=True)
            else:
                ax.scatter(U[:, 0], U[:, 1], s=1.2, c=t[order], cmap=TCM, vmin=0, vmax=400, lw=0, alpha=0.8, rasterized=True)
            ax.text(0.03, 0.97, nm, transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=c, fontweight="bold")
            if i == 0 and j in (0, 2):
                ax.set_title("coloured by the agent's own held object" if j == 0 else "coloured by time in the episode", fontsize=10, loc="left")
            if j == 0: ax.set_ylabel(LN[i], fontsize=11)
            ax.set_title("abcdefghijklmno"[k], loc="right", fontsize=10, fontweight="bold"); k += 1
        ax = fig.add_subplot(gs[i, 4]); ax.set_facecolor(PANEL)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        w = np.array([r["ego_held_knn15_acc"] for r in res if r["layout"] == L and r["model"] == "WM"])
        h = np.array([r["ego_held_knn15_acc"] for r in res if r["layout"] == L and r["model"] == "HAWM"])
        for x0, x1 in zip(w, h): ax.plot([0, 1], [x0, x1], color="#9A98AA", lw=0.8)
        for x, v, c in ((0, w, TEAL), (1, h, ORANGE)):
            ax.scatter(np.full(5, x), v, s=12, color=c, alpha=0.5, lw=0, zorder=3)
            ax.errorbar(x, v.mean(), v.std(ddof=1) / np.sqrt(5), fmt="o", ms=7, color=c, mec="white", mew=0.9, elinewidth=1.6, zorder=5)
        if np.all(h < w) or np.all(h > w): ax.text(0.5, 0.68, "5/5", ha="center", fontsize=8, fontweight="bold")
        base = num["layout_means"][L]["majority"]
        ax.axhline(base, color=INK, lw=0.8, ls=(0, (3, 3))); ax.text(1.32, base, "majority\nclass", fontsize=6.5, color="#6A6A7E", va="center")
        ax.set_xlim(-0.4, 1.4); ax.set_ylim(0.25, 0.7); ax.set_xticks([0, 1]); ax.set_xticklabels([r"WM$_{BC}$", r"HAWM$_{BC}$"])
        ax.grid(axis="y", color="white", lw=1); ax.set_axisbelow(True)
        if i == 0: ax.set_title("Agent's own held object read\nfrom the latent (15-NN accuracy)", fontsize=9, loc="left")
        ax.set_title("abcdefghijklmno"[k], loc="right", fontsize=10, fontweight="bold"); k += 1
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, ms=6, color=HC[v], label=f"agent {HN[v]}") for v in range(4)],
               loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.27, 0.035))
    cax = fig.add_axes([0.50, 0.055, 0.17, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=TCM, norm=plt.Normalize(0, 400)), cax=cax, orientation="horizontal")
    cb.set_label("time step in the episode", fontsize=9); cb.outline.set_visible(False)
    for e in ("pdf", "png"): fig.savefig(OUT / f"fig_supp_umap_ownheld_time_200k.{e}", dpi=200, bbox_inches="tight")
    print("max |recomputed - recorded| =", num["max_abs_diff_vs_recorded"])


if __name__ == "__main__":
    main()
