"""Supplementary figure: per-episode projections at 200k coloured by the designed partner profile, with the leave-one-out
5-nearest-neighbour accuracy for the profile, chance and the partner's-recent-actions control (fig:supp_umap_profile).

Data: results/teammate_representation/probe_games_200k/. Each point is one probe game (192 per layout); its feature is the
one-hot teammate slice averaged over t = 351..400 (HAWM: z_team; WM: size-matched 8-variable slice).
  - the 5-NN accuracies (cosine, leave-one-out) and the control (partner's action histogram over t = 350..399) are
    recomputed here from the released latents and partner actions;
  - the 2-D embeddings are the released UMAP outputs (first training seed); --recompute-umap refits them.
Outputs: analysis/output/fig_supp_umap_partner_profile_200k.{pdf,png} and _numbers.json
Usage: python analysis/figures/fig_supp_umap_partner_profile_200k.py [--recompute-umap]
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "teammate_representation" / "probe_games_200k"
OUT = ROOT / "analysis" / "output"
LAYS = ["cramped_room", "coordination_ring", "counter_circuit_o_1order"]
LN = ["Cramped Room", "Coordination Ring", "Counter Circuit"]
SEEDS = [9456, 1887, 5578, 5987, 516]
TEAL, ORANGE, INK, PANEL = "#2C6676", "#F69545", "#2B2B33", "#F3F1FA"
PC = ["#3E7CB1", "#C0392B", "#4E9A6B"]; PN = ["normal partner", "partner never cooks", "partner never serves"]


def knn(X, y):
    return float(cross_val_score(KNeighborsClassifier(5, metric="cosine"), X, y, cv=LeaveOneOut()).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--recompute-umap", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    emb = dict(np.load(DATA / "umap_profile_200k.npz"))
    rec = {(r["layout"], r["model"], int(r["seed"])): r for r in csv.DictReader(open(DATA / "recorded_scores_partner_profile_200k.csv"))}
    res, lab, ctrl = [], {}, {}
    for L in LAYS:
        lb = np.load(DATA / f"labels_{L}.npz"); lt = np.load(DATA / f"latents_{L}.npz")
        y = lb["profile"].astype(int); lab[L] = (y, lb["seat"].astype(int))
        pa = lb["partner_action_t350_399"].astype(int)
        ctrl[L] = knn(np.stack([np.bincount(r, minlength=6) for r in pa]).astype(float) / 50.0, y)
        for m in ("WM", "HAWM"):
            for s in SEEDS:
                z = lt[f"{m}|s{s}|last_steps"]
                X = np.eye(16, dtype=np.float32)[z.astype(int)].mean(1).reshape(len(y), -1)
                acc = knn(X, y); r = rec[(L, m, s)]
                res.append({"layout": L, "model": m, "seed": s, "profile_loo_knn5_acc": acc, "recorded_acc": float(r["profile_loo_knn5_acc"])})
                print(L, m, s, round(acc, 4), flush=True)
                if a.recompute_umap and s == SEEDS[0]:
                    import umap
                    emb[f"{L}|{m}"] = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0).fit_transform(X).astype(np.float32)
        assert abs(ctrl[L] - float(rec[(L, "WM", SEEDS[0])]["partner_actions_control_acc"])) < 1e-12
    num = {"per_seed": res, "control_partner_actions": ctrl, "chance": 1 / 3, "layout_means": {},
           "umap": "recomputed" if a.recompute_umap else "released embeddings",
           "max_abs_diff_vs_recorded": max(abs(r["profile_loo_knn5_acc"] - r["recorded_acc"]) for r in res)}
    for L in LAYS:
        g = lambda m: np.array([r["profile_loo_knn5_acc"] for r in res if r["layout"] == L and r["model"] == m])
        num["layout_means"][L] = {"HAWM": g("HAWM").mean(), "WM": g("WM").mean(), "HAWM_higher_in_seeds": int((g("HAWM") > g("WM")).sum())}
    json.dump(num, open(OUT / "fig_supp_umap_partner_profile_200k_numbers.json", "w"), indent=1, default=float)
    fig = plt.figure(figsize=(9.6, 9.0)); gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.8], wspace=0.12, hspace=0.20); k = 0
    for i, L in enumerate(LAYS):
        y, seat = lab[L]
        for j, (m, nm, c) in enumerate((("WM", r"WM$_{BC}$", TEAL), ("HAWM", r"HAWM$_{BC}$  $z^{team}$", ORANGE))):
            ax = fig.add_subplot(gs[i, j]); ax.set_facecolor(PANEL); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            U = emb[f"{L}|{m}"]
            for p in range(3):
                for st, mk in ((0, "o"), (1, "^")):
                    sel = (y == p) & (seat == st); ax.scatter(U[sel, 0], U[sel, 1], s=16, c=PC[p], marker=mk, alpha=0.8, lw=0)
            ax.text(0.03, 0.97, nm, transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=c, fontweight="bold",
                    bbox=dict(fc=PANEL, ec="none", alpha=0.85, pad=1.5), zorder=10)
            if j == 0: ax.set_ylabel(LN[i], fontsize=11)
            ax.set_title("abcdefghi"[k], loc="right", fontsize=10, fontweight="bold"); k += 1
        ax = fig.add_subplot(gs[i, 2]); ax.set_facecolor(PANEL)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        w = np.array([r["profile_loo_knn5_acc"] for r in res if r["layout"] == L and r["model"] == "WM"])
        h = np.array([r["profile_loo_knn5_acc"] for r in res if r["layout"] == L and r["model"] == "HAWM"])
        for x0, x1 in zip(w, h): ax.plot([0, 1], [x0, x1], color="#9A98AA", lw=0.8)
        for x, v, c in ((0, w, TEAL), (1, h, ORANGE)):
            ax.scatter(np.full(5, x), v, s=12, color=c, alpha=0.5, lw=0, zorder=3)
            ax.errorbar(x, v.mean(), v.std(ddof=1) / np.sqrt(5), fmt="o", ms=7, color=c, mec="white", mew=0.9, elinewidth=1.6, zorder=5)
        if np.all(h > w) or np.all(h < w): ax.text(0.5, 0.82, "5/5", ha="center", fontsize=8, fontweight="bold")
        ax.axhline(1 / 3, color=INK, lw=0.8, ls=(0, (3, 3))); ax.text(1.32, 1 / 3, "chance", fontsize=6.5, color="#6A6A7E", va="center")
        ax.axhline(ctrl[L], color="#8A6D3B", lw=1.0, ls=(0, (1, 1.5))); ax.text(1.32, ctrl[L], "partner's\nrecent actions", fontsize=6.5, color="#8A6D3B", va="center")
        ax.set_xlim(-0.4, 1.4); ax.set_ylim(0.25, 0.85); ax.set_xticks([0, 1]); ax.set_xticklabels([r"WM$_{BC}$", r"HAWM$_{BC}$"])
        ax.grid(axis="y", color="white", lw=1); ax.set_axisbelow(True)
        if i == 0: ax.set_title("Partner type read from the\nlatent (5-NN accuracy)", fontsize=9, loc="left")
        ax.set_title("abcdefghi"[k], loc="right", fontsize=10, fontweight="bold"); k += 1
    fig.legend(handles=[Line2D([], [], marker="o", lw=0, ms=6, color=PC[p], label=PN[p]) for p in range(3)] +
               [Line2D([], [], marker="o", lw=0, ms=6, color="#77758A", label="seat 0"), Line2D([], [], marker="^", lw=0, ms=6, color="#77758A", label="seat 1")],
               loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.47, 0.04))
    for e in ("pdf", "png"): fig.savefig(OUT / f"fig_supp_umap_partner_profile_200k.{e}", dpi=200, bbox_inches="tight")
    print("max |recomputed - recorded| =", num["max_abs_diff_vs_recorded"])


if __name__ == "__main__":
    main()
