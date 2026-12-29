"""Figure: mean team reward per 400-step episode at ~500k environment steps (main-text Fig. res_reward).

Per layout: each agent with its training partner BC_train (dotted outline, both seats pooled), then with the held-out
human proxy H_proxy in seat P0 (solid) and seat P1 (hatched, switched player positions). WM, HAWM: 500k; PPO-BC: its
504k checkpoint. Bars: mean +/- SE over five training seeds. BC_train+H_proxy: the frozen BC_train policy paired with
H_proxy (single evaluation; error bar = SE over its 40 episodes per seat).

Input:  results/cooperative_performance/episode_returns_500k.csv
Output: analysis/output/fig_cooperative_performance.pdf / .png
Run from anywhere:  python analysis/figures/fig_cooperative_performance.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "statistics"))
import stats_helpers as H  # noqa: E402

COL = {"WM": "#2C6676", "HAWM": "#F69545", "PPO-BC": "#8C8C8C", "BC_train+H_proxy": "#C9C9C9"}


def main():
    df = pd.read_csv(H.path("results", "cooperative_performance", "episode_returns_500k.csv"))
    sc = H.seed_scores(df)

    def seeds(model, lay, part, seat):
        x = sc[(sc.model == model) & (sc.layout == lay) & (sc.partner == part)][seat]
        s = H.summarize(x)
        return s["mean"], s["se"]

    fig, ax = plt.subplots(figsize=(13, 4.6))
    W = 0.085
    xt = []
    for gi, lay in enumerate(H.LAYOUTS):
        c0 = gi * 1.25
        xt.append(c0 + 5 * W)
        bars = []
        for m in ("WM", "HAWM", "PPO-BC"):
            bars.append((m, *seeds(m, lay, "BC_train", "both"), "white", COL[m], None, True))
        for seat, hat in (("P0", None), ("P1", "//")):
            for m in ("WM", "HAWM", "PPO-BC"):
                bars.append((m, *seeds(m, lay, "H_proxy", seat), COL[m], COL[m], hat, False))
            e = df[(df.model == "BC_train+H_proxy") & (df.layout == lay) & (df.seat == seat)].sparse_return
            s = H.summarize(e)
            bars.append(("BC_train+H_proxy", s["mean"], s["se"], COL["BC_train+H_proxy"], COL["BC_train+H_proxy"], hat, False))
        for k, (lab, mu, se, fc, ec, hat, dot) in enumerate(bars):
            x = c0 + k * W
            ax.bar(x, mu, W * 0.92, color=fc, edgecolor=("white" if hat else ec), hatch=hat, lw=(0 if hat else 0.9),
                   ls=":" if dot else "-")
            ax.errorbar(x, mu, yerr=se, color="black", lw=0.8, capsize=0)
    ax.set_xticks(xt)
    ax.set_xticklabels([H.LAYOUT_NAMES[l] for l in H.LAYOUTS], fontsize=12)
    ax.set_ylabel("Average reward per episode")
    ax.set_ylim(0, 250)
    ax.set_xlim(-0.15, 2 * 1.25 + 11 * W + 0.75)
    hand = [Patch(fc="white", ec=COL["WM"], ls=":", label="WM + BC_train"),
            Patch(fc="white", ec=COL["HAWM"], ls=":", label="HAWM + BC_train"),
            Patch(fc="white", ec=COL["PPO-BC"], ls=":", label="PPO-BC + BC_train"),
            Patch(fc=COL["WM"], label="WM + H_proxy"), Patch(fc=COL["HAWM"], label="HAWM + H_proxy"),
            Patch(fc=COL["PPO-BC"], label="PPO-BC + H_proxy (504k checkpoint)"),
            Patch(fc=COL["BC_train+H_proxy"], label="BC_train + H_proxy"),
            Patch(fc="#8C8C8C", ec="white", hatch="//", label="Switched player positions")]
    ax.legend(handles=hand, loc="upper right", fontsize=9, framealpha=0.95)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(H.out(f"fig_cooperative_performance.{ext}"), dpi=220)
    print("wrote", H.out("fig_cooperative_performance.pdf"))


if __name__ == "__main__":
    main()
