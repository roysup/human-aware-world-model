"""Supplementary figure: role flexibility and generalization at 500k (fig:supp_roles).

Team reward with partners restricted to one subtask (mean of the no-cook and no-serve profiles of BC_train, with
obstruction control), with eight held-out PPO partners from different training stages, with held-out scripted partners
(mean of cook-only and serve-only) and with a passive partner. Bars: mean +/- standard error over five training seeds;
dots: individual seeds; each seed is the mean over 100 episodes (50 per seat) per condition or partner.

Data: results/role_flexibility/role_flexibility_500k_per_condition.csv (per seed, condition and partner).
Outputs: analysis/output/fig_supp_role_flexibility_500k.{pdf,png} and _numbers.json
Usage: python analysis/figures/fig_supp_role_flexibility_500k.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "role_flexibility" / "role_flexibility_500k_per_condition.csv"
OUT = ROOT / "analysis" / "output"
LAYS = ["cramped_room", "coordination_ring", "counter_circuit_o_1order"]
LN = {"cramped_room": "Cramped\nRoom", "coordination_ring": "Coordination\nRing", "counter_circuit_o_1order": "Counter\nCircuit"}
SEEDS = [9456, 1887, 5578, 5987, 516]
TEAL, ORANGE = "#2C6676", "#F69545"
PANELS = [("restricted", "Restricted partners"), ("heldout_ppo", "Held-out PPO$_{BC}$ partners"),
          ("heldout_scripted", "Held-out scripted partners"), ("passive", "Passive partner")]


def sem(x):
    x = np.asarray(x, float); return x.std(ddof=1) / np.sqrt(len(x))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(DATA)
    assert (d.n_episodes == 100).all()
    # per seed: mean over the conditions / partners of each group (e.g. no-cook and no-serve; eight PPO partners)
    ps = d.groupby(["layout", "model", "group", "seed"]).agg(value=("team_mean", "mean"), n_cond=("condition", "nunique")).reset_index()
    rng = np.random.default_rng(0)
    num = {"per_seed": ps.to_dict("records"), "summary": {}}
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True); w = 0.34
    for ax, (g, title) in zip(axs, PANELS):
        for j, L in enumerate(LAYS):
            for off, m, col in ((-w / 2, "WM", TEAL), (w / 2, "HAWM", ORANGE)):
                x = ps[(ps.layout == L) & (ps.model == m) & (ps.group == g)].set_index("seed").loc[SEEDS]
                v = x.value.values; assert len(v) == 5
                ax.bar(j + off, v.mean(), w * 0.92, color=col, lw=0)
                ax.errorbar(j + off, v.mean(), yerr=sem(v), color="black", lw=0.8, capsize=0)
                ax.scatter(j + off + rng.uniform(-w * 0.2, w * 0.2, 5), v, s=6, color="white", edgecolor="black", lw=0.4, zorder=4)
                num["summary"][f"{g}|{L}|{m}"] = {"mean": v.mean(), "sem": sem(v), "conditions_per_seed": int(x.n_cond.iloc[0])}
            hw = ps[(ps.layout == L) & (ps.group == g)].pivot(index="seed", columns="model", values="value").loc[SEEDS]
            dd = (hw.HAWM - hw.WM).values
            num["summary"][f"{g}|{L}|HAWM-WM"] = {"mean": dd.mean(), "sd": dd.std(ddof=1), "hawm_higher_seeds": int((dd > 0).sum())}
            if g == "passive" and L == "counter_circuit_o_1order":
                ax.text(j, 8, "0", ha="center", va="bottom", color="#888888", fontsize=8)
        ax.set_xticks(range(3)); ax.set_xticklabels([LN[l] for l in LAYS]); ax.set_ylim(0, 225); ax.set_title(title)
    axs[0].set_ylabel("Average reward per episode")
    fig.legend(handles=[Patch(fc=TEAL, label="WM$_{BC}$"), Patch(fc=ORANGE, label="HAWM$_{BC}$")], loc="lower center", ncol=2, frameon=False)
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    for e in ("pdf", "png"): fig.savefig(OUT / f"fig_supp_role_flexibility_500k.{e}", dpi=200)
    json.dump(num, open(OUT / "fig_supp_role_flexibility_500k_numbers.json", "w"), indent=1, default=float)
    for k, v in num["summary"].items():
        if k.endswith("HAWM-WM"): print(k, {a: round(b, 2) for a, b in v.items()})


if __name__ == "__main__":
    main()
