"""Figure: training curves with BC_train (main-text Fig. res_curves), one panel per layout.

Mean episode reward +/- SE over five training seeds, for env steps <= 520k, at the steps where every seed of a model has
a value. WM and HAWM: monitoring evaluation during training (20 episodes per point, about every 5k steps).
PPO-BC: per-iteration re-runs of the same recipe up to 156k (segment "rerun_early"), the original runs' monitoring
evaluations after 156k and before 504k ("original_run"), and the 504k checkpoint evaluation with BC_train
(both seats, 80 episodes; "checkpoint_eval") as the last point.

Input:  results/training_curves/eval_curves.csv
Output: analysis/output/fig_training_curves_<layout>.pdf / .png, analysis/output/training_curves_summary.csv
Run from anywhere:  python analysis/figures/fig_training_curves.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "statistics"))
import stats_helpers as H  # noqa: E402

COL = {"WM": "#2C6676", "HAWM": "#F69545", "PPO-BC": "#777777"}


def main():
    df = pd.read_csv(H.path("results", "training_curves", "eval_curves.csv"))
    summ = []
    for lay in H.LAYOUTS:
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        for model in ("WM", "HAWM", "PPO-BC"):
            g = df[(df.layout == lay) & (df.model == model) & (df.env_steps <= 5.2e5)]
            piv = g.pivot_table(index="env_steps", columns="seed", values="mean_return").dropna()
            mu = piv.mean(1)
            se = piv.std(1, ddof=1) / np.sqrt(piv.shape[1])
            ax.fill_between(piv.index, mu - se, mu + se, color=COL[model], alpha=0.25, lw=0)
            ax.plot(piv.index, mu, color=COL[model], lw=1.4, marker="o" if model == "PPO-BC" else None, ms=3,
                    label=f"{model} (n={piv.shape[1]})")
            summ += [dict(model=model, layout=lay, env_steps=int(s), n_seeds=piv.shape[1], mean=mu[s], se=se[s]) for s in piv.index]
        ax.set_title(H.LAYOUT_NAMES[lay], fontsize=11)
        ax.set_xlim(0, 5.2e5)
        ax.set_ylim(0, 220)
        ax.set_xlabel("Environment timesteps")
        ax.set_ylabel("Mean episode reward (BC_train)")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
        ax.legend(fontsize=8, loc="upper left")
        plt.tight_layout()
        for ext in ("pdf", "png"):
            plt.savefig(H.out(f"fig_training_curves_{lay}.{ext}"), dpi=220)
        plt.close()
    pd.DataFrame(summ).to_csv(H.out("training_curves_summary.csv"), index=False, float_format="%.6g")
    print("wrote", H.out("fig_training_curves_<layout>.pdf"), "and training_curves_summary.csv")


if __name__ == "__main__":
    main()
