"""Supplementary figure: teammate-action prediction by HAWM at 500k in its recorded evaluation games with H_proxy
(fig:supp_hp_pred), and the numbers quoted in the accompanying supplementary text.

Data: results/teammate_representation/hproxy_games_500k/
  - prediction_metrics_500k.csv: per run, predictor accuracy and NLL, marginal NLL and the probe gains, as extracted
    from the diagnostic records (computing them again needs the trained checkpoints);
  - hproxy_500k_umap_and_labels.npz: the partner's actual actions in the 80 games of each run, from which the
    majority-class rate and the marginal NLL are recomputed here and checked against the CSV.
Outputs: analysis/output/fig_supp_hproxy_prediction_500k.{pdf,png} and _numbers.json
Usage: python analysis/figures/fig_supp_hproxy_prediction_500k.py
"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "teammate_representation" / "hproxy_games_500k"
OUT = ROOT / "analysis" / "output"
INK, GREY, TEAL = "#2B2B33", "#9A98AA", "#1F6F7A"
LAYOUTS = [("cramped_room", "CR"), ("coordination_ring", "CoR"), ("counter_circuit_o_1order", "CC")]
PANELS = [("head_acc", "majority_acc", "Accuracy", r"$p_\psi$", "majority class", "(a) Next-action accuracy"),
          ("head_nll", "marginal_nll", "NLL (nats)", r"$p_\psi$", "marginal", "(b) Next-action NLL"),
          ("probe_gain_zteam_nats", "probe_gain_ctrl_env8_nats", "NLL reduction (nats)", r"$+z^{team}$",
           r"$+z^{env}$ slice (8 var.)", "(c) Probe gain, obs. + history")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = [{k: (v if k in ("layout", "probe_split_train_val_test") else float(v)) for k, v in r.items()} for r in csv.DictReader(open(DATA / "prediction_metrics_500k.csv"))]
    D = np.load(DATA / "hproxy_500k_umap_and_labels.npz")
    for r in R:   # recompute the two baselines from the partner's actual actions
        p = D[f"{r['layout']}|s{int(r['seed'])}|par_act"].astype(int); marg = np.bincount(p.ravel(), minlength=6) / p.size
        assert p.shape == (80, 400) and abs(marg.max() - r["majority_acc"]) < 1e-12
        assert abs(-np.log(marg[p] + 1e-9).mean() - r["marginal_nll"]) < 1e-6
    num = {}
    for L, _ in LAYOUTS:
        f = lambda c: np.array([r[c] for r in R if r["layout"] == L])
        num[L] = {"games_per_run": sorted(set(f("games").astype(int).tolist())), "probe_split": sorted({r["probe_split_train_val_test"] for r in R if r["layout"] == L}),
                  "acc_min": f("head_acc").min(), "acc_max": f("head_acc").max(), "majority_mean": f("majority_acc").mean(),
                  "acc_above_majority_runs": int((f("head_acc") > f("majority_acc")).sum()),
                  "head_nll_mean": f("head_nll").mean(), "marginal_nll_mean": f("marginal_nll").mean(),
                  "nll_below_marginal_runs": int((f("head_nll") < f("marginal_nll")).sum()),
                  "gain_zteam_mean": f("probe_gain_zteam_nats").mean(), "gain_zteam_min": f("probe_gain_zteam_nats").min(), "gain_zteam_max": f("probe_gain_zteam_nats").max(),
                  "gain_env_mean": f("probe_gain_ctrl_env8_nats").mean(), "gain_env_min": f("probe_gain_ctrl_env8_nats").min(), "gain_env_max": f("probe_gain_ctrl_env8_nats").max()}
    json.dump(num, open(OUT / "fig_supp_hproxy_prediction_500k_numbers.json", "w"), indent=1, default=float)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.84, bottom=0.25, wspace=0.42)
    for ax, (kp, kb, yl, lp, lb, title) in zip(axs, PANELS):
        for i, (L, short) in enumerate(LAYOUTS):
            rows = [r for r in R if r["layout"] == L]
            a, b = np.array([r[kp] for r in rows]), np.array([r[kb] for r in rows]); x0, x1 = 3 * i, 3 * i + 1
            for u, v in zip(b, a): ax.plot([x0, x1], [u, v], color=GREY, lw=0.7, zorder=1)
            ax.scatter(np.full(len(b), x0), b, s=14, color=GREY, zorder=2, label=lb if i == 0 else None)
            ax.scatter(np.full(len(a), x1), a, s=14, color=TEAL, zorder=3, label=lp if i == 0 else None)
        ax.set_xticks([0.5, 3.5, 6.5]); ax.set_xticklabels([s for _, s in LAYOUTS]); ax.set_xlim(-0.8, 7.8); ax.set_ylabel(yl)
        if kp.startswith("probe"): ax.axhline(0, color=INK, lw=0.6)
        ax.set_title(title, fontsize=9.2, loc="left")
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=8, handletextpad=0.2, columnspacing=0.9)
    fig.savefig(OUT / "fig_supp_hproxy_prediction_500k.pdf"); fig.savefig(OUT / "fig_supp_hproxy_prediction_500k.png", dpi=200)
    for L, v in num.items():
        print(f"{L:26s} acc {v['acc_min']:.3f}-{v['acc_max']:.3f} maj {v['majority_mean']:.3f} | nll {v['head_nll_mean']:.3f} vs {v['marginal_nll_mean']:.3f}"
              f" | gain z_team {v['gain_zteam_mean']:.3f} env {v['gain_env_min']:.3f}..{v['gain_env_max']:.3f}")


if __name__ == "__main__":
    main()
