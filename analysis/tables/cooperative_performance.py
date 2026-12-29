"""Cooperative performance at 500k environment steps (main text, Learning and Cooperative Performance; Fig. 4 data).

Input:  results/cooperative_performance/episode_returns_500k.csv
Output: analysis/output/cooperative_performance_means.csv   per model / layout / partner / seat: mean, SD, SE over seeds
        analysis/output/paired_differences_500k.csv        HAWM - WM paired seed-level differences (mean, SD)
        analysis/output/relative_loss_500k.csv             loss from BC_train to H_proxy (both seats)
        analysis/output/cooperative_performance.txt        the numbers quoted in the text

Run from anywhere:  python analysis/tables/cooperative_performance.py
BC_train+H_proxy is a single evaluation (no learning agent, evaluation seed 2026), so its SD/SE are over episodes.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "statistics"))
import stats_helpers as H  # noqa: E402

MODELS = ["WM", "HAWM", "PPO-BC", "BC_train+H_proxy"]


def main():
    df = pd.read_csv(H.path("results", "cooperative_performance", "episode_returns_500k.csv"))
    sc = H.seed_scores(df)
    lines = []

    # per model / layout / partner / seat
    rows = []
    for model in MODELS:
        for lay in H.LAYOUTS:
            for part in ("BC_train", "H_proxy"):
                g = sc[(sc.model == model) & (sc.layout == lay) & (sc.partner == part)]
                if not len(g):
                    continue
                steps = sorted(df[(df.model == model) & (df.layout == lay)].checkpoint_env_steps.dropna().unique())
                for seat in ("P0", "P1", "both"):
                    if model == "BC_train+H_proxy":
                        e = df[(df.model == model) & (df.layout == lay) & (df.partner == part)]
                        e = e if seat == "both" else e[e.seat == seat]
                        s = H.summarize(e.sparse_return)
                        unit = "episodes"
                    else:
                        s = H.summarize(g[seat])
                        unit = "seeds"
                    rows.append(dict(model=model, layout=lay, partner=part, seat=seat,
                                     checkpoint_env_steps=int(steps[0]) if len(steps) else "",
                                     n=s["n"], unit=unit, mean=s["mean"], sd=s["sd"], se=s["se"]))
    means = pd.DataFrame(rows)
    means.to_csv(H.out("cooperative_performance_means.csv"), index=False, float_format="%.6g")

    # paired HAWM - WM differences, both seats
    rows = []
    for lay in H.LAYOUTS:
        for part in ("BC_train", "H_proxy"):
            a = sc[(sc.model == "HAWM") & (sc.layout == lay) & (sc.partner == part)].set_index("seed")
            b = sc[(sc.model == "WM") & (sc.layout == lay) & (sc.partner == part)].set_index("seed")
            d = a.loc[H.SEEDS, "both"] - b.loc[H.SEEDS, "both"]
            s = H.summarize(d)
            rows.append(dict(layout=lay, partner=part, contrast="HAWM - WM", n=s["n"], mean_diff=s["mean"], sd_diff=s["sd"],
                             n_pos=int((d > 0).sum()), p_signflip=H.signflip_p(d.values),
                             **{f"d_s{k}": d[k] for k in H.SEEDS}))
    paired = pd.DataFrame(rows)
    paired.to_csv(H.out("paired_differences_500k.csv"), index=False, float_format="%.6g")

    # relative loss BC_train -> H_proxy (both seats)
    rows = []
    for model in ("WM", "HAWM", "PPO-BC"):
        for lay in H.LAYOUTS:
            m = means[(means.model == model) & (means.layout == lay) & (means.seat == "both")].set_index("partner")["mean"]
            rows.append(dict(model=model, layout=lay, bc_train=m["BC_train"], h_proxy=m["H_proxy"],
                             abs_loss=m["BC_train"] - m["H_proxy"], rel_loss=(m["BC_train"] - m["H_proxy"]) / m["BC_train"]))
    loss = pd.DataFrame(rows)
    loss.to_csv(H.out("relative_loss_500k.csv"), index=False, float_format="%.6g")

    lines.append("HAWM - WM paired seed-level differences, 500k, both seats (mean, SD over 5 seeds)")
    for r in paired.itertuples():
        lines.append(f"  {H.LAYOUT_NAMES[r.layout]:18s} {r.partner:8s} {r.mean_diff:+8.3f}  SD {r.sd_diff:7.3f}"
                     f"   (1 dp half-up: {H.signed(r.mean_diff)}, SD {H.r1(r.sd_diff)}; {r.n_pos}/5 positive)")
    lines.append("H_proxy, both seats, mean over seeds (BC_train+H_proxy: mean over its 80 episodes)")
    for lay in H.LAYOUTS:
        v = {m: means[(means.model == m) & (means.layout == lay) & (means.partner == "H_proxy") & (means.seat == "both")]["mean"].iloc[0]
             for m in MODELS}
        lines.append(f"  {H.LAYOUT_NAMES[lay]:18s} " + "  ".join(f"{m} {v[m]:.3f}" for m in MODELS))
    steps = sorted(df[df.model == "PPO-BC"].checkpoint_env_steps.unique())
    lines.append(f"  PPO-BC checkpoint env steps: {[int(s) for s in steps]}")
    lines.append("H_proxy per seat (mean over seeds): see cooperative_performance_means.csv")
    lines.append("Loss from BC_train to H_proxy (both seats)")
    for r in loss.itertuples():
        lines.append(f"  {r.model:7s} {H.LAYOUT_NAMES[r.layout]:18s} {r.bc_train:7.2f} -> {r.h_proxy:7.2f}  "
                     f"loss {r.abs_loss:6.2f} ({100 * r.rel_loss:5.1f}%)")
    txt = "\n".join(lines)
    open(H.out("cooperative_performance.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
