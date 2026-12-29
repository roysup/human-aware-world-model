"""Architectural variants at the 200k checkpoint (main Table tab:arch200k_main; Supplementary Tables tab:arch200k_all and
tab:contrasts200k).

Input:  results/architectural_variants/episode_returns_200k.csv
Output: analysis/output/arch200k_per_seed.csv        per model / layout / seed: H_proxy and BC_train team reward
        analysis/output/tab_arch200k_main.csv/.tex    H_proxy, both seats, mean +/- SD over seeds (four models)
        analysis/output/tab_arch200k_all.csv/.tex     same, including HAWM-Coupled-Separated (supplementary variant)
        analysis/output/tab_contrasts200k.csv/.tex    paired contrasts with decision rules and Holm adjustment
        analysis/output/contrasts200k_sensitivity.csv the Cramped Room contrasts involving the separated-encoder
                                                      variants with seed 516 excluded (runs inspected during development)

Contrasts (team reward with H_proxy, both seats; paired over the five seeds):
  first family (Holm over 6 tests):  HAWM-Coupled - HAWM; HAWM-Decoupled - HAWM-Coupled; x 3 layouts
  second family (Holm over 9 tests): HAWM-Coupled-Separated - HAWM-Coupled; HAWM-Separated - HAWM-Decoupled;
                                     HAWM-Separated - HAWM-Coupled-Separated; x 3 layouts
  p-values: exact sign-flip test on the mean paired difference; CI: t-based.
  observed = all five differences share the sign and the 95% CI excludes 0; equivalent = 90% CI within +/-20.
  The .tex rows format differences and CIs as the published table (round to 2 dp, then 1 dp; see stats_helpers.r1_contrast);
  the mean +/- SD tables round half up. The CSVs keep full precision.

Run from anywhere:  python analysis/tables/architectural_variants.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "statistics"))
import stats_helpers as H  # noqa: E402

MAIN = ["HAWM", "HAWM-Coupled", "HAWM-Decoupled", "HAWM-Separated"]
ALL = MAIN + ["HAWM-Coupled-Separated"]
FAMILIES = [("first", [("HAWM-Coupled", "HAWM"), ("HAWM-Decoupled", "HAWM-Coupled")]),
            ("second", [("HAWM-Coupled-Separated", "HAWM-Coupled"), ("HAWM-Separated", "HAWM-Decoupled"),
                        ("HAWM-Separated", "HAWM-Coupled-Separated")])]
SHORT = {"HAWM": "HAWM", "HAWM-Coupled": "Coupled", "HAWM-Decoupled": "Decoupled", "HAWM-Separated": "Separated",
         "HAWM-Coupled-Separated": "Coupled-Separated"}


def table(sc, models, name, bold):
    rows, tex = [], []
    best = {lay: max(models, key=lambda m: sc[(sc.model == m) & (sc.layout == lay)]["both"].mean()) for lay in H.LAYOUTS}
    for m in models:
        r, cells = {"model": m}, []
        for lay in H.LAYOUTS:
            s = H.summarize(sc[(sc.model == m) & (sc.layout == lay)].set_index("seed").loc[H.SEEDS, "both"])
            r[f"{lay}_mean"], r[f"{lay}_sd"], r[f"{lay}_n"] = s["mean"], s["sd"], s["n"]
            mu = H.r1(s["mean"])
            cells.append((f"\\textbf{{{mu}}}" if bold and best[lay] == m else mu) + f" $\\pm$ {H.r1(s['sd'])}")
        rows.append(r)
        tex.append(f"{m} & " + " & ".join(cells) + " \\\\")
    pd.DataFrame(rows).to_csv(H.out(f"{name}.csv"), index=False, float_format="%.6g")
    hdr = ("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nModel & Cramped Room & Coordination Ring & Counter Circuit \\\\\n\\midrule\n")
    open(H.out(f"{name}.tex"), "w").write(hdr + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n")
    return pd.DataFrame(rows)


def diffs(sc, a, b, lay, seeds):
    x = sc[(sc.model == a) & (sc.layout == lay)].set_index("seed")["both"]
    y = sc[(sc.model == b) & (sc.layout == lay)].set_index("seed")["both"]
    return np.array([x[s] - y[s] for s in seeds], float)


def main():
    df = pd.read_csv(H.path("results", "architectural_variants", "episode_returns_200k.csv"))
    sc = H.seed_scores(df)
    hp = sc[sc.partner == "H_proxy"].copy()
    wide = sc.pivot_table(index=["model", "layout", "seed"], columns="partner", values="both").reset_index()
    insp = df.groupby(["model", "layout", "seed"]).inspected_during_development.max().reset_index()
    wide.merge(insp).rename(columns={"BC_train": "bc_train_both_seats", "H_proxy": "h_proxy_both_seats"}).to_csv(
        H.out("arch200k_per_seed.csv"), index=False, float_format="%.6g")

    t_main = table(hp, MAIN, "tab_arch200k_main", bold=True)
    t_all = table(hp, ALL, "tab_arch200k_all", bold=False)

    rows = []
    for fam, pairs in FAMILIES:
        block = []
        for a, b in pairs:
            for lay in H.LAYOUTS:
                r = H.decision_rules(diffs(hp, a, b, lay, H.SEEDS))
                block.append(dict(family=fam, contrast=f"{a} - {b}", short=f"{SHORT[a]} - {SHORT[b]}", layout=lay, **r))
        for r, h in zip(block, H.holm([r["p_signflip"] for r in block])):
            r["p_holm"] = h
        rows += block
    con = pd.DataFrame(rows)
    con.to_csv(H.out("tab_contrasts200k.csv"), index=False, float_format="%.6g")
    tex = []
    for r in con.itertuples():
        same = f"{max(r.n_pos, r.n - r.n_pos)}/{r.n}" if r.all_same_sign else "no"
        p = f"{r.p_holm:.3g}" if r.p_holm < 1 else "1"
        dm = H.r1_contrast(r.mean)
        tex.append(f"{r.short.replace(' - ', ' $-$ ')} & {H.LAYOUT_NAMES[r.layout]} & {dm if dm.startswith('-') else '+' + dm} & "
                   f"[{H.r1_contrast(r.ci95_lo)}, {H.r1_contrast(r.ci95_hi)}] & {same} & {p} & {r.verdict} \\\\")
    open(H.out("tab_contrasts200k.tex"), "w").write("\n".join(tex) + "\n")

    sens = []
    seeds = [s for s in H.SEEDS if s != 516]
    for a, b in (("HAWM-Coupled-Separated", "HAWM-Coupled"), ("HAWM-Separated", "HAWM-Coupled-Separated"),
                 ("HAWM-Separated", "HAWM-Decoupled")):
        r = H.decision_rules(diffs(hp, a, b, "cramped_room", seeds))
        sens.append(dict(contrast=f"{a} - {b}", layout="cramped_room", seeds_excluded="516", **r))
    pd.DataFrame(sens).to_csv(H.out("contrasts200k_sensitivity.csv"), index=False, float_format="%.6g")

    print("tab:arch200k_all (H_proxy, both seats, mean +/- SD over 5 seeds; half-up 1 dp)")
    for r in t_all.to_dict("records"):
        print(f"  {r['model']:24s} " + "  ".join(f"{r[f'{l}_mean']:8.3f} +/- {r[f'{l}_sd']:6.3f}" for l in H.LAYOUTS))
    print("tab:contrasts200k")
    for r in con.itertuples():
        print(f"  {r.family:6s} {r.short:32s} {H.LAYOUT_NAMES[r.layout]:18s} {r.mean:+8.3f} [{r.ci95_lo:8.3f}, {r.ci95_hi:8.3f}] "
              f"same={r.all_same_sign!s:5s} n_pos={r.n_pos} p={r.p_signflip:.4f} holm={r.p_holm:.4f} {r.verdict}")
    print("sensitivity (Cramped Room, seed 516 excluded)")
    for r in sens:
        print(f"  {r['contrast']:46s} {r['mean']:+8.3f} [{r['ci95_lo']:8.3f}, {r['ci95_hi']:8.3f}] {r['verdict']}")


if __name__ == "__main__":
    main()
