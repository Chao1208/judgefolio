"""Plot Figure 3 (test set), Figure E.1 (training set), Figure E.2, and Figure
C.5 from `results/tables/ablation_pairs_<split>_<gold>.csv` (an output of
`ablation_tables.py`).

  --figure 3    heat maps of the Sharpe paired differences against the
                original method after one setting is changed: (a) JudgeFolio,
                (b) JudgeFolio-1; * marks an interval that excludes zero.
                Figure 3 of the paper shows 6 of the 10 budgets (0, 5, 10, 50,
                200, full pool; --budgets all draws the 10), and Figure E.1 is
                the same figure with --split train --budgets all.
  --figure E2   sensitivity to the constants at k = 10 and k = 100: medians
                and intervals of the paired differences with a constant set
                lower or higher.
  --figure C5   the baselines with the skill prior of JudgeFolio: (a)
                JudgeFolio minus baseline, (b) each baseline and JudgeFolio
                minus equal weights (the JudgeFolio curve is read from
                paired_<split>_<gold>_entropy.csv, an output of
                paired_differences.py).

The figures are written to results/tables/figure<name>_<split>_<gold>.pdf
(figure3_<split>_<gold>_all.pdf with --figure 3 --budgets all). They are plain
renderings of the data, not the typeset figures of the paper. Requires
matplotlib, which is not in requirements.txt (`pip install matplotlib`).

Examples (run from code/):
  python experiments/plot_ablations.py --figure 3
  python experiments/plot_ablations.py --figure 3 --split train --budgets all
  python experiments/plot_ablations.py --figure C5
"""
import argparse
import csv
import os

import ablation_tables as AT
import common as C
from judgefolio import constants as CONST

KB = AT.KB
JF, JF1, V = AT.JF, AT.JF1, AT.V
FIGURE3_BUDGETS = [0, 5, 10, 50, 200, CONST.FULL_POOL]
# rows of Figure 3: (label, column a, column b); the cell is a minus b
ROWS_A = [("No correlation prior (nu = 0)", V(JF, "no correlation prior")), ("No skill prior (sample mean)", V(JF, "no skill prior")),
          ("Neither prior: JudgeFolio (no prior)", AT.JF0), ("Prior alignment b = 0", V(JF, "b = 0")),
          ("Prior direction from raw accuracy", V(JF, "raw-accuracy direction")), ("Prior direction from all tasks only", V(JF, "all-task direction")),
          ("Prior direction from same-family tasks only", V(JF, "same-family direction")), ("Dispersion not capped", V(JF, "dispersion not capped")),
          ("Equal judge variances", V(JF, "equal variances")), ("Prior covariance only (nu = infinity)", V(JF, "prior covariance only"))]
ROWS_B = [("No prior (gamma = 0)", V(JF1, "gamma = 0")), ("Prior direction from raw accuracy", V(JF1, "raw-accuracy direction")),
          ("Prior direction from all tasks only", V(JF1, "all-task direction")), ("Prior direction from same-family tasks only", V(JF1, "same-family direction")),
          ("Labeled-item score without classes", V(JF1, "score without classes")), ("Tilt strength fixed at 1", V(JF1, "lambda = 1"))]
SATURATED = 2                                  # the first rows of (a) are left out of the color limit
# rows of Figure E.2: (label, method, lower change, higher change)
SENSITIVITY = [("b", JF, "b halved", "b doubled"), ("kappa0", JF, "kappa0 halved", "kappa0 doubled"), ("nu", JF, "nu halved", "nu doubled"),
               ("b", JF1, "b halved", "b doubled"), ("kappa0", JF1, "kappa0 halved", "kappa0 doubled"), ("n0 (10, 40)", JF1, "n0 = 10", "n0 = 40"),
               ("lambda cap (3, 5)", JF1, "lambda cap 3", "lambda cap 5"), ("saturation point (0.4, 0.6)", JF1, "saturation 0.4", "saturation 0.6")]


def read_pairs(path, metric="sharpe"):
    """{(method, minus): {budget: dict(median, ci_low, ci_high, significant)}} from a pairs csv."""
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["metric"] == metric:
                k = CONST.FULL_POOL if r["budget"] == "full" else int(r["budget"])
                out.setdefault((r["method"], r["minus"]), {})[k] = dict(median=float(r["median"]), lo=float(r["ci_low"]), hi=float(r["ci_high"]), sig=int(r["significant"]))
    return out


def heat(ax, P, rows, base, ks, vmax, title):
    import numpy as np
    M = np.array([[P[(c, base)][k]["median"] for k in ks] for _, c in rows])
    im = ax.imshow(M, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    for i, (_, c) in enumerate(rows):
        for j, k in enumerate(ks):
            ax.text(j, i, ("%+.4f" % M[i, j]) + ("*" if P[(c, base)][k]["sig"] else ""), ha="center", va="center", fontsize=6)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab for lab, _ in rows], fontsize=7)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([C.budget_name(k) for k in ks], fontsize=7); ax.set_title(title, fontsize=9)
    return im


def figure3(plt, P, ks):
    vmax = max(abs(P[(c, b)][k]["median"]) for rows, b, skip in ((ROWS_A, JF, SATURATED), (ROWS_B, JF1, 0)) for _, c in rows[skip:] for k in KB)
    fig, axes = plt.subplots(2, 1, figsize=(1.1 * len(ks) + 4, 5.2), gridspec_kw=dict(height_ratios=[len(ROWS_A), len(ROWS_B)]))
    heat(axes[0], P, ROWS_A, JF, ks, vmax, "(a) changed method minus JudgeFolio (Sharpe)")
    im = heat(axes[1], P, ROWS_B, JF1, ks, vmax, "(b) changed method minus JudgeFolio-1 (Sharpe)")
    axes[1].set_xlabel("number of labeled items k"); fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02, extend="both")
    return fig


def figure_e2(plt, P):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, k in zip(axes, (10, 100)):
        for i, (lab, m, lo, hi) in enumerate(SENSITIVITY):
            for dy, c, col in ((-0.17, lo, "#9ecae1"), (0.17, hi, "#08519c")):
                s = P[(V(m, c), m)][k]; y = len(SENSITIVITY) - 1 - i + dy
                ax.barh(y, s["median"], height=0.3, color=col); ax.plot([s["lo"], s["hi"]], [y, y], color="k", linewidth=0.7)
        ax.axvline(0, color="k", linewidth=0.7); ax.set_title("(%s) %d labeled items" % ("ab"[k == 100], k), fontsize=9); ax.set_xlabel("Sharpe paired difference")
    axes[0].set_yticks(range(len(SENSITIVITY))); axes[0].set_yticklabels(["%s: %s" % (m, lab) for lab, m, _, _ in SENSITIVITY][::-1], fontsize=7)
    fig.tight_layout(); return fig


def figure_c5(plt, P, jf_eq):
    x = list(range(len(KB))); fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for c in AT.FIGURE_C5:
        if (JF, c) not in P:                     # the ridge stacking, when its penalty strength was not set (see ablation_tables.py)
            continue
        for ax, key in ((axes[0], (JF, c)), (axes[1], (c, AT.EQ))):
            ax.plot(x, [P[key][k]["median"] for k in KB], marker="o", markersize=3, linewidth=1.2, label=c)
            ax.fill_between(x, [P[key][k]["lo"] for k in KB], [P[key][k]["hi"] for k in KB], alpha=0.12, linewidth=0)
    axes[1].plot(x, [jf_eq[k]["median"] for k in KB], marker="o", markersize=3, linewidth=1.4, color="k", label=JF)
    axes[1].fill_between(x, [jf_eq[k]["lo"] for k in KB], [jf_eq[k]["hi"] for k in KB], color="k", alpha=0.10, linewidth=0)
    for ax, title in zip(axes, ("(a) JudgeFolio minus baseline", "(b) each method minus equal weights")):
        ax.axhline(0, color="k", linewidth=0.7); ax.set_xticks(x); ax.set_xticklabels([C.budget_name(k) for k in KB], fontsize=7)
        ax.set_xlabel("number of labeled items k"); ax.set_ylabel("Sharpe paired difference"); ax.set_title(title, fontsize=10)
    axes[1].legend(fontsize=7); fig.tight_layout(); return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", default="3", choices=["3", "E2", "C5"])
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--budgets", default="figure", choices=["figure", "all"], help="--figure 3: the 6 budgets of Figure 3 (default) or the 10 of the coarse grid")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    ap.add_argument("--out", default=None, help="output file (default: results/tables/figure<name>_<split>_<gold>.pdf, with _all before .pdf for --figure 3 --budgets all)")
    a = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is not installed; the data of the figures are in the ablation_pairs csv")
    tag = "%s_%s" % (a.split, a.gold); d = C.tables_dir(a.results); src = os.path.join(d, "ablation_pairs_%s.csv" % tag)
    if not os.path.exists(src):
        raise SystemExit("%s not found; run ablation_tables.py first" % src)
    P = read_pairs(src)
    if a.figure == "3":
        fig = figure3(plt, P, FIGURE3_BUDGETS if a.budgets == "figure" else KB)
    elif a.figure == "E2":
        fig = figure_e2(plt, P)
    else:
        src2 = os.path.join(d, "paired_%s_entropy.csv" % tag)
        if not os.path.exists(src2):
            raise SystemExit("%s not found; run paired_differences.py first" % src2)
        with open(src2, newline="", encoding="utf-8") as f:
            jf_eq = {(CONST.FULL_POOL if r["budget"] == "full" else int(r["budget"])): dict(median=float(r["median"]), lo=float(r["ci_low"]), hi=float(r["ci_high"]))
                     for r in csv.DictReader(f) if (r["method"], r["minus"], r["metric"]) == (JF, AT.EQ, "sharpe")}
        fig = figure_c5(plt, P, jf_eq)
    suffix = "_all" if a.figure == "3" and a.budgets == "all" else ""
    out = a.out or os.path.join(d, "figure%s_%s%s.pdf" % (a.figure, tag, suffix)); fig.savefig(out); print("written", out)


if __name__ == "__main__":
    main()
