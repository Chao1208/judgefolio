"""Plot the data of the appendix figures that belong to the supplementary
analyses, from the csv files in `results/tables/`:

  figure                  appendix      csv files read                                  script
  selection_bias          Figure C.7    selection_bias_{quantities,differences}_*.csv   selection_bias.py
  judge_weights           Figure C.10   judge_weights_*.csv, judge_weight_statistics_*  judge_weights.py
  label_savings           Figure C.11   label_savings_*.csv                             label_savings.py
  correlation_matrices    Figure D.2    correlation_prior_{matrices,tasks}_*.csv        correlation_prior.py
  correlation_variants    Figure D.3    correlation_prior_variants_*.csv                correlation_prior.py

The figures are plain renderings of the data, not the typeset figures of the
paper. In Figure D.2 the judges are in the order Judge01-Judge30 of the
released data. A figure whose csv files are missing is skipped. Requires
matplotlib, which is not in requirements.txt (`pip install matplotlib`).

Examples (run from code/):
  python experiments/plot_supplementary.py
  python experiments/plot_supplementary.py --figure judge_weights --budget 100
"""
import argparse
import csv
import math
import os

import common as C
from judgefolio import constants as CONST

FIGURES = ["selection_bias", "judge_weights", "label_savings", "correlation_matrices", "correlation_variants"]
GRID = list(C.COARSE_BUDGETS)


class Missing(Exception):
    pass


def read(d, name):
    fp = os.path.join(d, name)
    if not os.path.exists(fp):
        raise Missing(fp)
    with open(fp, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    return None if v in ("", None) else float(v)


def budget(v):
    return CONST.FULL_POOL if v == "full" else int(v)


def curve(rows, key="median"):
    """{budget: value} of the rows of one curve, on the coarse grid."""
    out = {budget(r["budget"]): num(r[key]) for r in rows}
    return [out.get(k) for k in GRID]


def draw(ax, y, lo=None, hi=None, **kw):
    x = [i for i, v in enumerate(y) if v is not None]
    line, = ax.plot(x, [y[i] for i in x], marker="o", markersize=3, linewidth=1.2, **kw)
    if lo is not None:
        xb = [i for i in x if lo[i] is not None and hi[i] is not None]
        ax.fill_between(xb, [lo[i] for i in xb], [hi[i] for i in xb], color=line.get_color(), alpha=0.15, linewidth=0)


def budget_axis(ax):
    ax.set_xticks(range(len(GRID))); ax.set_xticklabels([C.budget_name(k) for k in GRID], rotation=60, fontsize=7)
    ax.set_xlabel("number of labeled items k")


def pairs(rows, comparison, metric):
    r = [x for x in rows if x["comparison"] == comparison and x["metric"] == metric]
    return curve(r), curve(r, "ci_low"), curve(r, "ci_high")


def selection_bias(plt, d, tag, a):
    Q = read(d, "selection_bias_quantities_%s.csv" % tag); D = read(d, "selection_bias_differences_%s.csv" % tag)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    for nm, band in (("labeled items - evaluation set", False), ("posterior mean - evaluation set", True)):
        for s, ls in (("entropy", "-"), ("random", "--")):
            y, lo, hi = pairs(D, "%s (%s selection)" % (nm, s), "level_pp")
            draw(ax, y, lo if band and s == "entropy" else None, hi, linestyle=ls, label="%s, %s selection" % (nm.split(" - ")[0], s))
    ax.axhline(0, color="gray", linewidth=0.6); ax.set_title("(a) Panel average minus its value on the evaluation set (pp)", fontsize=9); ax.legend(fontsize=6)
    ax = axes[1]
    for q, nm in (("rho_labeled", "labeled items"), ("rho_combined", "combined covariance"), ("rho_eval", "evaluation set")):
        for s, ls in (("entropy", "-"), ("random", "--")):
            draw(ax, curve([r for r in Q if r["selection"] == s and r["quantity"] == q]), linestyle=ls, label="%s, %s selection" % (nm, s))
    ax.set_title("(b) Average correlation of judge returns", fontsize=9); ax.legend(fontsize=6)
    ax = axes[2]
    for m in ("level_eval", "level_prior", "mean_entropy_cov_random", "mean_random_cov_entropy"):
        y, lo, hi = pairs(D, "%s - JudgeFolio" % m, "sharpe"); draw(ax, y, lo, hi, label=m)
    y, _, _ = pairs(D, "JudgeFolio - random", "sharpe"); draw(ax, y, color="gray", linestyle="--", label="entropy-based minus random selection")
    ax.axhline(0, color="gray", linewidth=0.6); ax.set_title("(c) Sharpe paired difference against JudgeFolio", fontsize=9); ax.legend(fontsize=6)
    for ax in axes:
        budget_axis(ax)
    return fig, "figure_selection_bias_%s.pdf" % tag


def judge_weights(plt, d, tag, a):
    W = read(d, "judge_weights_%s.csv" % tag); S = read(d, "judge_weight_statistics_%s.csv" % tag)
    k = C.budget_name(a.budget); methods = []
    for r in W:
        if r["method"] not in methods:
            methods.append(r["method"])
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.2), sharex=True, sharey=True)
    for ax, m, tag_ in zip(axes, methods, "abcdef"):
        rows = [r for r in W if r["budget"] == k and r["method"] == m]
        if not rows:
            raise SystemExit("no rows for budget %s in judge_weights_%s.csv" % (k, tag))
        ax.scatter([float(r["skill"]) for r in rows], [float(r["corr"]) for r in rows], s=[6000 * max(float(r["weight"]), 0.0) + 1 for r in rows], alpha=0.5, linewidths=0.5, edgecolors="black")
        st = [r for r in S if r["budget"] == k and r["method"] == m]
        ax.set_title("(%s) %s%s" % (tag_, m, ", effective number of judges %.1f" % float(st[0]["n_eff_median"]) if st else ""), fontsize=9)
        ax.set_xlabel("mean excess return on the evaluation set")
    axes[0].set_ylabel("average correlation with the other judges")
    return fig, "figure_judge_weights_%s_k%s.pdf" % (tag, k)


def label_savings(plt, d, tag, a):
    L = read(d, "label_savings_%s.csv" % tag)
    fig, ax = plt.subplots(figsize=(7, 4)); ref = sorted({int(r["reference_budget"]) for r in L}); pos = {k: i for i, k in enumerate(ref)}
    ax.scatter(ref, [pos[k] for k in ref], marker="D", color="black", s=30, label=L[0]["reference"] if L else "reference")
    methods = []
    for r in L:
        if r["method"] not in methods:
            methods.append(r["method"])
    for j, (m, mk) in enumerate(zip(methods, "so^v")):
        off = 0.18 * (j - (len(methods) - 1) / 2.0)
        for r in [x for x in L if x["method"] == m]:
            y = pos[int(r["reference_budget"])] + off; v, lo, hi = num(r["labels_needed"]), num(r["labels_needed_ci_low"]), num(r["labels_needed_ci_high"])
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [y, y], color="C%d" % j, linewidth=3, alpha=0.5)
            if v is not None:
                ax.scatter([v], [y], marker=mk, color="C%d" % j, s=25, label=m if r is [x for x in L if x["method"] == m][0] else None)
                if num(r["saving_pct"]) is not None and j == len(methods) - 1:
                    ax.annotate("%.0f%%" % num(r["saving_pct"]), (1.01, y), xycoords=("axes fraction", "data"), fontsize=7, va="center")
    ax.set_yticks(range(len(ref))); ax.set_yticklabels(["k = %d" % k for k in ref], fontsize=8)
    ax.set_xlabel("number of labeled items"); ax.set_title("Labeled items needed to match one-coin with k labeled items", fontsize=9); ax.legend(fontsize=7)
    return fig, "figure_label_savings_%s.pdf" % tag


def correlation_matrices(plt, d, tag, a):
    Mx = read(d, "correlation_prior_matrices_%s.csv" % tag); T = read(d, "correlation_prior_tasks_%s.csv" % tag)
    J = list(CONST.JUDGES); idx = {j: i for i, j in enumerate(J)}; names = []
    for r in Mx:
        if r["matrix"] not in names:
            names.append(r["matrix"])
    mats = {}
    for nm in names:
        A = [[float("nan")] * len(J) for _ in J]
        for r in Mx:
            if r["matrix"] == nm and r["judge_row"] != r["judge_column"]:
                A[idx[r["judge_row"]]][idx[r["judge_column"]]] = float(r["correlation"])
        mats[nm] = A
    vals = [v for A in mats.values() for row in A for v in row if not math.isnan(v)]
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4.4 * (len(names) + 1), 4))
    for ax, nm, tag_ in zip(axes, names, "abcdef"):
        im = ax.imshow(mats[nm], vmin=min(vals), vmax=max(vals), cmap="viridis")
        ax.set_title("(%s) %s" % (tag_, nm), fontsize=9); ax.set_xticks(range(0, len(J), 5)); ax.set_xticklabels([J[i][-2:] for i in range(0, len(J), 5)], fontsize=7)
        ax.set_yticks(range(0, len(J), 5)); ax.set_yticklabels([J[i][-2:] for i in range(0, len(J), 5)], fontsize=7); ax.set_xlabel("judge")
    fig.colorbar(im, ax=list(axes[:len(names)]), fraction=0.02)
    ax = axes[-1]; x = [float(r["rho_E"]) for r in T]; y = [float(r["task_mean"]) for r in T]
    ax.scatter(x, y, s=14); lim = [min(x + y), max(x + y)]; ax.plot(lim, lim, linestyle="--", color="gray", linewidth=0.8)
    ax.set_xlabel("level of the correlation prior"); ax.set_ylabel("realized average correlation"); ax.set_title("(%s) By task" % "abcdef"[len(names)], fontsize=9)
    return fig, "figure_correlation_matrices_%s.pdf" % tag


def correlation_variants(plt, d, tag, a):
    V = read(d, "correlation_prior_variants_%s.csv" % tag)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, title, variants in ((axes[0], "(a) Matrices from the training tasks", ("family_matrix", "all_matrix", "all_constant")),
                                (axes[1], "(b) Constant correlation at a fixed level", ("level_0", "level_0.3", "level_0.9"))):
        for m in variants:
            y, lo, hi = pairs(V, "%s - JudgeFolio" % m, "sharpe"); draw(ax, y, lo, hi, label=m)
        ax.axhline(0, color="gray", linewidth=0.6); ax.set_title(title, fontsize=9); ax.legend(fontsize=7); budget_axis(ax)
    axes[0].set_ylabel("Sharpe paired difference against JudgeFolio")
    return fig, "figure_correlation_variants_%s.pdf" % tag


PLOTS = {"selection_bias": selection_bias, "judge_weights": judge_weights, "label_savings": label_savings, "correlation_matrices": correlation_matrices,
         "correlation_variants": correlation_variants}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", default="all", choices=["all"] + FIGURES)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--budget", type=int, default=100, choices=GRID, help="number of labeled items of the judge_weights figure (default 100)")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib is not installed; the data of the figures are in the csv files of results/tables/")
    d = C.tables_dir(a.results); tag = "%s_%s" % (a.split, a.gold); done = 0
    for name in (FIGURES if a.figure == "all" else [a.figure]):
        try:
            fig, out = PLOTS[name](plt, d, tag, a)
        except Missing as e:
            print("%s: skipped, %s not found (run the script that writes it first)" % (name, e)); continue
        fig.tight_layout() if name != "correlation_matrices" else None
        fp = os.path.join(d, out); fig.savefig(fp); plt.close(fig); print("written", fp); done += 1
    if not done:
        raise SystemExit("no figure written")


if __name__ == "__main__":
    main()
