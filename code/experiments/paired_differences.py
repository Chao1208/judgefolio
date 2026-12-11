"""Paired differences between methods, summarized over data sources
(Sections 4.2, 4.3, and 4.5; Table 1; Figure 2).

Reads the per-task files of `run_evaluation.py` and writes, under
`results/tables/`,
  paired_<split>_<gold>_<selection>.csv
      one row per comparison, metric, and budget: the number of data sources,
      the median and the mean of the paired difference over data sources, the
      family-clustered bootstrap 95% interval of the median, the numbers of
      data sources where the first method is better and worse, and the sign of
      a significant difference (+1, -1, or 0)
  levels_<split>_<gold>_<selection>.csv
      one row per method, metric, and budget: the median and the mean over
      data sources of the method's own value (the means of the Sharpe ratio
      and of the accuracy are the curves of Figure 2)
and prints Table 1. The comparisons are the two versions against the four
baselines (Table 1 and Appendix Table C.1), the versions against each other
(Section 4.3), and JudgeFolio (no prior) against the versions and the
baselines (Section 4.5, Appendix Table C.9). Accuracy is in percentage points.

Examples (run from code/):
  python experiments/paired_differences.py
  python experiments/paired_differences.py --split train --gold expert --selection random
"""
import argparse
import csv
import os

import numpy as np

import common as C
from judgefolio import constants as CONST, summary as SM

VERSIONS = ["JudgeFolio", "JudgeFolio-1"]
BASELINES = ["Equal weights", "One-coin", "Best single judge", "Dawid-Skene"]
NO_PRIOR = "JudgeFolio (no prior)"
COMPARISONS = ([(v, b) for v in VERSIONS for b in BASELINES] + [("JudgeFolio", "JudgeFolio-1")] + [(v, NO_PRIOR) for v in VERSIONS]
               + [(NO_PRIOR, b) for b in BASELINES])
METRICS = ("sharpe", "accuracy")


def all_pairs(res):
    """{(a, b): {metric: {budget: paired_stat}}} for the comparisons above."""
    return {(a, b): {m: C.paired(res, a, b, m) for m in METRICS} for a, b in COMPARISONS}


def levels(res):
    """{(method, metric): {budget: dict(n_units, median, mean)}} of each method's own value."""
    out = {}
    for m in C.METHODS:
        for q in ("sharpe", "accuracy", "n_eff"):
            col = res["U"][q][:, :, C.COL[m]]; out[(m, q)] = {}
            for j, k in enumerate(C.BUDGETS):
                x = col[:, j]; x = x[np.isfinite(x)]
                out[(m, q)][k] = dict(n_units=int(len(x)), median=float(np.median(x)) if len(x) else None, mean=float(np.mean(x)) if len(x) else None)
    return out


def write_tables(res, results):
    """Write the two csv files of one (split, gold, selection); returns (pairs, levels, paths)."""
    P, L = all_pairs(res), levels(res); tag = "%s_%s_%s" % (res["split"], res["gold"], res["selection"]); d = C.tables_dir(results)
    f1 = os.path.join(d, "paired_%s.csv" % tag); f2 = os.path.join(d, "levels_%s.csv" % tag); num = lambda v: "" if v is None else repr(float(v))
    with open(f1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["method", "minus", "metric", "budget", "n_sources", "median", "ci_low", "ci_high", "mean", "n_better", "n_worse", "significant"])
        for (a, b), pm in P.items():
            for m in METRICS:
                for k in C.BUDGETS:
                    s = pm[m][k]
                    if s is not None:
                        w.writerow([a, b, m, C.budget_name(k), s["n_units"], num(s["median"]), num(s["ci"][0]), num(s["ci"][1]), num(s["mean"]), s["win"], s["lose"], SM.significance(s)])
    with open(f2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["method", "metric", "budget", "n_sources", "median", "mean"])
        for (m, q), v in L.items():
            for k in C.BUDGETS:
                if v[k]["n_units"]:
                    w.writerow([m, q, C.budget_name(k), v[k]["n_units"], num(v[k]["median"]), num(v[k]["mean"])])
    return P, L, (f1, f2)


def table1(P):
    """Table 1 as text lines: paired differences of both versions against
    equal weights and one-coin; * marks an interval that excludes zero."""
    lines = ["%-14s" % "Method" + "".join("%11s" % ("k=%s" % C.budget_name(k)) for k in C.TABLE_BUDGETS)]
    for metric, fmt, title in (("sharpe", "%+.4f", "(a) Sharpe ratio"), ("accuracy", "%+.2f", "(b) Accuracy (pp)")):
        for base in ("Equal weights", "One-coin"):
            lines.append("%s, difference against %s" % (title, base.lower()))
            for v in VERSIONS:
                cells = [P[(v, base)][metric][k] for k in C.TABLE_BUDGETS]
                lines.append("%-14s" % v + "".join("%11s" % ((fmt % s["median"]) + ("*" if SM.significance(s) else " ")) for s in cells))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--selection", default="entropy", choices=["entropy", "random"])
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    res = C.load_results(a.results, a.split, a.gold, a.selection, need_extras=False)
    P, L, files = write_tables(res, a.results)
    print("%s set, %s labels, %s selection: %d tasks, %d data sources, %d families" % (
        a.split, a.gold, a.selection, len(res["names"]), res["nu"], len(set(res["families"]))))
    print("\n".join(table1(P)))
    print("\nBudgets (of %d) with a significant Sharpe difference, higher / lower:" % len(C.BUDGETS))
    for (x, y), pm in P.items():
        sg = [SM.significance(pm["sharpe"][k]) for k in C.BUDGETS]
        print("  %-22s - %-22s %2d / %2d" % (x, y, sum(s > 0 for s in sg), sum(s < 0 for s in sg)))
    for f in files:
        print("written", f)


if __name__ == "__main__":
    main()
