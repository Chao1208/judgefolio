"""Label savings against one-coin (Section 4.4, Appendix C.3).

For each one-coin budget k (1, 2, 5, 10, 20, 25, 50, 100) and each of the two
versions, the script finds the smallest budget k' <= 100 at which the median
over data sources of the paired Sharpe difference "version with k' labels
minus one-coin with k labels" is nonnegative (linear interpolation between
the budgets of the grid), the saving 1 - k'/k, and their family-clustered
bootstrap 95% intervals. Reads the per-task files of `run_evaluation.py`
and writes `results/tables/label_savings_<split>_<gold>.csv`.

Example (run from code/):
  python experiments/label_savings.py
"""
import argparse
import csv
import os

import common as C
from judgefolio import constants as CONST, summary as SM

VERSIONS = ["JudgeFolio", "JudgeFolio-1"]
REFERENCE = "One-coin"


def savings(res):
    """{version: summary.label_saving against one-coin} from the source-level Sharpe ratios."""
    S = res["U"]["sharpe"]
    return {v: SM.label_saving(S[:, :, C.COL[v]], S[:, :, C.COL[REFERENCE]], C.BUDGETS, res["groups"]) for v in VERSIONS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    res = C.load_results(a.results, a.split, a.gold, "entropy", need_extras=False); sv = savings(res)
    fp = os.path.join(C.tables_dir(a.results), "label_savings_%s_%s.csv" % (a.split, a.gold)); num = lambda v: "" if v is None else "%.4f" % v
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "reference", "reference_budget", "labels_needed", "labels_needed_ci_low", "labels_needed_ci_high", "saving_pct", "saving_pct_ci_low",
                    "saving_pct_ci_high", "share_of_draws_with_saving", "share_of_draws_never_matching"])
        for v in VERSIONS:
            for k, s in sv[v].items():
                w.writerow([v, REFERENCE, k, num(s["k_needed"]), num(s["k_needed_ci"][0]), num(s["k_needed_ci"][1]), num(s["saving_pct"]), num(s["saving_pct_ci"][0]),
                            num(s["saving_pct_ci"][1]), num(s["share_draws_saving"]), num(s["share_draws_never"])])
    f1 = lambda v: " n/a" if v is None else "%5.1f" % v
    print("%s set, %s labels: labels needed to match one-coin in median Sharpe (95%% interval; > = never within 100 labels)" % (a.split, a.gold))
    for v in VERSIONS:
        print(v)
        for k, s in sv[v].items():
            lo, hi = s["k_needed_ci"]
            print("  one-coin with %3d labels: %s  [%s, %s]   saving %s%%" % (k, f1(s["k_needed"]), f1(lo), ">100 " if hi is None else f1(hi),
                                                                         " n/a" if s["saving_pct"] is None else "%4.0f" % s["saving_pct"]))
    print("written", fp)


if __name__ == "__main__":
    main()
