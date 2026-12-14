"""Dawid-Skene with item posteriors (Appendix G.4; Supplementary Table S22).

The Dawid-Skene baseline of the paper converts the fitted confusion matrices
into one weight per judge. The original algorithm labels each item with the
class of largest posterior probability under the fitted class prior and
confusion matrices. This script computes the accuracy of that rule from the
same fit as the baseline (the same EM run: all items of the task, labeled
items clamped to their labels) on the held-out evaluation set, for every
task, split, and the 19 budgets of the main evaluation (entropy selection).
The rule has no weight vector, hence no Sharpe ratio.

Needs the gold labels of all 232 tasks (see run_evaluation.py). One file per
task, `results/dawid_skene_posterior/<gold>/<task>.npz`:
  accuracy   (splits, 19) accuracy of the item-posterior rule on the evaluation set
  k, pool    (splits, 19) labeled items; (splits,) pool sizes
An interrupted run can be restarted with the same command.

The summary compares the rule with the methods of the main evaluation and
therefore also needs the results of
  python experiments/run_evaluation.py --gold-dir <dir> --split <split>
It writes `results/tables/dawid_skene_posterior_<split>_<gold>.csv`: one row
per comparison and budget with the median over data sources of the paired
accuracy difference (percentage points) and its family-clustered bootstrap
95% interval.

Examples (run from code/):
  python experiments/dawid_skene_posterior.py --gold-dir my_gold --split all --procs 8
  python experiments/dawid_skene_posterior.py --summary-only --split test
"""
import argparse

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import constants as CONST, summary as SM, supplement as SP

ANALYSIS = "dawid_skene_posterior"
RULE = "Dawid-Skene (posterior)"
# (first, second): the paired difference is first minus second
COMPARISONS = [(RULE, "Dawid-Skene"), (RULE, "Equal weights"), (RULE, "One-coin"), ("JudgeFolio", RULE), ("JudgeFolio-1", RULE)]


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None:
        return None
    sh = (len(splits), len(C.BUDGETS)); A = np.full(sh, np.nan); KK = np.zeros(sh, int)
    for i, r in enumerate(splits):
        ev = r["ev"]
        for j, k0 in enumerate(C.BUDGETS):
            k = SC.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k:
                continue
            q, _, _ = SP.dawid_skene_posterior(task.V, task.Kc, np.asarray(r["seq"][:k], int), task.y)
            A[i, j] = SP.posterior_accuracy(q[ev], task.y[ev])
    return dict(accuracy=A, k=KK, pool=np.array([r["pool"] for r in splits]))


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


def summarize(results, split, gold="majority", data_dir=None):
    """Paired accuracy differences for one split: dict with
      pairs[(first, second)][budget]   summary.paired_stat (percentage points)
      n_tasks, n_sources, n_sources_at[budget]"""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); main = C.load_results(results, split, gold, "entropy", need_extras=False, data_dir=data_dir)
    assert res["names"] == main["names"], "the tasks of the two sets of result files differ"
    U = SC.source_level(res, SC.task_level(res, "accuracy", scale=100.0)); UM = main["U"]["accuracy"]
    col = lambda m: U if m == RULE else UM[:, :, C.COL[m]]
    return dict(n_tasks=len(res["names"]), n_sources=res["nu"], groups=res["groups"],
                n_sources_at={k: int(np.isfinite(U[:, j]).sum()) for j, k in enumerate(C.BUDGETS)},
                pairs={(a, b): SC.paired(col(a) - col(b), res["groups"], C.BUDGETS) for a, b in COMPARISONS})


def write_table(results, split, gold, o):
    rows = []
    for (a, b), st in o["pairs"].items():
        rows += SC.pair_rows(split, "%s - %s" % (a, b), "accuracy", st, "%.4f")
    return SC.write_table(results, "dawid_skene_posterior_%s_%s.csv" % (split, gold), SC.PAIR_HEAD, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SC.arguments(ap)
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    a = ap.parse_args()
    if not a.summary_only:
        inputs = C.load_inputs(a.gold, a.data_dir, a.gold_dir)
        for split in SC.split_list(a.split):
            run(inputs, a.results, SC.task_names(inputs, split), a.procs)
    for split in SC.split_list(a.split):
        o = summarize(a.results, split, a.gold, a.data_dir); write_table(a.results, split, a.gold, o)
        print("%s set, %s labels: %d tasks, %d data sources; paired accuracy differences (pp), median over data sources" % (split, a.gold, o["n_tasks"], o["n_sources"]))
        for (x, y), st in o["pairs"].items():
            v = [st[k]["median"] for k in C.BUDGETS if st[k] is not None]
            print("  %-24s - %-24s %+.2f to %+.2f; significantly higher at %d budgets, lower at %d" % (
                x, y, min(v), max(v), len(SC.significant_budgets(st, 1)), len(SC.significant_budgets(st, -1))))


if __name__ == "__main__":
    main()
