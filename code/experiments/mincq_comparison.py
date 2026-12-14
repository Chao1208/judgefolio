"""Comparison with MinCq on the binary tasks (Appendix C.11; Table C.11;
Supplementary Table S23).

MinCq (judgefolio/mincq.py) is run on the tasks with two labels (two classes
and two candidate labels on every item), on the splits of the main
evaluation, at the 18 budgets k >= 1 (MinCq is not defined at k = 0), with
the k labeled items chosen by vote entropy and at random. Three versions:
  MinCq                    margin level by 5-fold cross-validation
  MinCq (transductive)     second moment from all items of the task
  MinCq (fraction f)       margin level fixed at the fraction f of its largest
                           feasible value, f in mincq.FRACTIONS; the fraction
                           reported is chosen on the training set (the largest
                           average over k = 1, 2, 5, 10, 25, 50, 100 of the
                           median Sharpe gain over equal weights)
MinCq weights are signed; the Sharpe ratio and the accuracy are those of
mincq.signed_sharpe and mincq.signed_accuracy.

Needs the gold labels of all 232 tasks (see run_evaluation.py). One file per
task, `results/mincq/<gold>/<task>.npz` (a task that is not binary is marked
as not evaluable):
  sharpe, accuracy   (splits, 19, 2, 9): selection (entropy, random) by version
  n_negative         (splits, 19, 2) judges with a negative weight under MinCq
  k, pool            (splits, 19) labeled items; (splits,) pool sizes
An interrupted run can be restarted with the same command.

The summary compares MinCq with the methods of the main evaluation on the
binary tasks and therefore also needs the results of
  python experiments/run_evaluation.py --gold-dir <dir> --split all --selection both
It writes, under `results/tables/`,
  mincq_<split>_<gold>.csv          paired differences (Sharpe; accuracy in
      percentage points) over the data sources of the binary tasks, with
      family-clustered bootstrap 95% intervals, under both selection rules
  mincq_levels_<split>_<gold>.csv   medians over data sources of MinCq and of
      equal weights, and the average number of judges with a negative weight
The fixed fraction is chosen on the training set, so the summary of the test
set needs the result files of the training set as well.

Examples (run from code/):
  python experiments/mincq_comparison.py --gold-dir my_gold --split all --procs 8
  python experiments/mincq_comparison.py --summary-only --split test
"""
import argparse

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import constants as CONST, mincq as MQ, summary as SM

ANALYSIS = "mincq"
SELECTIONS = ["entropy", "random"]
MINCQ, TRANSDUCTIVE = "MinCq", "MinCq (transductive)"
FRACTION = {f: "MinCq (fraction %g)" % f for f in MQ.FRACTIONS}
COLUMNS = [MINCQ, TRANSDUCTIVE] + list(FRACTION.values())
BUDGETS = [k for k in C.BUDGETS if k != 0]                      # MinCq is not defined at k = 0
FRACTION_BUDGETS = (1, 2, 5, 10, 25, 50, 100)                   # budgets over which the fixed fraction is chosen
JF, JF1, JF0, OC, EQ = "JudgeFolio", "JudgeFolio-1", "JudgeFolio (no prior)", "One-coin", "Equal weights"
COMPARISONS = [(JF, MINCQ), (JF1, MINCQ), (JF0, MINCQ), (OC, MINCQ), (MINCQ, EQ), (JF, EQ), (TRANSDUCTIVE, MINCQ)]


def is_binary(task):
    return task.Kc == 2 and bool((np.asarray(task.K) == 2).all())


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None or not is_binary(task):
        return None
    F_all = MQ.signed_votes(task.V); y_pm = MQ.signed_labels(task.y); G_all = MQ.margins(task.R, task.M); S_all = MQ.second_moment(F_all)

    def weights(seq):
        G, F = G_all[seq], F_all[seq]
        return np.vstack([MQ.mincq_weights(G, F)[0], MQ.mincq_weights(G, F, S_all)[0], MQ.mincq_fraction_weights(G, F)])
    sh = (len(splits), len(C.BUDGETS), 2); S, A = (np.full(sh + (len(COLUMNS),), np.nan) for _ in range(2)); NEG = np.full(sh, np.nan); KK = np.zeros(sh[:2], int)
    for i, r in enumerate(splits):
        ev = r["ev"]
        for j, k0 in enumerate(C.BUDGETS):
            k = SC.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k or k == 0:
                continue
            We = weights(np.asarray(r["seq"][:k], int))
            Wr = We if k == r["pool"] else weights(np.asarray(r["rseq"][:k], int))     # the whole pool is the same set of items under both rules
            for c, W in enumerate((We, Wr)):
                S[i, j, c] = MQ.signed_sharpe(W, task.R[ev], task.M[ev]); A[i, j, c] = MQ.signed_accuracy(W, F_all[ev], y_pm[ev]); NEG[i, j, c] = (W[0] < 0).sum()
    return dict(sharpe=S, accuracy=A, n_negative=NEG, k=KK, pool=np.array([r["pool"] for r in splits]))


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


def source_arrays(results, split, gold="majority", data_dir=None):
    """Source-level arrays on the binary tasks of one split: dict with
      res            supplement_common.load of the MinCq files
      mincq[metric]  (sources, 19, 2, 9)
      main[metric]   list over the two selections of (sources, 19, methods)
    metric is 'sharpe' or 'accuracy' (percent)."""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); out = dict(res=res, mincq={}, main={})
    main = [C.load_results(results, split, gold, sel, need_extras=False, data_dir=data_dir) for sel in SELECTIONS]
    for q, scale in (("sharpe", 1.0), ("accuracy", 100.0)):
        out["mincq"][q] = SC.source_level(res, SC.task_level(res, q, scale=scale))
        out["main"][q] = [SM.to_units(m["T"][q][[m["names"].index(n) for n in res["names"]]], res["ui"], res["nu"]) for m in main]
    return out


def column(arr, name, sel, metric="sharpe"):
    """(sources, 19) values of a method (of the main evaluation) or a MinCq version under selection `sel` (0 entropy, 1 random)."""
    return arr["mincq"][metric][:, :, sel, COLUMNS.index(name)] if name in COLUMNS else arr["main"][metric][sel][:, :, C.COL[name]]


def select_fraction(arr):
    """The fixed fraction chosen on a set (the training set in the paper), for each selection rule:
    {selection: dict(fraction, scores {fraction: score})}."""
    out = {}
    for s, sel in enumerate(SELECTIONS):
        sc = {f: float(np.mean([SM.nanmedian(column(arr, nm, s)[:, j] - column(arr, EQ, s)[:, j]) for j in (C.BUDGETS.index(k) for k in FRACTION_BUDGETS)]))
              for f, nm in FRACTION.items()}
        out[sel] = dict(fraction=max(sc, key=sc.get), scores=sc)
    return out


def summarize(results, split, gold="majority", data_dir=None, fractions=None):
    """Summary of one split. fractions: output of select_fraction on the
    training set (None = the comparison with the fixed fraction is left out).
    Returns a dict with
      n_tasks, n_sources, n_sources_at[budget]
      pairs[selection][(first, second)][metric][budget]   paired_stat
      median[selection][method][metric][budget]           MinCq and equal weights
      n_negative[selection][budget]   mean over tasks and splits of the number
                                      of judges with a negative MinCq weight"""
    arr = source_arrays(results, split, gold, data_dir); res = arr["res"]; g = res["groups"]; jj = [C.BUDGETS.index(k) for k in BUDGETS]
    o = dict(n_tasks=len(res["names"]), n_sources=res["nu"], fractions=fractions, pairs={}, median={}, n_negative={},
             n_sources_at={k: int(np.isfinite(column(arr, EQ, 0)[:, j]).sum()) for j, k in zip(jj, BUDGETS)})
    for s, sel in enumerate(SELECTIONS):
        comps = list(COMPARISONS) + ([(JF, FRACTION[fractions[sel]["fraction"]])] if fractions else [])
        o["pairs"][sel] = {(a, b): {q: SC.paired((column(arr, a, s, q) - column(arr, b, s, q))[:, jj], g, BUDGETS) for q in ("sharpe", "accuracy")} for a, b in comps}
        o["median"][sel] = {m: {q: SC.medians(column(arr, m, s, q)[:, jj], BUDGETS) for q in ("sharpe", "accuracy")} for m in (MINCQ, EQ)}
        o["n_negative"][sel] = {}
        for j, k in zip(jj, BUDGETS):
            x = np.concatenate([z["n_negative"][:, j, s][z["k"][:, j] <= z["pool"]] for z in res["Z"]])
            o["n_negative"][sel][k] = float(np.nanmean(x)) if np.isfinite(x).any() else None
    return o


def write_tables(results, split, gold, o):
    rows = []
    for sel in SELECTIONS:
        for (a, b), pm in o["pairs"][sel].items():
            rows += SC.pair_rows("%s, %s selection" % (split, sel), "%s - %s" % (a, b), "sharpe", pm["sharpe"])
            rows += SC.pair_rows("%s, %s selection" % (split, sel), "%s - %s" % (a, b), "accuracy", pm["accuracy"], "%.4f")
    f1 = SC.write_table(results, "mincq_%s_%s.csv" % (split, gold), SC.PAIR_HEAD, rows)
    f = lambda v, fmt="%.6f": "" if v is None else fmt % v
    rows = [[sel, m, C.budget_name(k), f(o["median"][sel][m]["sharpe"][k]), f(o["median"][sel][m]["accuracy"][k], "%.4f"), f(o["n_negative"][sel][k], "%.3f") if m == MINCQ else ""]
            for sel in SELECTIONS for m in (MINCQ, EQ) for k in BUDGETS]
    f2 = SC.write_table(results, "mincq_levels_%s_%s.csv" % (split, gold), ["selection", "method", "budget", "sharpe_median", "accuracy_median", "n_negative_mean"], rows)
    return f1, f2


def show(split, gold, o):
    print("%s set, %s labels: %d binary tasks, %d data sources" % (split, gold, o["n_tasks"], o["n_sources"]))
    if o["fractions"]:
        print("  fixed fraction chosen on the training set: %s" % ", ".join("%g (%s selection)" % (o["fractions"][s]["fraction"], s) for s in SELECTIONS))
    ks = [k for k in C.COARSE_BUDGETS if k != 0]
    for sel in SELECTIONS:
        print("  %s selection, Sharpe paired differences (* = interval excludes 0; significant budgets of %d: higher / lower)" % (sel, len(BUDGETS)))
        print("  %-36s" % "" + " ".join("%9s" % C.budget_name(k) for k in ks))
        for (a, b), pm in o["pairs"][sel].items():
            st = pm["sharpe"]
            print("  %-36s" % ("%s - %s" % (a, b))[:36] + " ".join("%9s" % ("-" if st[k] is None else "%+.4f%s" % (st[k]["median"], SC.star(st[k]))) for k in ks)
                  + "   %d / %d" % (len(SC.significant_budgets(st, 1)), len(SC.significant_budgets(st, -1))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SC.arguments(ap)
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    a = ap.parse_args()
    if not a.summary_only:
        inputs = C.load_inputs(a.gold, a.data_dir, a.gold_dir)
        for split in SC.split_list(a.split):
            run(inputs, a.results, SC.task_names(inputs, split), a.procs)
    try:
        fractions = select_fraction(source_arrays(a.results, "train", a.gold, a.data_dir))
    except C.MissingResults as e:
        fractions = None; print("(%s: the comparison with MinCq at a fixed fraction is left out)" % e)
    for split in SC.split_list(a.split):
        o = summarize(a.results, split, a.gold, a.data_dir, fractions); write_tables(a.results, split, a.gold, o); show(split, a.gold, o)


if __name__ == "__main__":
    main()
