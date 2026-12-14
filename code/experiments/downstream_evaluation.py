"""Downstream evaluation: ranking held-out models with aggregated labels
(Section 4.6 and the abstract; Appendix F, Table F.1, Figures F.1 to F.3;
Supplementary Table S10).

One judge at a time is held out as the model under evaluation and the other
29 judges are aggregated. The held-out judge takes no part in the
aggregation: the vote entropy that orders the labeling pool, the unsupervised
one-coin, and the training prior (prior direction, level, dispersion, average
correlation) are computed from the other 29 judges only, so the k labeled
items are selected separately for each held-out judge. The constants b,
kappa_0, and nu keep their values. The splits are those of the main
evaluation, the budgets are 0, 1, 2, 5, 10, 25, 50, 100, 200, and the full
pool. On each held-out evaluation set (items with a known class only), the
accuracy of the held-out judge is estimated from the aggregated labels of
equal weights, one-coin, JudgeFolio, and JudgeFolio-1, and the 30 estimates
are compared with the true accuracies by the Kendall rank correlation tau
and by the pairwise misranking rate (Appendix F.1).

Needs the gold labels of all 232 tasks (see run_evaluation.py); the
evaluated models are the 30 judges themselves, so no other input is used. One
file per task, `results/downstream/<gold>/<task>.npz`:
  tau, misranking   (splits, 10, 4) methods in the order of METHODS
  k, pool           (splits, 10) labeled items; (splits,) pool sizes
An interrupted run can be restarted with the same command.

Summary (within a task the mean over the 20 splits, within a data source the
mean over its tasks, across data sources the median; family-clustered
bootstrap 95% intervals), under `results/tables/`:
  downstream_levels_<split>_<gold>.csv
      median over data sources of tau and of the misranking rate of each
      method at each budget (Figures F.1, F.2a, F.3a)
  downstream_pairs_<split>_<gold>.csv
      paired differences in tau (Table F.1, Supplementary Table S10, Figure
      F.3b,c) and reductions of the misranking rate in percentage points
      (Figure F.2b,c), with intervals; relative reductions of the misranking
      rate in percent (median over data sources of the per-source ratio)

Examples (run from code/):
  python experiments/downstream_evaluation.py --gold-dir my_gold                  # test set, human-majority labels
  python experiments/downstream_evaluation.py --gold-dir my_gold --gold expert    # Table F.1, lower block
  python experiments/downstream_evaluation.py --gold-dir my_gold --split train    # Figure F.3, Supplementary Table S10
  python experiments/downstream_evaluation.py --summary-only --split test
"""
import argparse

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import baselines as BL, constants as CONST, data as JD, downstream as DW, methods as MT, priors as JP, selection as SEL, summary as SM

ANALYSIS = "downstream"
METHODS = ["Equal weights", "One-coin", "JudgeFolio", "JudgeFolio-1"]
BUDGETS = list(C.COARSE_BUDGETS)
PAIRS = [("JudgeFolio", "Equal weights"), ("JudgeFolio", "One-coin"), ("JudgeFolio", "JudgeFolio-1"), ("JudgeFolio-1", "Equal weights"),
         ("JudgeFolio-1", "One-coin")]                                   # the rows of Table F.1


def prepare(inputs, verbose=True):
    """Add the leave-one-judge-out statistics of the training tasks, the
    constants, and the excluded training tasks to the inputs."""
    if "downstream_statistics" in inputs:
        return inputs
    if verbose:
        print("computing the leave-one-judge-out statistics of the training tasks", flush=True)
    train = [r["task"] for r in inputs["rows"] if r["split"] == "train"]
    return dict(inputs, downstream_statistics=[DW.leave_one_judge_statistics(inputs["load"](n)) for n in train],
                constants=CONST.calibrated(inputs["gold"]), excluded=JP.load_protocol()["excluded"])


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None:
        return None
    p, n = task.n_judges, task.n_items; V, y, Kc = task.V, task.y, task.Kc; nu, cons = s["nu"], s["constants"]
    pool = JP.training_pool(s["downstream_statistics"], task.name, task.source_unit, s["excluded"].get(task.name, ()))
    sh = (len(splits), len(BUDGETS), len(METHODS)); EST = np.full((p,) + sh, np.nan); TRUE = np.full((len(splits), p), np.nan); KK = np.zeros(sh[:2], int)
    pools = [np.setdiff1d(np.arange(n), r["ev"]) for r in splits]
    for i, r in enumerate(splits):
        ev = r["ev"]; known = ev[y[ev] >= 0]; TRUE[i] = JP.judge_accuracy(V[known], y[known])
        KK[i] = [SC.budget_size(k0, r["pool"]) for k0 in BUDGETS]
    for j in range(p):
        keep = np.delete(np.arange(p), j); Vj, Rj, Mj = V[:, keep], task.R[:, keep], task.M[:, keep]; eq = BL.equal_weights(p - 1)
        prior = DW.prior_without_judge(task.family, pool, j, cons["b"], cons["kappa0"])
        ent = JD.vote_entropy(Vj); oc0 = BL.unsupervised_onecoin_weights(Vj, Kc, task.kbar, Ki=np.asarray(task.K).astype(int))
        for i, r in enumerate(splits):
            ev = r["ev"]; known = y[ev] >= 0; votes = V[ev, j][known]; Vev = Vj[ev][known]; order = SEL.entropy_order(ent, pools[i])
            for q, k in enumerate(KK[i]):
                if r["pool"] < k:
                    continue
                seq = np.asarray(order[:k], int); X, M = Rj[seq], Mj[seq]; Vk, yk = Vj[seq], y[seq]
                oc = BL.onecoin_weights(*MT.correct_counts(Vk, yk), task.kbar) if k > 0 else oc0
                zS, lam, _ = MT.labeled_evidence(Vk, yk, Kc)
                W = np.vstack([eq, oc, MT.judgefolio_weights(X, M, prior, task.kbar, nu)[0], MT.judgefolio1_weights(X, M, prior, zS, lam)[0]])
                EST[j, i, q] = DW.estimated_accuracy(W, Vev, votes, Kc)
    tau, mis = DW.ranking_statistics(EST, TRUE)
    out = dict(tau=tau, misranking=mis, k=KK, pool=np.array([r["pool"] for r in splits]), methods=np.array(METHODS), budgets=np.array(BUDGETS))
    return out


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


# ---------------- summary ----------------
def over_splits(X):
    """Mean over the splits; a cell with a missing split is left out (nan)."""
    X = np.asarray(X, float)
    return np.where(np.isfinite(X).all(0), X.mean(0), np.nan)


def summarize(results, split, gold="majority", data_dir=None):
    """Levels and paired differences of one split: dict with
      levels[metric][method][budget]   median over data sources
      pairs[metric]["A - B"][budget]   summary.paired_stat; for the misranking
                                       rate the reduction (B - A) in pp
      relative["A - B"][budget]        relative reduction of the misranking
                                       rate of B by A in percent (median)
      U[metric]   (sources, budgets, methods); groups, n_tasks, n_sources"""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); col = {m: i for i, m in enumerate(METHODS)}
    for z in res["Z"]:
        assert [str(m) for m in z["methods"]] == METHODS and [int(k) for k in z["budgets"]] == BUDGETS, z["name"]
    U = {q: SC.source_level(res, np.array([over_splits(z[q]) for z in res["Z"]])) for q in ("tau", "misranking")}
    out = dict(n_tasks=len(res["Z"]), n_sources=res["nu"], groups=res["groups"], U=U, pairs={}, relative={},
               levels={q: {m: SC.medians(U[q][:, :, i], BUDGETS) for m, i in col.items()} for q in U})
    for q, sign in (("tau", 1.0), ("misranking", -100.0)):
        out["pairs"][q] = {"%s - %s" % (a, b): SC.paired(sign * (U[q][:, :, col[a]] - U[q][:, :, col[b]]), res["groups"], BUDGETS) for a, b in PAIRS}
    for a, b in PAIRS:
        out["relative"]["%s - %s" % (a, b)] = SC.medians(DW.relative_reduction(U["misranking"][:, :, col[b]], U["misranking"][:, :, col[a]]), BUDGETS)
    return out


def write_tables(results, split, gold, o):
    rows = [[split, q, m, C.budget_name(k), "" if v is None else "%.6f" % v] for q in o["levels"] for m in METHODS for k, v in o["levels"][q][m].items()]
    f1 = SC.write_table(results, "downstream_levels_%s_%s.csv" % (split, gold), ["set", "metric", "method", "budget", "median"], rows)
    rows = []
    for q, name in (("tau", "tau"), ("misranking", "misranking_reduction_pp")):
        for c, st in o["pairs"][q].items():
            rows += SC.pair_rows(split, c, name, st)
    for c, st in o["relative"].items():
        rows += [[split, c, "misranking_relative_reduction_pct", C.budget_name(k), "", "" if v is None else "%.6f" % v, "", "", "", "", ""] for k, v in st.items()]
    f2 = SC.write_table(results, "downstream_pairs_%s_%s.csv" % (split, gold), SC.PAIR_HEAD, rows)
    return f1, f2


def print_table(o, title):
    print(title); print("  %-28s" % "" + "".join("%9s" % C.budget_name(k) for k in BUDGETS))
    for m in METHODS:
        print("  %-28s" % ("tau, " + m) + "".join("%9.3f" % o["levels"]["tau"][m][k] for k in BUDGETS))
    for a, b in PAIRS:
        st = o["pairs"]["tau"]["%s - %s" % (a, b)]
        print("  %-28s" % ("%s - %s" % (a, b)) + "".join("%9s" % ("%+.3f%s" % (st[k]["median"], SC.star(st[k]))) for k in BUDGETS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SC.arguments(ap, default_split="test")
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    a = ap.parse_args()
    if not a.summary_only:
        inputs = prepare(C.load_inputs(a.gold, a.data_dir, a.gold_dir))
        for split in SC.split_list(a.split):
            run(inputs, a.results, SC.task_names(inputs, split), a.procs)
    for split in SC.split_list(a.split):
        o = summarize(a.results, split, a.gold, a.data_dir); write_tables(a.results, split, a.gold, o)
        print_table(o, "Kendall tau, %s set, %s labels: %d tasks, %d data sources (* interval excludes zero)" % (split, a.gold, o["n_tasks"], o["n_sources"]))


if __name__ == "__main__":
    main()
