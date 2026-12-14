"""Numerical checks of Appendix B.1 and the equal-weight cells of Appendix B.3.

1. JudgeFolio-1 (Appendix B.1, "Numerical check"). On 2,520 random instances
   (p in {5, 10, 30}, k in {0, 1, 2, 5, 25, 100, 400}, 120 per cell),
   Eqs. (7) to (10) solved numerically with the settings of the JudgeFolio-1
   column of Table B.1 are compared with the closed forms of Eqs. (11) and
   (13). This part reads no data.
2. JudgeFolio (no prior) (Appendix B.1, first paragraph). On every task,
   split, and budget (the 10 budgets 0, 1, 2, 5, 10, 25, 50, 100, 200, full
   pool; entropy selection), the weights of the JudgeFolio code run with the
   prior precision 0 in Eq. (8) and nu = 0 in Eq. (9) are compared with those
   of JudgeFolio (no prior) as evaluated in the paper, by their Sharpe ratio
   on the held-out evaluation set. In this repository the two share the
   Ledoit-Wolf covariance and the solver of Eq. (10); the check is that the
   limit settings lead to the same portfolio.
3. Level m of Eq. (B.4) (Appendix B.3, "Other conventions of JudgeFolio-1").
   The number of (task, split) cells at each of the 19 budgets in which m is
   not positive, where JudgeFolio-1 uses equal weights.

Parts 2 and 3 need the gold labels of all 232 tasks (see run_evaluation.py)
and write one file per task, `results/numerical_checks/<gold>/<task>.npz`:
  sharpe_limit, sharpe_no_prior   (splits, 10) Sharpe ratio on the evaluation set
  level                           (splits, 19) level m of Eq. (B.4)
  k, pool                         (splits, 19) labeled items; (splits,) pool sizes
An interrupted run can be restarted with the same command. The summary is
printed and written to `results/tables/numerical_checks_<gold>.csv`.

Examples (run from code/):
  python experiments/numerical_checks.py --random-only
  python experiments/numerical_checks.py --gold-dir my_gold --procs 8
"""
import argparse

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import constants as CONST, methods as MT, metrics as MX, supplement as SP

ANALYSIS = "numerical_checks"
COARSE = list(C.COARSE_BUDGETS)


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None:
        return None
    prior = s["priors"][task.name]; n = len(splits)
    SL, SN = np.full((n, len(COARSE)), np.nan), np.full((n, len(COARSE)), np.nan)
    LV = np.full((n, len(C.BUDGETS)), np.nan); KK = np.zeros((n, len(C.BUDGETS)), int)
    for i, r in enumerate(splits):
        ev = r["ev"]
        for j, k0 in enumerate(C.BUDGETS):
            k = SC.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k:
                continue
            seq = np.asarray(r["seq"][:k], int); X, M = task.R[seq], task.M[seq]
            LV[i, j] = MT.posterior_mean(X, M, prior, task.kbar)["m"]
            if k0 in COARSE:
                W = np.vstack([SP.limit_no_prior_weights(X, M), MT.judgefolio_no_prior_weights(X, M)])
                SL[i, COARSE.index(k0)], SN[i, COARSE.index(k0)] = MX.sharpe(task.R[ev], task.M[ev], W)
    return dict(sharpe_limit=SL, sharpe_no_prior=SN, level=LV, k=KK, pool=np.array([r["pool"] for r in splits]))


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


def summarize(results, split, gold="majority", data_dir=None):
    """Summary of parts 2 and 3 for one split: dict with
      n_tasks, n_cells       evaluated tasks; (task, split, budget) cells of the limit check
      max_abs_diff_cells     largest |Sharpe difference| over these cells
      max_abs_diff_tasks     the same after averaging each task over its splits
      nonpositive            budget -> (cells with m <= 0, cells, tasks with such a cell)"""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); Z = res["Z"]
    d = np.array([np.nanmax(np.abs(z["sharpe_limit"] - z["sharpe_no_prior"])) for z in Z])
    dt = SC.task_level(res, "sharpe_limit", every_split=False) - SC.task_level(res, "sharpe_no_prior", every_split=False)
    nonpos = {}
    for j, k in enumerate(C.BUDGETS):
        ok = [np.isfinite(z["level"][:, j]) for z in Z]; neg = [o & (z["level"][:, j] <= 0) for o, z in zip(ok, Z)]
        nonpos[k] = (int(sum(x.sum() for x in neg)), int(sum(o.sum() for o in ok)), [z["name"] for z, x in zip(Z, neg) if x.any()])
    return dict(n_tasks=len(Z), n_cells=int(sum(np.isfinite(z["sharpe_limit"]).sum() for z in Z)), max_abs_diff_cells=float(d.max()),
                max_abs_diff_tasks=float(np.nanmax(np.abs(dt))), nonpositive=nonpos)


def report(results, gold, random_check, summaries):
    rows = []
    if random_check is not None:
        c = random_check
        print("JudgeFolio-1, random instances: %d instances, %d with truncated judges; largest absolute difference of the weights %.1e, of the direction %.1e"
              % (c["n_instances"], c["n_with_truncation"], c["max_abs_diff_weights"], c["max_abs_diff_direction"]))
        rows += [["closed_form", "", k, "", "%.3e" % v if isinstance(v, float) else v] for k, v in c.items()]
    for split, s in summaries.items():
        print("%s set, %s labels: %d tasks; JudgeFolio at the no-prior limit against JudgeFolio (no prior), Sharpe on the evaluation set: "
              "largest absolute difference %.1e over %d cells, %.1e over tasks" % (split, gold, s["n_tasks"], s["max_abs_diff_cells"], s["n_cells"], s["max_abs_diff_tasks"]))
        rows += [["no_prior_limit", split, q, "", "%.3e" % s[q] if isinstance(s[q], float) else s[q]] for q in ("n_tasks", "n_cells", "max_abs_diff_cells", "max_abs_diff_tasks")]
        tot = sum(v[0] for v in s["nonpositive"].values()); tasks = sorted({t for v in s["nonpositive"].values() for t in v[2]})
        print("  cells with a nonpositive level m: %d in total, in %d tasks; by budget: %s" % (
            tot, len(tasks), ", ".join("%s: %d of %d" % (C.budget_name(k), v[0], v[1]) for k, v in s["nonpositive"].items() if v[0]) or "none"))
        for k, v in s["nonpositive"].items():
            rows.append(["nonpositive_level", split, "cells", C.budget_name(k), v[0]]); rows.append(["nonpositive_level", split, "cells_total", C.budget_name(k), v[1]])
            rows.append(["nonpositive_level", split, "tasks", C.budget_name(k), len(v[2])])
        rows.append(["nonpositive_level", split, "tasks", "any", len(tasks)])
    return SC.write_table(results, "numerical_checks_%s.csv" % gold, ["check", "set", "quantity", "budget", "value"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SC.arguments(ap)
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--random-only", action="store_true", help="only the check on random instances (needs no data)")
    a = ap.parse_args()
    chk = SP.closed_form_check()
    if a.random_only:
        report(a.results, a.gold, chk, {}); return
    if not a.summary_only:
        inputs = C.load_inputs(a.gold, a.data_dir, a.gold_dir)
        for split in SC.split_list(a.split):
            run(inputs, a.results, SC.task_names(inputs, split), a.procs)
    report(a.results, a.gold, chk, {split: summarize(a.results, split, a.gold, a.data_dir) for split in SC.split_list(a.split)})


if __name__ == "__main__":
    main()
