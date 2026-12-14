"""Determining the constants b, kappa_0, and nu on the training tasks
(Appendix B.2, items 1 to 3; Table B.2; "Stability of nu"; Figure E.3).

The three constants are computed from their definitions on the 197 training
tasks, without the Sharpe ratio of any method:
  b        For each training task, the prior direction is built without the
           tasks of its data source; b_t is its correlation across judges
           with the standardized mean excess returns of the judges on all
           items of the task. b is the median over the tasks.
  kappa_0  For each training task and each of the 20 splits of the main
           evaluation, the mean and covariance of the judge returns on the
           held-out evaluation set give kappa_0 = v1 / var(mu). The median
           over the splits and then over the tasks is taken.
  nu       For each training task, split, and k in {2, 5, 10, 25, 50, 100,
           200, full pool}, k items are labeled as in deployment, and the
           loss of Eq. (B.2) is recorded on a grid of 57 values of nu. The
           loss is averaged over splits, tasks of a data source, and data
           sources, and summed over k; nu is its minimizer. nu is also
           re-estimated on 4 of 5 random folds of the data sources (1,000
           estimates) and for each k separately.
b and kappa_0 are determined first and enter the posterior mean behind nu.

The values of the paper are in `judgefolio/constants.py`; the other scripts
use those and do not depend on this one. Needs the gold labels of all 232
tasks (see run_evaluation.py). One file per training task,
`results/calibration/<gold>/<task>.npz`:
  alignment          b_t
  noise_to_signal    (splits,) kappa_0 of each split
  loss               (splits, 8, 58) Eq. (B.2) on the grid and at nu = infinity
  b, kappa0          the values behind the loss
An interrupted run can be restarted with the same command.

Tables, under `results/tables/`:
  constants_<gold>.csv              b, kappa_0, nu; quantiles of the 1,000
                                    re-estimates of nu; nu for each k
  prior_strength_curve_<gold>.csv   total loss on the grid (Figure E.3)

Examples (run from code/):
  python experiments/calibrate_constants.py --gold-dir my_gold                 # human-majority labels
  python experiments/calibrate_constants.py --gold-dir my_gold --gold both
  python experiments/calibrate_constants.py --summary-only
"""
import argparse
import os

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import calibration as CAL, constants as CONST, diagnostics as DG, methods as MT, portfolio as PF, variants as VA

ANALYSIS = "calibration"
BUDGETS = list(CAL.NU_BUDGETS)


def task_constants(task, prior, seeds):
    """b_t and the kappa_0 of each split of one training task ((splits,) nan
    for a task without splits)."""
    b_t = CAL.alignment(prior["g"], PF.masked_mean(task.R, task.M)[0])
    splits = SC.task_splits(task, seeds)
    k0 = np.array([CAL.noise_to_signal(*DG.pairwise_moments(task.R[r["ev"]], task.M[r["ev"]])) for r in splits]) if splits else np.full(CONST.N_SPLITS, np.nan)
    return b_t, k0, splits


def first_two(per_task):
    """b and kappa_0 from the per-task values: [(b_t, kappa_0 of each split)]."""
    with np.errstate(invalid="ignore"):
        k0 = np.array([np.median(k) for _, k in per_task])
    return float(np.nanmedian([b for b, _ in per_task])), float(np.median(k0[np.isfinite(k0)]))


def prepare(inputs, verbose=True):
    """Determine b and kappa_0 (first step) and add them to the inputs."""
    if "calibration_constants" in inputs:
        return inputs
    train = [r["task"] for r in inputs["rows"] if r["split"] == "train"]
    b, k0 = first_two([task_constants(inputs["load"](n), inputs["priors"][n], inputs["seeds"][n])[:2] for n in train])
    if verbose:
        print("%s labels: b = %.4f, kappa_0 = %.2f (from %d training tasks)" % (inputs["gold"], b, k0, len(train)), flush=True)
    return dict(inputs, calibration_constants=dict(b=b, kappa0=k0))


def compute(task, s):
    cons = s["calibration_constants"]; prior = VA.with_constants(s["priors"][task.name], b=cons["b"], kappa0=cons["kappa0"]); CE = MT.prior_covariance_matrix(prior)
    b_t, k0, splits = task_constants(task, prior, s["seeds"][task.name]); n = len(splits) if splits else CONST.N_SPLITS
    L = np.full((n, len(BUDGETS), len(CAL.NU_GRID) + 1), np.nan)
    for i, r in enumerate(splits or ()):
        S = VA.sample_covariance(task.R[r["ev"]], task.M[r["ev"]])
        for j, k0_ in enumerate(BUDGETS):
            k = SC.budget_size(k0_, r["pool"])
            if r["pool"] < k or k < 2:
                continue
            seq = np.asarray(r["seq"][:k], int); X, M = task.R[seq], task.M[seq]; Sig, degenerate = PF.lw_cov(X, M)
            if degenerate:
                continue
            sd = MT.posterior_mean(X, M, prior, task.kbar)["sd"]
            L[i, j] = CAL.loss_curve(CE * np.outer(sd, sd), Sig, k, S)
    return dict(alignment=np.array(b_t), noise_to_signal=k0, loss=L, b=np.array(cons["b"]), kappa0=np.array(cons["kappa0"]), has_splits=np.array(bool(splits)),
                budgets=np.array(BUDGETS), grid=CAL.NU_GRID)


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


# ---------------- summary ----------------
def summarize(results, gold="majority", data_dir=None):
    """The constants of one gold standard from the per-task files: dict with
      b, kappa0, nu, n_tasks, n_sources
      curve          (57,) total loss on the grid; loss_inf: at nu = infinity
      nu_by_budget   {budget: minimizer for this budget alone}
      refits         (1000,) re-estimates of nu on 4 of 5 folds of the data sources"""
    res = SC.load(results, ANALYSIS, "train", gold, data_dir); Z = res["Z"]
    b, k0 = first_two([(float(z["alignment"]), z["noise_to_signal"]) for z in Z])
    used = {(float(z["b"]), float(z["kappa0"])) for z in Z}
    if used != {(b, k0)}:
        raise SystemExit("the result files under %s were computed with other values of b and kappa_0 than their own medians; delete them and run again"
                         % os.path.dirname(SC.analysis_file(results, ANALYSIS, gold, "x")))
    T = np.array([SC.over_splits(z["loss"], None, None, every_split=False) for z in Z])      # mean over the splits in which the budget fits
    L = SC.source_level(res, T); L = L[np.isfinite(L).any((1, 2))]
    return dict(gold=gold, n_tasks=len(Z), n_sources=len(L), b=b, kappa0=k0, nu=CAL.prior_strength(L), curve=CAL.total_loss(L)[:-1], loss_inf=float(CAL.total_loss(L)[-1]),
                nu_by_budget={k: CAL.prior_strength(L, budgets=[j]) for j, k in enumerate(BUDGETS)}, refits=CAL.prior_strength_stability(L))


def write_tables(results, o):
    q = lambda x: float(np.quantile(o["refits"], x)); paper = CONST.calibrated(o["gold"])
    rows = [["b", "%.6f" % o["b"], "%.6f" % paper["b"]], ["kappa0", "%.4f" % o["kappa0"], "%.4f" % paper["kappa0"]], ["nu", "%.3f" % o["nu"], "%.3f" % paper["nu"]],
            ["nu, 5% quantile of the re-estimates", "%.3f" % q(0.05), ""], ["nu, median of the re-estimates", "%.3f" % q(0.5), ""],
            ["nu, 95% quantile of the re-estimates", "%.3f" % q(0.95), ""]]
    rows += [["nu, k = %s alone" % C.budget_name(k), "%.3f" % v, ""] for k, v in o["nu_by_budget"].items()]
    f1 = SC.write_table(results, "constants_%s.csv" % o["gold"], ["constant", "value", "value in judgefolio/constants.py"], rows)
    lo = float(np.min(o["curve"]))
    f2 = SC.write_table(results, "prior_strength_curve_%s.csv" % o["gold"], ["nu", "total_loss", "total_loss_minus_minimum"],
                        [["%.6f" % x, "%.6f" % y, "%.6f" % (y - lo)] for x, y in zip(CAL.NU_GRID, o["curve"])])
    return f1, f2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="majority", choices=list(CONST.GOLD_STANDARDS) + ["both"])
    ap.add_argument("--data-dir", default=None, help="the data/ directory (default: ../data relative to code/)")
    ap.add_argument("--gold-dir", default=None,
                    help="directory with <task>.csv files (columns item_id, gold_majority, gold_expert) for the tasks whose gold labels are not in data/")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS, help="results directory (default: code/results)")
    ap.add_argument("--procs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)), help="number of processes")
    ap.add_argument("--summary-only", action="store_true", help="do not compute; summarize the result files that exist")
    a = ap.parse_args(); golds = CONST.GOLD_STANDARDS if a.gold == "both" else (a.gold,); out = []
    for gold in golds:
        if not a.summary_only:
            inputs = prepare(C.load_inputs(gold, a.data_dir, a.gold_dir))
            run(inputs, a.results, SC.task_names(inputs, "train"), a.procs)
        o = summarize(a.results, gold, a.data_dir); write_tables(a.results, o); out.append(o)
    print("Constants from %d training tasks (Table B.2); in brackets the 5%% and 95%% quantiles of nu re-estimated on 4/5 of the data sources" % out[0]["n_tasks"])
    print("  %-10s %8s %8s %8s  %-12s %s" % ("gold", "b", "kappa_0", "nu", "[5%, 95%]", "nu for each k alone: smallest, largest"))
    for o in out:
        v = list(o["nu_by_budget"].values())
        print("  %-10s %8.4f %8.2f %8.1f  [%.0f, %.0f]   %.0f, %.0f" % (o["gold"], o["b"], o["kappa0"], o["nu"], np.quantile(o["refits"], 0.05), np.quantile(o["refits"], 0.95), min(v), max(v)))
        p = CONST.calibrated(o["gold"])
        print("  %-10s %8.4f %8.2f %8.1f  (judgefolio/constants.py)" % ("", p["b"], p["kappa0"], p["nu"]))


if __name__ == "__main__":
    main()
