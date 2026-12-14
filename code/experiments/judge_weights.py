"""Weights that one-coin, JudgeFolio-1, and JudgeFolio give to each of the 30
judges (Appendix C.8, "Who receives the weight"; Figure C.10).

Splits and item selection are those of the main evaluation (entropy
selection). For every task, split, and budget (0, 1, 2, 5, 10, 25, 50, 100,
200, full pool) the weights of the three methods are computed from the
labeled items; in addition, on the held-out evaluation set, the mean excess
return of each judge (its skill) and its average correlation with the returns
of the other 29 judges are recorded. Both need the gold labels of the
evaluation set and are used for description only.

Needs the gold labels of all 232 tasks (see run_evaluation.py). One file per
task, `results/judge_weights/<gold>/<task>.npz`:
  weights        (10, 3, 30) mean over the splits; methods in the order of METHODS
  skill, corr    (30,) mean over the splits
  sharpe, n_eff  (splits, 10, 3) on the evaluation set
  k, pool        (splits, 10) labeled items; (splits,) pool sizes
An interrupted run can be restarted with the same command.

Summary (tasks are averaged within a data source and then over data sources;
weights are shares, so the averages still sum to 1), under `results/tables/`:
  judge_weights_<split>_<gold>.csv
      one row per budget, method, and judge: weight, skill, corr
  judge_weight_statistics_<split>_<gold>.csv
      one row per budget and method: sum of the five largest weights, largest
      weight in equal-weight shares, number of judges below half of the
      equal-weight share, coefficients of the regression of the weight (in
      equal-weight shares) on standardized skill and standardized
      correlation, median over data sources of the effective number of judges
With 100 labeled items these are the numbers of Appendix C.8 and the data of
Figure C.10 (plot_supplementary.py).

Examples (run from code/):
  python experiments/judge_weights.py --gold-dir my_gold --split test
  python experiments/judge_weights.py --summary-only --split test
"""
import argparse
import warnings

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import baselines as BL, constants as CONST, evaluate as JE, methods as MT, metrics as MX, portfolio as PF, summary as SM, supplement as SP

ANALYSIS = "judge_weights"
METHODS = ["One-coin", "JudgeFolio-1", "JudgeFolio"]
BUDGETS = list(C.COARSE_BUDGETS)
STATISTICS = ["top5", "max_share", "n_below_half", "per_sd_skill", "per_sd_corr"]


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None:
        return None
    prior, nu, p = s["priors"][task.name], s["nu"], task.n_judges; oc0 = JE.unsupervised_onecoin(task)
    sh = (len(splits), len(BUDGETS)); W = np.full(sh + (len(METHODS), p), np.nan); S, E = (np.full(sh + (len(METHODS),), np.nan) for _ in range(2))
    KK = np.zeros(sh, int); MU, RC = np.full((len(splits), p), np.nan), np.full((len(splits), p), np.nan)
    for i, r in enumerate(splits):
        ev = r["ev"]; R, Mv = task.R[ev], task.M[ev]
        MU[i] = PF.masked_mean(R, Mv)[0]; RC[i] = SP.mean_correlation_with_others(SP.sample_correlation(R, Mv))
        for j, k0 in enumerate(BUDGETS):
            k = SC.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k:
                continue
            seq = np.asarray(r["seq"][:k], int); X, M = task.R[seq], task.M[seq]; V, y = task.V[seq], task.y[seq]
            oc = BL.onecoin_weights(*MT.correct_counts(V, y), task.kbar) if k > 0 else oc0
            zS, lam, _ = MT.labeled_evidence(V, y, task.Kc)
            W[i, j] = np.vstack([oc, MT.judgefolio1_weights(X, M, prior, zS, lam)[0], MT.judgefolio_weights(X, M, prior, task.kbar, nu)[0]])
            S[i, j], _, E[i, j] = MX.evaluate_weights(W[i, j], R, Mv, task.V[ev], task.y[ev], task.Kc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dict(weights=np.nanmean(W, 0), skill=np.nanmean(MU, 0), corr=np.nanmean(RC, 0), sharpe=S, n_eff=E, k=KK, pool=np.array([r["pool"] for r in splits]))


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


def summarize(results, split, gold="majority", data_dir=None):
    """Average weights and their description for one split: dict with
      weights (10, 3, 30), skill (30,), corr (30,)   means over data sources
      statistics[method][budget]   supplement.weight_statistics
      n_eff[method][budget]        median over data sources
      n_tasks, n_sources"""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); Z = res["Z"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        um = lambda A: np.nanmean(SM.to_units(np.asarray(A, float), res["ui"], res["nu"]), 0)
        W = um(np.array([z["weights"] for z in Z])); mu = um(np.array([z["skill"] for z in Z])); rc = um(np.array([z["corr"] for z in Z]))
    NE = SC.source_level(res, SC.task_level(res, "n_eff", every_split=False))
    return dict(n_tasks=len(Z), n_sources=res["nu"], weights=W, skill=mu, corr=rc,
                statistics={m: {k: SP.weight_statistics(W[j, i], mu, rc) for j, k in enumerate(BUDGETS)} for i, m in enumerate(METHODS)},
                n_eff={m: {k: SM.nanmedian(NE[:, j, i]) for j, k in enumerate(BUDGETS)} for i, m in enumerate(METHODS)})


def write_tables(results, split, gold, o):
    rows = [[C.budget_name(k), m, CONST.JUDGES[q], "%.6f" % o["weights"][j, i, q], "%.6f" % o["skill"][q], "%.6f" % o["corr"][q]]
            for j, k in enumerate(BUDGETS) for i, m in enumerate(METHODS) for q in range(len(o["skill"]))]
    f1 = SC.write_table(results, "judge_weights_%s_%s.csv" % (split, gold), ["budget", "method", "judge", "weight", "skill", "corr"], rows)
    rows = []
    for k in BUDGETS:
        for m in METHODS:
            st = o["statistics"][m][k]
            rows.append([C.budget_name(k), m] + [st[q] if q == "n_below_half" else "%.6f" % st[q] for q in STATISTICS] + ["%.6f" % o["n_eff"][m][k]])
    f2 = SC.write_table(results, "judge_weight_statistics_%s_%s.csv" % (split, gold), ["budget", "method"] + STATISTICS + ["n_eff_median"], rows)
    return f1, f2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SC.arguments(ap, default_split="test")
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    a = ap.parse_args()
    if not a.summary_only:
        inputs = C.load_inputs(a.gold, a.data_dir, a.gold_dir)
        for split in SC.split_list(a.split):
            run(inputs, a.results, SC.task_names(inputs, split), a.procs)
    for split in SC.split_list(a.split):
        o = summarize(a.results, split, a.gold, a.data_dir); write_tables(a.results, split, a.gold, o)
        print("%s set, %s labels: %d tasks, %d data sources; 100 labeled items" % (split, a.gold, o["n_tasks"], o["n_sources"]))
        print("  %-13s %7s %10s %13s %13s %12s %6s" % ("", "top 5", "max share", "below half", "per sd skill", "per sd corr", "n_eff"))
        for m in METHODS:
            st = o["statistics"][m][100]
            print("  %-13s %6.1f%% %10.2f %13d %+13.2f %+12.2f %6.1f" % (m, 100 * st["top5"], st["max_share"], st["n_below_half"], st["per_sd_skill"], st["per_sd_corr"], o["n_eff"][m][100]))


if __name__ == "__main__":
    main()
