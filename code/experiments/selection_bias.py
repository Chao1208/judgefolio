"""Bias from entropy-based selection (Appendix C.6; Figure C.7; Supplementary
Table S18).

The labeled items are those on which the judges disagree most, so the panel
is less accurate on them than on the task as a whole. This script measures
how far the level, the dispersion, and the correlation that JudgeFolio takes
from the labeled items are from their values on the held-out evaluation set,
and what removing one of these gaps does to the Sharpe ratio.

Splits and item selection are those of the main evaluation; the 10 budgets
are 0, 1, 2, 5, 10, 25, 50, 100, 200, and the full pool. For every task,
split, and budget, under entropy-based and under random selection:
  quantities (supplement.BIAS_QUANTITIES): the panel average of the excess
    returns on the labeled items, of the posterior mean, and on the evaluation
    set; the prior level m0; the cross-sectional standard deviation of the
    posterior mean and of the judges' mean excess returns on the evaluation
    set; the correlation across judges between the labeled-item means and the
    evaluation-set means; the average correlation of judge returns on the
    labeled items, in the combined covariance, and on the evaluation set
  weights (COLUMNS):
    JudgeFolio                 as in the paper, entropy-based selection
    level_eval                 level of the posterior mean set to its value on
                               the evaluation set (uses the gold labels of the
                               evaluation set: not a feasible method, it only
                               measures the effect of the level)
    level_prior                level kept at the prior value m0
    random                     JudgeFolio under random selection
    random_level_eval          level_eval under random selection
    mean_entropy_cov_random    posterior mean from the entropy-selected items,
                               Ledoit-Wolf covariance from the randomly
                               selected items (needs 2k labels: decomposition only)
    mean_random_cov_entropy    the reverse
At k = 0 and at the full pool the two selections coincide.

Needs the gold labels of all 232 tasks (see run_evaluation.py). One file per
task, `results/selection_bias/<gold>/<task>.npz`:
  sharpe, n_eff   (splits, 10, 7) on the evaluation set, columns as COLUMNS
  quantities      (splits, 10, 2, 10): selection (entropy, random) by quantity
  k, pool         (splits, 10) labeled items; (splits,) pool sizes
An interrupted run can be restarted with the same command.

Summary (a task is averaged over the splits in which the budget fits, tasks
within a data source, then the median over data sources), under
`results/tables/`:
  selection_bias_quantities_<split>_<gold>.csv   medians of the quantities
      and of the effective number of judges
  selection_bias_differences_<split>_<gold>.csv  paired differences with
      family-clustered bootstrap 95% intervals: level gaps to the evaluation
      set (percentage points), entropy minus random for the correlation with
      the evaluation-set means, and the Sharpe differences of COMPARISONS

Examples (run from code/):
  python experiments/selection_bias.py --gold-dir my_gold --split all --procs 8
  python experiments/selection_bias.py --summary-only --split test
"""
import argparse

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import constants as CONST, metrics as MX, portfolio as PF, summary as SM, supplement as SP

ANALYSIS = "selection_bias"
BUDGETS = list(C.COARSE_BUDGETS)
SELECTIONS = ["entropy", "random"]
QUANTITIES = list(SP.BIAS_QUANTITIES)
COLUMNS = ["JudgeFolio", "level_eval", "level_prior", "random", "random_level_eval", "mean_entropy_cov_random", "mean_random_cov_entropy"]
# Sharpe paired differences (first minus second)
COMPARISONS = [("level_eval", "JudgeFolio"), ("level_prior", "JudgeFolio"), ("mean_entropy_cov_random", "JudgeFolio"), ("mean_random_cov_entropy", "JudgeFolio"),
               ("JudgeFolio", "random"), ("mean_entropy_cov_random", "random"), ("mean_random_cov_entropy", "random"), ("random_level_eval", "random")]
# level gaps to the evaluation set, in percentage points: (name, selection, quantity)
LEVEL_GAPS = [("labeled items - evaluation set", s, "level_labeled") for s in SELECTIONS] + [("posterior mean - evaluation set", s, "level_posterior") for s in SELECTIONS] \
    + [("prior level - evaluation set", "entropy", "level_prior")]
N_EFF_COLUMNS = ["JudgeFolio", "level_eval", "level_prior", "mean_entropy_cov_random", "random"]


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None:
        return None
    prior, nu, kbar = s["priors"][task.name], s["nu"], task.kbar; R_, M_ = task.R, task.M
    sh = (len(splits), len(BUDGETS)); S, E = (np.full(sh + (len(COLUMNS),), np.nan) for _ in range(2)); KK = np.zeros(sh, int)
    Q = np.full(sh + (2, len(QUANTITIES)), np.nan)
    for i, r in enumerate(splits):
        ev = r["ev"]; R, Mv = R_[ev], M_[ev]; mu_ev = PF.masked_mean(R, Mv)[0]; rho_ev = PF.mean_offdiag(SP.sample_correlation(R, Mv))
        for j, k0 in enumerate(BUDGETS):
            k = SC.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k:
                continue
            se = np.asarray(r["seq"][:k], int); We, Q[i, j, 0], mue, sde = SP.selection_bias_cell(R_[se], M_[se], prior, kbar, nu, mu_ev, rho_ev)
            if k == 0 or k == r["pool"]:
                Wr, Q[i, j, 1] = We[:2], Q[i, j, 0]; Wx = np.vstack([We[0], We[0]])
            else:
                sr = np.asarray(r["rseq"][:k], int); Wr, Q[i, j, 1], mur, sdr = SP.selection_bias_cell(R_[sr], M_[sr], prior, kbar, nu, mu_ev, rho_ev, prior_level=False)
                Wx = np.vstack([SP.crossed_weights(mue, sde, R_[sr], M_[sr], prior, nu), SP.crossed_weights(mur, sdr, R_[se], M_[se], prior, nu)])
            S[i, j], _, E[i, j] = MX.evaluate_weights(np.vstack([We, Wr, Wx]), R, Mv, task.V[ev], task.y[ev], task.Kc)
    return dict(sharpe=S, n_eff=E, quantities=Q, k=KK, pool=np.array([r["pool"] for r in splits]))


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


def summarize(results, split, gold="majority", data_dir=None):
    """Summary for one split: dict with
      quantity[selection][name][budget]   median over data sources
      gap[(name, selection)][budget]      paired_stat of a level gap (pp)
      ic_entropy_minus_random[budget]     paired_stat
      pairs[(first, second)][budget]      paired_stat of the Sharpe difference
      n_eff[column][budget]               median over data sources
      n_tasks, n_sources, groups, US (sources, budgets, columns)"""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); g = res["groups"]
    US, UN, UQ = (SC.source_level(res, SC.task_level(res, q, every_split=False)) for q in ("sharpe", "n_eff", "quantities"))
    qi = {x: j for j, x in enumerate(QUANTITIES)}; ci = {x: j for j, x in enumerate(COLUMNS)}; si = {x: j for j, x in enumerate(SELECTIONS)}
    return dict(n_tasks=len(res["names"]), n_sources=res["nu"], groups=g, US=US,
                quantity={s: {x: SC.medians(UQ[:, :, si[s], qi[x]], BUDGETS) for x in QUANTITIES} for s in SELECTIONS},
                gap={(nm, s): SC.paired(100 * (UQ[:, :, si[s], qi[x]] - UQ[:, :, si[s], qi["level_eval"]]), g, BUDGETS) for nm, s, x in LEVEL_GAPS},
                ic_entropy_minus_random=SC.paired(UQ[:, :, 0, qi["ic_labeled"]] - UQ[:, :, 1, qi["ic_labeled"]], g, BUDGETS),
                pairs={(a, b): SC.paired(US[:, :, ci[a]] - US[:, :, ci[b]], g, BUDGETS) for a, b in COMPARISONS},
                n_eff={m: SC.medians(UN[:, :, ci[m]], BUDGETS) for m in N_EFF_COLUMNS})


def write_tables(results, split, gold, o):
    f = lambda v: "" if v is None else "%.6f" % v
    rows = [[s, x, C.budget_name(k), f(o["quantity"][s][x][k])] for s in SELECTIONS for x in QUANTITIES for k in BUDGETS]
    rows += [["", "n_eff: " + m, C.budget_name(k), f(o["n_eff"][m][k])] for m in N_EFF_COLUMNS for k in BUDGETS]
    f1 = SC.write_table(results, "selection_bias_quantities_%s_%s.csv" % (split, gold), ["selection", "quantity", "budget", "median"], rows)
    rows = []
    for (nm, s), st in o["gap"].items():
        rows += SC.pair_rows(split, "%s (%s selection)" % (nm, s), "level_pp", st, "%.4f")
    rows += SC.pair_rows(split, "labeled-item means vs evaluation-set means: entropy - random", "correlation", o["ic_entropy_minus_random"])
    for (a, b), st in o["pairs"].items():
        rows += SC.pair_rows(split, "%s - %s" % (a, b), "sharpe", st)
    f2 = SC.write_table(results, "selection_bias_differences_%s_%s.csv" % (split, gold), SC.PAIR_HEAD, rows)
    return f1, f2


def show(split, gold, o):
    print("%s set, %s labels: %d tasks, %d data sources" % (split, gold, o["n_tasks"], o["n_sources"]))
    line = lambda name, st, fmt: print("  %-58s" % name[:58] + " ".join("%9s" % ("-" if st[k] is None else (fmt % st[k]["median"]) + SC.star(st[k])) for k in BUDGETS))
    print("  %-58s" % "median over data sources (* = interval excludes 0)" + " ".join("%9s" % C.budget_name(k) for k in BUDGETS))
    for (nm, s), st in o["gap"].items():
        line("%s, %s (pp)" % (nm, s), st, "%+.1f")
    for (a, b), st in o["pairs"].items():
        line("Sharpe: %s - %s" % (a, b), st, "%+.4f")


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
        o = summarize(a.results, split, a.gold, a.data_dir); write_tables(a.results, split, a.gold, o); show(split, a.gold, o)


if __name__ == "__main__":
    main()
