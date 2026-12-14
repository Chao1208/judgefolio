"""The correlation prior (Appendix D.3; Figures D.2 and D.3; Supplementary
Table S15).

Part 1, description. For every evaluated task: the average correlation matrix
of the same-family training tasks behind its prior, the constant-correlation
prior C_E of Eq. (6) built from it, and the realized correlation matrix of the
judge returns on the task itself (all its items; uses the gold labels, for
description only). Compared over the 435 off-diagonal entries
(supplement.correlation_description), and across tasks the prior level rho_E
against the realized average correlation.

Part 2, variants. JudgeFolio with C_E replaced by another matrix and nothing
else changed (the prior strength nu is not recalibrated), on the splits and
entropy selection of the main evaluation at the 10 budgets 0, 1, 2, 5, 10,
25, 50, 100, 200, full pool:
  JudgeFolio               C_E, as in the paper
  family_matrix            the average correlation matrix of same-family
                           training tasks itself (also with nu halved and
                           doubled: family_matrix_half_nu, family_matrix_double_nu)
  all_constant             constant correlation at the average level of all
                           training tasks of the pool T_0
  all_matrix               the average correlation matrix of all those tasks
  half                     half C_E, half family_matrix
  level_0, level_0.3, level_0.9   constant correlation at a fixed level
and, on training tasks only, two references that use all gold labels of the
task and are not available to any method:
  task_constant            constant correlation at the realized level of the task
  task_matrix              the realized correlation matrix of the task

Needs the gold labels of all 232 tasks (see run_evaluation.py). One file per
task, `results/correlation_prior/<gold>/<task>.npz`:
  sharpe, accuracy, n_eff   (splits, 10, variants) on the evaluation set
  variants                  names of the variants
  description               the quantities of DESCRIPTION
  C_family, C_task          (30, 30) matrices of part 1
  k, pool                   (splits, 10) labeled items; (splits,) pool sizes
An interrupted run can be restarted with the same command.

Summary (a task is averaged over the splits in which the budget fits, tasks
within a data source, then the median over data sources), under
`results/tables/`:
  correlation_prior_variants_<split>_<gold>.csv     variant minus JudgeFolio:
      paired differences of the Sharpe ratio and of the accuracy (pp) with
      family-clustered bootstrap 95% intervals
  correlation_prior_n_eff_<split>_<gold>.csv        median effective number of judges
  correlation_prior_description_<split>_<gold>.csv  part 1 across tasks
  correlation_prior_tasks_<split>_<gold>.csv        rho_E and the realized
      average correlation of each task (Figure D.2d)
  correlation_prior_matrices_<split>_<gold>.csv     the three matrices averaged
      over tasks, judges in the order Judge01 to Judge30 (Figure D.2a-c)

Examples (run from code/):
  python experiments/correlation_prior.py --gold-dir my_gold --split all --procs 8
  python experiments/correlation_prior.py --summary-only --split test
"""
import argparse

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import constants as CONST, methods as MT, metrics as MX, portfolio as PF, priors as JP, summary as SM, supplement as SP

ANALYSIS = "correlation_prior"
BUDGETS = list(C.COARSE_BUDGETS)
REFERENCE = "JudgeFolio"
# variant -> (matrix, factor on nu)
VARIANTS = {REFERENCE: ("prior", 1.0), "family_matrix": ("family_matrix", 1.0), "family_matrix_half_nu": ("family_matrix", 0.5),
            "family_matrix_double_nu": ("family_matrix", 2.0), "all_constant": ("all_constant", 1.0), "all_matrix": ("all_matrix", 1.0), "half": ("half", 1.0),
            "level_0": ("level_0", 1.0), "level_0.3": ("level_0.3", 1.0), "level_0.9": ("level_0.9", 1.0)}
ORACLE = {"task_constant": ("task_constant", 1.0), "task_matrix": ("task_matrix", 1.0)}      # training tasks only
DESCRIPTION = ["rho_E", "family_sd", "task_mean", "task_sd", "corr_family_task", "rmse_prior", "rmse_family", "rmse_level"]


def prepare(inputs):
    """Add what the analysis needs beyond common.load_inputs: the statistics
    of the training tasks (priors.task_statistics) and the tasks left out of
    the prior of each task (protocol.json)."""
    if "training_statistics" in inputs:
        return inputs
    stats = [JP.task_statistics(inputs["load"](r["task"])) for r in inputs["rows"] if r["split"] == "train"]
    return dict(inputs, training_statistics=stats, excluded=JP.load_protocol()["excluded"])


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None:
        return None
    prior, nu, kbar = s["priors"][task.name], s["nu"], task.kbar
    pool = JP.training_pool(s["training_statistics"], task.name, task.source_unit, s["excluded"].get(task.name, ()))
    CE = MT.prior_covariance_matrix(prior); C_family, C_all = SP.prior_correlation_matrices(task.family, pool); C_task = PF.correlation_matrix(task.R, task.M)
    mats = dict(SP.correlation_prior_variants(CE, C_family, C_all, C_task if task.split == "train" else None), prior=CE)
    VS = dict(VARIANTS, **(ORACLE if task.split == "train" else {}))
    sh = (len(splits), len(BUDGETS), len(VS)); S, A, E = (np.full(sh, np.nan) for _ in range(3)); KK = np.zeros(sh[:2], int)
    for i, r in enumerate(splits):
        ev = r["ev"]
        for j, k0 in enumerate(BUDGETS):
            k = SC.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k:
                continue
            seq = np.asarray(r["seq"][:k], int); X, M = task.R[seq], task.M[seq]
            W = np.vstack([SP.judgefolio_weights_with_correlation(X, M, prior, kbar, nu * f, mats[c]) for c, f in VS.values()])
            S[i, j], A[i, j], E[i, j] = MX.evaluate_weights(W, task.R[ev], task.M[ev], task.V[ev], task.y[ev], task.Kc)
    d = SP.correlation_description(C_family, CE, C_task)
    return dict(sharpe=S, accuracy=A, n_eff=E, variants=np.array(list(VS)), description=np.array([d[q] for q in DESCRIPTION]), C_family=C_family, C_task=C_task,
                k=KK, pool=np.array([r["pool"] for r in splits]))


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, prepare(inputs), results, names, procs, context, verbose)


def quartiles(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return dict(median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), min=float(v.min()), max=float(v.max()))


def summarize(results, split, gold="majority", data_dir=None):
    """Summary for one split: dict with
      variants                           names of the variants of the split
      pairs[variant][metric][budget]     paired_stat of variant minus JudgeFolio
                                         (metric 'sharpe' or 'accuracy' in pp)
      n_eff[variant][budget]             median over data sources
      description[quantity]              median, quartiles, and range across tasks
      level                              supplement.level_agreement
      tasks                              list of (task, rho_E, realized average correlation)
      matrices                           family, prior, task: means over tasks
      n_tasks, n_sources"""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); Z = res["Z"]; g = res["groups"]; VS = [str(v) for v in Z[0]["variants"]]
    assert all([str(v) for v in z["variants"]] == VS for z in Z)
    US, UA, UN = (SC.source_level(res, SC.task_level(res, q, every_split=False, scale=sc)) for q, sc in (("sharpe", 1.0), ("accuracy", 100.0), ("n_eff", 1.0)))
    i0 = VS.index(REFERENCE); D = np.array([z["description"] for z in Z]); qi = {q: j for j, q in enumerate(DESCRIPTION)}
    p = Z[0]["C_family"].shape[0]; CE = [SP.constant_correlation_matrix(p, z["description"][qi["rho_E"]]) for z in Z]
    return dict(n_tasks=len(Z), n_sources=res["nu"], variants=VS,
                pairs={m: dict(sharpe=SC.paired(US[:, :, i] - US[:, :, i0], g, BUDGETS), accuracy=SC.paired(UA[:, :, i] - UA[:, :, i0], g, BUDGETS))
                       for i, m in enumerate(VS) if m != REFERENCE},
                n_eff={m: SC.medians(UN[:, :, i], BUDGETS) for i, m in enumerate(VS)},
                description={q: quartiles(D[:, qi[q]]) for q in DESCRIPTION}, level=SP.level_agreement(D[:, qi["rho_E"]], D[:, qi["task_mean"]]),
                tasks=[(z["name"], float(z["description"][qi["rho_E"]]), float(z["description"][qi["task_mean"]])) for z in Z],
                matrices=dict(family=np.mean([z["C_family"] for z in Z], 0), prior=np.mean(CE, 0), task=np.mean([z["C_task"] for z in Z], 0)))


def write_tables(results, split, gold, o):
    tag = "%s_%s.csv" % (split, gold); rows = []
    for m, pm in o["pairs"].items():
        rows += SC.pair_rows(split, "%s - %s" % (m, REFERENCE), "sharpe", pm["sharpe"]) + SC.pair_rows(split, "%s - %s" % (m, REFERENCE), "accuracy", pm["accuracy"], "%.4f")
    files = [SC.write_table(results, "correlation_prior_variants_" + tag, SC.PAIR_HEAD, rows)]
    files.append(SC.write_table(results, "correlation_prior_n_eff_" + tag, ["variant", "budget", "n_eff_median"],
                                [[m, C.budget_name(k), "%.4f" % v[k]] for m, v in o["n_eff"].items() for k in BUDGETS]))
    rows = [[q] + ["%.6f" % o["description"][q][x] for x in ("median", "q25", "q75", "min", "max")] for q in DESCRIPTION]
    rows += [["spearman(rho_E, task_mean)", "%.6f" % o["level"]["spearman"], "", "", "", ""], ["median |task_mean - rho_E|", "%.6f" % o["level"]["median_abs_diff"], "", "", "", ""]]
    files.append(SC.write_table(results, "correlation_prior_description_" + tag, ["quantity", "median", "q25", "q75", "min", "max"], rows))
    files.append(SC.write_table(results, "correlation_prior_tasks_" + tag, ["task", "rho_E", "task_mean"], [[n, "%.6f" % a, "%.6f" % b] for n, a, b in o["tasks"]]))
    J = CONST.JUDGES
    files.append(SC.write_table(results, "correlation_prior_matrices_" + tag, ["matrix", "judge_row", "judge_column", "correlation"],
                                [[nm, J[i], J[j], "%.6f" % Mx[i, j]] for nm, Mx in o["matrices"].items() for i in range(len(Mx)) for j in range(len(Mx))]))
    return files


def show(split, gold, o):
    d = o["description"]
    print("%s set, %s labels: %d tasks, %d data sources" % (split, gold, o["n_tasks"], o["n_sources"]))
    print("  rho_E %.3f to %.3f, median %.3f; realized average correlation %.3f to %.3f, median %.3f; Spearman %+.2f, median absolute difference %.3f" % (
        d["rho_E"]["min"], d["rho_E"]["max"], d["rho_E"]["median"], d["task_mean"]["min"], d["task_mean"]["max"], d["task_mean"]["median"],
        o["level"]["spearman"], o["level"]["median_abs_diff"]))
    print("  %-26s" % "Sharpe, variant - JudgeFolio" + " ".join("%9s" % C.budget_name(k) for k in BUDGETS))
    for m, pm in o["pairs"].items():
        print("  %-26s" % m + " ".join("%9s" % ("%+.4f%s" % (pm["sharpe"][k]["median"], SC.star(pm["sharpe"][k]))) for k in BUDGETS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SC.arguments(ap)
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    a = ap.parse_args()
    if not a.summary_only:
        inputs = prepare(C.load_inputs(a.gold, a.data_dir, a.gold_dir))
        for split in SC.split_list(a.split):
            run(inputs, a.results, SC.task_names(inputs, split), a.procs)
    for split in SC.split_list(a.split):
        o = summarize(a.results, split, a.gold, a.data_dir); write_tables(a.results, split, a.gold, o); show(split, a.gold, o)


if __name__ == "__main__":
    main()
