"""The numbers of the supplementary analyses of the appendix, recomputed from
the result files and listed next to the values printed in the paper.

Covered: the numerical checks and the calibration of the tilt strength
(Appendices B.1 to B.3), the bias from entropy-based selection (Appendix
C.6), the judge weights (Appendix C.8), the comparison with MinCq (Appendix
C.11, Table C.11), the correlation prior (Appendix D.3), and Dawid-Skene with
item posteriors (Appendix G.4).

The values of the paper come from all 232 tasks and from priors trained on
all 197 training tasks. Needs the results of (human-majority labels unless
stated; <dir> holds the gold labels that are not in data/)
  python experiments/run_evaluation.py --gold-dir <dir> --split all --selection both
  python experiments/numerical_checks.py --gold-dir <dir>
  python experiments/tilt_strength_calibration.py --gold-dir <dir> --gold both
  python experiments/selection_bias.py --gold-dir <dir>
  python experiments/judge_weights.py --gold-dir <dir>
  python experiments/mincq_comparison.py --gold-dir <dir>
  python experiments/correlation_prior.py --gold-dir <dir>
  python experiments/dawid_skene_posterior.py --gold-dir <dir>
A section whose result files are missing is skipped. Writes
`results/tables/supplementary_numbers.csv`.
"""
import argparse
import csv
import os

import numpy as np

import common as C
import correlation_prior as CP
import dawid_skene_posterior as DP
import judge_weights as JW
import mincq_comparison as MC
import numerical_checks as NC
import selection_bias as SB
import supplement_common as SC
import tilt_strength_calibration as TS
from judgefolio import constants as CONST, summary as SM, supplement as SP

FULL = CONST.FULL_POOL
F4, F2, F1 = "%+.4f", "%+.2f", "%+.1f"


def bn(ks):
    return ", ".join(C.budget_name(k) for k in ks) if ks else "none"


def med(st, k):
    return st[k]["median"]


def ci(s, f):
    return "[%s, %s]" % (f % s["ci"][0], f % s["ci"][1])


def span(v, f):
    return "%s to %s" % (f % min(v), f % max(v))


def most(st, ks, f="%.4f"):
    """Largest absolute median over the budgets ks."""
    return f % max(abs(med(st, k)) for k in ks)


def sig(st, sign, ks=None):
    return SC.significant_budgets(st, sign, ks)


def cells(st, ks, f):
    return " ".join((f % med(st, k)) + SC.star(st[k]) for k in ks)


# ---------------- Appendices B.1 to B.3 ----------------
def checks(add, results, random_check=None):
    c = random_check or SP.closed_form_check()
    add("App. B.1", "random instances; instances with truncated judges", "2,520; 2,504", "%s; %s" % (format(c["n_instances"], ","), format(c["n_with_truncation"], ",")))
    add("App. B.1", "largest absolute difference of the weights between the numerical solution and the closed form (rounding error; the last digit depends on the platform)",
        "6.7e-14", "%.1e" % c["max_abs_diff_weights"])
    s = {sp: NC.summarize(results, sp) for sp in ("train", "test")}
    add("App. B.1", "JudgeFolio at the no-prior limit against JudgeFolio (no prior): largest absolute Sharpe difference over all tasks, training and test sets", "0",
        "%g" % max(s[sp][q] for sp in s for q in ("max_abs_diff_cells", "max_abs_diff_tasks")))
    n = {sp: {k: v for k, v in s[sp]["nonpositive"].items() if v[0]} for sp in s}; t = n["train"].get(FULL, (0, 0, []))
    add("App. B.3", "training set: cells with a nonpositive level m at the full pool, of all cells there; tasks involved; cells at other budgets", "23 of 3,940; 2; 0",
        "%d of %s; %d; %d" % (t[0], format(s["train"]["nonpositive"][FULL][1], ","), len(t[2]), sum(v[0] for k, v in n["train"].items() if k != FULL)))
    add("App. B.3", "test set: cells with a nonpositive level m", "0", "%d" % sum(v[0] for v in n["test"].values()))


def calibration(add, results):
    o = TS.calibration(results, "majority")
    add("App. B.2", "training tasks / families behind the calibration", "197 / 23", "%d / %d" % (o["n_tasks"], o["n_families"]))
    add("App. B.2", "selected rule; its criterion; criterion of the next candidate", "linear(1,4,0); 0.0602; 0.0585",
        "%s; %.4f; %.4f" % (o["selected"], o["criterion"][o["selected"]], o["criterion"][o["next_best"]]))
    lofo = ["%d of %d" % (o["leave_one_family_out"].get(TS.SELECTED, 0), o["n_families"])]
    try:
        e = TS.calibration(results, "expert")
        add("App. B.2", "rule selected under expert labels", "linear(1,4,0)", e["selected"]); lofo.append("%d of %d" % (e["leave_one_family_out"].get(TS.SELECTED, 0), e["n_families"]))
    except C.MissingResults:
        print("(no tilt-strength results under expert labels: those rows are skipped)")
    add("App. B.2", "leave-one-family-out calibrations that select the same rule: human-majority%s" % ("; expert labels" if len(lofo) > 1 else ""),
        "; ".join(["23 of 23"] * len(lofo)), "; ".join(lofo))
    lc = o["larger_caps"]
    add("App. B.2", "criterion with caps 5, 6, 8", "0.0613, 0.0621, 0.0633", ", ".join("%.4f" % v["criterion"] for v in lc.values()))
    add("App. B.2", "intervals of the increase of the criterion with caps 5, 6, 8", "[+0.00002, +0.00114], [-0.00001, +0.00197], [-0.00009, +0.00310]",
        ", ".join("[%+.5f, %+.5f]" % tuple(v["increase_ci"]) for v in lc.values()))
    st = o["cap8_minus_selected"]; sg = sig(st, 1)
    add("App. B.2", "cap 8 minus cap 4 over training data sources: number of data sources; budgets with a significant increase; range of the median there",
        "138; 20, 25, 30, 50, 100, 200, full; 0.0007 to 0.0026", "%d; %s; %s" % (o["n_sources"], bn(sg), span([med(st, k) for k in sg], "%.4f") if sg else "n/a"))
    r = TS.realized(results, "test")
    add("App. B.2", "realized lambda_psi on the test set, median over data sources: k = 0, 1; k = 10; k = 100", "1, 1; 2.66; 3.98",
        "%g, %g; %.2f; %.2f" % (r[0]["median"], r[1]["median"], r[10]["median"], r[100]["median"]))


# ---------------- Appendix C.6 ----------------
def selection_bias(add, results):
    o = SB.summarize(results, "test"); t = SB.summarize(results, "train"); KA = SB.BUDGETS; mid = [k for k in KA if k not in (0, FULL)]
    g = lambda x, nm, s: x["gap"][(nm, s)]; q = lambda x, s, nm, k: x["quantity"][s][nm][k]
    lab, post, pri = "labeled items - evaluation set", "posterior mean - evaluation set", "prior level - evaluation set"
    k25 = [1, 2, 5, 10, 25]; k50 = [k for k in KA if k != FULL and k <= 50]; k2_50 = [2, 5, 10, 25, 50]
    add("App. C.6", "panel average on the labeled items below the evaluation set, k = 1 to 25 (pp)", "33.0 to 35.3", span([-med(g(o, lab, "entropy"), k) for k in k25], "%.1f"))
    st = g(o, lab, "random")
    add("App. C.6", "the same under random selection, absolute difference (pp); budgets with a significant difference", "0.2 to 1.8; none",
        "%s; %s" % (span([abs(med(st, k)) for k in k25], "%.1f"), bn(sig(st, 1, k25) + sig(st, -1, k25))))
    st = g(o, post, "entropy")
    add("App. C.6", "panel average of the posterior mean below the evaluation set at k = 0, 10, 100 (pp); absolute difference at the full pool", "4.1, 9.3, 17.9; 0.2",
        "%s; %.1f" % (", ".join("%.1f" % -med(st, k) for k in (0, 10, 100)), abs(med(st, FULL))))
    add("App. C.6", "training set: absolute difference between the prior level and the evaluation set (pp); posterior mean below the evaluation set at k = 100 (pp)", "0.1; 16.8",
        "%.1f; %.1f" % (abs(med(g(t, pri, "entropy"), 0)), -med(g(t, post, "entropy"), 100)))
    add("App. C.6", "average correlation on the labeled items for k <= 10 (entropy selection); on the evaluation set; on the labeled items at k = 10 (random selection)",
        "-0.02 to -0.01; 0.63; 0.50", "%s; %.2f; %.2f" % (span([q(o, "entropy", "rho_labeled", k) for k in (2, 5, 10)], "%.2f"), q(o, "entropy", "rho_eval", 10), q(o, "random", "rho_labeled", 10)))
    add("App. C.6", "average correlation of the combined covariance across budgets", "0.54 to 0.60", span([q(o, "entropy", "rho_combined", k) for k in KA], "%.2f"))
    P, PT = o["pairs"], t["pairs"]; st = P[("level_eval", "JudgeFolio")]
    add("App. C.6", "level set to its evaluation-set value minus JudgeFolio (Sharpe): largest absolute median for k <= 50; k = 100 with interval; lower end; k = 200",
        "0.0002; +0.0027 [+0.0000, +0.0073]; +0.00001; +0.0029", "%s; %s %s; %+.5f; %s" % (most(st, k50), F4 % med(st, 100), ci(st[100], F4), st[100]["ci"][0], F4 % med(st, 200)))
    add("App. C.6", "the same: significant budgets on the test set", "100", bn(sig(st, 1) + sig(st, -1)))
    st = PT[("level_eval", "JudgeFolio")]
    add("App. C.6", "the same on the training set: largest absolute median; significant budgets", "0.0004; none", "%s; %s" % (most(st, KA), bn(sig(st, 1) + sig(st, -1))))
    a, b = P[("level_prior", "JudgeFolio")], PT[("level_prior", "JudgeFolio")]
    add("App. C.6", "level kept at the prior value minus JudgeFolio: largest absolute median over both sets; significant budgets on the test set; on the training set",
        "0.0011; none; none", "%.4f; %s; %s" % (max(abs(med(x, k)) for x in (a, b) for k in KA), bn(sig(a, 1) + sig(a, -1)), bn(sig(b, 1) + sig(b, -1))))
    ne = o["n_eff"]
    add("App. C.6", "effective number of judges at k = 100: JudgeFolio; level set to its evaluation-set value; random selection; JudgeFolio at the full pool", "6.1; 7.1; 10.2; 7.9",
        "%.1f; %.1f; %.1f; %.1f" % (ne["JudgeFolio"][100], ne["level_eval"][100], ne["random"][100], ne["JudgeFolio"][FULL]))
    st = P[("mean_entropy_cov_random", "JudgeFolio")]; sg = sig(st, 1, k50)
    add("App. C.6", "covariance from randomly selected items minus JudgeFolio: largest absolute median for k <= 50; budgets (k <= 50) with a significant increase and the medians there",
        "0.0008; 5, 10; +0.0004, +0.0005", "%s; %s; %s" % (most(st, k50), bn(sg), ", ".join(F4 % med(st, k) for k in sg)))
    add("App. C.6", "the same at k = 100 and 200; significantly lower there", "-0.0038, -0.0055; 100, 200", "%s; %s" % (", ".join(F4 % med(st, k) for k in (100, 200)), bn(sig(st, -1, [100, 200]))))
    st = PT[("mean_entropy_cov_random", "JudgeFolio")]
    add("App. C.6", "the same on the training set: of k = 100 and 200, significantly lower at", "200", bn(sig(st, -1, [100, 200])))
    add("App. C.6", "JudgeFolio, entropy-based minus random selection, k = 2 to 50", "0.0114 to 0.0229", span([med(P[("JudgeFolio", "random")], k) for k in k2_50], "%.4f"))
    add("App. C.6", "mean from entropy-selected and covariance from randomly selected items, minus random selection, k = 2 to 50", "0.0119 to 0.0217",
        span([med(P[("mean_entropy_cov_random", "random")], k) for k in k2_50], "%.4f"))
    add("App. C.6", "mean from randomly selected and covariance from entropy-selected items, below random selection by, k = 2 to 50", "0.0000 to 0.0021",
        span([-med(P[("mean_random_cov_entropy", "random")], k) for k in k2_50], "%.4f"))
    ic, ict = o["ic_entropy_minus_random"], t["ic_entropy_minus_random"]
    add("App. C.6", "correlation of labeled-item accuracy with evaluation-set accuracy: budgets where entropy selection is significantly higher (test set); values at k = 10",
        "2, 5, 10, 25, 50, 100, 200; 0.46 against 0.29", "%s; %.2f against %.2f" % (bn(sig(ic, 1, mid)), q(o, "entropy", "ic_labeled", 10), q(o, "random", "ic_labeled", 10)))
    add("App. C.6", "the same on the training set: significantly lower at; significant budgets among k = 5 to 100", "1, 2; none",
        "%s; %s" % (bn(sig(ict, -1, mid)), bn([k for k in (5, 10, 25, 50, 100) if SM.significance(ict[k])])))
    worst = max(abs(med(P[c], k)) for c in (("level_eval", "JudgeFolio"), ("level_prior", "JudgeFolio"), ("mean_entropy_cov_random", "JudgeFolio")) for k in KA)
    add("App. C.6", "largest absolute Sharpe change from replacing one of the biased quantities", "0.0055", "%.4f" % worst)


# ---------------- Appendix C.8 ----------------
def judge_weights(add, results):
    o = JW.summarize(results, "test"); st = lambda m: o["statistics"][m][100]; oc, jf = st("One-coin"), st("JudgeFolio")
    add("App. C.8", "100 labeled items, one-coin: sum of the five largest weights; largest weight in equal-weight shares", "22%; 1.5", "%.0f%%; %.1f" % (100 * oc["top5"], oc["max_share"]))
    add("App. C.8", "JudgeFolio: sum of the five largest weights; largest weight in equal-weight shares; judges below half of the equal-weight share", "32%; 2.6; 6",
        "%.0f%%; %.1f; %d" % (100 * jf["top5"], jf["max_share"], jf["n_below_half"]))
    add("App. C.8", "equal-weight shares per standard deviation of skill: JudgeFolio; one-coin", "0.44; 0.17", "%.2f; %.2f" % (jf["per_sd_skill"], oc["per_sd_skill"]))
    add("App. C.8", "equal-weight shares per standard deviation of correlation: JudgeFolio; one-coin", "-0.38; -0.11", "%.2f; %.2f" % (jf["per_sd_corr"], oc["per_sd_corr"]))
    jf1 = st("JudgeFolio-1"); between = lambda q: min(oc[q], jf[q]) <= jf1[q] <= max(oc[q], jf[q])
    add("App. C.8", "JudgeFolio-1 lies between one-coin and JudgeFolio in these five quantities", "yes", "yes" if all(between(q) for q in JW.STATISTICS) else "no")


# ---------------- Appendix C.11 ----------------
def mincq(add, results):
    arr = MC.source_arrays(results, "train"); fr = MC.select_fraction(arr)
    o = MC.summarize(results, "test", fractions=fr); t = MC.summarize(results, "train", fractions=fr); KB = MC.BUDGETS; ks = [k for k in C.COARSE_BUDGETS if k != 0]
    add("App. C.11", "binary training tasks / data sources; binary test tasks / data sources", "81 / 61; 15 / 15", "%d / %d; %d / %d" % (t["n_tasks"], t["n_sources"], o["n_tasks"], o["n_sources"]))
    table = {"entropy": ["+0.9336* +0.8493* +0.8226* +0.8226* +0.9072* +0.4966* +0.1895* +0.0502* +0.0340*", "+0.9309* +0.8987* +0.8567* +0.8403* +0.9378* +0.4905* +0.1831* +0.0429* +0.0068",
                         "+0.9655* +0.9215* +0.8057* +0.8168* +0.8808* +0.4628* +0.2086* +0.0538* +0.0290*", "+0.9655* +0.9215* +0.8100* +0.8342* +0.9312* +0.4931* +0.1836* +0.0134 -0.0348",
                         "-0.8322* -0.8360* -0.7933* -0.6117* -0.7212* -0.3571* -0.1262* +0.0240 +0.0459", "+0.0039* +0.0055* +0.0033* +0.0133* +0.0373* +0.0398* +0.0653* +0.0651* +0.0697*"],
             "random": ["+0.3001* +0.1638* +0.0769* +0.0766* +0.1138* +0.1674* +0.1400* +0.0882* +0.0340*", "+0.3074* +0.1792* +0.0997* +0.0760* +0.1076* +0.1285* +0.1010* +0.0500* +0.0068",
                        "+0.2824* +0.1530* +0.0854* +0.0550* +0.0900* +0.1500* +0.1138* +0.0795* +0.0290*", "+0.2824* +0.1530* +0.0835* +0.0714* +0.0979* +0.1115* +0.0466* +0.0197 -0.0348",
                        "-0.2723* -0.1524* -0.0757* -0.0730* -0.0996* -0.1099* -0.0404 -0.0138 +0.0459", "+0.0011 +0.0011 +0.0092 +0.0111* +0.0219* +0.0326* +0.0526* +0.0631* +0.0697*"]}
    for sel in MC.SELECTIONS:
        for (a, b), paper in zip(MC.COMPARISONS[:6], table[sel]):
            add("Table C.11", "%s selection, %s - %s, k = 1, 2, 5, 10, 25, 50, 100, 200, full" % (sel, a, b), paper, cells(o["pairs"][sel][(a, b)]["sharpe"], ks, F4))
    S = lambda x, sel, a, b, q="sharpe": x["pairs"][sel][(a, b)][q]; n = lambda st, sign=1: len(sig(st, sign, KB))
    e = S(o, "entropy", MC.JF1, MC.MINCQ)
    add("App. C.11", "entropy selection: budgets (of 18) significantly above MinCq, JudgeFolio / JudgeFolio-1 / JudgeFolio (no prior); JudgeFolio-1 at the full pool",
        "18 / 17 / 18; +0.0068 [-0.0004, +0.0454]", "%s; %s %s" % (" / ".join(str(n(S(o, "entropy", m, MC.MINCQ))) for m in (MC.JF, MC.JF1, MC.JF0)), F4 % med(e, FULL), ci(e[FULL], F4)))
    st = S(o, "entropy", MC.MINCQ, MC.EQ); lo = sig(st, -1, KB)
    add("App. C.11", "entropy selection: budgets where MinCq is significantly below equal weights (number; first to last)", "16; 1 to 100", "%d; %s to %s" % (len(lo), C.budget_name(lo[0]), C.budget_name(lo[-1])))
    m = o["median"]["entropy"]
    add("App. C.11", "median Sharpe of MinCq at k = 1 and 100; of equal weights; average number of judges with a negative weight at k = 25", "0.0992, 0.8471; 1.0748; 14.5",
        "%.4f, %.4f; %.4f; %.1f" % (m[MC.MINCQ]["sharpe"][1], m[MC.MINCQ]["sharpe"][100], m[MC.EQ]["sharpe"][100], o["n_negative"]["entropy"][25]))
    st = S(o, "random", MC.MINCQ, MC.EQ); lo = sig(st, -1, KB)
    add("App. C.11", "random selection: budgets where MinCq is significantly below equal weights (number; last); below by, at k = 1 and 25", "15; 50; 0.2723, 0.0996",
        "%d; %s; %.4f, %.4f" % (len(lo), C.budget_name(lo[-1]), -med(st, 1), -med(st, 25)))
    add("App. C.11", "random selection: budgets significantly above MinCq, JudgeFolio / JudgeFolio-1 / JudgeFolio (no prior)", "18 / 17 / 18",
        " / ".join(str(n(S(o, "random", x, MC.MINCQ))) for x in (MC.JF, MC.JF1, MC.JF0)))
    add("App. C.11", "training set: budgets significantly above MinCq, JudgeFolio / JudgeFolio (no prior) / JudgeFolio-1; entropy selection; random selection", "18 / 18 / 17; 18 / 18 / 17",
        "; ".join(" / ".join(str(n(S(t, sel, x, MC.MINCQ))) for x in (MC.JF, MC.JF0, MC.JF1)) for sel in MC.SELECTIONS))
    a, b = S(o, "entropy", MC.JF, MC.MINCQ, "accuracy"), S(o, "entropy", MC.JF1, MC.MINCQ, "accuracy")
    add("App. C.11", "accuracy, entropy selection: budgets significantly above MinCq, JudgeFolio / JudgeFolio-1 (number; last)", "16; 100 / 16; 100",
        " / ".join("%d; %s" % (len(sig(x, 1, KB)), C.budget_name(sig(x, 1, KB)[-1])) for x in (a, b)))
    add("App. C.11", "accuracy: JudgeFolio minus MinCq at k = 25 and 100 (pp); at the full pool JudgeFolio, JudgeFolio-1", "+22.48, +0.83; +0.04, -0.12",
        "%s, %s; %s, %s" % (F2 % med(a, 25), F2 % med(a, 100), F2 % med(a, FULL), F2 % med(b, FULL)))
    add("App. C.11", "fixed fraction chosen on the training set: entropy; random selection", "0.75; 0.9", "%g; %g" % (fr["entropy"]["fraction"], fr["random"]["fraction"]))
    add("App. C.11", "budgets where JudgeFolio is significantly above MinCq at the fixed fraction: entropy; random selection", "18; 18",
        "; ".join(str(n(S(o, sel, MC.JF, MC.FRACTION[fr[sel]["fraction"]]))) for sel in MC.SELECTIONS))
    add("App. C.11", "budgets where the transductive version is significantly above MinCq: entropy; random selection", "0; 0",
        "; ".join(str(n(S(o, sel, MC.TRANSDUCTIVE, MC.MINCQ))) for sel in MC.SELECTIONS))


# ---------------- Appendix D.3 ----------------
def correlation_prior(add, results):
    o = CP.summarize(results, "test"); t = CP.summarize(results, "train"); KA = CP.BUDGETS; d = o["description"]; k50 = [k for k in KA if k != FULL and k <= 50]
    add("App. D.3", "rho_E across test tasks: range, median; realized average correlation: range, median", "0.478 to 0.787, 0.585; 0.301 to 0.753, 0.627",
        "%.3f to %.3f, %.3f; %.3f to %.3f, %.3f" % (d["rho_E"]["min"], d["rho_E"]["max"], d["rho_E"]["median"], d["task_mean"]["min"], d["task_mean"]["max"], d["task_mean"]["median"]))
    add("App. D.3", "Spearman correlation of rho_E with the realized average correlation; median absolute difference: test set; training set", "-0.10, 0.100; -0.01, 0.076",
        "; ".join("%.2f, %.3f" % (x["level"]["spearman"], x["level"]["median_abs_diff"]) for x in (o, t)))
    add("App. D.3", "medians over test tasks: standard deviation of the entries of the family matrix; correlation of its entries with the realized matrix", "0.075; 0.55",
        "%.3f; %.2f" % (d["family_sd"]["median"], d["corr_family_task"]["median"]))
    add("App. D.3", "median root-mean-square error against the realized correlation: C_E; family matrix; if rho_E equaled the average correlation of the task", "0.133; 0.128; 0.085",
        "%.3f; %.3f; %.3f" % (d["rmse_prior"]["median"], d["rmse_family"]["median"], d["rmse_level"]["median"]))
    S = lambda x, m: x["pairs"][m]["sharpe"]; st = S(o, "family_matrix")
    add("App. D.3", "family matrix minus JudgeFolio: budgets with a negative median; significantly lower on the test set; at k = 0", "10 of 10; 0, 1, 2, 5, 25, full; -0.0213",
        "%d of %d; %s; %s" % (sum(med(st, k) < 0 for k in KA), len(KA), bn(sig(st, -1)), F4 % med(st, 0)))
    add("App. D.3", "the same on the training set: significantly lower at", "0, 1, 2, 5, 10, 25, 50, full", bn(sig(S(t, "family_matrix"), -1)))
    add("App. D.3", "family matrix with nu halved; doubled: budgets with a negative median on the test set", "10 of 10; 10 of 10",
        "; ".join("%d of %d" % (sum(med(S(o, m), k) < 0 for k in KA), len(KA)) for m in ("family_matrix_half_nu", "family_matrix_double_nu")))
    add("App. D.3", "matrix of all training tasks: budgets k <= 50 with a negative median", "7 of 7", "%d of %d" % (sum(med(S(o, "all_matrix"), k) < 0 for k in k50), len(k50)))
    add("App. D.3", "effective number of judges at k = 0: JudgeFolio; family matrix", "15.9; 8.5", "%.1f; %.1f" % (o["n_eff"]["JudgeFolio"][0], o["n_eff"]["family_matrix"][0]))
    st = S(t, "task_matrix")
    add("App. D.3", "training set, realized matrix of the task: budgets k <= 50 with a negative median; significant budgets among them; significantly higher at; median there",
        "7 of 7; none; 200; +0.0044", "%d of %d; %s; %s; %s" % (sum(med(st, k) < 0 for k in k50), len(k50), bn([k for k in k50 if SM.significance(st[k])]), bn(sig(st, 1)),
                                                              ", ".join(F4 % med(st, k) for k in sig(st, 1))))
    a, b, c = S(o, "level_0"), S(o, "level_0.9"), S(o, "level_0.3")
    add("App. D.3", "constant correlation at level 0: budgets significantly lower; at k = 50; level 0.9: budgets significantly lower", "10 of 10; -0.0847; 10 of 10",
        "%d of %d; %s; %d of %d" % (len(sig(a, -1)), len(KA), F4 % med(a, 50), len(sig(b, -1)), len(KA)))
    add("App. D.3", "level 0.3: significant budgets on the test set; significantly lower on the training set at", "none; 0, 1, 2, 5, 10, 25, 50, full",
        "%s; %s" % (bn(sig(c, 1) + sig(c, -1)), bn(sig(S(t, "level_0.3"), -1))))
    st = S(o, "all_constant")
    add("App. D.3", "constant correlation at the level of all training tasks: largest absolute median; significant budgets on the test set", "0.0012; none",
        "%s; %s" % (most(st, KA), bn(sig(st, 1) + sig(st, -1))))
    add("App. D.3", "training set, constant correlation at the realized level of the task: largest absolute median", "0.0006", most(S(t, "task_constant"), KA))


# ---------------- Appendix G.4 ----------------
def dawid_skene(add, results):
    o = DP.summarize(results, "test"); KB = C.BUDGETS; P = o["pairs"]; R = DP.RULE
    st = P[(R, "Dawid-Skene")]
    add("App. G.4", "item-posterior rule minus the Dawid-Skene baseline, accuracy (pp), range over the 19 budgets; significant budgets", "-0.15 to +0.24; none",
        "%s; %s" % (span([med(st, k) for k in KB], F2), bn(sig(st, 1) + sig(st, -1))))
    st = P[("JudgeFolio", R)]
    add("App. G.4", "JudgeFolio minus the item-posterior rule (pp): range; significantly higher at", "+0.03 to +1.07; 20, 50, 100, 200, full", "%s; %s" % (span([med(st, k) for k in KB], F2), bn(sig(st, 1))))
    st = P[("JudgeFolio-1", R)]
    add("App. G.4", "JudgeFolio-1 minus the item-posterior rule (pp): range; significantly higher at", "+0.19 to +0.77; 9, 10, 15, 20, 25, 30, 50, 100, 200, full",
        "%s; %s" % (span([med(st, k) for k in KB], F2), bn(sig(st, 1))))


SECTIONS = [("numerical checks", checks), ("calibration of the tilt strength", calibration), ("selection bias", selection_bias), ("judge weights", judge_weights),
            ("MinCq", mincq), ("correlation prior", correlation_prior), ("Dawid-Skene with item posteriors", dawid_skene)]


def collect(results):
    """List of (location, quantity, value in the paper, recomputed value)."""
    out = []; add = lambda loc, what, paper, value: out.append((loc, what, paper, value))
    for name, f in SECTIONS:
        try:
            f(add, results)
        except C.MissingResults as e:
            print("(%s: skipped, %s)" % (name, e))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    rows = collect(a.results)
    fp = os.path.join(C.tables_dir(a.results), "supplementary_numbers.csv")
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["location", "quantity", "paper", "recomputed", "same"])
        for loc, what, paper, value in rows:
            w.writerow([loc, what, paper, value, int(paper == value)])
    for loc, what, paper, value in rows:
        print("%s | %s\n    paper: %s\n    here:  %s%s" % (loc, what, paper, value, "" if paper == value else "    <- differs"))
    print("\n%d of %d rows show the value of the paper" % (sum(p == v for _, _, p, v in rows), len(rows)))
    print("written", fp)


if __name__ == "__main__":
    main()
