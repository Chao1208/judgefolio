"""The numbers of the ablations and of the baselines with a training prior
(Section 4.5; Appendices C.4, E.1, E.2, and E.3; Tables C.7 and E.1 to E.3),
recomputed from the per-task files of `run_ablations.py` and
`run_evaluation.py` and listed next to the values printed in the paper.

The values of the paper come from all 232 tasks and from priors trained on
all 197 training tasks, which is what the two scripts compute.

Needs the results of
  python experiments/run_evaluation.py --gold-dir <dir> --split all
  python experiments/run_ablations.py --gold-dir <dir> --split all
(human-majority labels). The rows on the training set are skipped when its
results are not there (those of Appendix C.4 when the part 'controls' of the
training set is not there), and so are the rows that involve the ridge
stacking: its penalty strength is selected on the training-set results of the
part 'controls' (see `ablation_tables.py`). Writes
`results/tables/ablation_numbers.csv`.
"""
import argparse
import csv
import os

import numpy as np

import ablation_tables as AT
import common as C
import run_ablations as RA
from judgefolio import constants as CONST, summary as SM, variants as VA

KB = AT.KB; FULL = CONST.FULL_POOL
JF, JF1, JF0, EQ, OC, V = AT.JF, AT.JF1, AT.JF0, AT.EQ, AT.OC, AT.V
TA, SK = AT.TA, AT.SK

# The cells of the four tables as printed (10 budgets; * marks an interval that excludes zero).
TABLE_E1 = [("b halved", "+0.0002 -0.0020 -0.0005 -0.0002 -0.0010* -0.0014* -0.0007 -0.0005 -0.0005* -0.0002*"),
            ("b doubled", "-0.0086 -0.0035 -0.0045 -0.0079* -0.0051* -0.0014* -0.0009 +0.0000 +0.0006 +0.0002"),
            ("kappa0 halved", "+0.0000 -0.0000 -0.0001 +0.0001 +0.0003 -0.0004 -0.0010* -0.0007 -0.0002 -0.0001"),
            ("kappa0 doubled", "+0.0000 +0.0000 +0.0000 -0.0000 -0.0002 +0.0001 +0.0003 +0.0005 +0.0002* +0.0001"),
            ("nu halved", "+0.0000 +0.0000 +0.0000 -0.0002 -0.0003 -0.0002 -0.0006 +0.0021 +0.0022* +0.0018*"),
            ("nu doubled", "+0.0000 +0.0000 -0.0000 +0.0001 +0.0001 +0.0000 -0.0002 -0.0015* -0.0035* -0.0033*")]
TABLE_E2 = [("b halved", "+0.0000 -0.0004 -0.0011 -0.0009 -0.0017* -0.0011* -0.0005* -0.0006* -0.0004* -0.0002*"),
            ("b doubled", "+0.0000 -0.0028 -0.0019 -0.0025 -0.0023 +0.0002 +0.0001 +0.0008* +0.0008* +0.0004*"),
            ("kappa0 halved", "+0.0000 +0.0001 -0.0007 -0.0003 -0.0009* -0.0008* -0.0004* -0.0005* -0.0004* -0.0002*"),
            ("kappa0 doubled", "+0.0000 -0.0009 -0.0001 -0.0004 -0.0003 +0.0005 +0.0002 +0.0006* +0.0006* +0.0003*"),
            ("n0 = 10", "+0.0000 +0.0000 +0.0000 -0.0001 -0.0000 +0.0000 -0.0001 -0.0000 -0.0000 -0.0000"),
            ("n0 = 40", "+0.0000 +0.0000 +0.0000 +0.0001 +0.0000 -0.0000 +0.0000 -0.0000 +0.0000 -0.0000"),
            ("lambda cap 3", "+0.0000 +0.0000 -0.0005 -0.0006 -0.0004 -0.0006* -0.0009* -0.0013* -0.0014* -0.0016*"),
            ("lambda cap 5", "+0.0000 +0.0000 +0.0003 +0.0004 +0.0003 +0.0004 +0.0005* +0.0007* +0.0008* +0.0011*"),
            ("saturation 0.4", "+0.0000 +0.0000 +0.0002 +0.0003 +0.0000 +0.0000 +0.0000 +0.0000 +0.0000 +0.0000"),
            ("saturation 0.6", "+0.0000 +0.0000 -0.0002 -0.0003 -0.0001 -0.0000 -0.0000 -0.0000 +0.0000 +0.0000")]
TABLE_E3 = ["-0.0009 -0.0024 -0.0014 -0.0010 +0.0003 +0.0004 +0.0008 -0.0008 +0.0010 +0.0049*",
            "+0.0000 +0.0000 +0.0000 -0.0009* -0.0016 -0.0010 -0.0013 -0.0012 -0.0000 -0.0000",
            "+0.0000 +0.0007 +0.0038 +0.0015 -0.0033 -0.0049 -0.0053 -0.0038 -0.0012 +0.0011",
            "+0.0000 +0.0004 -0.0032 -0.0042 -0.0030 -0.0008 -0.0012 -0.0008 -0.0016 -0.0016*",
            "+0.0000 +0.0000 +0.0000 +0.0000 +0.0000 +0.0000 +0.0000 +0.0000 +0.0000 -0.0007",
            "-0.0002 +0.0001 +0.0000 +0.0004 -0.0001 -0.0007 -0.0004 -0.0003 -0.0001 +0.0020",
            "-0.0000 +0.0000 +0.0000 -0.0001 -0.0003 -0.0000 +0.0012 +0.0040* +0.0090* +0.0124*"]
TABLE_C7 = ["+0.0161* +0.0137* +0.0242 +0.0223* +0.0106 +0.0065 +0.0139* +0.0304* +0.0648* +0.1024*",
            "+0.0159* +0.0210* +0.0265* +0.0522* +0.0654* +0.0870* +0.1036* +0.1087* +0.1353* +0.1446*",
            "+0.0161* +0.0216* +0.0259* +0.0529* +0.0655* +0.0872* +0.1034* +0.1075* +0.1387* +0.1466*",
            "+0.0161* +0.0184* +0.0240* +0.0353* +0.0458* +0.0359* +0.0488* +0.0422* +0.0502* +0.0555*",
            "+0.0188* +0.0238* +0.0340* +0.0449* +0.0623* +0.0839* +0.0969* +0.1062* +0.1091* +0.1228*",
            "+0.0188* +0.0245* +0.0340* +0.0449* +0.0619* +0.0770* +0.0741* +0.0996* +0.1091* +0.1228*",
            "+0.0187* +0.0238* +0.0340* +0.0449* +0.0623* +0.0838* +0.0903* +0.1038* +0.1091* +0.1228*"]


def bn(ks):
    return ", ".join(C.budget_name(k) for k in ks) if ks else "none"


def star(s):
    return "*" if SM.significance(s) else ""


def cells(st, fmt="%+.4f"):
    """The 10 cells of a table row."""
    return " ".join((fmt % st[k]["median"]) + star(st[k]) for k in KB)


def sig(st, sign, ks=KB):
    return [k for k in ks if SM.significance(st[k]) == sign]


def rng(st, ks=KB, fmt="%.4f", sign=1.0):
    """Smallest and largest median over the budgets (times sign)."""
    v = [sign * st[k]["median"] for k in ks]; return "%s to %s" % (fmt % min(v), fmt % max(v))


def most(st, sign=-1.0, ks=KB):
    """Largest value of sign * median and its budget."""
    k = max(ks, key=lambda q: sign * st[q]["median"]); return "%.4f (k = %s)" % (sign * st[k]["median"], C.budget_name(k))


def top(st, sign=-1.0, ks=KB, fmt="%.4f"):
    return fmt % max(sign * st[k]["median"] for k in ks)


def max_abs(sts, ks=KB, key="median", fmt="%.4f"):
    return fmt % max(abs(st[k][key]) for st in sts for k in ks)


def collect(test, main_test, train=None):
    """List of (location, quantity, value in the paper, recomputed value).
    test, train: ablation_tables.load of the test and training sets (after
    ablation_tables.set_tau); main_test: common.load_results of the test set.
    The rows with the ridge stacking are left out when its columns are not
    there."""
    out = []; add = lambda loc, what, paper, value: out.append((loc, what, paper, value))
    cache = {}

    def S(res, a, b, metric="sharpe"):
        key = (id(res), a, b, metric)
        if key not in cache:
            cache[key] = AT.pair(res, a, b, metric)
        return cache[key]
    ne = lambda res, c, ks: "%.1f to %.1f" % tuple(f([SM.nanmedian(res["U"]["n_eff"][c][:, KB.index(k)]) for k in ks]) for f in (min, max))
    K10 = [k for k in KB if 0 <= k <= 10]; K100 = [100, 200, FULL]; T = lambda a, b="": S(test, a, b or (JF if a.startswith(JF + VA.SEP) else JF1))
    nc, ns = V(JF, "no correlation prior"), V(JF, "no skill prior")
    ridge = all(c in test["U"]["sharpe"] for c in AT.RIDGE.values())          # the penalty strength of the ridge stackings is set
    C7 = [(c, paper) for c, paper in zip(AT.TABLE_C7, TABLE_C7) if c in test["U"]["sharpe"]]; C5 = AT.FIGURE_C5 if ridge else []

    # ---- Section 4.5 and Appendix E.1, test set: the two priors
    add("Sec. 4.5, App. E.1", "no correlation prior: largest Sharpe loss against JudgeFolio (budget)", "0.0834 (k = 50)", most(T(nc)))
    add("Sec. 4.5, App. E.1", "no skill prior: largest Sharpe loss against JudgeFolio (budget)", "0.0805 (k = 5)", most(T(ns)))
    add("App. E.1", "no correlation prior: budgets k <= 100 (of 8) significantly below JudgeFolio", "8", "%d" % len(sig(T(nc), -1, [k for k in KB if 0 <= k <= 100])))
    add("App. E.1", "no skill prior: budgets not significantly below JudgeFolio", "1", bn([k for k in KB if k not in sig(T(ns), -1)]))
    add("Sec. 4.5, App. E.1", "no skill prior: effective number of judges, k = 5 to 25", "2.5 to 3.0", ne(test, ns, [5, 10, 25]))
    add("Sec. 4.5, App. E.1", "no correlation prior: effective number of judges, k <= 10", "27.4 to 30.0", ne(test, nc, K10))
    d = C.paired(main_test, JF, JF0); fine = [k for k in C.BUDGETS if 1 <= k <= 50]
    add("App. E.1", "JudgeFolio minus JudgeFolio (no prior), k = 1 to 50 on the 19 budgets: medians; significant budgets", "0.0052 to 0.0219; 7, 8",
        "%s; %s" % (rng(d, fine), bn(sig(d, 1, fine))))
    add("App. E.1", "JudgeFolio minus JudgeFolio (no prior), k >= 100: medians", "-0.0020 to +0.0034", rng(d, K100, "%+.4f"))
    add("App. E.1", "no skill prior minus JudgeFolio (no prior): budgets significantly lower; largest loss", "5, 10, 25, 100; 0.0704",
        "%s; %s" % (bn(sig(S(test, ns, JF0), -1)), top(S(test, ns, JF0))))
    add("App. E.1", "no correlation prior minus JudgeFolio (no prior): budgets significantly lower; largest loss", "10, 25, 50, 100, 200, full; 0.0652",
        "%s; %s" % (bn(sig(S(test, nc, JF0), -1)), top(S(test, nc, JF0))))

    # ---- the skill prior and its direction
    b0 = T(V(JF, "b = 0")); raw = T(V(JF, "raw-accuracy direction")); rawb = T(V(JF, "raw-accuracy direction, b re-estimated"))
    add("App. E.1", "b = 0: Sharpe loss at k = 0 and at the full pool; budgets not significant", "0.0158, 0.0007; 5",
        "%.4f, %.4f; %s" % (-b0[0]["median"], -b0[FULL]["median"], bn([k for k in KB if k not in sig(b0, -1)])))
    add("Sec. 4.5, App. E.1", "raw-accuracy direction: Sharpe loss across budgets; budgets significantly lower", "0.0014 to 0.0112; 2, 5, 10, 25, 50, 100, 200, full",
        "%s; %s" % (rng(raw, sign=-1.0), bn(sig(raw, -1))))
    add("App. E.1", "alignment b re-estimated for the raw direction (median over the training tasks)", "0.455", "%.3f" % float(test["variants"][0]["b_raw"]))
    add("App. E.1", "raw-accuracy direction with b re-estimated: Sharpe loss across budgets; budgets significantly lower", "0.0058 to 0.0299; 1, 2, 5, 10, 25, 50, 100, 200, full",
        "%s; %s" % (rng(rawb, sign=-1.0), bn(sig(rawb, -1))))
    add("App. E.1", "all-task direction; same-family direction: budgets with a significant difference", "none; none",
        "; ".join(bn([k for k in KB if SM.significance(T(V(JF, c))[k])]) for c in ("all-task direction", "same-family direction")))
    DT = AT.direction_tables(test); tm = DT["terms"]
    add("Sec. 4.5, App. E.1", "alignment with the judges' accuracies, median over test tasks: raw direction; residual direction", "0.270; 0.111",
        "%.3f; %.3f" % (DT["alignment"]["raw"], DT["alignment"]["residual"]))
    add("App. E.1", "correlation of the direction with the agreement rate of the test task: raw; residual", "+0.41; -0.17",
        "%+.2f; %+.2f" % (tm["raw"]["agreement_correlation"], tm["residual"]["agreement_correlation"]))
    add("App. E.1", "IC on all items: raw; residual; agreement rate of the task", "0.26; 0.11; 0.64", "; ".join("%.2f" % tm[q]["ic"] for q in ("raw", "residual", "agreement")))
    add("App. E.1", "regression coefficient: raw; residual", "+0.013; -0.024", "%+.3f; %+.3f" % (tm["raw"]["regression_coefficient"], tm["residual"]["regression_coefficient"]))
    add("App. E.1", "first-order slope: residual; raw; agreement rate of the task", "0.045; 0.004; +0.0004",
        "%.3f; %.3f; %+.4f" % (tm["residual"]["slope"], tm["raw"]["slope"], tm["agreement"]["slope"]))
    rm = DT["terms_raw_minus_residual"]
    add("App. E.1", "raw minus residual significant: IC, regression coefficient, slope", "3 of 3", "%d of 3" % sum(SM.significance(rm[q]) != 0 for q in ("ic", "regression_coefficient", "slope")))
    pc = lambda s, f="%+.1f": (f % (100 * s["median"])) + star(s)
    dp = DT["decomposition_pairs"][(VA.DECOMPOSITION_ROWS[4], VA.DECOMPOSITION_ROWS[3])]; dj = DT["decomposition"][VA.DECOMPOSITION_ROWS[3]]; dr = DT["decomposition"][VA.DECOMPOSITION_ROWS[4]]
    add("Sec. 4.5, App. E.1", "k = 0, raw direction against residual direction: change of the mean; of the standard deviation (percent)", "+0.8*; +1.5*",
        "%s; %s" % (pc(dp["log_mean"]), pc(dp["log_sd"])))
    add("Sec. 4.5", "k = 0, raw direction: Sharpe change against equal weights significant", "no", "yes" if SM.significance(dr["sharpe_change"]) else "no")
    add("App. E.1", "k = 0, JudgeFolio against equal weights: change of the mean; of the standard deviation (percent)", "+0.27; +0.29",
        "%s; %s" % (pc(dj["log_mean"], "%+.2f"), pc(dj["log_sd"], "%+.2f")))
    A = lambda a, b: S(test, a, b, "accuracy"); ra = A(V(JF, "raw-accuracy direction"), JF); r1 = A(V(JF1, "raw-accuracy direction"), JF1); rb = A(V(JF, "raw-accuracy direction, b re-estimated"), JF)
    add("App. E.1", "raw-accuracy direction, accuracy (pp), JudgeFolio: significant budgets; medians", "0; -0.03 to +0.05", "%d; %s" % (len([k for k in KB if SM.significance(ra[k])]), rng(ra, fmt="%+.2f")))
    add("App. E.1", "raw-accuracy direction, accuracy (pp), JudgeFolio-1: budgets significantly lower; loss there", "10, 25, 50, 100, 200, full; 0.02 to 0.15",
        "%s; %s" % (bn(sig(r1, -1)), rng(r1, sig(r1, -1) or KB, "%.2f", -1.0)))
    add("App. E.1", "raw-accuracy direction with b re-estimated, accuracy (pp), JudgeFolio: loss across budgets; budgets significantly lower", "0.05 to 0.30; 5, 50, 100, 200, full",
        "%s; %s" % (rng(rb, fmt="%.2f", sign=-1.0), bn(sig(rb, -1))))

    # ---- variance and covariance settings
    add("App. E.1", "dispersion not capped, equal variances: largest absolute median difference", "0.0033", max_abs([T(V(JF, "dispersion not capped")), T(V(JF, "equal variances"))]))
    add("App. E.1", "prior covariance only: budgets significantly below JudgeFolio", "100, 200, full", bn(sig(T(V(JF, "prior covariance only")), -1)))
    fx = T(V(JF, "dispersion fixed"))
    add("App. E.1", "dispersion fixed at sigma_0: largest absolute median; largest absolute mean over data sources", "0.0000; 0.0004", "%s; %s" % (max_abs([fx]), max_abs([fx], key="mean")))

    # ---- JudgeFolio-1
    g0 = T(V(JF1, "gamma = 0")); w1 = T(V(JF1, "raw-accuracy direction")); l1 = T(V(JF1, "lambda = 1"))
    add("App. E.1", "JudgeFolio-1, gamma = 0: Sharpe loss at k = 0 and at the full pool", "0.0304, 0.0004", "%.4f, %.4f" % (-g0[0]["median"], -g0[FULL]["median"]))
    add("App. E.1", "JudgeFolio-1, raw-accuracy direction: budgets significantly lower (of 10); loss", "10; 0.0009 to 0.0133", "%d; %s" % (len(sig(w1, -1)), rng(w1, sign=-1.0)))
    add("Sec. 4.5, App. E.1", "JudgeFolio-1, lambda fixed at 1: budgets significantly lower; loss at k = 200", "10, 25, 50, 100, 200, full; 0.0169", "%s; %.4f" % (bn(sig(l1, -1)), -l1[200]["median"]))
    add("App. E.1", "JudgeFolio-1, score without classes: largest loss", "0.0015", top(T(V(JF1, "score without classes"))))

    # ---- Appendix E.2: Tables E.1 and E.2
    for c, paper in TABLE_E1:
        add("Table E.1", "JudgeFolio, %s: Sharpe difference at the 10 budgets" % c, paper, cells(T(V(JF, c))))
    add("Sec. 4.5", "JudgeFolio, b, kappa0, nu halved or doubled: largest absolute median difference", "0.0086", max_abs([T(V(JF, c)) for c, _ in TABLE_E1]))
    for c, paper in TABLE_E2:
        add("Table E.2", "JudgeFolio-1, %s: Sharpe difference at the 10 budgets" % c, paper, cells(T(V(JF1, c))))
    add("App. E.2", "JudgeFolio-1: largest absolute median difference, all ten changes; n0 and saturation point", "0.0028; 0.0003",
        "%s; %s" % (max_abs([T(V(JF1, c)) for c, _ in TABLE_E2]), max_abs([T(V(JF1, c)) for c in ("n0 = 10", "n0 = 40", "saturation 0.4", "saturation 0.6")])))

    # ---- Appendix E.3: Table E.3
    steps = [S(test, a, b) for a, b in zip(AT.CHAIN[1:], AT.CHAIN[:-1])]
    for i, paper in enumerate(TABLE_E3):
        add("Table E.3", "%s: Sharpe difference at the 10 budgets" % AT.STEP_NAMES[i], paper, cells(steps[i]))
    add("App. E.3", "steps (1) to (6): significant cells (of 60); largest absolute median", "3; 0.0053",
        "%d; %s" % (sum(SM.significance(st[k]) != 0 for st in steps[:6] for k in KB), max_abs(steps[:6])))

    # ---- Appendix C.4: baselines with training accuracy (Table C.7)
    c71 = [S(test, JF1, c) for c, _ in C7]
    for c, paper in C7:
        add("Table C.7", "JudgeFolio minus %s: Sharpe difference at the 10 budgets" % c, paper, cells(S(test, JF, c)))
    if ridge:
        add("App. C.4", "JudgeFolio-1 minus the seven baselines: significantly positive cells (of 70); medians", "70; 0.0103 to 0.1156",
            "%d; %.4f to %.4f" % (sum(SM.significance(st[k]) > 0 for st in c71 for k in KB), min(st[k]["median"] for st in c71 for k in KB), max(st[k]["median"] for st in c71 for k in KB)))
    n0, kap = AT.prior_items(test)
    add("App. C.4", "items the Beta prior is worth, median over test tasks: skill prior; training accuracy", "174; 6.7", "%.0f; %.1f" % (n0, kap))

    # ---- Appendix C.4: baselines with the skill prior (Figure C.5)
    c5 = [S(test, JF, c) for c in C5]; c51 = [S(test, JF1, c) for c in C5]; allm = lambda sts: [st[k]["median"] for st in sts for k in KB]
    if ridge:
        add("App. C.4", "JudgeFolio minus the five baselines with the skill prior: medians; significantly positive cells (of 50)", "0.0143 to 0.1438; 50",
            "%.4f to %.4f; %d" % (min(allm(c5)), max(allm(c5)), sum(SM.significance(st[k]) > 0 for st in c5 for k in KB)))
        add("App. C.4", "JudgeFolio-1 minus the five baselines with the skill prior: medians; significantly positive cells (of 50)", "0.0179 to 0.1150; 50",
            "%.4f to %.4f; %d" % (min(allm(c51)), max(allm(c51)), sum(SM.significance(st[k]) > 0 for st in c51 for k in KB)))
    add("App. C.4", "minus equal weights: log-odds of the posterior mean; JudgeFolio", "0.0009 to 0.0228; 0.0158 to 0.1451", "%s; %s" % (rng(S(test, SK[0], EQ)), rng(S(test, JF, EQ))))
    add("App. C.4", "effective number of judges: log-odds of the posterior mean, smallest over budgets; JudgeFolio", "29.1; 6.1 to 15.9",
        "%s; %s" % (ne(test, SK[0], KB).split(" to ")[0], ne(test, JF, KB)))
    big = [25, 50, 100, 200, FULL]; rd = AT.RIDGE["skill_prior"]
    if ridge:
        add("App. C.4", "ridge stacking centered at the skill prior, k >= 25: effective number of judges; JudgeFolio minus it", "11.5 to 17.2; 0.0405 to 0.0555",
            "%s; %s" % (ne(test, rd, big), rng(S(test, JF, rd), big)))
    o1, o2 = S(test, SK[0], OC), S(test, SK[1], OC)
    add("App. C.4", "baselines 1 and 2 minus one-coin: budgets significantly lower; largest loss", "10, 25, 50, 100, 200, full; 10, 25, 50, 100, 200, full; 0.0596",
        "%s; %s; %s" % (bn(sig(o1, -1)), bn(sig(o2, -1)), "%.4f" % max(-st[k]["median"] for st in (o1, o2) for k in KB)))
    add("App. C.4", "baselines 1 and 2 minus one-coin + training accuracy: budgets significantly lower", "1, 2, 5, 10, 25, 50, 100, 200, full; 1, 2, 5, 10, 25, 50, 100, 200, full",
        "%s; %s" % (bn(sig(S(test, SK[0], TA[0]), -1)), bn(sig(S(test, SK[1], TA[0]), -1))))
    add("App. C.4", "semi-supervised Dawid-Skene, start from the posterior mean minus start from training accuracy: largest absolute median below 0.0001", "yes",
        "yes" if max(abs(S(test, SK[-1], TA[-1])[k]["median"]) for k in KB) < 1e-4 else "no")

    # ---- training set
    if train is not None:
        R = lambda a, b="": S(train, a, b or (JF if a.startswith(JF + VA.SEP) else JF1)); n10 = lambda st: "%d" % len(sig(st, -1))
        add("App. E.1", "training set, no skill prior: largest loss (budget); budgets significantly lower (of 10)", "0.1071 (k = 5); 10", "%s; %s" % (most(R(ns)), n10(R(ns))))
        add("App. E.1", "training set, no correlation prior: largest loss (budget); budgets significantly lower (of 10)", "0.0488 (k = 50); 10", "%s; %s" % (most(R(nc)), n10(R(nc))))
        add("App. E.1", "training set, no skill prior minus JudgeFolio (no prior): budgets significantly lower; largest loss", "5, 10, 25, 100, 200; 0.0848",
            "%s; %s" % (bn(sig(S(train, ns, JF0), -1)), top(S(train, ns, JF0))))
        add("App. E.1", "training set, no correlation prior minus JudgeFolio (no prior): budgets significantly lower; largest loss", "5, 10, 25, 50, 100, 200, full; 0.0373",
            "%s; %s" % (bn(sig(S(train, nc, JF0), -1)), top(S(train, nc, JF0))))
        for c, paper in (("b = 0", "10; 0.0009 to 0.0188"), ("raw-accuracy direction", "10; 0.0008 to 0.0103")):
            add("App. E.1", "training set, %s: budgets significantly lower (of 10); loss" % c, paper, "%s; %s" % (n10(R(V(JF, c))), rng(R(V(JF, c)), sign=-1.0)))
        at = R(V(JF, "all-task direction"))
        add("App. E.1", "training set, all-task direction: budgets k <= 100 (of 8) significantly lower; largest loss", "8; 0.0092",
            "%d; %s" % (len(sig(at, -1, [k for k in KB if 0 <= k <= 100])), top(at)))
        add("App. E.1", "training set, same-family direction: largest absolute median difference", "0.0011", max_abs([R(V(JF, "same-family direction"))]))
        pc_ = R(V(JF, "prior covariance only"))
        add("App. E.1", "training set, prior covariance only: loss at k = 100, 200, full; largest absolute median for k <= 50", "0.0023*, 0.0057*, 0.0108*; 0.0005",
            "%s; %s" % (", ".join(("%.4f" % -pc_[k]["median"]) + star(pc_[k]) for k in K100), max_abs([pc_], [k for k in KB if 0 <= k <= 50])))
        add("App. E.1", "training set, equal variances: loss for k <= 10", "0.0016 to 0.0019", rng(R(V(JF, "equal variances")), K10, sign=-1.0))
        un = R(V(JF, "dispersion not capped"))
        add("App. E.1", "training set, dispersion not capped: budgets significantly lower; largest loss", "2, 5, 10, 25, 50, 100, 200; 0.0044", "%s; %s" % (bn(sig(un, -1)), top(un)))
        l1 = R(V(JF1, "lambda = 1"))
        add("App. E.1", "training set, JudgeFolio-1: budgets significantly lower (of 10), gamma = 0; raw-accuracy direction", "10; 10",
            "%s; %s" % (n10(R(V(JF1, "gamma = 0"))), n10(R(V(JF1, "raw-accuracy direction")))))
        add("App. E.1", "training set, JudgeFolio-1, lambda fixed at 1: budgets significantly lower; loss at k = 200", "10, 25, 50, 100, 200, full; 0.0140",
            "%s; %.4f" % (bn(sig(l1, -1)), -l1[200]["median"]))
        DR = AT.direction_tables(train); dp = DR["decomposition_pairs"][(VA.DECOMPOSITION_ROWS[4], VA.DECOMPOSITION_ROWS[3])]; dj = DR["decomposition"][VA.DECOMPOSITION_ROWS[3]]
        add("App. E.1", "training set, k = 0, raw direction against residual direction: change of the mean; of the standard deviation (percent)", "+0.8*; +2.4*",
            "%s; %s" % (pc(dp["log_mean"]), pc(dp["log_sd"])))
        add("App. E.1", "training set, k = 0, JudgeFolio against equal weights: change of the mean; of the standard deviation (percent)", "+0.67*; -0.72*",
            "%s; %s" % (pc(dj["log_mean"], "%+.2f"), pc(dj["log_sd"], "%+.2f")))
        rm = DR["terms_raw_minus_residual"]
        add("App. E.1", "training set, raw minus residual significant: IC, regression coefficient, slope", "3 of 3",
            "%d of 3" % sum(SM.significance(rm[q]) != 0 for q in ("ic", "regression_coefficient", "slope")))
        A = lambda a, b: S(train, a, b, "accuracy")
        for m, paper in ((JF, "10; 0.01 to 0.12"), (JF1, "10; 0.01 to 0.15")):
            st = A(V(m, "raw-accuracy direction"), m)
            add("App. E.1", "training set, raw-accuracy direction, accuracy (pp), %s: budgets significantly lower (of 10); loss" % m, paper, "%s; %s" % (n10(st), rng(st, fmt="%.2f", sign=-1.0)))
        bh, nd = R(V(JF, "b halved")), R(V(JF, "nu doubled"))
        add("App. E.2", "training set, JudgeFolio, b halved: budgets significantly lower (of 10); largest loss", "10; 0.0058", "%s; %s" % (n10(bh), top(bh)))
        add("App. E.2", "training set, JudgeFolio, nu doubled: budgets significantly lower; largest loss", "200, full; 0.0017", "%s; %s" % (bn(sig(nd, -1)), top(nd)))
        add("App. E.2", "training set, JudgeFolio, the other four changes: largest absolute median difference", "0.0022",
            max_abs([R(V(JF, c)) for c in ("b doubled", "kappa0 halved", "kappa0 doubled", "nu halved")]))
        add("App. E.2", "training set, JudgeFolio-1, b or kappa0 doubled: largest gain", "0.0031", "%.4f" % max(R(V(JF1, c))[k]["median"] for c in ("b doubled", "kappa0 doubled") for k in KB))
        add("App. E.2", "training set, JudgeFolio-1, cap of lambda_psi at 3 or 5: largest absolute median difference", "0.0019", max_abs([R(V(JF1, c)) for c in ("lambda cap 3", "lambda cap 5")]))
        st = [S(train, a, b) for a, b in zip(AT.CHAIN[1:], AT.CHAIN[:-1])]
        add("App. E.3", "training set, step (7): budgets significantly positive", "100, 200, full", bn(sig(st[6], 1)))
        add("App. E.3", "training set, step (3): budgets significantly negative; lowest median", "50, 100, 200; -0.0127", "%s; %+.4f" % (bn(sig(st[2], -1)), min(st[2][k]["median"] for k in KB)))
        add("App. E.3", "training set, step (6): largest median for k <= 10", "0.0018", "%.4f" % max(st[5][k]["median"] for k in K10))
        if ridge and "controls" in train:
            t7 = [S(train, JF, c) for c in AT.TABLE_C7]
            add("App. C.4", "training set, JudgeFolio minus the seven baselines with training accuracy: cells with a positive median (of 70)", "70",
                "%d" % sum(s_[k]["median"] > 0 for s_ in t7 for k in KB))
            t5 = [S(train, m, c) for m in (JF, JF1) for c in AT.FIGURE_C5]
            add("App. C.4", "training set, both versions minus the five baselines with the skill prior: significantly positive cells (of 100)", "100",
                "%d" % sum(s_[k] is not None and SM.significance(s_[k]) > 0 for s_ in t5 for k in KB))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    ap.add_argument("--tau", type=float, default=None, help="penalty strength of the ridge stacking (default: selected on the training-set results)")
    a = ap.parse_args(); gold = "majority"
    test = AT.load(a.results, "test", gold, a.data_dir)
    train = None
    for parts in (RA.PARTS, ("variants",)):
        try:
            train = AT.load(a.results, "train", gold, a.data_dir, parts=parts); break
        except C.MissingResults:
            continue
    if train is None:
        print("(the training-set results of run_evaluation.py or of run_ablations.py are not there: the rows on the training set are skipped)")
    elif "controls" not in train:
        print("(the training-set results of run_ablations.py --part controls are not there: the training-set rows of Appendix C.4 are skipped)")
    taus = AT.taus_for(a.results, gold, a.data_dir, a.tau); AT.set_tau(test, taus)
    if train is not None and "controls" in train:
        AT.set_tau(train, taus)
    rows = collect(test, C.load_results(a.results, "test", gold, "entropy", need_extras=False, data_dir=a.data_dir), train)
    fp = os.path.join(C.tables_dir(a.results), "ablation_numbers.csv")
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["location", "quantity", "paper", "recomputed", "same"])
        for loc, what, paper, value in rows:
            w.writerow([loc, what, paper, value, int(paper == value)])
    for loc, what, paper, value in rows:
        print("%s | %s\n    paper: %s\n    here:  %s%s" % (loc, what, paper, value, "" if paper == value else "    <- differs"))
    same = sum(p == v for _, _, p, v in rows)
    print("\n%d of %d rows show the value of the paper" % (same, len(rows)))
    print("written", fp)


if __name__ == "__main__":
    main()
