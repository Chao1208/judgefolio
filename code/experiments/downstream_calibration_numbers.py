"""The numbers of the downstream evaluation, of the optimism from selecting
the method, and of the three constants, recomputed from the result files and
listed next to the values printed in the paper.

Covered: Section 4.6 and the abstract (Kendall tau), Appendix F (text,
Table F.1) with Supplementary Table S10, Appendix E.4 (the six rows of Table
E.4 with 17 candidates and the example of the text), and Appendix B.2 (Table
B.2, the stability of nu).

The values of the paper come from all 232 tasks and from priors trained on
all 197 training tasks. Needs the results of (<dir> holds the gold labels
that are not in data/)
  python experiments/downstream_evaluation.py --gold-dir <dir> --split test --gold majority
  python experiments/downstream_evaluation.py --gold-dir <dir> --split test --gold expert
  python experiments/downstream_evaluation.py --gold-dir <dir> --split train --gold majority
  python experiments/run_evaluation.py --gold-dir <dir> --split all --gold both
  python experiments/run_ablations.py --gold-dir <dir> --split train --part variants --gold both
  python experiments/calibrate_constants.py --gold-dir <dir> --gold both
A section whose result files are missing is skipped. The six rows of Table
E.4 with 75 candidates and the ranges of Appendix E.4 over all 12
configurations are not recomputed (see `selection_optimism.py`). Writes
`results/tables/downstream_calibration_numbers.csv`.
"""
import argparse
import csv
import os

import numpy as np

import calibrate_constants as CC
import common as C
import downstream_evaluation as DE
import selection_optimism as SO
import supplement_common as SC
from judgefolio import constants as CONST, summary as SM

KB = DE.BUDGETS; FULL = CONST.FULL_POOL
JF, JF1, EQUAL, ONECOIN = "JudgeFolio", "JudgeFolio-1", "Equal weights", "One-coin"
ROWS = [(JF, EQUAL), (JF, ONECOIN), (JF, JF1), (JF1, EQUAL), (JF1, ONECOIN)]            # the rows of Table F.1 and of Supplementary Table S10

# The cells as printed (10 budgets; * marks an interval that excludes zero).
TABLE_F1 = {"majority": ["+0.030 +0.048 +0.068 +0.137* +0.215* +0.242* +0.278* +0.297* +0.288* +0.289*",
                         "+0.026 +0.014 +0.042 +0.013 -0.001 +0.011 +0.024* +0.053* +0.095* +0.219*",
                         "-0.002 -0.006 +0.001 -0.006 -0.002 +0.002 +0.008 +0.026* +0.031* +0.052*",
                         "+0.054* +0.074* +0.106* +0.158* +0.230* +0.253* +0.259* +0.270* +0.256* +0.253*",
                         "+0.053* +0.011 +0.027 +0.019 +0.011 +0.012 +0.010* +0.024* +0.060* +0.115*"],
            "expert": ["+0.040 +0.049 +0.074 +0.135* +0.208* +0.244* +0.278* +0.297* +0.291* +0.289*",
                       "+0.037 +0.014 +0.037 +0.007 -0.003 +0.009 +0.020* +0.051* +0.096* +0.220*",
                       "+0.001 -0.001 -0.001 -0.002 -0.003 -0.003 +0.012 +0.027* +0.032* +0.052*",
                       "+0.051* +0.076* +0.096* +0.157* +0.226* +0.251* +0.259* +0.270* +0.256* +0.254*",
                       "+0.055* +0.011 +0.024 +0.018 +0.010* +0.012 +0.008* +0.022* +0.059* +0.115*"]}
TABLE_S10 = ["+0.067* +0.077* +0.091* +0.093* +0.133* +0.166* +0.201* +0.224* +0.291* +0.276*",
             "+0.062* +0.037* +0.030* +0.016* +0.012 +0.017* +0.022* +0.051* +0.106* +0.226*",
             "-0.001 +0.003 +0.007 +0.006 +0.005 +0.004 +0.006 +0.018* +0.035* +0.060*",
             "+0.062* +0.078* +0.088* +0.100* +0.130* +0.183* +0.214* +0.229* +0.247* +0.218*",
             "+0.053* +0.032* +0.034* +0.020* +0.014 +0.008 +0.009 +0.017* +0.067* +0.165*"]
# Table E.4, 17 candidates: selected candidate; apparent value, estimate, interval, optimism, value of JudgeFolio, folds selecting JudgeFolio.
# The selected candidate is written with the name of the change in
# judgefolio/variants.py ("JudgeFolio / b doubled" is the row "JudgeFolio, b doubled" of the table).
TABLE_E4 = {(1, "majority"): ("JudgeFolio", "+0.0530 +0.0486 [+0.0286, +0.0825] +0.0044 +0.0530 11/23"),
            (1, "expert"): ("JudgeFolio / b doubled", "+0.0538 +0.0502 [+0.0300, +0.0795] +0.0037 +0.0533 1/23"),
            (2, "majority"): ("JudgeFolio / all-task direction", "+0.0025 +0.0009 [-0.0069, +0.0023] +0.0015 +0.0023 1/23"),
            (2, "expert"): ("JudgeFolio / b halved", "+0.0023 +0.0013 [-0.0024, +0.0031] +0.0011 +0.0019 1/23"),
            (3, "majority"): ("JudgeFolio / prior covariance only", "+0.0134 +0.0125 [+0.0061, +0.0185] +0.0009 +0.0127 0/23"),
            (3, "expert"): ("JudgeFolio / prior covariance only", "+0.0132 +0.0117 [+0.0042, +0.0183] +0.0015 +0.0127 0/23")}
TABLE_B2 = {"majority": ("0.1661", "68.41", "574.7", "[529, 627]"), "expert": ("0.1517", "69.71", "585.2", "[538, 638]")}
GOLD_NAME = {"majority": "human-majority labels", "expert": "expert labels"}


def bn(ks):
    return ", ".join(C.budget_name(k) for k in ks) if ks else "none"


def cells(st, fmt="%+.3f"):
    """The 10 cells of a table row."""
    return " ".join((fmt % st[k]["median"]) + SC.star(st[k]) for k in KB)


def sig(st, sign=1, ks=KB):
    return [k for k in ks if SM.significance(st[k]) == sign]


def rng(st, ks, fmt="%.3f"):
    v = [st[k]["median"] for k in ks]; return "%s to %s" % (fmt % min(v), fmt % max(v))


def downstream_rows(results, data_dir, add, note):
    o = {}
    for split, gold in (("test", "majority"), ("test", "expert"), ("train", "majority")):
        try:
            o[split, gold] = DE.summarize(results, split, gold, data_dir)
        except C.MissingResults:
            note("the results of downstream_evaluation.py --split %s --gold %s are not there: its rows are skipped" % (split, gold))
    pair = lambda r, a, b, q="tau": r["pairs"][q]["%s - %s" % (a, b)]
    t = o.get(("test", "majority"))
    if t is not None:
        lv = t["levels"]["tau"]; mr = t["levels"]["misranking"]; rel = lambda a, b, ks: ", ".join("%.1f" % t["relative"]["%s - %s" % (a, b)][k] for k in ks)
        add("Abstract, Sec. 4.6, App. F", "Kendall tau of equal weights (test set)", "0.310", "%.3f" % lv[EQUAL][0])
        add("Abstract, Sec. 4.6, App. F", "Kendall tau of JudgeFolio at k = 0, 10, 100", "0.388, 0.515, 0.639", ", ".join("%.3f" % lv[JF][k] for k in (0, 10, 100)))
        add("App. F", "Kendall tau of JudgeFolio-1 at k = 0", "0.384", "%.3f" % lv[JF1][0])
        add("Sec. 4.6, App. F", "budgets at which the tau of JudgeFolio is significantly above equal weights", bn([k for k in KB if k < 0 or k >= 5]), bn(sig(pair(t, JF, EQUAL))))
        add("Sec. 4.6, App. F", "budgets at which the tau of JudgeFolio is significantly above one-coin", bn([k for k in KB if k < 0 or k >= 50]), bn(sig(pair(t, JF, ONECOIN))))
        add("App. F", "budgets at which the tau of JudgeFolio-1 is significantly above equal weights", bn(KB), bn(sig(pair(t, JF1, EQUAL))))
        add("App. F", "budgets at which the tau of JudgeFolio-1 is significantly below JudgeFolio; differences", "100, 200, full; 0.026 to 0.052",
            "%s; %s" % (bn(sig(pair(t, JF, JF1))), rng(pair(t, JF, JF1), [100, 200, FULL])))
        add("App. F", "Kendall tau of one-coin at k = 50, 100, full pool", "0.543, 0.506, 0.384", ", ".join("%.3f" % lv[ONECOIN][k] for k in (50, 100, FULL)))
        add("App. F.1", "pairwise misranking rate of equal weights", "0.303", "%.3f" % mr[EQUAL][0])
        add("App. F.1", "relative reduction of the misranking rate of equal weights by JudgeFolio at k = 0, 10, 100 (%)", "9.3, 37.8, 54.6", rel(JF, EQUAL, (0, 10, 100)))
        add("App. F.1", "relative reduction of the misranking rate of equal weights by JudgeFolio-1 at k = 0, 10, 100 (%)", "13.1, 35.5, 51.2", rel(JF1, EQUAL, (0, 10, 100)))
        add("App. F.1", "relative reduction of the misranking rate of one-coin by JudgeFolio at k = 100, 200, full pool (%)", "18.5, 34.5, 49.8", rel(JF, ONECOIN, (100, 200, FULL)))
        for b, paper in ((EQUAL, [k for k in KB if k < 0 or k >= 5]), (ONECOIN, [k for k in KB if k < 0 or k >= 50]), (JF1, [100, 200, FULL])):
            add("App. F.1", "budgets at which the misranking rate of JudgeFolio is significantly below %s" % b.lower().replace("judgefolio", "JudgeFolio"), bn(paper),
                bn(sig(pair(t, JF, b, "misranking"))))
    for gold in CONST.GOLD_STANDARDS:
        r = o.get(("test", gold))
        if r is not None:
            for (a, b), paper in zip(ROWS, TABLE_F1[gold]):
                add("Table F.1", "tau, %s minus %s, 10 budgets (test set, %s)" % (a, b.lower().replace("judgefolio", "JudgeFolio"), GOLD_NAME[gold]), paper, cells(pair(r, a, b)))
    if t is not None and ("test", "expert") in o:
        e = o["test", "expert"]
        add("App. F.2", "expert labels: budgets at which JudgeFolio is significantly above equal weights | one-coin | JudgeFolio-1, same as under human-majority labels",
            "yes", "yes" if all(sig(pair(e, JF, b)) == sig(pair(t, JF, b)) for b in (EQUAL, ONECOIN, JF1)) else "no")
    r = o.get(("train", "majority"))
    if r is not None:
        add("Figure F.3", "training set: tasks, data sources", "197, 138", "%d, %d" % (r["n_tasks"], r["n_sources"]))
        add("App. F.2", "training set: budgets at which JudgeFolio is significantly above equal weights; differences", "%s; 0.067 to 0.291" % bn(KB),
            "%s; %s" % (bn(sig(pair(r, JF, EQUAL))), rng(pair(r, JF, EQUAL), KB)))
        add("App. F.2", "training set: budgets at which JudgeFolio is not significantly above one-coin", "10", bn([k for k in KB if k not in sig(pair(r, JF, ONECOIN))]))
        add("App. F.2", "training set: budgets at which JudgeFolio is significantly above JudgeFolio-1; differences", "100, 200, full; 0.018 to 0.060",
            "%s; %s" % (bn(sig(pair(r, JF, JF1))), rng(pair(r, JF, JF1), [100, 200, FULL])))
        for (a, b), paper in zip(ROWS, TABLE_S10):
            add("Suppl. Table S10", "tau, %s minus %s, 10 budgets (training set, human-majority labels)" % (a, b.lower().replace("judgefolio", "JudgeFolio")), paper, cells(pair(r, a, b)))


def optimism_rows(results, data_dir, add, note):
    f = lambda v: "%+.4f" % v; done = []
    for gold in CONST.GOLD_STANDARDS:
        try:
            done += SO.configurations(results, gold, data_dir)
        except C.MissingResults:
            note("the training-set results of run_evaluation.py or of run_ablations.py --part variants (--gold %s) are not there: its rows of Table E.4 are skipped" % gold)
    done.sort(key=lambda o: (o["criterion"], CONST.GOLD_STANDARDS.index(o["gold"])))
    for o in done:
        name, paper = TABLE_E4[o["criterion"], o["gold"]]; where = "17 candidates, criterion %d, %s" % (o["criterion"], GOLD_NAME[o["gold"]])
        add("Table E.4", where + ": candidate selected on the full training set", name, o["selected_name"])
        add("Table E.4", where + ": apparent value, estimate, interval, optimism, value of JudgeFolio, folds selecting JudgeFolio", paper,
            "%s %s [%s, %s] %s %s %d/%d" % (f(o["apparent"]), f(o["estimate"]), f(o["interval"][0]), f(o["interval"][1]), f(o["optimism"]), f(o["main_value"]), o["folds_main"], o["n_folds"]))
    for o in done:
        if (o["criterion"], o["gold"]) == (2, "majority") and o["test_value"] is not None:
            add("App. E.4", "criterion 2, human-majority labels: value of JudgeFolio on the test set", "-0.0010", f(o["test_value"]))
    if len(done) == len(TABLE_E4):
        add("App. E.4", "configurations with 17 candidates in which JudgeFolio is the candidate selected on the full training set (the paper: 1 of all 12)", "1",
            "%d" % sum(o["selected"] == 0 for o in done))


def constants_rows(results, data_dir, add, note):
    for gold in CONST.GOLD_STANDARDS:
        try:
            o = CC.summarize(results, gold, data_dir)
        except C.MissingResults:
            note("the results of calibrate_constants.py --gold %s are not there: its rows are skipped" % gold); continue
        b, k0, nu, band = TABLE_B2[gold]; q = np.quantile(o["refits"], [0.05, 0.95]); per = list(o["nu_by_budget"].values()); g = GOLD_NAME[gold]
        if gold == "majority":
            add("App. B.2", "training set: tasks, data sources", "197, 138", "%d, %d" % (o["n_tasks"], o["n_sources"]))
        add("Table B.2", "prior alignment b (%s)" % g, b, "%.4f" % o["b"])
        add("Table B.2", "noise-to-signal ratio kappa0 (%s)" % g, k0, "%.2f" % o["kappa0"])
        add("Table B.2, Figure E.3", "prior strength nu (%s)" % g, nu, "%.1f" % o["nu"])
        add("Table B.2, App. B.2", "nu re-estimated on 4/5 of the data sources, 5%% and 95%% quantiles (%s)" % g, band, "[%.0f, %.0f]" % tuple(q))
        if gold == "majority":
            add("App. B.2", "number of re-estimates of nu", "1,000", "{:,}".format(len(o["refits"])))
            add("App. B.2", "minimizer determined separately for each k: smallest and largest", "172 to 971", "%.0f to %.0f" % (min(per), max(per)))
            add("App. B.2", "the minimizer of the total loss falls within this range", "yes", "yes" if min(per) <= o["nu"] <= max(per) else "no")


def collect(results, data_dir=None):
    """List of (location, quantity, value in the paper, recomputed value) and the list of notes on skipped sections."""
    out, notes = [], []; add = lambda loc, what, paper, value: out.append((loc, what, paper, value))
    for part in (downstream_rows, optimism_rows, constants_rows):
        part(results, data_dir, add, notes.append)
    return out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    rows, notes = collect(a.results, a.data_dir)
    for n in notes:
        print("(%s)" % n)
    fp = os.path.join(C.tables_dir(a.results), "downstream_calibration_numbers.csv")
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
