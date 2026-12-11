"""The numbers of the main text (abstract, Sections 1 and 4 to 6), recomputed
from the per-task files of `run_evaluation.py` and listed next to the values
printed in the paper.

Covered: the main results (Section 4.2, Table 1), the comparison of the
versions (Sections 4.3 and 4.5), the reference portfolio, the label savings,
and item selection (Section 4.4), the robustness to removing a family
(Section 4.5), and the statements of Section 6. Not covered, because they come
from the experiments of the appendix: the ablation of the single priors and
Figure 3, the raw-accuracy direction, the sensitivity to the constants, the
same-prior baselines, and the downstream evaluation of Section 4.6.

The values of the paper come from all 232 tasks and from priors trained on
all 197 training tasks, which is what `run_evaluation.py` computes.

Needs the results of
  python experiments/run_evaluation.py --gold-dir <dir> --split all --selection both
(human-majority labels). Writes `results/tables/main_text_numbers.csv`.
"""
import argparse
import csv
import os

import numpy as np

import common as C
import label_savings as LS
import paired_differences as PD
from judgefolio import constants as CONST, summary as SM

FULL = CONST.FULL_POOL
JF, JF1, JF0 = "JudgeFolio", "JudgeFolio-1", "JudgeFolio (no prior)"
EQ, OC, BEST, DS = "Equal weights", "One-coin", "Best single judge", "Dawid-Skene"
AGREEMENT_METHODS = [EQ, OC, DS, BEST, JF, JF1]      # the six methods of the main results
F4, F2 = "%+.4f", "%+.2f"


def bn(ks):
    return ", ".join(C.budget_name(k) for k in ks) if ks else "none"


def sig_budgets(stats, sign, budgets=None):
    return [k for k in (budgets or C.BUDGETS) if SM.significance(stats[k]) == sign]


def ci(s, f):
    return "[%s, %s]" % (f % s["ci"][0], f % s["ci"][1])


def med_range(stats, budgets, f):
    v = [stats[k]["median"] for k in budgets]; return "%s to %s" % (f % min(v), f % max(v))


def collect(test, train=None, rand=None):
    """List of (location, quantity, value in the paper, recomputed value).
    test, train: load_results of the test and training sets under entropy
    selection; rand: the test set under random selection (None = skipped)."""
    out = []; add = lambda loc, what, paper, value: out.append((loc, what, paper, value))
    P = PD.all_pairs(test); S = lambda a, b: P[(a, b)]["sharpe"]; A = lambda a, b: P[(a, b)]["accuracy"]
    U = test["U"]; col = C.COL; KB = C.BUDGETS; j0, jF = KB.index(0), KB.index(FULL)

    # ---- Section 4.1
    add("Sec. 4.1", "test tasks / families / data sources", "35 / 21 / 32", "%d / %d / %d" % (len(test["names"]), len(set(test["families"])), test["nu"]))
    e = U["sharpe"][:, j0, col[EQ]]
    add("Sec. 4.1", "Sharpe of equal weights across data sources, min to max", "0.13 to 5.35", "%.2f to %.2f" % (np.nanmin(e), np.nanmax(e)))
    add("Sec. 4.1", "smallest labeling pool of a task over its splits, min to max across tasks", "223 to 475", "%d to %d" % (test["pool_min"].min(), test["pool_min"].max()))

    # ---- Abstract, Sections 1, 4.2, 5: Sharpe
    pos = [(v, b, k) for v in PD.VERSIONS for b in PD.BASELINES for k in KB if S(v, b)[k] is not None]
    add("Abstract, Sec. 4.2", "version-baseline-budget cells with a positive median Sharpe difference", "150 of 150",
        "%d of %d" % (sum(S(v, b)[k]["median"] > 0 for v, b, k in pos), len(pos)))
    for v in PD.VERSIONS:
        add("Sec. 4.2", "%s: budgets significantly above equal weights / best single judge / Dawid-Skene" % v, "19 / 18 / 19",
            " / ".join(str(len(sig_budgets(S(v, b), 1))) for b in (EQ, BEST, DS)))
    add("Abstract, Sec. 4.2, 5", "JudgeFolio: budgets significantly above one-coin (Sharpe)", "5 of 19 (0, 50, 100, 200, full)",
        "%d of 19 (%s)" % (len(sig_budgets(S(JF, OC), 1)), bn(sig_budgets(S(JF, OC), 1))))
    add("Abstract, Sec. 1, 4.2, 5", "JudgeFolio-1: budgets significantly above one-coin (Sharpe)", "17 of 19", "%d of 19" % len(sig_budgets(S(JF1, OC), 1)))
    add("Sec. 4.2", "JudgeFolio minus equal weights, Sharpe, k = 0 and full pool", "+0.0158, +0.1451", "%s, %s" % (F4 % S(JF, EQ)[0]["median"], F4 % S(JF, EQ)[FULL]["median"]))
    ne = lambda m, j: SM.nanmedian(U["n_eff"][:, j, col[m]])
    add("Sec. 4.2", "effective number of judges of unsupervised one-coin (k = 0)", "29.5", "%.1f" % ne(OC, j0))
    s = S(JF, OC)[0]
    add("Sec. 4.2", "JudgeFolio minus one-coin, Sharpe, k = 0 (better/worse sources, interval)", "+0.0179 (23/9) [+0.0019, +0.0322]",
        "%s (%d/%d) %s" % (F4 % s["median"], s["win"], s["lose"], ci(s, F4)))
    s = S(JF, OC)[FULL]
    add("Sec. 1, 4.2, 5", "JudgeFolio minus one-coin, Sharpe, full pool (better/worse sources)", "+0.1006 (31/1)", "%s (%d/%d)" % (F4 % s["median"], s["win"], s["lose"]))
    add("Sec. 4.2", "effective number of judges at the full pool: one-coin / JudgeFolio / JudgeFolio-1", "29.6 / 7.9 / 15.4",
        "%.1f / %.1f / %.1f" % (ne(OC, jF), ne(JF, jF), ne(JF1, jF)))

    # ---- Table 1
    paper_t1 = {
        ("sharpe", EQ, JF): "+0.0158* +0.0656* +0.1041* +0.1100* +0.1344* +0.1451*", ("sharpe", EQ, JF1): "+0.0304* +0.0682* +0.0940* +0.1163* +0.1145* +0.1146*",
        ("sharpe", OC, JF): "+0.0179* +0.0039 +0.0104* +0.0254* +0.0628* +0.1006*", ("sharpe", OC, JF1): "+0.0263* +0.0085* +0.0062* +0.0140* +0.0319* +0.0673*",
        ("accuracy", EQ, JF): "+0.06 +0.61* +0.93* +1.92* +1.75* +1.97*", ("accuracy", EQ, JF1): "+0.18 +1.04* +1.46* +1.61* +1.39* +1.36*",
        ("accuracy", OC, JF): "+0.10 +0.02 +0.26* +0.54* +1.05* +1.81*", ("accuracy", OC, JF1): "+0.20 +0.09 +0.11* +0.39* +0.70* +1.19*"}
    for (metric, base, v), paper in paper_t1.items():
        f = F4 if metric == "sharpe" else F2; cells = [P[(v, base)][metric][k] for k in C.TABLE_BUDGETS]
        add("Table 1", "%s minus %s, %s, k = 0, 10, 50, 100, 200, full" % (v, base.lower(), metric), paper,
            " ".join((f % c["median"]) + ("*" if SM.significance(c) else "") for c in cells))

    # ---- Section 4.2: accuracy
    sg = sig_budgets(A(JF, EQ), 1)
    add("Sec. 4.2", "JudgeFolio: budgets with a significant accuracy gain over equal weights; every budget of 10 or more among them", "11 of 19; yes",
        "%d of 19; %s" % (len(sg), "yes" if all(k in sg for k in KB if k >= 10 or k == FULL) else "no"))
    red = []
    for k in (10, 50, 100):
        j = KB.index(k); red.append(SM.relative_error_reduction(A(JF, EQ)[k]["median"], SM.nanmedian(U["accuracy"][:, j, col[EQ]])))
    add("Abstract, Sec. 1, 4.2", "relative reduction of the error rate against equal weights, k = 10, 50, 100", "3.7%, 5.6%, 11.5%", ", ".join("%.1f%%" % r for r in red))
    s = A(JF, EQ)[0]
    add("Sec. 4.2", "JudgeFolio minus equal weights, accuracy (pp), k = 0", "+0.06 [-0.40, +0.85]", "%s %s" % (F2 % s["median"], ci(s, F2)))
    ag = SM.difference_agreement_all_pairs(U["sharpe"], U["accuracy"], [col[m] for m in AGREEMENT_METHODS])
    add("Sec. 4.2", "Sharpe and accuracy differences: Spearman correlation, share with the same sign", "0.76, 81%", "%.2f, %.0f%%" % (ag["spearman"], 100 * ag["same_sign"]))
    s = A(JF, OC)[FULL]
    add("Sec. 5", "JudgeFolio minus one-coin, accuracy (pp), full pool", "+1.81", F2 % s["median"])

    # ---- Section 4.3: the two versions
    low = [k for k in KB if 0 <= k <= 50]; high = [100, 200, FULL]; d = S(JF, JF1)
    add("Sec. 4.3", "JudgeFolio minus JudgeFolio-1, Sharpe, k <= 50: range of medians; budgets significantly below", "-0.0122 to -0.0004; 2",
        "%s; %d" % (med_range(d, low, F4), len(sig_budgets(d, -1, low))))
    add("Sec. 4.3", "JudgeFolio minus JudgeFolio-1, Sharpe, k = 100, 200, full pool", "+0.0048 +0.0154* +0.0231*",
        " ".join((F4 % d[k]["median"]) + ("*" if SM.significance(d[k]) else "") for k in high))
    da = A(JF, JF1)
    add("Sec. 4.3", "JudgeFolio minus JudgeFolio-1, accuracy (pp), k >= 100: range; budgets significantly above", "+0.19 to +0.53; 3",
        "%s; %d" % (med_range(da, high, F2), len(sig_budgets(da, 1, high))))

    # ---- Section 4.4
    if "reference" in test:
        g = SM.gap_closed(test["T"]["sharpe"][:, jF, col[JF]], test["T"]["sharpe"][:, j0, col[EQ]], test["reference"], test["ui"], test["nu"])
        add("Sec. 4.4", "gap between equal weights and the reference portfolio closed by JudgeFolio at the full pool (median)", "100%", "%.0f%%" % (100 * g))
    sv = LS.savings(test)[JF1]
    add("Sec. 4.4", "labels JudgeFolio-1 needs to match one-coin with 10 labels; saving", "6.2; 38%", "%s; %s" % (
        "n/a" if sv[10]["k_needed"] is None else "%.1f" % sv[10]["k_needed"], "n/a" if sv[10]["saving_pct"] is None else "%.0f%%" % sv[10]["saving_pct"]))
    pct = [sv[k]["saving_pct"] for k in (5, 10, 20)]; hi = [sv[k]["k_needed_ci"][1] for k in (5, 10, 20)]
    add("Abstract, Sec. 1, 4.4", "saving of JudgeFolio-1 at one-coin budgets 5, 10, 20; upper interval bounds below the budgets", "38-43%; yes",
        "%s; %s" % ("n/a" if None in pct else "%.0f-%.0f%%" % (min(pct), max(pct)), "yes" if all(h is not None and h < k for h, k in zip(hi, (5, 10, 20))) else "no"))
    if rand is not None:
        r = C.paired(rand, JF, OC)
        add("Sec. 4.4", "budgets with JudgeFolio significantly above one-coin: entropy selection, random selection", "5, 15",
            "%d, %d" % (len(sig_budgets(S(JF, OC), 1)), len(sig_budgets(r, 1))))

    # ---- Section 4.5: JudgeFolio (no prior), robustness
    d0 = S(JF, JF0); lab = [k for k in KB if k != 0]
    cost = {k: -d0[k]["median"] for k in C.COARSE_BUDGETS}; kmax = max(cost, key=lambda k: abs(cost[k]))
    add("Sec. 4.5", "largest Sharpe loss from removing both priors over the 10 coarse budgets (budget)", "0.0219 (k = 2)", "%.4f (k = %s)" % (abs(cost[kmax]), C.budget_name(kmax)))
    add("Sec. 4.5", "JudgeFolio minus JudgeFolio (no prior), Sharpe, k = 0", "+0.0158*", (F4 % d0[0]["median"]) + ("*" if SM.significance(d0[0]) else ""))
    add("Sec. 4.5", "with labeled items: budgets with JudgeFolio significantly above / below JudgeFolio (no prior), Sharpe", "2 / 0",
        "%d / %d" % (len(sig_budgets(d0, 1, lab)), len(sig_budgets(d0, -1, lab))))
    a0 = A(JF, JF0)
    add("Sec. 4.5", "JudgeFolio minus JudgeFolio (no prior), accuracy (pp): significant budgets; range of medians", "0; -0.05 to +0.17",
        "%d; %s" % (len(sig_budgets(a0, 1)) + len(sig_budgets(a0, -1)), med_range(a0, KB, F2)))
    lofo = {b: min(SM.leave_one_family_out(C.difference(test, JF, b)[:, KB.index(k)], test["groups"])["min"] for k in C.COARSE_BUDGETS) for b in (EQ, OC)}
    add("Sec. 4.5", "median Sharpe difference of JudgeFolio stays positive at the 10 coarse budgets after removing any one family: against equal weights, one-coin",
        "yes, yes", ", ".join("yes" if lofo[b] > 0 else "no" for b in (EQ, OC)))

    # ---- training set (Sections 4.3 and 4.5)
    if train is not None:
        t1 = C.paired(train, JF, JF1); t0 = C.paired(train, JF, JF0)
        add("Sec. 4.3", "training set: budgets with JudgeFolio significantly above JudgeFolio-1 (Sharpe)", "200, full", bn(sig_budgets(t1, 1)))
        add("Sec. 4.5", "training set: budgets k <= 100 (of 17) with JudgeFolio significantly above JudgeFolio (no prior)", "17",
            "%d" % len(sig_budgets(t0, 1, [k for k in KB if 0 <= k <= 100])))

    # ---- Section 6
    T = test["T"]["sharpe"]; fam = np.array(test["families"]); g0 = T[:, j0, col[JF]] - T[:, j0, col[EQ]]
    neg = [f for f in sorted(set(fam.tolist())) if np.nanmean(g0[fam == f]) < 0]
    add("Sec. 6", "families (of all) where JudgeFolio is below equal weights in Sharpe at k = 0", "5 of 21", "%d of %d" % (len(neg), len(set(fam.tolist()))))
    if "alignment" in test:
        ic = SM.to_units(test["alignment"], test["ui"], test["nu"]); ok = np.isfinite(ic) & (ic < 0)
        s = SM.paired_stat(C.difference(test, JF, EQ, "accuracy")[ok, j0], test["groups"][ok])
        add("Sec. 6", "data sources with negative prior alignment; JudgeFolio minus equal weights there, accuracy (pp), k = 0", "13; -0.60",
            "%d; %s" % (int(ok.sum()), "n/a" if s is None else F2 % s["median"]))
        nfs = SM.to_units(test["n_family_sources"], test["ui"], test["nu"]); few = nfs < 5
        below = {v: [k for k in C.COARSE_BUDGETS if SM.nanmedian(C.difference(test, v, OC)[few, KB.index(k)]) < 0] for v in PD.VERSIONS}
        add("Sec. 6", "data sources with 1 to 4 same-family training sources; coarse budgets with a negative median against one-coin: JudgeFolio; JudgeFolio-1",
            "14; 1, 2, 5; 1, 2, 5", "%d; %s; %s" % (int(few.sum()), bn(below[JF]), bn(below[JF1])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args(); gold = "majority"

    def get(split, selection):
        try:
            return C.load_results(a.results, split, gold, selection)
        except C.MissingResults:
            print("(no results for the %s set under %s selection: those rows are skipped)" % (split, selection)); return None
    test = C.load_results(a.results, "test", gold, "entropy")
    rows = collect(test, get("train", "entropy"), get("test", "random"))
    fp = os.path.join(C.tables_dir(a.results), "main_text_numbers.csv")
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
