"""Optimism from selecting the method on the training set (Appendix E.4,
Table E.4): the six configurations with 17 candidates.

The candidates are JudgeFolio and 16 changes to it: the 9 rows of Figure 3a
other than the row without both priors, the dispersion fixed at sigma_0, and
the 6 rows of Table E.1. A candidate is selected by one of three criteria on
Sharpe paired differences on the coarse grid of budgets
(judgefolio/optimism.py). Each of the 23 families is left out in turn, the
candidate is selected on the data sources of the other families, each task
takes the candidate selected when its family was left out, and the criterion
is computed on the assembled table (the leave-one-family-out estimate, with
a family-clustered bootstrap 95% interval). The optimism is the criterion
value of the candidate selected on the full training set minus this estimate.

The second candidate set of the paper (75 candidates) adds, among others, two
other main-method settings saved during development with their changes. The
paper does not define these settings and they are not part of this
directory, so the six rows of Table E.4 with 75 candidates, and the ranges
over all 12 configurations in the text of Appendix E.4, are not recomputed.

Nothing is evaluated here. The script reads the per-task results of
  run_evaluation.py --split all --gold both                       (the reference methods; the test set for the last column)
  run_ablations.py --split train --part variants --gold both      (the candidates)
and stops if they do not cover every task. Output, under `results/tables/`:
  selection_optimism.csv   one row per criterion and gold standard: selected
      candidate, apparent value, leave-one-family-out estimate and interval,
      optimism (also in percent of the apparent value), criterion value of
      JudgeFolio on the training set and on the test set, number of folds in
      which JudgeFolio is selected

Examples (run from code/):
  python experiments/selection_optimism.py
  python experiments/selection_optimism.py --gold majority
"""
import argparse

import numpy as np

import ablation_tables as AT
import common as C
import supplement_common as SC
from judgefolio import constants as CONST, optimism as OPT, variants as VA

JF = "JudgeFolio"
CHANGES = ["no correlation prior", "no skill prior", "b = 0", "raw-accuracy direction", "all-task direction", "same-family direction",
           "dispersion not capped", "equal variances", "prior covariance only",        # Figure 3a without the row "no prior"
           "dispersion fixed",                                                         # the dispersion fixed at sigma_0
           "b halved", "b doubled", "kappa0 halved", "kappa0 doubled", "nu halved", "nu doubled"]   # Table E.1
CANDIDATES = [JF] + [JF + VA.SEP + c for c in CHANGES]
GOLD_NAME = {"majority": "Human-majority labels", "expert": "Expert labels"}
HEAD = ["candidates", "criterion", "gold", "selected_on_full_training_set", "apparent_value", "leave_one_family_out_estimate", "ci_low", "ci_high", "optimism",
        "optimism_percent_of_apparent", "judgefolio_value", "judgefolio_value_test", "folds_selecting_judgefolio", "n_folds"]


def test_values(results, gold, data_dir=None):
    """Criterion values of JudgeFolio on the test set ({criterion: value}); None without test results."""
    try:
        res = C.load_results(results, "test", gold, "entropy", need_extras=False, data_dir=data_dir)
    except C.MissingResults:
        return None
    jd = [C.BUDGETS.index(k) for k in OPT.BUDGETS]; U = res["U"]["sharpe"][:, jd]
    M = OPT.median_table({r: (U[:, :, C.COL[JF]] - U[:, :, C.COL[r]])[:, :, None] for r in OPT.REFERENCES})
    return {c: float(OPT.criterion(M, c)[0]) for c in OPT.CRITERIA}


def configurations(results, gold, data_dir=None):
    """The three configurations (one per criterion) of one gold standard: list of dicts."""
    res = AT.load(results, "train", gold, data_dir, parts=("variants",)); S = res["T"]["sharpe"]
    assert list(AT.KB) == list(OPT.BUDGETS)
    T = np.stack([S[c] for c in CANDIDATES], 2); R = {r: S[r] for r in OPT.REFERENCES}; tv = test_values(results, gold, data_dir); out = []
    for c in OPT.CRITERIA:
        o = OPT.selection_optimism(T, R, res["ui"], res["groups"], res["families"], c)
        o.update(criterion=c, gold=gold, n_candidates=len(CANDIDATES), selected_name=CANDIDATES[o["selected"]], n_folds=len(o["folds"]), test_value=None if tv is None else tv[c],
                 n_tasks=len(res["names"]), n_sources=res["nu"])
        out.append(o)
    return out


def write_table(results, rows):
    f = lambda v: "" if v is None else "%.6f" % v
    body = [[o["n_candidates"], o["criterion"], o["gold"], o["selected_name"], f(o["apparent"]), f(o["estimate"]), f(o["interval"][0]), f(o["interval"][1]), f(o["optimism"]),
             "%.1f" % (100 * o["optimism"] / o["apparent"]), f(o["main_value"]), f(o["test_value"]), o["folds_main"], o["n_folds"]] for o in rows]
    return SC.write_table(results, "selection_optimism.csv", HEAD, body)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", default="both", choices=list(CONST.GOLD_STANDARDS) + ["both"])
    ap.add_argument("--data-dir", default=None, help="the data/ directory (default: ../data relative to code/)")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS, help="results directory (default: code/results)")
    a = ap.parse_args(); golds = CONST.GOLD_STANDARDS if a.gold == "both" else (a.gold,)
    rows = [o for g in golds for o in configurations(a.results, g, a.data_dir)]; rows.sort(key=lambda o: (o["criterion"], CONST.GOLD_STANDARDS.index(o["gold"])))
    write_table(a.results, rows)
    print("Optimism from selecting the method (Table E.4, %d candidates; training set: %d tasks, %d data sources)" % (len(CANDIDATES), rows[0]["n_tasks"], rows[0]["n_sources"]))
    print("  %-4s %-22s %-38s %9s %9s %20s %9s %10s %6s" % ("crit", "gold labels", "selected on the full training set", "apparent", "estimate", "95% interval", "optimism", "JudgeFolio", "folds"))
    for o in rows:
        print("  %-4d %-22s %-38s %+9.4f %+9.4f %20s %+9.4f %+10.4f %3d/%d" % (o["criterion"], GOLD_NAME[o["gold"]], o["selected_name"], o["apparent"], o["estimate"],
                                                                         "[%+.4f, %+.4f]" % tuple(o["interval"]), o["optimism"], o["main_value"], o["folds_main"], o["n_folds"]))
    for o in rows:
        if o["test_value"] is not None:
            print("  criterion %d, %s: JudgeFolio on the test set %+.4f" % (o["criterion"], GOLD_NAME[o["gold"]], o["test_value"]))


if __name__ == "__main__":
    main()
