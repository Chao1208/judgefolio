"""Calibration of the tilt strength lambda_psi of JudgeFolio-1 (Appendix B.2,
"Calibration of lambda_psi"; Supplementary Table S13b).

The rule of Section 3.6, lambda_psi = 1 + 3 clip(2 psi, 0, 1), was selected
among 16 candidates on the training tasks. Twelve candidates have the linear
form lo + (hi - lo) clip((psi - start) / 0.5, 0, 1) with intercept lo in
{0.5, 1}, cap hi in {2, 3, 4}, and starting point in {0, 0.2}; four set the
strength to c psi / (1 - psi), c in {1, 2, 3, 4}. The criterion is the Sharpe
gain over equal weights at k = 25, averaged over the tasks of a family and
then taken as the median over families; ties go to the candidate listed
first. This script recomputes the criterion of the 16 candidates and of three
larger caps (5, 6, 8) that were examined afterwards, the selection, the
selection after leaving one family out, the family-clustered bootstrap
intervals of the increase of the criterion with the larger caps, and the
paired differences over training data sources between the cap of 8 and the
selected rule at each budget. It also reports the realized values of
lambda_psi under the rule of the paper.

Every rule uses the direction of Eq. (11) and the weights of Eq. (13); at
k = 0 the strength is 1 for every rule, and the weights are equal when the
level m of Eq. (B.4) is not positive (Appendix B.3). Splits and item
selection are those of the main evaluation (entropy selection, 19 budgets).

Needs the gold labels of all 232 tasks (see run_evaluation.py). One file per
task, `results/tilt_strength/<gold>/<task>.npz`:
  strength, reliability   (splits, 19) lambda_psi of the paper's rule and psi-hat
  sharpe                  training tasks only: (splits, 19, 1 + rules) Sharpe
                          ratio on the evaluation set of equal weights and of
                          each rule; `rules` holds the names
  k, pool                 (splits, 19) labeled items; (splits,) pool sizes
The candidates are evaluated on training tasks only. An interrupted run can
be restarted with the same command.

Tables under `results/tables/`:
  tilt_strength_calibration_<gold>.csv   criterion of every rule, whether it
      is a candidate, the selected rule, the number of leave-one-family-out
      calibrations that select each rule, and, for the larger caps, the
      interval of the increase of the criterion over the selected rule
  tilt_strength_larger_cap_<gold>.csv    cap 8 minus the selected rule: paired
      Sharpe differences over training data sources at each budget
  tilt_strength_realized_<split>_<gold>.csv   median and quartiles over data
      sources of lambda_psi at each budget

Examples (run from code/):
  python experiments/tilt_strength_calibration.py --gold-dir my_gold --gold both --procs 8
  python experiments/tilt_strength_calibration.py --summary-only
"""
import argparse

import numpy as np

import common as C
import supplement_common as SC
from judgefolio import constants as CONST, methods as MT, metrics as MX, summary as SM, supplement as SP

ANALYSIS = "tilt_strength"
RULES = list(SP.STRENGTH_CANDIDATES) + list(SP.STRENGTH_LARGER_CAPS)
RULE_NAMES = [SP.strength_name(r) for r in RULES]
N_CANDIDATES = len(SP.STRENGTH_CANDIDATES)
SELECTED = SP.strength_name(SP.STRENGTH_SELECTED)
CRITERION_BUDGET = 25


def compute(task, s):
    splits = SC.task_splits(task, s["seeds"][task.name])
    if splits is None:
        return None
    prior, p = s["priors"][task.name], task.n_judges; train = task.split == "train"; eq = np.ones(p) / p
    sh = (len(splits), len(C.BUDGETS)); STRENGTHS, PSI = np.full(sh, np.nan), np.full(sh, np.nan); KK = np.zeros(sh, int)
    S = np.full(sh + (1 + len(RULES),), np.nan)
    for i, r in enumerate(splits):
        ev = r["ev"]
        for j, k0 in enumerate(C.BUDGETS):
            k = SC.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k:
                continue
            seq = np.asarray(r["seq"][:k], int); X, M = task.R[seq], task.M[seq]
            zS, STRENGTHS[i, j], PSI[i, j] = MT.labeled_evidence(task.V[seq], task.y[seq], task.Kc)
            if train:
                m = MT.posterior_mean(X, M, prior, task.kbar)["m"]; z = SP.judgefolio1_direction(k, prior, zS)
                S[i, j] = MX.sharpe(task.R[ev], task.M[ev], np.vstack([eq, SP.rule_weights(z, k, PSI[i, j], RULES, m)]))
    out = dict(strength=STRENGTHS, reliability=PSI, k=KK, pool=np.array([r["pool"] for r in splits]))
    if train:
        out.update(sharpe=S, rules=np.array(RULE_NAMES))
    return out


def run(inputs, results, names, procs=1, context=None, verbose=True):
    return SC.run(ANALYSIS, compute, inputs, results, names, procs, context, verbose)


def calibration(results, gold="majority", data_dir=None):
    """The calibration on the training tasks: dict with
      n_tasks, n_families, n_sources
      criterion[rule]            at k = 25
      selected, next_best        among the 16 candidates
      leave_one_family_out       rule -> number of families whose removal selects it
      larger_caps[rule]          dict(criterion, increase_ci): interval of the
                                 increase of the criterion over the selected rule
      cap8_minus_selected[budget]   paired_stat over training data sources"""
    res = SC.load(results, ANALYSIS, "train", gold, data_dir); assert all([str(x) for x in z["rules"]] == RULE_NAMES for z in res["Z"])
    T = SC.task_level(res, "sharpe"); G = T[:, :, 1:] - T[:, :, :1]; fam = np.array(res["families"]); jc = C.BUDGETS.index(CRITERION_BUDGET)
    sc = SP.calibration_criterion(G[:, jc], fam); cand = np.arange(N_CANDIDATES); sel = int(cand[SP.first_argmax(sc[cand])]); fams = SP.family_means(G[:, jc], fam)[0]
    lofo = [int(cand[SP.first_argmax(SP.calibration_criterion(G[:, jc], fam, f)[cand])]) for f in fams]
    nxt = max((c for c in cand if c != sel), key=lambda c: sc[c]); U = SC.source_level(res, T); i8 = RULE_NAMES.index("linear(1,8,0)")
    return dict(n_tasks=len(res["names"]), n_families=len(fams), n_sources=res["nu"], criterion=dict(zip(RULE_NAMES, map(float, sc))),
                selected=RULE_NAMES[sel], next_best=RULE_NAMES[nxt], leave_one_family_out={RULE_NAMES[c]: lofo.count(c) for c in sorted(set(lofo))},
                larger_caps={RULE_NAMES[c]: dict(criterion=float(sc[c]), increase_ci=SP.criterion_difference_interval(G[:, jc], fam, c, sel))
                             for c in range(N_CANDIDATES, len(RULES))},
                cap8_minus_selected=SC.paired(U[:, :, 1 + i8] - U[:, :, 1 + sel], res["groups"], C.BUDGETS))


def realized(results, split, gold="majority", data_dir=None):
    """Realized lambda_psi of the paper's rule: {budget: dict(median, q25, q75)} over data sources."""
    res = SC.load(results, ANALYSIS, split, gold, data_dir); U = SC.source_level(res, SC.task_level(res, "strength")); out = {}
    for j, k in enumerate(C.BUDGETS):
        x = U[:, j]; x = x[np.isfinite(x)]
        out[k] = dict(n_sources=int(len(x)), median=float(np.median(x)), q25=float(np.percentile(x, 25)), q75=float(np.percentile(x, 75))) if len(x) else None
    return out


def write_calibration(results, gold, o):
    rows = []
    for i, r in enumerate(RULE_NAMES):
        lc = o["larger_caps"].get(r)
        rows.append([r, int(i < N_CANDIDATES), "%.6f" % o["criterion"][r], int(r == o["selected"]), o["leave_one_family_out"].get(r, 0) if i < N_CANDIDATES else "",
                     "" if lc is None else "%.6f" % lc["increase_ci"][0], "" if lc is None else "%.6f" % lc["increase_ci"][1]])
    f1 = SC.write_table(results, "tilt_strength_calibration_%s.csv" % gold,
                        ["rule", "candidate", "criterion", "selected", "leave_one_family_out_selections", "increase_ci_low", "increase_ci_high"], rows)
    f2 = SC.write_table(results, "tilt_strength_larger_cap_%s.csv" % gold, SC.PAIR_HEAD, SC.pair_rows("train", "linear(1,8,0) - %s" % o["selected"], "sharpe", o["cap8_minus_selected"]))
    return f1, f2


def write_realized(results, split, gold, o):
    return SC.write_table(results, "tilt_strength_realized_%s_%s.csv" % (split, gold), ["budget", "n_sources", "median", "q25", "q75"],
                          [[C.budget_name(k)] + ([""] * 4 if v is None else [v["n_sources"]] + ["%.4f" % v[q] for q in ("median", "q25", "q75")]) for k, v in o.items()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    SC.arguments(ap)
    ap.add_argument("--gold", default="majority", choices=list(CONST.GOLD_STANDARDS) + ["both"])
    a = ap.parse_args()
    for gold in (CONST.GOLD_STANDARDS if a.gold == "both" else (a.gold,)):
        if not a.summary_only:
            inputs = C.load_inputs(gold, a.data_dir, a.gold_dir)
            for split in SC.split_list(a.split):
                run(inputs, a.results, SC.task_names(inputs, split), a.procs)
        if "train" in SC.split_list(a.split):
            o = calibration(a.results, gold, a.data_dir); write_calibration(a.results, gold, o)
            print("%s labels: %d training tasks, %d families; criterion at k = %d" % (gold, o["n_tasks"], o["n_families"], CRITERION_BUDGET))
            print("  selected %s (%.4f); next candidate %s (%.4f); leave-one-family-out selections: %s" % (
                o["selected"], o["criterion"][o["selected"]], o["next_best"], o["criterion"][o["next_best"]],
                ", ".join("%s in %d of %d" % (r, n, o["n_families"]) for r, n in o["leave_one_family_out"].items())))
            for r, v in o["larger_caps"].items():
                print("  %s: criterion %.4f, increase over the selected rule [%+.5f, %+.5f]" % (r, v["criterion"], v["increase_ci"][0], v["increase_ci"][1]))
            sg = SC.significant_budgets(o["cap8_minus_selected"], 1)
            print("  linear(1,8,0) significantly above %s at the budgets: %s" % (o["selected"], ", ".join(C.budget_name(k) for k in sg) or "none"))
        for split in SC.split_list(a.split):
            r = realized(a.results, split, gold, a.data_dir); write_realized(a.results, split, gold, r)
            print("  realized lambda_psi, %s set, median over data sources: %s" % (split, ", ".join("%s: %.2f" % (C.budget_name(k), r[k]["median"]) for k in (0, 1, 10, 100, CONST.FULL_POOL))))


if __name__ == "__main__":
    main()
