"""Tables of the ablations, of the sensitivity to the constants, and of the
baselines with a training prior (Section 4.5; Appendices C.4 and E.1 to E.3;
Supplementary Tables S5, S7 to S9, S16, S19, and S20).

Reads the per-task files of `run_ablations.py` and, for the seven methods of
the main evaluation, those of `run_evaluation.py` (entropy selection), and
writes under `results/tables/`
  ablation_pairs_<split>_<gold>.csv
      one row per comparison, metric, and budget, with the columns of
      paired_<...>.csv (`paired_differences.py`) and a first column `group`:
        judgefolio      a variant of JudgeFolio minus JudgeFolio (Figures 3a
                        and E.1a, Tables E.1, S7, S20), and JudgeFolio
                        (no prior) minus JudgeFolio
        judgefolio1     a variant of JudgeFolio-1 minus JudgeFolio-1 (Figures
                        3b and E.1b, Tables E.2 and S8)
        no_prior        the two single-prior variants minus JudgeFolio (no prior)
        steps           each step of Appendix E.3 minus the previous one
                        (Tables E.3 and S9)
        raw_direction   the raw direction with b re-estimated (Tables S16a, S16b)
        training_accuracy   JudgeFolio and JudgeFolio-1 minus each baseline
                        with training accuracy, and these baselines minus equal
                        weights (Tables C.7 and S5)
        skill_prior     the same for the baselines with the skill prior of
                        JudgeFolio, and these baselines minus one-coin and
                        minus their counterparts with training accuracy
                        (Figure C.5, Table S19)
  ablation_levels_<split>_<gold>.csv
      one row per column, metric (sharpe, accuracy, n_eff), and budget: the
      median and the mean over data sources of the column's own value
  raw_direction_<split>_<gold>.csv
      the terms of Eq. (A.9) for five directions and the split of the Sharpe
      change into mean and standard deviation (Tables S16c to S16f): median
      over data sources, and the paired differences raw minus residual
and prints Tables E.1, E.2, E.3, and C.7 (on the training set: S7, S8, S9, S5).

The penalty strength tau of the ridge stacking is selected on the training
set (controls.select_tau): the script applies the rule to the training-set
results of `run_ablations.py --part controls` in the results directory. If
they are not there, the rows of the two ridge stackings are left out and the
script says so; --tau sets the penalty strength by hand instead.

Examples (run from code/):
  python experiments/ablation_tables.py
  python experiments/ablation_tables.py --split train
  python experiments/ablation_tables.py --tau 0.3      # ridge stacking with a given penalty strength
"""
import argparse
import csv
import os

import numpy as np

import common as C
import run_ablations as RA
from judgefolio import constants as CONST, controls as CT, data as JD, summary as SM, variants as VA

KB = C.COARSE_BUDGETS
METRICS = ("sharpe", "accuracy")
JF, JF1, JF0, EQ, OC, DS = "JudgeFolio", "JudgeFolio-1", "JudgeFolio (no prior)", "Equal weights", "One-coin", "Dawid-Skene"
V = lambda method, change: method + VA.SEP + change
RIDGE = {"training_accuracy": "Ridge stacking (training accuracy)", "skill_prior": "Ridge stacking (skill prior)"}   # the column with the selected tau
TA = CT.TRAINING_ACCURACY_CONTROLS; SK = CT.SKILL_PRIOR_CONTROLS
# the seven baselines of Table C.7 and the five of Figure C.5, in the order of the paper
TABLE_C7 = [TA[0], TA[1], TA[2], RIDGE["training_accuracy"], DS, TA[-2], TA[-1]]
FIGURE_C5 = [SK[0], SK[1], SK[2], RIDGE["skill_prior"], SK[-1]]
CHAIN = [JF1] + VA.STEPS + [JF]
STEP_NAMES = ["(1) Size: lambda_psi -> dispersion of the posterior mean", "(2) Score: per-class shrinkage -> raw accuracy",
              "(3) Evidence: standardized score -> sample mean", "(4) Noise: cross-sectional model value -> Bernoulli variance",
              "(5) Dispersion: sigma_0 -> estimated from labeled items", "(6) Variances: equal -> per judge",
              "(7) Covariance: prior only -> combined with labeled items"]


# ---------------- reading the results ----------------
def load_part(results, split, gold, part, data_dir=None):
    """Read the files of one part of run_ablations.py for one split. Raises
    common.MissingResults if there is none and stops unless every task of the
    split has a file. Returns a dict with names,
    units, families, columns, the task-level arrays T[q] (tasks, budgets,
    columns) for q in sharpe, accuracy (percent), n_eff, and `files`, the
    opened file of each evaluated task."""
    rows = JD.read_tasks(data_dir or JD.default_data_dir()); want = sorted(r["task"] for r in rows if r["split"] == split)
    files = [RA.ablation_file(results, gold, part, n) for n in want]; absent = [n for n, f in zip(want, files) if not os.path.exists(f)]
    if len(absent) == len(want):
        raise C.MissingResults("no result files of run_ablations.py (part %s, split=%s, gold=%s) under %s; run run_ablations.py first" % (part, split, gold, results))
    if absent:
        raise SystemExit("the results of run_ablations.py (part %s, split=%s, gold=%s) under %s cover %d of the %d tasks of the split; the summaries are computed "
                         "from all of them. Run run_ablations.py for the whole split (missing: %s)"
                         % (part, split, gold, results, len(want) - len(absent), len(want), ", ".join(absent[:5]) + (", ..." if len(absent) > 5 else "")))
    rec = []
    for n, f in zip(want, files):
        z = np.load(f, allow_pickle=False)
        assert str(z["split"]) == split and [int(k) for k in z["budgets"]] == KB, f
        if bool(z["evaluable"]):
            r = dict(name=n, unit=str(z["source_unit"]), family=str(z["family"]), z=z, columns=[str(c) for c in z["columns"]])
            for q in ("sharpe", "accuracy", "n_eff"):
                r[q] = SM.mean_over_splits(z[q], z["k"], z["pool"])
            r["accuracy"] = 100 * r["accuracy"]; rec.append(r)
    assert all(r["columns"] == rec[0]["columns"] for r in rec)
    return dict(names=[r["name"] for r in rec], units=[r["unit"] for r in rec], families=[r["family"] for r in rec], columns=rec[0]["columns"],
                T={q: np.array([r[q] for r in rec]) for q in ("sharpe", "accuracy", "n_eff")}, files=[r["z"] for r in rec])


def load(results, split, gold="majority", data_dir=None, parts=RA.PARTS):
    """The results of one split on the coarse grid: the seven methods of
    run_evaluation.py and every column of run_ablations.py. Returns a dict with
      names, units, families, unit_names, ui, groups, nu   as common.load_results
      U[q][column]   (sources, budgets) values for q in sharpe, accuracy, n_eff
      T[q][column]   (tasks, budgets) values
      variants, controls   the opened per-task files of the two parts
    `parts`: the parts of run_ablations.py to read (default: both).
    """
    main = C.load_results(results, split, gold, "entropy", need_extras=False, data_dir=data_dir); jd = [C.BUDGETS.index(k) for k in KB]
    out = {k: main[k] for k in ("split", "gold", "names", "units", "families", "unit_names", "ui", "groups", "nu")}
    T = {q: {m: main["T"][q][:, jd, i] for i, m in enumerate(C.METHODS)} for q in ("sharpe", "accuracy", "n_eff")}
    for part in parts:
        P = load_part(results, split, gold, part, data_dir)
        if P["names"] != main["names"]:
            raise SystemExit("the tasks of run_ablations.py (part %s) and of run_evaluation.py differ" % part)
        for q in T:
            for i, c in enumerate(P["columns"]):
                if c in T[q]:                    # JudgeFolio and JudgeFolio-1 are computed again by run_ablations.py
                    d = np.abs(P["T"][q][:, :, i] - T[q][c])
                    if np.isfinite(d).any() and np.nanmax(d) > 1e-9:
                        raise SystemExit("%s differs between run_ablations.py and run_evaluation.py (%s, largest difference %.2e): the two were not run "
                                         "on the same data" % (c, q, np.nanmax(d)))
                else:
                    T[q][c] = P["T"][q][:, :, i]
        out[part] = P["files"]
    out["T"] = T; out["U"] = {q: {c: SM.to_units(v, out["ui"], out["nu"]) for c, v in T[q].items()} for q in T}
    return out


def ridge_columns(group):
    names = TA if group == "training_accuracy" else SK
    return [c for c in names if c.startswith("Ridge stacking")]


def select_taus(train):
    """The penalty strength of the two ridge stackings, selected on the
    training-set results `train` (load): {group: (tau, scores)}."""
    out = {}
    for g in RIDGE:
        gain = np.stack([train["U"]["sharpe"][c] - train["U"]["sharpe"][EQ] for c in ridge_columns(g)], 2)
        out[g] = CT.select_tau(gain, KB)
    return out


def set_tau(res, taus):
    """Add the columns RIDGE[group] with the selected tau to res (in place);
    `taus` is the output of taus_for, and no column is added when it is empty."""
    for g, t in taus.items():
        c = ridge_columns(g)[list(CT.TAUS).index(t)]
        for X in (res["U"], res["T"]):
            for q in X:
                X[q][RIDGE[g]] = X[q][c]
    res["taus"] = dict(taus)
    return res


# ---------------- comparisons ----------------
def pair(res, a, b, metric="sharpe"):
    """{budget: summary.paired_stat} of column a minus column b."""
    D = res["U"][metric][a] - res["U"][metric][b]
    return {k: SM.paired_stat(D[:, j], res["groups"]) for j, k in enumerate(KB)}


def comparisons(columns=None):
    """[(group, a, b)]: the comparisons of the csv file (a minus b). With
    `columns`, only the comparisons between columns that are there (the ridge
    stackings are missing when their penalty strength could not be selected)."""
    out = [("judgefolio", v, JF) for v in VA.JUDGEFOLIO_VARIANTS[1:]] + [("judgefolio", JF0, JF)]
    out += [("judgefolio1", v, JF1) for v in VA.JUDGEFOLIO1_VARIANTS[1:]]
    out += [("no_prior", V(JF, "no skill prior"), JF0), ("no_prior", V(JF, "no correlation prior"), JF0)]
    out += [("steps", a, b) for a, b in zip(CHAIN[1:], CHAIN[:-1])]
    for m in (JF, JF1):
        out += [("raw_direction", V(m, "raw-accuracy direction, b re-estimated"), V(m, "raw-accuracy direction"))]
    for g, cols in (("training_accuracy", TABLE_C7), ("skill_prior", FIGURE_C5)):
        out += [(g, m, c) for m in (JF, JF1) for c in cols] + [(g, c, b) for b in (EQ, OC) for c in cols if c != DS]
    out += [("skill_prior", SK[1], TA[0]), ("skill_prior", SK[0], TA[0]), ("skill_prior", SK[-1], TA[-1]), ("skill_prior", SK[2], TA[1])]
    return out if columns is None else [(g, a, b) for g, a, b in out if a in columns and b in columns]


def all_pairs(res):
    """{(a, b): {metric: {budget: paired_stat}}} for comparisons()."""
    return {(a, b): {m: pair(res, a, b, m) for m in METRICS} for _, a, b in comparisons(res["U"]["sharpe"])}


def levels(res):
    """{(column, metric): {budget: dict(n_units, median, mean)}}."""
    out = {}
    for q in ("sharpe", "accuracy", "n_eff"):
        for c, U in res["U"][q].items():
            out[(c, q)] = {}
            for j, k in enumerate(KB):
                x = U[:, j]; x = x[np.isfinite(x)]
                out[(c, q)][k] = dict(n_units=int(len(x)), median=float(np.median(x)) if len(x) else None, mean=float(np.mean(x)) if len(x) else None)
    return out


# ---------------- residual direction versus raw-accuracy direction ----------------
def direction_tables(res):
    """Summaries over data sources of the per-task arrays of the part
    'variants'. Returns a dict with
      terms[d][t]          median over data sources of term t for direction d
      terms_raw_minus_residual[t]   paired_stat of raw minus residual
      decomposition[w][c]  paired_stat of column c for the weights w
      decomposition_pairs[(a, b)][c]   paired_stat of weights a minus weights b
      alignment[d]         median over tasks of the alignment of direction d
                           with the judges' accuracies on the evaluation sets
                           (mean over the splits of a task)
    """
    Z = res["variants"]; ui, nu, g = res["ui"], res["nu"], res["groups"]
    Q = SM.to_units(np.array([z["direction_terms"] for z in Z]), ui, nu); D = SM.to_units(np.array([z["decomposition"] for z in Z]), ui, nu)
    dn, tn = VA.DIRECTIONS, VA.TILT_TERMS; wn, cn = VA.DECOMPOSITION_ROWS, VA.DECOMPOSITION
    iR, iM = dn.index("raw"), dn.index("residual"); dp = [(wn[1], wn[0]), (wn[4], wn[3]), (wn[5], wn[3])]
    with np.errstate(invalid="ignore"):
        A = np.array([np.nanmean(z["alignment"], 0) if np.isfinite(z["alignment"]).any() else np.full(4, np.nan) for z in Z])
    return dict(terms={d: {t: SM.nanmedian(Q[:, i, j]) for j, t in enumerate(tn)} for i, d in enumerate(dn)},
                terms_raw_minus_residual={t: SM.paired_stat(Q[:, iR, j] - Q[:, iM, j], g) for j, t in enumerate(tn)},
                decomposition={w: {c: SM.paired_stat(D[:, i, j], g) for j, c in enumerate(cn)} for i, w in enumerate(wn)},
                decomposition_pairs={(a, b): {c: SM.paired_stat(D[:, wn.index(a), j] - D[:, wn.index(b), j], g) for j, c in enumerate(cn)} for a, b in dp},
                alignment={d: SM.nanmedian(A[:, i]) for i, d in enumerate(dn[:4])})


def prior_items(res):
    """Median over tasks of the number of items the two Beta priors of
    Appendix C.4 are worth: (skill prior, training accuracy)."""
    return (float(np.median([float(z["skill_prior_items"]) for z in res["controls"]])),
            float(np.median([float(z["training_accuracy_items"]) for z in res["controls"]])))


# ---------------- output ----------------
def write_tables(res, results):
    """Write the three csv files of one split; returns (pairs, levels, direction tables, paths)."""
    P, L, DT = all_pairs(res), levels(res), direction_tables(res); tag = "%s_%s" % (res["split"], res["gold"]); d = C.tables_dir(results)
    num = lambda v: "" if v is None else repr(float(v)); fs = [os.path.join(d, "%s_%s.csv" % (n, tag)) for n in ("ablation_pairs", "ablation_levels", "raw_direction")]
    with open(fs[0], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["group", "method", "minus", "metric", "budget", "n_sources", "median", "ci_low", "ci_high", "mean", "n_better", "n_worse", "significant"])
        for g, a, b in comparisons(res["U"]["sharpe"]):
            for m in METRICS:
                for k in KB:
                    s = P[(a, b)][m][k]
                    if s is not None:
                        w.writerow([g, a, b, m, C.budget_name(k), s["n_units"], num(s["median"]), num(s["ci"][0]), num(s["ci"][1]), num(s["mean"]), s["win"], s["lose"], SM.significance(s)])
    with open(fs[1], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["column", "metric", "budget", "n_sources", "median", "mean"])
        for (c, q), v in L.items():
            for k in KB:
                if v[k]["n_units"]:
                    w.writerow([c, q, C.budget_name(k), v[k]["n_units"], num(v[k]["median"]), num(v[k]["mean"])])
    with open(fs[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["table", "row", "quantity", "n_sources", "median", "ci_low", "ci_high", "significant"])
        for dname, v in DT["terms"].items():
            for t, x in v.items():
                w.writerow(["terms", dname, t, res["nu"], num(x), "", "", ""])
        st = lambda tab, row, c, s: w.writerow([tab, row, c, s["n_units"], num(s["median"]), num(s["ci"][0]), num(s["ci"][1]), SM.significance(s)])
        for t, s in DT["terms_raw_minus_residual"].items():
            st("terms", "raw minus residual", t, s)
        for wn, v in DT["decomposition"].items():
            for c, s in v.items():
                st("decomposition", wn, c, s)
        for (a, b), v in DT["decomposition_pairs"].items():
            for c, s in v.items():
                st("decomposition", "%s minus %s" % (a, b), c, s)
        for dname, x in DT["alignment"].items():
            w.writerow(["alignment (median over tasks)", dname, "alignment", len(res["names"]), num(x), "", "", ""])
    return P, L, DT, fs


def text_table(P, rows, title, fmt="%+.4f", metric="sharpe", width=58):
    """A table as text lines. rows: [(label, (a, b))]; * marks an interval that excludes zero."""
    lines = [title, "%-*s" % (width, "") + "".join("%10s" % C.budget_name(k) for k in KB)]
    for lab, key in rows:
        cells = [P[key][metric][k] for k in KB]
        lines.append("%-*s" % (width, lab[:width]) + "".join("%10s" % ("n/a" if s is None else (fmt % s["median"]) + ("*" if SM.significance(s) else " ")) for s in cells))
    return lines


def paper_tables(P, split):
    """Tables E.1, E.2, E.3, and C.7 of the paper (on the training set: S7, S8, S9, S5) as text lines."""
    n = dict(test=("Table E.1", "Table E.2", "Table E.3", "Table C.7"), train=("Supplementary Table S7", "Supplementary Table S8", "Supplementary Table S9", "Supplementary Table S5"))[split]
    sens = ["b halved", "b doubled", "kappa0 halved", "kappa0 doubled"]
    out = text_table(P, [(c, (V(JF, c), JF)) for c in sens + ["nu halved", "nu doubled"]], "%s: JudgeFolio with a constant changed minus JudgeFolio (Sharpe)" % n[0])
    out += [""] + text_table(P, [(c, (V(JF1, c), JF1)) for c in sens + VA.JUDGEFOLIO1_CHANGES[10:16]], "%s: JudgeFolio-1 with a constant changed minus JudgeFolio-1 (Sharpe)" % n[1])
    out += [""] + text_table(P, list(zip(STEP_NAMES, zip(CHAIN[1:], CHAIN[:-1]))), "%s: each replacement minus the previous step (Sharpe)" % n[2])
    out += [""] + text_table(P, [(c, (JF, c)) for c in TABLE_C7 if (JF, c) in P], "%s: JudgeFolio minus baseline with training accuracy (Sharpe)" % n[3])
    if (JF, RIDGE["training_accuracy"]) not in P:
        out += ["(the row of the ridge stacking is left out: its penalty strength is selected on the training-set results)"]
    return out


def taus_for(results, gold, data_dir, tau=None, verbose=True):
    """The penalty strengths of the two ridge stackings, {group: tau}: `tau`
    for both when it is given; otherwise selected by the rule of
    `controls.select_tau` from the training-set results of the part 'controls'
    in the results directory (Appendix C.4 selects it on the training set).
    Without these results the dict is empty and the ridge stackings are left
    out of the tables."""
    if tau is not None:
        if tau not in CT.TAUS:
            raise SystemExit("--tau must be one of the candidates %s" % ", ".join("%g" % t for t in CT.TAUS))
        if verbose:
            print("ridge stacking with the given penalty strength tau = %g" % tau)
        return {g: tau for g in RIDGE}
    try:
        train = load(results, "train", gold, data_dir, parts=("controls",))
    except C.MissingResults:
        if verbose:
            print("(the penalty strength of the ridge stacking is selected on the training set, and the training-set results of run_evaluation.py or of "
                  "run_ablations.py --part controls are not there: the rows of the ridge stackings are left out; run these first, or set --tau)")
        return {}
    except SystemExit as e:
        raise SystemExit("the penalty strength of the ridge stacking is selected on the training tasks, and their results are incomplete: %s" % e)
    sel = select_taus(train)
    if verbose:
        for g, (t, sc) in sel.items():
            print("tau selected on the training set, %s: %g   (scores: %s)" % (RIDGE[g], t, ", ".join("%g: %.4f" % (x, v) for x, v in sc.items())))
    return {g: t for g, (t, _) in sel.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    ap.add_argument("--tau", type=float, default=None, help="penalty strength of the ridge stacking (default: selected on the training-set results)")
    a = ap.parse_args()
    res = load(a.results, a.split, a.gold, a.data_dir)
    set_tau(res, taus_for(a.results, a.gold, a.data_dir, a.tau))
    P, L, DT, files = write_tables(res, a.results)
    print("%s set, %s labels: %d tasks, %d data sources" % (a.split, a.gold, len(res["names"]), res["nu"]))
    print("\n".join(paper_tables(P, a.split)))
    for f in files:
        print("written", f)


if __name__ == "__main__":
    main()
