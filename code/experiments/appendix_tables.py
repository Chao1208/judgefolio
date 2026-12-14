"""Appendix tables that are summaries of the main evaluation (Appendices C.1 to
C.3, C.5, C.7 to C.10, D.1, D.2, and G.4; Supplementary Tables S4, S6, S14,
and S17).

Reads the per-task files of `run_evaluation.py`; no weights are recomputed.
The paired differences of Tables C.1 to C.4 and C.9, of Supplementary Tables
S1 to S3 and S11, and of Figures C.1, C.3, C.4, C.6a, and C.12 are in
the files of `paired_differences.py`, the levels of Supplementary Tables S12
and S13a and of Figure C.2 in its `levels_*.csv`, and Table C.6 in the file
of `label_savings.py`. This script writes the rest, under `results/tables/`,
for one split and gold standard:

  paired_appendix_<split>_<gold>.csv
      Sharpe paired differences of the baselines against equal weights
      (Appendix C.1, Figure C.9), in the format of the files of
      paired_differences.py
  selection_<split>_<gold>.csv
      entropy-based minus random selection for the same method (Appendix
      C.5, Table C.8, Figure C.6b)
  gap_closure_<split>_<gold>.csv
      Table C.5, Supplementary Table S4
  pooled_<split>_<gold>.csv
      paired differences averaged over a range of budgets (Appendix C.7,
      Figure C.8, Supplementary Table S17)
  paired_means_<split>_<gold>.csv, label_savings_means_<split>_<gold>.csv
      means over data sources with the interval of the mean (Appendix C.10,
      Table C.10)
  by_source_<split>_<gold>.csv, sources_<split>_<gold>.csv
      Sharpe ratio and accuracy of each method on each data source; number of
      items, bootstrap cluster, prior alignment, and number of same-family
      training sources of each data source (Figures C.9 and D.1)
  alignment_<split>_<gold>.csv, alignment_fits_<split>_<gold>.csv
      Table D.1; least-squares lines of the gain at k = 0 on the prior
      alignment across tasks and across data sources (Appendix D.1)
  families_<split>_<gold>.csv, strata_<split>_<gold>.csv, leave_one_family_out_<split>_<gold>.csv
      Table D.2, Supplementary Table S6, removal of one family (Appendix D.2)
  tasks_<split>_<gold>.csv, data_scale_<split>_<gold>.csv
      Supplementary Table S14 and the numbers of Appendix G.4 (data scale,
      prior values, item clusters, missing votes)
  clustering_sensitivity_<split>_<gold>.csv
      significant budgets under the alternative clusters of Appendix G.4

The simultaneous intervals of Appendix C.7 are computed by
`simultaneous_intervals.py`, and the realized tilt strength of JudgeFolio-1
(Supplementary Table S13b) comes from `tilt_strength_calibration.py`.
Accuracy is in percentage points.

Needs the results of
  python experiments/run_evaluation.py --gold-dir <dir> --split all --gold both --selection both
Tables that need random selection are skipped when there are no result files
for it at all.

Examples (run from code/):
  python experiments/appendix_tables.py                      # test set, human-majority labels
  python experiments/appendix_tables.py --split train --gold expert
"""
import argparse
import csv
import os

import numpy as np

import common as C
import paired_differences as PD
from judgefolio import constants as CONST, summary as SM

FULL = CONST.FULL_POOL
JF, JF1, JF0 = "JudgeFolio", "JudgeFolio-1", "JudgeFolio (no prior)"
EQ, OC, BEST, DS = "Equal weights", "One-coin", "Best single judge", "Dawid-Skene"
VERSIONS = [JF, JF1]
EXTRA_COMPARISONS = [(OC, EQ), (BEST, EQ), (DS, EQ)]
SELECTION_METHODS = [JF, JF1, OC]
GAP_METHODS = [JF, JF1, OC, DS]
RANGES = {"1-10": list(range(1, 11)), "1-50": list(range(1, 11)) + [15, 20, 25, 30, 50], "100-full": [100, 200, FULL]}   # the three ranges of Appendix C.7
POOLED_COMPARISONS = [(v, b) for v in VERSIONS for b in (EQ, OC, BEST, DS)] + [(JF, JF1)]
FAMILY_COMPARISONS = [(JF, EQ), (JF, OC), (JF1, EQ)]          # the comparisons of Table D.2
FAMILY_REMOVAL = [(JF, EQ), (JF, OC)]
STRATA = (("1 to 4 same-family training sources", lambda n: n < 5), ("5 or more same-family training sources", lambda n: n >= 5))
STRATA_COMPARISONS = [(JF, EQ), (JF, OC), (JF1, EQ), (JF1, OC)]
CLUSTER_COMPARISONS = [(v, b) for v in VERSIONS for b in (EQ, OC, BEST, DS)] + [(JF, JF1), (JF, JF0)]
METRICS = ("sharpe", "accuracy")
num = lambda v: "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else repr(float(v))


def jb(k):
    return C.BUDGETS.index(k)


# ---------------- computations (each returns plain dicts and lists) ----------------
def extra_pairs(res):
    """{(a, b): {'sharpe': {budget: paired_stat}}} of the baselines against equal weights."""
    return {(a, b): {"sharpe": C.paired(res, a, b, "sharpe")} for a, b in EXTRA_COMPARISONS}


def selection_pairs(ent, rnd):
    """{method: {metric: {budget: paired_stat}}} of entropy-based minus random
    selection for the same method (Table C.8). ent, rnd: load_results of the
    same split and gold standard under the two selection rules."""
    assert ent["names"] == rnd["names"]
    out = {}
    for m in SELECTION_METHODS:
        out[m] = {}
        for q in METRICS:
            D = ent["U"][q][:, :, C.COL[m]] - rnd["U"][q][:, :, C.COL[m]]
            out[m][q] = {k: SM.paired_stat(D[:, j], ent["groups"]) for j, k in enumerate(C.BUDGETS)}
    return out


def gap_closure(res):
    """Gap closure of Appendix C.3: dict(tasks=summary.gap_tasks,
    phi={method: {budget: share}})."""
    T = res["T"]["sharpe"]; eq = T[:, jb(0), C.COL[EQ]]
    return dict(tasks=SM.gap_tasks(eq, res["reference"], res["ui"], res["nu"]),
                phi={m: {k: SM.gap_closed(T[:, j, C.COL[m]], eq, res["reference"], res["ui"], res["nu"]) for j, k in enumerate(C.BUDGETS)} for m in GAP_METHODS})


def pooled(res):
    """{(a, b): {metric: {range: paired_stat}}}: the paired difference is
    averaged over the budgets of the range first (Appendix C.7)."""
    out = {}
    for a, b in POOLED_COMPARISONS:
        out[(a, b)] = {q: {r: SM.paired_stat(SM.pooled_difference(C.difference(res, a, b, q), [jb(k) for k in ks]), res["groups"]) for r, ks in RANGES.items()}
                       for q in METRICS}
    return out


def mean_pairs(res):
    """{(a, b): {metric: {budget: summary.mean_stat}}} for the comparisons of
    paired_differences.py (Appendix C.10)."""
    return {(a, b): {q: {k: SM.mean_stat(C.difference(res, a, b, q)[:, j], res["groups"]) for j, k in enumerate(C.BUDGETS)} for q in METRICS}
            for a, b in PD.COMPARISONS}


def mean_savings(res):
    """Label savings against one-coin with the mean over data sources in place of the median (Appendix C.10)."""
    S = res["U"]["sharpe"]
    return {v: SM.label_saving(S[:, :, C.COL[v]], S[:, :, C.COL[OC]], C.BUDGETS, res["groups"], statistic=np.nanmean) for v in VERSIONS}


def source_table(res, det):
    """One dict per data source: name, bootstrap cluster, numbers of tasks and
    items, prior alignment (mean over its tasks), and number of same-family
    training sources (mean over its tasks)."""
    ui, nu = res["ui"], res["nu"]; assert det["names"] == res["names"]
    ali = SM.to_units(res["alignment"], ui, nu); nfs = SM.to_units(res["n_family_sources"], ui, nu)
    return [dict(source=u, cluster=str(res["groups"][i]), n_tasks=int((ui == i).sum()), n_items=int(det["n_items"][ui == i].sum()),
                 alignment=float(ali[i]), n_family_sources=float(nfs[i])) for i, u in enumerate(res["unit_names"])]


def alignment_groups(res):
    """Table D.1: method minus equal weights at k = 0 over all data sources and
    over those with negative and nonnegative prior alignment.
    Returns ({(method, metric, group): paired_stat}, alignment of the sources)."""
    ic = SM.to_units(res["alignment"], res["ui"], res["nu"]); ok = np.isfinite(ic); out = {}
    for v in VERSIONS:
        for q in METRICS:
            x = C.difference(res, v, EQ, q)[:, jb(0)]
            for g, m in (("all", ok), ("negative", ok & (ic < 0)), ("nonnegative", ok & (ic >= 0))):
                out[(v, q, g)] = SM.paired_stat(x[m], res["groups"][m])
    return out, ic


def alignment_fits(res):
    """Least-squares lines of the difference to equal weights at k = 0 on the
    prior alignment (Appendix D.1): across tasks (Sharpe) and across data
    sources (Sharpe and accuracy, Figure D.1). {(level, method, metric): summary.least_squares}."""
    T = res["T"]; ic_t = res["alignment"]; ic_u = SM.to_units(ic_t, res["ui"], res["nu"]); out = {}
    for v in VERSIONS:
        out[("task", v, "sharpe")] = SM.least_squares(ic_t, T["sharpe"][:, jb(0), C.COL[v]] - T["sharpe"][:, jb(0), C.COL[EQ]])
        for q in METRICS:
            out[("source", v, q)] = SM.least_squares(ic_u, C.difference(res, v, EQ, q)[:, jb(0)])
    return out


def family_table(res):
    """Table D.2: per family, the number of tasks, the prior alignment (mean
    over its tasks), and the mean over its tasks of the Sharpe difference of
    JudgeFolio against equal weights and one-coin and of JudgeFolio-1 against
    equal weights at the coarse budgets.
    {family: dict(n_tasks, alignment, diff={(a, b): {budget: value}})}."""
    T = res["T"]["sharpe"]; fam = np.array(res["families"]); out = {}
    for f in sorted(set(res["families"])):
        m = fam == f; e = dict(n_tasks=int(m.sum()), alignment=float(np.nanmean(res["alignment"][m])) if np.isfinite(res["alignment"][m]).any() else None, diff={})
        for a, b in FAMILY_COMPARISONS:
            d = T[m][:, :, C.COL[a]] - T[m][:, :, C.COL[b]]
            e["diff"][(a, b)] = {k: (float(np.nanmean(d[:, jb(k)])) if np.isfinite(d[:, jb(k)]).any() else None) for k in C.COARSE_BUDGETS}
        out[f] = e
    return out


def strata(res):
    """Supplementary Table S6: medians of the paired differences over the data
    sources with fewer than five and with five or more same-family training
    sources. {stratum: dict(n_sources, diff={(a, b): {budget: median}})}."""
    nfs = SM.to_units(res["n_family_sources"], res["ui"], res["nu"]); out = {}
    for name, cond in STRATA:
        m = cond(nfs)
        out[name] = dict(n_sources=int(m.sum()), diff={(a, b): {k: SM.nanmedian(C.difference(res, a, b)[m, jb(k)]) for k in C.COARSE_BUDGETS} for a, b in STRATA_COMPARISONS})
    return out


def family_sources_fit(res):
    """Least-squares line (with the Spearman correlation) across tasks of the
    Sharpe gain of JudgeFolio over equal weights at k = 0 on the number of
    same-family training sources (Appendix D.2)."""
    T = res["T"]["sharpe"]
    return SM.least_squares(res["n_family_sources"], T[:, jb(0), C.COL[JF]] - T[:, jb(0), C.COL[EQ]])


def leave_one_family_out(res):
    """{(a, b): {budget: summary.leave_one_family_out}} of JudgeFolio against
    equal weights and one-coin at the coarse budgets (Appendix D.2)."""
    out = {}
    for a, b in FAMILY_REMOVAL:
        D = C.difference(res, a, b); out[(a, b)] = {}
        for k in C.COARSE_BUDGETS:
            if np.isfinite(D[:, jb(k)]).any():
                out[(a, b)][k] = SM.leave_one_family_out(D[:, jb(k)], res["groups"])
    return out


def data_scale(det):
    """The numbers of Appendix G.4 for one split, from the task descriptions
    and the prior values: a dict quantity -> value."""
    n = det["n_items"]; mr = det["missing_rate"]; lo, hi = det["n_labels_min"], det["n_labels_max"]; out = {}
    out.update(n_tasks=len(n), n_items=int(n.sum()), n_items_min=int(n.min()), n_items_median=float(np.median(n)), n_items_max=int(n.max()),
               n_binary_tasks=int(((lo == 2) & (hi == 2)).sum()), n_tasks_varying_labels=int((lo != hi).sum()), n_labels_max=int(hi.max()),
               n_labels_of_other_tasks=" ".join(str(int(v)) for v in sorted(set(hi[~((lo == 2) & (hi == 2))].tolist()))),
               n_tasks_with_clusters=int((det["n_clusters"] < n).sum()),
               missing_rate_pooled=float((mr * n).sum() / n.sum()), missing_rate_task_median=float(np.median(mr)), missing_rate_task_max=float(mr.max()),
               missing_rate_max_judge=float(det["missing_rate_max_judge"].max()), n_items_all_missing=int(det["n_items_all_missing"].sum()))
    for q in ("prior_level", "prior_dispersion", "prior_correlation", "prior_eta", "n_family_tasks"):
        out.update({q + "_min": float(det[q].min()), q + "_median": float(np.median(det[q])), q + "_max": float(det[q].max())})
    return out


def clustering_sensitivity(res):
    """Appendix G.4: the number of budgets with an interval that excludes zero
    under the family clusters of the paper and under the alternative clusters
    (summary.connected_clusters). Returns dict(n_clusters, n_clusters_alternative,
    rows=[dict(method, minus, metric, significant, significant_alternative, changed budgets)])."""
    alt = SM.connected_clusters(res["units"], res["families"]); rows = []
    for a, b in CLUSTER_COMPARISONS:
        for q in METRICS:
            D = C.difference(res, a, b, q); n0 = n1 = 0; changed = []
            for j, k in enumerate(C.BUDGETS):
                s0, s1 = SM.significance(SM.paired_stat(D[:, j], res["groups"])), SM.significance(SM.paired_stat(D[:, j], alt))
                n0 += s0 != 0; n1 += s1 != 0
                if (s0 != 0) != (s1 != 0):
                    changed.append(k)
            rows.append(dict(method=a, minus=b, metric=q, significant=int(n0), significant_alternative=int(n1), changed=changed))
    return dict(n_clusters=len(set(res["groups"].tolist())), n_clusters_alternative=len(set(alt.tolist())), rows=rows)


# ---------------- writing ----------------
PAIRED_HEAD = ["method", "minus", "metric", "budget", "n_sources", "median", "ci_low", "ci_high", "mean", "n_better", "n_worse", "significant"]


def paired_row(a, b, metric, budget, s):
    return [a, b, metric, budget, s["n_units"], num(s["median"]), num(s["ci"][0]), num(s["ci"][1]), num(s["mean"]), s["win"], s["lose"], SM.significance(s)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    return path


def write_tables(results, split, gold, verbose=True):
    """Write the tables of one split and gold standard; returns the list of files."""
    ent = C.load_results(results, split, gold, "entropy"); det = C.load_task_details(results, split, gold)
    try:
        rnd = C.load_results(results, split, gold, "random", need_extras=False)
    except C.MissingResults:
        rnd = None
        if verbose:
            print("(no results under random selection for the %s set, %s labels: the tables of Appendix C.5 are skipped)" % (split, gold))
    d = C.tables_dir(results); tag = "%s_%s" % (split, gold); files = []; name = C.budget_name
    put = lambda fn, head, rows: files.append(write_csv(os.path.join(d, fn), head, rows))

    put("paired_appendix_%s.csv" % tag, PAIRED_HEAD,
        [paired_row(a, b, q, name(k), s) for (a, b), pm in extra_pairs(ent).items() for q, pk in pm.items() for k, s in pk.items() if s is not None])
    put("paired_means_%s.csv" % tag, ["method", "minus", "metric", "budget", "n_sources", "mean", "ci_low", "ci_high", "median", "n_better", "n_worse", "significant"],
        [[a, b, q, name(k), s["n_units"], num(s["mean"]), num(s["ci"][0]), num(s["ci"][1]), num(s["median"]), s["win"], s["lose"], SM.significance(s)]
         for (a, b), pm in mean_pairs(ent).items() for q in METRICS for k, s in pm[q].items() if s is not None])
    if rnd is not None:
        put("selection_%s.csv" % tag, PAIRED_HEAD,
            [paired_row(m + ", entropy selection", m + ", random selection", q, name(k), s) for m, pm in selection_pairs(ent, rnd).items() for q in METRICS
             for k, s in pm[q].items() if s is not None])

    g = gap_closure(ent)
    put("gap_closure_%s.csv" % tag, ["method", "budget", "gap_closure_pct", "n_tasks", "n_sources", "median_gap"],
        [[m, name(k), num(None if v is None else 100 * v), g["tasks"]["n_tasks"], g["tasks"]["n_sources"], num(g["tasks"]["median_gap"])] for m, pk in g["phi"].items() for k, v in pk.items()])
    put("pooled_%s.csv" % tag, ["method", "minus", "metric", "range", "n_sources", "median", "ci_low", "ci_high", "mean", "n_better", "n_worse", "significant"],
        [paired_row(a, b, q, r, s) for (a, b), pm in pooled(ent).items() for q in METRICS for r, s in pm[q].items() if s is not None])
    sv = mean_savings(ent)
    put("label_savings_means_%s.csv" % tag, ["method", "reference", "reference_budget", "labels_needed", "saving_pct", "saving_pct_ci_low", "saving_pct_ci_high", "share_of_draws_with_saving"],
        [[v, OC, k, num(s["k_needed"]), num(s["saving_pct"]), num(s["saving_pct_ci"][0]), num(s["saving_pct_ci"][1]), num(s["share_draws_saving"])] for v in VERSIONS for k, s in sv[v].items()])

    src = source_table(ent, det)
    put("sources_%s.csv" % tag, ["source", "cluster", "n_tasks", "n_items", "prior_alignment", "n_family_sources"],
        [[r["source"], r["cluster"], r["n_tasks"], r["n_items"], num(r["alignment"]), num(r["n_family_sources"])] for r in src])
    U = ent["U"]
    put("by_source_%s.csv" % tag, ["source", "budget", "method", "sharpe", "accuracy"],
        [[u, name(k), m, num(U["sharpe"][i, j, c]), num(U["accuracy"][i, j, c])] for i, u in enumerate(ent["unit_names"])
         for j, k in enumerate(C.BUDGETS) for m, c in C.COL.items() if np.isfinite(U["sharpe"][i, j, c])])

    ag, _ = alignment_groups(ent)
    put("alignment_%s.csv" % tag, ["method", "minus", "metric", "sources", "n_sources", "median", "ci_low", "ci_high", "mean", "n_better", "n_worse", "significant"],
        [paired_row(v, EQ, q, grp, s) for (v, q, grp), s in ag.items() if s is not None])
    put("alignment_fits_%s.csv" % tag, ["across", "method", "minus", "metric", "n", "slope", "intercept", "r2", "spearman"],
        [[lv, v, EQ, q, s["n"], num(s["slope"]), num(s["intercept"]), num(s["r2"]), num(s["spearman"])] for (lv, v, q), s in alignment_fits(ent).items() if s is not None])
    ft = family_table(ent)
    put("families_%s.csv" % tag, ["family", "n_tasks", "prior_alignment", "method", "minus", "budget", "mean_sharpe_difference"],
        [[f, e["n_tasks"], num(e["alignment"]), a, b, name(k), num(v)] for f, e in ft.items() for (a, b), pk in e["diff"].items() for k, v in pk.items() if v is not None])
    st = strata(ent)
    put("strata_%s.csv" % tag, ["stratum", "n_sources", "method", "minus", "budget", "median_sharpe_difference"],
        [[s, e["n_sources"], a, b, name(k), num(v)] for s, e in st.items() for (a, b), pk in e["diff"].items() for k, v in pk.items() if v is not None])
    put("leave_one_family_out_%s.csv" % tag, ["method", "minus", "budget", "median_all_families", "smallest_median", "family_removed_smallest", "largest_median", "family_removed_largest"],
        [[a, b, name(k), num(v["all"]), num(v["min"]), v["min_family"], num(v["max"]), v["max_family"]] for (a, b), pk in leave_one_family_out(ent).items() for k, v in pk.items()])

    put("tasks_%s.csv" % tag, ["task", "family", "source"] + list(C.DETAIL_KEYS),
        [[n, f, u] + [num(det[k][i]) if k.startswith(("missing", "prior")) else int(det[k][i]) for k in C.DETAIL_KEYS] for i, (n, f, u) in enumerate(zip(det["names"], det["families"], det["units"]))])
    put("data_scale_%s.csv" % tag, ["quantity", "value"], [[k, v if isinstance(v, (int, str)) else num(v)] for k, v in data_scale(det).items()])
    cs = clustering_sensitivity(ent)
    put("clustering_sensitivity_%s.csv" % tag, ["method", "minus", "metric", "significant_budgets", "significant_budgets_alternative_clusters", "budgets_that_change", "n_clusters", "n_clusters_alternative"],
        [[r["method"], r["minus"], r["metric"], r["significant"], r["significant_alternative"], " ".join(name(k) for k in r["changed"]), cs["n_clusters"], cs["n_clusters_alternative"]] for r in cs["rows"]])

    if verbose:
        print("%s set, %s labels: %d tasks, %d data sources, %d bootstrap clusters (%d under the alternative of Appendix G.4)" % (
            split, gold, len(ent["names"]), ent["nu"], cs["n_clusters"], cs["n_clusters_alternative"]))
        print("Gap closure (%%), %d tasks and %d data sources, median gap %.3f" % (g["tasks"]["n_tasks"], g["tasks"]["n_sources"], g["tasks"]["median_gap"]))
        print("  %-22s" % "method" + "".join("%6s" % name(k) for k in C.COARSE_BUDGETS))
        for m in GAP_METHODS:
            print("  %-22s" % m + "".join("%6s" % ("n/a" if g["phi"][m][k] is None else "%.0f" % (100 * g["phi"][m][k])) for k in C.COARSE_BUDGETS))
        print("Pooled Sharpe differences (median, * = interval excludes zero)")
        for (a, b), pm in pooled(ent).items():
            print("  %-13s - %-22s" % (a, b) + "".join("  %s: %+.4f%s" % (r, s["median"], "*" if SM.significance(s) else " ") for r, s in pm["sharpe"].items() if s is not None))
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    for f in write_tables(a.results, a.split, a.gold):
        print("written", f)


if __name__ == "__main__":
    main()
