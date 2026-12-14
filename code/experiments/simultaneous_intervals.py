"""Simultaneous bootstrap intervals over all labeling budgets (Appendix C.7,
Supplementary Table S21).

For every comparison of a version with a baseline (and for the versions
against each other and against JudgeFolio (no prior)), the family-clustered
bootstrap of Section 4.1 is repeated with 200,000 draws; each draw resamples
the family clusters once and gives the medians at every budget of every
comparison. From these draws the script computes, for the Sharpe ratio and
the accuracy,
  - the pointwise intervals of the paper (the first 2,000 draws) and the
    pointwise intervals from all draws;
  - the simultaneous quantile band (summary.quantile_band) over the budgets
    of one comparison, over the 75 intervals of one version against the four
    baselines, and over all 150 intervals of the two versions;
  - the symmetric band (summary.symmetric_band) over the budgets of one
    comparison;
  - the number of budgets at which each kind of interval lies above (below)
    zero, also for other seeds of the bootstrap.
A budget at which some data source has no value (k = 200 on the training
set) is left out of the bands.

Reads the per-task files of `run_evaluation.py` and writes, under
`results/tables/`,
  simultaneous_<split>_<gold>.csv         one row per metric, comparison, and budget: the intervals
  simultaneous_counts_<split>_<gold>.csv  one row per metric and comparison: the counts and the tail probabilities

Examples (run from code/):
  python experiments/simultaneous_intervals.py                       # test set, human-majority labels, five other seeds
  python experiments/simultaneous_intervals.py --split train --other-seeds 1,2
  python experiments/simultaneous_intervals.py --draws 20000 --other-seeds ""   # a faster, coarser run
"""
import argparse
import csv
import os
import time

import numpy as np

import common as C
from judgefolio import constants as CONST, summary as SM

JF, JF1, JF0 = "JudgeFolio", "JudgeFolio-1", "JudgeFolio (no prior)"
VERSIONS = [JF, JF1]
BASELINES = ["Equal weights", "One-coin", "Best single judge", "Dawid-Skene"]
MAIN = [(v, b) for v in VERSIONS for b in BASELINES]          # the eight comparisons of the main text
MORE = [(JF, JF1), (JF, JF0), (JF1, JF0)]                     # only the band over one comparison
N_DRAWS = 200000
LEVEL = 0.95
METRICS = ("sharpe", "accuracy")


def cell_table(res, metric):
    """The cells (comparison, budget) at which every data source has a value.
    Returns (cells, X (sources, cells), dropped {comparison: budgets})."""
    cells, cols, dropped = [], [], {}
    for a, b in MAIN + MORE:
        D = C.difference(res, a, b, metric)
        for j, k in enumerate(C.BUDGETS):
            ok = np.isfinite(D[:, j])
            if ok.all():
                cells.append(((a, b), k)); cols.append(D[:, j])
            elif ok.any():
                dropped.setdefault((a, b), []).append(k)
    return cells, np.stack(cols, axis=1), dropped


def scopes(cells):
    """{scope: indices of its cells}: ('comparison', pair), ('version', a), ('all', 'all')."""
    out = {}
    for c, (p, _) in enumerate(cells):
        out.setdefault(("comparison", p), []).append(c)
        if p in MAIN:
            out.setdefault(("version", p[0]), []).append(c); out.setdefault(("all", "all"), []).append(c)
    return out


def bands(draws, cells):
    """The quantile band of every scope: {scope: dict(cols, low, high, trim, tail, coverage)}."""
    return {key: dict(cols=cols, **SM.quantile_band(draws[:, cols], LEVEL)) for key, cols in scopes(cells).items()}


def band_counts(bd, cells, pair):
    """Numbers of budgets of one comparison at which the bands of the three
    scopes lie above and below zero, and the budgets at which they do not."""
    out = {}
    for name, key in (("comparison", ("comparison", pair)), ("version", ("version", pair[0])), ("all", ("all", "all"))):
        if name != "comparison" and pair not in MAIN:
            continue
        r = bd[key]; pos = {c: i for i, c in enumerate(r["cols"])}; mine = [c for c in r["cols"] if cells[c][0] == pair]
        s = SM.interval_sign(r["low"][[pos[c] for c in mine]], r["high"][[pos[c] for c in mine]])
        out[name] = dict(above=int((s > 0).sum()), below=int((s < 0).sum()), not_significant=[cells[c][1] for c, x in zip(mine, s) if x == 0],
                         low={cells[c][1]: float(r["low"][pos[c]]) for c in mine}, high={cells[c][1]: float(r["high"][pos[c]]) for c in mine})
    return out


def analyze(res, metric, n_draws=N_DRAWS, seed=SM.BOOT_SEED, other_seeds=(), verbose=False):
    """All intervals of one metric. Returns dict(cells, pairs, scopes):
      pairs[(a, b)]   dict(budgets, median, pointwise, pointwise_all, symmetric,
                      comparison / version / all (band_counts), counts, tail,
                      other_seeds, below_all_draws, dropped)
      scopes[(kind, name)]  dict(n_cells, tail, coverage, other_seeds_tail)
    """
    groups = res["groups"]; G = len(set(groups.tolist())); cells, X, dropped = cell_table(res, metric); est = np.median(X, axis=0)
    t0 = time.time(); picks = SM.cluster_picks(G, n_draws, seed); draws = SM.bootstrap_medians(X, groups, picks)
    if verbose:
        print("  %s: %d cells, %d draws, %.0f s" % (metric, len(cells), n_draws, time.time() - t0), flush=True)
    low0, high0 = SM.pointwise_band(draws[:SM.N_BOOT], LEVEL); low1, high1 = SM.pointwise_band(draws, LEVEL); bd = bands(draws, cells)
    reps = []
    for s in other_seeds:
        reps.append(bands(SM.bootstrap_medians(X, groups, SM.cluster_picks(G, n_draws, s)), cells))
        if verbose:
            print("  %s: seed %d done, %.0f s" % (metric, s, time.time() - t0), flush=True)
    pairs = {}
    for p in MAIN + MORE:
        mine = [c for c, (q, _) in enumerate(cells) if q == p]
        if not mine:
            continue
        ks = [cells[c][1] for c in mine]; sym = SM.symmetric_band(draws[:, mine], est[mine], LEVEL); bc = band_counts(bd, cells, p)
        s0, s1, s2 = SM.interval_sign(low0[mine], high0[mine]), SM.interval_sign(low1[mine], high1[mine]), SM.interval_sign(sym["low"], sym["high"])
        e = dict(budgets=ks, median=dict(zip(ks, est[mine].tolist())), pointwise={k: (float(low0[c]), float(high0[c])) for k, c in zip(ks, mine)},
                 pointwise_all={k: (float(low1[c]), float(high1[c])) for k, c in zip(ks, mine)},
                 symmetric={k: (float(a), float(b)) for k, a, b in zip(ks, sym["low"], sym["high"])}, symmetric_crit=sym["crit"], **bc,
                 counts=dict(pointwise=(int((s0 > 0).sum()), int((s0 < 0).sum())), pointwise_all=(int((s1 > 0).sum()), int((s1 < 0).sum())),
                             symmetric=(int((s2 > 0).sum()), int((s2 < 0).sum()))),
                 pointwise_not_significant=[k for k, x in zip(ks, s0) if x == 0], pointwise_all_not_significant=[k for k, x in zip(ks, s1) if x == 0],
                 tail=bd[("comparison", p)]["tail"], below_all_draws=int((sym["low"] < draws[:, mine].min(axis=0)).sum()), dropped=dropped.get(p, []),
                 other_seeds={name: [band_counts(x, cells, p)[name]["above"] for x in reps] for name in bc})
        pairs[p] = e
    sc = {key: dict(n_cells=len(v["cols"]), tail=v["tail"], coverage=v["coverage"], other_seeds_tail=[x[key]["tail"] for x in reps]) for key, v in bd.items() if key[0] != "comparison"}
    return dict(cells=cells, pairs=pairs, scopes=sc, n_clusters=G)


def write_tables(out, results, split, gold):
    d = C.tables_dir(results); tag = "%s_%s" % (split, gold); num = lambda v: "" if v is None else repr(float(v)); name = C.budget_name
    f1 = os.path.join(d, "simultaneous_%s.csv" % tag); f2 = os.path.join(d, "simultaneous_counts_%s.csv" % tag)
    with open(f1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "method", "minus", "budget", "median", "pointwise_low", "pointwise_high", "pointwise_all_draws_low", "pointwise_all_draws_high",
                    "band_comparison_low", "band_comparison_high", "band_version_low", "band_version_high", "band_all_low", "band_all_high", "symmetric_low", "symmetric_high"])
        for q, r in out.items():
            for (a, b), e in r["pairs"].items():
                for k in e["budgets"]:
                    row = [q, a, b, name(k), num(e["median"][k])] + [num(v) for v in e["pointwise"][k] + e["pointwise_all"][k]]
                    for sc in ("comparison", "version", "all"):
                        row += [num(e[sc]["low"][k]), num(e[sc]["high"][k])] if sc in e else ["", ""]
                    w.writerow(row + [num(v) for v in e["symmetric"][k]])
    with open(f2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "method", "minus", "n_budgets", "pointwise_above", "pointwise_below", "pointwise_all_draws_above", "pointwise_all_draws_below",
                    "band_comparison_above", "band_comparison_below", "tail_comparison", "band_version_above", "tail_version", "band_all_above", "tail_all",
                    "symmetric_above", "symmetric_below", "symmetric_low_below_all_draws", "band_comparison_above_other_seeds", "band_version_above_other_seeds",
                    "band_all_above_other_seeds", "budgets_left_out"])
        for q, r in out.items():
            for (a, b), e in r["pairs"].items():
                c = e["counts"]; sv = r["scopes"].get(("version", a)); sa = r["scopes"].get(("all", "all")); main = "version" in e
                w.writerow([q, a, b, len(e["budgets"]), c["pointwise"][0], c["pointwise"][1], c["pointwise_all"][0], c["pointwise_all"][1],
                            e["comparison"]["above"], e["comparison"]["below"], num(e["tail"]), e["version"]["above"] if main else "", num(sv["tail"]) if main else "",
                            e["all"]["above"] if main else "", num(sa["tail"]) if main else "", c["symmetric"][0], c["symmetric"][1], e["below_all_draws"],
                            " ".join(map(str, e["other_seeds"]["comparison"])), " ".join(map(str, e["other_seeds"].get("version", []))),
                            " ".join(map(str, e["other_seeds"].get("all", []))), " ".join(name(k) for k in e["dropped"])])
    return f1, f2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS)
    ap.add_argument("--draws", type=int, default=N_DRAWS, help="bootstrap draws (default: 200000, as in the paper)")
    ap.add_argument("--other-seeds", default="1,2,3,4,5", help="comma-separated further seeds of the bootstrap for the stability of the counts ('' for none)")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS)
    a = ap.parse_args()
    if a.draws < SM.N_BOOT:
        ap.error("--draws must be at least %d" % SM.N_BOOT)
    seeds = [int(s) for s in a.other_seeds.split(",") if s.strip()]
    res = C.load_results(a.results, a.split, a.gold, "entropy", need_extras=False)
    print("%s set, %s labels: %d data sources, %d draws, other seeds %s" % (a.split, a.gold, res["nu"], a.draws, seeds or "none"), flush=True)
    out = {q: analyze(res, q, a.draws, other_seeds=seeds, verbose=True) for q in METRICS}
    for q, r in out.items():
        print("\n%s: budgets with the interval above zero (pointwise / pointwise with all draws / band over one comparison / over one version / over the eight comparisons / symmetric band)" % q)
        for (x, y), e in r["pairs"].items():
            c = e["counts"]
            print("  %-13s - %-22s %2d of %2d / %2d / %2d (tail %.4f) / %2s / %2s / %2d" % (
                x, y, c["pointwise"][0], len(e["budgets"]), c["pointwise_all"][0], e["comparison"]["above"], e["tail"],
                e["version"]["above"] if "version" in e else "-", e["all"]["above"] if "all" in e else "-", c["symmetric"][0]))
        for key, s in r["scopes"].items():
            print("  band over %s: %d intervals, tail %.4f" % ("the four comparisons of " + key[1] if key[0] == "version" else "the eight comparisons", s["n_cells"], s["tail"]))
    for f in write_tables(out, a.results, a.split, a.gold):
        print("written", f)


if __name__ == "__main__":
    main()
