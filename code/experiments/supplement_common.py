"""Shared code of the scripts of the supplementary analyses (Appendices B.1,
B.2, C.6, C.8, C.11, D.3, and G.4): running an analysis task by task with one
result file per task, reading these files, and writing tables.

Layout of the results directory (default `code/results/`):
  <analysis>/<gold>/<task>.npz   one file per task, from the script of
                                 the analysis
  evaluation/...                 output of run_evaluation.py (some analyses
                                 compare with the methods evaluated there)
  tables/                        csv tables

As everywhere in `experiments/`, the scripts need the gold labels of all 232
tasks (`--gold-dir` for the tasks whose gold labels are not in `data/`) and
stop while some are missing.
"""
import csv
import multiprocessing as mp
import os
import time
import warnings

import numpy as np

import common as C
import run_evaluation as RE
from judgefolio import constants as CONST, data as JD, selection as SEL, summary as SM

STATE = {}
FULL = CONST.FULL_POOL


def analysis_file(results, analysis, gold, name):
    return os.path.join(results, analysis, gold, name + ".npz")


def arguments(ap, splits=("test", "train", "all"), default_split="all"):
    """The command-line arguments shared by the scripts."""
    ap.add_argument("--split", default=default_split, choices=list(splits))
    ap.add_argument("--data-dir", default=None, help="the data/ directory (default: ../data relative to code/)")
    ap.add_argument("--gold-dir", default=None,
                    help="directory with <task>.csv files (columns item_id, gold_majority, gold_expert) for the tasks whose gold labels are not in data/")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS, help="results directory (default: code/results)")
    ap.add_argument("--procs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)), help="number of processes")
    ap.add_argument("--summary-only", action="store_true", help="do not compute; summarize the result files that exist")


def split_list(split):
    return ("test", "train") if split == "all" else (split,)


def task_names(inputs, split):
    return [r["task"] for r in inputs["rows"] if r["split"] == split]


# ---------------- one set of labeled items ----------------
def task_splits(task, seeds):
    """The random splits of a task used in the paper (None if the task is not evaluated)."""
    return SEL.make_splits(task.cluster, task.entropy, seeds["split"])


def budget_size(k0, pool):
    return pool if k0 == FULL else k0


# ---------------- running an analysis ----------------
def _init(state):
    STATE.update(state)


def _work(name):
    s = STATE; fp = analysis_file(s["results"], s["analysis"], s["gold"], name)
    if os.path.exists(fp):
        return name, 0.0
    t0 = time.time(); task = s["load"](name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = s["compute"](task, s)
    meta = dict(split=np.array(task.split), family=np.array(task.family), source_unit=np.array(task.source_unit), n_items=np.array(task.n_items),
                evaluable=np.array(rec is not None), n_training_tasks=np.array(s["n_training_tasks"]))
    tmp = fp + ".tmp.npz"
    np.savez(tmp, **meta, **(rec or {})); os.replace(tmp, fp)
    return name, time.time() - t0


def run(analysis, compute, inputs, results, names, procs=1, context=None, verbose=True):
    """Run `compute(task, state)` for the tasks `names` and write one file per
    task. `inputs` is the dict of common.load_inputs (a script may add entries
    to it); `state` is `inputs` plus the results directory. `compute` returns
    a dict of arrays, or None for a task to which the analysis does not apply.
    A task whose file exists is skipped, so an interrupted run can be
    restarted; a file is written under a temporary name and then renamed, and
    a lock file keeps two runs from writing into the same directory. Returns
    the seconds spent."""
    d = os.path.dirname(analysis_file(results, analysis, inputs["gold"], "x")); os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.endswith(".tmp.npz"):
            os.remove(os.path.join(d, f))
    lock = RE._lock(d); t0 = time.time()
    try:
        pending = [n for n in names if not os.path.exists(analysis_file(results, analysis, inputs["gold"], n))]
        state = dict(inputs, results=results, analysis=analysis, compute=compute)
        if verbose:
            print("[%s | %s] %d tasks, %d to run" % (analysis, inputs["gold"], len(names), len(pending)), flush=True)
        if procs <= 1 or len(pending) <= 1:
            _init(state)
            for i, (n, sec) in enumerate(map(_work, pending)):
                if verbose:
                    print("  %d/%d %s %.0f s" % (i + 1, len(pending), n, sec), flush=True)
        else:
            ctx = mp.get_context(context) if context else mp.get_context()
            with ctx.Pool(min(procs, len(pending)), initializer=_init, initargs=(state,)) as pool:
                for i, (n, sec) in enumerate(pool.imap_unordered(_work, pending, chunksize=1)):
                    if verbose:
                        print("  %d/%d %s %.0f s (elapsed %.0f s)" % (i + 1, len(pending), n, sec, time.time() - t0), flush=True)
    finally:
        os.remove(lock)
    return time.time() - t0


# ---------------- reading the result files ----------------
def load(results, analysis, split, gold="majority", data_dir=None):
    """Read the result files of one analysis for one split. Stops if a task of
    the split has no file. Returns a dict with
      names, units, families     one entry per task to which the analysis
                                 applies (sorted by name)
      unit_names, ui, groups, nu data sources (summary.source_units)
      Z                          the arrays of each task (list of dicts)"""
    rows = JD.read_tasks(data_dir or JD.default_data_dir())
    want = sorted(r["task"] for r in rows if r["split"] == split); where = "%s, split=%s gold=%s under %s" % (analysis, split, gold, results)
    files = [analysis_file(results, analysis, gold, n) for n in want]; absent = [n for n, f in zip(want, files) if not os.path.exists(f)]
    if len(absent) == len(want):
        raise C.MissingResults("no result files for %s" % where)
    if absent:
        raise SystemExit("the results for %s cover %d of the %d tasks of the split; the summaries are computed from all of them (missing: %s)"
                         % (where, len(want) - len(absent), len(want), ", ".join(absent[:5]) + (", ..." if len(absent) > 5 else "")))
    rec = []
    for n, f in zip(want, files):
        with np.load(f, allow_pickle=False) as z:
            assert str(z["split"]) == split, f
            if bool(z["evaluable"]):
                rec.append(dict({k: z[k] for k in z.files}, name=n, unit=str(z["source_unit"]), fam=str(z["family"])))
    names = [r["name"] for r in rec]; units = [r["unit"] for r in rec]; fams = [r["fam"] for r in rec]
    us, ui, groups = SM.source_units(units, fams)
    return dict(split=split, gold=gold, names=names, units=units, families=fams, unit_names=us, ui=ui, groups=groups, nu=len(us), Z=rec)


def over_splits(X, k, pool, every_split=True):
    """Mean over the splits of one task. every_split=True: a budget that does
    not fit into the labeling pool of every split is left out
    (summary.mean_over_splits); False: it is averaged over the splits in which
    it fits."""
    if every_split:
        return SM.mean_over_splits(X, k, pool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(np.asarray(X, float), 0)


def task_level(res, key, every_split=True, scale=1.0):
    """(tasks, budgets, ...) array of the split means of `key`."""
    return scale * np.array([over_splits(z[key], z["k"], z["pool"], every_split) for z in res["Z"]])


def source_level(res, A):
    """Task-level array -> source-level array (mean over the tasks of a data source)."""
    return SM.to_units(A, res["ui"], res["nu"])


def paired(D, groups, budgets):
    """{budget: summary.paired_stat} of a (sources, budgets) array of paired differences."""
    return {k: SM.paired_stat(D[:, j], groups) for j, k in enumerate(budgets)}


def medians(U, budgets):
    """{budget: median over data sources} of a (sources, budgets) array."""
    return {k: SM.nanmedian(U[:, j]) for j, k in enumerate(budgets)}


def significant_budgets(stats, sign, budgets=None):
    """Budgets at which the interval of a paired difference lies above (sign = 1) or below (-1) zero."""
    return [k for k in (budgets or list(stats)) if SM.significance(stats[k]) == sign]


# ---------------- tables ----------------
PAIR_HEAD = ["set", "comparison", "metric", "budget", "n_sources", "median", "ci_low", "ci_high", "better", "worse", "significant"]


def pair_rows(set_name, comparison, metric, stats, fmt="%.6f"):
    """Rows of a table of paired differences for one comparison ({budget: paired_stat})."""
    out = []
    for k, s in stats.items():
        if s is None:
            out.append([set_name, comparison, metric, C.budget_name(k)] + [""] * 7); continue
        ci = s["ci"] or (None, None)
        out.append([set_name, comparison, metric, C.budget_name(k), s["n_units"], fmt % s["median"]] + ["" if v is None else fmt % v for v in ci]
                   + [s["win"], s["lose"], SM.significance(s)])
    return out


def write_table(results, name, head, rows):
    fp = os.path.join(C.tables_dir(results), name)
    with open(fp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    print("written", fp)
    return fp


def star(s):
    return "*" if SM.significance(s) else ""
