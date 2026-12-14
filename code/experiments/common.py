"""Shared code of the experiment scripts: locating the inputs, and reading the
per-task result files of `run_evaluation.py` into task-level and source-level
arrays.

The scripts work on the complete data of the paper only: the gold labels of
all 232 tasks, and training priors computed from all 197 training tasks. The
gold labels of 23 tasks are not distributed with the repository; until they
are supplied with `--gold-dir`, `load_inputs` stops, and `load_results` stops
on results that do not cover every task of a split.

Layout of the results directory (default `code/results/`):
  evaluation/<gold>/<selection>/<task>.npz   output of run_evaluation.py
  tables/                                    output of the other scripts
"""
import os
import sys

import numpy as np

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, CODE)
from judgefolio import constants as CONST, data as JD, evaluate as JE, priors as JP, summary as SM  # noqa: E402

DEFAULT_RESULTS = os.path.join(CODE, "results")
METHODS = list(JE.METHODS)
COL = {m: i for i, m in enumerate(METHODS)}
SHORT = {"Equal weights": "EQ", "One-coin": "OC", "Best single judge": "BEST", "Dawid-Skene": "DS", "JudgeFolio": "JF", "JudgeFolio-1": "JF1",
         "JudgeFolio (no prior)": "JF0"}
BUDGETS = list(CONST.BUDGETS)
TABLE_BUDGETS = [0, 10, 50, 100, 200, CONST.FULL_POOL]          # the budgets of Table 1
COARSE_BUDGETS = [0, 1, 2, 5, 10, 25, 50, 100, 200, CONST.FULL_POOL]   # the 10 budgets of the ablation and robustness results


def budget_name(k):
    return "full" if k == CONST.FULL_POOL else str(k)


def task_file(results, gold, selection, name):
    return os.path.join(results, "evaluation", gold, selection, name + ".npz")


def tables_dir(results):
    d = os.path.join(results, "tables"); os.makedirs(d, exist_ok=True); return d


# ---------------- inputs of the evaluation ----------------
class TaskLoader:
    """Callable task name -> data.Task that reads tasks.csv, labels.json, and
    the overrides once (and can be sent to worker processes)."""

    def __init__(self, gold, data_dir=None, gold_dir=None):
        self.gold = gold; self.data_dir = data_dir or JD.default_data_dir(); self.gold_dir = gold_dir
        self.rows = JD.read_tasks(self.data_dir); self.labels = JD.read_labels(self.data_dir); self.overrides = JD.read_overrides(self.data_dir)

    def __call__(self, name):
        return JD.load_task(name, self.gold, self.data_dir, self.gold_dir, tasks=self.rows, labels=self.labels, overrides=self.overrides)


class MissingResults(SystemExit):
    """No result file at all for a split, gold standard, and selection rule."""


def load_inputs(gold, data_dir=None, gold_dir=None, verbose=True):
    """Everything `run_evaluation.py` needs for one gold standard:
      rows       rows of tasks.csv
      load       function task name -> data.Task
      priors     task name -> training prior
      nu         prior strength of the correlation prior
      seeds      task name -> dict(split, tie)
      n_family_sources   task name -> number of data sources among the
                 same-family training tasks behind the prior
      n_training_tasks   number of training tasks behind the priors
    Stops unless the gold labels of every task are available (released, or
    found in gold_dir). The priors are computed from all training tasks, as in
    the paper (priors.training_priors)."""
    load = TaskLoader(gold, data_dir, gold_dir)
    try:
        tp = JP.training_priors(gold, load.data_dir, gold_dir, verbose=verbose)
    except JD.GoldIncomplete as e:
        raise SystemExit(str(e))
    return dict(gold=gold, rows=load.rows, load=load, priors=tp["priors"], nu=tp["constants"]["nu"], seeds=tp["seeds"],
                n_family_sources=tp["n_family_sources"], n_training_tasks=tp["n_training_tasks"])


# ---------------- reading the results ----------------
def load_results(results, split, gold="majority", selection="entropy", need_extras=True, data_dir=None):
    """Read the result files of one split ('train' or 'test'), gold standard,
    and selection rule. Raises MissingResults if there is none, and stops if
    a task of the split has no file. Returns a dict with
      names, units, families         one entry per evaluated task (sorted by name)
      unit_names, ui, groups, nu     data sources (summary.source_units)
      T[q], U[q]   task-level (tasks, budgets, methods) and source-level
                   (sources, budgets, methods) arrays for q in 'sharpe',
                   'accuracy' (in percent), 'n_eff'
      pool, pool_min   (tasks,) mean and smallest size of the labeling pool
                   over the splits
      reference, alignment, n_family_sources   task-level (tasks,) arrays
                   (entropy selection only)
    Tasks that could not be evaluated are skipped."""
    rows = JD.read_tasks(data_dir or JD.default_data_dir())
    want = sorted(r["task"] for r in rows if r["split"] == split); where = "split=%s gold=%s selection=%s under %s" % (split, gold, selection, results)
    files = [task_file(results, gold, selection, n) for n in want]; absent = [n for n, f in zip(want, files) if not os.path.exists(f)]
    if len(absent) == len(want):
        raise MissingResults("no result files for %s; run run_evaluation.py first" % where)
    if absent:
        raise SystemExit("the results for %s cover %d of the %d tasks of the split; the summaries are computed from all of them. Run run_evaluation.py "
                         "for the whole split (missing: %s)" % (where, len(want) - len(absent), len(want), ", ".join(absent[:5]) + (", ..." if len(absent) > 5 else "")))
    rec = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        assert str(z["split"]) == split, f
        if not bool(z["evaluable"]):
            continue
        assert [str(m) for m in z["methods"]] == METHODS and [int(k) for k in z["budgets"]] == BUDGETS, f
        r = dict(name=os.path.basename(f)[:-4], unit=str(z["source_unit"]), family=str(z["family"]))
        for q in ("sharpe", "accuracy", "n_eff"):
            r[q] = SM.mean_over_splits(z[q], z["k"], z["pool"])
        r["accuracy"] = 100 * r["accuracy"]; r["pool"] = float(z["pool"].mean()); r["pool_min"] = int(z["pool"].min())
        if need_extras and "reference_sharpe" in z.files:
            with np.errstate(invalid="ignore"):
                r.update(reference=float(z["reference_sharpe"].mean()), alignment=float(np.nanmean(z["alignment"])) if np.isfinite(z["alignment"]).any() else np.nan,
                         n_family_sources=int(z["n_family_sources"]))
        rec.append(r)
    names = [r["name"] for r in rec]; units = [r["unit"] for r in rec]; fams = [r["family"] for r in rec]
    us, ui, groups = SM.source_units(units, fams); nu = len(us)
    T = {q: np.array([r[q] for r in rec]) for q in ("sharpe", "accuracy", "n_eff")}
    out = dict(split=split, gold=gold, selection=selection, names=names, units=units, families=fams, unit_names=us, ui=ui, groups=groups, nu=nu,
               T=T, U={q: SM.to_units(v, ui, nu) for q, v in T.items()}, pool=np.array([r["pool"] for r in rec]),
               pool_min=np.array([r["pool_min"] for r in rec]))
    if need_extras and all("reference" in r for r in rec):
        for q in ("reference", "alignment", "n_family_sources"):
            out[q] = np.array([r[q] for r in rec], float)
    return out


DETAIL_KEYS = ("n_items", "n_clusters", "largest_cluster", "n_labels_min", "n_labels_max", "missing_rate", "missing_rate_max_judge", "n_items_all_missing",
               "prior_level", "prior_dispersion", "prior_correlation", "prior_eta", "n_family_tasks", "n_family_sources")


def load_task_details(results, split, gold="majority"):
    """The description of each task, the values of its prior, and the tilt
    strength of JudgeFolio-1, as stored by run_evaluation.py under entropy
    selection (Appendix G.4, Supplementary Table S14; the tilt strength for the
    statement of Appendix C.9). Returns a
    dict with `names` (as in load_results), one (tasks,) array for each key of
    DETAIL_KEYS, and `tilt` (tasks, budgets), the mean over splits of the tilt
    strength. Stops if the result files come from a version of
    run_evaluation.py that did not store these quantities."""
    res = load_results(results, split, gold, "entropy", need_extras=False)
    out = dict(names=res["names"], units=res["units"], families=res["families"]); rec = {k: [] for k in DETAIL_KEYS}; tilt = []
    for n in res["names"]:
        z = np.load(task_file(results, gold, "entropy", n), allow_pickle=False)
        if "tilt_strength" not in z.files or "prior_level" not in z.files:
            raise SystemExit("the result files under %s do not contain the task descriptions and the tilt strength; delete them and run "
                             "run_evaluation.py again" % os.path.dirname(task_file(results, gold, "entropy", n)))
        for k in DETAIL_KEYS:
            rec[k].append(float(z[k]))
        tilt.append(SM.mean_over_splits(z["tilt_strength"], z["k"], z["pool"]))
    out.update({k: np.array(v) for k, v in rec.items()}); out["tilt"] = np.array(tilt)
    return out


def difference(res, a, b, metric="sharpe"):
    """Source-level paired difference (sources, budgets) of method a minus method b."""
    U = res["U"][metric]; return U[:, :, COL[a]] - U[:, :, COL[b]]


def paired(res, a, b, metric="sharpe"):
    """{budget: summary.paired_stat} of method a minus method b over the 19 budgets."""
    D = difference(res, a, b, metric)
    return {k: SM.paired_stat(D[:, j], res["groups"]) for j, k in enumerate(BUDGETS)}
