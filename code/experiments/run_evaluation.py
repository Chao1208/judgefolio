"""Full evaluation of Section 4.1: every task, 20 random splits, 19 labeling
budgets, and the seven methods.

The script needs the gold labels of all 232 tasks and stops if some are
missing. The gold labels of 23 tasks are not distributed with the repository;
supply them with --gold-dir (one file <task>.csv per task with the columns
item_id, gold_majority, gold_expert). The training priors are computed from
all 197 training tasks.

For each task one file `results/evaluation/<gold>/<selection>/<task>.npz` is
written with
  sharpe, accuracy, n_eff   (splits, budgets, methods); nan where a method is
                            not defined or the budget exceeds the labeling pool
  k                         (splits, budgets) number of labeled items
  pool                      (splits,) size of the labeling pool
  methods, budgets          names of the methods; budgets (-1 = full pool)
  split, family, source_unit, n_items, evaluable, n_training_tasks
  n_clusters, largest_cluster, n_labels_min, n_labels_max, missing_rate,
  missing_rate_max_judge, n_items_all_missing
                            description of the task (Appendix G.4;
                            diagnostics.task_description)
  prior_level, prior_dispersion, prior_correlation, prior_eta, n_family_tasks
                            the training prior of the task: m0, sigma0, rho_E,
                            the variance ratio eta of Eq. (B.3), and the number
                            of same-family training tasks behind it
and, under entropy selection,
  reference_sharpe          (splits,) Sharpe ratio of the reference portfolio
                            of Section 4.4 on the evaluation set
  alignment                 (splits,) alignment of the prior direction with the
                            judges' accuracies on the evaluation set
  n_family_sources          number of data sources among the same-family
                            training tasks behind the prior of the task
  tilt_strength             (splits, budgets) tilt strength lambda_psi of
                            JudgeFolio-1 (Section 3.6); nan where the budget
                            exceeds the labeling pool
A task whose file exists is skipped, so an interrupted run can be restarted
with the same command. A file is written under a temporary name and then
renamed, and a lock file keeps two runs from writing into the same directory.

Examples (run from code/):
  python experiments/run_evaluation.py --gold-dir my_gold                    # test tasks, human-majority labels, entropy selection
  python experiments/run_evaluation.py --gold-dir my_gold --split all --gold both --selection both --procs 8
"""
import argparse
import multiprocessing as mp
import os
import time
import warnings

import numpy as np

import common as C
from judgefolio import constants as CONST, data as JD, diagnostics as DG, evaluate as JE, methods as MT, metrics as MX, selection as SEL

STATE = {}


def evaluate_one(task, prior, nu, seeds, selection):
    """Evaluate one task. Returns the dict of arrays that is stored for the
    task, or None if the task cannot be evaluated (an evaluation set with
    fewer than 50 items)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = JE.evaluate_task(task, prior, nu, seeds["split"], seeds["tie"], selection=selection)
    if out is None:
        return None
    rec = dict(sharpe=out["sharpe"], accuracy=out["accuracy"], n_eff=out["n_eff"], k=out["k"], pool=out["pool"])
    if selection == "entropy":
        splits = SEL.make_splits(task.cluster, task.entropy, seeds["split"]); n = task.n_items
        ref, ali = np.full(len(splits), np.nan), np.full(len(splits), np.nan); lam = np.full(out["k"].shape, np.nan)
        for i, r in enumerate(splits):
            ev = r["ev"]; pool = np.setdiff1d(np.arange(n), ev)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = DG.reference_weights(task.R[pool], task.M[pool])
                ref[i] = MX.sharpe(task.R[ev], task.M[ev], w[None])[0]
                ali[i] = DG.prior_alignment(prior["g"], task.V[ev], task.y[ev])
            for j, k in enumerate(out["k"][i]):
                if k <= r["pool"]:
                    seq = np.asarray(r["seq"][:k], int); lam[i, j] = MT.labeled_evidence(task.V[seq], task.y[seq], task.Kc)[1]
        rec.update(reference_sharpe=ref, alignment=ali, tilt_strength=lam)
    return rec


def _init(state):
    STATE.update(state)


def _work(name):
    s = STATE; fp = C.task_file(s["results"], s["gold"], s["selection"], name)
    if os.path.exists(fp):
        return name, 0.0
    t0 = time.time(); task = s["load"](name)
    rec = evaluate_one(task, s["priors"][name], s["nu"], s["seeds"][name], s["selection"])
    meta = dict(split=np.array(task.split), family=np.array(task.family), source_unit=np.array(task.source_unit), n_items=np.array(task.n_items),
                methods=np.array(JE.METHODS), budgets=np.array(CONST.BUDGETS), evaluable=np.array(rec is not None),
                n_training_tasks=np.array(s["n_training_tasks"]))
    prior = s["priors"][name]
    meta.update({k: np.array(v) for k, v in DG.task_description(task.M, task.K, task.cluster).items() if k != "n_items"})
    meta.update(prior_level=np.array(prior["m0"]), prior_dispersion=np.array(prior["sigma0"]), prior_correlation=np.array(prior["rho"]),
                prior_eta=np.array(prior["eta"]), n_family_tasks=np.array(prior["n_family"]))
    if rec is not None and s["selection"] == "entropy":
        meta["n_family_sources"] = np.array(s["n_family_sources"][name])
    tmp = fp + ".tmp.npz"                       # numpy keeps a name that already ends in .npz
    np.savez(tmp, **meta, **(rec or {})); os.replace(tmp, fp)
    return name, time.time() - t0


def _lock(d):
    """Create the lock file of a result directory; exit if another live run holds it."""
    fp = os.path.join(d, ".lock")
    if os.path.exists(fp):
        try:
            pid = int(open(fp).read().strip() or 0)
        except ValueError:
            pid = 0
        if os.name == "nt":                       # no portable liveness test: leave the decision to the user
            raise SystemExit("%s exists: another run may be writing to this directory; delete the file if none is" % fp)
        alive = False
        if pid > 0:
            try:
                os.kill(pid, 0); alive = True     # signal 0 only tests whether the process exists
            except ProcessLookupError:
                pass
            except PermissionError:
                alive = True
        if alive:
            raise SystemExit("another run (process %d) is writing to %s" % (pid, d))
        os.remove(fp)                             # left behind by an interrupted run
    with open(fp, "w") as f:
        f.write(str(os.getpid()))
    return fp


def run(inputs, results, selection, names, procs=1, context=None, verbose=True):
    """Evaluate the tasks `names` with the inputs of common.load_inputs and
    write one file per task. Returns the seconds spent."""
    d = os.path.dirname(C.task_file(results, inputs["gold"], selection, "x")); os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):                      # leftovers of an interrupted run
        if f.endswith(".tmp.npz"):
            os.remove(os.path.join(d, f))
    lock = _lock(d); t0 = time.time()
    try:
        pending = [n for n in names if not os.path.exists(C.task_file(results, inputs["gold"], selection, n))]
        state = dict(inputs, results=results, selection=selection)
        if verbose:
            print("[%s | %s] %d tasks, %d to run" % (inputs["gold"], selection, len(names), len(pending)), flush=True)
        if procs <= 1 or len(pending) <= 1:
            _init(state)
            it = map(_work, pending)
            for i, (n, sec) in enumerate(it):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--gold", default="majority", choices=list(CONST.GOLD_STANDARDS) + ["both"])
    ap.add_argument("--selection", default="entropy", choices=["entropy", "random", "both"])
    ap.add_argument("--tasks", default=None, help="comma-separated task names (default: all tasks of the split)")
    ap.add_argument("--data-dir", default=None, help="the data/ directory (default: ../data relative to code/)")
    ap.add_argument("--gold-dir", default=None,
                    help="directory with <task>.csv files (columns item_id, gold_majority, gold_expert) for the tasks whose gold labels are not in data/")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS, help="results directory (default: code/results)")
    ap.add_argument("--procs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)), help="number of processes")
    a = ap.parse_args(); t0 = time.time()
    for gold in (CONST.GOLD_STANDARDS if a.gold == "both" else (a.gold,)):
        inputs = C.load_inputs(gold, a.data_dir, a.gold_dir)
        rows = [r for r in inputs["rows"] if a.split == "all" or r["split"] == a.split]
        names = [r["task"] for r in rows]
        if a.tasks:
            want = a.tasks.split(","); unknown = [n for n in want if n not in names]
            if unknown:
                ap.error("not among the tasks of the split: %s" % ", ".join(unknown))
            names = want
        for selection in (("entropy", "random") if a.selection == "both" else (a.selection,)):
            run(inputs, a.results, selection, names, a.procs)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
