"""Ablations and baselines with a training prior: every task, 20 random
splits, the 10 budgets of the coarse grid (0, 1, 2, 5, 10, 25, 50, 100, 200,
full pool), entropy selection. The splits and the labeled items are those of
`run_evaluation.py`.

Two parts (--part):
  variants   JudgeFolio and JudgeFolio-1 with one setting changed: the
             ablation of Section 4.5 and Appendix E.1 (Figures 3 and E.1), the
             sensitivity to the constants of Appendix E.2 (Tables E.1 and E.2,
             Figure E.2), the replacement of the components of JudgeFolio-1
             one at a time of Appendix E.3 (Table E.3), and the raw-accuracy
             prior direction (Appendix E.1, Supplementary Table S16)
  controls   the baselines that receive a training prior of Appendix C.4
             (Table C.7 and Figure C.5)

The script needs the gold labels of all 232 tasks and stops if some are
missing. The gold labels of 23 tasks are not distributed with the repository;
supply them with --gold-dir (see `run_evaluation.py`). Everything that comes
from the training tasks is computed from all 197 of them when the script
starts: the training priors, the other prior directions of the ablation, the
alignment b re-estimated for the raw direction, and the training accuracy of
the judges.

For each task one file `results/ablations/<gold>/<part>/<task>.npz` is written
with
  sharpe, accuracy, n_eff   (splits, budgets, columns); nan where the budget
                            exceeds the labeling pool
  k, pool, budgets          as in the files of run_evaluation.py
  columns                   names of the variants or of the baselines
  split, family, source_unit, n_items, evaluable, n_training_tasks
and, in the part 'variants',
  alignment                 (splits, 4) alignment of the residual, all-task,
                            same-family, and raw prior directions with the
                            judges' accuracies on the evaluation set
  direction_terms           (5, 7) terms of Eq. (A.9) on all items of the task
                            for these four directions and the agreement rate
                            of the task (rows `directions`, columns `terms`)
  decomposition             (6, 5) change of the Sharpe ratio against equal
                            weights split into mean and standard deviation
                            (rows `decomposition_rows`, columns
                            `decomposition_columns`)
  b_raw                     alignment re-estimated for the raw direction
in the part 'controls',
  training_accuracy_items, skill_prior_items   number of items the two Beta
                            priors are worth
A task whose file exists is skipped, so an interrupted run can be restarted
with the same command.

Examples (run from code/):
  python experiments/run_ablations.py --gold-dir my_gold                     # test tasks, human-majority labels, both parts
  python experiments/run_ablations.py --gold-dir my_gold --split all --procs 8
"""
import argparse
import multiprocessing as mp
import os
import time
import warnings

import numpy as np

import common as C
import run_evaluation as RE
from judgefolio import constants as CONST, controls as CT, diagnostics as DG, metrics as MX, portfolio as PF, priors as JP, selection as SEL, variants as VA

PARTS = ("variants", "controls")
STATE = {}


def ablation_file(results, gold, part, name):
    return os.path.join(results, "ablations", gold, part, name + ".npz")


# ---------------- what the training tasks supply besides the priors ----------------
def training_setup(inputs, verbose=True):
    """For the inputs of common.load_inputs, compute from all training tasks
      directions      task name -> alternative prior directions
                      (variants.alternative_directions)
      accuracy_prior  task name -> (m, kappa), the Beta prior from the
                      training accuracy of the judges
                      (controls.beta_prior_from_training)
      b_raw           alignment re-estimated for the raw direction
                      (variants.raw_direction_alignment)
    Each task uses the training tasks behind its prior (priors.training_pool)."""
    rows = inputs["rows"]; excluded = JP.load_protocol()["excluded"]; train = [r for r in rows if r["split"] == "train"]
    if verbose:
        print("computing the other prior directions and the training accuracies from %d training tasks" % len(train), flush=True)
    stats = []
    for r in train:
        t = inputs["load"](r["task"]); s = JP.task_statistics(t)
        s.update(e_raw=VA.raw_skill(t), accuracy=JP.judge_accuracy(t.V, t.y), mean=PF.masked_mean(t.R, t.M)[0]); stats.append(s)
    directions, accuracy_prior = {}, {}
    for r in rows:
        pool = JP.training_pool(stats, r["task"], r["source_unit"], excluded.get(r["task"], ()))
        directions[r["task"]] = VA.alternative_directions([s["e"] for s in pool], [s["e_raw"] for s in pool], np.array([s["family"] for s in pool]), r["family"])
        accuracy_prior[r["task"]] = CT.beta_prior_from_training(np.array([s["accuracy"] for s in pool]))
    b_raw = VA.raw_direction_alignment([directions[s["name"]]["raw"] for s in stats], [s["mean"] for s in stats])
    return dict(directions=directions, accuracy_prior=accuracy_prior, b_raw=b_raw)


# ---------------- one task ----------------
def evaluate_rows(task, weight_fn, n_rows, split_seed, budgets=C.COARSE_BUDGETS):
    """Sharpe ratio, weighted-majority accuracy, and effective number of
    judges of the weights weight_fn(labeled) -> (n_rows, p) on the held-out
    evaluation sets, for the splits of Section 4.1 and the given budgets under
    entropy selection. Returns None if the task cannot be evaluated; otherwise
    dict(sharpe, accuracy, n_eff, k, pool, splits)."""
    splits = SEL.make_splits(task.cluster, task.entropy, split_seed)
    if splits is None:
        return None
    sh = (len(splits), len(budgets), n_rows); S, A, E = (np.full(sh, np.nan) for _ in range(3)); KK = np.zeros(sh[:2], int)
    for i, r in enumerate(splits):
        ev = r["ev"]
        for j, k0 in enumerate(budgets):
            k = SEL.budget_size(k0, r["pool"]); KK[i, j] = k
            if r["pool"] < k:
                continue
            W = weight_fn(np.asarray(r["seq"][:k], int))
            S[i, j], A[i, j], E[i, j] = MX.evaluate_weights(W, task.R[ev], task.M[ev], task.V[ev], task.y[ev], task.Kc)
    return dict(sharpe=S, accuracy=A, n_eff=E, k=KK, pool=np.array([r["pool"] for r in splits]), splits=splits)


def variants_one(task, prior, nu, directions, b_raw, split_seed):
    """The part 'variants' for one task (None if it cannot be evaluated)."""
    out = evaluate_rows(task, lambda seq: VA.variant_weights(task, seq, prior, nu, directions, b_raw), len(VA.VARIANTS), split_seed)
    if out is None:
        return None
    G = [prior["g"], directions["all"], directions["family"], directions["raw"]]
    ali = np.array([[DG.prior_alignment(g, task.V[r["ev"]], task.y[r["ev"]]) for g in G] for r in out.pop("splits")])
    terms = VA.direction_terms(task.R, task.M, task.V, G + [JP.agreement_rate(task.V)])
    dec = VA.decomposition(task.R, task.M, VA.decomposition_weights(task.V, prior, task.kbar, nu, directions, b_raw))
    out.update(columns=np.array(VA.VARIANTS), alignment=ali, direction_terms=terms, directions=np.array(VA.DIRECTIONS), terms=np.array(VA.TILT_TERMS),
               decomposition=dec, decomposition_rows=np.array(VA.DECOMPOSITION_ROWS), decomposition_columns=np.array(VA.DECOMPOSITION), b_raw=np.array(b_raw))
    return out


def controls_one(task, prior, accuracy_prior, split_seed):
    """The part 'controls' for one task (None if it cannot be evaluated)."""
    m, kappa = accuracy_prior
    out = evaluate_rows(task, lambda seq: CT.control_weights(task, seq, prior, m, kappa), len(CT.CONTROLS), split_seed)
    if out is None:
        return None
    out.pop("splits")
    out.update(columns=np.array(CT.CONTROLS), training_accuracy_items=np.array(kappa),
               skill_prior_items=np.array(CT.skill_prior_items(CT.skill_prior_accuracy(prior, task.kbar), prior)))
    return out


def _init(state):
    STATE.update(state)


def _work(name):
    s = STATE; fp = ablation_file(s["results"], s["gold"], s["part"], name)
    if os.path.exists(fp):
        return name, 0.0
    t0 = time.time(); task = s["load"](name); prior = s["priors"][name]; seed = s["seeds"][name]["split"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if s["part"] == "variants":
            rec = variants_one(task, prior, s["nu"], s["directions"][name], s["b_raw"], seed)
        else:
            rec = controls_one(task, prior, s["accuracy_prior"][name], seed)
    meta = dict(split=np.array(task.split), family=np.array(task.family), source_unit=np.array(task.source_unit), n_items=np.array(task.n_items),
                budgets=np.array(C.COARSE_BUDGETS), evaluable=np.array(rec is not None), n_training_tasks=np.array(s["n_training_tasks"]))
    tmp = fp + ".tmp.npz"                       # numpy keeps a name that already ends in .npz
    np.savez(tmp, **meta, **(rec or {})); os.replace(tmp, fp)
    return name, time.time() - t0


def run(inputs, setup, results, part, names, procs=1, context=None, verbose=True):
    """Run one part for the tasks `names` with the inputs of
    common.load_inputs and the output of training_setup; one file per task.
    Returns the seconds spent."""
    d = os.path.dirname(ablation_file(results, inputs["gold"], part, "x")); os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):                      # leftovers of an interrupted run
        if f.endswith(".tmp.npz"):
            os.remove(os.path.join(d, f))
    lock = RE._lock(d); t0 = time.time()
    try:
        pending = [n for n in names if not os.path.exists(ablation_file(results, inputs["gold"], part, n))]
        state = dict(inputs, results=results, part=part, **setup)
        if verbose:
            print("[%s | %s] %d tasks, %d to run" % (inputs["gold"], part, len(names), len(pending)), flush=True)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--gold", default="majority", choices=list(CONST.GOLD_STANDARDS) + ["both"])
    ap.add_argument("--part", default="both", choices=list(PARTS) + ["both"])
    ap.add_argument("--tasks", default=None, help="comma-separated task names (default: all tasks of the split)")
    ap.add_argument("--data-dir", default=None, help="the data/ directory (default: ../data relative to code/)")
    ap.add_argument("--gold-dir", default=None,
                    help="directory with <task>.csv files (columns item_id, gold_majority, gold_expert) for the tasks whose gold labels are not in data/")
    ap.add_argument("--results", default=C.DEFAULT_RESULTS, help="results directory (default: code/results)")
    ap.add_argument("--procs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)), help="number of processes")
    a = ap.parse_args(); t0 = time.time()
    for gold in (CONST.GOLD_STANDARDS if a.gold == "both" else (a.gold,)):
        inputs = C.load_inputs(gold, a.data_dir, a.gold_dir); setup = training_setup(inputs)
        names = [r["task"] for r in inputs["rows"] if a.split == "all" or r["split"] == a.split]
        if a.tasks:
            want = a.tasks.split(","); unknown = [n for n in want if n not in names]
            if unknown:
                ap.error("not among the tasks of the split: %s" % ", ".join(unknown))
            names = want
        for part in (PARTS if a.part == "both" else (a.part,)):
            run(inputs, setup, a.results, part, names, a.procs)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
