"""Example: the seven methods of the paper on one task.

For one task and a few labeling budgets k, this script computes the judge
weights of JudgeFolio, JudgeFolio-1, JudgeFolio (no prior), and the four
baselines, and prints their Sharpe ratio and weighted-majority accuracy on the
held-out evaluation sets (means over 20 random splits), followed by the
weights of the first split.

The script needs the gold labels of all 232 tasks, because the training prior
of a task is computed from all 197 training tasks, as in the paper. The gold
labels of 23 tasks are not distributed with the repository; the script stops
and lists them unless they are supplied with --gold-dir (one file <task>.csv
per task with the columns item_id, gold_majority, gold_expert). Nothing is
downloaded.

Usage (from the `code/` directory):
    python examples/run_task.py --gold-dir my_gold
    python examples/run_task.py --gold-dir my_gold --task ambifc-950 --budgets 0,10,50,200
"""
import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from judgefolio import constants as CONST, data as JD, evaluate as JE, priors as JP, selection as SEL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="ambifc-950", help="name of a task (see data/tasks.csv)")
    ap.add_argument("--gold", default="majority", choices=CONST.GOLD_STANDARDS, help="gold standard")
    ap.add_argument("--budgets", default="0,10,50,200", help="labeling budgets, comma-separated; -1 = the full labeling pool")
    ap.add_argument("--data-dir", default=None, help="the data/ directory (default: ../data relative to code/)")
    ap.add_argument("--gold-dir", default=None,
                    help="directory with <task>.csv files (columns item_id, gold_majority, gold_expert) for the tasks whose gold labels are not in data/")
    a = ap.parse_args()
    try:
        budgets = [int(x) for x in a.budgets.split(",")]
    except ValueError:
        budgets = None
    if not budgets or any(k < 0 and k != CONST.FULL_POOL for k in budgets):
        ap.error("--budgets takes comma-separated integers that are 0 or larger, or -1 for the full labeling pool, for example 0,10,50,200")
    try:
        stored = JP.training_priors(a.gold, a.data_dir, a.gold_dir)
        task = JD.load_task(a.task, a.gold, a.data_dir, a.gold_dir)
    except JD.GoldIncomplete as e:
        sys.exit(str(e))
    except KeyError:
        sys.exit("Unknown task %s; the tasks are listed in data/tasks.csv." % a.task)
    prior = stored["priors"][task.name]; nu = stored["constants"]["nu"]
    seeds = stored["seeds"].get(task.name) or dict(split=SEL.name_seed("split|", task.name), tie=SEL.name_seed("tie|", task.name))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = JE.evaluate_task(task, prior, nu, seeds["split"], seeds["tie"], budgets=budgets, keep_weights=True)
    if out is None:
        sys.exit("Task %s cannot be evaluated: an evaluation set has fewer than %d items." % (task.name, CONST.MIN_EVAL_ITEMS))
    print("Task %s (%s, family %s): %d items, %d judges, %d labels, gold standard: %s" % (task.name, task.split, task.family, task.n_items, task.n_judges, task.Kc, a.gold))
    print("Training prior: computed from %d training tasks; m0 = %.4f, sigma0 = %.4f, rho_E = %.3f" % (stored["n_training_tasks"], prior["m0"], prior["sigma0"], prior["rho"]))
    print("Constants: b = %.4f, kappa0 = %.2f, nu = %.1f" % (prior["b"], prior["kappa0"], nu))
    print("Labeling pool: %d to %d items over the %d splits\n" % (out["pool"].min(), out["pool"].max(), len(out["pool"])))
    name = lambda k: "full pool" if k == CONST.FULL_POOL else "k = %d" % k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S, A, E = (np.nanmean(out[q], 0) for q in ("sharpe", "accuracy", "n_eff"))
    for title, X, fmt in (("Sharpe ratio (mean over splits)", S, "%10.4f"), ("Weighted-majority accuracy, % (mean over splits)", 100 * A, "%10.2f"), ("Effective number of judges (mean over splits)", E, "%10.2f")):
        print(title); print("  %-22s" % "method" + "".join("%10s" % name(k) for k in budgets))
        for mi, m in enumerate(out["methods"]):
            print("  %-22s" % m + "".join((fmt % X[j, mi]) if np.isfinite(X[j, mi]) else "%10s" % "n/a" for j in range(len(budgets))))
        print()
    print("Weights on the first split (the five judges with the largest weight; the number is the weight in %)")
    for j, k in enumerate(budgets):
        print("  " + name(k))
        for mi, m in enumerate(out["methods"]):
            w = out["weights"][0, j, mi]
            if not np.isfinite(w).all():
                print("    %-22s n/a" % m); continue
            top = [t for t in np.argsort(-w, kind="stable")[:5] if w[t] > 0]
            print("    %-22s %s" % (m, "  ".join("%s %4.1f" % (CONST.JUDGES[t], 100 * w[t]) for t in top)))


if __name__ == "__main__":
    main()
