"""Running the seven methods on one task under the protocol of Section 4.1.

`method_weights` gives the weights of every method for one set of labeled
items; `evaluate_task` loops over the random splits and the labeling budgets
and scores the weights on the held-out evaluation sets.
"""
import numpy as np

from . import baselines as BL
from . import methods as MT
from . import metrics as MX
from . import selection as SEL
from .constants import BUDGETS, FULL_POOL, N_SPLITS

METHODS = ["Equal weights", "One-coin", "Best single judge", "Dawid-Skene", "JudgeFolio", "JudgeFolio-1", "JudgeFolio (no prior)"]


def unsupervised_onecoin(task):
    """Unsupervised one-coin weights of a task (from all its votes; no gold labels)."""
    return BL.unsupervised_onecoin_weights(task.V, task.Kc, task.kbar, Ki=np.asarray(task.K).astype(int))


def method_weights(task, labeled, prior, nu, tie_keys=None, onecoin_k0=None):
    """Weights of the seven methods of the paper for one task and one set of
    labeled items. Returns a (7, p) array in the order of METHODS.

    task      data.Task
    labeled   indices of the labeled items (their gold labels are the only
              ones read), in the order in which they were chosen
    prior     training prior of the task (priors.make_prior or
              priors.training_priors)
    nu        prior strength of the correlation prior, Eq. (9)
    tie_keys  (p,) random keys that break ties of the best single judge
              (smaller first); None = judge order
    onecoin_k0  unsupervised one-coin weights, if already computed

    With no labeled item, one-coin is the unsupervised one-coin, JudgeFolio
    (no prior) is equal weights, and the best single judge is not defined
    (a row of nan).
    """
    seq = np.asarray(labeled, int); k = len(seq); p = task.n_judges
    X, M = task.R[seq], task.M[seq]; V, y = task.V[seq], task.y[seq]
    eq = BL.equal_weights(p); u = np.arange(p, dtype=float) if tie_keys is None else tie_keys
    if k > 0:
        cc, nn = MT.correct_counts(V, y)
        oc = BL.onecoin_weights(cc, nn, task.kbar); t1 = BL.best_single_judge_weights(cc, nn, u)
    else:
        oc = unsupervised_onecoin(task) if onecoin_k0 is None else onecoin_k0; t1 = np.full(p, np.nan)
    ds = BL.dawid_skene_weights(task.V, task.Kc, seq, task.y, task.kbar)
    jf = MT.judgefolio_weights(X, M, prior, task.kbar, nu)[0]
    zS, lam, _ = MT.labeled_evidence(V, y, task.Kc)
    jf1 = MT.judgefolio1_weights(X, M, prior, zS, lam)[0]
    np0 = MT.judgefolio_no_prior_weights(X, M)
    return np.vstack([eq, oc, t1, ds, jf, jf1, np0])


def evaluate_task(task, prior, nu, split_seed, tie_seed, budgets=BUDGETS, n_splits=N_SPLITS, selection="entropy", keep_weights=False):
    """Sharpe ratio, weighted-majority accuracy, and effective number of judges
    of the seven methods on one task (Section 4.1).

    The task is split `n_splits` times by item cluster (generator seeded with
    `split_seed`). For each split and each budget k, the first k items of the
    labeling pool in entropy order (selection='entropy') or in random order
    (selection='random') are labeled, the weights are computed from them, and
    they are scored on the held-out evaluation set. The budget FULL_POOL (-1)
    labels the whole pool. The tie-breaking keys of
    the best single judge come from a generator seeded with `tie_seed`, one
    draw of p uniform numbers per (split, budget).

    Returns None if the task cannot be evaluated (an evaluation set with fewer
    than 50 items); otherwise a dict with
      sharpe, accuracy, n_eff   arrays (n_splits, len(budgets), 7); nan where a
                                method is not defined or the pool is smaller
                                than the budget
      k                         (n_splits, len(budgets)) number of labeled items
      pool                      (n_splits,) size of the labeling pool
      methods, budgets
      weights                   (n_splits, len(budgets), 7, p) if keep_weights
    """
    splits = SEL.make_splits(task.cluster, task.entropy, split_seed, n_splits)
    if splits is None:
        return None
    p = task.n_judges; rng = np.random.default_rng(tie_seed); oc0 = unsupervised_onecoin(task)
    sh = (len(splits), len(budgets), len(METHODS)); S, A, E = (np.full(sh, np.nan) for _ in range(3)); KK = np.zeros(sh[:2], int)
    W = np.full(sh + (p,), np.nan) if keep_weights else None
    for i, r in enumerate(splits):
        ev = r["ev"]
        for j, k0 in enumerate(budgets):
            k = r["pool"] if k0 == FULL_POOL else k0; KK[i, j] = k; u = rng.random(p)
            if r["pool"] < k:
                continue
            # the whole pool is the same set of items under both selections; it is taken in entropy order
            order = r["seq"] if selection == "entropy" or k == r["pool"] else r["rseq"]
            w = method_weights(task, np.asarray(order[:k], int), prior, nu, u, oc0)
            S[i, j], A[i, j], E[i, j] = MX.evaluate_weights(w, task.R[ev], task.M[ev], task.V[ev], task.y[ev], task.Kc)
            if keep_weights:
                W[i, j] = w
    out = dict(sharpe=S, accuracy=A, n_eff=E, k=KK, pool=np.array([r["pool"] for r in splits]), methods=list(METHODS), budgets=list(budgets))
    if keep_weights:
        out["weights"] = W
    return out
