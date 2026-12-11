"""Evaluation protocol of Section 4.1: random splits by item cluster into a
labeling pool and a held-out evaluation set, and the order in which the items
of the pool are labeled (highest vote entropy first, or at random).
"""
import hashlib

import numpy as np

from .constants import N_SPLITS, MIN_EVAL_ITEMS, FULL_POOL


def entropy_order(entropy, pool):
    """Items of `pool` by decreasing vote entropy; items with exactly equal
    entropy values keep the order of `pool` (Appendix B.3). The first k items
    are the k labeled items."""
    pool = np.asarray(pool)
    return pool[np.argsort(-np.asarray(entropy)[pool], kind="stable")]


def name_seed(tag, name):
    """Seed derived from a task name: the first 32 bits of sha256(tag + name)."""
    return int(hashlib.sha256((str(tag) + str(name)).encode()).hexdigest()[:8], 16)


def make_splits(cluster, entropy, seed, n_splits=N_SPLITS, min_eval=MIN_EVAL_ITEMS):
    """Random splits of a task by item cluster (Section 4.1).

    For each split, half of the clusters (rounded down) form the held-out
    evaluation set and the rest the labeling pool. Returns a list of dicts
      ev      indices of the evaluation items
      pool    number of items in the labeling pool
      seq     the pool by decreasing vote entropy (entropy selection)
      rseq    the pool in random order (random selection)
    or None if an evaluation set has fewer than `min_eval` items (the task is
    not evaluated). `seed` seeds numpy's default generator, which is consumed
    in a fixed order: per split, one permutation of the clusters, then one
    permutation of the pool.
    """
    _, inv = np.unique(cluster, return_inverse=True)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_splits):
        cl = rng.permutation(inv.max() + 1)
        ev = np.where(np.isin(inv, cl[: len(cl) // 2]))[0]
        pool = np.where(~np.isin(inv, cl[: len(cl) // 2]))[0]
        if len(ev) < min_eval:
            return None
        seq = entropy_order(entropy, pool)
        rseq = rng.permutation(pool)
        out.append(dict(ev=ev, pool=len(pool), seq=seq, rseq=rseq))
    return out


def budget_size(k, pool):
    """Number of labeled items for the budget code k (FULL_POOL = the whole pool)."""
    return pool if k == FULL_POOL else k
