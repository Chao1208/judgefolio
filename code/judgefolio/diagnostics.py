"""Two quantities that describe a task and use all gold labels of a set of
items: the reference portfolio of Section 4.4 and the alignment of the prior
direction with the judges' accuracies (Sections 4.5 and 6).

Neither is available at deployment; the experiments use them to describe the
results. Every function is pure.
"""
import numpy as np

from . import portfolio as PF
from .priors import judge_accuracy


def pairwise_moments(R, M):
    """Mean and covariance of judge excess returns over a set of items, each
    entry over the items on which the judges involved have a valid vote
    (pairwise-complete). The covariance is projected onto the positive
    semidefinite matrices (eigenvalues below 1e-10 are raised to 1e-10).
    R, M: (n, p) returns and validity mask. Returns (mu, Sigma)."""
    Mf = M.astype(float)
    mu = R.sum(0) / Mf.sum(0)
    N = Mf.T @ Mf
    A = R.T @ R
    S = R.T @ Mf
    mj = S / N
    cov = A / N - mj * mj.T
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    return mu, (vecs * np.clip(vals, 1e-10, None)) @ vecs.T


def reference_weights(R, M):
    """Reference portfolio of Section 4.4: the long-only tangency portfolio
    computed from the returns of a set of items with all their gold labels
    (in the paper, all items of the labeling pool)."""
    return PF.tangency_long_only(*pairwise_moments(R, M))[0]


def prior_alignment(g, V, y):
    """Alignment of a prior direction with the judges' accuracies on a set of
    items: the Pearson correlation across judges between g and the accuracy
    of each judge on the items with a known class. nan with fewer than three
    judges with an accuracy, or when either side is constant."""
    y = np.asarray(y); keep = y >= 0
    if not keep.any():
        return float("nan")
    t = judge_accuracy(np.asarray(V)[keep], y[keep]); g = np.asarray(g, float); ok = np.isfinite(t) & np.isfinite(g)
    if ok.sum() < 3 or np.std(g[ok]) == 0 or np.std(t[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(g[ok], t[ok])[0, 1])
