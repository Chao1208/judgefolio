"""Evaluation of judge weights on a set of items: the Sharpe ratio of Eqs. (1)
and (2), the accuracy of the weighted majority vote, and the effective number
of judges. Every function is pure and takes a batch of weight vectors W (C, p).
"""
import numpy as np

from .baselines import onehot_votes


def portfolio_returns(R, M, W):
    """Per-item portfolio returns R_i(w) of Eq. (1), renormalized over the
    judges with a valid vote. R, M: (n, p); W: (C, p). Returns (returns (n, C),
    mask (n, C)); the mask is False where no judge with positive weight has a
    valid vote, and such an item has no return (Appendix B.3)."""
    W = np.atleast_2d(W)
    avail = M.astype(float) @ W.T
    num = R @ W.T
    okm = avail > 0
    return np.where(okm, num / np.where(okm, avail, 1), 0.0), okm


def sharpe(R, M, W):
    """Across-item Sharpe ratio of Eq. (2) for each weight vector: mean over
    population standard deviation of the per-item portfolio returns. nan when
    the standard deviation is 0."""
    r, okm = portfolio_returns(R, M, W)
    n = okm.sum(0)
    m = r.sum(0) / np.maximum(n, 1)
    sd = np.sqrt((okm * (r - m) ** 2).sum(0) / np.maximum(n, 1))
    return np.where(sd > 0, m / np.where(sd > 0, sd, 1), np.nan)


def weighted_majority_accuracy(W, V, y, Kc):
    """Accuracy of the weighted majority vote for each weight vector: the label
    with the most weight wins, and tied labels share the credit. An item on
    which no judge with positive weight has a valid vote counts as an error
    (Appendix B.3). Only items with a known class (y >= 0) are counted; nan if
    there is none. V: (n, p) votes, y: (n,) class labels."""
    W = np.atleast_2d(np.asarray(W, float)); y = np.asarray(y); keep = y >= 0
    if not keep.any():
        return np.full(len(W), np.nan)
    O, _ = onehot_votes(np.asarray(V)[keep], Kc)
    Sc = np.einsum("ijc,wj->wic", O, W)
    top = Sc.max(2, keepdims=True); tie = np.isclose(Sc, top, rtol=0, atol=1e-12) & (top > 0)
    hit = np.take_along_axis(tie, y[keep][None, :, None], 2)[..., 0]
    ntie = tie.sum(2)
    return np.where(ntie > 0, hit / np.maximum(ntie, 1), 0.0).mean(1)


def effective_number(W):
    """Effective number of judges (sum w)^2 / sum w^2 of each weight vector."""
    W = np.atleast_2d(np.asarray(W, float)); s2 = (W * W).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s2 > 0, W.sum(1) ** 2 / s2, np.nan)


def evaluate_weights(W, R, M, V, y, Kc):
    """(Sharpe, weighted-majority accuracy, effective number of judges) of each
    row of W on the given items; a row that contains nan (a method that is not
    defined) gives nan."""
    W = np.atleast_2d(W); ok = np.isfinite(W).all(1); n = len(W); s, a, e = (np.full(n, np.nan) for _ in range(3))
    if ok.any():
        s[ok] = sharpe(R, M, W[ok]); a[ok] = weighted_majority_accuracy(W[ok], V, y, Kc); e[ok] = effective_number(W[ok])
    return s, a, e
