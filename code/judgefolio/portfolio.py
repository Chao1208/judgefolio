"""Portfolio mathematics: standardization, moments of the labeled items, the
Ledoit-Wolf covariance, and the long-only tangency portfolio.

Every function is pure: it does arithmetic on arrays and neither reads files
nor prints. Notation follows the paper: returns are excess returns
(correct minus 1/K_i, Eq. (1)), X is the (k, p) matrix of returns of the p
judges on k labeled items, and M is the (k, p) validity mask.
"""
import numpy as np
from scipy.optimize import minimize


# ---------------- standardization (Section 3.1) ----------------
def zs(x):
    """zs(x) = (x - mean) / sd across judges (population sd). Missing entries
    (nan) are replaced by the mean first; a constant vector gives zeros."""
    x = np.where(np.isnan(x), np.nanmean(x, -1, keepdims=True) if x.ndim > 1 else np.nanmean(x), x)
    mu = x.mean(-1, keepdims=True)
    sd = x.std(-1, keepdims=True)
    return np.where(sd > 1e-9, (x - mu) / np.where(sd > 1e-9, sd, 1), 0.0)


def effective_classes(K):
    """K-bar = 1 / mean_i(1 / K_i), the effective number of candidate labels (Section 3.5)."""
    return float(1.0 / np.mean(1.0 / np.asarray(K, float)))


# ---------------- moments of the labeled items (Section 3.3) ----------------
def masked_mean(X, M):
    """Sample mean of excess returns mu-hat_j over the valid votes of judge j
    (0 for a judge without valid votes), and the number of valid votes n_j."""
    M = np.asarray(M, bool); n = M.sum(0)
    return np.where(n > 0, np.where(M, X, 0).sum(0) / np.maximum(n, 1), 0.0), n


def fill_center(X, M):
    """Fill a missing vote with the sample mean of that judge, then center each
    column (Appendix B.3). A judge without valid votes gets a zero column.
    Returns (centered matrix, column means)."""
    X = np.asarray(X, float); M = np.asarray(M, bool); n = M.sum(0)
    m = np.where(n > 0, np.where(M, X, 0).sum(0) / np.maximum(n, 1), 0.0)
    Xf = np.where(M, X, m[None, :])
    return Xf - m[None, :], m


def ledoit_wolf(Xc):
    """Ledoit and Wolf (2004) shrinkage of the sample covariance toward a
    multiple of the identity, with the data-determined intensity delta.
    Xc is centered. Returns (covariance, delta, mean variance)."""
    Xc = np.asarray(Xc, float); n, p = Xc.shape; S = Xc.T @ Xc / n; m = float(np.trace(S) / p)
    d2 = float(((S - m * np.eye(p)) ** 2).sum() / p)
    b2 = float(sum(((np.outer(x, x) - S) ** 2).sum() for x in Xc) / (p * n * n))
    delta = 1.0 if d2 <= 0 else min(b2, d2) / d2
    return delta * m * np.eye(p) + (1 - delta) * S, float(delta), m


def lw_cov(X, M):
    """Ledoit-Wolf covariance of the labeled items (Section 3.3). It is defined
    for k >= 2 and a positive trace; otherwise the identity is returned and the
    second value is True (degenerate)."""
    X = np.asarray(X, float)
    if len(X) < 2:
        return np.eye(X.shape[1]), True
    Xc, _ = fill_center(X, M); Sig, _, m = ledoit_wolf(Xc)
    return (np.eye(X.shape[1]), True) if m * X.shape[1] <= 1e-12 else (Sig, False)


def correlation_matrix(R, M):
    """Across-item correlation matrix C_t of judge excess returns on a task
    (Section 3.4), with missing votes filled by the mean of the judge."""
    Xc, _ = fill_center(R, M); S = Xc.T @ Xc / len(Xc); d = np.sqrt(np.clip(np.diag(S), 1e-12, None))
    return S / np.outer(d, d)


# ---------------- constant correlation (Eq. (6)) ----------------
def mean_offdiag(C):
    """Average off-diagonal entry of a square matrix."""
    p = len(C); return float((C.sum() - np.trace(C)) / (p * (p - 1)))


def constant_correlation(C):
    """C_E = (1 - rho) I + rho 11' with rho the average off-diagonal entry of C (Eq. (6))."""
    p = len(C); r = float((C.sum() - np.trace(C)) / (p * (p - 1))); return (1 - r) * np.eye(p) + r * np.ones((p, p))


# ---------------- long-only tangency portfolio (Eq. (10), Appendix B.3) ----------------
def max_sharpe(mu, cov):
    """Long-only maximum-Sharpe weights. The Charnes-Cooper transformation
    turns Eq. (10) into the convex quadratic program
    min y' cov y  s.t.  mu' y = 1, y >= 0, solved with SLSQP; w = y / sum(y).
    If no component of mu is positive the weights are equal. Raises
    AssertionError if the solver does not converge."""
    p = len(mu)
    if (mu <= 0).all():
        return np.ones(p) / p
    cons = [{"type": "eq", "fun": lambda y: mu @ y - 1, "jac": lambda y: mu}]
    pos = np.clip(mu, 0, None)
    y0 = pos / (pos @ mu)
    res = minimize(lambda y: y @ cov @ y, y0, jac=lambda y: 2 * cov @ y, method="SLSQP",
                   bounds=[(0, None)] * p, constraints=cons, options={"maxiter": 1000, "ftol": 1e-14})
    assert res.success, res.message
    y = np.clip(res.x, 0, None)
    return y / y.sum()


def tangency_long_only(mu, Sig):
    """Long-only tangency portfolio of (mu, Sig), Eq. (10). Equal weights when
    mu is nonpositive in every component or the solver does not converge
    (Appendix B.3). Returns (weights, flag) with flag 'ok', 'allneg', or 'fail'."""
    p = len(mu)
    if (np.asarray(mu) <= 0).all():
        return np.ones(p) / p, "allneg"
    try:
        w = max_sharpe(np.asarray(mu, float), np.asarray(Sig, float))
    except AssertionError:
        w = None
    return (np.ones(p) / p, "fail") if w is None else (w, "ok")


# ---------------- closed form under constant correlation (Proposition 2) ----------------
def onefactor_threshold(mu, beta, d, sf2=1.0, tol=1e-14):
    """Root c of c = sf2 * sum_j beta_j max(mu_j - c beta_j, 0) / d_j, by
    bisection. It is the threshold of the long-only tangency portfolio under a
    one-factor covariance sf2 * beta beta' + diag(d): w_j is proportional to
    max(mu_j - c beta_j, 0) / d_j."""
    f = lambda c: c - sf2 * np.sum(beta * np.clip(mu - c * beta, 0, None) / d)
    lo, hi = min(0.0, float(np.min(mu / beta))) - 1.0, float(np.max(mu / beta)) + 1.0
    while f(lo) > 0:
        lo -= 2 * abs(lo) + 1
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def constant_corr_threshold(mu, rho):
    """Threshold theta of Proposition 2 (equal variances, constant correlation
    rho): theta = rho / (1 - rho) * sum_j max(mu_j - theta, 0)."""
    mu = np.asarray(mu, float)
    return onefactor_threshold(mu, np.ones(len(mu)), np.full(len(mu), 1.0 - rho), rho)


def constant_corr_tangency(mu, rho):
    """Long-only tangency weights under equal variances and constant
    correlation: w_j proportional to max(mu_j - theta, 0) (Proposition 2)."""
    mu = np.asarray(mu, float); x = np.clip(mu - constant_corr_threshold(mu, rho), 0, None)
    return x / x.sum()


def truncated_tilt(z, lam=1.0):
    """Truncated tilt of Eq. (13): w_j proportional to max(1 + lam z_j, 0)."""
    w = np.clip(1 + lam * np.asarray(z, float), 0, None)
    return w / w.sum(-1, keepdims=True)
