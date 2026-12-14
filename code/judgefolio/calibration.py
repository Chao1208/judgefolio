"""Determining the constants b, kappa_0, and nu (Appendix B.2).

The three constants are computed from their definitions on the training
tasks, without looking at the Sharpe ratio of any method:
  b        `alignment`: correlation of the prior direction with the
           standardized mean excess returns of the judges on a task
  kappa_0  `noise_to_signal`: noise variance of a single item, net of the
           panel average, over the cross-sectional variance of the means
  nu       `predictive_loss` (Eq. (B.2)) on a logarithmic grid, minimized by
           `prior_strength`; `prior_strength_stability` re-estimates it on
           4 of 5 random folds of the data sources

The functions do arithmetic only: they read no file and print nothing.
"""
import warnings

import numpy as np

from . import portfolio as PF

NU_GRID = np.geomspace(4.0, 65536.0, 57)      # 57 logarithmically spaced points from 4 to 65,536
NU_BUDGETS = (2, 5, 10, 25, 50, 100, 200, -1)  # the budgets of the loss; -1 is the full pool
STABILITY_FOLDS = 5                            # nu is re-estimated on 4 of 5 folds of the data sources,
STABILITY_REPEATS = 200                        # 200 times (1,000 estimates),
STABILITY_SEED = 988                           # with this seed


# ---------------- prior alignment b ----------------
def alignment(g, mu):
    """b_t = corr(g, zs(mu_t)): Pearson correlation across judges between the
    prior direction and the mean excess returns of the judges on a task."""
    return float(np.mean(PF.zs(np.asarray(g, float)) * PF.zs(np.asarray(mu, float))))


# ---------------- noise-to-signal ratio kappa_0 ----------------
def noise_to_signal(mu, Sigma):
    """kappa_0 of one set of items: v1 / var(mu), with
    v1 = [tr Sigma - 1' Sigma 1 / p] / p the average over judges of the
    variance of the single-item return net of the panel average, and var(mu)
    the cross-sectional variance of the mean returns. mu: (p,), Sigma: (p, p)
    mean and covariance of the judge returns on the items."""
    Sigma = np.asarray(Sigma, float); p = Sigma.shape[0]; H = np.eye(p) - 1.0 / p
    return float(np.trace(H @ Sigma @ H) / p / float(np.var(mu)))


# ---------------- prior strength nu ----------------
def predictive_loss(Sigma, S):
    """Negative Gaussian predictive log-likelihood of Eq. (B.2), constants
    dropped: log det Sigma + tr(Sigma^{-1} S). Sigma: the covariance that is
    assessed; S: sample covariance of the returns on the evaluation set."""
    ev, U = np.linalg.eigh((Sigma + Sigma.T) / 2); ev = np.clip(ev, 1e-12, None)
    return float(np.log(ev).sum() + (np.einsum("ij,ij->j", U, S @ U) / ev).sum())


def loss_curve(Sigma_E, Sigma_LW, k, S, grid=NU_GRID):
    """Eq. (B.2) for the combined covariance (nu Sigma_E + k Sigma_LW) / (nu + k)
    at every nu of the grid, followed by its value for Sigma_E alone
    (nu = infinity). Returns (len(grid) + 1,)."""
    return np.array([predictive_loss((nu * Sigma_E + k * Sigma_LW) / (nu + k), S) for nu in grid] + [predictive_loss(Sigma_E, S)])


def argmin_log_grid(x, y):
    """Minimizer of y over a logarithmically spaced grid x, refined by
    parabolic interpolation in ln x through the minimizing grid point and its
    two neighbors; a minimum at an end of the grid is returned as it is."""
    x = np.asarray(x, float); y = np.asarray(y, float); i = int(np.nanargmin(y))
    if i == 0 or i == len(x) - 1:
        return float(x[i])
    l = np.log(x[i - 1:i + 2]); a, b, c = y[i - 1:i + 2]; den = a - 2 * b + c
    return float(np.exp(l[1] + 0.5 * (l[1] - l[0]) * (a - c) / den)) if den > 0 else float(x[i])


def total_loss(L, sources=None, budgets=None):
    """Total loss as a function of nu: L is (sources, budgets, len(grid) + 1),
    the loss averaged over splits within a task and over tasks within a data
    source; it is averaged over the data sources (`sources`: indices, default
    all) and summed over the budgets (`budgets`: indices, default all)."""
    x = L if sources is None else L[sources]; x = x if budgets is None else x[:, budgets]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nansum(np.nanmean(x, 0), 0)


def prior_strength(L, sources=None, budgets=None, grid=NU_GRID):
    """nu: the minimizer of the total loss (total_loss) on the grid, refined
    by argmin_log_grid; infinity if Sigma_E alone has a smaller loss than
    every grid point."""
    y = total_loss(L, sources, budgets)
    return float("inf") if y[-1] <= np.nanmin(y[:-1]) else argmin_log_grid(grid, y[:-1])


def random_folds(n, n_folds, rng):
    """Random assignment of n data sources (in sorted order of their names) to
    n_folds folds of nearly equal size. Returns (n,) fold numbers."""
    f = np.empty(n, int); f[rng.permutation(n)] = np.arange(n) % n_folds
    return f


def prior_strength_stability(L, budgets=None, n_folds=STABILITY_FOLDS, n_repeats=STABILITY_REPEATS, seed=STABILITY_SEED, grid=NU_GRID):
    """Re-estimates of nu on n_folds - 1 of n_folds random folds of the data
    sources, repeated n_repeats times ("Stability of nu", Appendix B.2).
    Returns the (n_repeats * n_folds,) estimates."""
    rng = np.random.default_rng(seed); n = len(L); est = []
    for _ in range(n_repeats):
        fo = random_folds(n, n_folds, rng)
        for f in range(n_folds):
            est.append(prior_strength(L, np.where(fo != f)[0], budgets, grid))
    return np.array(est)
