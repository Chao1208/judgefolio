"""Summaries of the evaluation across tasks and data sources (Section 4.1).

The paper reports a result in three steps: within a task, the mean over the
random splits; within a data source, the mean over its tasks; across data
sources, the median (the mean in Appendix C.10). A comparison of two methods
is the difference of their values on the same splits, summarized in the same
way. Intervals are family-clustered bootstrap intervals: families are drawn
with replacement, and a drawn family brings all of its data sources.

Every function is pure: it does arithmetic on arrays and neither reads files
nor prints.
"""
import warnings

import numpy as np
from scipy.stats import spearmanr

N_BOOT = 2000                 # bootstrap draws of the pointwise intervals
BOOT_SEED = 0                 # seed of the pointwise intervals
SAVING_SEED = 992             # seed of the intervals of the label savings
SAVING_BUDGETS = (1, 2, 5, 10, 20, 25, 50, 100)   # one-coin budgets at which the label savings are reported
SAVING_MAX_BUDGET = 100       # the labels needed are searched among the budgets up to this one
AGREEMENT_BOOT = 300          # draws and seed of the interval of difference_agreement
AGREEMENT_SEED = 984


# ---------------- from splits to tasks to data sources ----------------
def mean_over_splits(X, k, pool):
    """Mean over the splits of one task. X: (splits, budgets, ...) values,
    k: (splits, budgets) numbers of labeled items, pool: (splits,) sizes of the
    labeling pool. A budget that does not fit into the pool of every split is
    left out (nan)."""
    X = np.asarray(X, float); ok = (np.asarray(k) <= np.asarray(pool)[:, None]).all(0)
    return np.where(ok.reshape((-1,) + (1,) * (X.ndim - 2)), X.mean(0), np.nan)


def source_units(units, families):
    """Data sources of a list of tasks. units, families: one entry per task.
    Returns (names of the data sources in sorted order, index of the data
    source of each task, family label of each data source). The family label
    of a data source with tasks of several families joins their names with
    '+'; it is the cluster of the bootstrap."""
    us = sorted(set(units)); ui = np.array([us.index(u) for u in units])
    lab = np.array(["+".join(sorted({f for f, u in zip(families, units) if u == x})) for x in us])
    return us, ui, lab


def to_units(A, ui, nu):
    """Task-level array (tasks, ...) -> source-level array (sources, ...): the
    mean over the tasks of a data source that have a value."""
    A = np.asarray(A, float); U = np.full((nu,) + A.shape[1:], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(nu):
            U[i] = np.nanmean(A[ui == i], 0)
    return U


# ---------------- family-clustered bootstrap ----------------
def cluster_draws(groups, n_boot=N_BOOT, seed=BOOT_SEED):
    """Bootstrap draws clustered by family. Each draw takes as many families
    as there are, with replacement, and all data sources of the drawn families.
    Returns a list of n_boot index arrays into the data sources."""
    groups = np.asarray(groups); gs = sorted(set(groups.tolist())); idx = [np.where(groups == g)[0] for g in gs]
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[i] for i in row]) for row in rng.integers(0, len(gs), (n_boot, len(gs)))]


def median_interval(x, groups, n_boot=N_BOOT, seed=BOOT_SEED):
    """Family-clustered bootstrap 95% interval of the median of x (one value
    per data source): the 2.5th and 97.5th percentiles of the medians of the draws."""
    x = np.asarray(x, float)
    bs = np.array([np.median(x[ix]) for ix in cluster_draws(groups, n_boot, seed)])
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def paired_stat(x, groups, n_boot=N_BOOT, seed=BOOT_SEED):
    """Summary of one value per data source (typically a paired difference of
    two methods): number of data sources with a value, median, mean, numbers of
    positive and negative data sources, and the bootstrap interval of the
    median. None if no data source has a value."""
    x = np.asarray(x, float); ok = np.isfinite(x)
    if not ok.any():
        return None
    x, g = x[ok], np.asarray(groups)[ok]
    return dict(n_units=int(len(x)), median=float(np.median(x)), mean=float(np.mean(x)), win=int((x > 0).sum()), lose=int((x < 0).sum()),
                ci=median_interval(x, g, n_boot, seed) if n_boot else None)


def significance(stat):
    """+1 if the interval of a paired_stat lies above zero, -1 if below, 0 if
    it contains zero (or there is no value)."""
    if stat is None or stat["ci"] is None:
        return 0
    return 1 if stat["ci"][0] > 0 else (-1 if stat["ci"][1] < 0 else 0)


def nanmedian(x):
    """Median over the finite entries; None if there is none."""
    x = np.asarray(x, float)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else None


def leave_one_family_out(x, groups):
    """Medians of x over the data sources after removing one family at a time.
    Returns dict(all, min, min_family, max, max_family); a data source with
    tasks of several families is removed with each of them."""
    groups = np.asarray(groups); fams = sorted({f for g in groups.tolist() for f in g.split("+")})
    v = {f: nanmedian(x[np.array([f not in g.split("+") for g in groups])]) for f in fams}
    v = {f: m for f, m in v.items() if m is not None}
    return dict(all=nanmedian(x), min=min(v.values()), min_family=min(v, key=v.get), max=max(v.values()), max_family=max(v, key=v.get))


# ---------------- derived quantities of the main text ----------------
def relative_error_reduction(gain, accuracy_equal):
    """Relative reduction of the error rate of the weighted majority vote, in
    percent: gain / (100 - accuracy_equal), with `gain` the median paired
    accuracy difference against equal weights and `accuracy_equal` the median
    accuracy of equal weights, both in percentage points (Section 4.2)."""
    return 100.0 * gain / (100.0 - accuracy_equal)


def gap_closed(S_method, S_equal, S_reference, ui, nu, min_gap=0.01):
    """Share of the gap between equal weights and the reference portfolio that
    a method closes (Section 4.4). All inputs are task-level Sharpe ratios
    (means over splits): S_method and S_equal (tasks,) at one budget,
    S_reference (tasks,). The ratio (S_method - S_equal) / (S_reference -
    S_equal) is taken per task, tasks with a gap of at most `min_gap` are left
    out, and the result is the median over data sources. The equal-weight
    Sharpe of the denominator does not depend on the budget."""
    den = np.asarray(S_reference, float) - np.asarray(S_equal, float); ok = np.isfinite(den) & (den > min_gap)
    ratio = np.where(ok, (np.asarray(S_method, float) - np.asarray(S_equal, float)) / np.where(ok, den, 1.0), np.nan)
    return nanmedian(to_units(ratio, ui, nu))


def difference_agreement(DS, DA):
    """Agreement of Sharpe differences and accuracy differences (Section 4.2).
    DS, DA: arrays of the same shape with one cell per data source, budget, and
    pair of methods. Returns (Spearman correlation, share of cells with the
    same sign, number of cells); cells where both differences are zero or a
    value is missing are left out."""
    x, y = np.asarray(DS, float).ravel(), np.asarray(DA, float).ravel()
    ok = np.isfinite(x) & np.isfinite(y) & ((x != 0) | (y != 0)); x, y = x[ok], y[ok]
    return float(spearmanr(x, y)[0]), float((np.sign(x) == np.sign(y)).mean()), int(ok.sum())


def difference_agreement_all_pairs(S, A, columns, n_boot=AGREEMENT_BOOT, seed=AGREEMENT_SEED):
    """difference_agreement over all pairs of the methods in `columns`, all
    budgets, and all data sources. S, A: (sources, budgets, methods) Sharpe
    ratio and accuracy. The intervals resample data sources. Returns a dict."""
    pr = [(a, b) for i, a in enumerate(columns) for b in columns[i + 1:]]
    DS = np.stack([S[:, :, a] - S[:, :, b] for a, b in pr], 2); DA = np.stack([A[:, :, a] - A[:, :, b] for a, b in pr], 2)
    nu = S.shape[0]; rng = np.random.default_rng(seed)
    bs = np.array([difference_agreement(DS[ix], DA[ix])[:2] for ix in (rng.integers(0, nu, nu) for _ in range(n_boot))])
    r, s, n = difference_agreement(DS, DA)
    return dict(n_pairs=len(pr), n_cells=n, spearman=r, same_sign=s,
                spearman_ci=[float(np.percentile(bs[:, 0], q)) for q in (2.5, 97.5)], same_sign_ci=[float(np.percentile(bs[:, 1], q)) for q in (2.5, 97.5)])


# ---------------- label savings (Section 4.4, Appendix C.3) ----------------
def first_nonnegative(ks, d):
    """Smallest budget at which the curve d (one value per budget of the
    increasing list ks) is nonnegative, by linear interpolation between
    neighboring budgets. ks[0] if it is nonnegative from the start; nan if it
    never is."""
    ks = np.asarray(ks, float); d = np.asarray(d, float)
    if d[0] >= 0:
        return float(ks[0])
    for a in range(1, len(ks)):
        if d[a] >= 0:
            return float(ks[a - 1] + (0.0 - d[a - 1]) / (d[a] - d[a - 1]) * (ks[a] - ks[a - 1]))
    return float("nan")


def labels_needed(S_method, S_reference, budgets, k_ref, max_budget=SAVING_MAX_BUDGET, rows=None):
    """Labels a method needs to match a reference method that has k_ref labels.
    S_method, S_reference: (sources, budgets) Sharpe ratios; budgets: the
    budget of each column (the full pool is coded as a negative number and is
    not used). For each budget k' <= max_budget, the paired difference "method
    with k' labels minus reference with k_ref labels" is taken per data source
    and its median over data sources is formed; the result is the smallest k'
    at which this median is nonnegative (linear interpolation). `rows` selects
    data sources (a bootstrap draw)."""
    budgets = list(budgets); jj = [j for j, k in enumerate(budgets) if 0 <= k <= max_budget]; ks = [budgets[j] for j in jj]
    a = S_method if rows is None else S_method[rows]; b = S_reference if rows is None else S_reference[rows]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = np.nanmedian(a[:, jj] - b[:, [budgets.index(k_ref)]], 0)
    return first_nonnegative(ks, d)


def label_saving(S_method, S_reference, budgets, groups, k_refs=SAVING_BUDGETS, n_boot=N_BOOT, seed=SAVING_SEED):
    """Label savings of a method against a reference method at each reference
    budget of k_refs: labels needed, saving in percent (1 - needed / k_ref),
    and their family-clustered bootstrap 95% intervals. A draw in which the
    method never matches the reference counts as an infinite number of labels,
    so the upper end of an interval can be None. Returns {k_ref: dict}."""
    out = {}; draws = cluster_draws(groups, n_boot, seed); fin = lambda v: float(v) if np.isfinite(v) else None
    for k_ref in k_refs:
        kn = labels_needed(S_method, S_reference, budgets, k_ref)
        b = np.array([labels_needed(S_method, S_reference, budgets, k_ref, rows=ix) for ix in draws]); b = np.where(np.isfinite(b), b, np.inf)
        q = [float(np.percentile(b, p)) for p in (2.5, 97.5)]
        out[k_ref] = dict(k_needed=fin(kn), saving_pct=None if not np.isfinite(kn) else 100 * (1 - kn / k_ref), k_needed_ci=[fin(v) for v in q],
                          saving_pct_ci=[None if not np.isfinite(v) else 100 * (1 - v / k_ref) for v in q[::-1]],
                          share_draws_saving=float((b < k_ref).mean()), share_draws_never=float(np.isinf(b).mean()))
    return out
