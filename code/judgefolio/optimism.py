"""Optimism from selecting the method on the training set (Appendix E.4).

A candidate is selected among several settings of the method by a criterion
computed from Sharpe paired differences on the training data sources. The
apparent value is the criterion of the candidate selected on all data
sources. For the leave-one-family-out estimate, each family is left out in
turn, a candidate is selected on the data sources of the other families, each
task takes the candidate selected when its family was left out, and the
criterion is computed on the table assembled in this way. The optimism is the
apparent value minus this estimate.

Arrays: T is (tasks, budgets, candidates), the Sharpe ratio of each candidate
(mean over the splits); R maps the name of a reference method to its (tasks,
budgets) Sharpe ratios. The budgets are the 10 budgets of the coarse grid
(0, 1, 2, 5, 10, 25, 50, 100, 200, full pool).

The functions do arithmetic only: they read no file and print nothing.
"""
import warnings

import numpy as np

from . import summary as SM

FULL = -1
BUDGETS = (0, 1, 2, 5, 10, 25, 50, 100, 200, FULL)
LOW = (1, 2, 5, 10, 25, 50)             # the budgets up to 50 labeled items
HIGH = (100, 200, FULL)                 # the budgets from 100 labeled items
EQUAL, ONECOIN, NO_PRIOR = "Equal weights", "One-coin", "JudgeFolio (no prior)"
REFERENCES = (EQUAL, ONECOIN, NO_PRIOR)
MARGIN = 0.001                          # allowance of criterion 2 against JudgeFolio (no prior)
CRITERIA = (1, 2, 3)


def _at(budgets):
    return [BUDGETS.index(k) for k in budgets]


def criterion(M, number):
    """Value of a criterion for every candidate. M maps a reference method to
    the (budgets, ...) medians over data sources of the Sharpe paired
    difference candidate minus reference.
      1  average over the nine budgets with k >= 1 of the difference against
         equal weights
      2  the smaller of: the minimum over the six budgets from 1 to 50 of the
         difference against one-coin; the minimum over k = 100, 200, and the
         full pool of the difference against JudgeFolio (no prior), plus 0.001
      3  average over the six budgets from 1 to 50 of the difference against
         one-coin
    """
    if number == 1:
        return M[EQUAL][_at(LOW + HIGH)].mean(0)
    if number == 2:
        return np.minimum(M[ONECOIN][_at(LOW)].min(0), M[NO_PRIOR][_at(HIGH)].min(0) + MARGIN)
    if number == 3:
        return M[ONECOIN][_at(LOW)].mean(0)
    raise ValueError("criterion %r" % (number,))


def source_differences(T, R, ui, nu):
    """Paired differences candidate minus reference by data source: dict
    reference -> (sources, budgets, candidates). ui: index of the data source
    of each task; nu: number of data sources."""
    U = SM.to_units(T, ui, nu)
    return {r: U - SM.to_units(R[r], ui, nu)[:, :, None] for r in R}


def median_table(D, sources=None):
    """Medians over data sources (`sources`: indices, default all) of the
    paired differences of source_differences: reference -> (budgets, candidates)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {r: np.nanmedian(d if sources is None else d[sources], 0) for r, d in D.items()}


def select(M, number):
    """Index and criterion value of the selected candidate: the largest
    criterion; the first candidate among equal values."""
    v = criterion(M, number); j = int(np.nanargmax(v))
    return j, float(v[j])


def source_families(groups):
    """Families of each data source from its family label (summary.source_units)."""
    return [g.split("+") for g in np.asarray(groups).tolist()]


def fold_selection(D, groups, number):
    """Leave-one-family-out selection: for each family, the candidate selected
    on the data sources that have no task of the family. Returns
    {family: (index, criterion value on these data sources)}."""
    uf = source_families(groups); fams = sorted({f for fs in uf for f in fs})
    return {f: select(median_table(D, np.array([i for i, fs in enumerate(uf) if f not in fs])), number) for f in fams}


def assembled(T, task_families, picks):
    """(tasks, budgets, 1) table in which each task takes the candidate
    selected when its family was left out. picks: {family: index}."""
    j = np.array([picks[f] for f in task_families])
    return np.take_along_axis(T, j[:, None, None], 2)


def bootstrap_criterion(D, groups, number, n_boot=SM.N_BOOT, seed=SM.BOOT_SEED):
    """Criterion of a single column under the family-clustered bootstrap of
    the data sources. D: reference -> (sources, budgets). Returns (n_boot,)."""
    out = np.empty(n_boot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b, ix in enumerate(SM.cluster_draws(groups, n_boot, seed)):
            out[b] = criterion({r: np.nanmedian(d[ix], 0) for r, d in D.items()}, number)
    return out


def selection_optimism(T, R, ui, groups, task_families, number, candidates=None, main=0, n_boot=SM.N_BOOT, seed=SM.BOOT_SEED):
    """Optimism of selecting among the candidates by one criterion.

    T: (tasks, budgets, candidates); R: reference -> (tasks, budgets); ui,
    groups: data source of each task and family label of each data source
    (summary.source_units); task_families: family of each task; candidates:
    indices of the candidates that take part (default all); main: index of the
    method itself, which is listed first among the candidates.
    Returns a dict with
      selected            index of the candidate selected on all data sources
      apparent            its criterion value
      estimate, interval  leave-one-family-out estimate and the 95% interval
                          of its family-clustered bootstrap
      optimism            apparent - estimate
      main_value          criterion value of the method itself
      folds               {family: index selected when the family is left out}
      folds_main          number of folds in which the method itself is selected
    """
    cols = list(range(T.shape[2])) if candidates is None else list(candidates); cols = [main] + [c for c in cols if c != main]
    nu = len(groups); D = source_differences(T[:, :, cols], R, ui, nu)
    j, v = select(median_table(D), number); folds = fold_selection(D, groups, number)
    DH = {r: d[:, :, 0] for r, d in source_differences(assembled(T[:, :, cols], task_families, {f: p[0] for f, p in folds.items()}), R, ui, nu).items()}
    est = float(criterion(median_table(DH), number)); bs = bootstrap_criterion(DH, groups, number, n_boot, seed)
    return dict(selected=cols[j], apparent=v, estimate=est, interval=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], optimism=v - est,
                main_value=float(criterion(median_table(D), number)[0]), folds={f: cols[p[0]] for f, p in folds.items()},
                folds_main=sum(p[0] == 0 for p in folds.values()))
