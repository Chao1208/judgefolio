"""Downstream evaluation (Section 4.6 and Appendix F): ranking held-out models
with aggregated labels.

One judge at a time is held out as the model under evaluation, and the other
judges are aggregated. The held-out judge takes no part in the aggregation:
the training statistics behind the prior are recomputed without it
(`leave_one_judge_statistics`, `prior_without_judge`). The accuracy of the
held-out judge is estimated from the aggregated labels
(`estimated_accuracy`), and the estimates of all judges are compared with
their true accuracies by the Kendall rank correlation (`kendall_tau`) and the
pairwise misranking rate (`misranking_rate`).

The functions do arithmetic only: they read no file and print nothing.
"""
import numpy as np
from scipy.stats import kendalltau

from . import portfolio as PF
from . import priors as JP
from .baselines import onehot_votes

MISRANKING_THRESHOLD = 0.01      # pairs whose true accuracies differ by less than 1 pp are left out (Appendix F.1)


# ---------------- training priors without one judge ----------------
def leave_one_judge_statistics(task):
    """What a training task contributes to the priors when one judge is left
    out, for every judge (uses the gold labels of the task). Returns a dict
      name, family, source_unit
      e    (p, p - 1) row j: residual skill of Eq. (4) of the other judges,
           with the agreement rate computed among them
      mu   (p,) mean excess return of each judge
      C    (p, p) correlation matrix of the excess returns
    The level, dispersion, and correlation matrix without judge j follow from
    mu and C by dropping its entry (prior_without_judge)."""
    p = task.n_judges; acc = JP.judge_accuracy(task.V, task.y)
    E = np.array([JP.residual_skill(np.delete(acc, j), JP.agreement_rate(np.delete(task.V, j, 1)))[0] for j in range(p)])
    return dict(name=task.name, family=task.family, source_unit=task.source_unit, e=E,
                mu=PF.masked_mean(task.R, task.M)[0], C=PF.correlation_matrix(task.R, task.M))


def prior_without_judge(family, pool, j, b, kappa0):
    """Training prior of a task of the given family for the panel without
    judge j. `pool` is the list of leave_one_judge_statistics of the training
    tasks behind the prior (priors.training_pool); b and kappa0 are the
    calibrated constants, which are not re-estimated (Appendix F.1). The
    level and the dispersion of a training task are the mean and the standard
    deviation of the mean excess returns of the other 29 judges; they are
    taken from the table (tasks, judges) of the tasks behind m0 and sigma0
    (those of the family, or the whole pool when there is none)."""
    keep = np.delete(np.arange(len(pool[0]["mu"])), j)
    same = [i for i, s in enumerate(pool) if s["family"] == family] or list(range(len(pool)))
    mu = np.array([pool[i]["mu"] for i in same])[:, keep]
    level = dict(zip(same, mu.mean(1))); dispersion = dict(zip(same, mu.std(1)))
    stats = [dict(name=s["name"], family=s["family"], source_unit=s["source_unit"], e=s["e"][j], level=float(level.get(i, np.nan)),
                  dispersion=float(dispersion.get(i, np.nan)), C=s["C"][np.ix_(keep, keep)]) for i, s in enumerate(pool)]
    return JP.make_prior(family, stats, b, kappa0)


# ---------------- accuracy estimated from aggregated labels ----------------
def aggregated_label_distribution(W, V, Kc):
    """Aggregated label of each item for each weight vector, as a distribution
    over the Kc labels: the label with the most weight; tied labels share the
    probability; an item on which no judge with positive weight has a valid
    vote is spread evenly over all labels. W: (m, q) weights, V: (n, q) votes.
    Returns (m, n, Kc)."""
    O, _ = onehot_votes(np.asarray(V), int(Kc))
    S = np.einsum("ijc,wj->wic", O, np.atleast_2d(np.asarray(W, float)))
    top = S.max(-1, keepdims=True); tie = np.isclose(S, top, rtol=0, atol=1e-12) & (top > 0)
    tie = tie | ~tie.any(-1, keepdims=True)
    return tie / tie.sum(-1, keepdims=True)


def estimated_accuracy(W, V, v, Kc):
    """Accuracy of a model under evaluation estimated from aggregated labels:
    the mean, over the items on which the model has a valid vote, of the
    probability that the aggregated label equals its vote. W: (m, q) weights
    of the aggregating judges, V: (n, q) their votes, v: (n,) votes of the
    model. Returns (m,); nan if the model has no valid vote."""
    v = np.asarray(v); h = v >= 0; W = np.atleast_2d(np.asarray(W, float))
    if not h.any():
        return np.full(len(W), np.nan)
    P = aggregated_label_distribution(W, np.asarray(V)[h], Kc)
    return np.take_along_axis(P, v[h][None, :, None], 2)[..., 0].mean(1)


# ---------------- ranking quality ----------------
def kendall_tau(estimated, true):
    """Kendall rank correlation (tau-b) between estimated and true accuracies
    across models; nan with fewer than three models or when either side is
    constant."""
    e = np.asarray(estimated, float); t = np.asarray(true, float); m = np.isfinite(e) & np.isfinite(t)
    if m.sum() < 3 or np.ptp(e[m]) == 0 or np.ptp(t[m]) == 0:
        return np.nan
    return float(kendalltau(e[m], t[m])[0])


def misranking_rate(estimated, true, threshold=MISRANKING_THRESHOLD):
    """Pairwise misranking rate (Appendix F.1): among the pairs of models
    whose true accuracies differ by at least `threshold`, the fraction whose
    estimated accuracies are in the wrong order; a tie in the estimates counts
    0.5. nan if there is no such pair."""
    e = np.asarray(estimated, float); t = np.asarray(true, float); m = np.isfinite(e) & np.isfinite(t)
    e, t = e[m], t[m]; i, j = np.triu_indices(len(t), 1)
    dt, de = t[i] - t[j], e[i] - e[j]; sel = np.abs(dt) >= threshold - 1e-12
    if not sel.any():
        return np.nan
    s = np.sign(dt[sel]) * np.sign(de[sel])
    return float(np.mean(np.where(s < 0, 1.0, np.where(s == 0, 0.5, 0.0))))


def ranking_statistics(EST, TRUE):
    """Kendall tau and misranking rate of every split, budget, and method.
    EST: (models, splits, budgets, methods) estimated accuracies, TRUE:
    (splits, models) true accuracies. Returns (tau, misranking), each
    (splits, budgets, methods); nan where an estimate is missing."""
    p, ns, nk, nm = EST.shape; tau, mis = (np.full((ns, nk, nm), np.nan) for _ in range(2))
    for i in range(ns):
        for k in range(nk):
            for m in range(nm):
                e = EST[:, i, k, m]
                if np.isfinite(e).all():
                    tau[i, k, m] = kendall_tau(e, TRUE[i]); mis[i, k, m] = misranking_rate(e, TRUE[i])
    return tau, mis


def relative_reduction(baseline, method):
    """Relative reduction, in percent, of the misranking rate of a baseline
    by a method, per data source: (baseline - method) / baseline; nan where
    the baseline is zero (Appendix F.1, "Two conventions"). The paper reports
    the median over data sources."""
    b = np.asarray(baseline, float); a = np.asarray(method, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * np.where(b > 1e-12, (b - a) / b, np.nan)
