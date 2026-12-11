"""Training priors (Section 3.4 and Appendix B.3): the skill prior (prior
direction, level, dispersion) and the correlation prior.

`task_statistics`, `training_pool`, and `make_prior` compute the prior of a
task from training tasks; they do arithmetic only. `training_priors` reads the
data and computes the prior of every task from all training tasks, as in the
paper. It needs the gold labels of every task and raises data.GoldIncomplete
while some are missing. `load_protocol` reads `protocol.json` (the seeds of
the paper and the training tasks left out of the prior of a task).
"""
import json
import os

import numpy as np

from . import portfolio as PF


# ---------------- statistics of one training task ----------------
def judge_accuracy(V, y):
    """Accuracy of each judge over its valid votes (nan without valid votes).
    V: (n, p) votes, y: (n,) class labels; an item of unknown class (y = -1)
    counts as wrong for every judge."""
    has = V >= 0
    n = has.sum(0)
    c = ((V == y[:, None]) & has).sum(0)
    return np.where(n > 0, c / np.maximum(n, 1), np.nan)


def agreement_rate(V):
    """Agreement rate of each judge (Section 3.4): among the items where the
    other judges have a unique majority vote, the fraction on which the judge
    votes with that majority. No gold labels are used. A judge with no such
    item gets the mean over the other judges."""
    L = int(V.max()) + 1
    cnt = np.stack([(V == c).sum(1) for c in range(L)], 1)
    out = np.full(V.shape[1], np.nan)
    for j in range(V.shape[1]):
        h = V[:, j] >= 0
        c = cnt[h].copy(); c[np.arange(h.sum()), V[h, j]] -= 1
        top = np.sort(c, 1); ok = top[:, -1] > top[:, -2]
        out[j] = np.mean(np.argmax(c[ok], 1) == V[h, j][ok]) if ok.any() else np.nan
    return np.where(np.isfinite(out), out, np.nanmean(out))


def residual_skill(acc, agr):
    """Residual skill of Eq. (4): e = zs(acc) - beta zs(agr), with beta the
    least-squares slope across judges (the correlation of acc and agr).
    Returns (e, beta)."""
    zt, zu = PF.zs(acc), PF.zs(agr)
    b = float(np.dot(zt, zu) / max(np.dot(zu, zu), 1e-9))
    return zt - b * zu, b


def task_statistics(task):
    """What a training task contributes to the priors (uses its gold labels):
      e           residual skill e_t, Eq. (4)
      level       mean over judges of the mean excess return mu_t
      dispersion  standard deviation over judges of mu_t
      C           correlation matrix C_t of judge excess returns
    plus the name, family, and source unit of the task."""
    e, _ = residual_skill(judge_accuracy(task.V, task.y), agreement_rate(task.V))
    mu, _ = PF.masked_mean(task.R, task.M)
    return dict(name=task.name, family=task.family, source_unit=task.source_unit, e=e,
                level=float(np.mean(mu)), dispersion=float(np.std(mu)), C=PF.correlation_matrix(task.R, task.M))


# ---------------- prior direction (Eqs. (5) and (B.3)) ----------------
def _family_means(E, fams):
    E = np.asarray(E, float); fams = np.asarray(fams)
    return {f: (E[fams == f].mean(0), int((fams == f).sum())) for f in sorted(set(fams.tolist()))}


def within_family_variance(E, fams):
    """sigma_w^2 of Eq. (B.3); nan if there are no degrees of freedom."""
    E = np.asarray(E, float); fams = np.asarray(fams); N, p = E.shape
    fm = _family_means(E, fams); dfree = N - len(fm)
    if dfree <= 0:
        return float("nan")
    ss = sum(((E[fams == f] - m) ** 2).sum() for f, (m, _) in fm.items())
    return float(ss / (p * dfree))


def between_family_variance(E, fams, s2w):
    """sigma_b^2 of Eq. (B.3); nan with fewer than two families."""
    fm = _family_means(E, fams)
    if len(fm) < 2:
        return float("nan")
    M = np.array([m for m, _ in fm.values()]); n = np.array([k for _, k in fm.values()]); p = M.shape[1]
    v = ((M - M.mean(0)) ** 2).sum() / (p * (len(M) - 1))
    return float(max(v - s2w * np.mean(1.0 / n), 1e-6))


def shrinkage_eta(E, fams, lo=1e-2, hi=1e3):
    """eta = clip(sigma_w^2 / sigma_b^2, 0.01, 1000) of Eq. (B.3). E: (T, p)
    residual skills of the training tasks, fams: (T,) their families."""
    s2w = within_family_variance(E, fams)
    x = s2w / between_family_variance(E, fams, s2w)
    return float(np.clip(x, lo, hi)) if np.isfinite(x) else hi


def prior_direction(E, fams, family):
    """Prior direction g-hat of Eq. (5):
    zs((n_f zs(e_fam) + eta zs(e_all)) / (n_f + eta)); zs(e_all) when no
    training task is in the family. Returns (g, eta, n_f)."""
    E = np.asarray(E, float); same = np.asarray(fams) == family; nf = int(same.sum()); T = len(E)
    eta = shrinkage_eta(E, fams)
    if nf == 0:
        w = np.full(T, 1.0 / T)
    else:
        sf = float((same @ E / nf).std()); sa = float(E.mean(0).std())
        a = nf / ((nf + eta) * max(sf, 1e-12)); b = eta / ((nf + eta) * max(sa, 1e-12))
        w = a * same / nf + b * np.full(T, 1.0 / T)
    return PF.zs(np.asarray(w, float) @ np.asarray(E, float)), eta, nf


# ---------------- the prior of one task ----------------
def training_pool(stats, name, source_unit, excluded=()):
    """T_0: the training tasks left after excluding the task itself, the tasks
    of the same source unit, and the tasks named in `excluded` (Appendix B.3,
    exclusion of same-source tasks). `stats` is a list of task_statistics."""
    excluded = set(excluded)
    return [s for s in stats if s["name"] != name and s["source_unit"] != source_unit and s["name"] not in excluded]


def make_prior(family, pool, b, kappa0):
    """Training prior of a task of the given family from the pool T_0 (a list
    of task_statistics): prior direction g (Eq. (5)); level m0, dispersion
    sigma0, and average correlation rho (Eq. (6)) over the same-family tasks
    of the pool, or over the whole pool when there is none (Appendix B.3).
    b and kappa0 are the calibrated constants. Returns the dict that the
    functions of `methods` take as `prior`."""
    E = np.array([s["e"] for s in pool], float); fams = np.array([s["family"] for s in pool])
    g, eta, nf = prior_direction(E, fams, family)
    kf = [i for i, s in enumerate(pool) if s["family"] == family] or list(range(len(pool)))
    CF = np.array([pool[i]["C"] for i in kf]).mean(0)
    return dict(g=g, m0=float(np.median(np.array([pool[i]["level"] for i in kf]))),
                sigma0=float(np.median(np.array([pool[i]["dispersion"] for i in kf]))),
                rho=PF.mean_offdiag(CF), b=float(b), kappa0=float(kappa0), eta=float(eta), n_family=int(nf), n_training_tasks=len(pool))


# ---------------- the priors file ----------------
def default_protocol_file():
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "protocol.json"))


def load_protocol(path=None):
    """Read `protocol.json`. Returns a dict with
      seeds       task name -> dict(split, tie): the seeds of the random
                  splits and of the tie-breaking keys used in the paper
      excluded    task name -> training tasks left out of its prior in
                  addition to those of its own source unit (tasks without
                  such tasks have no entry)
    """
    with open(path or default_protocol_file(), encoding="utf-8") as f:
        d = json.load(f)
    return dict(seeds=d["seeds"], excluded={n: list(v) for n, v in d["excluded"].items()})


def training_priors(gold="majority", data_dir=None, gold_dir=None, verbose=False):
    """The training prior of every task under one gold standard, computed from
    all training tasks as in the paper. Raises data.GoldIncomplete unless the
    gold labels of every task are available (released, or found in gold_dir).

    Returns a dict with
      constants   dict(b, kappa0, nu) of the gold standard
      priors      task name -> prior dict (make_prior)
      excluded, seeds   as in load_protocol
      n_training_tasks  number of training tasks behind the priors
      n_family_sources  task name -> number of data sources among the
                  same-family training tasks that enter its prior
    """
    from . import constants as CONST, data as JD
    data_dir = data_dir or JD.default_data_dir()
    rows = JD.read_tasks(data_dir); JD.require_complete(data_dir, gold_dir, rows)
    labels = JD.read_labels(data_dir); overrides = JD.read_overrides(data_dir)
    proto = load_protocol(); excluded = proto["excluded"]; cons = CONST.calibrated(gold)
    train = [r for r in rows if r["split"] == "train"]
    if verbose:
        print("computing the training priors from %d training tasks" % len(train), flush=True)
    stats = [task_statistics(JD.load_task(r["task"], gold, data_dir, gold_dir, rows, labels, overrides)) for r in train]
    priors, nfs = {}, {}
    for r in rows:
        ex = set(excluded.get(r["task"], ()))
        priors[r["task"]] = make_prior(r["family"], training_pool(stats, r["task"], r["source_unit"], ex), cons["b"], cons["kappa0"])
        pool = [t for t in train if t["task"] != r["task"] and t["source_unit"] != r["source_unit"] and t["task"] not in ex]
        nfs[r["task"]] = len({t["source_unit"] for t in pool if t["family"] == r["family"]})
    return dict(constants=cons, priors=priors, excluded=excluded, seeds=proto["seeds"], n_training_tasks=len(train), n_family_sources=nfs)
