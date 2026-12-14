"""Functions of the supplementary analyses of the appendix: the bias from
entropy-based selection (Appendix C.6), the description of the judge weights
(Appendix C.8), Dawid-Skene with item posteriors (Appendix G.4), the
calibration of the tilt strength and the numerical check of JudgeFolio-1
(Appendices B.1 and B.2), and the correlation prior (Appendix D.3).

Every function is pure: it does arithmetic on arrays and neither reads files
nor prints. Notation as in `methods` and `portfolio`: X, M are the (k, p)
excess returns and validity mask of the k labeled items, `prior` is the
training prior of the task, kbar the effective number of candidate labels.
"""
import numpy as np
from scipy.stats import spearmanr

from . import baselines as BL
from . import constants as CONST
from . import methods as MT
from . import portfolio as PF


# ---------------- correlations of judge returns ----------------
def sample_correlation(X, M):
    """Correlation matrix of the judge returns on a set of items, with missing
    votes filled by the mean of the judge. A judge whose returns are constant
    gets correlation 0 with every other judge (and 1 on the diagonal)."""
    Xc, _ = PF.fill_center(X, M); n, p = Xc.shape; sd = np.sqrt((Xc ** 2).mean(0)); ok = sd > 1e-9
    C = np.eye(p); Z = Xc[:, ok] / sd[ok]; C[np.ix_(ok, ok)] = Z.T @ Z / n; np.fill_diagonal(C, 1.0)
    return C


def covariance_mean_correlation(Sig):
    """Average off-diagonal correlation of a covariance matrix (nan if a
    variance is 0)."""
    s = np.sqrt(np.diag(Sig))
    return PF.mean_offdiag(Sig / np.outer(s, s)) if (s > 1e-12).all() else float("nan")


def mean_correlation_with_others(C):
    """For each judge, the average correlation with the other judges."""
    C = np.array(C, float); np.fill_diagonal(C, np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmean(C, 1)


def pearson(a, b):
    """Pearson correlation of two vectors (nan if one of them is constant)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else float("nan")


def offdiag(C):
    """Off-diagonal entries of a symmetric matrix (upper triangle)."""
    C = np.asarray(C, float); return C[np.triu_indices(len(C), 1)]


def constant_correlation_matrix(p, rho):
    """(1 - rho) I + rho 11' of order p."""
    return (1 - rho) * np.eye(p) + rho * np.ones((p, p))


# ---------------- bias from entropy-based selection (Appendix C.6) ----------------
BIAS_QUANTITIES = ["level_labeled", "level_posterior", "level_eval", "level_prior", "sd_posterior", "sd_eval", "ic_labeled",
                   "rho_labeled", "rho_combined", "rho_eval"]


def level_shifted_weights(X, M, mu, CE, kbar, nu, level):
    """JudgeFolio with the panel average of the posterior mean replaced by
    `level`: mu' = mu - mean(mu) + level, the Bernoulli variances and the
    combined covariance of Eq. (9) recomputed from mu', and the long-only
    tangency portfolio of (mu', covariance)."""
    mu2 = np.asarray(mu, float) - float(np.mean(mu)) + float(level)
    a = np.clip(mu2 + 1.0 / kbar, CONST.ACC_CLIP, 1 - CONST.ACC_CLIP); sd = np.sqrt(a * (1 - a))
    return PF.tangency_long_only(mu2, MT.combined_covariance(X, M, CE, sd, nu))[0]


def selection_bias_cell(X, M, prior, kbar, nu, mu_eval, rho_eval, prior_level=True):
    """One set of labeled items in the analysis of Appendix C.6.

    mu_eval: mean excess return of each judge on the held-out evaluation set;
    rho_eval: average correlation of the judge returns there (both need the
    gold labels of the evaluation set and are descriptive only).
    Returns (W, q, mu, sd):
      W   weights of JudgeFolio; of JudgeFolio with the level set to its
          evaluation-set value; and, if prior_level, of JudgeFolio with the
          level kept at the prior value m0
      q   the quantities BIAS_QUANTITIES: panel average on the labeled items
          (k >= 1), of the posterior mean, and on the evaluation set, and the
          prior level m0; cross-sectional standard deviation of the posterior
          mean and of mu_eval; correlation across judges of the labeled-item
          means with mu_eval (k >= 1); average correlation of the judge
          returns on the labeled items (k >= 2), in the combined covariance,
          and on the evaluation set
      mu, sd   posterior mean and Bernoulli standard deviations (Section 3.5)
    """
    k = len(X); P = MT.posterior_mean(X, M, prior, kbar); mu = P["mu"]; CE = MT.prior_covariance_matrix(prior)
    Sig = MT.combined_covariance(X, M, CE, P["sd"], nu)
    mh = PF.masked_mean(X, M)[0] if k >= 1 else None; lt = float(np.mean(mu_eval))
    W = [PF.tangency_long_only(mu, Sig)[0], level_shifted_weights(X, M, mu, CE, kbar, nu, lt)]
    if prior_level:
        W.append(level_shifted_weights(X, M, mu, CE, kbar, nu, prior["m0"]))
    q = [float(mh.mean()) if k >= 1 else np.nan, float(mu.mean()), lt, float(prior["m0"]), float(mu.std()), float(np.std(mu_eval)),
         pearson(mh, mu_eval) if k >= 1 else np.nan, PF.mean_offdiag(sample_correlation(X, M)) if k >= 2 else np.nan,
         covariance_mean_correlation(Sig), rho_eval]
    return np.vstack(W), np.array(q, float), mu, P["sd"]


def crossed_weights(mu, sd, X_cov, M_cov, prior, nu):
    """JudgeFolio with the posterior mean (mu, sd) from one set of labeled
    items and the Ledoit-Wolf covariance from another set (X_cov, M_cov) of
    the same size (the decomposition of Appendix C.6)."""
    return PF.tangency_long_only(mu, MT.combined_covariance(X_cov, M_cov, MT.prior_covariance_matrix(prior), sd, nu))[0]


# ---------------- who receives the weight (Appendix C.8) ----------------
def weight_statistics(w, skill, corr):
    """Description of a weight vector over the p judges (Appendix C.8):
      top5          sum of the five largest weights
      max_share     largest weight in units of the equal-weight share 1/p
      n_below_half  number of judges with less than half of that share
      per_sd_skill, per_sd_corr   coefficients of the least-squares regression
                    of w p on the standardized skill and the standardized
                    average correlation with the other judges (equal-weight
                    shares per standard deviation; nan if one is constant)."""
    w, mu, rho = (np.asarray(x, float) for x in (w, skill, corr)); p = len(w); z = lambda x: (x - x.mean()) / x.std()
    out = dict(top5=float(np.sort(w)[-5:].sum()), max_share=float(w.max() * p), n_below_half=int((w < 0.5 / p).sum()),
               per_sd_skill=float("nan"), per_sd_corr=float("nan"))
    if mu.std() > 1e-12 and rho.std() > 1e-12:
        b = np.linalg.lstsq(np.c_[np.ones(p), z(mu), z(rho)], w * p, rcond=None)[0]; out.update(per_sd_skill=float(b[1]), per_sd_corr=float(b[2]))
    return out


# ---------------- Dawid-Skene with item posteriors (Appendix G.4) ----------------
def dawid_skene_posterior(V, Kc, labeled, y):
    """Item posteriors of the Dawid-Skene fit behind the baseline of Section
    4.1 (baselines.dawid_skene_weights): EM on the votes of all items with
    the labeled items treated as known labels. Returns (q, theta, pi) with q
    the (n, Kc) posterior of the class of each item."""
    V = np.asarray(V); rv = np.asarray(labeled, int); y = np.asarray(y)
    lab = rv[y[rv] >= 0] if len(rv) else rv; un = rv[y[rv] < 0] if len(rv) else rv
    q, th, pi, _ = BL.dawid_skene_em(V, Kc, lab, y[lab], un, MT.feasible_classes(V[un], Kc) if len(un) else None)
    return q, th, pi


def posterior_accuracy(q, y):
    """Accuracy of labeling each item with the class of largest posterior
    probability; tied classes share the credit. Only items of known class
    (y >= 0) count; nan if there is none."""
    q = np.asarray(q, float); y = np.asarray(y); keep = y >= 0
    if not keep.any():
        return float("nan")
    qk = q[keep]; tie = np.isclose(qk, qk.max(1, keepdims=True), rtol=0, atol=1e-12)
    return float((tie[np.arange(len(qk)), y[keep]] / tie.sum(1)).mean())


# ---------------- calibration of the tilt strength (Appendix B.2) ----------------
def strength_linear(psi, lo, hi, start, width=0.5):
    """lambda = lo + (hi - lo) clip((psi - start) / width, 0, 1): the form of
    the rule of Section 3.6 with intercept lo, cap hi, and starting point
    `start` in the reliability psi."""
    return float(lo + (hi - lo) * np.clip((float(psi) - start) / width, 0.0, 1.0))


def strength_snr(psi, c, cap=0.9):
    """lambda = c psi+ / (1 - psi+) with psi+ = clip(psi, 0, cap): the strength
    set by the signal-to-noise ratio of the labeled-item score."""
    r = float(np.clip(float(psi), 0.0, cap))
    return float(c * r / (1.0 - r))


# The 16 candidates of Appendix B.2, in the order that breaks ties, and the
# three larger caps examined afterwards.
STRENGTH_CANDIDATES = [("linear", lo, hi, start) for hi in (2.0, 3.0, 4.0) for lo in (0.5, 1.0) for start in (0.0, 0.2)] + [("snr", c) for c in (1.0, 2.0, 3.0, 4.0)]
STRENGTH_SELECTED = ("linear", 1.0, 4.0, 0.0)
STRENGTH_LARGER_CAPS = [("linear", 1.0, hi, 0.0) for hi in (5.0, 6.0, 8.0)]


def strength_name(rule):
    return "%s(%s)" % (rule[0], ",".join("%g" % v for v in rule[1:]))


def strength_of(rule, psi):
    """Tilt strength of a rule ('linear', lo, hi, start) or ('snr', c) at reliability psi."""
    return strength_linear(psi, *rule[1:]) if rule[0] == "linear" else strength_snr(psi, rule[1])


def judgefolio1_direction(k, prior, zS):
    """Direction of JudgeFolio-1, Eq. (11): zs(z_S + gamma(k) g-hat); zs(g-hat) at k = 0."""
    gz = PF.zs(np.asarray(prior["g"], float))
    return gz if k == 0 else PF.zs(np.asarray(zS, float) + MT.prior_weight(k, prior["b"], prior["kappa0"]) * gz)


def rule_weights(z, k, psi, rules, m=1.0):
    """Weights (len(rules), p) of JudgeFolio-1 with the tilt strength given by
    each rule: w proportional to max(1 + lambda z, 0), Eq. (13). At k = 0
    every rule has lambda = 1. When the level m is not positive the weights
    are equal (Appendix B.3)."""
    if m <= 0:
        return np.full((len(rules), len(z)), 1.0 / len(z))
    return np.array([PF.truncated_tilt(z, 1.0 if k == 0 else strength_of(r, psi)) for r in rules])


def family_means(G, families):
    """(tasks, C) -> (families, C): mean over the tasks of each family; tasks
    with a missing value are left out. Returns (sorted family names, array)."""
    G = np.asarray(G, float); fam = np.asarray(families); ok = np.isfinite(G).all(1); fs = sorted(set(fam[ok].tolist()))
    return fs, np.array([G[ok & (fam == f)].mean(0) for f in fs])


def calibration_criterion(G, families, leave=None):
    """Criterion of Appendix B.2 for each column of G (the Sharpe gain of a
    rule over equal weights on each task): the mean within a family, then the
    median over families. `leave` names a family that is left out."""
    fs, FM = family_means(G, families)
    return np.median(FM[[i for i, f in enumerate(fs) if f != leave]], 0)


def first_argmax(scores, tol=1e-12):
    """Index of the largest score; among scores within tol of it, the first."""
    sc = np.asarray(scores, float)
    return int(np.flatnonzero(sc >= sc.max() - tol)[0])


def criterion_difference_interval(G, families, a, b, n_boot=2000, seed=9104):
    """Family-clustered bootstrap 95% interval of the difference of the
    criterion between columns a and b of G (families drawn with replacement)."""
    fs, FM = family_means(G, families); rng = np.random.default_rng(seed)
    d = np.array([np.median(FM[row][:, a]) - np.median(FM[row][:, b]) for row in rng.integers(0, len(fs), (n_boot, len(fs)))])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


# ---------------- numerical check of JudgeFolio-1 (Appendix B.1) ----------------
CHECK_P = (5, 10, 30); CHECK_K = (0, 1, 2, 5, 25, 100, 400); CHECK_PER_CELL = 120; CHECK_SEED = 20261129


def random_instance(rng, p, k):
    """A random instance of the numerical check: returns of p judges on k
    items with two labels, a standardized prior direction and labeled-item
    score, the constants of the prior, and a tilt strength.
    Returns (X, M, prior, zS, lam)."""
    acc = np.clip(rng.normal(0.8, 0.06, p), 0.55, 0.97); X = (rng.random((k, p)) < acc).astype(float) - 0.5; M = np.ones((k, p), bool)
    b = rng.uniform(0.05, 0.6); k0 = rng.uniform(20, 150); rho = rng.uniform(0.05, 0.6)
    sigma0 = rng.uniform(0.02, 0.08); m0 = rng.uniform(0.2, 0.4)
    g = PF.zs(rng.standard_normal(p)); zS = PF.zs(rng.standard_normal(p)); lam = rng.uniform(1.0, 4.0)
    return X, M, dict(g=g, m0=m0, sigma0=sigma0, rho=rho, b=b, kappa0=k0), zS, lam


def closed_form_check(p_values=CHECK_P, k_values=CHECK_K, per_cell=CHECK_PER_CELL, seed=CHECK_SEED):
    """Numerical check of Appendix B.1: on random instances, JudgeFolio solved
    with the settings of JudgeFolio-1 (methods.judgefolio1_weights: Eqs. (7)
    to (10) under the three simplifications, the threshold of Proposition 2
    found numerically) against the closed forms of Eqs. (11) and (13)
    (methods.judgefolio1_weights_direct). Instances with a nonpositive level m
    are skipped. Returns a dict with the number of instances, the number with
    truncated judges, and the largest absolute differences of the
    standardized direction and of the weights."""
    rng = np.random.default_rng(seed); d_dir = d_w = 0.0; n = n_trunc = 0
    for p in p_values:
        for k in k_values:
            for _ in range(per_cell):
                X, M, prior, zS, lam = random_instance(rng, p, k)
                lam = 1.0 if k == 0 else lam
                w, parts = MT.judgefolio1_weights(X, M, prior, zS, lam)
                if parts["m"] <= 0:
                    continue
                w0 = MT.judgefolio1_weights_direct(k, prior, zS, lam); z0 = judgefolio1_direction(k, prior, zS)
                n += 1; n_trunc += int((w0 == 0).any())
                d_dir = max(d_dir, float(np.abs(parts["z"] - z0).max())); d_w = max(d_w, float(np.abs(w - w0).max()))
    return dict(n_instances=n, n_with_truncation=n_trunc, max_abs_diff_direction=d_dir, max_abs_diff_weights=d_w)


def limit_no_prior_weights(X, M):
    """JudgeFolio run with the settings that remove both priors (Appendix
    B.1): the prior precision 1 / v0 = 0 in Eq. (8), which leaves the sample
    mean, and nu = 0 in Eq. (9), which leaves the Ledoit-Wolf covariance (the
    identity when it is degenerate); the weights are the long-only tangency
    portfolio of Eq. (10), equal at k = 0. Uses the covariance step and the
    solver of JudgeFolio."""
    X = np.asarray(X, float); k, p = X.shape
    if k == 0:
        return np.ones(p) / p
    return PF.tangency_long_only(PF.masked_mean(X, M)[0], MT.combined_covariance(X, M, np.eye(p), np.ones(p), 0.0))[0]


# ---------------- the correlation prior (Appendix D.3) ----------------
def prior_correlation_matrices(family, pool):
    """Average correlation matrices behind the correlation prior of a task:
    (C_family, C_all), the mean of C_t over the same-family training tasks of
    the pool T_0 (over the whole pool when there is none; its off-diagonal
    mean is rho_E of Eq. (6)) and over all tasks of the pool. `pool` is a list
    of priors.task_statistics (priors.training_pool)."""
    kf = [i for i, s in enumerate(pool) if s["family"] == family] or list(range(len(pool)))
    return np.array([pool[i]["C"] for i in kf]).mean(0), np.array([s["C"] for s in pool]).mean(0)


def correlation_prior_variants(CE, C_family, C_all, C_task=None):
    """Matrices that replace C_E in Appendix D.3 (name -> correlation matrix):
      family_matrix   average correlation matrix of same-family training tasks
      all_matrix      average correlation matrix of all training tasks
      half            half C_E, half family_matrix
      all_constant    constant correlation at the average level of all_matrix
      level_0, level_0.3, level_0.9   constant correlation at a fixed level
    and, if C_task (the realized correlation matrix of the task itself, which
    needs all its gold labels) is given, two references that are not available
    to the method:
      task_constant   constant correlation at the realized level of the task
      task_matrix     the realized correlation matrix of the task."""
    p = len(CE)
    o = dict(family_matrix=C_family, all_matrix=C_all, half=0.5 * (CE + C_family), all_constant=PF.constant_correlation(C_all))
    o.update({"level_0": constant_correlation_matrix(p, 0.0), "level_0.3": constant_correlation_matrix(p, 0.3), "level_0.9": constant_correlation_matrix(p, 0.9)})
    if C_task is not None:
        o.update(task_constant=PF.constant_correlation(C_task), task_matrix=C_task)
    return o


def judgefolio_weights_with_correlation(X, M, prior, kbar, nu, C0):
    """JudgeFolio with the matrix C_E of Eq. (6) replaced by C0 and nothing
    else changed."""
    P = MT.posterior_mean(X, M, prior, kbar)
    return PF.tangency_long_only(P["mu"], MT.combined_covariance(X, M, C0, P["sd"], nu))[0]


def correlation_description(C_family, CE, C_task):
    """Comparison of the correlation prior of a task with the realized
    correlation matrix C_task of its judge returns, over the off-diagonal
    entries (Appendix D.3):
      rho_E          the prior level
      family_sd      standard deviation of the entries of C_family
      task_mean, task_sd   mean and standard deviation of the entries of C_task
      corr_family_task     correlation between the entries of C_family and C_task
      rmse_prior, rmse_family   root-mean-square error of C_E and of C_family
                     against C_task
      rmse_level     the error left if rho_E equaled the mean of C_task."""
    f, e, c = offdiag(C_family), offdiag(CE), offdiag(C_task)
    r = float(np.corrcoef(f, c)[0, 1]) if f.std() > 0 and c.std() > 0 else float("nan")
    return dict(rho_E=float(e[0]), family_sd=float(f.std()), task_mean=float(c.mean()), task_sd=float(c.std()), corr_family_task=r,
                rmse_prior=float(np.sqrt(((e - c) ** 2).mean())), rmse_family=float(np.sqrt(((f - c) ** 2).mean())), rmse_level=float(c.std()))


def level_agreement(rho_prior, rho_task):
    """Across tasks: Spearman correlation of the prior level rho_E with the
    realized average correlation, and the median absolute difference."""
    a, b = np.asarray(rho_prior, float), np.asarray(rho_task, float)
    return dict(spearman=float(spearmanr(a, b)[0]), median_abs_diff=float(np.median(np.abs(b - a))))
