"""Variants of JudgeFolio and JudgeFolio-1 with one setting changed: the
ablations of Section 4.5 and Appendix E.1 (Figures 3 and E.1), the sensitivity
to the constants of Appendix E.2 (Tables E.1 and E.2, Figure E.2), the
replacement of the components of JudgeFolio-1 one at a time of Appendix E.3
(Table E.3), and the quantities behind the comparison of the residual and the
raw-accuracy prior direction (Appendix E.1, Supplementary Table S16).

Every function is pure. X, M, prior, kbar, and nu are as in `methods`; V and y
are the votes and the class labels of the labeled items.
"""
import numpy as np

from . import constants as CONST
from . import methods as MT
from . import portfolio as PF
from . import metrics as MX
from .priors import agreement_rate, judge_accuracy, prior_direction

SEP = " / "                                   # a variant is named "<method> / <change>"


# ---------------- priors with one item changed ----------------
def with_constants(prior, b=None, kappa0=None):
    """The prior with another prior alignment b or noise-to-signal ratio
    kappa_0 (kappa_m of Eq. (B.4) follows from them)."""
    return dict(prior, b=float(prior["b"] if b is None else b), kappa0=float(prior["kappa0"] if kappa0 is None else kappa0))


def with_direction(prior, g):
    """The prior with another prior direction."""
    return dict(prior, g=np.asarray(g, float))


def raw_skill(task):
    """Standardized raw accuracy zs(a_t) of the judges on a training task: the
    residual skill of Eq. (4) without the agreement rate removed."""
    return PF.zs(judge_accuracy(task.V, task.y))


def alternative_directions(E, E_raw, fams, family):
    """Prior directions of the ablation for a task of the given family.
    E, E_raw: (T, p) residual skills and raw skills (raw_skill) of the training
    tasks of the pool, fams: (T,) their families. Returns a dict with
      raw      Eq. (5) applied to the raw skills
      all      zs of the mean residual skill over all training tasks
      family   zs of the mean residual skill over the same-family training
               tasks (the direction 'all' when there is none)
    """
    E = np.asarray(E, float); same = np.asarray(fams) == family; T = len(E)
    g_all = PF.zs(np.full(T, 1.0 / T) @ E)
    g_fam = g_all if not same.any() else PF.zs((same / same.sum()) @ E)
    return dict(raw=prior_direction(np.asarray(E_raw, float), fams, family)[0], all=g_all, family=g_fam)


# ---------------- the posterior mean with its settings exposed ----------------
def posterior_mean_general(X, M, prior, kbar, evidence="returns", zS=None, noise="bernoulli", dispersion="capped", variances="bernoulli"):
    """Posterior mean of Eq. (8) with the settings in which JudgeFolio and
    JudgeFolio-1 differ (Table B.1). The defaults are JudgeFolio
    (methods.posterior_mean).

    evidence    'returns': the sample mean of the labeled items and the number
                of valid votes of each judge; 'standardized': the standardized
                score zS in the form m + sigma_0 sqrt(1 + kappa_0 / k) zS with
                k observations for every judge (JudgeFolio-1)
    noise       'bernoulli': v_j = abar (1 - abar) / n_j; 'model': the
                cross-sectional model value kappa_0 sigma_0^2 / n_j (JudgeFolio-1)
    dispersion  'capped': Eq. (B.4); 'uncapped': Eq. (B.4) without the cap at
                sigma_0; 'prior': s = sigma_0 at every k (JudgeFolio-1)
    variances   'bernoulli': judge-specific, from the posterior mean; 'equal':
                abar (1 - abar) for every judge
    Returns a dict: mu, sd, m, s.
    """
    k, p = X.shape; b = prior["b"]; k0 = prior["kappa0"]; sig0 = prior["sigma0"]; gz = PF.zs(np.asarray(prior["g"], float))
    if k >= 1:
        mu_hat, n = PF.masked_mean(X, M); mk = float(mu_hat.mean())
    else:
        mu_hat, n, mk = np.zeros(p), np.zeros(p), prior["m0"]
    km = MT.kappa_m(prior)
    m = (k * mk + km * prior["m0"]) / (k + km); s2 = sig0 ** 2
    a_bar = float(np.clip(m + 1.0 / kbar, CONST.ACC_CLIP, 1 - CONST.ACC_CLIP))
    if evidence == "standardized" and k >= 1:
        n = np.full(p, float(k)); mu_hat = m + sig0 * np.sqrt(1.0 + k0 / k) * np.asarray(zS, float)
    v1 = a_bar * (1 - a_bar) if noise == "bernoulli" else k0 * sig0 ** 2
    v = np.where(n > 0, v1 / np.maximum(n, 1), np.inf)
    if dispersion in ("capped", "uncapped") and k >= 2:
        vf = v[np.isfinite(v)]
        s2h = max(float(np.var(mu_hat)) - float(np.mean(vf)), 0.0)
        if dispersion == "capped":
            s2h = min(s2h, sig0 ** 2)
        w_ = k / (k + k0); s2 = (1 - w_) * s2 + w_ * s2h
    s = np.sqrt(max(s2, 1e-12)); pv = max(s2 * (1 - b * b), 1e-12); mu0 = m + s * b * gz
    prec = np.where(np.isfinite(v), 1.0 / np.maximum(v, 1e-12), 0.0); mu = (prec * mu_hat + mu0 / pv) / (prec + 1.0 / pv)
    a = np.clip(mu + 1.0 / kbar, CONST.ACC_CLIP, 1 - CONST.ACC_CLIP)
    sd = np.sqrt(a * (1 - a)) if variances == "bernoulli" else np.full(p, np.sqrt(a_bar * (1 - a_bar)))
    return dict(mu=mu, sd=sd, m=float(m), s=float(s))


# ---------------- variants of JudgeFolio ----------------
def judgefolio_variant_weights(X, M, prior, kbar, nu, mean="posterior", dispersion="capped", variances="bernoulli"):
    """Weights of JudgeFolio with one setting changed.

    mean = 'sample' removes the skill prior: the mean is the sample mean of
    the labeled items (equal weights at k = 0), and the Bernoulli variances of
    the prior covariance are those of the posterior mean without a prior
    direction (b = 0). nu = 0 removes the correlation prior and nu = infinity
    the labeled-item covariance (methods.combined_covariance). `dispersion`
    and `variances` are passed to posterior_mean_general.
    """
    CE = MT.prior_covariance_matrix(prior)
    if mean == "sample":
        if len(X) == 0:
            return np.ones(X.shape[1]) / X.shape[1]
        sd = posterior_mean_general(X, M, with_constants(prior, b=0.0), kbar, dispersion=dispersion, variances=variances)["sd"]
        return PF.tangency_long_only(PF.masked_mean(X, M)[0], MT.combined_covariance(X, M, CE, sd, nu))[0]
    P = posterior_mean_general(X, M, prior, kbar, dispersion=dispersion, variances=variances)
    return PF.tangency_long_only(P["mu"], MT.combined_covariance(X, M, CE, P["sd"], nu))[0]


JUDGEFOLIO_CHANGES = ["no correlation prior", "no skill prior", "b = 0", "raw-accuracy direction", "all-task direction", "same-family direction",
                      "dispersion not capped", "equal variances", "prior covariance only", "dispersion fixed",
                      "b halved", "b doubled", "kappa0 halved", "kappa0 doubled", "nu halved", "nu doubled", "raw-accuracy direction, b re-estimated"]
JUDGEFOLIO_VARIANTS = ["JudgeFolio"] + ["JudgeFolio" + SEP + n for n in JUDGEFOLIO_CHANGES]


def judgefolio_variants(prior, nu, directions, b_raw):
    """The variants of JudgeFolio in the paper: name (JUDGEFOLIO_VARIANTS) ->
    keyword arguments of judgefolio_variant_weights (besides X, M, kbar).

    Ablation (Figure 3a, Appendix E.1): no correlation prior, no skill prior,
    b = 0, three other prior directions, dispersion not capped, equal
    variances, prior covariance only, and the dispersion fixed at sigma_0.
    Sensitivity (Table E.1): b, kappa_0, and nu halved and doubled. The last
    variant is the raw direction with b = b_raw, the alignment re-estimated
    for the raw direction (raw_direction_alignment). `directions` is the dict
    of alternative_directions.
    """
    o = lambda **kw: dict(dict(prior=prior, nu=float(nu)), **kw); b, k0 = prior["b"], prior["kappa0"]; raw = with_direction(prior, directions["raw"])
    specs = [o(), o(nu=0.0), o(mean="sample"), o(prior=with_constants(prior, b=0.0)),
             o(prior=raw), o(prior=with_direction(prior, directions["all"])), o(prior=with_direction(prior, directions["family"])),
             o(dispersion="uncapped"), o(variances="equal"), o(nu=float("inf")), o(dispersion="prior"),
             o(prior=with_constants(prior, b=b / 2)), o(prior=with_constants(prior, b=b * 2)),
             o(prior=with_constants(prior, kappa0=k0 / 2)), o(prior=with_constants(prior, kappa0=k0 * 2)),
             o(nu=nu / 2), o(nu=nu * 2), o(prior=with_constants(raw, b=b_raw))]
    return dict(zip(JUDGEFOLIO_VARIANTS, specs))


# ---------------- variants of JudgeFolio-1 ----------------
def pooled_item_score(s, n, n0=CONST.N0):
    """Labeled-item score without classes: (c_j + n0 abar) / (n_j + n0) with
    c_j and n_j the correct and valid votes of judge j summed over the classes
    and abar the pooled accuracy of the panel. s, n: methods.labeled_class_state."""
    s1, n1 = np.asarray(s, float).sum(1), np.asarray(n, float).sum(1)
    mu = s1.sum() / max(n1.sum(), 1)
    return (s1 + n0 * mu) / (n1 + n0)


def labeled_scores(V, y, Kc, n0s=(CONST.N0,)):
    """Standardized labeled-item scores for the variants of JudgeFolio-1.
    Returns (scores, psi): scores[('class', n0)] is zs of Eq. (B.5) with
    shrinkage strength n0, scores['pooled'] zs of pooled_item_score, and psi
    the reliability of Eq. (B.6). At k = 0 every score is 0 and psi is nan."""
    p = V.shape[1]; keys = [("class", float(n0)) for n0 in n0s] + ["pooled"]
    if len(V) == 0:
        return {q: np.zeros(p) for q in keys}, float("nan")
    s, n, pi = MT.labeled_class_state(V, y, Kc)
    out = {("class", float(n0)): PF.zs(MT.labeled_item_score(s, n, pi, n0)) for n0 in n0s}
    out["pooled"] = PF.zs(pooled_item_score(s, n))
    cc, nn = MT.correct_counts(V, y)
    return out, MT.reliability(cc.astype(float), nn.astype(float))


JUDGEFOLIO1_CHANGES = ["gamma = 0", "raw-accuracy direction", "all-task direction", "same-family direction", "score without classes", "lambda = 1",
                       "b halved", "b doubled", "kappa0 halved", "kappa0 doubled", "n0 = 10", "n0 = 40", "lambda cap 3", "lambda cap 5",
                       "saturation 0.4", "saturation 0.6", "raw-accuracy direction, b re-estimated"]
JUDGEFOLIO1_VARIANTS = ["JudgeFolio-1"] + ["JudgeFolio-1" + SEP + n for n in JUDGEFOLIO1_CHANGES]


def judgefolio1_variants(prior, directions, b_raw):
    """The variants of JudgeFolio-1 in the paper: name (JUDGEFOLIO1_VARIANTS)
    -> dict(prior, score, rule). `score` is a key of labeled_scores; `rule` is
    the rule of the tilt strength (methods.tilt_strength), None for lambda
    fixed at 1.

    Ablation (Figure 3b): gamma = 0 (b = 0), three other prior directions, the
    score without classes, lambda fixed at 1. Sensitivity (Table E.2): b and
    kappa_0 halved and doubled, n_0 = 10 and 40, the cap of lambda_psi at 3
    and 5, the saturation point at 0.4 and 0.6. The last variant is the raw
    direction with b = b_raw.
    """
    lo, hi, r0, width = CONST.LAMBDA_RULE; b, k0 = prior["b"], prior["kappa0"]; raw = with_direction(prior, directions["raw"])
    o = lambda **kw: dict(dict(prior=prior, score=("class", float(CONST.N0)), rule=CONST.LAMBDA_RULE), **kw)
    specs = [o(), o(prior=with_constants(prior, b=0.0)),
             o(prior=raw), o(prior=with_direction(prior, directions["all"])), o(prior=with_direction(prior, directions["family"])),
             o(score="pooled"), o(rule=None),
             o(prior=with_constants(prior, b=b / 2)), o(prior=with_constants(prior, b=b * 2)),
             o(prior=with_constants(prior, kappa0=k0 / 2)), o(prior=with_constants(prior, kappa0=k0 * 2)),
             o(score=("class", 10.0)), o(score=("class", 40.0)), o(rule=(lo, 3.0, r0, width)), o(rule=(lo, 5.0, r0, width)),
             o(rule=(lo, hi, r0, 0.4)), o(rule=(lo, hi, r0, 0.6)), o(prior=with_constants(raw, b=b_raw))]
    return dict(zip(JUDGEFOLIO1_VARIANTS, specs))


N0_VALUES = (CONST.N0, 10.0, 40.0)            # the shrinkage strengths that judgefolio1_variants uses


def judgefolio1_variant_weights(X, M, scores, psi, prior, score, rule):
    """Weights of one variant of JudgeFolio-1. scores, psi: labeled_scores of
    the labeled items; prior, score, rule: an entry of judgefolio1_variants."""
    lam = 1.0 if (len(X) == 0 or rule is None) else MT.tilt_strength(psi, rule)
    return MT.judgefolio1_weights(X, M, prior, scores[score], lam)[0]


# ---------------- from JudgeFolio-1 to JudgeFolio one replacement at a time ----------------
STEPS = ["Step 1", "Step 2", "Step 3", "Step 4", "Step 5", "Step 6"]


def _floored(C, floor=1e-6):
    """C rebuilt from its eigendecomposition with the eigenvalues floored."""
    ev, U = np.linalg.eigh((C + C.T) / 2)
    return (U * np.clip(ev, floor, None)) @ U.T


def replacement_weights(X, M, scores, prior, kbar):
    """The six intermediate methods of Appendix E.3 (Table E.3), as a (6, p)
    array. The method before step 1 is JudgeFolio-1 and the method after step
    7 is JudgeFolio. After step
      1  the size of the deviation from equal weights comes from the posterior
         mean instead of lambda_psi;
      2  the standardized score is that of the sample accuracy instead of the
         per-class shrunk score;
      3  the evidence is the sample mean with its magnitude;
      4  the noise variance is the Bernoulli variance;
      5  the dispersion is estimated from the labeled items (capped at sigma_0);
      6  the judge variances are judge-specific.
    Steps 1 to 5 keep equal variances and the prior correlation, so the
    weights are the constant-correlation tangency portfolio (equal weights
    when no component of the mean is positive); step 6 solves Eq. (10) with
    the prior covariance alone. In step 6 the matrix C_E is rebuilt from its
    eigendecomposition with eigenvalues floored at 1e-6, as in the computation
    of the paper; this moves the weights by rounding error only.
    """
    k, p = X.shape; CE = MT.prior_covariance_matrix(prior); rho = PF.mean_offdiag(CE)
    zH = scores[("class", float(CONST.N0))]; zR = PF.zs(PF.masked_mean(X, M)[0]) if k > 0 else np.zeros(p)
    old = dict(noise="model", dispersion="prior", variances="equal")
    settings = [dict(old, evidence="standardized", zS=zH), dict(old, evidence="standardized", zS=zR),
                dict(old), dict(old, noise="bernoulli"), dict(old, noise="bernoulli", dispersion="capped")]
    W = []
    for st in settings:
        mu = posterior_mean_general(X, M, prior, kbar, **st)["mu"]
        W.append(np.ones(p) / p if (mu <= 0).all() else PF.constant_corr_tangency(mu, rho))
    P = posterior_mean_general(X, M, prior, kbar)
    W.append(PF.tangency_long_only(P["mu"], _floored(CE) * np.outer(P["sd"], P["sd"]))[0])
    return np.vstack(W)


VARIANTS = JUDGEFOLIO_VARIANTS + JUDGEFOLIO1_VARIANTS + STEPS


def variant_weights(task, labeled, prior, nu, directions, b_raw):
    """Weights of every variant for one task and one set of labeled items, a
    (len(VARIANTS), p) array. task: data.Task; labeled: indices of the
    labeled items; prior, nu: as in evaluate.method_weights; directions:
    alternative_directions of the task; b_raw: raw_direction_alignment."""
    seq = np.asarray(labeled, int); X, M = task.R[seq], task.M[seq]; V, y = task.V[seq], task.y[seq]
    scores, psi = labeled_scores(V, y, task.Kc, N0_VALUES)
    W = [judgefolio_variant_weights(X, M, kbar=task.kbar, **v) for v in judgefolio_variants(prior, nu, directions, b_raw).values()]
    W += [judgefolio1_variant_weights(X, M, scores, psi, **v) for v in judgefolio1_variants(prior, directions, b_raw).values()]
    return np.vstack(W + [replacement_weights(X, M, scores, prior, task.kbar)])


# ---------------- residual direction versus raw-accuracy direction ----------------
DIRECTIONS = ["residual", "all", "family", "raw", "agreement"]
TILT_TERMS = ["ic", "gain", "regression_coefficient", "drag", "slope", "sharpe_change", "agreement_correlation"]
DECOMPOSITION_ROWS = ["tilt along the residual direction", "tilt along the raw direction", "tilt along the agreement rate",
                      "JudgeFolio, k = 0", "raw direction, k = 0", "raw direction with b re-estimated, k = 0"]
DECOMPOSITION = ["log_mean", "log_sd", "log_sharpe", "sharpe_change", "n_eff"]


def sample_covariance(R, M):
    """Covariance of judge excess returns over a set of items, with a missing
    vote filled by the mean of the judge (as in the Ledoit-Wolf covariance)."""
    Xc, _ = PF.fill_center(R, M); return Xc.T @ Xc / len(Xc)


def tilt_terms(z, mu, Sig):
    """The terms of Eq. (A.9) for a standardized direction z, given the mean
    mu and the covariance Sig of the judge returns:
      ic       cross-sectional correlation of z and mu
      gain     sd(mu) * ic
      regression_coefficient   1' Sig z / 1' Sig 1, the coefficient of the tilt
               component on the return of the equal-weight portfolio
      drag     mean(mu) * regression_coefficient
      slope    (gain - drag) / sigma_EQ, the first-order change of the Sharpe
               ratio per unit of tilt
    """
    p = len(z); one = np.ones(p); s11 = float(one @ Sig @ one); ic = float(np.mean(z * PF.zs(mu))); beta = float(one @ Sig @ z / s11)
    gain = float(mu.std() * ic); drag = float(mu.mean() * beta)
    return dict(ic=ic, gain=gain, regression_coefficient=beta, drag=drag, slope=(gain - drag) / (np.sqrt(s11) / p))


def raw_direction_alignment(directions, means):
    """Prior alignment re-estimated for the raw direction: the median over the
    training tasks of the cross-sectional correlation between the raw
    direction of the task (computed without the task, as its prior is) and the
    judges' mean excess returns on all its items. directions, means: one (p,)
    array per training task."""
    return float(np.median([np.mean(PF.zs(np.asarray(g, float)) * PF.zs(np.asarray(m, float))) for g, m in zip(directions, means)]))


def sharpe_decomposition(w, mu, Sig):
    """Log change of the Sharpe ratio of the weights w relative to equal
    weights, split into the mean and the standard deviation of the portfolio
    return computed from (mu, Sig): (log mean ratio, log sd ratio, their
    difference)."""
    p = len(w); e = np.ones(p) / p; m, m0 = float(w @ mu), float(e @ mu); s, s0 = float(np.sqrt(w @ Sig @ w)), float(np.sqrt(e @ Sig @ e))
    a, c = np.log(m / m0), np.log(s / s0); return a, c, a - c


def direction_terms(R, M, V, directions):
    """The terms of Eq. (A.9) for several directions on one task, computed from
    the mean and the sample covariance of the judge returns on all items
    (Supplementary Tables S16c and S16d). R, M, V: returns, validity mask, and
    votes of all items; directions: (D, p) array, one direction per row (the
    agreement rate of the task itself can be one of them).
    Returns a (D, len(TILT_TERMS)) array: tilt_terms, the measured change of
    the Sharpe ratio of the truncated tilt (1 + z)_+ against equal weights,
    and the correlation of the direction with the agreement rate of the task."""
    p = R.shape[1]; mu = PF.masked_mean(R, M)[0]; Sig = sample_covariance(R, M); za = PF.zs(agreement_rate(V))
    s0 = MX.sharpe(R, M, np.ones((1, p)) / p)[0]; out = []
    for g in directions:
        z = PF.zs(np.asarray(g, float)); t = tilt_terms(z, mu, Sig)
        out.append([t[q] for q in TILT_TERMS[:5]] + [MX.sharpe(R, M, PF.truncated_tilt(z, 1.0)[None])[0] - s0, float(np.mean(z * za))])
    return np.array(out)


def decomposition(R, M, W):
    """sharpe_decomposition of each row of W on all items of a task, with the
    measured change of the Sharpe ratio against equal weights and the
    effective number of judges (Supplementary Tables S16e and S16f).
    Returns a (len(W), len(DECOMPOSITION)) array."""
    p = R.shape[1]; mu = PF.masked_mean(R, M)[0]; Sig = sample_covariance(R, M)
    sr = MX.sharpe(R, M, np.vstack([np.ones((1, p)) / p, W]))
    return np.array([list(sharpe_decomposition(w, mu, Sig)) + [sr[i + 1] - sr[0], MX.effective_number(w[None])[0]] for i, w in enumerate(W)])


def decomposition_weights(V, prior, kbar, nu, directions, b_raw):
    """The six weight vectors of DECOMPOSITION_ROWS: the truncated tilt
    (1 + z)_+ along the residual direction, the raw direction, and the
    agreement rate of the task, and JudgeFolio without labeled items with the
    residual direction, the raw direction, and the raw direction with b = b_raw."""
    p = len(prior["g"]); X0, M0 = np.zeros((0, p)), np.zeros((0, p), bool); raw = with_direction(prior, directions["raw"])
    tilts = [PF.truncated_tilt(PF.zs(np.asarray(g, float)), 1.0) for g in (prior["g"], directions["raw"], agreement_rate(V))]
    return np.vstack(tilts + [judgefolio_variant_weights(X0, M0, q, kbar, nu) for q in (prior, raw, with_constants(raw, b=b_raw))])
