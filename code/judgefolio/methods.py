"""The three versions of the method: JudgeFolio (Section 3.5), JudgeFolio-1
(Section 3.6), and JudgeFolio (no prior) (last paragraph of Section 3.6).

Every function is pure. Common arguments:
  X, M    (k, p) excess returns and validity mask of the k labeled items
          (k = 0: arrays of shape (0, p));
  prior   training prior of the task, a dict with
            g       prior direction g-hat, Eq. (5), shape (p,)
            m0      prior level, sigma0  prior dispersion (Appendix B.3)
            rho     average correlation rho_E of Eq. (6)
            b       prior alignment, kappa0  noise-to-signal ratio (Section 4.1)
          (see priors.make_prior);
  kbar    effective number of candidate labels K-bar of the task.
"""
import numpy as np

from . import constants as CONST
from . import portfolio as PF


def prior_covariance_matrix(prior):
    """C_E = (1 - rho_E) I + rho_E 11' (Eq. (6))."""
    p = len(prior["g"]); r = prior["rho"]
    return (1 - r) * np.eye(p) + r * np.ones((p, p))


def kappa_m(prior):
    """kappa_m = kappa_0 / (1 - b^2) (Eq. (B.4))."""
    return prior["kappa0"] / (1 - prior["b"] ** 2)


# ---------------- JudgeFolio (Section 3.5) ----------------
def posterior_mean(X, M, prior, kbar):
    """Posterior mean of JudgeFolio, Eqs. (7), (8), and (B.4).

    Level m = (k m_k + kappa_m m_0) / (k + kappa_m); dispersion s from Eq. (B.4)
    (the labeled-item estimate is capped at sigma_0; s = sigma_0 for k < 2);
    prior mean mu0 = m + s b zs(g) and prior variance v0 = s^2 (1 - b^2);
    noise variance v_j = abar (1 - abar) / n_j with abar = m + 1 / K-bar.
    A judge without valid votes keeps its prior mean.
    Returns a dict: mu (posterior mean), sd (Bernoulli standard deviation of
    each judge, sqrt(D_jj) of Section 3.5), m, s.
    """
    k, p = X.shape; b = prior["b"]; k0 = prior["kappa0"]; sig0 = prior["sigma0"]; gz = PF.zs(np.asarray(prior["g"], float))
    if k >= 1:
        mu_hat, n = PF.masked_mean(X, M); mk = float(mu_hat.mean())
    else:
        mu_hat, n, mk = np.zeros(p), np.zeros(p), prior["m0"]
    km = kappa_m(prior)
    m = (k * mk + km * prior["m0"]) / (k + km); s2 = sig0 ** 2
    a_bar = float(np.clip(m + 1.0 / kbar, CONST.ACC_CLIP, 1 - CONST.ACC_CLIP))
    v1 = a_bar * (1 - a_bar)
    v = np.where(n > 0, v1 / np.maximum(n, 1), np.inf)
    if k >= 2:
        vf = v[np.isfinite(v)]
        s2h = max(float(np.var(mu_hat)) - float(np.mean(vf)), 0.0)
        s2h = min(s2h, sig0 ** 2)
        w_ = k / (k + k0); s2 = (1 - w_) * s2 + w_ * s2h
    s = np.sqrt(max(s2, 1e-12)); pv = max(s2 * (1 - b * b), 1e-12); mu0 = m + s * b * gz
    prec = np.where(np.isfinite(v), 1.0 / np.maximum(v, 1e-12), 0.0); mu = (prec * mu_hat + mu0 / pv) / (prec + 1.0 / pv)
    a = np.clip(mu + 1.0 / kbar, CONST.ACC_CLIP, 1 - CONST.ACC_CLIP)
    sd = np.sqrt(a * (1 - a))
    return dict(mu=mu, sd=sd, m=float(m), s=float(s))


def combined_covariance(X, M, CE, sd, nu):
    """Combined covariance of Eq. (9):
    Sigma = (nu Sigma_E + k Sigma_LW) / (nu + k), Sigma_E = D^{1/2} C_E D^{1/2}.
    When k < 2 or the Ledoit-Wolf covariance is degenerate, Sigma = Sigma_E
    (Appendix B.3). nu = infinity gives Sigma_E; nu = 0 gives the Ledoit-Wolf
    covariance (the identity when it is degenerate)."""
    k = len(X); Sig, deg = PF.lw_cov(X, M)
    if nu == 0:
        return Sig
    SE = CE * np.outer(sd, sd)
    return SE if (k < 2 or deg or not np.isfinite(nu)) else (nu * SE + k * Sig) / (nu + k)


def judgefolio_weights(X, M, prior, kbar, nu):
    """Weights of JudgeFolio (Algorithm 1, steps 4 to 6): the long-only
    tangency portfolio, Eq. (10), of the posterior mean, Eq. (8), and the
    combined covariance, Eq. (9). Returns (weights, parts)."""
    P = posterior_mean(X, M, prior, kbar)
    P["Sig"] = combined_covariance(X, M, prior_covariance_matrix(prior), P["sd"], nu)
    return PF.tangency_long_only(P["mu"], P["Sig"])[0], P


# ---------------- JudgeFolio (no prior) (Section 3.6, last paragraph) ----------------
def judgefolio_no_prior_weights(X, M):
    """Weights of JudgeFolio (no prior): the long-only tangency portfolio of
    the sample mean and the Ledoit-Wolf covariance of the labeled items.
    Equal weights at k = 0; at k = 1 the covariance is the identity."""
    X = np.asarray(X, float); k, p = X.shape
    if k == 0:
        return np.ones(p) / p
    mh, n = PF.masked_mean(X, M)
    Sig, deg = PF.lw_cov(X, M)
    return PF.tangency_long_only(mh, Sig)[0]


# ---------------- JudgeFolio-1 (Section 3.6) ----------------
def class_counts(V, y, Kc):
    """Counts on the labeled items by true class: s[j, c] correct votes and
    n[j, c] valid votes of judge j on the items whose class is c. V: (k, p)
    votes (-1 = no valid vote), y: (k,) class labels."""
    p = V.shape[1]
    s = np.zeros((p, Kc)); n = np.zeros((p, Kc))
    for c in range(Kc):
        mk = y == c
        s[:, c] = (V[mk] == c).sum(0); n[:, c] = (V[mk] >= 0).sum(0)
    return s, n


def feasible_classes(V, Kc):
    """(n, Kc) mask of the classes an item of unknown class can have: a class
    is feasible if no judge voted for it (every judge is wrong on such an
    item); if every class received a vote, all classes are feasible."""
    V = np.asarray(V); Fm = ~np.stack([(V == c).any(1) for c in range(Kc)], 1)
    Fm[~Fm.any(1)] = True
    return Fm


def labeled_class_state(V, y, Kc):
    """Class counts and smoothed class shares of the labeled items (Appendix
    B.3): (s, n, pi) with pi_c = (k_c + 1) / sum_c' (k_c' + 1).

    A labeled item whose class is unknown (y = -1, see data.recover_labels)
    counts every judge as wrong; it is spread over its feasible classes in
    proportion to pi, and these fractions are added to n and to the class
    counts behind pi."""
    s, n = class_counts(V, y, Kc)
    pi0 = np.ones(Kc)
    for c in range(Kc):
        pi0[c] += (y == c).sum()
    pi0 = pi0 / pi0.sum()
    un = y < 0
    if not un.any():
        return s, n, pi0
    Vu = V[un]; a = np.asarray(pi0, float)[None, :] * np.asarray(feasible_classes(Vu, Kc), float)
    a = a / a.sum(1, keepdims=True)
    n = n + (Vu >= 0).astype(float).T @ a
    cnt = np.ones(Kc) + np.array([(y == c).sum() for c in range(Kc)], float) + a.sum(0)
    return s, n, cnt / cnt.sum()


def labeled_item_score(s, n, pi, n0=CONST.N0):
    """Labeled-item score of Eq. (B.5):
    alpha-hat_j = sum_c pi_c (c_jc + n0 abar_c) / (n_jc + n0), where abar_c is
    the pooled panel accuracy on class c (the pooled accuracy on all labeled
    items when the class has no votes)."""
    tot = s.sum() / max(n.sum(), 1)
    mu = np.where(n.sum(0) > 0, s.sum(0) / np.maximum(n.sum(0), 1), tot)[None, :]
    r = (n0 * np.broadcast_to(np.asarray(mu, float), np.shape(s)) + s) / (n0 + n)
    return r @ np.asarray(pi, float)


def correct_counts(V, y):
    """(c_j, n_j): correct and valid votes of each judge on the labeled items.
    Items of unknown class (y = -1) count in n_j only."""
    yv = y[:, None]
    return ((V == yv) & (yv >= 0)).sum(0), (V >= 0).sum(0)


def reliability(cc, nn):
    """Reliability psi-hat of Eq. (B.6): one minus the binomial sampling
    variance over the cross-sectional variance of the raw accuracies, over the
    judges with n_j > 0. It is 0 with fewer than 3 such judges or zero variance."""
    m = nn > 0
    if m.sum() < 3:
        return 0.0
    p = cc[m] / nn[m]; v = p.var()
    pb = p.mean(); noise = np.mean(pb * (1 - pb) / nn[m])
    return float(1 - noise / v) if v > 1e-12 else 0.0


def tilt_strength(psi, rule=CONST.LAMBDA_RULE):
    """lambda_psi = 1 + 3 clip(2 psi, 0, 1) (Section 3.6)."""
    lo, hi, r0, width = rule
    return float(lo + (hi - lo) * np.clip((float(psi) - r0) / width, 0.0, 1.0))


def labeled_evidence(V, y, Kc):
    """Evidence of JudgeFolio-1 on the labeled items: (z_S, lambda_psi, psi-hat)
    with z_S = zs(alpha-hat) of Eq. (B.5). V: (k, p) votes of the labeled
    items, y: their class labels. At k = 0: z_S = 0 and lambda_psi = 1."""
    p = V.shape[1]
    if len(V) == 0:
        return np.zeros(p), 1.0, float("nan")
    s, n, pi = labeled_class_state(V, y, Kc)
    zS = PF.zs(labeled_item_score(s, n, pi))
    cc, nn = correct_counts(V, y)
    psi = reliability(cc.astype(float), nn.astype(float))
    return zS, tilt_strength(psi), psi


def implied_scale(z, lam, m, rho):
    """Scale s_lambda for which the constant-correlation tangency portfolio of
    mu = m + s_lambda z equals the truncated tilt with strength lam
    (Appendix B.1): m / s_lambda = 1 / lam + rho / (1 - rho) * sum_j (z_j + 1 / lam)_+.
    z is standardized, lam > 0."""
    z = np.asarray(z, float); lam = float(lam)
    return float(max(m, 1e-9) / (1.0 / lam + rho / (1.0 - rho) * np.clip(z + 1.0 / lam, 0, None).sum()))


def judgefolio1_weights(X, M, prior, zS, lam):
    """Weights of JudgeFolio-1, evaluated as the special case of JudgeFolio
    derived in Appendix B.1.

    The posterior mean of Eq. (8) is taken with the standardized evidence
    mu-hat = m + sigma_0 sqrt(1 + kappa_0 / k) z_S, the model noise variance
    kappa_0 sigma_0^2 / k, and dispersion sigma_0; its direction z = zs(mu) is
    that of Eq. (11) with the prior weight gamma(k) of Eq. (12). The magnitude
    is set by the tilt strength lam, and the weights are the long-only tangency
    portfolio under equal variances and constant correlation rho_E, which is
    the truncated tilt of Eq. (13). The result equals judgefolio1_weights_direct
    up to floating-point error.

    X, M: returns and validity mask of the labeled items (they enter only
    through the level m of Eq. (B.4)); zS, lam: from labeled_evidence. When
    m <= 0 the weights are equal (Appendix B.3). Returns (weights, parts).
    """
    k, p = X.shape; gz = PF.zs(np.asarray(prior["g"], float))
    b = prior["b"]; k0 = prior["kappa0"]; sig0 = prior["sigma0"]
    if k >= 1:
        mu_hat, n = PF.masked_mean(X, M); mk = float(mu_hat.mean())
    else:
        mu_hat, n, mk = np.zeros(p), np.zeros(p), prior["m0"]
    km = kappa_m(prior)
    m = (k * mk + km * prior["m0"]) / (k + km); s2 = sig0 ** 2
    if k >= 1:
        n = np.full(p, float(k)); mu_hat = m + sig0 * np.sqrt(1.0 + k0 / k) * np.asarray(zS, float)
    v1 = k0 * sig0 ** 2
    v = np.where(n > 0, v1 / np.maximum(n, 1), np.inf)
    s = np.sqrt(max(s2, 1e-12)); pv = max(s2 * (1 - b * b), 1e-12); mu0 = m + s * b * gz
    prec = np.where(np.isfinite(v), 1.0 / np.maximum(v, 1e-12), 0.0); mu = (prec * mu_hat + mu0 / pv) / (prec + 1.0 / pv)
    rho = PF.mean_offdiag(prior_covariance_matrix(prior))
    z = PF.zs(mu); mu = m + implied_scale(z, 1.0 if lam is None else lam, m, rho) * z
    w = np.ones(len(mu)) / len(mu) if (np.asarray(mu) <= 0).all() else PF.constant_corr_tangency(mu, rho)
    return w, dict(mu=mu, z=z, m=float(m), rho=rho)


def prior_weight(k, b, kappa0):
    """gamma(k) = b / (1 - b^2) * kappa_0 / sqrt(k (k + kappa_0)) (Eq. (12)), k >= 1."""
    return b / (1 - b ** 2) * kappa0 / np.sqrt(k * (k + kappa0))


def judgefolio1_weights_direct(k, prior, zS, lam):
    """JudgeFolio-1 written directly as Eqs. (11) to (13):
    z = zs(z_S + gamma(k) g), w_j proportional to max(1 + lam z_j, 0); at
    k = 0, z = zs(g). This form does not apply the equal-weight convention for
    a nonpositive level m (see judgefolio1_weights)."""
    gz = PF.zs(np.asarray(prior["g"], float))
    z = gz if k == 0 else PF.zs(np.asarray(zS, float) + prior_weight(k, prior["b"], prior["kappa0"]) * gz)
    return PF.truncated_tilt(z, lam)
