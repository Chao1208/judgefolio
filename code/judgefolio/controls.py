"""Baselines that receive a training prior (Appendix C.4): one-coin with a
Beta prior, weighting by the prior alone, ridge logistic stacking centered at
the prior, and semi-supervised Dawid-Skene started from the prior.

The first group (Table C.7) receives the accuracy of the judges on the
training tasks; the second group (Figure C.5) receives the skill prior of
JudgeFolio. Every function is pure. V is the (n, p) matrix of votes of all
items of the task, y their class labels (only those of the labeled items are
read), K the number of candidate labels of each item, Kc the number of labels
of the task, kbar the effective number of candidate labels.
"""
import numpy as np

from . import baselines as BL
from . import constants as CONST
from . import methods as MT

TAUS = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)   # candidate penalty strengths of the ridge stacking
TAU_BUDGETS = (1, 2, 5, 10, 25, 50, 100)                # budgets of the selection rule (select_tau)


# ---------------- Beta prior on the accuracy of a judge ----------------
def beta_prior_from_training(A):
    """Beta prior of each judge from its accuracies on the training tasks.
    A: (T, p) accuracies (priors.judge_accuracy on all items of each task).
    Returns (m, kappa): the prior mean m_j is the mean over the tasks, and the
    prior is worth kappa items, the median over judges of the moment estimate
    m_j (1 - m_j) / var_j - 1 (unbiased variance over the tasks), at least 0."""
    A = np.asarray(A, float); m = np.nanmean(A, 0); v = np.nanvar(A, 0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        kj = m * (1 - m) / v - 1
    kj = kj[np.isfinite(kj)]
    return m, (float(max(np.median(kj), 0.0)) if len(kj) else 0.0)


def beta_posterior_accuracy(m, kappa, cc, nn):
    """Posterior mean (kappa m_j + c_j) / (kappa + n_j) of the accuracy under
    a Beta prior with mean m_j worth kappa items, with c_j correct and n_j
    valid votes on the labeled items (0.5 when kappa + n_j = 0)."""
    m = np.asarray(m, float); cc = np.asarray(cc, float); nn = np.asarray(nn, float); den = kappa + nn
    return np.where(den > 0, (kappa * m + cc) / np.where(den > 0, den, 1.0), 0.5)


def skill_prior_accuracy(prior, kbar):
    """Prior accuracy of the skill prior of JudgeFolio: the prior mean of
    Eq. (7) at k = 0 plus the chance level, alpha0_j = m_0 + sigma_0 b g_j +
    1 / K-bar, clipped as the accuracies of the method are."""
    p = len(prior["g"]); mu = MT.posterior_mean(np.zeros((0, p)), np.zeros((0, p), bool), prior, kbar)["mu"]
    return np.clip(mu + 1.0 / kbar, CONST.ACC_CLIP, 1 - CONST.ACC_CLIP)


def skill_prior_items(a0, prior):
    """Number of items the skill prior is worth as a Beta prior:
    abar0 (1 - abar0) / v_0 with v_0 = sigma_0^2 (1 - b^2)."""
    ab = float(np.mean(a0)); return ab * (1 - ab) / max(prior["sigma0"] ** 2 * (1 - prior["b"] ** 2), 1e-12)


# ---------------- weighting by the training accuracy alone ----------------
def proportional_weights(m):
    """Weights proportional to the training accuracy m_j."""
    return BL.clip_normalize(m)


def above_chance_weights(m, K):
    """Weights proportional to max(m_j - c, 0), with c = mean_i 1 / K_i the
    chance level of the task."""
    return BL.clip_normalize(np.asarray(m, float) - float(np.mean(1.0 / np.asarray(K, float))))


# ---------------- ridge logistic stacking centered at the prior ----------------
def stacking_center(acc, kbar, eps=CONST.ACC_CLIP):
    """Center of the ridge penalty: the log-odds log((K-bar - 1) a_j / (1 - a_j))
    of the prior accuracies (clipped to [eps, 1 - eps])."""
    a = np.clip(np.asarray(acc, float), eps, 1 - eps)
    return np.log(max(float(kbar) - 1.0, 1e-12) * a / (1 - a))


def _stacking_objective(theta, X, F, y, center, tau):
    """Value, gradient, and Hessian of the penalized negative log-likelihood.
    X: (n, Kc, p) one-hot votes by class, F: (n, Kc) feasible classes."""
    s = np.einsum("icj,j->ic", X, theta); s = np.where(F, s, -np.inf)
    smax = s.max(1, keepdims=True); e = np.where(F, np.exp(s - smax), 0.0); Z = e.sum(1, keepdims=True); q = e / Z
    n = len(y); idx = np.arange(n)
    f = float(-(s[idx, y] - smax[:, 0] - np.log(Z[:, 0])).sum() + 0.5 * tau * ((theta - center) ** 2).sum())
    Ex = np.einsum("ic,icj->ij", q, X)
    g = (Ex - X[idx, y]).sum(0) + tau * (theta - center)
    H = np.einsum("ic,icj,ick->jk", q, X, X) - np.einsum("ij,ik->jk", Ex, Ex) + tau * np.eye(len(theta))
    return f, g, H


def ridge_stacking_fit(V, y, K, Kc, labeled, center, tau, n_iter=100, tol=1e-10):
    """Ridge logistic stacking on the labeled items: the conditional logit
    P(y_i = c) proportional to exp(sum_j theta_j 1[V_ij = c]) over the classes
    c < K_i, fitted by minimizing the negative log-likelihood plus
    (tau / 2) ||theta - center||^2 with damped Newton steps (backtracking line
    search). Labeled items of unknown class are left out; without usable items
    theta is the center. Returns (theta, number of Newton steps)."""
    center = np.asarray(center, float); rv = np.asarray(labeled, int); y = np.asarray(y)
    lab = rv[y[rv] >= 0] if len(rv) else rv
    if not len(lab):
        return center.copy(), 0
    Vl = np.asarray(V)[lab]
    X = (Vl[:, None, :] == np.arange(int(Kc))[None, :, None]).astype(float)
    F = np.arange(int(Kc))[None, :] < np.asarray(K)[lab].astype(int)[:, None]; yy = y[lab].astype(int)
    b = center.copy(); f, g, H = _stacking_objective(b, X, F, yy, center, tau); it = 0
    for it in range(1, n_iter + 1):
        step = np.linalg.solve(H, g); t = 1.0
        while True:
            bn = b - t * step; fn, gn, Hn = _stacking_objective(bn, X, F, yy, center, tau)
            if fn <= f - 1e-4 * t * float(g @ step) or t < 1e-8:
                break
            t *= 0.5
        b, f, g, H = bn, fn, gn, Hn
        if np.abs(g).max() < tol:
            break
    return b, it


def ridge_stacking_weights(V, y, K, Kc, labeled, center, tau):
    """Weights of the ridge stacking: theta truncated at zero and normalized."""
    return BL.clip_normalize(ridge_stacking_fit(V, y, K, Kc, labeled, center, tau)[0])


def select_tau(gain, budgets, taus=TAUS, rule_budgets=TAU_BUDGETS):
    """Selection of the penalty strength on the training set: the tau with the
    largest mean, over the budgets `rule_budgets`, of the median over data
    sources of the Sharpe difference against equal weights.
    gain: (sources, budgets, taus) differences; budgets: the budget of each
    column. Returns (selected tau, {tau: score})."""
    jj = [j for j, k in enumerate(budgets) if k in rule_budgets]
    sc = {t: float(np.mean([np.nanmedian(gain[:, j, i]) for j in jj])) for i, t in enumerate(taus)}
    return max(sc, key=sc.get), sc


# ---------------- the two groups of baselines ----------------
def tau_name(t):
    return "%g" % t


TRAINING_ACCURACY_CONTROLS = (["One-coin + training accuracy", "Training accuracy", "Training accuracy above chance"]
                              + ["Ridge stacking (training accuracy), tau = %s" % tau_name(t) for t in TAUS]
                              + ["Semi-supervised Dawid-Skene (one-coin start)", "Semi-supervised Dawid-Skene (training-accuracy start)"])
SKILL_PRIOR_CONTROLS = (["Log-odds of the posterior mean", "One-coin + skill prior", "Skill prior alone"]
                        + ["Ridge stacking (skill prior), tau = %s" % tau_name(t) for t in TAUS]
                        + ["Semi-supervised Dawid-Skene (posterior-mean start)"])


def training_accuracy_controls(V, y, K, Kc, kbar, labeled, m, kappa):
    """Weights of the baselines with training accuracy for one set of labeled
    items, a (len(TRAINING_ACCURACY_CONTROLS), p) array. m, kappa:
    beta_prior_from_training of the training tasks behind the prior of the task.

      One-coin + training accuracy    log-odds weights of beta_posterior_accuracy
      Training accuracy               proportional_weights (the same at every k)
      Training accuracy above chance  above_chance_weights (the same at every k)
      Ridge stacking                  centered at the log-odds of m, one row
                                      per tau of TAUS; the center at k = 0
      Semi-supervised Dawid-Skene     labeled items as known labels; EM started
                                      from the one-coin posterior of the
                                      smoothed accuracies (c_j + 1) / (n_j + 2),
                                      or of the Beta posterior accuracies. At
                                      k = 0 the first is Dawid-Skene itself
                                      and the second starts from m.
    """
    seq = np.asarray(labeled, int); k = len(seq); center = stacking_center(m, kbar)
    fixed = [proportional_weights(m), above_chance_weights(m, K)]
    if k == 0:
        z0 = np.zeros(len(center))
        return np.vstack([BL.accuracy_weights(beta_posterior_accuracy(m, kappa, z0, z0), kbar)] + fixed + [BL.clip_normalize(center)] * len(TAUS)
                         + [BL.dawid_skene_weights(V, Kc, seq, y, kbar), BL.dawid_skene_weights(V, Kc, seq, y, kbar, init_accuracy=m)])
    cc, nn = MT.correct_counts(V[seq], y[seq]); aP = beta_posterior_accuracy(m, kappa, cc, nn)
    return np.vstack([BL.accuracy_weights(aP, kbar)] + fixed + [ridge_stacking_weights(V, y, K, Kc, seq, center, t) for t in TAUS]
                     + [BL.dawid_skene_weights(V, Kc, seq, y, kbar, init_accuracy=(cc + 1.0) / (nn + 2.0)),
                        BL.dawid_skene_weights(V, Kc, seq, y, kbar, init_accuracy=aP)])


def skill_prior_controls(X, M, V, y, K, Kc, kbar, labeled, prior):
    """Weights of the baselines with the skill prior of JudgeFolio for one set
    of labeled items, a (len(SKILL_PRIOR_CONTROLS), p) array. X, M: returns and
    validity mask of the labeled items.

      Log-odds of the posterior mean  one-coin weights of alpha = mu + 1 / K-bar,
                                      mu the posterior mean of Eq. (8)
      One-coin + skill prior          Beta prior with mean alpha0
                                      (skill_prior_accuracy) worth
                                      skill_prior_items items
      Skill prior alone               log-odds weights of alpha0 (the same at
                                      every k)
      Ridge stacking                  centered at the log-odds of alpha0
      Semi-supervised Dawid-Skene     EM started from the one-coin posterior
                                      of alpha
    """
    seq = np.asarray(labeled, int); k = len(seq)
    a0 = skill_prior_accuracy(prior, kbar); n0 = skill_prior_items(a0, prior); center = stacking_center(a0, kbar); wp = BL.accuracy_weights(a0, kbar)
    if k == 0:
        return np.vstack([wp, wp, wp] + [BL.clip_normalize(center)] * len(TAUS) + [BL.dawid_skene_weights(V, Kc, seq, y, kbar, init_accuracy=a0)])
    aJ = np.clip(MT.posterior_mean(X, M, prior, kbar)["mu"] + 1.0 / kbar, CONST.ACC_CLIP, 1 - CONST.ACC_CLIP)
    cc, nn = MT.correct_counts(V[seq], y[seq])
    return np.vstack([BL.accuracy_weights(aJ, kbar), BL.accuracy_weights(beta_posterior_accuracy(a0, n0, cc, nn), kbar), wp]
                     + [ridge_stacking_weights(V, y, K, Kc, seq, center, t) for t in TAUS]
                     + [BL.dawid_skene_weights(V, Kc, seq, y, kbar, init_accuracy=aJ)])


CONTROLS = TRAINING_ACCURACY_CONTROLS + SKILL_PRIOR_CONTROLS


def control_weights(task, labeled, prior, m, kappa):
    """Weights of both groups of baselines for one task and one set of labeled
    items, a (len(CONTROLS), p) array. task: data.Task; prior: training prior
    of the task; m, kappa: beta_prior_from_training."""
    seq = np.asarray(labeled, int); K = np.asarray(task.K).astype(int)
    return np.vstack([training_accuracy_controls(task.V, task.y, K, task.Kc, task.kbar, seq, m, kappa),
                      skill_prior_controls(task.R[seq], task.M[seq], task.V, task.y, K, task.Kc, task.kbar, seq, prior)])
