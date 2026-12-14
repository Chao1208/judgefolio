"""Baselines of Section 4.1: equal weights, one-coin (unsupervised one-coin at
k = 0), best single judge, and Dawid-Skene.

Every function is pure. V is an (n, p) matrix of votes (position of the voted
label in the label list of the task, -1 = no valid vote), Kc the number of
labels of the task, kbar the effective number of candidate labels K-bar.
"""
import numpy as np

from .methods import feasible_classes

ACC_EPS = 1e-3


def equal_weights(p):
    """Equal weights 1/p (the unweighted majority vote)."""
    return np.ones(p) / p


def clip_normalize(x):
    """Set negative entries to 0 and normalize; equal weights if all are 0."""
    w = np.clip(np.asarray(x, float), 0, None); s = w.sum()
    return w / s if s > 1e-12 else np.ones(len(w)) / len(w)


def log_odds(acc_a, acc_b, K):
    """One-coin vote weight log((K - 1) a / b), with a and b the accuracy and
    its complement (or the two parameters of a Beta posterior)."""
    return np.log(max(float(K) - 1.0, 1e-12) * np.asarray(acc_a, float) / np.asarray(acc_b, float))


# ---------------- one-coin (Section 4.1) ----------------
def onecoin_weights(cc, nn, kbar, a0=1.0, b0=1.0):
    """One-coin weights of Section 4.1: w_j proportional to
    max(log((K-bar - 1) a_j / (1 - a_j)), 0) with a_j = (c_j + 1) / (n_j + 2),
    where c_j and n_j are the correct and valid votes on the labeled items."""
    cc = np.asarray(cc, float); nn = np.asarray(nn, float)
    return clip_normalize(log_odds(cc + a0, nn - cc + b0, kbar))


def accuracy_weights(acc, kbar, eps=ACC_EPS):
    """Log-odds weights from estimated accuracies (clipped to [eps, 1 - eps])."""
    a = np.clip(np.asarray(acc, float), eps, 1 - eps)
    return clip_normalize(log_odds(a, 1 - a, kbar))


# ---------------- unsupervised one-coin at k = 0 (Li and Yu, 2014) ----------------
def onehot_votes(V, Kc):
    """(n, p, Kc) one-hot votes (all zeros for a missing vote) and the (n, p) validity mask."""
    V = np.asarray(V)
    O = (V[:, :, None] == np.arange(Kc)[None, None, :]).astype(float)
    return O, (V >= 0).astype(float)


def _class_mask(Ki, n, Kc):
    if Ki is None:
        return np.ones((n, int(Kc)), bool)
    return np.arange(int(Kc))[None, :] < np.asarray(Ki, int)[:, None]


def weighted_vote_credit(V, Kc, nu, Ki=None):
    """(n, Kc) label credit of the weighted majority vote with vote weights nu:
    the labels with the highest score share one unit of credit. With Ki given,
    item i can only take the labels c < K_i."""
    O, _ = onehot_votes(V, Kc)
    sc = np.einsum("ijc,j->ic", O, np.asarray(nu, float))
    cm = _class_mask(Ki, len(sc), Kc); sc = np.where(cm, sc, -np.inf)
    tie = np.isclose(sc, sc.max(1, keepdims=True), rtol=0, atol=1e-12) & cm
    return tie / tie.sum(1, keepdims=True)


def _credit_accuracy(V, Tc):
    V = np.asarray(V); n, p = V.shape; out = np.full(p, np.nan)
    for i in range(p):
        m = V[:, i] >= 0
        if m.any():
            out[i] = float(Tc[np.where(m)[0], V[m, i]].mean())
    return out


def iterative_weighted_majority(V, Kc, L, Ki=None, s_max=50, tol=1e-12):
    """Iterative weighted majority voting, Algorithm 1 of Li and Yu (2014):
    start from the majority vote, estimate the accuracy a_j of each judge
    against the current labels, set the vote weights to L a_j - 1, and repeat
    until the accuracies stop changing (at most s_max rounds). Tied labels
    share the credit. Returns the estimated accuracies (nan for a judge
    without valid votes)."""
    p = np.asarray(V).shape[1]; nu = np.ones(p); a = None
    for _ in range(1, int(s_max) + 1):
        Tc = weighted_vote_credit(V, Kc, nu, Ki); a_new = _credit_accuracy(V, Tc)
        nu = float(L) * np.asarray(a_new, float) - 1.0
        nu = np.where(np.isfinite(nu), nu, 0.0)
        if a is not None and np.nanmax(np.abs(a_new - a)) <= tol:
            a = a_new; break
        a = a_new
    return a


def unsupervised_onecoin_weights(V, Kc, kbar, Ki=None):
    """Unsupervised one-coin, used at k = 0 (Section 4.1): accuracies from
    iterative weighted majority voting on the votes of all items of the task,
    turned into log-odds weights. A judge without valid votes gets weight 0."""
    a = iterative_weighted_majority(V, Kc, kbar, Ki)
    a = np.asarray(a, float); a = np.where(np.isfinite(a), a, 1.0 / float(kbar))
    return accuracy_weights(a, kbar)


# ---------------- best single judge ----------------
def best_single_judge_weights(cc, nn, u):
    """All weight on the judge with the highest accuracy c_j / n_j on the
    labeled items (a judge without valid votes ranks last). Ties are broken by
    the random keys u (smaller first). Not defined at k = 0."""
    return top_m_weights(cc, nn, 1, u)


def top_m_weights(cc, nn, m, u):
    """Equal weights on the m judges with the highest labeled-item accuracy;
    ties are broken by the random keys u (smaller first)."""
    cc = np.asarray(cc, float); nn = np.asarray(nn, float); p = len(cc)
    acc = np.where(nn > 0, cc / np.maximum(nn, 1), -np.inf)
    m = int(min(max(m, 1), p))
    order = np.lexsort((np.asarray(u, float), -acc))
    w = np.zeros(p); w[order[:m]] = 1.0 / m
    return w


# ---------------- Dawid-Skene ----------------
def onecoin_posterior(V, Kc, acc, eps=ACC_EPS):
    """Class posterior of each item under the one-coin model with judge
    accuracies `acc` (clipped to [eps, 1 - eps]) and a uniform class prior:
    q_ic proportional to exp(sum_j 1[V_ij = c] log((Kc - 1) a_j / (1 - a_j)))."""
    a = np.clip(np.asarray(acc, float), eps, 1 - eps); lw = np.log(max(int(Kc) - 1, 1e-12) * a / (1 - a))
    O, _ = onehot_votes(np.asarray(V), int(Kc)); L = np.einsum("ijc,j->ic", O, lw)
    L -= L.max(1, keepdims=True); q = np.exp(L)
    return q / q.sum(1, keepdims=True)


def dawid_skene_em(V, Kc, fix_idx=(), fix_y=(), part_idx=(), part_mask=None, smooth=1.0, n_iter=100, tol=1e-6, q0=None):
    """EM for the Dawid-Skene model (Dawid and Skene, 1979) on all items of a
    task, with full confusion matrices and Dirichlet pseudo-counts `smooth`.
    The posterior of the items fix_idx is clamped to their labels fix_y; the
    posterior of the items part_idx is restricted to the classes of part_mask.
    Initialization: the soft majority vote, or the (n, Kc) posterior q0 when it
    is given. At most n_iter rounds; stops when the largest change of a
    posterior is below tol.
    Returns (posterior q, confusion matrices theta, class shares pi, rounds)."""
    Kc = int(Kc); O, _ = onehot_votes(V, Kc); n, p, _ = O.shape; O2 = O.reshape(n, p * Kc).astype(float)
    fi = np.asarray(fix_idx, int); fc = np.asarray(fix_y, int); pi_ = np.asarray(part_idx, int)
    pm = None if not len(pi_) else np.asarray(part_mask, float)

    def clamp(q):
        if len(fi):
            q[fi] = 0; q[fi, fc] = 1
        if pm is not None:
            x = q[pi_] * pm; q[pi_] = x / x.sum(1, keepdims=True)
        return q
    if q0 is None:
        q = O.sum(1) + 1e-2; q = q / q.sum(1, keepdims=True)
    else:
        q = np.array(q0, float, copy=True)
    q = clamp(q); it = 0; theta = pi = None
    for it in range(1, n_iter + 1):
        num = (q.T @ O2).reshape(Kc, p, Kc).transpose(1, 0, 2) + smooth
        theta = num / num.sum(2, keepdims=True)
        pi = (q.sum(0) + smooth) / (q.shape[0] + smooth * Kc)
        lq = np.log(pi)[None, :] + O2 @ np.log(theta).transpose(0, 2, 1).reshape(p * Kc, Kc)
        lq -= lq.max(1, keepdims=True); qn = np.exp(lq); qn /= qn.sum(1, keepdims=True); qn = clamp(qn)
        dq = float(np.abs(qn - q).max()); q = qn
        if dq < tol:
            break
    return q, theta, pi, it


def dawid_skene_weights(V, Kc, labeled, y, kbar, init_accuracy=None):
    """Dawid-Skene baseline (Section 4.1): EM on the votes of all items of the
    task with the labeled items treated as known labels; the fitted accuracy
    of judge j is sum_c pi_c theta_j(c, c), and the weights are its log-odds.
    labeled: indices of the labeled items; y: (n,) class labels (only
    y[labeled] is read; a labeled item of unknown class, y = -1, is restricted
    to its feasible classes). With `init_accuracy` (one accuracy per judge) the
    EM starts from the one-coin posterior of these accuracies instead of the
    soft majority vote (the semi-supervised variants of Appendix C.4)."""
    V = np.asarray(V); rv = np.asarray(labeled, int); y = np.asarray(y)
    lab = rv[y[rv] >= 0] if len(rv) else rv; un = rv[y[rv] < 0] if len(rv) else rv
    q0 = None if init_accuracy is None else onecoin_posterior(V, Kc, init_accuracy)
    _, th, pid, _ = dawid_skene_em(V, Kc, lab, y[lab], un, feasible_classes(V[un], Kc) if len(un) else None, q0=q0)
    acc = np.einsum("c,jc->j", np.asarray(pid, float), np.diagonal(np.asarray(th, float), axis1=1, axis2=2))
    return accuracy_weights(acc, kbar)
