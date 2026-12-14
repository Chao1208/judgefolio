"""MinCq on tasks with two labels (Appendix C.11).

MinCq (Laviolette, Marchand, and Roy, 2011, Program 1; Germain et al., 2015)
minimizes the second moment of the weighted vote margin with its first moment
fixed at a margin level mu. A judge is a voter f_j in {-1, +1} (0 for a
missing vote), every judge is paired with its complement, and the signed
weight of a judge lies in [-1/p, 1/p]. In terms of the signed weights w the
program is

    min_w  w' S w   s.t.  m' w = mu,  |w_j| <= 1/p,

with m_j the mean of y f_j over the labeled items (first moment, needs the
labels) and S_ij the mean of f_i f_j (second moment, needs no labels). MinCq
takes S from the k labeled items; the transductive version (their Program 2)
takes S from all items of the task. The margin level is chosen by
cross-validation among 15 values spaced logarithmically from 1e-4 to 1.

Points that the papers leave open, as fixed in Appendix C.11:
  1. A missing vote counts as an abstention (f = 0).
  2. S is singular when k < p and the minimizer is then not unique; RIDGE
     times the squared norm of w is added to the objective at every k.
  3. Cross-validation uses 5 folds, assigned in turn along the order in which
     the items were labeled, and is leave-one-out for 2 <= k < 5. At k = 1,
     or when no candidate is feasible in every fold, the margin level is the
     smallest candidate. Ties go to the smaller level.
  4. A selected level above its largest feasible value on the labeled items
     is set to that value.
  5. When every judge has a zero mean margin on the labeled items, no
     positive level is feasible and the weights are equal.
With signed weights the return of an item is divided by the sum of the
absolute weights of its valid votes; for nonnegative weights this is Eq. (1).

Every function is pure: it does arithmetic on arrays and neither reads files
nor prints.
"""
import numpy as np

RIDGE = 1e-6                                          # coefficient of ||w||^2 in the objective
TIE = 1e-7                                            # tolerance of a tied vote (weights normalized to sum |w| = 1)
LEVELS = 1e-4 * 10.0 ** (4.0 * np.arange(15) / 14.0)  # the 15 candidate margin levels
FRACTIONS = (0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)   # fixed fractions of the largest feasible level (variant of Appendix C.11)
N_FOLDS = 5


# ---------------- votes, labels, moments ----------------
def signed_votes(V):
    """Votes {0, 1} (-1 = missing) of a task with two labels -> f in {-1, +1} (0 = missing)."""
    V = np.asarray(V); return np.where(V < 0, 0.0, 2.0 * V - 1.0)


def signed_labels(y):
    """Class labels {0, 1} -> +-1; an item of unknown class (y < 0) -> 0."""
    y = np.asarray(y); return np.where(y < 0, 0.0, 2.0 * y - 1.0)


def margins(R, M):
    """Margins y f in {-1, 0, +1} of each judge on each item, from the excess
    returns R (+1/2 correct, -1/2 wrong) and the validity mask M."""
    return np.where(np.asarray(M) > 0, np.sign(np.asarray(R, float)), 0.0)


def first_moment(G):
    """m_j: mean margin of judge j on the labeled items. G: (k, p) margins."""
    return np.asarray(G, float).mean(0)


def second_moment(F):
    """S_ij: mean of f_i f_j over the items. F: (n, p) signed votes."""
    F = np.asarray(F, float); return F.T @ F / len(F)


def largest_level(m):
    """Largest feasible margin level, (1/p) sum_j |m_j|."""
    return float(np.abs(np.asarray(m, float)).mean())


# ---------------- the quadratic program ----------------
def solution_path(S, a, mu_stop=None, ridge=RIDGE):
    """Solutions of  min w'(S + ridge I)w  s.t. a'w = mu, |w_j| <= 1/p  as mu
    grows from 0 to its largest feasible value: the path is piecewise linear
    and is followed with a parametric active-set method.
    Returns (levels, W, ok): the breakpoints (increasing, starting at 0), the
    solutions at the breakpoints, and whether the path reached
    min(mu_stop, largest level)."""
    a = np.asarray(a, float); p = len(a); c = 1.0 / p; H = np.asarray(S, float) + ridge * np.eye(p); top = c * np.abs(a).sum()
    stop = top if mu_stop is None else min(float(mu_stop), top)
    mus = [0.0]; Ws = [np.zeros(p)]; s = np.zeros(p); mu0 = 0.0; w = np.zeros(p)
    if top <= 0:
        return np.array(mus), np.array(Ws), True
    for _ in range(40 * p):
        if mu0 >= stop * (1 - 1e-12):
            return np.array(mus), np.array(Ws), True
        Fm = s == 0; Bm = ~Fm; wB = s[Bm] * c; aF = a[Fm]; den = 0.0
        if Fm.any():
            try:
                sol = np.linalg.solve(H[np.ix_(Fm, Fm)], np.column_stack([aF, H[np.ix_(Fm, Bm)] @ wB]))
            except np.linalg.LinAlgError:
                break
            u, v = sol[:, 0], sol[:, 1]; den = float(aF @ u)
        if den <= 1e-14:
            # no free component, or a = 0 on the free components: w stays at a corner while the multiplier grows,
            # until a component at the bound opposite to the sign of a_j is released
            opp = Bm & (s * a < 0)
            if not opp.any():
                break
            g = H @ w; io = np.flatnonzero(opp); s[io[int(np.argmin(g[io] / a[io]))]] = 0.0
            continue
        l1 = 1.0 / den; l0 = (float(aF @ v) - float(a[Bm] @ wB)) / den          # multiplier l0 + l1 mu
        wF0 = l0 * u - v; dwF = l1 * u                                             # free components wF0 + dwF mu
        with np.errstate(divide="ignore", invalid="ignore"):
            tF = np.where(dwF > 0, (c - wF0) / dwF, np.where(dwF < 0, (-c - wF0) / dwF, np.inf))      # a free component reaches a bound
            if Bm.any():
                g0 = H[np.ix_(Bm, Fm)] @ wF0 + H[np.ix_(Bm, Bm)] @ wB - l0 * a[Bm]; dg = H[np.ix_(Bm, Fm)] @ dwF - l1 * a[Bm]
                h0, dh = s[Bm] * g0, s[Bm] * dg
                tB = np.where(dh > 0, -h0 / dh, np.inf)                           # a bound component is released
            else:
                tB = np.zeros(0)
        tF = np.where(np.isfinite(tF), np.maximum(tF, mu0), np.inf); tB = np.where(np.isfinite(tB), np.maximum(tB, mu0), np.inf)
        iF = int(np.argmin(tF)); iB = int(np.argmin(tB)) if len(tB) else -1
        t1 = min(tF[iF], tB[iB] if iB >= 0 else np.inf, top)
        w = np.zeros(p); w[Bm] = wB; w[Fm] = np.clip(wF0 + dwF * t1, -c, c)
        if t1 > mu0:
            mus.append(float(t1)); Ws.append(w.copy())
        mu0 = float(t1)
        if mu0 >= top * (1 - 1e-12):
            return np.array(mus), np.array(Ws), True
        if iB >= 0 and tB[iB] <= tF[iF]:
            s[np.flatnonzero(Bm)[iB]] = 0.0
        else:
            j = np.flatnonzero(Fm)[iF]; s[j] = 1.0 if dwF[iF] > 0 else -1.0
    return np.array(mus), np.array(Ws), mu0 >= stop * (1 - 1e-9)


def path_at(levels, W, mu):
    """Solutions of a path at the levels mu (linear interpolation); nan beyond
    the end of the path. Returns (len(mu), p)."""
    mu = np.atleast_1d(np.asarray(mu, float)); out = np.full((len(mu), W.shape[1]), np.nan); ok = mu <= levels[-1] * (1 + 1e-12)
    if ok.any():
        x = np.minimum(mu[ok], levels[-1]); i = np.clip(np.searchsorted(levels, x, side="right") - 1, 0, max(len(levels) - 2, 0))
        if len(levels) == 1:
            out[ok] = W[0]
        else:
            t = (x - levels[i]) / (levels[i + 1] - levels[i]); out[ok] = W[i] + t[:, None] * (W[i + 1] - W[i])
    return out


def solve_direct(S, a, mu, ridge=RIDGE):
    """The same program at one level mu, solved with SLSQP from a feasible
    point; used when the path fails. None if mu is not feasible."""
    from scipy.optimize import minimize
    a = np.asarray(a, float); p = len(a); c = 1.0 / p; H = np.asarray(S, float) + ridge * np.eye(p); top = c * np.abs(a).sum()
    if top <= 0 or mu > top * (1 + 1e-12):
        return None
    mu = min(mu, top); x0 = mu / top * c * np.sign(a)
    r = minimize(lambda w: w @ H @ w, x0, jac=lambda w: 2 * H @ w, method="SLSQP", bounds=[(-c, c)] * p,
                 constraints=[dict(type="eq", fun=lambda w: a @ w - mu, jac=lambda w: a)], options=dict(maxiter=500, ftol=1e-16))
    return r.x


def weights_at(S, a, levels, ridge=RIDGE):
    """MinCq weights (len(levels), p) at each margin level; nan for a level
    that is not feasible. Returns (W, whether the direct solver was used)."""
    levels = np.atleast_1d(np.asarray(levels, float)); top = largest_level(a); feas = levels <= top * (1 + 1e-12)
    if not feas.any():
        return np.full((len(levels), len(a)), np.nan), False
    bm, bw, ok = solution_path(S, a, float(levels[feas].max()), ridge)
    if ok:
        W = path_at(bm, bw, np.where(feas, levels, np.nan)); W[~feas] = np.nan
        return W, False
    W = np.full((len(levels), len(a)), np.nan)
    for i in np.flatnonzero(feas):
        W[i] = solve_direct(S, a, float(levels[i]), ridge)
    return W, True


# ---------------- choice of the margin level ----------------
def folds(k, n_folds=N_FOLDS):
    """Fold of each labeled item: item t goes to fold t mod min(n_folds, k)."""
    return np.arange(k) % min(n_folds, k)


def vote_errors(W, G):
    """Number of items each weight vector gets wrong (a tie counts one half).
    W: (C, p); G: (n, p) margins. The weights are normalized to sum |w| = 1."""
    W = np.atleast_2d(np.asarray(W, float)); sc = np.asarray(G, float) @ (W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-300)).T
    return ((sc < -TIE) + 0.5 * (np.abs(sc) <= TIE)).sum(0)


def cross_validated_level(G, F, S_all=None, levels=LEVELS, n_folds=N_FOLDS, ridge=RIDGE):
    """Margin level chosen by cross-validation on the labeled items. G: (k, p)
    margins, F: (k, p) signed votes of the labeled items; S_all given = the
    transductive version (the second moment of every fold is S_all).
    Returns (level, mean validation error of each candidate); a candidate
    that is infeasible in some fold does not take part (nan); the level is
    None when k < 2 or no candidate takes part."""
    G = np.asarray(G, float); F = np.asarray(F, float); k = len(G); levels = np.asarray(levels, float); risk = np.zeros(len(levels)); ok = np.ones(len(levels), bool)
    if k < 2:
        return None, np.full(len(levels), np.nan)
    fold = folds(k, n_folds)
    for f in range(int(fold.max()) + 1):
        tr = fold != f
        W, _ = weights_at(second_moment(F[tr]) if S_all is None else S_all, first_moment(G[tr]), levels, ridge); feas = np.isfinite(W).all(1); ok &= feas
        risk += vote_errors(np.where(feas[:, None], W, 0.0), G[~tr])
    risk = np.where(ok, risk / k, np.nan)
    return (float(levels[int(np.nanargmin(risk))]) if ok.any() else None), risk


def mincq_weights(G, F, S_all=None, levels=LEVELS, n_folds=N_FOLDS, ridge=RIDGE):
    """Weights of MinCq (S_all = None) or of the transductive version (S_all =
    second moment of all items of the task): the margin level is chosen by
    cross-validation and the program is then solved on all labeled items.
    Returns (signed weights, info) with info = dict(level, largest_level,
    how: 'cv', 'smallest' (no cross-validation possible), or 'equal' (no
    feasible level, equal weights), clipped, direct)."""
    G = np.asarray(G, float); F = np.asarray(F, float); p = G.shape[1]; m = first_moment(G); top = largest_level(m)
    if top <= 0:
        return np.ones(p) / p, dict(level=np.nan, largest_level=0.0, how="equal", clipped=False, direct=False)
    mu, _ = cross_validated_level(G, F, S_all, levels, n_folds, ridge); how = "cv" if mu is not None else "smallest"
    mu = float(np.min(levels)) if mu is None else mu; clipped = mu > top; mu = min(mu, top)
    W, direct = weights_at(second_moment(F) if S_all is None else S_all, m, [mu], ridge)
    return W[0], dict(level=mu, largest_level=top, how=how, clipped=bool(clipped), direct=bool(direct))


def mincq_fraction_weights(G, F, fractions=FRACTIONS, ridge=RIDGE):
    """MinCq with the margin level at fixed fractions of its largest feasible
    value: (len(fractions), p) signed weights; equal weights when no level is
    feasible."""
    G = np.asarray(G, float); p = G.shape[1]; m = first_moment(G); top = largest_level(m)
    if top <= 0:
        return np.ones((len(fractions), p)) / p
    return weights_at(second_moment(F), m, top * np.asarray(fractions, float), ridge)[0]


# ---------------- evaluation of signed weights ----------------
def signed_sharpe(W, R, M):
    """Sharpe ratio of signed weights: the return of item i is
    sum_j w_j R_ij / sum_j |w_j| M_ij, and the ratio is the mean over the
    population standard deviation across the items with a valid vote of a
    judge with nonzero weight. For nonnegative weights this is metrics.sharpe.
    W: (C, p). nan when the standard deviation is 0."""
    W = np.atleast_2d(np.asarray(W, float)); Mf = (np.asarray(M) > 0).astype(float); avail = Mf @ np.abs(W).T; num = np.asarray(R, float) @ W.T
    okm = avail > 0; r = np.where(okm, num / np.where(okm, avail, 1), 0.0); n = okm.sum(0); m = r.sum(0) / np.maximum(n, 1)
    sd = np.sqrt((okm * (r - m) ** 2).sum(0) / np.maximum(n, 1))
    return np.where(sd > 0, m / np.where(sd > 0, sd, 1), np.nan)


def signed_accuracy(W, F, y_signed):
    """Accuracy of the signed weighted vote: the sign of sum_j w_j f_ij against
    the label; a tie counts one half; an item on which no judge with nonzero
    weight has a valid vote counts as an error; only items of known class
    (y_signed != 0) count. nan if there is none."""
    W = np.atleast_2d(np.asarray(W, float)); y_signed = np.asarray(y_signed, float); keep = y_signed != 0
    if not keep.any():
        return np.full(len(W), np.nan)
    Fk = np.asarray(F, float)[keep]; Wn = W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-300); sc = (Fk * y_signed[keep][:, None]) @ Wn.T
    voted = (np.abs(Fk) @ np.abs(Wn).T) > 0
    return np.where(voted, (sc > TIE) + 0.5 * (np.abs(sc) <= TIE), 0.0).mean(0)
