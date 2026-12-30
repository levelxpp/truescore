"""Learn how hard each question is and how well it separates students.

Chance of a right answer = c + (1 - c) / (1 + exp(-a (ability - b)))
* ability known (official subject scores): a penalised logistic fit per question
* ability unknown (a school's mock test): marginal maximum likelihood, EM on a grid of abilities
Weak priors keep questions with few answers sensible.
"""
import numpy as np
GRID = np.linspace(-4.5, 4.5, 31)
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))
PRIOR = dict(la=0.0, sa=0.5, sb=2.0, c0=0.12, nc=20.0)     # log a ~ N(0, .5), b ~ N(0, 2), c worth 20 answers


def _m_step(r, n, x, par, steps=12):
    """r right and n answers at each ability x (questions x points); one Newton-type fit for all questions."""
    la, b, lc = par.copy().T; P = PRIOR
    for _ in range(steps):
        a, c = np.exp(la)[:, None], sig(lc)[:, None]
        s = sig(a * (x - b[:, None])); p = np.clip(c + (1 - c) * s, 1e-5, 1 - 1e-5)
        g = (r - n * p) / (p * (1 - p)); w = n / (p * (1 - p)); ds = (1 - c) * s * (1 - s)
        D = np.stack([ds * a * (x - b[:, None]), -ds * a, c * (1 - c) * (1 - s)])          # d p / d (log a, b, logit c)
        G = np.einsum("kjq,jq->jk", D, g); H = np.einsum("kjq,ljq,jq->jkl", D, D, w)
        G[:, 0] -= (la - P["la"]) / P["sa"] ** 2; H[:, 0, 0] += 1 / P["sa"] ** 2
        G[:, 1] -= b / P["sb"] ** 2; H[:, 1, 1] += 1 / P["sb"] ** 2
        cc = c[:, 0]; G[:, 2] += P["nc"] * (P["c0"] - cc); H[:, 2, 2] += P["nc"] * cc * (1 - cc) + 1e-3
        d = np.clip(np.linalg.solve(H, G[..., None])[..., 0], -0.7, 0.7); la += d[:, 0]; b += d[:, 1]; lc += d[:, 2]
        la = np.clip(la, -2.5, 2.0); b = np.clip(b, -6, 6); lc = np.clip(lc, -5, 0)
        if np.abs(d).max() < 1e-3: break
    return np.stack([la, b, lc], 1)


def start(p_right):
    c = PRIOR["c0"]; q = np.clip((p_right - c) / (1 - c), 0.03, 0.97)
    return np.stack([np.zeros_like(q), -np.log(q / (1 - q)), np.full_like(q, np.log(c / (1 - c)))], 1)


def natural(par): return np.stack([np.exp(par[:, 0]), par[:, 1], sig(par[:, 2])], 1)


def fit_known(X, theta, bins=60):
    """theta: students x questions' own subject ability, standardised; answers are first grouped by ability"""
    J = X.shape[1]; r = np.zeros((J, bins)); n = np.zeros((J, bins)); x = np.zeros((J, bins))
    for j in range(J):
        s = X[:, j] >= 0; t = theta[s, j]; e = np.unique(np.quantile(t, np.linspace(0, 1, min(bins, max(4, s.sum() // 8)) + 1)))
        k = np.clip(np.searchsorted(e, t, side="right") - 1, 0, len(e) - 2); m = len(e) - 1
        n[j, :m] = np.bincount(k, minlength=m); r[j, :m] = np.bincount(k, X[s, j], minlength=m)
        x[j, :m] = np.bincount(k, t, minlength=m) / np.maximum(n[j, :m], 1)
    return natural(_m_step(r, n, x, start(r.sum(1) / np.maximum(n.sum(1), 1)), 40))


def fit_unknown(X, iters=60, tol=2e-3):
    """one subject; returns question numbers and each student's ability distribution over GRID"""
    R = (X == 1).astype(np.float32); W = (X == 0).astype(np.float32)
    par = start(R.sum(0) / np.maximum((X >= 0).sum(0), 1)); prior = np.exp(-GRID ** 2 / 2); prior /= prior.sum()
    for it in range(iters):
        a, b, c = natural(par).T; p = np.clip(c[:, None] + (1 - c[:, None]) * sig(a[:, None] * (GRID - b[:, None])), 1e-5, 1 - 1e-5)
        L = R @ np.log(p) + W @ np.log(1 - p) + np.log(prior); L = np.exp(L - L.max(1, keepdims=True)); L /= L.sum(1, keepdims=True)
        r = R.T @ L; n = r + W.T @ L; new = _m_step(r, n, GRID[None], par, 3); d = np.abs(new - par)[:, :2].max(); par = new
        if d < tol: break
    return natural(par), L


def chance(par, theta):
    """students x questions; theta already picked per question's subject"""
    a, b, c = par.T
    return np.clip(c + (1 - c) * sig(a * (theta - b)), 0.005, 0.995)
