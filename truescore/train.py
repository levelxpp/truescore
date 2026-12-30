"""One call from an exam to a ready test: `train(exam)`. Works with or without official scores."""
import numpy as np
from .calibrate import GRID, chance, fit_known, fit_unknown
from .engine import Engine
from .exam import Exam

NODES, NW = np.polynomial.hermite_e.hermegauss(7); NW = NW / NW.sum()


def marks(X): s = X >= 0; return 100 * (X == 1).sum(1) / np.maximum(s.sum(1), 1)


def train(exam: Exam, particles=8000, seed=0, use_ability=True, fit_range=True):
    """returns (engine, model); model is a plain dict: question numbers, model students, score reference"""
    rng = np.random.default_rng(seed); A = len(exam.area_names); X = exam.right
    if use_ability and exam.ability is not None:
        mu, sd = exam.ability.mean(0), exam.ability.std(0); Z = (exam.ability - mu) / sd
        par = fit_known(X, Z[:, exam.area]); pick = rng.choice(exam.n, particles, replace=exam.n < particles); th = Z[pick]
        if exam.n < 4 * particles: th = th + rng.normal(0, 0.15, th.shape)          # smooth a small group
        B = np.c_[np.ones(len(Z)), Z]; w = np.linalg.lstsq(B, exam.score, rcond=None)[0]
        y, extra = np.c_[np.ones(len(th)), th] @ w, float((exam.score - B @ w).std())
    else:
        par = np.zeros((X.shape[1], 3)); mean = np.zeros((exam.n, A)); var = np.ones((exam.n, A))
        for k in range(A):
            m = exam.area == k; par[m], L = fit_unknown(X[:, m]); mean[:, k] = L @ GRID; var[:, k] = L @ GRID ** 2 - mean[:, k] ** 2
        E, V, m0, S = join_subjects(mean, var); th = rng.multivariate_normal(m0, S, particles); y, extra = _score_link(exam, par, th, E, V)
    ref = np.sort(exam.score if exam.score is not None else marks(X))
    eng = Engine(chance(par, th[:, exam.area]), y, exam.area, ref, extra)
    if fit_range: eng.range_scale = _range_scale(eng, exam, rng)
    model = dict(name=exam.name, areas=exam.area_names, items=[str(i) for i in exam.items], area=exam.area, par=par, students=exam.n, extra_sd=extra,
                 range_scale=eng.range_scale, unit="score" if exam.score is not None else "% right", theta=th, y=y, ref=ref)
    return eng, model


def join_subjects(mean, var, iters=40):
    """Subjects are fitted one at a time; here they inform each other. Also covers students who never got a subject.
    Each subject's evidence is treated as a normal curve and the joint spread is learnt by EM."""
    n, A = mean.shape; prec = np.maximum(1 / np.clip(var, 1e-3, None) - 1, 0); lin = np.where(prec > 1e-6, mean / np.clip(var, 1e-3, None), 0)
    m0, S = np.zeros(A), np.eye(A) * .6 + .4
    for _ in range(iters):
        Si = np.linalg.inv(S); V = np.linalg.inv(Si[None] + prec[:, :, None] * np.eye(A)); E = np.einsum("nij,nj->ni", V, lin + Si @ m0)
        m0 = E.mean(0); D = E - m0; S = D.T @ D / n + V.mean(0) + 1e-6 * np.eye(A)
    return E, V, m0, S


def _score_link(exam, par, th, E, V):
    """Full score of every model student and the score noise left over.
    No official score: expected share right on the whole paper. Otherwise a line fitted on real students, either in
    ability (scaled scores) or in expected marks per subject (plain marks), whichever explains the scores better."""
    A = E.shape[1]; share = np.array([(exam.area == k).mean() for k in range(A)]); at = lambda t, k: 100 * chance(par[exam.area == k], t[..., None]).mean(-1)
    M = np.stack([at(th[:, k], k) for k in range(A)], 1)
    if exam.score is None:
        P = chance(par, th[:, exam.area]); return M @ share, float(100 * np.sqrt((P * (1 - P)).mean() / P.shape[1]))
    sd = np.sqrt(np.einsum("nii->ni", V)); Q = np.stack([at(E[:, [k]] + sd[:, [k]] * NODES, k) for k in range(A)], 1)
    EM = Q @ NW; VM = Q ** 2 @ NW - EM ** 2; best = None
    for train_x, spread, new_x in ((E, lambda w: np.einsum("i,nij,j->n", w, V, w), th), (EM, lambda w: VM @ w ** 2, M)):
        c = train_x.mean(0); s = train_x.std(0) + 1e-9; B = np.c_[np.ones(len(E)), (train_x - c) / s]
        w = np.linalg.solve(B.T @ B + np.diag([0] + [1e-3 * len(E)] * A), B.T @ exam.score); res = np.var(exam.score - B @ w)
        if best is None or res < best[0]: best = (res, np.c_[np.ones(len(th)), (new_x - c) / s] @ w, float(np.sqrt(max(res - spread(w[1:] / s).mean(), 0))))
    return best[1], best[2]


def _range_scale(eng, exam, rng, n=600, stop=20):
    """stretch or shrink the printed range so that it holds the true score 80 times in 100"""
    i = rng.choice(exam.n, min(n, exam.n), replace=False); X = exam.right[i]; t = exam.score[i] if exam.score is not None else marks(X)
    k = int(min(stop, (X >= 0).sum(1).min())); mu, lo, hi = eng.run(X, (k,))[k]
    return float(np.clip(np.quantile(np.abs(t - mu) / np.maximum((hi - lo) / 2, 1e-6), .8), .6, 1.8))
