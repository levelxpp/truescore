"""Honest numbers: always on students the model never saw."""
import numpy as np


def score(pred, truth, ref, boot=300, seed=0):
    mu, lo, hi = pred; r = np.sort(ref); pc = lambda v: np.searchsorted(r, v) / len(r) * 100
    corr = np.corrcoef(mu, truth)[0, 1]; rng = np.random.default_rng(seed); n = len(mu)
    b = [np.corrcoef(mu[i], truth[i])[0, 1] for i in (rng.integers(n, size=n) for _ in range(boot))]
    e = mu - truth; pe = np.abs(pc(mu) - pc(truth))
    return dict(match=round(float(corr), 4), match_low=round(float(np.quantile(b, .025)), 4), match_high=round(float(np.quantile(b, .975)), 4),
                avg_error=round(float(np.abs(e).mean()), 2), bias=round(float(e.mean()), 2), rank_error=round(float(pe.mean()), 2),
                in_range=round(float(((truth >= lo) & (truth <= hi)).mean() * 100), 1), spread=round(float(truth.std()), 1), students=n)


def holdout(exam, train_fn, share=0.3, stops=(5, 10, 15, 20, 30), max_test=3000, seed=0, **kw):
    """train on some students, test on the hidden rest"""
    from .train import marks
    p = np.random.default_rng(seed).permutation(exam.n); n = min(int(exam.n * share), max_test); te, tr = p[:n], p[n:]
    eng, model = train_fn(exam.students(tr), **kw); t = exam.students(te); y = t.score if t.score is not None else marks(t.right)
    stops = [s for s in stops if s <= (t.right >= 0).sum(1).min()]
    return {m: {k: score(v, y, eng.ref) for k, v in eng.run(t.right, stops, m).items()} for m in ("random", "adaptive")}, eng, model
