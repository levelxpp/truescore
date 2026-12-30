"""The test itself: which question next, and what the answers say about the full score.

The engine holds a few thousand model students ("particles") with known subject abilities and full scores.
Each answer makes the model students who would have answered that way count more. The prediction is their
weighted mean score, the range their weighted spread. The next question is the one expected to shrink
that spread most.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Engine:
    P: np.ndarray            # particles x questions, chance of a right answer
    y: np.ndarray            # particles, full score
    area: np.ndarray         # subject of each question
    ref: np.ndarray          # sorted scores of real students, for the rank
    extra_sd: float = 0.0    # score noise that ability cannot explain
    range_scale: float = 1.0 # fitted on training students so that the 80% range is honest

    def __post_init__(self):
        self.P = self.P.astype(np.float32); self.lp = np.log(self.P).T.copy(); self.lq = np.log1p(-self.P).T.copy(); self.y = self.y.astype(np.float32)

    def percentile(self, v): return np.searchsorted(self.ref, v) / len(self.ref) * 100

    @staticmethod
    def weights(lw):
        w = np.exp(lw - lw.max(1, keepdims=True)); return w / w.sum(1, keepdims=True)

    def gain(self, w):
        """expected drop in score variance for every question (students x questions)"""
        yc = self.y - self.y.mean(); p = w @ self.P; a = (w * yc) @ self.P; m = (w @ yc)[:, None]
        return a * a / p + (m - a) ** 2 / (1 - p) - m * m

    def summary(self, w, level=0.8):
        mu = w @ self.y; sd = np.sqrt(np.maximum(w @ (self.y ** 2) - mu ** 2, 0) + self.extra_sd ** 2)
        z = {0.8: 1.2816, 0.9: 1.6449}[level] * self.range_scale; return mu, mu - z * sd, mu + z * sd

    def run(self, X, stops=(20,), pick="adaptive", top=1, seed=0, allowed=None, return_path=False):
        """give the test to many real students at once; X holds their true answers, -1 = question not available"""
        T, J = X.shape; rng = np.random.default_rng(seed); lw = np.zeros((T, len(self.y)), np.float32); free = X >= 0
        if allowed is not None: free = free & allowed
        out, path = {}, []
        for k in range(1, max(stops) + 1):
            w = self.weights(lw)
            if pick == "adaptive":
                g = np.where(free, self.gain(w), -np.inf)
                if top == 1: q = g.argmax(1)
                else:                                  # choose among the best few so the same questions do not leak
                    c = np.argpartition(-g, top, axis=1)[:, :top]; q = c[np.arange(T), rng.integers(top, size=T)]
                    q = np.where(np.isfinite(g[np.arange(T), q]), q, g.argmax(1))
            elif pick == "random": q = np.where(free, rng.random((T, J)), -1).argmax(1)
            else: q = np.full(T, pick[k - 1])
            has = free[np.arange(T), q]; free[np.arange(T), q] = False; path.append(q); r = X[np.arange(T), q] == 1
            for s in range(0, T, 256):
                i = slice(s, s + 256); lw[i] += np.where(r[i, None], self.lp[q[i]], self.lq[q[i]]) * has[i, None]
            if k in stops: out[k] = self.summary(self.weights(lw))
        return (out, np.array(path).T) if return_path else out
