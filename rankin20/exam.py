"""One format for every exam.

right   students x questions, int8: 1 right, 0 wrong, -1 this student did not get the question
area    subject number of each question
ability students x subjects, optional: official subject scores (ENEM, PISA)
score   students, optional: the official total that should be predicted
A school's own mock test needs only the answers: `load_csv` reads one plain table.
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np, pandas as pd


@dataclass
class Exam:
    right: np.ndarray
    items: list
    area: np.ndarray
    area_names: list
    ability: np.ndarray | None = None
    score: np.ndarray | None = None
    official: np.ndarray | None = None          # questions x 3, published a, b, c
    name: str = "exam"
    notes: list = field(default_factory=list)

    @property
    def n(self): return len(self.right)

    def students(self, idx):
        pick = lambda v: None if v is None else v[idx]
        return Exam(self.right[idx], self.items, self.area, self.area_names, pick(self.ability), pick(self.score), self.official, self.name)


def load_enem(folder, n=None, seed=0):
    folder = Path(folder); z = np.load(folder / "right.npz"); it = pd.read_csv(folder / "items.csv")
    Y = np.load(folder / "scores.npy"); J = int(z["n_items"])
    r, s = z["right"], z["seen"]
    if n and n < len(Y):
        pick = np.sort(np.random.default_rng(seed).choice(len(Y), n, replace=False)); r, s, Y = r[pick], s[pick], Y[pick]
        order = np.random.default_rng(seed + 1).permutation(len(Y)); r, s, Y = r[order], s[order], Y[order]
    X = np.unpackbits(r, axis=1)[:, :J].astype(np.int8); X[np.unpackbits(s, axis=1)[:, :J] == 0] = -1
    names = ["LC", "CH", "CN", "MT"]
    return Exam(X, it.item.tolist(), it.area.map({a: k for k, a in enumerate(names)}).values, names, Y, Y.mean(1), it[["a", "b", "c"]].values, f"ENEM {folder.name}")


def load_pisa(folder, n=None, seed=0, subject=None):
    folder = Path(folder); z = np.load(folder / "pisa.npz"); it = pd.read_csv(folder / "items.csv"); names = ["Maths", "Reading", "Science"]
    X, Y, pv = z["right"], z["scores"], z["pv1"]; area = it.area.map({a: k for k, a in enumerate(names)}).values
    p = np.random.default_rng(seed).permutation(len(X))[:n]; e = Exam(X[p], it.item.tolist(), area, names, pv[p], Y[p].mean(1), None, "PISA 2022")
    if subject:
        k = names.index(subject); m = area == k; ok = (e.right[:, m] >= 0).sum(1) >= 20
        e = Exam(e.right[ok][:, m], it.item[m].tolist(), np.zeros(m.sum(), int), [subject], pv[p][ok][:, [k]], Y[p][ok][:, k], None, f"PISA 2022 {subject}")
    return e


class BadData(ValueError):
    """The file cannot support a trustworthy test; the message says why in plain words."""


def load_csv(answers, min_students=100, min_questions=10):
    """answers: path or DataFrame. One row per student, one column per question with 1 / 0 / empty.
    Optional: first column `student`, a column `score`, and a second header row is not needed;
    a subject can be written in the question name as `Physics: Q1`."""
    d = answers if isinstance(answers, pd.DataFrame) else pd.read_csv(answers)
    d.columns = [str(c).strip() for c in d.columns]; low = {c.lower(): c for c in d.columns}
    score = pd.to_numeric(d[low["score"]], errors="coerce").values.astype(float) if "score" in low else None
    q = [c for c in d.columns if c.lower() not in ("student", "score", "name", "id", "roll")]
    M = d[q].apply(pd.to_numeric, errors="coerce")
    if len(q) == 0: raise BadData("No question columns found.")
    v = M.values; bad = (np.isfinite(v) & (v != 0) & (v != 1)) | (np.isnan(v) & d[q].notna().values)
    if bad.any(): raise BadData(f"Answers must be 1 (right), 0 (wrong) or empty. Column '{q[int(bad.any(0).argmax())]}' has other values.")
    X = np.where(np.isnan(v), -1, v).astype(np.int8); notes = []
    seen = (X >= 0).sum(0); p = np.where(seen, (X == 1).sum(0) / np.maximum(seen, 1), np.nan)
    keep = (seen >= 30) & (p > 0.01) & (p < 0.99)
    if (~keep).any(): notes.append(f"{int((~keep).sum())} questions left out: nearly everyone right or wrong, or fewer than 30 answers.")
    X, q = X[:, keep], [c for c, k in zip(q, keep) if k]
    full = (X >= 0).sum(1) >= 5
    if score is not None: full &= np.isfinite(score)
    if (~full).any(): notes.append(f"{int((~full).sum())} students left out: fewer than 5 answers or no score.")
    X = X[full]; score = score[full] if score is not None else None
    if len(X) < min_students: raise BadData(f"Only {len(X)} usable students. At least {min_students} are needed; 500 is much better.")
    if len(q) < min_questions: raise BadData(f"Only {len(q)} usable questions. At least {min_questions} are needed.")
    subj = [c.split(":")[0].strip() if ":" in c else "All" for c in q]; names = list(dict.fromkeys(subj))
    e = Exam(X, q, np.array([names.index(s) for s in subj]), names, None, score, None, "your exam"); e.notes = notes
    return e
