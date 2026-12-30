"""PISA 2022 (OECD public files) into the common exam format; computer-based test only.

usage: python scripts/prepare_pisa.py COG.SAV QQQ.SAV OUT
right = full credit. ability = mean of the ten published plausible values per subject; score = mean of maths, reading, science.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pyreadstat

SUBJ = {"M": "Maths", "R": "Reading", "S": "Science"}


def main(cog, qqq, out):
    _, m = pyreadstat.read_sav(cog, metadataonly=True); keep = {}
    for c in m.column_names:
        v = m.variable_value_labels.get(c, {}); lab = m.column_names_to_labels[c] or ""
        if c[0] in "CD" and c[1] in SUBJ and any("No credit" in str(x) for x in v.values()) and ("Scored" in lab or "Coded" in lab):
            keep[c] = (SUBJ[c[1]], max(k for k, x in v.items() if "credit" in str(x).lower()), lab)
    X, ids, n = [], [], m.number_rows
    for s in range(0, n, 60000):
        d, _ = pyreadstat.read_sav(cog, usecols=["CNTSTUID", "ADMINMODE"] + list(keep), row_offset=s, row_limit=60000)
        d = d[d.ADMINMODE == 2]; r = np.full((len(d), len(keep)), -1, np.int8)
        for j, (c, (_, full, _)) in enumerate(keep.items()):
            v = d[c].values; seen = np.isfinite(v) & ((v <= full) | (v == 9)); r[seen, j] = v[seen] == full      # blank answer = wrong, as in the exam
        X.append(r); ids.append(d.CNTSTUID.values.astype(np.int64)); print(s, len(d), flush=True)
    X, ids = np.vstack(X), np.concatenate(ids)
    pv = [f"PV{k}{a}" for a in ("MATH", "READ", "SCIE") for k in range(1, 11)]; q, _ = pyreadstat.read_sav(qqq, usecols=["CNTSTUID", "CNT"] + pv)
    q = q.set_index(q.CNTSTUID.astype(np.int64)).reindex(ids); Y = np.stack([q[pv[i * 10:i * 10 + 10]].mean(axis=1).values for i in range(3)], 1).astype(np.float32)
    one = q[["PV1MATH", "PV1READ", "PV1SCIE"]].values.astype(np.float32)
    ok = np.isfinite(Y).all(1) & ((X >= 0).sum(1) >= 25); X, Y, one, cnt = X[ok], Y[ok], one[ok], q.CNT.values[ok]
    p = (X == 1).sum(0) / np.maximum((X >= 0).sum(0), 1); good = ((X >= 0).sum(0) >= 1000) & (p > .01) & (p < .99); X = X[:, good]
    items = [c for c, g in zip(keep, good) if g]; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "pisa.npz", right=X, scores=Y, pv1=one, country=np.array([str(c) for c in cnt], dtype="U3"))
    pd.DataFrame([(c, keep[c][0], keep[c][2]) for c in items], columns=["item", "area", "label"]).to_csv(out / "items.csv", index=False)
    print(json.dumps(dict(students=len(X), questions=len(items), countries=len(set(cnt)), per_student=[int(v) for v in np.quantile((X >= 0).sum(1), [.05, .5, .95])], by_area=pd.Series([keep[c][0] for c in items]).value_counts().to_dict())))


if __name__ == "__main__": main(*sys.argv[1:4])
