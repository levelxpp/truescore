"""Turn one year of ENEM into the common exam format.

in : <raw>/<year>.zip (participants, Zenodo 20130840) and <raw>/it<year>.csv (questions, Zenodo 18801899)
out: <out>/<year>/right.npy   students x questions, 1 right, 0 wrong, -1 not given to this student
     <out>/<year>/scores.npy  students x 4 official area scores (LC, CH, CN, MT)
     <out>/<year>/items.csv   question id, area, official a, b, c
usage: python scripts/prepare_enem.py RAW OUT YEAR [YEAR ...]
"""
import json, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

AREAS = ["LC", "CH", "CN", "MT"]
MIN_BOOKLET_SHARE = 0.03          # small re-sit, large-print and braille booklets are left out


def read_items(path):
    d = pd.read_csv(path, sep=";", encoding="latin-1", low_memory=False)
    d.columns = [c.strip().upper().lstrip("\ufeff").replace("ï»¿", "") for c in d.columns]
    for c in ("NU_PARAM_A", "NU_PARAM_B", "NU_PARAM_C"):
        if d[c].dtype == object or str(d[c].dtype).startswith("str"):
            d[c] = pd.to_numeric(d[c].astype(str).str.replace(",", "."), errors="coerce")
    if "IN_ITEM_ABAN" not in d: d["IN_ITEM_ABAN"] = 0
    if "TP_LINGUA" not in d: d["TP_LINGUA"] = np.nan
    return d


def columns_of(area, booklet, lang, items, length):
    """item id and key for every character of the answer string of this booklet"""
    b = items[(items.SG_AREA == area) & (items.CO_PROVA == booklet)].sort_values("CO_POSICAO", kind="stable")
    if area == "LC":
        if length == 45:
            b = b[b.TP_LINGUA.isna() | (b.TP_LINGUA == lang)]
        elif length == 50:        # both languages printed: English five first, then Spanish five
            f = b[b.TP_LINGUA.notna()].sort_values(["TP_LINGUA", "CO_POSICAO"], kind="stable")
            b = pd.concat([f, b[b.TP_LINGUA.isna()]])
    return b if len(b) == length else None


def main(raw, out, year):
    raw, out = Path(raw), Path(out) / str(year)
    items = read_items(raw / f"it{year}.csv")
    z = zipfile.ZipFile(raw / f"{year}.zip"); name = z.namelist()[0]
    cols = [f"{p}_{a}" for p in ("CO_PROVA", "NU_NOTA", "TX_RESPOSTAS") for a in AREAS] + ["TP_LINGUA"]
    n_all, share = 0, {a: pd.Series(dtype=float) for a in AREAS}
    for c in pd.read_csv(z.open(name), usecols=[f"CO_PROVA_{a}" for a in AREAS], chunksize=1_000_000):
        n_all += len(c)
        for a in AREAS: share[a] = share[a].add(c[f"CO_PROVA_{a}"].value_counts(), fill_value=0)
    main_b = {a: sorted(int(k) for k, v in share[a].items() if v / n_all > MIN_BOOKLET_SHARE) for a in AREAS}

    table = items[(items.IN_ITEM_ABAN.fillna(0) == 0) & items.NU_PARAM_B.notna()]
    table = pd.concat([table[(table.SG_AREA == a) & table.CO_PROVA.isin(main_b[a])].drop_duplicates("CO_ITEM").sort_values("CO_ITEM") for a in AREAS])
    pos = {i: k for k, i in enumerate(table.CO_ITEM)}
    parts, scores, dropped = [], [], 0
    for c in pd.read_csv(z.open(name), usecols=cols, chunksize=400_000, dtype={f"TX_RESPOSTAS_{a}": str for a in AREAS}):
        ok = np.ones(len(c), bool)
        for a in AREAS:
            ok &= c[f"CO_PROVA_{a}"].isin(main_b[a]).values & (c[f"NU_NOTA_{a}"] > 0).values & c[f"TX_RESPOSTAS_{a}"].str.len().isin([45, 50]).values      # a handful of broken strings
        c = c[ok].reset_index(drop=True); dropped += int((~ok).sum())
        R = np.full((len(c), len(pos)), -1, np.int8)
        for a in AREAS:
            s = c[f"TX_RESPOSTAS_{a}"]; ln = s.str.len().values
            for (b, lang, L), g in c.groupby([f"CO_PROVA_{a}", c.TP_LINGUA if a == "LC" else np.zeros(len(c)), ln]):
                k = columns_of(a, int(b), lang, items, int(L))
                if k is None: raise SystemExit(f"{year} {a}: booklet {b} language {lang} length {L} does not match the question table")
                txt = np.array(s.iloc[g.index].tolist(), dtype=f"S{L}").view("S1").reshape(-1, L)
                for j, (it, key, lg) in enumerate(zip(k.CO_ITEM, k.TX_GABARITO, k.TP_LINGUA)):
                    if it in pos and (a != "LC" or np.isnan(lg) or lg == lang):
                        R[g.index, pos[it]] = txt[:, j] == str(key).strip().encode()
        parts.append(np.packbits(R == 1, axis=1)); scores.append(c[[f"NU_NOTA_{a}" for a in AREAS]].values.astype(np.float32))
        parts[-1] = (parts[-1], np.packbits(R >= 0, axis=1))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "right.npz", right=np.vstack([p[0] for p in parts]), seen=np.vstack([p[1] for p in parts]), n_items=len(pos))
    Y = np.vstack(scores); np.save(out / "scores.npy", Y)
    t = table[["CO_ITEM", "SG_AREA", "NU_PARAM_A", "NU_PARAM_B", "NU_PARAM_C", "CO_HABILIDADE", "TP_LINGUA"]].copy()
    t.columns = ["item", "area", "a", "b", "c", "skill", "language"]; t.to_csv(out / "items.csv", index=False)
    # check: marks counted by us must follow the official score
    pick = np.random.default_rng(0).choice(len(Y), min(len(Y), 50_000), replace=False)
    p = np.vstack([q[0] for q in parts])[pick]; m = np.unpackbits(p, axis=1)[:, :len(pos)]
    corr = {a: round(float(np.corrcoef(m[:, (t.area == a).values].sum(1), Y[pick, k])[0, 1]), 3) for k, a in enumerate(AREAS)}
    info = dict(year=year, students_in_file=n_all, students_used=len(Y), questions=len(pos), booklets=main_b, marks_vs_official_score=corr)
    (out / "info.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info), flush=True)


if __name__ == "__main__":
    for y in sys.argv[3:]: main(sys.argv[1], sys.argv[2], int(y))
