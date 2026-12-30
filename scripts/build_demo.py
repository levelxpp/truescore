"""Train the final network on 2009-2023, test it once on 10,000 students of 2024, and write the files the website needs.

usage: python scripts/build_demo.py ENEM_DATA
"""
import base64, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from truescore import response_net as R
from truescore.calibrate import chance, fit_known
from truescore.engine import Engine
from truescore.evaluate import score
from truescore.exam import load_enem

AREA = {"LC": 0, "CH": 1, "CN": 2, "MT": 3}; SUBJ = ["Languages", "Humanities", "Science", "Maths"]
b64 = lambda a: base64.b64encode(a.tobytes()).decode()
pack = lambda P: b64(np.clip(np.floor(P.T * 256), 0, 255).astype(np.uint8))           # one row of model students per question


def main(data, per_year=36000):
    torch.set_num_threads(2); t = time.time(); weights = ROOT / "results" / "network.pt"; years = list(range(2009, 2024))
    if weights.exists(): s = torch.load(weights); m = R.ResponseNet(); m.load_state_dict(s["net"]); seen = s["answers"]
    else:
        wrong = {int(y): [k for k, c in v.items() if not c["usable"]] for y, v in json.loads((ROOT / "results/table_check.json").read_text()).items()}; m = R.fit([R.hide(load_enem(f"{data}/{y}", per_year, y), wrong[y]) for y in years], True, epochs=2, seed=1, verbose=True); seen = m.answers_seen; torch.save(dict(net=m.state_dict(), answers=seen, years=years), weights)
    print("network ready", round(time.time() - t), "s, answers", seen, flush=True)
    new = load_enem(f"{data}/2024", 60000, 11); all24 = np.load(f"{data}/2024/scores.npy"); ref = np.sort(all24.mean(1)); te = new.students(np.arange(10000))
    old = load_enem(f"{data}/2023", 12000, 12); Y = old.ability[:10000]
    scale = lambda e23, e: setattr(e, "range_scale", float(np.clip(np.quantile(np.abs(old.score[10000:11000] - e23[0]) / ((e23[2] - e23[1]) / 2), .8), .6, 1.8)))
    e23 = Engine(R.chances(m, old, Y), Y.mean(1), old.area, ref); hid = old.right[10000:11000]
    e = Engine(R.chances(m, new, Y), Y.mean(1), new.area, ref); scale(e23.run(hid, (20,))[20], e); out = {}
    for name, ok in (("all four subjects", None), ("without languages", new.area != 0), ("maths and science only", new.area >= 2)):
        rr = []
        for s in range(0, len(te.right), 5000): rr.append(e.run(te.right[s:s + 5000], (5, 10, 15, 20, 25, 30), allowed=None if ok is None else ok[None]))
        out[name] = {k: score(tuple(np.concatenate([r[k][i] for r in rr]) for i in range(3)), te.score, ref) for k in rr[0]}; print(name, out[name][20], flush=True)
    # answers to questions the test never asked: half the paper is the pool, the other half is the target
    rng = np.random.default_rng(5); half = np.zeros(len(new.area), bool)
    for k in range(4): j = np.where(new.area == k)[0]; half[rng.permutation(j)[:len(j) // 2]] = True
    X = te.right[:5000]; S = X >= 0; rest = 100 * ((X == 1) & ~half).sum(1) / (S & ~half).sum(1); pool = 100 * ((X == 1) & half).sum(1) / (S & half).sum(1)
    P = R.chances(m, new, Y); eh = Engine(P, P[:, ~half].mean(1) * 100, new.area, ref); r20 = eh.run(X, (20,), allowed=half[None])[20][0]; rr = eh.run(X, (20,), "random", allowed=half[None])[20][0]
    c = lambda a: round(float(np.corrcoef(a, rest)[0, 1]), 4); out["other_half"] = dict(chosen_20=c(r20), random_20=c(rr), all_questions_of_pool=c(pool), pool_size=int((S & half).sum(1).mean())); print(out["other_half"], flush=True)
    out["about"] = dict(learnt_from="2009-2023", answers=seen, tested_on=2024, students=len(te.right), students_2024=int(len(ref)), range_scale=e.range_scale); (ROOT / "results" / "final_2024.json").write_text(json.dumps(out, indent=1))

    # ---- website files. Model students of 2024, with extra ones from the top so strong visitors are not capped
    rng = np.random.default_rng(3); tot = all24.mean(1); cut = np.quantile(tot, .95); top = np.where(tot >= cut)[0]; low = np.where(tot < cut)[0]
    pick = np.r_[rng.choice(low, 2400, replace=False), rng.choice(top, 1400, replace=False)]; w = np.r_[np.full(2400, .95 / 2400), np.full(1400, .05 / 1400)]; Z = all24[pick]
    src = pd.concat([pd.read_csv(f"{data}/{y}/items.csv").assign(year=y) for y in range(2009, 2025)]); qs = []
    for l in (ROOT / "demo" / "questions_en.txt").read_text().splitlines():
        p = l.split("|"); y, i = map(int, p[0].split("-")); r = src[(src.year == y) & (src["item"] == i)].iloc[0]; qs.append(dict(id=p[0], year=y, area=AREA[r.area], text=p[2], options=p[3:], key="ABCDE".index(p[1])))
    Pb = np.zeros((len(Z), len(qs)), np.float32)            # old questions: learnt from 100,000 real answers each, not from the published numbers
    for y in sorted({q["year"] for q in qs}):
        e0 = load_enem(f"{data}/{y}", 100000, 21); j = [i for i, q in enumerate(qs) if q["year"] == y]; c = [e0.items.index(int(qs[i]["id"].split("-")[1])) for i in j]; k = e0.area[c]
        par = fit_known(e0.right[:, c], ((e0.ability - 500) / 100)[:, k]); Pb[:, j] = chance(par, ((Z - 500) / 100)[:, k])
        for i, cc in zip(j, c): qs[i]["share"] = round(100 * float(e0.right[:, cc].mean()))
    q = np.linspace(0, 1, 1001)
    demo = dict(subjects=SUBJ, questions=qs, P=pack(Pb), n=len(Z), students=b64((Z * 10).round().astype("<u2")), weight=b64(w.astype("<f4")), rangeScale=round(e.range_scale, 3),
                norm=np.quantile(tot, q).round(1).tolist(), normArea=[np.quantile(all24[:, k], q).round(1).tolist() for k in range(4)], normStudents=int(len(tot)))
    (ROOT / "docs/data/demo.js").write_text("window.DEMO=" + json.dumps(demo, separators=(",", ":"), ensure_ascii=False) + ";\n")
    # real students for the replay: spread over the whole score range, never used for learning
    s = np.argsort(te.score); idx = s[np.linspace(60, len(s) - 25, 240).astype(int)]; it = pd.read_csv(f"{data}/2024/items.csv"); easy = [(new.right[:, j] == 1).sum() / max((new.right[:, j] >= 0).sum(), 1) for j in range(len(it))]
    rep = dict(area=new.area.tolist(), share=[round(100 * float(v)) for v in easy], P=pack(R.chances(m, new, Y[:3000])), n=3000, students=b64((Y[:3000] * 10).round().astype("<u2")), rangeScale=round(e.range_scale, 3),
               real=[dict(x=b64((te.right[i] + 1).astype(np.uint8)), y=[round(float(v), 1) for v in te.ability[i]]) for i in idx])
    (ROOT / "docs/data/replay.js").write_text("window.REPLAY=" + json.dumps(rep, separators=(",", ":")) + ";\n"); print("done", round(time.time() - t), "s")


if __name__ == "__main__": main(sys.argv[1])
