"""How the same one-call training does on a new exam: ENEM treated as unknown, and PISA 2022.

Only right/wrong answers and the total score of a few students are used, as a school would have.
Every number is on 3,000 other students. Small groups are drawn several times and averaged.
usage: python scripts/new_exam_test.py ENEM_DATA PISA_DATA OUT.json
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truescore.evaluate import score
from truescore.exam import load_enem, load_pisa
from truescore.train import train

STOPS = (5, 10, 15, 20, 30)
mean = lambda rs: {k: round(float(np.mean([r[k] for r in rs])), 4) for k in rs[0]}


def main(enem, pisa, out):
    out = Path(out); res = json.loads(out.read_text()) if out.exists() else {}
    for name, e in (("ENEM 2024", load_enem(f"{enem}/2024", 60000, 7)), ("PISA 2022", load_pisa(pisa, 60000, 7)), ("PISA 2022 Maths", load_pisa(pisa, 60000, 7, "Maths"))):
        if name in res: continue
        te = e.students(np.arange(3000)); ref = np.sort(e.score); r = res[name] = dict(questions=len(e.items), per_student=float(np.median((te.right >= 0).sum(1))), spread=round(float(e.score.std()), 1))
        for n, reps in ((100, 5), (200, 5), (500, 5), (1000, 3), (3000, 1)):
            runs, secs = [], []
            for s in range(reps):
                i = np.random.default_rng(1000 * n + s).choice(np.arange(3000, e.n), n, replace=False); t = time.time()
                eng, _ = train(e.students(i), particles=4000, seed=s, use_ability=False); secs.append(time.time() - t)
                runs.append({k: score(v, te.score, ref, boot=1) for k, v in eng.run(te.right, STOPS if n == 500 else (20,)).items()})
            r[f"one_click_{n}"] = {k: mean([x[k] for x in runs]) for k in runs[0]}; r[f"one_click_{n}"]["match_runs"] = [x[20]["match"] for x in runs]; r[f"one_click_{n}"]["seconds"] = round(float(np.mean(secs)), 1)
            print(name, n, r[f"one_click_{n}"][20], flush=True)
        r["one_click_random"] = {k: score(v, te.score, ref) for k, v in eng.run(te.right, (10, 20, 30), "random").items()}
        eng, _ = train(e.students(np.arange(3000, 33000)), particles=8000); p = eng.run(te.right, STOPS)
        r["official_30000"] = {k: score(v, te.score, ref) for k, v in p.items()}
        r["official_random"] = {k: score(v, te.score, ref) for k, v in eng.run(te.right, (10, 20, 30), "random").items()}
        if name.startswith("PISA"):          # between-country gaps make any match look better; so also look inside countries
            z = np.load(f"{pisa}/pisa.npz"); q = np.random.default_rng(7).permutation(len(z["right"]))[:60000]; c = z["country"][q]
            if name.endswith("Maths"): c = c[(z["right"][q][:, e_area(pisa, "Maths")] >= 0).sum(1) >= 20]
            big = e.students(np.arange(33000, 45000)); cb = c[33000:45000]; mu = eng.run(big.right, (20,))[20][0]
            v = [np.corrcoef(mu[cb == k], big.score[cb == k])[0, 1] for k in np.unique(cb) if (cb == k).sum() >= 100]; r["inside_country"] = dict(countries=len(v), median=round(float(np.median(v)), 3), lowest=round(float(np.min(v)), 3), highest=round(float(np.max(v)), 3))
        print(name, "official", r["official_30000"][20], r.get("inside_country"), flush=True); out.write_text(json.dumps(res, indent=1))


def e_area(pisa, s):
    import pandas as pd
    return (pd.read_csv(f"{pisa}/items.csv").area == s).values


if __name__ == "__main__": main(*sys.argv[1:4])
