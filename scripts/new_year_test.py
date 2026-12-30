"""The main test: for every year, learn only from earlier years and predict students of the new year.

Published difficulty numbers of the new questions are used; no answer of any student of the new year is.
Six of the 64 published tables do not fit the answers (scripts/check_tables.py). They are kept out of learning. For a
new year with such a table the result is given twice: as published, and with those questions fitted on 500 students.
usage: python scripts/new_year_test.py DATA OUT.json [first_year last_year]
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from truescore import response_net as R
from truescore.engine import Engine
from truescore.evaluate import score
from truescore.exam import load_enem

STOPS = (5, 10, 15, 20, 25, 30, 45)


def best_fixed(e, k=20):
    """the best single 20-question paper for everyone, found with 30,000 students of the SAME year (an advantage we do not have)"""
    X = np.where(e.right >= 0, e.right, np.nan); s = np.where(np.isfinite(X).mean(0) > .95)[0]; X = np.nan_to_num(X[:, s]).astype(np.float64); y = e.score
    X = X - X.mean(0); r = y - y.mean(); chosen = []; Z = X / (X.std(0) + 1e-9)
    for _ in range(k):
        g = np.abs(Z.T @ r) / (np.sqrt((Z ** 2).sum(0)) + 1e-6); g[chosen] = -1; j = int(g.argmax()); chosen.append(j)
        q = Z[:, j] / np.linalg.norm(Z[:, j]); Z = Z - np.outer(q, q @ Z); r = r - q * (q @ r)
    return s[chosen]


def main(data, out, first=2014, last=2024):
    torch.set_num_threads(2); years = sorted(int(p.name) for p in Path(data).iterdir() if (p / "right.npz").exists()); res = {}
    out = Path(out)
    if out.exists(): res = json.loads(out.read_text())
    check = json.loads((Path(__file__).resolve().parents[1] / "results" / "table_check.json").read_text()); wrong = {int(y): [k for k, c in v.items() if not c["usable"]] for y, v in check.items()}
    for y in [v for v in years if first <= v <= last and str(v) not in res]:
        t = time.time(); prev = [v for v in years if v < y][-4:]; past = [R.hide(load_enem(f"{data}/{v}", 25000, v), wrong[v]) for v in prev]
        new = load_enem(f"{data}/{y}", 38000, 99); te = new.students(np.arange(4000)); own = new.students(np.arange(8000, 38000)); r = dict(learnt_from=prev, wrong_table=wrong[y])
        last_year = load_enem(f"{data}/{prev[-1]}", 25000, prev[-1]); Y = last_year.ability[:8000]; ref = np.sort(new.score); old = last_year.students(np.arange(9000, 9800)); done = {}
        for name, net in (("formula", False), ("network", True)):
            m = R.fit(past, net, epochs=2 if net else 1, seed=y); r[f"loss_{name}"] = round(R.loss_on(m, te, net), 4)
            Po = R.repaired(m, last_year, Y, wrong[prev[-1]], last_year.students(np.arange(10000, 25000))) if net else R.chances(m, last_year, Y, net)
            mu, lo, hi = Engine(Po, Y.mean(1), old.area, ref).run(old.right, (20,))[20]; k80 = float(np.clip(np.quantile(np.abs(old.score - mu) / ((hi - lo) / 2), .8), .6, 1.8))
            e = Engine(R.chances(m, new, Y, net), Y.mean(1), new.area, ref); e.range_scale = k80; done[name] = e
            r[f"adaptive_{name}"] = {k: score(v, te.score, ref) for k, v in e.run(te.right, STOPS).items()}
        e = done["network"]; r["answers_seen"] = m.answers_seen
        if wrong[y]:
            r["as_published"] = r["adaptive_network"]; e = Engine(R.repaired(m, new, Y, wrong[y], own.students(np.arange(500))), Y.mean(1), new.area, ref); e.range_scale = k80
            r["adaptive_network"] = {k: score(v, te.score, ref) for k, v in e.run(te.right, STOPS).items()}
        r["random"] = {k: score(v, te.score, ref) for k, v in e.run(te.right, STOPS, "random").items()}
        f = best_fixed(own); r["fixed"] = {k: score(v, te.score, ref) for k, v in e.run(te.right, (5, 10, 15, 20), list(f)).items()}
        r["top5"] = {k: score(v, te.score, ref) for k, v in e.run(te.right, (20,), top=5).items()}
        r["no_language"] = {k: score(v, te.score, ref) for k, v in e.run(te.right, (20,), allowed=(new.area != 0)[None]).items()}
        res[str(y)] = r; out.write_text(json.dumps(res, indent=1))
        print(y, {k: (r[k][20]["match"], r[k][20]["rank_error"], r[k][20]["in_range"]) for k in ("adaptive_network", "as_published", "adaptive_formula", "fixed", "random", "top5", "no_language") if k in r}, round(time.time() - t), "s", flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:5]))
