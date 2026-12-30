"""python -m truescore train marks.csv --out my-test.json

Reads one CSV (one row per student, one column per question, optional `score`), trains, checks itself on hidden
students, prints the report and writes a test file that the website opens under "Open a saved test".
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from .evaluate import holdout
from .exam import BadData, load_csv
from .train import train


def main():
    p = argparse.ArgumentParser(prog="truescore"); s = p.add_subparsers(dest="cmd", required=True); t = s.add_parser("train"); t.add_argument("csv"); t.add_argument("--out", default="truescore-test.json"); a = p.parse_args(); t0 = time.time()
    try: e = load_csv(a.csv)
    except BadData as x: sys.exit(f"This file cannot be used: {x}")
    for n in e.notes: print("note:", n)
    rep, _, _ = holdout(e, train, particles=3000, max_test=1000); ks = list(rep["adaptive"]); k = 20 if 20 in ks else ks[-1]; r = rep["adaptive"][k]
    print(f"{e.n} students, {len(e.items)} questions. After {k} questions, on {r['students']} hidden students: match {r['match']:.3f}, average error {r['avg_error']}, {r['in_range']}% inside the range.")
    eng, m = train(e, particles=2000); low = {"match": "match", "avg_error": "avgError", "rank_error": "rankError", "in_range": "inRange", "students": "students"}
    js = lambda d: {str(i): {low[q]: v for q, v in x.items() if q in low} for i, x in d.items()}; ref = eng.ref if len(eng.ref) < 600 else np.quantile(eng.ref, np.linspace(0, 1, 600))
    out = dict(kind="truescore test", title=Path(a.csv).stem, unit=m["unit"], names=m["items"], area=m["area"].tolist(), areas=m["areas"], par=m["par"].round(4).tolist(), check=dict(ch=js(rep["adaptive"]), rd=js(rep["random"]), stops=ks, n=e.n, tested=r["students"], secs=time.time() - t0),
               y=eng.y.round(3).tolist(), P=[" ".join(str(int(round(v * 999))) for v in c) for c in eng.P.T], ref=np.round(ref, 2).tolist(), extraSd=eng.extra_sd, rangeScale=eng.range_scale, texts=None)
    Path(a.out).write_text(json.dumps(out)); print("test written to", a.out)


if __name__ == "__main__": main()
