import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from truescore.calibrate import chance, fit_known, fit_unknown
from truescore.engine import Engine
from truescore.evaluate import holdout, score
from truescore.exam import BadData, Exam, load_csv
from truescore.train import join_subjects, train

SAMPLE = ROOT / "docs/data/sample-exam.csv"


def fake(n=1500, J=40, seed=0):
    r = np.random.default_rng(seed); par = np.stack([np.exp(r.normal(.2, .3, J)), r.normal(0, 1.2, J), np.full(J, .15)], 1); t = r.normal(size=(n, 1))
    return (r.random((n, J)) < chance(par, np.repeat(t, J, 1))).astype(np.int8), par, t[:, 0]


def test_question_numbers_are_recovered():
    X, par, t = fake(6000); got = fit_known(X, np.repeat(t[:, None], X.shape[1], 1)); assert np.corrcoef(got[:, 1], par[:, 1])[0, 1] > .98
    got, L = fit_unknown(X); assert np.corrcoef(got[:, 1], par[:, 1])[0, 1] > .97 and np.allclose(L.sum(1), 1, atol=1e-5)


def test_next_question_is_the_one_that_shrinks_the_spread_most():
    r = np.random.default_rng(1); P = r.uniform(.1, .9, (300, 6)); y = r.normal(500, 80, 300); e = Engine(P, y, np.zeros(6, int), np.sort(y)); w = r.random((1, 300)); w /= w.sum(); g = e.gain(w)[0]; var = lambda v: v @ y ** 2 - (v @ y) ** 2
    for j in range(6):
        pr = w[0] @ P[:, j]; a = w[0] * P[:, j]; b = w[0] * (1 - P[:, j]); after = pr * var(a / a.sum()) + (1 - pr) * var(b / b.sum()); assert abs(g[j] - (var(w[0]) - after)) < 2


def test_never_asks_what_a_student_did_not_get():
    X, _, _ = fake(200, 30); X[:, ::2] = -1; e = Engine(np.random.default_rng(0).uniform(.2, .8, (200, 30)), np.arange(200.), np.zeros(30, int), np.arange(200.)); _, path = e.run(X, (10,), return_path=True)
    assert (path % 2 == 1).all() and all(len(set(p)) == 10 for p in path)


def test_missing_subject_is_filled_from_the_others():
    r = np.random.default_rng(2); t = r.multivariate_normal([0, 0], [[1, .8], [.8, 1]], 4000); m, v = t * .8, np.full((4000, 2), .2); m[:2000, 1], v[:2000, 1] = 0, 1; E, *_ = join_subjects(m, v); assert np.corrcoef(E[:2000, 1], t[:2000, 1])[0, 1] > .65


def test_sample_exam_end_to_end():
    rep, eng, m = holdout(load_csv(SAMPLE), train, particles=3000); a, r = rep["adaptive"][20], rep["random"][20]; assert a["match"] > .94 and a["match"] > r["match"] and 65 < a["in_range"] < 95


def test_works_without_any_score():
    d = pd.read_csv(SAMPLE).drop(columns="score"); rep, _, m = holdout(load_csv(d), train, particles=2000); assert m["unit"] == "% right" and rep["adaptive"][20]["match"] > .9


@pytest.mark.parametrize("change, words", [(lambda d: d.head(40), "usable students"), (lambda d: d.iloc[:, :6], "usable questions"), (lambda d: d.astype(object).replace(1, "A"), "must be 1"), (lambda d: d[["student", "score"]], "No question")])
def test_bad_files_are_refused_in_plain_words(change, words):
    with pytest.raises(BadData) as x: load_csv(change(pd.read_csv(SAMPLE)))
    assert words in str(x.value)


def test_browser_engine_agrees_with_python(tmp_path):
    X, _, _ = fake(400, 30, 3); r = np.random.default_rng(3); P = r.uniform(.05, .95, (500, 30)).astype(np.float32); y = r.normal(500, 90, 500).astype(np.float32); e = Engine(P, y, np.zeros(30, int), np.sort(y), 5., 1.1); mu, lo, hi = e.run(X[:20], (12,))[12]
    (tmp_path / "d.json").write_text(json.dumps(dict(P=P.T.tolist(), y=y.tolist(), X=X[:20].tolist())))
    js = f"const R=require('{ROOT}/docs/engine.js'),d=require('{tmp_path}/d.json'),e=new R.Engine(d.P.map(p=>Float32Array.from(p)),Float64Array.from(d.y),Float64Array.from(d.y).sort(),5,1.1);console.log(JSON.stringify(d.X.map(x=>R.simulate(e,x,[12])[12])))"
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout); assert np.allclose([o["score"] for o in out], mu, atol=.2) and np.allclose([o["low"] for o in out], lo, atol=.3)


def test_browser_training_agrees_with_python():
    js = f"const R=require('{ROOT}/docs/engine.js'),fs=require('fs');(async()=>{{const e=R.readAnswers(fs.readFileSync('{SAMPLE}','utf8')),m=await R.train(e);console.log(JSON.stringify(m.par))}})()"
    a = np.array(json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)); _, m = train(load_csv(SAMPLE), particles=500, fit_range=False); assert np.abs(a - m["par"]).max() < .02


def test_every_demo_question_is_well_formed():
    seen = set()
    for l in (ROOT / "demo/questions_en.txt").read_text().splitlines(): p = l.split("|"); assert len(p) == 8 and p[1] in "ABCDE" and p[0] not in seen and len(set(p[3:])) == 5; seen.add(p[0])
    assert len(seen) == 61


def test_command_line(tmp_path):
    out = tmp_path / "t.json"; r = subprocess.run([sys.executable, "-m", "truescore", "train", str(SAMPLE), "--out", str(out)], cwd=ROOT, capture_output=True, text=True); assert r.returncode == 0, r.stderr
    d = json.loads(out.read_text()); assert len(d["P"]) == len(d["names"]) and "match" in r.stdout
