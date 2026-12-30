"""Collect every published number of the website from the saved result files. usage: python scripts/build_results.py ENEM_DATA"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; L = lambda n: json.loads((ROOT / "results" / n).read_text())


def main(data):
    ny, fin, ex, chk = L("new_year.json"), L("final_2024.json"), L("new_exam.json"), L("table_check.json"); info = [json.loads(p.read_text()) for p in sorted(Path(data).glob("*/info.json"))]
    keep = ("adaptive_network", "adaptive_formula", "fixed", "random", "as_published"); years = {y: {k: {n: {q: v[n][q] for q in ("match", "rank_error", "in_range")} for n in v} for k, v in r.items() if k in keep} for y, r in ny.items()}
    bad = {y: [k for k, c in v.items() if not c["usable"]] for y, v in chk.items()}; bad = {y: v for y, v in bad.items() if v}; full = dict(LC="languages", CH="humanities", CN="science", MT="maths"); nb = sum(map(len, bad.values()))
    say = "; ".join(f"{y}: {', '.join(full[a] for a in v)}" for y, v in bad.items()); fixed = [y for y in ny if "as_published" in ny[y]]
    before = " and ".join(f"{ny[y]['as_published']['20']['match']:.2f} in {y}" for y in fixed); m = [r["adaptive_network"]["20"]["match"] for r in ny.values()]
    note = (f"The best single paper comes close, but it was picked with 30,000 students of the same year, who are not available before an exam. We checked all 64 published difficulty tables against the real answers. {nb} of them ({say}) list the numbers beside the wrong questions. The model does not learn from those. "
            f"For {' and '.join(fixed)} the chart shows the result after refitting the affected questions on 500 students of that year; with the table as published, the match was {before}.")
    p, pm, e24 = ex["PISA 2022"], ex["PISA 2022 Maths"], ex["ENEM 2024"]; row = lambda n, r, k: dict(exam=n, n=k, match=r[f"one_click_{k}"]["20"]["match"], rank=r[f"one_click_{k}"]["20"]["rank_error"])
    rows = [row("ENEM 2024", e24, k) for k in (100, 500, 3000)] + [row("PISA 2022, all subjects", p, k) for k in (100, 500, 3000)] + [row("PISA 2022, maths", pm, k) for k in (500, 3000)]
    ins = p["inside_country"]; pisa = (f"Gaps between countries make any match look better, so we also looked inside {ins['countries']} single countries. There the match after learning from 30,000 students has a median of {ins['median']:.2f} (lowest {ins['lowest']:.2f}, highest {ins['highest']:.2f}). "
            "The PISA score is itself an estimate, given by the OECD as ten possible values; we use their mean.")
    h = fin["other_half"]; a = fin["all four subjects"]["20"]; ms = fin["maths and science only"]["20"]; nl = fin["without languages"]["20"]
    hard = (f"The 20 questions are part of the 180, which helps the match a little. So we also hid half of the 2024 paper and predicted only the marks on that half. 20 chosen questions reached {h['chosen_20']:.2f}, 20 random ones {h['random_20']:.2f}, "
            f"and all {h['pool_size']} questions of the visible half {h['all_questions_of_pool']:.2f}. In other words, 20 well-chosen questions say almost as much as {h['pool_size']}.")
    lim = [f"It gives a range, not an exact rank. On average the predicted place is {a['rank_error']:.1f} percentile points away from the real one, and for some students much more.",
           f"The accuracy above is for Brazilian students answering in Portuguese. The English demo has a small bank of {len((ROOT / "demo/questions_en.txt").read_text().splitlines())} questions, mostly maths, so treat your own result as a rough guide. With no language questions the match on 2024 students was {nl['match']:.2f}, and with maths and science only {ms['match']:.2f}.",
           "Every student in the tests answered on paper, all 180 questions. Nobody has yet taken the short test and then the full exam, which would be the final proof.",
           "It should not decide anything about a person, such as admission. It is a quick check for practice.",
           "If many people take the same test, the first questions become known. Choosing among the five best questions each time costs very little accuracy: " + f"{sum(r['top5']['20']['match'] for r in ny.values()) / len(ny):.3f} on average instead of {sum(m) / len(m):.3f}.",
           "The method is not new: GRE, GMAT and others adapt to the student, and earlier research studied it for ENEM. New here are the scale, the tests on years never seen, and training on any exam in the browser."]
    out = dict(years=years, final=fin, exams=rows, students=sum(i["students_in_file"] for i in info), used=sum(i["students_used"] for i in info), yearsN=len(info), wrongNote=note, pisaNote=pisa, hardNote=hard, limits=lim,
               random2024=ny["2024"]["random"], range=[min(m), max(m)])
    (ROOT / "docs/data/results.js").write_text("window.RESULTS=" + json.dumps(out, separators=(",", ":")) + ";\n"); (ROOT / "results/data_info.json").write_text(json.dumps(info, indent=1)); print("years", {y: round(r["adaptive_network"]["20"]["match"], 3) for y, r in ny.items()}, "\n", note, "\n", pisa, "\n", hard)


if __name__ == "__main__": main(sys.argv[1])
