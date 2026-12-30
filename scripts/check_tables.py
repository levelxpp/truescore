"""Does each year's published difficulty table fit the real answers?

For every subject and year: how easy was each question really, and how easy should it have been according to its
published a, b, c? If the two do not line up, the numbers sit beside the wrong questions and the table is not used.
usage: python scripts/check_tables.py ENEM_DATA
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from truescore.calibrate import sig
from truescore.exam import load_enem


def main(data):
    out = {}
    for y in range(2009, 2025):
        e = load_enem(f"{data}/{y}", 20000, 1); o = e.official; out[y] = {}
        for k, name in enumerate(e.area_names):
            m = np.where(e.area == k)[0]; t = (e.ability[:, k] - 500) / 100; P = o[m, 2] + (1 - o[m, 2]) * sig(o[m, 0] * (t[:, None] - o[m, 1])); X = e.right[:, m]; s = X >= 0
            real = np.array([X[s[:, j], j].mean() for j in range(len(m))]); said = np.array([P[s[:, j], j].mean() for j in range(len(m))])
            out[y][name] = dict(match=round(float(np.corrcoef(real, said)[0, 1]), 3), average_gap=round(float(np.abs(real - said).mean() * 100), 1), usable=bool(np.corrcoef(real, said)[0, 1] > .8))
        print(y, {k: (v["match"], v["average_gap"]) for k, v in out[y].items()}, "" if all(v["usable"] for v in out[y].values()) else "<-- wrong table", flush=True)
    (ROOT / "results" / "table_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main(sys.argv[1])
