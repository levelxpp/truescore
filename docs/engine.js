/* TrueScore, the whole engine in the browser. Same maths as the Python package; tests compare the two. */
(function (root) {
  "use strict";
  const GRID = Array.from({ length: 31 }, (_, i) => -4.5 + 0.3 * i);
  const sig = x => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
  const clip = (x, a, b) => Math.max(a, Math.min(b, x));
  const mean = v => { let s = 0; for (const x of v) s += x; return s / v.length; };
  const quantile = (v, q) => { const s = Float64Array.from(v).sort(), p = (s.length - 1) * q, i = Math.floor(p); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (p - i); };
  function rng(seed) { let a = seed >>> 0; const u = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    u.normal = () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(6.283185307179586 * u()); u.shuffle = n => { const p = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(u() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; } return p; }; return u; }

  /* ---- the test ---- */
  class Engine {
    /* P: one Float32Array per question (chance for each model student); y: full score of each model student; ref: sorted real scores */
    constructor(P, y, ref, extraSd = 0, rangeScale = 1) { this.P = P; this.y = y; this.ref = ref; this.extraSd = extraSd; this.rangeScale = rangeScale; this.y0 = mean(y); }
    begin() { return { lw: new Float64Array(this.y.length), used: new Set(), log: [] }; }
    weights(s) { const n = this.y.length, w = new Float64Array(n); let m = -Infinity, t = 0; for (let i = 0; i < n; i++) if (s.lw[i] > m) m = s.lw[i]; for (let i = 0; i < n; i++) t += w[i] = Math.exp(s.lw[i] - m); for (let i = 0; i < n; i++) w[i] /= t; return w; }
    gains(s, allowed) { const w = this.weights(s), y = this.y, n = y.length, wy = new Float64Array(n); let m = 0; for (let i = 0; i < n; i++) m += wy[i] = w[i] * (y[i] - this.y0);
      return this.P.map((p, j) => { if (s.used.has(j) || (allowed && !allowed(j))) return -Infinity; let c = 0, a = 0; for (let i = 0; i < n; i++) { c += w[i] * p[i]; a += wy[i] * p[i]; } return a * a / c + (m - a) * (m - a) / (1 - c) - m * m; }); }
    next(s, allowed) { const g = this.gains(s, allowed); let b = -1; g.forEach((v, j) => { if (v > -Infinity && (b < 0 || v > g[b])) b = j; }); return b; }
    answer(s, j, right) { const p = this.P[j]; for (let i = 0; i < p.length; i++) s.lw[i] += Math.log(right ? p[i] : 1 - p[i]); s.used.add(j); s.log.push([j, right ? 1 : 0]); }
    estimate(s, values = this.y) { const w = this.weights(s); let m = 0, q = 0; for (let i = 0; i < w.length; i++) { m += w[i] * values[i]; q += w[i] * values[i] * values[i]; }
      const extra = values === this.y ? this.extraSd : 0, sd = Math.sqrt(Math.max(q - m * m, 0) + extra * extra), h = 1.2816 * this.rangeScale * sd; return { score: m, low: m - h, high: m + h }; }
    percentile(v, ref = this.ref) { let a = 0, b = ref.length; while (a < b) { const m = (a + b) >> 1; if (ref[m] < v) a = m + 1; else b = m; } return 100 * a / ref.length; }
  }

  /* ---- learning a new exam ---- */
  const PRIOR = { la: 0, sa: .5, sb: 2, c0: .12, nc: 20 };
  const natural = q => [Math.exp(q[0]), q[1], sig(q[2])];
  const chance = (q, t) => clip(q[2] + (1 - q[2]) * sig(q[0] * (t - q[1])), .005, .995);
  function solve(M, v) { const n = v.length, A = M.map((r, i) => [...r, v[i]]); for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; for (let k = i + 1; k < n; k++) { const f = A[k][i] / A[i][i]; for (let c = i; c <= n; c++) A[k][c] -= f * A[i][c]; } } const x = Array(n).fill(0); for (let i = n - 1; i >= 0; i--) { let s = A[i][n]; for (let k = i + 1; k < n; k++) s -= A[i][k] * x[k]; x[i] = s / A[i][i]; } return x; }
  const inverse = M => { const n = M.length, c = M.map((_, j) => solve(M, M.map((_, i) => +(i === j)))); return M.map((_, i) => c.map(k => k[i])); };
  function mStep(r, n, q, steps) {           // r right and n answers at each ability of GRID, for one question
    q = q.slice(); const P = PRIOR; let big = 0;
    for (let it = 0; it < steps; it++) { const a = Math.exp(q[0]), b = q[1], c = sig(q[2]), G = [0, 0, 0], H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      for (let k = 0; k < GRID.length; k++) { const s = sig(a * (GRID[k] - b)), p = clip(c + (1 - c) * s, 1e-5, 1 - 1e-5), v = p * (1 - p), g = (r[k] - n[k] * p) / v, w = n[k] / v, ds = (1 - c) * s * (1 - s), D = [ds * a * (GRID[k] - b), -ds * a, c * (1 - c) * (1 - s)];
        for (let i = 0; i < 3; i++) { G[i] += D[i] * g; for (let j = 0; j < 3; j++) H[i][j] += D[i] * D[j] * w; } }
      G[0] -= (q[0] - P.la) / P.sa ** 2; H[0][0] += 1 / P.sa ** 2; G[1] -= b / P.sb ** 2; H[1][1] += 1 / P.sb ** 2; G[2] += P.nc * (P.c0 - c); H[2][2] += P.nc * c * (1 - c) + 1e-3;
      const d = solve(H, G).map(x => clip(x, -.7, .7)); q = [clip(q[0] + d[0], -2.5, 2), clip(q[1] + d[1], -6, 6), clip(q[2] + d[2], -5, 0)]; big = Math.max(...d.map(Math.abs)); if (big < 1e-3) break; }
    return q; }
  const nap = () => new Promise(r => setTimeout(r));
  async function fitSubject(X, cols, tick) { // X: array of Int8Array rows
    const N = X.length, K = GRID.length; let prior = GRID.map(t => Math.exp(-t * t / 2)); const z = prior.reduce((a, b) => a + b); prior = prior.map(v => Math.log(v / z));
    let par = cols.map(j => { let r = 0, n = 0; for (const x of X) if (x[j] >= 0) { n++; r += x[j]; } const c = PRIOR.c0, q = clip((r / Math.max(n, 1) - c) / (1 - c), .03, .97); return [0, -Math.log(q / (1 - q)), Math.log(c / (1 - c))]; });
    const L = new Float64Array(N * K);
    for (let it = 0; it < 60; it++) { const lp = par.map(q => { const v = natural(q); return GRID.map(t => { const p = clip(v[2] + (1 - v[2]) * sig(v[0] * (t - v[1])), 1e-5, 1 - 1e-5); return [Math.log(1 - p), Math.log(p)]; }); });
      const R = cols.map(() => new Float64Array(K)), M = cols.map(() => new Float64Array(K));
      for (let i = 0; i < N; i++) { const l = prior.slice(), x = X[i]; for (let c = 0; c < cols.length; c++) { const v = x[cols[c]]; if (v >= 0) for (let k = 0; k < K; k++) l[k] += lp[c][k][v]; } const m = Math.max(...l); let s = 0; for (let k = 0; k < K; k++) s += l[k] = Math.exp(l[k] - m); for (let k = 0; k < K; k++) L[i * K + k] = l[k] /= s;
        for (let c = 0; c < cols.length; c++) { const v = x[cols[c]]; if (v >= 0) for (let k = 0; k < K; k++) { M[c][k] += l[k]; if (v) R[c][k] += l[k]; } } }
      let d = 0; par = par.map((q, c) => { const w = mStep(R[c], M[c], q, 3); d = Math.max(d, Math.abs(w[0] - q[0]), Math.abs(w[1] - q[1])); return w; }); if (tick) tick(it); await nap(); if (d < 2e-3) break; }
    const m = [], v = []; for (let i = 0; i < N; i++) { let a = 0, b = 0; for (let k = 0; k < K; k++) { a += L[i * K + k] * GRID[k]; b += L[i * K + k] * GRID[k] ** 2; } m.push(a); v.push(b - a * a); }
    return { par: par.map(natural), mean: m, var: v }; }
  function join(means, vars) { const N = means[0].length, A = means.length, I = [...Array(A).keys()]; let m0 = I.map(() => 0), S = I.map(i => I.map(j => i === j ? 1 : .4)), E, V;
    for (let it = 0; it < 40; it++) { const Si = inverse(S), h = I.map(i => I.reduce((s, j) => s + Si[i][j] * m0[j], 0)); E = []; V = [];
      for (let n = 0; n < N; n++) { const lin = [], M = Si.map(r => r.slice()); for (const k of I) { const v = Math.max(vars[k][n], 1e-3), pr = Math.max(1 / v - 1, 0); M[k][k] += pr; lin.push(h[k] + (pr > 1e-6 ? means[k][n] / v : 0)); } const W = inverse(M); V.push(W); E.push(I.map(i => I.reduce((s, j) => s + W[i][j] * lin[j], 0))); }
      m0 = I.map(k => mean(E.map(e => e[k]))); S = I.map(i => I.map(j => { let s = 0; for (let n = 0; n < N; n++) s += (E[n][i] - m0[i]) * (E[n][j] - m0[j]) + V[n][i][j]; return s / N + (i === j ? 1e-6 : 0); })); }
    return { E, V, m0, S }; }
  const cholesky = S => { const n = S.length, L = S.map(() => Array(n).fill(0)); for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) { let s = S[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k]; L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-9)) : s / L[j][j]; } return L; };
  const NODES = [-3.750439717725742, -2.366759410734541, -1.154405394739968, 0, 1.154405394739968, 2.366759410734541, 3.750439717725742], NW = [.000548268855972, .030757123967586, .240123178605013, .457142857142857, .240123178605013, .030757123967586, .000548268855972];
  const marks = x => { let r = 0, n = 0; for (const v of x) if (v >= 0) { n++; r += v; } return 100 * r / Math.max(n, 1); };

  async function train(exam, opt = {}) {     // exam: {X, area, areas, score|null}
    const o = Object.assign({ particles: 3000, seed: 1, tick: () => {} }, opt), { X, area, areas, score } = exam, A = areas.length, I = [...Array(A).keys()], u = rng(o.seed), J = area.length, fits = [], par = Array(J);
    for (const k of I) { const cols = area.map((a, j) => a === k ? j : -1).filter(j => j >= 0), f = await fitSubject(X, cols, it => o.tick((k + Math.min(it / 30, 1)) / A * .8)); cols.forEach((j, c) => par[j] = f.par[c]); fits.push(f); }
    const { E, V, m0, S } = join(fits.map(f => f.mean), fits.map(f => f.var)), C = cholesky(S), th = Array.from({ length: o.particles }, () => { const z = I.map(() => u.normal()); return I.map(i => m0[i] + C[i].reduce((s, c, j) => s + c * z[j], 0)); });
    const cols = I.map(k => par.filter((_, j) => area[j] === k)), at = (t, k) => { let s = 0; for (const q of cols[k]) s += chance(q, t); return 100 * s / cols[k].length; }, M = th.map(t => I.map(k => at(t[k], k)));
    const P = par.map((q, j) => Float32Array.from(th, t => chance(q, t[area[j]]))); let y, extra;
    if (!score) { const sh = cols.map(c => c.length / J); y = Float64Array.from(M, m => m.reduce((s, v, k) => s + v * sh[k], 0)); let v = 0; for (const p of P) for (const x of p) v += x * (1 - x); extra = 100 * Math.sqrt(v / (J * o.particles) / J); }
    else { const EM = [], VM = []; E.forEach((e, n) => { const a = [], b = []; for (const k of I) { const sd = Math.sqrt(V[n][k][k]), q = NODES.map(z => at(e[k] + sd * z, k)), m = q.reduce((s, x, i) => s + x * NW[i], 0); a.push(m); b.push(q.reduce((s, x, i) => s + x * x * NW[i], 0) - m * m); } EM.push(a); VM.push(b); });
      let best = null; for (const [tr, spread, nw] of [[E, (w, n) => { let s = 0; for (const i of I) for (const j of I) s += w[i] * w[j] * V[n][i][j]; return s; }, th], [EM, (w, n) => I.reduce((s, i) => s + VM[n][i] * w[i] ** 2, 0), M]]) {
        const c = I.map(k => mean(tr.map(r => r[k]))), sd = I.map(k => Math.sqrt(mean(tr.map(r => (r[k] - c[k]) ** 2))) + 1e-9), B = tr.map(r => [1, ...I.map(k => (r[k] - c[k]) / sd[k])]), H = Array.from({ length: A + 1 }, () => Array(A + 1).fill(0)), g = Array(A + 1).fill(0);
        B.forEach((b, n) => b.forEach((v, i) => { g[i] += v * score[n]; b.forEach((w, j) => H[i][j] += v * w); })); for (const k of I) H[k + 1][k + 1] += 1e-3 * B.length; const w = solve(H, g), res = B.map((b, n) => score[n] - b.reduce((s, v, i) => s + v * w[i], 0)), m = mean(res), va = mean(res.map(r => (r - m) ** 2));
        if (!best || va < best.va) { const ws = I.map(k => w[k + 1] / sd[k]); best = { va, y: Float64Array.from(nw, r => w[0] + I.reduce((s, k) => s + (r[k] - c[k]) * ws[k], 0)), extra: Math.sqrt(Math.max(va - mean(B.map((_, n) => spread(ws, n))), 0)) }; } }
      y = best.y; extra = best.extra; }
    const truth = score || X.map(marks), eng = new Engine(P, y, Float64Array.from(truth).sort(), extra), pick = u.shuffle(X.length).slice(0, 200), k = Math.min(20, ...pick.map(i => X[i].reduce((s, v) => s + (v >= 0), 0))), z = [];
    for (let i = 0; i < pick.length; i++) { const e = simulate(eng, X[pick[i]], [k])[k]; z.push(Math.abs(truth[pick[i]] - e.score) / Math.max((e.high - e.low) / 2, 1e-6)); if (i % 10 === 0) { o.tick(.8 + .2 * i / pick.length); await nap(); } }
    eng.rangeScale = clip(quantile(z, .8), .6, 1.8); return { engine: eng, par, area, areas }; }
  function simulate(eng, x, stops, mode = "adaptive", u) { const s = eng.begin(), out = {}, has = j => x[j] >= 0, order = mode === "random" ? u.shuffle(x.length).filter(has) : null; for (let k = 1; k <= Math.max(...stops); k++) { const j = order ? order[k - 1] : eng.next(s, has); if (j === undefined || j < 0) break; eng.answer(s, j, x[j] === 1); if (stops.includes(k)) out[k] = eng.estimate(s); } return out; }
  function judge(pred, truth, ref) { const m = pred.map(p => p.score), a = mean(m), b = mean(truth); let xy = 0, xx = 0, yy = 0, e = 0, r = 0, inn = 0; const h = { ref }, pc = v => Engine.prototype.percentile.call(h, v, ref); m.forEach((v, i) => { xy += (v - a) * (truth[i] - b); xx += (v - a) ** 2; yy += (truth[i] - b) ** 2; e += Math.abs(v - truth[i]); r += Math.abs(pc(v) - pc(truth[i])); inn += truth[i] >= pred[i].low && truth[i] <= pred[i].high; }); return { match: xy / Math.sqrt(xx * yy), avgError: e / m.length, rankError: r / m.length, inRange: 100 * inn / m.length, students: m.length }; }

  /* ---- reading a school's file ---- */
  class BadData extends Error {}
  function parseCSV(t) { const rows = []; let r = [], c = "", q = false; t = t.replace(/^\ufeff/, ""); const sep = (t.split(/\r?\n/)[0].match(/;/g) || []).length > (t.split(/\r?\n/)[0].match(/,/g) || []).length ? ";" : ","; for (let i = 0; i < t.length; i++) { const h = t[i]; if (q) { if (h === '"') { if (t[i + 1] === '"') { c += '"'; i++; } else q = false; } else c += h; } else if (h === '"') q = true; else if (h === sep) { r.push(c); c = ""; } else if (h === "\n" || h === "\r") { if (h === "\r" && t[i + 1] === "\n") i++; r.push(c); if (r.some(v => v.trim() !== "")) rows.push(r); r = []; c = ""; } else c += h; } r.push(c); if (r.some(v => v.trim() !== "")) rows.push(r); return rows; }
  function readAnswers(text) { const rows = parseCSV(text), head = rows[0].map(h => h.trim()), low = head.map(h => h.toLowerCase()), sc = low.indexOf("score"), notes = [], qs = head.map((h, i) => i).filter(i => !["score", "student", "name", "id", "roll", ""].includes(low[i])); if (!qs.length) throw new BadData("No question columns found.");
    let X = [], score = []; for (const r of rows.slice(1)) { X.push(qs.map(i => { const v = (r[i] || "").trim(); if (v === "" || v === "NA") return -1; if (v === "1" || v === "1.0") return 1; if (v === "0" || v === "0.0") return 0; throw new BadData(`Answers must be 1 (right), 0 (wrong) or empty. Column "${head[i]}" has "${v.slice(0, 20)}".`); })); score.push(sc >= 0 && (r[sc] || "").trim() !== "" ? Number(r[sc]) : NaN); }
    const keep = qs.map((_, j) => { let n = 0, r = 0; for (const x of X) if (x[j] >= 0) { n++; r += x[j]; } return n >= 30 && r / n > .01 && r / n < .99; }), lost = keep.filter(k => !k).length; if (lost) notes.push(`${lost} question${lost > 1 ? "s" : ""} left out: nearly everyone was right or wrong, or fewer than 30 students answered.`);
    X = X.map(x => x.filter((_, j) => keep[j])); const names = qs.filter((_, j) => keep[j]).map(i => head[i]), ok = X.map((x, i) => x.filter(v => v >= 0).length >= 5 && (sc < 0 || Number.isFinite(score[i]))), gone = ok.filter(k => !k).length; if (gone) notes.push(`${gone} student${gone > 1 ? "s" : ""} left out: fewer than 5 answers, or no score.`); X = X.filter((_, i) => ok[i]).map(x => Int8Array.from(x)); score = score.filter((_, i) => ok[i]);
    if (X.length < 100) throw new BadData(`Only ${X.length} usable students. At least 100 are needed; 500 is much better.`); if (names.length < 10) throw new BadData(`Only ${names.length} usable questions. At least 10 are needed.`);
    const subj = names.map(n => n.includes(":") ? n.split(":")[0].trim() : "All"), areas = [...new Set(subj)]; return { X, names, area: subj.map(s => areas.indexOf(s)), areas, score: sc >= 0 ? score : null, notes }; }
  const api = { Engine, train, simulate, judge, readAnswers, parseCSV, BadData, rng, marks, quantile, mean, chance };
  if (typeof module !== "undefined") module.exports = api; else root.TrueScore = api;
})(typeof window !== "undefined" ? window : globalThis);
