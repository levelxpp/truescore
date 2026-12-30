"""Small neural network learnt from millions of real answers of past years.

It answers: a student with these four subject scores meets a question with this published difficulty; how likely
is a right answer? Because it sees only the question's published numbers (not which question it is), it works on
the questions of a year it has never seen. It starts from the textbook formula and learns the correction.
"""
import numpy as np, torch, torch.nn as nn


def features(par, area, Y):
    """par questions x 3 (a, b, c), area per question, Y students x 4 official scores -> students*questions x f, plus the formula's logit and c"""
    t = torch.as_tensor((Y - 500) / 100, dtype=torch.float32); a, b, c = torch.as_tensor(par, dtype=torch.float32).T; k = torch.as_tensor(area)
    own = t[:, k]; b = b.clamp(-4, 6); z = a * (own - b); n, J = own.shape; one = nn.functional.one_hot(k, 4).float()
    rest = (t[:, None, :].expand(n, J, 4) - own[..., None]) * (1 - one)
    return torch.cat([own[..., None], rest, torch.stack([a, b, c], 1).expand(n, J, 3), z[..., None].clamp(-8, 8), one.expand(n, J, 4)], -1), z, c.expand(n, J)


class ResponseNet(nn.Module):
    def __init__(self, width=64):
        super().__init__(); self.net = nn.Sequential(nn.Linear(13, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        self.scale = nn.Parameter(torch.ones(4)); self.shift = nn.Parameter(torch.zeros(4)); nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, z, c, use_net=True):
        one = x[..., -4:]; z = z * (one @ self.scale) + one @ self.shift; lc = torch.logit(c.clamp(.01, .6))
        if use_net: d = self.net(x); z = z + d[..., 0]; lc = lc + d[..., 1]
        c = torch.sigmoid(lc); return (c + (1 - c) * torch.sigmoid(z)).clamp(.003, .997)


def fit(exams, use_net=True, epochs=3, batch=512, lr=3e-3, seed=0, verbose=False):
    """exams: list of past years (each with official question numbers). A batch holds `batch` students of one year, all their answers."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = ResponseNet(); opt = torch.optim.Adam(m.parameters(), lr=lr)
    jobs = [(i, s) for i, e in enumerate(exams) for s in range(0, e.n, batch)]; total = epochs * len(jobs); step = 0; answers = 0
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=.15)
    for ep in range(epochs):
        run = 0
        for j in rng.permutation(len(jobs)):
            i, s = jobs[j]; e = exams[i]; r = torch.as_tensor(e.right[s:s + batch].astype(np.float32)); seen = r >= 0
            p = m(*features(e.official, e.area, e.ability[s:s + batch]), use_net); loss = nn.functional.binary_cross_entropy(p[seen], r[seen])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run += loss.item(); step += 1; answers += int(seen.sum()) if ep == 0 else 0
        if verbose: print(f"  pass {ep + 1}: loss {run / len(jobs):.4f}", flush=True)
    m.answers_seen = answers; return m


@torch.no_grad()
def chances(m, exam, Y, use_net=True, batch=2000):
    return np.vstack([m(*features(exam.official, exam.area, Y[s:s + batch]), use_net).numpy() for s in range(0, len(Y), batch)])


def loss_on(m, exam, use_net=True):
    p = chances(m, exam, exam.ability, use_net); s = exam.right >= 0; r = exam.right[s]; p = p[s]
    return float(-(r * np.log(p) + (1 - r) * np.log(1 - p)).mean())


def hide(exam, bad):
    """a copy whose questions in `bad` subjects are left out of learning"""
    if not bad: return exam
    from .exam import Exam
    r = exam.right.copy(); r[:, np.isin(exam.area, [exam.area_names.index(b) for b in bad])] = -1
    return Exam(r, exam.items, exam.area, exam.area_names, exam.ability, exam.score, exam.official, exam.name)


def repaired(m, exam, Y, bad, students):
    """Chances for a paper whose published table is wrong for some subjects: those questions are fitted on the answers of `students`."""
    P = chances(m, exam, Y)
    if bad:
        from .calibrate import chance, fit_known
        j = np.isin(exam.area, [exam.area_names.index(b) for b in bad]); t = (students.ability - 500) / 100
        P[:, j] = chance(fit_known(students.right[:, j], t[:, exam.area[j]]), ((Y - 500) / 100)[:, exam.area[j]])
    return P
