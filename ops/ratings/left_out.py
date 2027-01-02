# History, not maintained: see docs/runs/2026-12-23-ratings.md
"""Do ratings corrected by our games predict games left out better than the published ones?
Writes corrected.md and published.md, the tables of both, into the folder given.
usage: left_out.py <games folder> <output folder>
"""

import sys

import numpy as np

import cr_generalist.ratings as R
from cr_generalist.loader import described, teachers_table, weigh

gs, _ = described(sys.argv[1])
c = R.correct(gs)
D = sys.argv[2]
open(D + "/corrected.md", "w").write(teachers_table(weigh(gs, c), c))
open(D + "/published.md", "w").write(teachers_table(weigh(gs, None), None))
r = R._Results(gs)
every = np.arange(len(r.score))
F = r.folds(every)
order = np.concatenate([o for _, o in F])
W = list(R.product(R.WIDTHS, repeat=3))
sq = np.array([sum(x * x for x in w) for w in W]) / 3200
third = np.array([w[2] for w in W])
base = r.loss(r.published, order)
res = {"chosen": [], "no preference": [], "no teacher-on-deck": [], "deck shifts only": []}
picks = []
pred = []
for k, o in F:
    L = np.array([sum(r.loss(r.fit(w, a), b).sum() for a, b in r.folds(k)) for w in W])
    for n, q in (
        ("deck shifts only", L + sq + 1e9 * (np.array([w[0] + w[2] for w in W]) > 0)),
        ("chosen", L + sq),
        ("no preference", L),
        ("no teacher-on-deck", L + sq + 1e9 * (third > 0)),
    ):
        w = W[int(np.argmin(q))]
        f = r.fit(w, k)
        res[n].append(r.loss(f, o))
        if n == "chosen":
            picks.append(w)
            pred.append(f)
res = {n: np.concatenate(v) for n, v in res.items()}


def say(n, d):
    print(f"{n}: {d.mean():.4f} +- {d.std() / len(d) ** 0.5:.4f}")


print(
    len(gs),
    "games",
    len(every),
    "fitted; widths",
    c.widths,
    "in folds",
    picks,
    "published loss",
    round(base.mean(), 4),
)
for n, v in res.items():
    say("better than published, " + n, base - v)
say("teacher-on-deck adds", res["no teacher-on-deck"] - res["chosen"])
say("teacher parts add to deck shifts", res["deck shifts only"] - res["chosen"])


def E(x):
    return 1 / (1 + np.exp(-x * R.POINT))


for t in sorted({t for _, t in r.cells}):
    is_t = np.array([x == t for _, x in r.cells])
    g = p = q = n = 0
    for (_, o), f in zip(F, pred, strict=False):
        a, b = r.pairs[o].T
        one = is_t[a] != is_t[b]
        s = np.where(is_t[a], 1, -1)[one]
        a, b = a[one], b[one]
        y = r.score[o][one]
        g += np.where(s > 0, y, 1 - y).sum()
        p += E(s * (r.published[a] - r.published[b])).sum()
        q += E(s * (f[a] - f[b])).sum()
        n += one.sum()
    print(
        f"{t}: {n} games, won {g / n:.1%}, published expects {p / n:.1%}, corrected (left "
        f"out) {q / n:.1%}"
    )
