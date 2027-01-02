# History, not maintained: see docs/runs/2026-12-31-ppo-pilots.md
"""How often a version of a given true strength is promoted within 30 and 50 million decisions, when
only the newest games count. usage: window.py <games in the window>
"""

import sys

import numpy as np

z = 3.09
start = 400
w = int(sys.argv[1])
G = 3470
k = np.arange(start, G + 1)
m = np.minimum(k, w).astype(np.float32)
need = 0.5 + z * np.sqrt(0.25 / m + 0)  # start of the search


# the least number of wins in m games whose lower bound is over a half
def low(s, m):
    return (s + z * z / 2 / m - z * np.sqrt(s * (1 - s) / m + (z / 2 / m) ** 2)) / (1 + z * z / m)


least = {
    int(x): next(i for i in range(int(x) // 2, int(x) + 1) if low(i / x, x) > 0.5)
    for x in np.unique(m)
}
need = np.array([least[int(x)] for x in m], np.int16)
mi = m.astype(int)


def run(p, n, seed=0):
    rng = np.random.default_rng(seed)
    first = []
    for _ in range(n // 500):
        c = np.zeros((500, G + 1), np.int16)
        np.cumsum(rng.random((500, G), np.float32) < p, 1, out=c[:, 1:])
        ok = (c[:, k] - c[:, k - mi]) >= need
        first.append(np.where(ok.any(1), k[ok.argmax(1)], 10**6))
    return np.concatenate(first)


out = []
for p in (0.5, 0.52, 0.53, 0.54, 0.55, 0.57):
    f = run(p, 16000 if p == 0.5 else 3000)
    out.append(
        f"{p:.0%}: {(f <= 2080).mean():.1%} in 30M, {(f <= G).mean():.1%} in 50M, median "
        f"{np.median(f):.0f}"
    )
print("window", w, "|", " | ".join(out), flush=True)
