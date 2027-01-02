# History, not maintained: see docs/runs/2026-12-31-ppo-pilots.md
"""How often a version that is no better is promoted within 30M decisions, by z and by how often it
is looked at.
"""

import sys

import numpy as np

rng = np.random.default_rng(int(sys.argv[1]))
runs = 20000


def low(s, n, z):
    p = s / n
    return (p + z * z / (2 * n) - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (
        1 + z * z / n
    )


def high(s, n, z):
    return 1 - low(n - s, n, z)


def go(p, total, z, every, least=400, newest=600):
    x = rng.random((runs, total)) < p
    c = np.concatenate([np.zeros((runs, 1), int), x.cumsum(1)], 1)
    hit = np.zeros(runs, bool)
    when = np.full(runs, total + 1)
    for n in range(least, total + 1, every):
        k = min(n, newest)
        ok = low(c[:, n] - c[:, n - k], k, z) > 0.5
        when[ok & ~hit] = n
        hit |= ok
    return hit.mean(), np.median(when)


def back(p, total, z=2.326):
    x = rng.random((runs, total)) < p
    c = np.concatenate([np.zeros((runs, 1), int), x.cumsum(1)], 1)
    hit = np.zeros(runs, bool)
    for n in range(200, total + 1):
        hit |= high(c[:, n] - c[:, n - 200], 200, z) < 0.45
    return hit.mean()


for total in (1800, 2500):
    for z in (2.326, 2.576, 2.807, 2.878, 3.09):
        print(
            total,
            "z",
            z,
            "looks every 1/25/100:",
            *(f"{go(0.5, total, z, e)[0]:.1%}" for e in (1, 25, 100)),
            flush=True,
        )
for p in (0.53, 0.55, 0.57, 0.6):
    print(
        "true",
        p,
        *(
            f"z{z}: {go(p, 2000, z, 1)[0]:.0%} median {go(p, 2000, z, 1)[1]:.0f}"
            for z in (2.326, 2.878, 3.09)
        ),
    )
print(
    "rolled back by chance in 2000 games: at .5",
    back(0.5, 2000),
    "at .47",
    back(0.47, 2000),
    "at .40",
    back(0.4, 2000),
    "at .35",
    back(0.35, 1000),
)
