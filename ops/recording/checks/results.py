# History, not maintained: see docs/runs/2026-12-28-second-recording.md
"""Results of matches played by h2h.py. usage: results.py <folder> ... [--decks]"""

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from cr_generalist.games import game_files, read_meta


def gap(p):
    return 400 * math.log10(min(max(p, 0.005), 0.995) / (1 - min(max(p, 0.005), 0.995)))


decks = "--decks" in sys.argv
for d in [a for a in sys.argv[1:] if a[0] != "-"]:
    ms = [read_meta(f) for f in game_files(d)]
    ids = Counter(m["index"] // 2 for m in ms)
    ms = [m for m in ms if ids[m["index"] // 2] == 2]
    if not ms:
        print(d, "no pairs")
        continue
    f0 = min(ms, key=lambda m: m["index"])
    a, b = (x["teacher"] for x in f0["seats"])
    by, dk, use, seat = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    no = Counter()
    for m in ms:
        s = [x["teacher"] for x in m["seats"]].index(a)
        v = 0.5 if m["result"] == "draw" else float(m["result"] == f"seat{s}")
        by[m["index"] // 2].append(v)
        seat[s].append(v)
        dk[m["seats"][s]["base_deck"]].append(v)
        for x in m["seats"]:
            use[x["teacher"]].append(
                (
                    sum(x["plays"].values()),
                    x["abilities"],
                    x["waits"] / x["decisions"],
                    x["mean_elixir"],
                    x["full_elixir"],
                    x["could_act"] / x["decisions"],
                )
            )
            no.update({(x["teacher"], k): n for k, n in x["refused"].items()})
    v = np.array([np.mean(x) for x in by.values()])
    p, e = v.mean(), 1.96 * v.std(ddof=1) / math.sqrt(len(v))
    print(
        f"{Path(d).name}: {a} against {b}: {p:.1%} +- {e:.1%} ({len(ms)} games); rating gap "
        f"{gap(p):+.0f} ({gap(p - e):+.0f} to {gap(p + e):+.0f}); seat 0 "
        f"{np.mean(seat[0]):.0%}, seat 1 {np.mean(seat[1]):.0%}; draws "
        f"{sum(m['result'] == 'draw' for m in ms)}"
    )
    for t, u in use.items():
        u = np.mean(u, 0)
        print(
            f"   {t:15} cards {u[0]:.1f} abilities {u[1]:.2f} waits {u[2]:.1%} elixir "
            f"{u[3]:.2f} full {u[4]:.1%} could act {u[5]:.0%} refused "
            f"{ {k: n for (q, k), n in no.items() if q == t} }"
        )
    if decks:
        print(
            "   by deck of",
            a + ":",
            ", ".join(
                f"{k} {np.sum(x):g}/{len(x)}"
                for k, x in sorted(dk.items(), key=lambda z: -np.mean(z[1]))
            ),
        )
