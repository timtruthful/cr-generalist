# History, not maintained: see docs/runs/2026-12-23-first-recording.md
"""How each teacher scored against its rating, in normal and in more random games, and by deck for
two of them. usage: split.py <games folder>
"""

import math
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from cr_generalist.games import game_files, read_meta

ms = list(ThreadPoolExecutor(3).map(read_meta, list(game_files(sys.argv[1]))))


def E(a, b):
    return 1 / (1 + 10 ** ((b - a) / 400))


d = defaultdict(list)
print({k: v for k, v in ms[0].items() if k != "layout"})
for m in ms:
    for s in (0, 1):
        a, b = m["seats"][s], m["seats"][1 - s]
        if a["teacher"] == b["teacher"]:
            continue
        v = ({"draw": 0.5, f"seat{s}": 1.0}.get(m["result"], 0.0), E(a["rating"], b["rating"]))
        k = (
            "both hot"
            if a["more_random"] and b["more_random"]
            else "hot"
            if a["more_random"]
            else "enemy hot"
            if b["more_random"]
            else "normal"
        )
        d[a["teacher"], k].append(v)
        if k == "normal":
            d[
                a["teacher"],
                "normal "
                + ("swapped" if a["deck"] != a.get("base_deck", a["deck"]) else "popular"),
            ].append(v)
            if a["teacher"] in ("plan-c", "golemsmash-v2"):
                d["  " + a["teacher"], a.get("base_deck", a["deck"])].append(v)
for k, v in sorted(d.items()):
    v = np.array(v)
    n = len(v)
    g, w = v.mean(0)
    sd = math.sqrt((v[:, 1] * (1 - v[:, 1])).sum()) / n
    gap = 400 * math.log10(max(g, 0.02) / (1 - min(g, 0.98))) - 400 * math.log10(w / (1 - w))
    print(f"{k[0]:18}{k[1]:18}{n:5} {g:6.1%} want {w:6.1%} z {(g - w) / sd:+.2f} elo {gap:+.0f}")
