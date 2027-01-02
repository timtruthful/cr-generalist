# History, not maintained: see docs/runs/2026-12-28-second-recording.md
"""The teachers' levels on the scale of 21 December from the head-to-heads. usage: level.py <h2h
folder>/<match> ...
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from cr_generalist.games import game_files, read_meta

F = Path("/configs")
OLD = json.load(open(F / "ratings-old.json"))["bots"]
NEW = json.load(open(F / "board-27dec.json"))
names = {
    "golemsmash-v1": "golemsmash",
    "golemsmash-v2": "golemsmash v2",
    "kylmaro": "kylmaro (plan c u280)",
    "plan-c": "plan c entityv2",
}
cor = json.load(open("/configs/out/corrected.json"))
boards = {"mastermind-v1": "Mastermind v1", "ss-babaaini": "Ss-babaaini", "ss-delay": "Ss-babaaini"}


def board(t, d):
    b = boards[t]
    return NEW["decks"][d][b] if d in NEW["decks"] and d != "giant" else NEW["overall"][b]


def old(t, d):
    return cor[d][t]


rows = []
for d in sys.argv[1:]:
    for f in game_files(d):
        m = read_meta(f)
        a, b = m["seats"]
        rows.append(
            (
                a["teacher"],
                a["base_deck"],
                b["teacher"],
                b["base_deck"],
                {"draw": 0.5, "seat0": 1.0}.get(m["result"], 0.0),
            )
        )
new = sorted({t for r in rows for t in (r[0], r[2]) if t in boards})
s = {t: 0.0 for t in new}


def rate(t, d):
    return board(t, d) + s[t] if t in boards else old(t, d)


k = math.log(10) / 400
for _ in range(60):
    for t in new:
        g = h = 0.0
        for a, da, b, db, v in rows:
            if t in (a, b) and a != b:
                sign = 1 if t == a else -1
                p = 1 / (1 + math.exp(-k * (rate(a, da) - rate(b, db))))
                g += sign * (v - p)
                h += k * p * (1 - p)
        s[t] += g / h
        err = 1 / math.sqrt(h * k)
        if _ == 59:
            print(
                f"{t}: every deck's rating of 27 December changed by {s[t]:+.0f} +- "
                f"{1.96 * err:.0f} (95%) agrees best with these games; overall "
                f"{NEW['overall'][boards[t]] + s[t]:.0f} on the scale of 21 December"
            )
by = defaultdict(list)
for a, da, b, db, v in rows:
    if a in boards or b in boards:
        x, y, w = (a, b, v) if a in boards else (b, a, 1 - v)
        e = 1 / (1 + math.exp(-k * (rate(x, da if x == a else db) - rate(y, db if x == a else da))))
        by[x, y].append((w, e))
for q, v in sorted(by.items()):
    v = np.array(v)
    print(
        f"   {q[0]} against {q[1]}: scored {v[:, 0].mean():.1%} in {len(v)}, these ratings "
        f"say {v[:, 1].mean():.1%}"
    )
json.dump({t: round(x) for t, x in s.items()}, open("/out/shift.json", "w"))
