# History, not maintained: see docs/runs/2026-12-31-towerbench.md
"""The rating of all games played so far, by the tool's own fit (local_fit.fit_generalist_local),
and the splits the report needs.
usage: rate.py <run name>[,<run name>...] [opponent,opponent...]   (needs no engine; reads
/out/<run>/shards/*.jsonl)
"""

import collections
import glob
import json
import math
import sys

from towerbench import local_fit as LF

snap = json.load(open("/tbcache/snapshots/17.456.261213/latest.json"))
only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 and sys.argv[2][0] != "-" else None
rec, seen = [], set()
for run in sys.argv[1].split(","):
    for f in sorted(glob.glob(f"/out/{run}/shards/*.jsonl")):
        for row in open(f):
            try:
                r = json.loads(row)
            except json.JSONDecodeError:
                continue
            opp = r["seats"][1 - r["seats"].index("__cand__")]
            if (run, r["game"]) in seen or only and opp not in only:
                continue
            seen.add((run, r["game"]))
            rec.append(r)
KNOWN = """
royal-hogs x-bow goblin-drill electro-giant golem lava-hound elixir-golem royal-giant hog-26
pump-bridge-spam mortar mk-wall-breakers miner-balloon giant-double-prince splashyard
three-musketeers gob-giant-sparky pump-bow ice-bow miner-rocket
""".split()
g = LF._extract_cand_games(rec, "__cand__")
print(
    len(rec),
    "games,",
    len(g),
    "count; faults",
    collections.Counter(str(r.get("fault"))[:60] for r in rec if r.get("fault")),
    "truncated",
    sum(bool(r.get("truncated")) for r in rec),
    "bot errors",
    sum(sum(r["bot_errors"]) for r in rec),
    "illegal",
    sum(sum(r["illegal"]) for r in rec if isinstance(r.get("illegal"), list)),
)
if not g:
    sys.exit()
fit = LF.fit_generalist_local(rec, "__cand__", snap)
ci = fit.get("elo_ci95")
print(
    "RATING",
    fit.get("elo"),
    "se",
    fit.get("elo_se"),
    "95%",
    ci,
    "| calibrated",
    fit.get("calibrated"),
)


def line(name, x):
    n = len(x)
    w = sum(r["y"] for r in x)
    p = w / n
    z = 1.96
    m = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    print(f"{name:42s} {n:4d} games {w:6.1f} won {p:6.1%}  ({m - h:.0%} to {m + h:.0%})")


line("all", g)
for o in sorted({r["opp_id"] for r in g}):
    line("vs " + o, [r for r in g if r["opp_id"] == o])
for a in (True, False):
    x = [r for r in g if (r["cand_deck"] in KNOWN) == a]
    nm = "our deck known" if a else "our deck not known"
    if x:
        line(nm, x)
        f2 = LF.fit_generalist_local(
            [r for r in rec if r["decks"][r["seats"].index("__cand__")] in KNOWN]
            if a
            else [r for r in rec if r["decks"][r["seats"].index("__cand__")] not in KNOWN],
            "__cand__",
            snap,
        )
        print("     tool's fit on these games alone:", f2.get("elo"), f2.get("elo_ci95"))
    for b in (True, False):
        y = [r for r in x if (r["opp_deck"] in KNOWN) == b]
        if y:
            line(f"  {nm}, enemy's {'known' if b else 'not known'}", y)
    for o in sorted({r["opp_id"] for r in x}):
        line(f"  {nm} vs {o}", [r for r in x if r["opp_id"] == o])
for s in (0, 1):
    line(f"seat {s}", [r for r in g if r["seat"] == s])
if "--decks" in sys.argv or len(g) > 250:
    for d in sorted({r["cand_deck"] for r in g}, key=lambda d: (d not in KNOWN, d)):
        line(("known " if d in KNOWN else "new   ") + d, [r for r in g if r["cand_deck"] == d])
json.dump(fit, open("/out/check/fit.json", "w"), default=str)
print({k: (v if len(str(v)) < 60 else "..") for k, v in fit.items()})
