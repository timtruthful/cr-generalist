# History, not maintained: see docs/runs/2026-12-31-towerbench.md
"""The rating again from whole pairs of games drawn at random: is the tool's interval too narrow
because the two games of a pair go together? Reads /out/final/shards/*.jsonl. Takes 45 seconds.
"""

import collections
import glob
import json
import time

import numpy as np
from towerbench import local_fit as LF

snap = json.load(open("/tbcache/snapshots/17.456.261213/latest.json"))
P = collections.defaultdict(list)
rng = np.random.default_rng(0)
t = time.time()
for f in sorted(glob.glob("/out/final/shards/*.jsonl")):
    for row in open(f):
        r = json.loads(row)
        P[
            r["pair"][1] if "pair" in r else r["seats"][1 - r["seats"].index("__cand__")],
            r["matchup"],
        ].append(r)
by = collections.defaultdict(list)
for (o, _), v in P.items():
    by[o].append(v)
E = []
while time.time() - t < 45 and len(E) < 400:
    rec = [r for v in by.values() for i in rng.integers(len(v), size=len(v)) for r in v[i]]
    E.append(LF.fit_generalist_local(rec, "__cand__", snap)["elo"])
print(
    len(E),
    "resamples of whole pairs: se",
    np.std(E).round(1),
    "95%",
    np.quantile(E, [0.025, 0.975]).round(0),
    "(without the opponents' own uncertainty)",
)
s = [
    sum(r["score_seat0"] if r["seats"][0] == "__cand__" else 1 - r["score_seat0"] for r in v)
    for x in by.values()
    for v in x
]
print("pairs won 0, 1, 2:", collections.Counter(s))
