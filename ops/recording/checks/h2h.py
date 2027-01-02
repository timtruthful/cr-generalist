# History, not maintained: see docs/runs/2026-12-28-second-recording.md
"""Head to head of a config's first two teachers: each deck pair and seed is played twice with the
seats swapped. The time starts with the first decision.
usage: h2h.py <config> <pairs> <seconds> [part/parts] [first pair]
"""

import os
import sys
import time
from collections import deque
from dataclasses import replace

import cr_generalist.generate as G
from cr_generalist.pace import Pace

cfg = G.Config.read(sys.argv[1])
pairs, limit = int(sys.argv[2]), float(sys.argv[3])
part, parts = map(int, sys.argv[4].split("/")) if len(sys.argv) > 4 else (0, 1)
first = int(sys.argv[5]) if len(sys.argv) > 5 else 0
a, b = (t.name for t in cfg.teachers[:2])
os.environ["OMP_NUM_THREADS"] = str(cfg.threads)
cfg = replace(cfg, games=2 * pairs, part=part, parts=parts)
t0 = None


def missing(self):
    self.share, self.given_up = 2 * len(range(part, pairs, parts)), 0
    done = {p.stem for p in self.folder.glob("*.npz")}
    self.done_before = 0
    out = []
    for i, g in enumerate(self.schedule.games(first + pairs)):
        if i < first or i % parts != part:
            continue
        for k, t in enumerate(((a, b), (b, a))):
            x = replace(
                g,
                id=f"h-{2 * i + k:06d}",
                index=2 * i + k,
                teachers=t,
                more_random="HOT" in os.environ,
            )
            if x.id not in done:
                out.append((x, 1))
    return deque(out)


G.Generator._missing = missing
real = Pace.wait


def wait(self, tell=lambda: None):
    global t0
    t0 = t0 or time.monotonic()
    if time.monotonic() - t0 > limit:
        self.stop("time is up")
    return real(self, tell)


Pace.wait = wait
n, why = G.generate(cfg, lambda line: None if " | " in line else print(line, flush=True))
print(
    f"part {part}/{parts}: {n} games in "
    f"{(time.monotonic() - (t0 or time.monotonic())) / 60:.1f} min, stopped: {why}"
)
