# History, not maintained: see docs/runs/2026-12-23-first-recording.md
"""Does this repo commit still plan exactly the games already recorded? usage: same_schedule.py
<config> <games folder>. Exit 1 if not.
"""

import os
import sys
from pathlib import Path

from cr_generalist.decks import card_facts
from cr_generalist.games import game_files, read_meta
from cr_generalist.generate import LEVEL, Config
from cr_generalist.tables import Tables

metas = [read_meta(f) for f in game_files(Path(sys.argv[2]))]
c = Config.read(sys.argv[1])
if metas:
    G = c.schedule(card_facts(Tables(os.environ["CRFORGE_TABLES"], LEVEL))).games(
        max(m["index"] for m in metas) + 1
    )
    bad = [
        m["id"]
        for m in metas
        if (g := G[m["index"]]).id != m["id"]
        or list(g.teachers) != [s["teacher"] for s in m["seats"]]
        or (m["attempt"] == 1 and g.seed != m["seed"])
        or any(
            list(d.cards) != s["cards"] or list(d.slots) != s["slots"]
            for d, s in zip(g.decks, m["seats"], strict=False)
        )
        or (g.swapped, g.more_random) != (m["swapped"], m["more_random"])
    ]
    if bad:
        sys.exit(
            f"{len(bad)} of {len(metas)} recorded games are not in this commit's schedule, "
            f"such as {bad[:3]}"
        )
print(f"all {len(metas)} recorded games are in this commit's schedule")
