# History, not maintained: see docs/runs/2026-12-28-second-recording.md
"""What old and new games together teach, before the new ones are played. The new games are the
real schedule of a config; the old ones are the first run's descriptions. Weights as in training
(ADR 0017: corrected ratings, balance(), at most 3 times the mean). A new game is taken to last
as long as the mean old one, and the ratings that training would correct by the new games are
taken to come out as given in <ratings.json> (deck -> teacher -> rating); without it the
config's own.
usage: influence.py <config> <old folder> <counts, comma separated> [ratings.json]
"""

import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from cr_generalist.decks import card_facts, training_decks
from cr_generalist.generate import LEVEL, Config
from cr_generalist.loader import Game, balance, described
from cr_generalist.ratings import correct
from cr_generalist.schedule import weights
from cr_generalist.tables import Tables

cfg = Config.read(sys.argv[1])
counts = [int(x) for x in sys.argv[3].split(",")]
if not os.path.exists("/out/old.pkl"):
    pickle.dump(
        described(sys.argv[2]), open("/out/old.pkl", "wb")
    )  # listing 20,000 games takes a minute
old, bad = pickle.load(open("/out/old.pkl", "rb"))
print(len(old), "old games,", bad, "unreadable")
mean = round(np.mean([g.decisions for g in old]))
sched = cfg.schedule(card_facts(Tables(os.environ["CRFORGE_TABLES"], LEVEL)))
if not os.path.exists("/out/corrected.json"):
    json.dump(correct(old).ratings, open("/out/corrected.json", "w"))
true = json.load(open("/out/corrected.json"))
given = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
for d, r in {
    d.id: {t.name: t.rating_on(d.id) for t in cfg.teachers} for d in training_decks()
}.items():
    for t, v in r.items():
        true[d].setdefault(t, v)
    if given:
        true[d].update(given.get(d, {}))
agreed = {d: weights(r) for d, r in true.items()}
every = sched.games(max(counts))
names = [t.name for t in cfg.teachers]


def show(title, games):
    dec, inf, seats, cap, own = Counter(), Counter(), Counter(), 0, Counter()
    for g in balance(
        [
            replace(
                g, agreed=tuple(agreed[b][t] for b, t in zip(g.bases, g.teachers, strict=False))
            )
            for g in games
        ]
    ):
        for t, w in zip(g.teachers, g.weights, strict=False):
            dec[t] += g.decisions
            inf[t] += g.decisions * w
            seats[t] += 1
            own[t] = max(own[t], w)
            cap += w >= 3
    D, total = sum(dec.values()), sum(inf.values())
    print(
        f"\n{title}: {len(games)} games, {cap / 2 / len(games):.1%} of seats at the cap, mean "
        f"weight {total / D:.2f}"
    )
    for t in sorted(dec, key=lambda t: -inf[t]):
        print(
            f"   {t:18} seats {seats[t]:6} decisions {dec[t] / D:6.1%}  influence "
            f"{inf[t] / total:6.1%}  loss weight mean {inf[t] / dec[t]:.2f} most {own[t]:.2f}"
        )
    # how many decisions the loss effectively rests on: (sum of weights)^2 / sum of squares
    w = np.array(
        [
            x
            for g in balance(
                [
                    replace(
                        g,
                        agreed=tuple(
                            agreed[b][t] for b, t in zip(g.bases, g.teachers, strict=False)
                        ),
                    )
                    for g in games
                ]
            )
            for x in g.weights
        ]
    )
    print(f"   counts as {w.sum() ** 2 / (w**2).sum() / 2:,.0f} games of equal weight")


show("old alone", old)
for n in counts:
    new = [
        Game(
            "",
            g.id,
            mean,
            (1.0, 1.0),
            0,
            g.teachers,
            tuple(d.id for d in g.decks),
            tuple(d.base for d in g.decks),
            (0, 0),
            (mean, mean),
        )
        for g in every[:n]
    ]
    print(
        f"\n{n} new games, seats by teacher:",
        ", ".join(
            f"{t} {k / 2 / n:.1%}"
            for t, k in Counter(t for g in new for t in g.teachers).most_common()
        ),
    )
    show(f"old + {n} new", old + new)
target = defaultdict(float)
for w in agreed.values():
    for t, x in w.items():
        target[t] += x / sum(w.values()) / len(agreed)
print(
    "\nagreed influence, no cap:",
    ", ".join(f"{t} {x:.1%}" for t, x in sorted(target.items(), key=lambda z: -z[1])),
)
