# History, not maintained: see docs/runs/2026-12-31-ppo-pilots.md
"""Do the tower lead and the winner agree for both seats? Real battles in which only one seat ever
plays, and at random: it must win. On the CPU, without a network. Takes 50 seconds.
"""

import os
import time

import numpy as np

from cr_generalist.decks import card_facts, settle, training_decks
from cr_generalist.generate import open_battle
from cr_generalist.layout import Layout
from cr_generalist.selfplay import Towers
from cr_generalist.tables import Tables

f = card_facts(Tables(os.environ["CRFORGE_TABLES"], 11))
pop = [settle(d, f) for d in training_decks()]
rng = np.random.default_rng(0)
b = open_battle(False)
la = Layout(b.metadata)
tw = Towers(la)
rows = []

t0 = time.time()
while time.time() - t0 < 50:
    x, y = pop[rng.integers(20)], pop[rng.integers(20)]
    b.reset([int(rng.integers(2**31 - 1))], x.cards, y.cards, x.slots, y.slots)
    lead = [float(tw.lead(b.observations[0, 0]))]
    bad = 0
    act = int(rng.integers(2))  # only this seat ever plays: it must win
    while not b.dones[0]:
        a = np.zeros((1, 2), np.int32)
        o = np.flatnonzero(b.masks[0, act][: la.first_ability])
        if len(o) > 1 and rng.random() < 0.2:
            a[0, act] = rng.choice(o[1:])
        b.step(a)
        lead.append(float(tw.lead(b.observations[0, 0])))
        bad += abs(lead[-1] + float(tw.lead(b.observations[0, 1]))) > 1e-9
    rows.append((act, b.info(0)["winner"], round(lead[-1], 2), bad, len(lead)))
r = np.array(rows)
print(
    len(r),
    "games in which one seat never plays; that the other wins:",
    (r[:, 0] == r[:, 1]).sum(),
    "| the lead (seat 0's view) has its sign:",
    ((r[:, 2] > 0) == (r[:, 0] == 0)).sum(),
    "| steps where the seats disagree on the lead:",
    r[:, 3].sum(),
)
