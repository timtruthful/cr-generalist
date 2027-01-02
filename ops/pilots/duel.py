# History, not maintained: see docs/runs/2026-12-31-ppo-pilots.md
"""Two networks against each other, apart from the trainer's code: every deal twice with the seats
changed over, every game begun is finished and counted. usage: duel.py <a> <b> <pairs> [battles]
[mirror]    a, b: weights or state files in /kept or /ours
"""

import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import torch

from cr_generalist.cardtable import CardTable
from cr_generalist.decks import card_facts, random_deck, settle, swap, test_decks, training_decks
from cr_generalist.generate import open_battle
from cr_generalist.layout import Layout
from cr_generalist.mirror import Mirror
from cr_generalist.model import Model
from cr_generalist.tables import Tables


def main():
    global LEAN
    LEAN = float(os.environ.get("LEAN", 0))
    a, b, pairs = sys.argv[1], sys.argv[2], int(sys.argv[3])
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 96
    mir = "mirror" in sys.argv
    torch.set_num_threads(2)
    os.nice(5)
    torch.manual_seed(1)
    rng = np.random.default_rng(int(os.environ.get("SEED", 5)))
    facts = card_facts(Tables(os.environ["CRFORGE_TABLES"], 11))
    table = CardTable.load(os.environ["CARD_TABLE"])
    B = [open_battle(False, 1) for _ in range(N)]
    la = Layout(B[0].metadata)

    def load(f):
        s = torch.load(f, map_location="cpu", weights_only=True)
        m = Model.load(os.environ["BASE"], la, table)
        m.load_state_dict(s["model"] if "model" in s else s["weights"])
        m.config = replace(m.config, stat_hide_probability=0.0)
        return m.cuda().eval()

    nets = [load(a), load(b)]
    mi = Mirror(la, table)
    pop = [settle(d, facts) for d in training_decks()]
    cards = sorted({c for d in pop for c in d.cards})
    T = test_decks()
    used = Counter()
    deals = []
    for i in range(pairs):
        u = rng.random()
        kind = "popular" if u < 0.6 else "swapped" if u < 0.85 else "random"
        d = [
            random_deck(cards, facts, T, rng) if kind == "random" else pop[rng.integers(20)]
            for _ in (0, 1)
        ]
        if kind == "swapped":
            d = [swap(x, int(rng.integers(1, 4)), cards, facts, T, used, rng) for x in d]
        deals += [
            (
                i,
                kind,
                int(rng.integers(2**31 - 1)),
                d[::-1] if first and os.environ.get("EXCHANGE") else d,
                first,
                [bool(mir and rng.random() < 0.5) for _ in (0, 1)],
            )
            for first in (0, 1)
        ]
    queue = deals[::-1]
    at = [None] * N
    age = [0] * N
    done = []
    S = nets[0].initial_state(2 * N)
    start = np.ones(2 * N, bool)
    pool = ThreadPoolExecutor(2)
    t0 = time.time()
    stats = np.zeros((2, 3))
    while True:
        for i in range(N):
            if at[i] is None and queue:
                g = at[i] = queue.pop()
                B[i].reset([g[2]], g[3][0].cards, g[3][1].cards, g[3][0].slots, g[3][1].slots)
                start[2 * i : 2 * i + 2] = True
                age[i] = 0
        live = [i for i in range(N) if at[i]]
        if not live:
            break
        act = np.zeros(2 * N, np.int64)
        cnt = max(
            max(int(B[i].observations[0, s, la.one("entity_count")]) for s in (0, 1)) for i in live
        )
        w = la.header_ints + max(cnt, 1) * la.entity_ints
        for n in (0, 1):  # network n sits in seat `first` for a, the other for b
            rows = np.array([2 * i + (at[i][4] if n == 0 else 1 - at[i][4]) for i in live])
            o = np.stack([B[r // 2].observations[0, r % 2, :w] for r in rows])
            m = np.stack([B[r // 2].masks[0, r % 2] for r in rows])
            mm = np.array([at[r // 2][5][r % 2] for r in rows])
            oo = o.copy()
            if mm.any():
                m[mm] = mi.masks(m[mm], o[mm])
                oo[mm] = mi.observations(o[mm])
            r = torch.from_numpy(rows).cuda()
            with torch.no_grad():
                out = nets[n].step(
                    torch.from_numpy(oo).cuda(),
                    torch.from_numpy(m).cuda(),
                    tuple(p[:, r] for p in S),
                    torch.from_numpy(start[rows]).cuda(),
                    *((None, torch.full((len(rows),), LEAN).cuda()) if n == 0 and LEAN else ()),
                )
                x, _ = out.policy.choose()
            for p, q in zip(S, out.state, strict=False):
                p[:, r] = q
            x = x.cpu().numpy()
            if mm.any():
                x[mm] = mi.actions(x[mm], oo[mm])
            act[rows] = x
            stats[n] += [
                len(rows),
                ((x > 0) & (x < la.first_ability)).sum(),
                (o[:, la.one("elixir")] >= la.max_elixir * la.scales["elixir_scale"]).sum(),
            ]
        start[:] = False

        def go(k, live=live, act=act):
            for i in live[k::2]:
                B[i].step(act[2 * i : 2 * i + 2][None].astype(np.int32))

        list(pool.map(go, (0, 1)))
        for i in live:
            age[i] += 1
            if B[i].dones[0]:
                f = B[i].info(0)
                g = at[i]
                assert not f["fault"] and not f["illegal_0"] and not f["illegal_1"], f
                win = {0: 1.0, 1: 0.0}.get(f["winner"], 0.5)
                score = win if g[4] == 0 else 1 - win

                def h(s, k, i=i):
                    return sum(
                        max(int(B[i].observations[0, s, la.one(f"{k}_{t}_hp")]), 0)
                        for t in ("king", "left", "right")
                    )

                if len(done) % 40 == 39:
                    print(
                        len(done) + 1,
                        "done,",
                        sum(d[3] for d in done),
                        round(time.time() - t0),
                        "s",
                        flush=True,
                    )
                lead = h(0, "own") - h(0, "enemy")
                same = (h(1, "enemy") - h(1, "own")) == lead
                done.append(
                    (g[0], g[1], g[4], score, age[i], g[5][g[4]], (win - 0.5) * lead >= 0, same)
                )
                at[i] = None
    s = np.array([d[3] for d in done])
    by = {}
    for d in done:
        by.setdefault(d[0], []).append(d[3])
    pm = np.array([np.mean(v) for v in by.values()])
    se = pm.std(ddof=1) / len(pm) ** 0.5
    print(
        f"lean {LEAN:+g}: {os.path.basename(a)} against {os.path.basename(b)}: {s.sum():g} of "
        f"{len(s)} = {s.mean():.1%}, 95% {pm.mean() - 1.96 * se:.1%} to "
        f"{pm.mean() + 1.96 * se:.1%} (over pairs); {time.time() - t0:.0f} s"
    )

    def show(n, q):
        print(
            f"   {n}: "
            + ", ".join(
                f"{k} {np.mean([d[3] for d in done if q(d) == k]):.0%} of "
                f"{sum(q(d) == k for d in done)}"
                for k in sorted({q(d) for d in done}, key=str)
            )
        )

    show("decks", lambda d: d[1])
    show("seat", lambda d: d[2])
    show("a mirrored", lambda d: d[5])
    L = sorted(d[4] for d in done)
    show(
        "length third",
        lambda d: int(np.searchsorted([L[len(L) // 3], L[2 * len(L) // 3]], d[4], side="right")),
    )
    print(
        f"   winner has more tower hp left: {100 * np.mean([d[6] for d in done]):.1f}%; both "
        f"seats agree on the lead: {100 * np.mean([d[7] for d in done]):.1f}%; mean length "
        f"{np.mean([d[4] for d in done]):.0f}"
    )
    print(
        "   cards a seat-game a {:.1f} b {:.1f}; share of decisions at a full bar a {:.2f}% "
        "b {:.2f}%".format(*(stats[:, 1] / len(done)), *(100 * stats[:, 2] / stats[:, 0])),
        flush=True,
    )


main()
