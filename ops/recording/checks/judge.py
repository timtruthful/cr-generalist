# History, not maintained: see docs/runs/2026-12-23-first-recording.md
"""Judges a folder of recorded games. usage: judge.py <folder> [processes] [games to replay in
crforge]
Every game: loads, passes games.problems, encodes, mirrors (twice gives it back), the play delay
seen from both seats, and whether the saved probabilities agree with what was played. Then
results per teacher, pair and seat against the ratings.
"""

import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cr_generalist.games import game_files, problems, read_game


def look(path):
    import torch

    torch.set_num_threads(1)
    global KEEP
    from cr_generalist import CardTable, Mirror
    from cr_generalist.encoder import Encoder

    g = read_game(path)
    la = g.layout
    H, out = (
        la.header,
        {
            "file": path.name,
            "wrong": problems(g),
            "cal": [],
            "delay": Counter(),
            "appear": Counter(),
            "lost": Counter(),
        },
    )
    if "KEEP" not in globals():
        table = CardTable.load(os.environ["CARD_TABLE"])
        KEEP = (Mirror(la, table), Encoder(la, table))
    mirror, encoder = KEEP
    T = la.tiles

    def finite(o):
        with torch.no_grad():
            e = encoder(torch.from_numpy(o[::4].copy()))
        return all(
            torch.isfinite(x).all()
            for x in (
                e.situation,
                e.hand.numbers,
                e.units.numbers,
                e.enemy_plays.numbers,
                e.deck.numbers,
            )
        )

    plays = []
    for s, seat in enumerate(g.seats):
        o, m, a = seat.observations, seat.masks, seat.actions
        tick = o[:, la.one("tick")]
        if not finite(o):
            out["wrong"].append(f"seat {s}: encoding is not finite")
        mo, mm, ma, _ = mirror.game(o, m, a, probability=1.0, rng=np.random.default_rng(0))
        bo, bm, ba, _ = mirror.game(mo, mm, ma, probability=1.0, rng=np.random.default_rng(0))
        if not finite(mo):
            out["wrong"].append(f"seat {s}: the mirrored encoding is not finite")
        if not ((bo == o).all() and (bm == m).all() and (ba == a).all()):
            out["wrong"].append(f"seat {s}: mirrored twice differs")
        if not mm[np.arange(len(ma)), ma].all():
            out["wrong"].append(f"seat {s}: a mirrored action is closed")
        if (np.diff(tick) != 5).any():
            out["wrong"].append(f"seat {s}: decisions are not 5 ticks apart")
        card = np.flatnonzero((a > 0) & (a < la.first_ability))
        plays.append(
            {int(tick[t]): la.vocabulary[o[t, H["hand_card"][(a[t] - 1) // T]]] for t in card}
        )
        # own new units: the first decision at which a unit of the seat's own that is still
        # deploying is shown, after a play with no other waiting
        rows = o[:, la.header_ints :].reshape(len(o), la.max_entities, la.entity_ints)
        E = la.entity
        known = set()
        new = np.zeros(len(o), bool)
        for t in range(len(o)):
            r = rows[t, : o[t, la.one("entity_count")]]
            mine = r[(r[:, E["kind"]] == la.kinds["character"]) & (r[:, E["side"]] == 0)]
            ids = set(mine[:, E["id"]].tolist())
            fresh = ids - known
            new[t] = any(
                i in fresh and d > 0
                for i, d in zip(
                    mine[:, E["id"]].tolist(), mine[:, E["deploy_ms"]].tolist(), strict=False
                )
            )
            known |= ids
        for t in card:
            if ((a[max(0, t - 5) : t] == 0).all()) and (a[t + 1 : t + 5] == 0).all():
                n = np.flatnonzero(new[t + 1 : t + 8])
                if len(n):
                    out["appear"][int(tick[t + 1 + n[0]] - tick[t])] += 1
        about = g.meta["seats"][s]
        f = about["temperature_used"] / about["temperature"]

        def hot(p, f=f):
            q = np.where(p > 0, p, 0).astype(float) ** (1 / f)
            return q / q.sum(-1, keepdims=True)

        if seat.probs_kind.all():
            p = seat.p_act.astype(float)
            acted = a > 0
            sums = {"act": (acted.sum(), p.sum(), (p * (1 - p)).sum())}
            which = np.where(a >= la.first_ability, a - la.first_ability + 4, (a - 1) // T)
            q = hot(seat.p_option[acted])
            i = which[acted]

            def two(q, i):
                return (
                    q[np.arange(len(i)), i].sum(),
                    (q**2).sum(),
                    ((q**3).sum(-1) - (q**2).sum(-1) ** 2).sum(),
                )

            if acted.any():
                sums["card"] = two(q, i)
            if len(card):
                sums["tile"] = two(hot(seat.p_tile[card]), (a[card] - 1) % T)
            out["cal"].append((about["teacher"], about["more_random"], sums))
            out["probs"] = True
        if about["more_random"] and not seat.probs_kind.all():
            out["wrong"].append(f"seat {s}: more random without probabilities")
    # the enemy's screen: each play at its run tick, exactly 20 after its decision
    for s in (0, 1):
        o = g.seats[1 - s].observations
        tick = o[:, la.one("tick")]
        ran = {}
        for t in range(len(o)):
            n = o[t, la.one("enemy_play_count")]
            for k in range(min(n, len(H["enemy_play_ticks"]))):
                ran.setdefault(
                    int(n - k),
                    (
                        int(tick[t] - o[t, H["enemy_play_ticks"][k]]),
                        la.vocabulary[o[t, H["enemy_play_card"][k]]]
                        if o[t, H["enemy_play_card"][k]] >= 0
                        else None,
                    ),
                )
        given = dict(plays[s])
        for r, _name in ran.values():
            hit = r - 20 in given
            out["delay"]["20 ticks" if hit else "other"] += 1
            if hit:
                given.pop(r - 20)
        for t0, _name in given.items():
            out["lost"][
                "battle over"
                if t0 + 20 >= g.meta["end_tick"]
                else "refused"
                if g.meta["seats"][s]["refused"]
                else "not seen"
            ] += 1
    out["meta"] = {k: v for k, v in g.meta.items() if k != "layout"}
    return out


def replay(path):
    from cr_generalist.battles import open_battles

    g = read_game(path)
    m = g.meta
    b = open_battles(1, decision_ticks=5, level=11, tower_level=11, mask_version=2)
    b.set_autoreset(False)
    a, z = m["seats"]
    b.reset([m["seed"]], a["cards"], z["cards"], a["slots"], z["slots"])
    n = len(g.seats[0])
    for t in range(n):
        for s in (0, 1):
            if (
                not (b.observations[0, s] == g.seats[s].observations[t]).all()
                or not ((b.masks[0, s] != 0) == g.seats[s].masks[t]).all()
            ):
                return f"{path.name}: DIFFERS at decision {t}, seat {s}"
        if b.dones[0]:
            return f"{path.name}: ended early"
        b.step(np.array([[g.seats[0].actions[t], g.seats[1].actions[t]]], np.int32))
    i = b.info(0)
    same = (
        bool(b.dones[0])
        and [i["crowns_0"], i["crowns_1"]] == m["crowns"]
        and i["tick"] == m["end_tick"]
    )
    result = "identical" if same else "DIFFERS"
    return f"{path.name}: all {2 * n} observations and masks identical, result {result}"


def main():
    from pathlib import Path

    folder, workers, again = (
        Path(sys.argv[1]),
        int(sys.argv[2]) if len(sys.argv) > 2 else 3,
        int(sys.argv[3]) if len(sys.argv) > 3 else 0,
    )
    files = list(game_files(folder))
    json.loads((folder / "run.json").read_text())["teachers"]
    with ProcessPoolExecutor(workers) as pool:
        L = list(pool.map(look, files, chunksize=2))
        again = (
            list(pool.map(replay, files[:: max(1, len(files) // again)][:again])) if again else []
        )
    bad = [(x["file"], x["wrong"]) for x in L if x["wrong"]]
    print(f"{len(L)} games loaded, encoded and mirrored; {len(bad)} with a problem")
    [print("  ", *b) for b in bad[:10]]

    def add(k):
        return sum((x[k] for x in L), Counter())

    print(
        "plays on the enemy's screen, ticks after the decision:",
        dict(add("delay")),
        "| own unit first shown after:",
        dict(sorted(add("appear").items())),
        "| never ran:",
        dict(add("lost")),
    )
    cal = defaultdict(lambda: np.zeros(3))
    seats = Counter()
    for x in L:
        for t, hot, sums in x["cal"]:
            seats[t, hot] += 1
            for k, v in sums.items():
                cal[t, hot, k] += v
    print("probabilities against play (z is in standard deviations; |z| over 3 would be wrong)")
    for (t, hot, k), (got, want, var) in sorted(cal.items()):
        print(
            f"   {t:17} {'more random' if hot else 'own':11} {k:5} played {got:9.1f} expected "
            f"{want:9.1f} z {(got - want) / math.sqrt(max(var, 1e-9)):+.2f}  ({seats[t, hot]} "
            f"seats)"
        )

    def pts(m, s):
        return {"draw": 0.5, f"seat{s}": 1.0}.get(m["result"], 0.0)

    def E(a, b):
        return 1 / (1 + 10 ** ((b - a) / 400))

    pair, one, side = defaultdict(list), defaultdict(list), defaultdict(list)
    for x in L:
        m = x["meta"]
        r = [z["rating"] for z in m["seats"]]
        for s in (0, 1):
            me, you = m["seats"][s]["teacher"], m["seats"][1 - s]["teacher"]
            v = (pts(m, s), E(r[s], r[1 - s]))
            if me < you:
                pair[me, you].append(v)
            if me != you:
                one[me].append(v)
            side[me, s].append(v)

    def line(name, v):
        v = np.array(v)
        n = len(v)
        got, want = v.mean(0)
        sd = math.sqrt(max((v[:, 1] * (1 - v[:, 1])).sum(), 1e-9)) / n
        return (
            f"   {name:36} {n:5} games  scored {got:6.1%} +- {1.96 * sd:5.1%}  "
            f"ratings say {want:6.1%}  z {(got - want) / sd:+.2f}"
        )

    print("pairs")
    [print(line(" - ".join(k), v)) for k, v in sorted(pair.items())]
    print("against other teachers")
    [print(line(k, v)) for k, v in sorted(one.items())]
    print("by seat")
    [print(line(f"{k[0]} seat {k[1]}", v)) for k, v in sorted(side.items())]
    s0 = np.array([pts(x["meta"], 0) for x in L])
    print(f"seat 0 scores {s0.mean():.1%} +- {1.96 * s0.std() / math.sqrt(len(s0)):.1%}")
    for t in again:
        print("replayed", t)


if __name__ == "__main__":
    main()
