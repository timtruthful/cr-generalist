"""Is crforge left-right symmetric? Plays each card and its mirror on one seed and compares.

Two battles start from the same seed with the same decks. One gets some plays, the other the
mirrored plays, and the second battle's observation is compared with the mirrored observation of
the first as the ticks go by.

    python scripts/check_symmetry.py --out cards.json              # every card and form
    python scripts/check_symmetry.py --games 60 --out games.json   # whole random games

Needs CRFORGE_INSTALL, CRFORGE_TABLES and CARD_TABLE (see the README).
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from cr_generalist.battles import EVOLUTION, HERO, open_battles
from cr_generalist.cardtable import CardTable
from cr_generalist.layout import Layout
from cr_generalist.mirror import Mirror

FILLERS = ("Zap", "Snowball", "Log", "Rage", "GoblinCurse", "Arrows", "Vines", "Earthquake")
"""the rest of a tested card's deck: played to bring an evolution round, and leaving nothing"""
ENEMY = ("Knight", "Archer", "Musketeer", "MiniPekka", "Valkyrie", "Bomber", "Minions", "Giant")
SPOTS = ((3, 9, False), (7, 12, True), (14, 6, True))
"""column and row a card is played at, and whether the enemy answers with a troop"""
SAME, SMALL = 2, 500
"""position gaps, in thousandths of a tile, called the same and called small"""


class Compare:
    """How far a battle is from the mirror of another."""

    def __init__(self, layout: Layout, mirror: Mirror):
        self.la, self.mirror = layout, mirror
        e = layout.entity
        self.key = [e[n] for n in ("kind", "side", "row")]
        self.place = [e[n] for n in ("x", "y")]
        self.health = [e[n] for n in ("hp", "shield")]
        self.kinds = [layout.kinds[k] for k in ("character", "tower", "area")]

    def _rows(self, observation):
        la = self.la
        count = int(observation[la.one("entity_count")])
        rows = observation[la.header_ints :][: count * la.entity_ints].reshape(count, -1)
        return rows[np.isin(rows[:, la.entity["kind"]], self.kinds)]

    def __call__(self, plain, other) -> tuple[list[str], float, float]:
        """The units only one side has, the largest gap between two paired units' places, and
        between their hit points. Projectiles are left out: their effect shows in the rest."""
        a, b = self._rows(self.mirror.observations(plain)), self._rows(other)
        groups = defaultdict(lambda: ([], []))
        for which, rows in enumerate((a, b)):
            for row in rows:
                groups[tuple(row[self.key])][which].append(row)
        lone, far, hurt = [], 0.0, 0.0
        for (_, _, name), (mine, theirs) in groups.items():
            if len(mine) != len(theirs):
                lone.append(self.la.vocabulary[name] if name >= 0 else "trail")
                continue
            p, q = np.array(mine), np.array(theirs)
            gaps = np.linalg.norm(p[:, None][..., self.place] - q[None][..., self.place], axis=-1)
            for _ in mine:
                i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
                far = max(far, gaps[i, j])
                hurt = max(hurt, np.abs(p[i][self.health] - q[j][self.health]).max())
                gaps[i], gaps[:, j] = np.inf, np.inf
        return lone, float(far), float(hurt)


def towers(la: Layout, observation) -> np.ndarray:
    names = [f"{s}_{t}_hp" for s in ("own", "enemy") for t in ("king", "left", "right")]
    return np.maximum(observation[[la.one(name) for name in names]], 0).astype(float)


def nearest_open(la: Layout, mask, slot: int, spot) -> int | None:
    first = la.play(slot, 0, 0)
    rows, cols = np.nonzero(mask[first:][: la.tiles].reshape(la.rows, la.cols))
    if not len(rows):
        return None
    best = np.argmin((cols - spot[0]) ** 2 + (rows - spot[1]) ** 2)
    return la.play(slot, int(cols[best]), int(rows[best]))


def play_cards(cases, table_path, seed, limit, watch, every) -> list[dict]:
    """Plays each case (base card, its row's name, form) at each spot, and its mirror."""
    jobs = [(case, spot) for case in cases for spot in SPOTS]
    battles = open_battles(2 * len(jobs), 1, decision_ticks=1)
    la = Layout(battles.metadata)
    mirror, h = Mirror(la, CardTable.load(table_path)), la.header
    compare = Compare(la, mirror)
    ids = {name: i for i, name in enumerate(la.vocabulary)}
    decks = [
        [d for _ in (0, 1) for d in [[base, *[c for c in FILLERS if c != base][:7]]]]
        for (base, _, _), _ in jobs
    ]
    slots = [[[(0, EVOLUTION, HERO)[form]] + [0] * 7] * 2 for (_, _, form), _ in jobs]
    battles.reset([seed] * (2 * len(jobs)), sum(decks, []), list(ENEMY), slots0=sum(slots, []))

    out = [
        {"card": name, "spot": spot[:2], "answered": spot[2], "played": 0, "far": 0.0, "hurt": 0.0}
        for (_, name, _), spot in jobs
    ]
    open_jobs = set(range(len(jobs)))
    last_play = np.full(len(jobs), -100)
    for tick in range(limit):
        battles.actions[:] = 0
        for j in open_jobs:
            (base, _, form), spot = jobs[j]
            a, b, now = 2 * j, 2 * j + 1, out[j]
            view = battles.observations[a, 0]
            if not now["played"] and tick - last_play[j] > 24:
                hand = view[list(h["hand_card"])]
                costs = np.where(hand >= 0, view[list(h["hand_cost"])], 99)
                slot = np.flatnonzero(hand == ids[base])
                ready = len(slot) and view[h["hand_form"][slot[0]]] == form
                # Another card is put out of the way, to bring the tested one or its form round.
                pick = int(slot[0]) if len(slot) else int(np.argmin(costs))
                action = nearest_open(la, battles.masks[a, 0], pick, spot if ready else (1, 0))
                if action is not None:
                    other = mirror.actions(np.array(action), view)
                    now["closed"] = now.get("closed", 0) + int(not battles.masks[b, 0][other])
                    battles.actions[a, 0], battles.actions[b, 0] = action, other
                    last_play[j] = tick
                    if ready:
                        now["played"] = tick
            elif now["played"] and spot[2] and tick == now["played"] + 60:
                view = battles.observations[a, 1]
                hand = view[list(h["hand_card"])]
                for name in ("Knight", "MiniPekka", "Valkyrie", "Archer", "Musketeer"):
                    slot = np.flatnonzero(hand == ids[name])
                    if len(slot):
                        # The other seat's frame is turned by half: column c is its 17 - c.
                        at = (la.cols - 1 - spot[0], 13)
                        action = nearest_open(la, battles.masks[a, 1], int(slot[0]), at)
                        if action is not None:
                            battles.actions[a, 1] = action
                            battles.actions[b, 1] = mirror.actions(np.array(action), view)
                            break
        battles.step()
        for j in list(open_jobs):
            a, b, now = 2 * j, 2 * j + 1, out[j]
            if battles.infos[a, 5] or battles.infos[b, 5]:
                now["fault"] = str(battles.fault(a) or battles.fault(b))[:200]
                open_jobs.discard(j)
                continue
            over = battles.dones[a] or battles.dones[b]
            since = tick - now["played"]
            if now["played"] and since % every == 0:
                lone, far, hurt = compare(battles.observations[a, 0], battles.observations[b, 0])
                if lone:
                    now["lone_checks"] = now.get("lone_checks", 0) + 1
                    now.setdefault("lone", [since, lone])
                else:
                    now["far"], now["hurt"] = max(now["far"], far), max(now["hurt"], hurt)
                    if far > SAME:
                        now.setdefault("far_at", since)
                    if hurt:
                        now.setdefault("hurt_at", since)
            if over or (now["played"] and since >= watch):
                mine = towers(la, mirror.observations(battles.observations[a, 0]))
                now["towers"] = float(np.abs(mine - towers(la, battles.observations[b, 0])).max())
                open_jobs.discard(j)
        if not open_jobs:
            break
    battles.close()
    return out


def grade(run: dict) -> int:
    """0 the same, 1 a small drift that changes no hit points, 2 more than that."""
    if run["hurt"] or run.get("lone_checks", 0) > 2 or run["towers"] or run["far"] > SMALL:
        return 2
    return 1 if run["far"] > SAME or "lone" in run else 0


def report_cards(runs: list[dict]) -> None:
    by_card = defaultdict(list)
    for run in runs:
        by_card[run["card"]].append(run)
    groups = defaultdict(list)
    for card, found in by_card.items():
        tested = [r for r in found if "towers" in r]
        alone = [r for r in tested if not r["answered"]]
        met = [r for r in tested if r["answered"]]
        if not alone or not met:
            groups["not tested"].append((card, found))
        else:
            groups[max(map(grade, alone)), max(map(grade, met))].append((card, tested))
    names = ("the same", "a small drift", "different")
    for alone in range(3):
        for met in range(3):
            cards = groups[alone, met]
            if cards:
                print(f"\nalone {names[alone]}, answered {names[met]} ({len(cards)}):")
                print("  " + ", ".join(card for card, _ in cards))
    print("\ndifferent with nothing else played, the largest gaps:")
    for (alone, _), cards in [(k, v) for k, v in groups.items() if k != "not tested"]:
        for card, tested in cards if alone == 2 else ():
            for run in (r for r in tested if not r["answered"]):
                print(
                    f"  {card}: place {run['far'] / 1000:.2f} tiles (from {run.get('far_at')} "
                    f"ticks after the play), hit points {run['hurt']:.0f} (from "
                    f"{run.get('hurt_at')}), towers at the end {run['towers']:.0f}, only on one "
                    f"side {run.get('lone', '-')} in {run.get('lone_checks', 0)} checks"
                )
    closed = sum(run.get("closed", 0) for run in runs)
    print(f"\nmirrored plays the other battle's mask had closed: {closed}")
    for card, found in groups["not tested"]:
        print(f"not tested {card}: {next((r['fault'] for r in found if 'fault' in r), 'no play')}")


def play_games(games, table_path, seed) -> list[dict]:
    """Random decks and random plays for whole games: how far the mirror drifts."""
    table = CardTable.load(table_path)
    battles = open_battles(2 * games, 1)
    la = Layout(battles.metadata)
    mirror = Mirror(la, table)
    compare = Compare(la, mirror)
    rng = np.random.default_rng(seed)
    cards = [c for c in table.in_play if c not in ("Mirror", "Clone")]
    decks = [[rng.choice(cards, 8, replace=False).tolist() for _ in "ab"] for _ in range(games)]
    seeds = [int(s) for s in rng.integers(1, 2**31 - 1, games) for _ in "ab"]
    battles.reset(seeds, *([deck[side] for deck in decks for _ in "ab"] for side in (0, 1)))
    out: list[dict] = [{"decks": deck, "closed": 0} for deck in decks]
    open_games = set(range(games))
    while open_games:
        battles.actions[:] = 0
        for g in open_games:
            for seat in (0, 1):
                view, mask = battles.observations[2 * g, seat], battles.masks[2 * g, seat]
                plays = np.flatnonzero(mask[1 : la.first_ability]) + 1
                if len(plays) and rng.random() < 0.08:
                    slot = rng.choice(np.unique((plays - 1) // la.tiles))
                    action = rng.choice(plays[(plays - 1) // la.tiles == slot])
                    other = mirror.actions(action, view)
                    out[g]["closed"] += int(not battles.masks[2 * g + 1, seat][other])
                    battles.actions[2 * g, seat], battles.actions[2 * g + 1, seat] = action, other
        battles.step()
        for g in list(open_games):
            a, b = 2 * g, 2 * g + 1
            now, info = out[g], battles.infos[[a, b]]
            if info[:, 5].any():
                now["fault"] = str(battles.fault(a) or battles.fault(b))[:200]
                open_games.discard(g)
                continue
            if "hurt_s" not in now:
                lone, far, hurt = compare(battles.observations[a, 0], battles.observations[b, 0])
                if far > SMALL:
                    now.setdefault("far_s", info[0, 0] / 20)
                if hurt:
                    now["hurt_s"] = info[0, 0] / 20
            if battles.dones[a] or battles.dones[b]:
                mine = towers(la, mirror.observations(battles.observations[a, 0]))
                both = (mine, towers(la, battles.observations[b, 0]))
                now.update(
                    ended=[bool(battles.dones[a]), bool(battles.dones[b])],
                    seconds=info[0, 0] / 20,
                    winner=info[:, 2].tolist(),
                    lead=[float(t[:3].sum() - t[3:].sum()) for t in both],
                )
                open_games.discard(g)
    battles.close()
    return out


def report_games(games: list[dict]) -> None:
    whole = [g for g in games if "winner" in g]
    print(f"{len(whole)} games without a fault of {len(games)}")
    for what, key in (("a unit half a tile off", "far_s"), ("other hit points", "hurt_s")):
        at = [g[key] for g in whole if key in g]
        middle = f", in the median after {np.median(at):.0f} s" if at else ""
        print(f"{what}: {len(at)} games{middle}")
    both = [g for g in whole if all(g["ended"])]
    agree = sum(g["winner"][0] == g["winner"][1] for g in both)
    print(f"ended within one decision of each other: {len(both)}, same winner in {agree}")
    lead = np.array([g["lead"] for g in whole])
    signs = np.sign(lead)
    ahead = (signs[:, 0] == signs[:, 1]).sum()
    print(
        f"the lead in tower hit points when the first of the two ends: correlation "
        f"{np.corrcoef(lead.T)[0, 1]:.2f}, same side ahead in {ahead}, "
        f"mirror less plain {np.mean(lead[:, 1] - lead[:, 0]):.0f} on average"
    )
    print(f"mirrored plays closed in the other battle: {sum(g['closed'] for g in whole)}")
    faults = Counter(g["fault"][:110] for g in games if "fault" in g)
    for fault, count in faults.most_common(8):
        print(f"  fault in {count}: {fault}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    parser.add_argument("--cards", nargs="*", help="only these cards or forms")
    parser.add_argument("--games", type=int, default=0)
    parser.add_argument("--limit", type=int, default=3000, help="ticks to get the card played in")
    parser.add_argument("--watch", type=int, default=400, help="ticks followed after the play")
    parser.add_argument("--every", type=int, default=4, help="ticks between two comparisons")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out")
    args = parser.parse_args()
    table = CardTable.load(args.card_table)
    pool = ProcessPoolExecutor(args.workers, get_context("spawn"))
    if args.games:
        sizes = [min(20, args.games - i) for i in range(0, args.games, 20)]
        parts = [
            pool.submit(play_games, n, args.card_table, args.seed + i) for i, n in enumerate(sizes)
        ]
    else:
        cases = [(card, card, 0) for card in table.in_play if card not in ("Mirror", "Clone")]
        for name in table.forms_in_play:
            row = table.row_of["card", name]
            cases.append((table.bases[row], name, int(table.forms[row])))
        cases = [c for c in cases if not args.cards or c[1] in args.cards]
        parts = [
            pool.submit(
                play_cards,
                cases[i : i + 12],
                args.card_table,
                args.seed,
                args.limit,
                args.watch,
                args.every,
            )
            for i in range(0, len(cases), 12)
        ]
    found = [item for part in parts for item in part.result()]
    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump(found, file)
    (report_games if args.games else report_cards)(found)


if __name__ == "__main__":
    main()
