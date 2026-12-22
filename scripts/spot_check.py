"""Compares the card table with what happens in crforge's battles.

Each card is played twice: against a tower nobody defends, and against a Giant. The hit points are
the ones the unit stands on the field with, and the damage is the loss seen in one tick, the most
frequent one, of the tower and of the Giant (less what our own towers do to it).

    python scripts/spot_check.py

Needs CRFORGE_INSTALL, CRFORGE_TABLES and CARD_TABLE (see the README).
"""

import argparse
import os
from collections import Counter

import numpy as np

from cr_generalist.battles import EVOLUTION, HERO, open_battles
from cr_generalist.cardtable import CardTable
from cr_generalist.layout import Layout

CARDS = (
    "Musketeer", "Knight", "MiniPekka", "HogRider", "Princess", "Balloon", "Miner", "Skeletons",
    "Barbarians", "Fireball", "Zap", "Poison", "Log", "Cannon", "Tesla", "Tombstone", "Knight_EV1",
    "Bomber_EV1", "Musketeer_hero", "Knight_hero", "ArcherQueen", "SkeletonKing",
)  # fmt: skip
FILLERS = ("Zap", "Snowball", "Log", "Rage", "GoblinCurse", "Arrows", "Vines", "Earthquake")
ENEMY = ("Giant", "Golem", "Pekka", "LavaHound", "RoyalGiant", "MegaKnight", "Rocket", "Lightning")


class Field:
    """One seat's entity rows, by name."""

    def __init__(self, la: Layout, observation):
        self.la = la
        count = observation[la.one("entity_count")]
        rows = observation[la.header_ints :][: count * la.entity_ints]
        self.rows = rows.reshape(count, la.entity_ints)

    def of(self, name: str, side: int):
        e = self.la.entity
        ids = self.rows[:, e["row"]]
        names = np.array([i >= 0 and self.la.vocabulary[i] == name for i in ids], bool)
        return self.rows[names & (self.rows[:, e["side"]] == side)]


def nearest_open(la: Layout, mask, slot: int, col: float, row: float) -> int | None:
    rows, cols = np.nonzero(mask[la.play(slot, 0, 0) :][: la.tiles].reshape(la.rows, la.cols))
    if not len(rows):
        return None
    best = np.argmin((cols - col) ** 2 + (rows - row) ** 2)
    return la.play(slot, int(cols[best]), int(rows[best]))


def unit_of(card: str, table: CardTable, tables: str) -> str | None:
    """The unit a card puts on the field, for finding it there."""
    from cr_generalist.stats import Resolver
    from cr_generalist.tables import CARD_TABLES, FORM_TABLES, Tables

    resolver = Resolver(Tables(tables, table.level))
    for name in (*CARD_TABLES, *FORM_TABLES):
        row = resolver.t.find(name, card)
        if row is not None:
            placed = resolver.placed(row)
            return placed[0].unit if placed else None
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cards", nargs="*", default=CARDS)
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    parser.add_argument("--ticks", type=int, default=2200)
    args = parser.parse_args()
    table = CardTable.load(args.card_table)
    forms = [int(table.forms[table.row_of["card", card]]) for card in args.cards]
    bases = [table.bases[table.row_of["card", card]] for card in args.cards]
    units = [unit_of(card, table, os.environ["CRFORGE_TABLES"]) for card in args.cards]

    count = 2 * len(args.cards)  # even: against the tower, odd: against the Giant
    battles = open_battles(count, 1, decision_ticks=1)
    la = Layout(battles.metadata)
    h, e = la.header, la.entity
    ids = {name: i for i, name in enumerate(la.vocabulary)}
    decks = [[b, *[c for c in FILLERS if c != b][:7]] for b in bases for _ in "ab"]
    slots = [[(0, EVOLUTION, HERO)[f]] + [0] * 7 for f in forms for _ in "ab"]
    # Seeds that deal the Giant to the enemy, and the card itself unless its form takes a while.
    seeds = np.arange(count) * 1000 + 1
    want = np.array([ids[b] for b in bases for _ in "ab"])
    for _ in range(200):
        battles.reset(seeds.tolist(), decks, list(ENEMY), slots0=slots)
        hands = battles.observations[..., list(h["hand_card"])]
        lacking = ~((hands[:, 1] == ids["Giant"]).any(-1) & (hands[:, 0] == want[:, None]).any(-1))
        if not lacking.any():
            break
        seeds += lacking

    played = np.zeros(count, int)
    ready_since = np.zeros(count, int)
    last = np.full(count, -100)
    stands = [Counter() for _ in range(count)]
    losses = [Counter() for _ in range(count)]
    before: list[float | None] = [None] * count
    own_tower = int(table.stat("unit", "PrincessTower", "damage"))
    over = np.zeros(count, bool)
    for tick in range(args.ticks):
        battles.actions[:] = 0
        for b in np.flatnonzero(~over):
            card = b // 2
            view, mask = battles.observations[b, 0], battles.masks[b, 0]
            field = Field(la, view)
            giant = field.of("Giant", 1)
            if not played[b] and tick - last[b] > 24:
                hand = view[list(h["hand_card"])]
                slot = np.flatnonzero(hand == ids[bases[card]])
                ready = len(slot) and view[h["hand_form"][slot[0]]] == forms[card]
                spell = table.stat("card", args.cards[card], "is_spell")
                action = None
                if not ready:  # play on, to bring the card or its form round
                    costs = np.where(hand >= 0, view[list(h["hand_cost"])], 99)
                    pick = int(slot[0]) if len(slot) else int(np.argmin(costs))
                    action = nearest_open(la, mask, pick, 1, 0)
                elif not b % 2:
                    row = 25 if spell and table.stat("card", args.cards[card], "enemy_side") else 14
                    action = nearest_open(la, mask, int(slot[0]), 3, row)
                elif not len(giant):
                    ready_since[b] = ready_since[b] or tick
                    theirs = battles.observations[b, 1][list(h["hand_card"])]
                    where = np.flatnonzero(theirs == ids["Giant"])
                    if len(where):
                        place = nearest_open(la, battles.masks[b, 1], int(where[0]), 14, 14)
                        battles.actions[b, 1] = place or 0
                elif giant[0, e["y"]] < 18 * la.tile_units:
                    col, row = giant[0, e["x"]] // la.tile_units, giant[0, e["y"]] // la.tile_units
                    action = nearest_open(la, mask, int(slot[0]), col, row - (1 if spell else 4))
                if action is not None:
                    battles.actions[b, 0], last[b] = action, tick
                    if ready:
                        played[b], before[b] = tick, None
            if played[b]:
                for unit in field.of(units[card], 0) if units[card] else ():
                    stands[b][int(unit[e["max_hp"]])] += 1
                if b % 2:
                    now = float(giant[0, e["hp"]]) if len(giant) else None
                else:
                    now = float(view[la.one("enemy_left_hp")] + view[la.one("enemy_right_hp")])
                fell = view[la.one("enemy_king_hp")] == 0  # and the other towers with it
                if before[b] is not None and now is not None and now < before[b] and not fell:
                    lost = int(before[b] - now)
                    if not b % 2 or lost % own_tower:
                        losses[b][lost] += 1
                before[b] = now
        battles.step()
        over |= battles.dones.astype(bool)
    battles.close()

    def usual(counter: Counter) -> str:
        return str(counter.most_common(1)[0][0]) if counter else "-"

    def known(card: str, stat: str) -> str:
        value = table.stat("card", card, stat)
        return "-" if not value else f"{value:.0f}"

    print("| Card | Hit points: table | battle | Damage: table | battle | "
          "On a tower: table | battle |")  # fmt: skip
    print("|---|---|---|---|---|---|---|")
    for i, card in enumerate(args.cards):
        hp = usual(stands[2 * i] + stands[2 * i + 1])
        print(
            f"| {card} | {known(card, 'hitpoints')} | {hp} | {known(card, 'damage')} | "
            f"{usual(losses[2 * i + 1])} | {known(card, 'tower_damage')} | {usual(losses[2 * i])} |"
        )
    print("\nthe losses seen in one tick and how often, of the Giant and of the tower")
    for i, card in enumerate(args.cards):
        print(card, dict(losses[2 * i + 1].most_common(4)), dict(losses[2 * i].most_common(4)))


if __name__ == "__main__":
    main()
