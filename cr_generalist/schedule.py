"""Which games to play: teachers, decks, swaps, seats and temperature, all from one seed.

The schedule is one endless sequence, and a run plays its first ``count`` games. Shares are kept
even along the way rather than only at the end, so any first part (a trial of 300, the first
2,000) is a balanced sample of the whole, and asking for more games later only adds to it:

- every 25 games hold the exact shares of swapped decks and of more random play;
- every 20 games give each popular deck once to each seat;
- each deck's games go to the teachers in proportion to their weight on it, never below
  ``least_share``, counted apart for each seat and for swapped decks.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice

import numpy as np

from .decks import CardFacts, Deck, check, settle, swap, too_close

BLOCK = 25
"""games over which the shares of swapped decks and more random play are exact"""


@dataclass(frozen=True)
class Mix:
    swapped: float = 0.2
    """the share of games whose decks have 1 to 3 cards swapped"""
    more_random: float = 0.2
    """the share of games in which teachers that give probabilities play more randomly"""
    temperature_factor: float = 2.0
    """what the author's temperature is multiplied by in those games"""
    half_rating: float = 100.0
    """so many rating points below the best teacher on a deck halve the weight"""
    least_share: float = 0.05
    """the least of a deck's games any teacher gets"""

    def __post_init__(self):
        for name in ("swapped", "more_random"):
            share = getattr(self, name)
            if not 0 <= share <= 1 or abs(share * BLOCK - round(share * BLOCK)) > 1e-9:
                raise ValueError(f"{name} must be a multiple of 1/{BLOCK} between 0 and 1")
        if self.temperature_factor < 1 or self.half_rating <= 0:
            raise ValueError("temperature_factor is at least 1 and half_rating above 0")


@dataclass(frozen=True)
class ScheduledGame:
    index: int
    id: str
    seed: int
    """the battle's own, a 31-bit integer"""
    decks: tuple[Deck, Deck]
    teachers: tuple[str, str]
    swapped: bool
    more_random: bool


def weights(ratings: Mapping[str, float], half_rating: float = 100.0) -> dict[str, float]:
    """Each teacher's weight on one deck: 1 for the best, halved for every ``half_rating`` below."""
    best = max(ratings.values())
    return {name: 0.5 ** ((best - rating) / half_rating) for name, rating in ratings.items()}


def _shares(weight: Mapping[str, float], least: float) -> dict[str, float]:
    if least * len(weight) > 1:
        raise ValueError("least_share is too large for this many teachers")
    total = sum(weight.values())
    spare = 1 - least * len(weight)
    return {name: least + spare * w / total for name, w in weight.items()}


class Schedule:
    def __init__(
        self,
        seed: int,
        ratings: Mapping[str, Mapping[str, float]],
        facts: Mapping[str, CardFacts],
        decks: Sequence[Deck],
        tests: Sequence[Deck],
        mix: Mix | None = None,
    ):
        """``ratings[deck][teacher]`` for every popular deck and teacher."""
        self.seed, self.facts, self.mix = int(seed), facts, mix or Mix()
        self.decks = [settle(deck, facts) for deck in decks]
        self.tests = list(tests)
        for deck in self.decks:
            near = too_close(deck, self.tests)
            if near:
                raise ValueError(f"training deck {deck.id} is too close to test deck {near}")
        self.cards = sorted({card for deck in self.decks for card in deck.cards})
        self.weights = {
            deck.id: weights(ratings[deck.id], self.mix.half_rating) for deck in self.decks
        }
        self.shares = {
            deck: _shares(weight, self.mix.least_share) for deck, weight in self.weights.items()
        }

    def games(self, count: int) -> list[ScheduledGame]:
        return list(islice(self, count))

    def __iter__(self) -> Iterator[ScheduledGame]:
        rng = np.random.default_rng([self.seed, 1])
        given: defaultdict[tuple, Counter] = defaultdict(Counter)
        used: Counter = Counter()
        orders: list[list[int]] = [[], []]
        kinds: list[tuple[bool, bool]] = []
        index = 0
        while True:
            if not kinds:
                kinds = self._kinds(rng)
            swapped, more_random = kinds.pop()
            decks, teachers = [], []
            for seat in (0, 1):
                if not orders[seat]:
                    orders[seat] = rng.permutation(len(self.decks)).tolist()
                deck = self.decks[orders[seat].pop()]
                teachers.append(self._teacher(given[deck.id, seat, swapped], deck.id, rng))
                if swapped:
                    changes = int(rng.integers(1, 4))
                    deck = swap(deck, changes, self.cards, self.facts, self.tests, used, rng)
                check(deck, self.facts)
                if too_close(deck, self.tests):
                    raise AssertionError(f"deck {deck.id} is too close to a test deck")
                used.update(deck.cards)
                decks.append(deck)
            name = f"s{self.seed}-{index:06d}"
            yield ScheduledGame(
                index, name, seed_of(self.seed, name), tuple(decks), tuple(teachers), swapped,
                more_random,
            )  # fmt: skip
            index += 1

    def _kinds(self, rng: np.random.Generator) -> list[tuple[bool, bool]]:
        """The next block's (swapped, more random) pairs: both shares exact, drawn apart."""
        columns = []
        for share in (self.mix.swapped, self.mix.more_random):
            column = np.arange(BLOCK) < round(share * BLOCK)
            columns.append(rng.permutation(column).tolist())
        return list(zip(*columns, strict=True))

    def _teacher(self, given: Counter, deck: str, rng: np.random.Generator) -> str:
        """The teacher furthest below its share of this deck's games."""
        shares = self.shares[deck]
        total = sum(given.values()) + 1
        names = [list(shares)[i] for i in rng.permutation(len(shares))]
        chosen = max(names, key=lambda name: shares[name] * total - given[name])
        given[chosen] += 1
        return chosen


def seed_of(*parts) -> int:
    """A 31-bit seed from anything printable, the same on every machine."""
    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") >> 1


def coverage(games: Sequence[ScheduledGame], cards: Sequence[str]) -> str:
    """What a list of games covers, to be read before it is played."""
    seats = [(g, s) for g in games for s in (0, 1)]
    decks = Counter(g.decks[s].base for g, s in seats)
    teachers = Counter(g.teachers[s] for g, s in seats)
    by_deck: defaultdict[str, Counter] = defaultdict(Counter)
    for g, s in seats:
        by_deck[g.decks[s].base][g.teachers[s]] += 1
    held = Counter(card for g, s in seats for card in g.decks[s].cards)
    pairs = Counter(tuple(sorted(g.teachers)) for g in games)
    n = max(len(games), 1)
    lines = [
        f"{len(games)} games: {sum(g.swapped for g in games) / n:.1%} with swapped decks, "
        f"{sum(g.more_random for g in games) / n:.1%} more random",
        f"cards covered: {sum(held[c] > 0 for c in cards)} of {len(cards)}; least held: "
        + ", ".join(f"{c} {held[c]}" for c in sorted(cards, key=lambda c: held[c])[:5]),
        "teacher pairs: " + ", ".join(f"{a} - {b} {k}" for (a, b), k in sorted(pairs.items())),
        "seats per teacher: " + ", ".join(f"{t} {k}" for t, k in sorted(teachers.items())),
        f"seats per deck ({len(decks)} decks), and by teacher:",
    ]
    for deck, k in sorted(decks.items()):
        split = ", ".join(f"{t} {c}" for t, c in sorted(by_deck[deck].items()))
        lines.append(f"  {deck:18} {k:6}  {split}")
    return "\n".join(lines)
