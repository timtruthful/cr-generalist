"""Decks: the 20 popular training decks, the test decks, legal swaps of a few cards, random ones.

Which cards a slot can hold and what they cost is read from crforge's tables, never written here.
The lists name crforge's card rows. A form a data version does not have (the Archer Queen's
evolution before 17.456) is dropped, and that card is played plain.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..battles import EVOLUTION, HERO
from ..tables import Tables

SIZE = 8
TEST_DISTANCE = 3
"""a training deck differs from every test deck in at least this many cards"""
_FLAGS = {"evolution": EVOLUTION, "hero": HERO}


@dataclass(frozen=True)
class CardFacts:
    cost: int
    evolution: bool = False
    hero: bool = False
    champion: bool = False

    def holds(self, slot: int) -> bool:
        return (not slot & EVOLUTION or self.evolution) and (not slot & HERO or self.hero)


def card_facts(tables: Tables) -> dict[str, CardFacts]:
    facts = {}
    for row in tables.cards():
        forms = row.list("EvolvedSpells")
        evolved = [tables.find("spells_evolved", name) for name in forms]
        heroes = [tables.find("spells_hero_form", name) for name in forms]
        unit = tables.unit(row.get("SummonCharacter"))
        facts[row.name] = CardFacts(
            cost=row.int("ManaCost"),
            evolution=any(r and not r.flag("NotInUse") for r in evolved),
            hero=any(r and r.get("CardForm") == "HeroForm" and not r.flag("NotInUse")
                     for r in heroes),
            champion=bool(unit and unit.get("Ability")),
        )  # fmt: skip
    return facts


@dataclass(frozen=True)
class Deck:
    id: str
    base: str
    """the popular deck this is, or was made from: its ratings are the ones that count"""
    core: str
    """the card the deck is built around, never swapped out"""
    cards: tuple[str, ...]
    slots: tuple[int, ...]
    """crforge's slot flag of each card: 0 plain, 1 evolution, 2 hero"""

    def shared(self, other: Deck) -> int:
        return len(set(self.cards) & set(other.cards))


def load_decks(path: str | Path) -> list[Deck]:
    decks = []
    for d in json.loads(Path(path).read_text(encoding="utf-8"))["decks"]:
        slots = [_FLAGS[form] for form in d["forms"]]
        slots += [0] * (len(d["cards"]) - len(slots))
        decks.append(Deck(d["id"], d["id"], d["core"], tuple(d["cards"]), tuple(slots)))
    if len({d.id for d in decks}) != len(decks):
        raise ValueError(f"{path} names a deck twice")
    return decks


def training_decks() -> list[Deck]:
    return load_decks(Path(__file__).with_name("training.json"))


def test_decks() -> list[Deck]:
    return load_decks(Path(__file__).with_name("test.json"))


test_decks.__test__ = False  # not a test, whatever pytest makes of the name


def settle(deck: Deck, facts: Mapping[str, CardFacts]) -> Deck:
    """The deck with the forms this data version lacks played plain, checked."""
    missing = [card for card in deck.cards if card not in facts]
    if missing:
        raise ValueError(f"deck {deck.id}: the tables have no card {', '.join(missing)}")
    slots = tuple(
        slot if facts[card].holds(slot) else 0
        for card, slot in zip(deck.cards, deck.slots, strict=True)
    )
    deck = replace(deck, slots=slots)
    check(deck, facts)
    return deck


def check(deck: Deck, facts: Mapping[str, CardFacts]) -> None:
    """Raises ValueError for a deck no player could hold."""
    if len(deck.cards) != SIZE or len(set(deck.cards)) != SIZE or len(deck.slots) != SIZE:
        raise ValueError(f"deck {deck.id} is not {SIZE} different cards")
    if deck.core not in deck.cards:
        raise ValueError(f"deck {deck.id} lacks its core card {deck.core}")
    for card, slot in zip(deck.cards, deck.slots, strict=True):
        if card not in facts or not facts[card].holds(slot):
            raise ValueError(f"deck {deck.id}: {card} does not exist or has no form {slot}")
    if sum(slot == EVOLUTION for slot in deck.slots) > 2:
        raise ValueError(f"deck {deck.id} has more than two evolutions")
    # A champion takes the hero slot's place, as in every deck of the pool.
    pairs = zip(deck.cards, deck.slots, strict=True)
    if sum(slot == HERO or facts[card].champion for card, slot in pairs) > 1:
        raise ValueError(f"deck {deck.id} has more than one hero or champion")


def too_close(deck: Deck, tests: Iterable[Deck]) -> str | None:
    """The test deck this deck is within ``TEST_DISTANCE`` cards of, if any."""
    for test in tests:
        if deck.shared(test) > SIZE - TEST_DISTANCE:
            return test.id
    return None


def swap(
    deck: Deck,
    count: int,
    cards: Collection[str],
    facts: Mapping[str, CardFacts],
    tests: Sequence[Deck],
    used: Counter,
    rng: np.random.Generator,
) -> Deck:
    """The deck with ``count`` cards replaced by others of ``cards``.

    Each new card costs within 1 elixir of the one it replaces, and all of them together change the
    deck's total by at most ``count - 1`` (1 for a single swap). It must be able to hold the slot
    it takes. Cards ``used`` less so far are more likely.
    """
    champion = {card for card in cards if facts[card].champion}
    places = [i for i, card in enumerate(deck.cards) if card != deck.core]
    for _ in range(1000):
        new = list(deck.cards)
        names = []
        for i in sorted(rng.choice(places, count, replace=False).tolist()):
            old = deck.cards[i]
            fits = sorted(
                card for card in cards
                if card not in deck.cards and card not in new
                and abs(facts[card].cost - facts[old].cost) <= 1
                and facts[card].holds(deck.slots[i])
            )  # fmt: skip
            if not fits:
                break
            chance = np.array([1.0 / (1 + used[card]) for card in fits])
            new[i] = fits[int(rng.choice(len(fits), p=chance / chance.sum()))]
            names.append(f"{old}>{new[i]}")
        if len(names) < count:
            continue
        change = sum(facts[c].cost for c in new) - sum(facts[c].cost for c in deck.cards)
        heroes = sum(s == HERO or c in champion for c, s in zip(new, deck.slots, strict=True))
        made = replace(deck, id=f"{deck.base}~{','.join(names)}", cards=tuple(new))
        if abs(change) <= max(count - 1, 1) and heroes <= 1 and not too_close(made, tests):
            check(made, facts)
            return made
    raise ValueError(f"no legal swap of {count} cards found for deck {deck.id}")


def random_deck(
    cards: Sequence[str],
    facts: Mapping[str, CardFacts],
    tests: Sequence[Deck],
    rng: np.random.Generator,
) -> Deck:
    """Eight different cards, any of ``cards`` about as likely, with the forms a player could give
    them: two evolutions and one hero, as far as the cards have them, in front as in every deck. At
    most one is a champion, which then takes the hero's place."""
    while True:
        drawn = [cards[i] for i in rng.choice(len(cards), SIZE, replace=False)]
        champions = sum(facts[card].champion for card in drawn)
        if champions > 1:
            continue
        slots = dict.fromkeys(drawn, 0)
        if not champions:
            for card in [c for c in drawn if facts[c].hero][:1]:
                slots[card] = HERO
        for card in [c for c in drawn if facts[c].evolution and not slots[c]][:2]:
            slots[card] = EVOLUTION
        order = {EVOLUTION: 0, HERO: 1, 0: 2}
        drawn.sort(key=lambda card: order[slots[card]])
        deck = Deck("random", "random", drawn[0], tuple(drawn),
                    tuple(slots[card] for card in drawn))  # fmt: skip
        if not too_close(deck, tests):
            check(deck, facts)
            return deck
