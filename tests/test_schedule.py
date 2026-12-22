"""Decks, swaps and the schedule, on made-up card facts."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from cr_generalist.decks import (
    TEST_DISTANCE,
    CardFacts,
    Deck,
    check,
    settle,
    swap,
    test_decks,
    too_close,
    training_decks,
)
from cr_generalist.schedule import Mix, Schedule, coverage, weights

CHAMPIONS = ("ArcherQueen", "SkeletonKing", "Monk")


@pytest.fixture(scope="module")
def facts():
    """Costs that are not the game's; every form the lists use exists but the Queen's."""
    decks = training_decks() + test_decks()
    made = {}
    for i, card in enumerate(sorted({c for d in decks for c in d.cards})):
        slots = {s for d in decks for c, s in zip(d.cards, d.slots, strict=True) if c == card}
        champion = card in CHAMPIONS
        made[card] = CardFacts(1 + i % 5, 1 in slots and not champion, 2 in slots, champion)
    return made


def ratings(**teachers):
    return {deck.id: dict(teachers) for deck in training_decks()}


@pytest.fixture(scope="module")
def schedule(facts):
    given = ratings(strong=1500, weak=1300)
    given["golem"] = {"strong": 1300, "weak": 1500}
    return Schedule(7, given, facts, training_decks(), test_decks())


def test_the_lists(facts):
    training, tests = training_decks(), test_decks()
    assert len(training) == 20 and len(tests) == 20
    cards = {card for deck in training for card in deck.cards}
    assert len(cards) == 86
    for deck in tests:
        settle(deck, facts)
        assert set(deck.cards) <= cards
        assert all(8 - deck.shared(other) >= TEST_DISTANCE for other in training), deck.id


def test_a_form_that_does_not_exist_is_played_plain(facts):
    hogs = next(deck for deck in training_decks() if deck.id == "royal-hogs")
    assert hogs.slots[:2] == (1, 1)
    assert settle(hogs, facts).slots[:2] == (0, 1)


def test_illegal_decks_are_refused(facts):
    deck = settle(training_decks()[1], facts)
    for change in (
        {"cards": deck.cards[:7] + deck.cards[:1]},
        {"slots": (1, 1, 1) + deck.slots[3:]},
        {"cards": deck.cards[:7] + ("Monk",)},  # beside a hero
        {"core": "Golem"},
    ):
        with pytest.raises(ValueError):
            check(replace(deck, **change), facts)


def test_swaps_are_legal_and_close_in_cost(facts):
    rng = np.random.default_rng(0)
    cards = sorted({card for deck in training_decks() for card in deck.cards})
    for deck in training_decks():
        deck = settle(deck, facts)
        for count in (1, 2, 3):
            made = swap(deck, count, cards, facts, test_decks(), Counter(), rng)
            check(made, facts)
            assert made.shared(deck) == 8 - count and deck.core in made.cards
            assert made.base == deck.id and made.id != deck.id
            costs = [sum(facts[c].cost for c in d.cards) for d in (deck, made)]
            assert abs(costs[0] - costs[1]) <= max(count - 1, 1)
            assert too_close(made, test_decks()) is None


def test_a_training_deck_near_a_test_deck_is_refused(facts):
    deck = training_decks()[0]
    near = Deck("near", "near", deck.core, deck.cards[:6] + ("Golem", "Zap"), (0,) * 8)
    with pytest.raises(ValueError, match="too close to test deck near"):
        Schedule(1, ratings(a=1), facts, training_decks(), [near])


def test_weight_halves_every_hundred_points():
    assert weights({"a": 1500, "b": 1400, "c": 1250}) == pytest.approx(
        {"a": 1.0, "b": 0.5, "c": 2**-2.5}
    )


def test_the_same_seed_gives_the_same_games(schedule, facts):
    again = Schedule(7, {d: dict(r) for d, r in _ratings(schedule)}, facts, training_decks(),
                     test_decks())  # fmt: skip
    first = schedule.games(200)
    assert again.games(400)[:200] == first
    other = Schedule(8, dict(_ratings(schedule)), facts, training_decks(), test_decks())
    assert other.games(200) != first


def _ratings(schedule):
    points = {1.0: 1500, 0.25: 1300}
    return [(d, {t: points[w] for t, w in ws.items()}) for d, ws in schedule.weights.items()]


@pytest.mark.parametrize("start", [0, 1000])
def test_any_stretch_is_balanced(schedule, start):
    games = schedule.games(start + 1000)[start:]
    assert sum(g.swapped for g in games) == sum(g.more_random for g in games) == 200
    assert 20 <= sum(g.swapped and g.more_random for g in games) <= 60
    for seat in (0, 1):
        decks = Counter(g.decks[seat].base for g in games)
        assert set(decks.values()) == {50}
        teachers = Counter((g.decks[seat].base, g.teachers[seat]) for g in games)
        # A weight of 1 against 0.25 is 0.8 of the games, a little less for the least share.
        for deck in decks:
            best = "weak" if deck == "golem" else "strong"
            assert teachers[deck, best] / 50 == pytest.approx(0.77, abs=0.05), deck
    assert len({c for g in games for d in g.decks for c in d.cards}) == 86
    assert len({g.id for g in games}) == len({g.seed for g in games}) == 1000
    assert "86 of 86" in coverage(games, schedule.cards)


def test_shares_must_fit_a_block():
    with pytest.raises(ValueError):
        Mix(swapped=0.21)
