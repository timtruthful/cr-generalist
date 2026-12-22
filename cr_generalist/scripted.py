"""Battles against crforge's own scripted bot, under the rules the teacher games are played by:
TowerBench's, with a decision every 5 ticks and 20 ticks from a decision to its play (see
:mod:`cr_generalist.generate` for where they are written down)."""

from __future__ import annotations

import os

from .battles import CrforgeMissingError, open_battles
from .decks import Deck, card_facts, settle, test_decks, training_decks
from .generate import DECISION_TICKS, LEVEL, MASK_VERSION, PLAY_DELAY_TICKS
from .tables import Tables


def open_by_the_rules(count: int, threads: int = 1):
    battles = open_battles(
        count, threads, decision_ticks=DECISION_TICKS, level=LEVEL, tower_level=LEVEL,
        mask_version=MASK_VERSION,
    )  # fmt: skip
    delay = battles.schema.play_delay_ticks
    if delay != PLAY_DELAY_TICKS:
        raise RuntimeError(f"crforge's play delay is {delay} ticks, not {PLAY_DELAY_TICKS}")
    return battles


def decks_to_play(which: str) -> list[Deck]:
    """The ``training`` or the ``test`` decks, in the forms this data version has."""
    tables = os.environ.get("CRFORGE_TABLES")
    if not tables:
        raise CrforgeMissingError("CRFORGE_TABLES is not set")
    facts = card_facts(Tables(tables, LEVEL))
    chosen = {"training": training_decks, "test": test_decks}[which]()
    return [settle(deck, facts) for deck in chosen]


def scripted_bot(battles):
    """crforge's bot with its default settings: ``bot(observation, mask, rng)`` gives an action."""
    from crforge_env import ScriptedBot

    return ScriptedBot().bind(battles)
