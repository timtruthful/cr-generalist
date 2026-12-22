"""Recording games in crforge itself. Skipped where it or its tables are missing."""

import os
from collections import Counter

import numpy as np
import pytest

from cr_generalist.decks import card_facts, check, settle, test_decks, training_decks
from cr_generalist.games import game_files, problems, read_game
from cr_generalist.generate import Config, Generator
from cr_generalist.pace import Limits, Pace
from cr_generalist.report import report
from cr_generalist.tables import Tables
from cr_generalist.teachers import Choice, Teacher, TeacherEntry


@pytest.fixture(scope="module")
def facts(tables_folder):
    return card_facts(Tables(tables_folder, 11))


class Anything(Teacher):
    """Plays any open card on any open tile, now and then."""

    gives_probabilities = True

    def probabilities(self, battles, seats):
        masks = self.view.masks[battles, seats].astype(float)
        cards = masks[:, 1:2305].reshape(-1, 4, 576)
        option = np.concatenate([cards.any(-1), masks[:, 2305:]], 1).astype(float)
        some = option.sum(1, keepdims=True)
        option = np.divide(option, some, out=option, where=some > 0)
        act = 0.05 * (some[:, 0] > 0)
        return Choice(act, option, lambda row, card: cards[row, card] / cards[row, card].sum())


class Moves(Anything):
    """The same, telling its moves alone."""

    gives_probabilities = False

    def begin(self, battle, seat, assignment):
        self.rng = assignment.rng

    def actions(self, battles, seats):
        open_ = [np.flatnonzero(m) for m in self.view.masks[battles, seats]]
        return np.array([self.rng.choice(o) if self.rng.random() < 0.05 else 0 for o in open_])


def test_every_deck_is_legal_in_the_tables(facts):
    decks = [settle(deck, facts) for deck in training_decks() + test_decks()]
    for deck in decks:
        check(deck, facts)
    plain = [d.id for d, was in zip(decks, training_decks() + test_decks(), strict=True)
             if d.slots != was.slots]  # fmt: skip
    # The Archer Queen's evolution came with 17.456.
    assert set(plain) <= {"royal-hogs", "minion-giant", "mega-knight"}


def test_real_games_are_recorded(facts, open_real, tmp_path):
    (tmp_path / "weights").write_bytes(b"none")
    entries = tuple(
        TeacherEntry(name, "none:none", tmp_path / "weights", 1.0, full, "none", rating=1000)
        for name, full in (("anything", True), ("moves", False))
    )
    data = os.path.basename(os.environ["CRFORGE_TABLES"].rstrip("/"))
    config = Config(3, 5, tmp_path / "games", "a build", data, entries, battles=3)
    config.output.mkdir()

    def open_battle():
        battle = open_real(1, decision_ticks=5, level=11, tower_level=11, mask_version=2)
        battle.set_autoreset(False)
        return battle

    said = []
    pace = Pace(config.output, Limits(hot_c=None, free_gb=0))
    teachers = {"anything": Anything(), "moves": Moves()}
    generator = Generator(config, facts, teachers, open_battle, pace, said.append)
    assert generator.run() == 3 and generator.discarded == 0, said
    for file in game_files(config.output):
        game = read_game(file)
        la = game.layout
        assert problems(game) == [] and la.data_version == data
        for seat, about in zip(game.seats, game.meta["seats"], strict=True):
            ticks = seat.observations[:, la.one("tick")]
            assert (np.diff(ticks) == 5).all() and 0 < game.meta["end_tick"] - ticks[-1] <= 5
            assert (seat.observations[:, la.one("play_delay_ticks")] == 20).all()
            deck = [la.vocabulary[i] for i in seat.observations[0, list(la.header["deck"])]]
            assert Counter(deck) == Counter(about["cards"])
            assert sum(about["plays"].values()) > 5 and set(about["plays"]) <= set(deck)
            # What was played is what the seat is shown on its way a decision later.
            t = int(np.flatnonzero((seat.actions > 0) & (seat.actions < la.first_ability))[0])
            slot = (seat.actions[t] - 1) // la.tiles
            card = seat.observations[t, la.header["hand_card"][slot]]
            assert card in seat.observations[t + 1, list(la.header["pending_card"])]
    assert "3 games" in report(config.output)
