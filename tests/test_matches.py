"""Win rates: the pairs, what is kept of them, and the interval, on the generator's made-up battle
(seat 0 always wins it)."""

import json

import numpy as np
import pytest
from synthetic import CARDS
from test_generate import CONFIG, Battle, Plain, Sure

from cr_generalist import generate as module
from cr_generalist.decks import CardFacts, Deck
from cr_generalist.games import game_files
from cr_generalist.generate import Config
from cr_generalist.matches import Matches, Result, describe, interval, match_config
from cr_generalist.pace import Limits, Pace


@pytest.fixture
def play(tmp_path, monkeypatch):
    decks = [Deck(f"deck{i}", f"deck{i}", CARDS[0], tuple(CARDS), (0,) * 8) for i in range(3)]
    monkeypatch.setattr(module, "training_decks", lambda: decks)
    monkeypatch.setattr(module, "test_decks", lambda: [])
    monkeypatch.setattr(Battle, "fault_seeds", set())
    for name in ("w.pt", "ours.pt", "cards"):
        (tmp_path / name).write_bytes(name.encode())
    text = CONFIG.format(name="Buttercup", extra="args = { rule = 1, device = 'cpu' }")
    (tmp_path / "config.toml").write_text(text.replace('data_version = "0"',
                                                       'data_version = "made-up"'))  # fmt: skip

    def go(pairs, spoil=None, **settings):
        config = Config.read(tmp_path / "config.toml", held_out=True)
        config = match_config(config, "Buttercup", tmp_path / "ours.pt", tmp_path / "cards", pairs,
                              **settings)  # fmt: skip
        config.output.mkdir(parents=True, exist_ok=True)
        players = {"network": Sure(), "Buttercup": Plain()}
        pace = Pace(config.output, Limits(hot_c=None, free_gb=0), look_every=0)
        facts = {card: CardFacts(3) for card in CARDS}
        matches = Matches(config, facts, players, Battle, pace, lambda line: None)
        if spoil:
            spoil(matches)
        matches.run()
        return matches

    go.folder = tmp_path
    return go


def test_each_battle_is_played_from_both_sides(play):
    matches = play(8)
    result = Result.read(matches.folder)
    assert len(result.games) == 16 and result.alone == 0
    for one, two in zip(result.games[::2], result.games[1::2], strict=True):
        assert one["seed"] == two["seed"]
        a, b = ([(s["teacher"], s["deck"]) for s in game["seats"]] for game in (one, two))
        assert [deck for _, deck in a] == [deck for _, deck in b]
        assert [name for name, _ in a] == ["network", "Buttercup"] == [name for name, _ in b][::-1]
    # Seat 0 wins, so each pair is one won and one lost.
    assert result.pairs == [0.5] * 8 and result.count(1) == result.count(0) == 8
    text = describe(result)
    assert "score 50.0%" in text and "8 won, 0 drawn, 8 lost" in text
    assert "under 2 in 16 games" in text  # the opponent never played a card


def test_nothing_is_kept_that_training_could_read(play):
    folder = play(3).folder
    assert not list(game_files(folder)) and len(list(folder.glob("*-[01].json"))) == 6
    assert "layout" not in json.loads(next(folder.glob("*-0.json")).read_text())


def test_more_games_are_added_and_never_mixed(play):
    assert play(3).finished == 6
    more = play(5)
    assert more.finished == 4 and len(Result.read(more.folder).pairs) == 5
    cooler = play(3, temperature=0.5)
    assert cooler.finished == 6 and cooler.folder != more.folder
    # How it is run is no other player; other weights of the network, or of the opponent, are.
    path = play.folder / "config.toml"
    path.write_text(path.read_text().replace("'cpu'", "'cuda'"))
    assert play(5).finished == 0
    path.write_text(path.read_text().replace("rule = 1", "rule = 2"))
    with pytest.raises(RuntimeError, match="players"):
        play(5)
    (play.folder / "ours.pt").write_bytes(b"later")
    assert play(3).finished == 6
    (play.folder / "w.pt").write_bytes(b"others")
    with pytest.raises(RuntimeError, match="teachers"):
        play(3)


def test_a_game_alone_does_not_count(play):
    def spoil(matches):
        game = matches._games()[2]
        # Both tries of one game of the second pair; the other game has the first try's seed too.
        real = matches._step

        def step(place, live):
            if live.game.id == game.id:
                raise module.BadGameError("made up")
            real(place, live)

        matches._step = step

    result = Result.read(play(4, spoil=spoil).folder)
    assert len(result.pairs) == 3 and result.alone == 1
    assert "left out: 1 games" in describe(result)


def test_interval():
    low, high = interval([0.0] * 5)
    assert low == 0 and 0.2 < high < 0.35  # as for 10 games lost of 10
    assert interval([1.0] * 5) == pytest.approx((1 - high, 1))
    low, high = interval([0.5] * 100)  # decks decide all: known better than from 200 single games
    assert 0.45 < low < 0.5 < high < 0.55
    low, high = interval([0.0, 1.0] * 50)  # both games of a pair always alike: 100 results
    assert low == pytest.approx(0.404, abs=0.003) and high == pytest.approx(0.596, abs=0.003)


@pytest.mark.parametrize("deck", [0.0, 0.3])
@pytest.mark.parametrize("skill, pairs", [(0.05, 8), (0.2, 8), (0.5, 8), (0.1, 100), (0.5, 100)])
def test_the_interval_holds_the_truth(skill, pairs, deck):
    """Made-up matches in which the decks move both games of a pair apart: 95% should hold it."""
    rng = np.random.default_rng(0)
    held = []
    for _ in range(2000):
        shift = rng.uniform(-deck, deck, pairs)
        chance = np.clip([skill + shift, skill - shift], 0, 1)
        truth = skill if skill - deck >= 0 else None
        if truth is None:  # cut off at 0: the mean is worked out
            grid = np.linspace(-deck, deck, 2001)
            truth = np.clip(skill + grid, 0, 1).mean()
        low, high = interval((rng.random((2, pairs)) < chance).mean(0).tolist())
        held.append(low <= truth <= high)
    assert np.mean(held) > 0.93
