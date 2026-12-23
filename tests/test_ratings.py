import json

import numpy as np
import pytest
import synthetic
from test_training import make, tiny  # noqa: F401  (tiny: every run here has a tiny network)

from cr_generalist.games import read_about, read_meta
from cr_generalist.loader import Game, GameSet, described, teachers_table, weigh
from cr_generalist.ratings import _Results, correct, gain

DECKS = [f"deck{i}" for i in range(6)]
SHIFT = {"good": 50, "even": 0, "bad": -60}


def published(teacher: str, deck: str) -> float:
    return {"good": 1500, "even": 1480, "bad": 1450}[teacher] + 15 * DECKS.index(deck)


def true(teacher: str, deck: str) -> float:
    deviation = 60 if (teacher, deck) == ("bad", "deck2") else 0
    return published(teacher, deck) + SHIFT[teacher] + 40 * (-1) ** DECKS.index(deck) + deviation


def game(i, teachers, decks, winner, normal=True) -> Game:
    return Game(
        file=f"g{i}.npz", id=f"g{i}", decisions=100, agreed=(1.0, 1.0), winner=winner,
        teachers=teachers, decks=decks, bases=decks, moves=(1, 1), full=(0, 0),
        ratings=tuple(map(published, teachers, decks)), normal=normal,
    )  # fmt: skip


def played(count: int, seed=0, **changes) -> list[Game]:
    """Games between teachers of known strength."""
    rng = np.random.default_rng(seed)
    games = []
    for i in range(count):
        teachers = tuple(str(t) for t in rng.choice(list(SHIFT), 2))
        decks = tuple(str(d) for d in rng.choice(DECKS, 2))
        behind = true(teachers[1], decks[1]) - true(teachers[0], decks[0])
        winner = int(rng.random() > 1 / (1 + 10 ** (behind / 400)))
        games.append(game(i, teachers, decks, winner, **changes))
    return games


def errors(ratings) -> np.ndarray:
    """How far the ratings are from the true ones; only differences between them mean anything."""
    off = np.array([ratings(t, d) - true(t, d) for t in SHIFT for d in DECKS])
    return off - off.mean()


def test_the_true_ratings_are_found_back():
    games = played(12000)
    ratings = correct(games).ratings
    left = errors(lambda t, d: ratings[d][t])
    assert left.std() < 15 < 55 < errors(published).std()
    assert ratings["deck2"]["bad"] - published("bad", "deck2") > SHIFT["bad"] + 40 + 30
    before, better, error = gain(games)
    assert better > 4 * error > 0 and before - better < 0.6931


def test_few_games_change_little():
    """Even when the weaker side wins them all."""
    games = [game(i, ("bad", "good"), ("deck0", "deck5"), 0) for i in range(5)]
    ratings = correct(games).ratings
    assert 0 <= ratings["deck0"]["bad"] - published("bad", "deck0") < 60
    for seed in range(5):
        ratings = correct(played(20, seed)).ratings
        assert all(
            abs(r - published(t, d)) < 40 for d, of in ratings.items() for t, r in of.items()
        )


def test_only_games_at_normal_temperature_count():
    games = played(300)
    more = games + played(300, seed=1, normal=False)
    assert correct(more) == correct(games)
    none = correct(played(50, normal=False))
    assert none.fitted == 0 and none.ratings["deck3"]["even"] == published("even", "deck3")


def test_a_part_left_out_is_nowhere_in_the_ratings():
    results = _Results(played(2000))
    every = np.arange(2000)
    change = dict(zip(results.cells, results.fit((40, 40, 0), every) - results.published,
                      strict=True))  # fmt: skip
    for deck in DECKS:
        apart = change[deck, "good"] - change[deck, "bad"]
        assert apart == pytest.approx(change["deck0", "good"] - change["deck0", "bad"])
        assert apart > 60


def test_games_between_the_same_teacher_tell_of_the_decks():
    winners = np.random.default_rng(0).random(400) > 0.75
    games = [game(i, ("even", "even"), ("deck0", "deck1"), int(w)) for i, w in enumerate(winners)]
    ratings = correct(games).ratings
    ahead = ratings["deck0"]["even"] - ratings["deck1"]["even"]
    assert ahead > 100 > 0 > published("even", "deck0") - published("even", "deck1")


def test_weights_follow_the_corrected_ratings():
    alone = game(0, ("good", "bad"), ("deck0", "deck1"), 1)
    games = weigh([alone], correct([alone]))
    assert games[0].agreed == games[0].weights == (1.0, 1.0)  # one teacher on each deck
    games = played(3000)
    corrected = correct(games)
    of = corrected.ratings["deck0"]
    weighed = weigh(games, corrected)
    agreed = {t: a for g in weighed for d, t, a in zip(g.bases, g.teachers, g.agreed, strict=True)
              if d == "deck0"}  # fmt: skip
    assert agreed["good"] == 1
    assert agreed["bad"] == pytest.approx(0.5 ** ((of["good"] - of["bad"]) / 100))
    assert teachers_table(weighed, corrected).count("\n") == 2 + 1 + 18


def test_ratings_that_are_missing_or_differ_are_refused(tmp_path):
    one = game(0, ("good", "bad"), ("deck0", "deck1"), 1)
    other = Game(**{**vars(one), "ratings": (1500.0, 1.0)})
    with pytest.raises(ValueError, match="another rating"):
        correct([one, other])
    with pytest.raises(ValueError, match="does not say"):
        correct([Game(**{**vars(one), "ratings": None})])


# -- from files --------------------------------------------------------------------------------


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "games"
    folder.mkdir()
    for i in range(12):
        synthetic.write_game(folder, f"g{i:02}", count=20 + i, seed=i, decks="aa", full=False)
    return folder


def test_descriptions_alone_give_the_same_weights(folder):
    (folder / "zz.npz").write_bytes(b"PK half a file")
    games, unreadable = described(folder)
    corrected = correct(games)
    data = GameSet.scan(folder, "corrected")
    assert unreadable == 1 and corrected == data.corrected
    assert teachers_table(weigh(games, corrected), corrected) == teachers_table(
        data.games, data.corrected
    )


@pytest.mark.parametrize("extra", [0, 200_000])
def test_a_description_is_read_whole_however_long(tmp_path, extra):
    noise = np.random.default_rng(0).integers(0, 10, extra).tolist()
    synthetic.write_game(tmp_path, "g", document={**synthetic.metadata(), "config": {"x": noise}})
    path = tmp_path / "g.npz"
    assert read_meta(path) == read_about(path)[0]
    assert read_meta(path)["layout"]["config"]["x"] == noise


def test_a_run_keeps_its_ratings(tmp_path, folder):
    run = tmp_path / "run"
    for i in range(12, 40):
        synthetic.write_game(folder, f"g{i}", seed=i, decks="aa", full=False)
    first = make(run, folder, ratings="corrected")
    first.train_step()
    first.save()
    kept = first.data.corrected
    assert kept.ratings["a"]["one"] > 1500 and kept.games["a"] == {"one": 40, "two": 40}
    assert f"| a | one | 1500 | {kept.ratings['a']['one']:.0f} | 40 | 1.000 |" in (
        run / "record.md"
    ).read_text()  # fmt: skip
    for i in range(40, 50):
        synthetic.write_game(folder, f"g{i}", seed=i, decks="aa", full=False, result="seat1")
    again = make(run, folder, ratings="corrected")
    assert again.data.corrected == kept and again.data.games == first.data.games
    with pytest.raises(ValueError, match="cannot change its ratings"):
        make(run, folder, ratings="published", change="no")


def test_the_published_ratings_are_there_to_go_back_to(tmp_path, folder):
    run = tmp_path / "run"
    make(run, folder, ratings="corrected")  # stopped before its first checkpoint
    trainer = make(run, folder, ratings="published")
    assert trainer.data.corrected is None and trainer.data.games[0].agreed == (1.0, 0.5)
    assert "published ratings" in (run / "record.md").read_text()
    # A run from before there was a choice used these.
    trainer.train_step()
    trainer.save()
    setting = json.loads((run / "config.json").read_text())
    del setting["ratings"]
    (run / "config.json").write_text(json.dumps(setting))
    assert make(run, folder, ratings="published").step == 1
