"""Recording games: the drawing of actions, the file format, and the loop on a made-up battle."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from synthetic import CARDS, metadata

from cr_generalist import generate as module
from cr_generalist.decks import CardFacts, Deck
from cr_generalist.games import game_files, problems, read_game, read_meta, write_game
from cr_generalist.generate import Config, Generator, sharpen
from cr_generalist.layout import Layout
from cr_generalist.pace import Limits, Pace
from cr_generalist.report import report
from cr_generalist.teachers import Choice, Teacher, TeacherEntry

LENGTH = 30


def _metadata():
    made = metadata()
    made["schema"]["play_delay_ticks"] = 20
    made["config"] = {"decision_ticks": 5, "level": 11, "tower_level": 11, "max_ticks": 0}
    made["mask_version"] = 2
    made["vocabulary"] = {**made["vocabulary"], "data_version": "made-up"}
    return made


class Battle:
    """Ends after ``LENGTH`` decisions; seat 0 wins, or as the seed says something goes wrong."""

    fault_seeds: set = set()

    def __init__(self):
        self.metadata = _metadata()
        self.layout = la = Layout(self.metadata)
        self.vocabulary, self.fields = la.vocabulary, None
        self.observations = np.zeros((1, 2, la.seat_ints), np.int32)
        self.masks = np.zeros((1, 2, la.actions), np.uint8)
        self.dones = np.zeros(1, np.uint8)

    def reset(self, seeds, *decks_and_slots):
        self.seed, self.step_count = seeds[0], 0
        self.dones[0] = 0
        self._show()

    def _show(self):
        la = self.layout
        self.observations[:] = 0
        self.masks[:] = 0
        self.masks[..., 0] = 1
        for seat in (0, 1):
            seen = self.observations[0, seat]
            seen[la.one("seat")], seen[la.one("elixir")] = seat, 5 * la.scales["elixir_scale"]
            for slot, place in enumerate(la.header["hand_card"]):
                seen[place] = la.vocabulary.index(CARDS[slot])
            # An open first card in every other decision, on half of the tiles.
            if self.step_count % 2:
                self.masks[0, seat, 1 : 1 + la.tiles // 2] = 1

    def step(self, actions):
        self.step_count += 1
        self._show()
        self.dones[0] = self.step_count == LENGTH or self.seed in self.fault_seeds

    def info(self, index):
        return {"winner": 0 if self.dones[0] else -1, "truncated": 0, "crowns_0": 1, "crowns_1": 0,
                "tick": 5 * self.step_count, "illegal_0": 0, "illegal_1": 0,
                "fault": int(self.seed in self.fault_seeds)}  # fmt: skip

    def fault(self, index):
        return SimpleNamespace(kind="bug", message="made up")


class Sure(Teacher):
    """Acts half of the time; prefers the first open tile four to one over the last."""

    gives_probabilities = True

    def begin(self, battle, seat, assignment):
        assert len(assignment.deck) == 8

    def probabilities(self, battles, seats):
        masks = self.view.masks[battles, seats] != 0
        # Nobody but the seat itself is shown: the other rows are empty.
        shown = self.view.observations.any(-1).sum()
        assert shown <= 2 * self.view.count
        option = np.zeros((len(battles), 6))
        option[:, 0] = masks[:, 1:].any(-1)

        def tile(row, card):
            half = self.view.schema_tiles // 2
            out = np.zeros(self.view.schema_tiles)
            out[0], out[half - 1] = 0.8, 0.2
            return out

        return Choice(0.5 * option[:, 0], option, tile)

    def bind(self, view, registry):
        super().bind(view, registry)
        view.schema_tiles = Layout(view.metadata).tiles


class Plain(Teacher):
    max_batch = 1

    def actions(self, battles, seats):
        assert len(battles) == 1
        return np.zeros(1, np.int64)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs the generator on made-up battles and decks: ``run(games, **changes)``."""
    decks = [Deck(f"deck{i}", f"deck{i}", CARDS[0], tuple(CARDS), (0,) * 8) for i in range(3)]
    monkeypatch.setattr(module, "training_decks", lambda: decks)
    monkeypatch.setattr(module, "test_decks", lambda: [])
    monkeypatch.setattr(Battle, "fault_seeds", set())
    (tmp_path / "weights").write_bytes(b"made up")

    def entry(name, probabilities, **changes):
        return TeacherEntry(**{
            "name": name, "open": "none:none", "weights": tmp_path / "weights", "temperature": 0.5,
            "probabilities": probabilities, "license": "MIT", "rating": 1000, **changes,
        })  # fmt: skip

    def go(games, teachers=None, limits=None, before=None, **changes):
        teachers = teachers or {"sure": Sure(), "plain": Plain()}
        config = Config(**{
            "games": games, "seed": 3, "output": tmp_path / "games", "crforge": "v0",
            "data_version": "made-up", "battles": 3,
            "teachers": tuple(entry(n, t.gives_probabilities) for n, t in teachers.items()),
            "mix": module.Mix(swapped=0), **changes,
        })  # fmt: skip
        config.output.mkdir(exist_ok=True)
        pace = Pace(config.output, limits or Limits(hot_c=None, free_gb=0), look_every=0)
        facts = {card: CardFacts(3) for card in CARDS}
        generator = Generator(config, facts, teachers, Battle, pace, lambda line: None)
        if before:
            before(generator)
        generator.run()
        return generator

    go.folder = tmp_path / "games"
    return go


def test_sharpen():
    p = np.array([0.8, 0.2, 0.0])
    assert sharpen(p, 1) == pytest.approx(p)
    assert sharpen(p, 2) == pytest.approx([2 / 3, 1 / 3, 0])  # the square roots, 2 to 1
    with pytest.raises(ValueError):
        sharpen(np.zeros(3), 2)


def test_games_are_recorded_whole(run):
    generator = run(50)
    files = list(game_files(run.folder))
    assert len(files) == generator.finished == 50 and not list(run.folder.glob("*.part"))
    kinds, plays, last = set(), 0, 0
    for file in files:
        game = read_game(file)
        assert problems(game) == [] and game.meta == read_meta(file)
        assert game.meta["result"] == "seat0" and game.meta["end_tick"] == 5 * LENGTH
        for seat, about in zip(game.seats, game.meta["seats"], strict=True):
            assert len(seat) == about["decisions"] == LENGTH
            assert seat.masks[::2, 1:].sum() == 0 and seat.masks[1::2, 1].all()
            assert (seat.observations[:, game.layout.one("elixir")] > 0).all()
            full = about["teacher"] == "sure"
            kinds.add((full, about["more_random"]))
            assert (seat.probs_kind == full).all() and (seat.p_act is not None) == full
            assert about["temperature_used"] == (1.0 if about["more_random"] else 0.5)
            assert about["more_random"] == (full and game.meta["more_random"])
            if not full:
                continue
            assert seat.p_act.tolist() == [0, 0.5] * (LENGTH // 2)
            acted = seat.actions > 0
            assert about["plays"] == ({CARDS[0]: acted.sum()} if acted.any() else {})
            # Kept as the teacher gave them, also in the more random games.
            assert np.allclose(seat.p_tile[acted][:, 0], 0.8, atol=1e-3)
            assert not seat.p_tile[~acted].any()
            if about["more_random"]:
                plays, last = plays + acted.sum(), last + (seat.actions > 1).sum()
    assert kinds == {(True, False), (True, True), (False, False)}
    assert 0.2 < last / plays < 0.47  # a third at twice the temperature, a fifth without
    text = report(run.folder)
    assert "50 games" in text and "sure - plain" not in text and "plain - sure" in text
    assert "seat 0: " in text


def test_goes_on_with_exactly_the_missing_games(run):
    first = run(20)
    files = {f.name: f.read_bytes() for f in game_files(run.folder)}
    gone = sorted(files)[3:6]
    for name in gone:
        (run.folder / name).unlink()
    (run.folder / "s3-000009.part").write_bytes(b"half")
    second = run(25)
    assert first.finished == 20 and second.finished == 5 + len(gone)
    after = {f.name: f.read_bytes() for f in game_files(run.folder)}
    assert len(after) == 25 and not list(run.folder.glob("*.part"))
    assert all(after[name] == data for name, data in files.items() if name not in gone)
    for name in gone:
        assert read_meta(run.folder / name)["seed"] > 0


def test_a_stop_loses_only_the_games_in_play(run):
    def stop_later(generator):
        ask, calls = generator._decide, []

        def decide():
            calls.append(1)
            if len(calls) == 2 * LENGTH + 5:
                generator.pace.stop("SIGINT")
            ask()

        generator._decide = decide

    assert run(40, before=stop_later).finished == 6
    assert "ended (SIGINT)" in (run.folder / "status.txt").read_text()
    assert run(40).finished == 34


def test_bad_games_are_counted_and_not_kept(run):
    seeds = []

    def spoil(generator):
        games = generator.schedule.games(30)
        seeds.extend([games[4], games[7]])
        # The first fails once, the second on both tries.
        Battle.fault_seeds = {games[4].seed, games[7].seed, module.seed_of(games[7].id, 2)}

    generator = run(30, before=spoil)
    assert generator.finished == 29 and generator.discarded == 3 and generator.given_up == 1
    lines = [json.loads(x) for x in (run.folder / "discarded.jsonl").read_text().splitlines()]
    assert sorted(x["id"] for x in lines) == sorted([seeds[0].id, seeds[1].id, seeds[1].id])
    assert all("made up" in x["why"] for x in lines)
    assert read_meta(run.folder / f"{seeds[0].id}.npz")["attempt"] == 2
    assert run(30).finished == 0  # not tried for ever


@pytest.mark.parametrize("what", ["closed", "raises", "shape"])
def test_a_broken_teacher_ends_the_run(run, what):
    class Broken(Teacher):
        def actions(self, battles, seats):
            if what == "raises":
                raise RuntimeError("no memory")
            return np.full(len(battles) + (what == "shape"), 5)  # the first decision opens nothing

    generator = run(100, teachers={"broken": Broken()})
    assert generator.finished == 0 and list(game_files(run.folder)) == []
    assert "discarded" in generator.pace.reason


def test_a_folder_holds_one_schedule(run):
    run(3)
    with pytest.raises(RuntimeError, match="seed"):
        run(3, seed=4)


def test_rules_are_checked(run, monkeypatch):
    monkeypatch.setattr(module, "PLAY_DELAY_TICKS", 10)
    with pytest.raises(RuntimeError, match="play delay is 20, it must be 10"):
        run(1)


def test_problems_are_found(run, tmp_path):
    run(6)
    game = next(g for g in map(read_game, game_files(run.folder)) if g.seats[0].p_act is not None)
    seat = game.seats[0]
    seat.actions[0] = 1
    assert "closed in the mask" in problems(game)[0]
    seat.actions[0] = 0
    seat.p_option[seat.actions > 0] = 0.7
    assert "add up" in " ".join(problems(game))
    game.meta["id"] = "again"
    assert read_game(write_game(tmp_path, game)).meta == game.meta


CONFIG = """
[run]
games = 5
seed = 1
output = "out"
crforge = "v0"
data_version = "0"
[limits]
hot_c = false
[[teachers]]
name = "{name}"
open = "a:b"
weights = "w.pt"
temperature = 1.0
probabilities = false
license = "MIT"
{extra}
"""


def test_config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG.format(name="bot", extra="ratings = { golem = 1535 }"))
    config = Config.read(path)
    assert config.output == tmp_path / "out" and config.limits.hot_c is None
    assert config.teachers[0].weights == tmp_path / "w.pt"
    assert config.teachers[0].rating_on("golem") == 1535
    with pytest.raises(ValueError, match="no rating"):
        config.teachers[0].rating_on("bait")


@pytest.mark.parametrize("name, extra", [("Buttercup e8", ""), ("b", 'path = "x/buttercup"')])
def test_the_held_out_bot_is_refused(tmp_path, name, extra):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG.format(name=name, extra=extra))
    with pytest.raises(ValueError, match="held out"):
        Config.read(path)


def test_the_held_out_weights_are_refused(run, monkeypatch):
    monkeypatch.setattr(module.TeacherEntry, "weights_sha256",
                        lambda self: "59d9221f90a27f2e9ba860c8e954569c8e239b1f844aafd80478416a292de770")  # fmt: skip # noqa: E501
    with pytest.raises(ValueError, match="held-out"):
        run(1)
