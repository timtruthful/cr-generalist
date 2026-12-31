"""Playing the scheduled games between teachers and recording what each seat saw and did.

Matches follow TowerBench's published rules (https://github.com/ofthevalley/towerbench-eval at
b430198: ``docs/spec.md``, "Simulation Environment", and ``towerbench/rules.py``): a decision every
5 ticks of 50 ms, a play that runs 20 ticks after it is given, cards and towers at level 11,
crforge's mask rule 2, up to 180 s and 120 s of overtime, and a teacher sees its own seat alone.

Several battles run side by side so that teachers can answer in batches; a finished one is
replaced at once by the next game of the schedule. Only whole, checked games are written. What is
in play when the run ends is played again next time.
"""

from __future__ import annotations

import json
import os
import time
import tomllib
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .decks import CardFacts, card_facts, test_decks, training_decks
from .games import (
    FULL_PROBABILITIES,
    NO_PROBABILITIES,
    RecordedGame,
    SeatGame,
    layout_metadata,
    problems,
    write_game,
)
from .layout import Layout
from .pace import Limits, Pace
from .schedule import Mix, Schedule, ScheduledGame, seed_of
from .tables import Tables
from .teachers import (
    Assignment,
    Choice,
    PublicFields,
    Teacher,
    TeacherEntry,
    View,
    refuse_held_out,
    refuse_held_out_weights,
)

DECISION_TICKS = 5
TICK_MS = 50
PLAY_DELAY_TICKS = 20
LEVEL = 11
MASK_VERSION = 2
MAX_DECISIONS = 1300
"""a guard: 180 s and 120 s of overtime are 1,200 decisions, and the clock starts a little late"""
USUAL_DECISIONS = 950
"""in a game, to count what is under way in the speed"""
ATTEMPTS = 2
"""how often a game is tried, with another seed each time, before it is given up"""
FULL_ELIXIR = 0.98


@dataclass(frozen=True)
class Config:
    games: int
    seed: int
    output: Path
    crforge: str
    """the release tag of the build, kept with every game"""
    data_version: str
    teachers: tuple[TeacherEntry, ...]
    battles: int = 4
    """played side by side: more is faster on a GPU, and loses more when the run is killed"""
    threads: int = 3
    """for the teachers' libraries that ask OMP_NUM_THREADS"""
    mix: Mix = field(default_factory=Mix)
    limits: Limits = field(default_factory=Limits)

    @staticmethod
    def read(path: str | Path, held_out: bool = False) -> Config:
        """``held_out`` lets the held-out bot be listed: only to measure against it."""
        path = Path(path).resolve()
        with open(path, "rb") as file:
            document = tomllib.load(file)
        run = dict(document["run"])
        run["output"] = (path.parent / Path(run["output"]).expanduser()).resolve()
        limits = dict(document.get("limits", {}))
        for name in ("hot_c", "target_c"):
            if limits.get(name) is False:
                limits[name] = None
        teachers = tuple(TeacherEntry.read(t, path.parent) for t in document.get("teachers", ()))
        config = Config(
            **run, teachers=teachers, mix=Mix(**document.get("mix", {})), limits=Limits(**limits)
        )
        if not teachers or len({t.name for t in teachers}) != len(teachers):
            raise ValueError("the config must list teachers, each under its own name")
        if not held_out:
            refuse_held_out(teachers)
        return config

    def schedule(self, facts: Mapping[str, CardFacts]) -> Schedule:
        decks = training_decks()
        ratings = {d.id: {t.name: t.rating_on(d.id) for t in self.teachers} for d in decks}
        for t in self.teachers:
            unknown = set(t.ratings) - set(ratings)
            if unknown:
                raise ValueError(f"teacher {t.name} is rated on unknown decks: {sorted(unknown)}")
        return Schedule(self.seed, ratings, facts, decks, test_decks(), self.mix)


def sharpen(probabilities: np.ndarray, factor: float) -> np.ndarray:
    """The same distribution at ``factor`` times the temperature it was made at."""
    p = np.maximum(np.asarray(probabilities, np.float64), 0)
    if factor != 1:
        p = np.where(p > 0, p, 0) ** (1 / factor) * (p > 0)
    total = p.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("a teacher's probabilities add up to nothing")
    return p / total


def draw(
    layout: Layout, rng, act: float, option: np.ndarray, tile: Callable[[int], np.ndarray],
    factor: float = 1.0,
) -> tuple[int, np.ndarray | None]:  # fmt: skip
    """An action drawn from a teacher's probabilities, and those of the tiles where a card is
    played. ``factor`` times the temperature changes which card and tile are drawn, not how often
    the teacher acts."""
    if not 0 <= act <= 1:
        raise ValueError(f"a teacher acts with probability {act}")
    if rng.random() >= act:
        return 0, None
    chosen = int(rng.choice(layout.options, p=sharpen(option, factor)))
    if chosen >= layout.hand_slots:
        return layout.ability(chosen - layout.hand_slots), None
    tiles = np.asarray(tile(chosen))
    place = int(rng.choice(layout.tiles, p=sharpen(tiles, factor)))
    return 1 + chosen * layout.tiles + place, tiles


def check_rules(battle, data_version: str) -> None:
    """Raises RuntimeError unless a battle follows the rules at the top of this file."""
    config = battle.metadata["config"]
    found = {
        "decision interval": config["decision_ticks"],
        "play delay": battle.metadata["schema"]["play_delay_ticks"],
        "card level": config["level"],
        "tower level": config["tower_level"],
        "mask rule": battle.metadata["mask_version"],
        "data version": battle.metadata["vocabulary"]["data_version"],
    }
    wanted = (DECISION_TICKS, PLAY_DELAY_TICKS, LEVEL, LEVEL, MASK_VERSION, data_version)
    for (name, value), want in zip(found.items(), wanted, strict=True):
        if value != want:
            raise RuntimeError(f"{name} is {value}, it must be {want}")


def open_battle(fields: bool = False, threads: int = 1):
    """One battle by the rules. crforge gives new decks to all battles of a vector or to none, so
    each is a vector of its own. ``threads`` is the most of them stepped at once."""
    from .battles import open_battles

    battle = open_battles(
        1, fields=fields, decision_ticks=DECISION_TICKS, level=LEVEL, tower_level=LEVEL,
        mask_version=MASK_VERSION,
        jvm_args=["-Xmx700m", "-XX:+UseSerialGC", f"-XX:ActiveProcessorCount={threads}"],
    )  # fmt: skip
    battle.set_autoreset(False)
    return battle


def wasted_elixir(observations: np.ndarray, layout: Layout) -> np.ndarray:
    """What each decision lost at a full bar, in elixir."""
    la = layout
    elixir = observations[..., la.one("elixir")] / la.scales["elixir_scale"]
    bar = np.maximum(observations[..., la.one("full_bar_ms")], 1)
    return np.where(elixir >= la.max_elixir, la.max_elixir * DECISION_TICKS * TICK_MS / bar, 0)


class BadGameError(Exception):
    """This game can't be kept; the message says why."""


class Seat:
    """One seat of a game under way."""

    def __init__(self, layout: Layout, teacher: str, factor: float, full: bool, rng):
        self.layout, self.teacher, self.factor, self.full, self.rng = (
            layout, teacher, factor, full, rng,
        )  # fmt: skip
        self.rows: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.actions: list[int] = []
        self.p_act: list[float] = []
        self.p_option: list[np.ndarray] = []
        self.p_tile: list[np.ndarray | None] = []
        self.refused: Counter = Counter()

    def see(self, observation: np.ndarray, mask: np.ndarray) -> None:
        # Only up to the last value that is not 0: most of the unit rows are empty.
        used = np.flatnonzero(observation)
        self.rows.append(observation[: used[-1] + 1 if len(used) else 0].copy())
        self.masks.append(np.packbits(mask != 0))

    def draw(self, act: float, option: np.ndarray, tile: Callable[[int], np.ndarray]) -> int:
        """Draws an action from a teacher's probabilities and keeps them."""
        self.p_act.append(float(act))
        self.p_option.append(np.asarray(option, np.float16))
        action, tiles = draw(self.layout, self.rng, act, option, tile, self.factor)
        self.p_tile.append(None if tiles is None else tiles.astype(np.float16))
        return action

    def record(self) -> SeatGame:
        la, t = self.layout, len(self.actions)
        observations = np.zeros((t, la.seat_ints), np.int32)
        for into, row in zip(observations, self.rows, strict=True):
            into[: len(row)] = row
        masks = np.unpackbits(np.stack(self.masks), axis=-1, count=la.actions).astype(bool)
        kind = FULL_PROBABILITIES if self.full else NO_PROBABILITIES
        seat = SeatGame(observations, masks, np.array(self.actions), np.full(t, kind, np.uint8))
        if self.full:
            seat.p_act = np.array(self.p_act, np.float16)
            seat.p_option = np.stack(self.p_option)
            seat.p_tile = np.zeros((t, la.tiles), np.float16)
            for into, tiles in zip(seat.p_tile, self.p_tile, strict=True):
                if tiles is not None:
                    into[:] = tiles
        return seat


@dataclass
class Live:
    """A battle and the game played in it."""

    battle: Any
    game: ScheduledGame | None = None
    seed: int = 0
    attempt: int = 1
    seats: tuple[Seat, Seat] | None = None


class Generator:
    HELD_OUT = False
    """whether the held-out bot may play: never in games that are trained on"""
    SUFFIX = ".npz"
    write = staticmethod(write_game)

    def __init__(
        self,
        config: Config,
        facts: Mapping[str, CardFacts],
        teachers: Mapping[str, Teacher],
        open_battle: Callable[[], Any],
        pace: Pace,
        say: Callable[[str], None] = print,
    ):
        self.config, self.pace, self.say = config, pace, say
        self.folder = config.output
        self.schedule = config.schedule(facts)
        self.entries = {entry.name: entry for entry in config.teachers}
        self.teachers = teachers
        self.hashes = {name: entry.weights_sha256() for name, entry in self.entries.items()}
        if not self.HELD_OUT:
            for name, sha in self.hashes.items():
                refuse_held_out_weights(name, sha)
        self.live = [Live(open_battle()) for _ in range(config.battles)]
        first = self.live[0].battle
        check_rules(first, config.data_version)
        self.layout = Layout(first.metadata)
        self.kept_layout = layout_metadata(first.metadata)
        enums = (first.metadata.get("fields") or {}).get("enums") or {}
        self.refusals = {
            "last_run_refusal": enums.get("run_refusal") or {},
            "last_ability_run_refusal": enums.get("ability_refusal") or {},
        }
        self.views = {}
        tables = os.environ.get("CRFORGE_TABLES")
        for name, teacher in teachers.items():
            view = View(first, config.battles, Path(tables) if tables else None,
                        teacher.needs_fields)  # fmt: skip
            registry = None
            if teacher.needs_fields:
                from crforge_env.fields import Registry

                registry = PublicFields(
                    Registry.from_metadata(first.metadata["fields"]), teacher.hidden_reads
                )
            teacher.bind(view, registry)
            self.views[name] = view
        self.finished = self.discarded = 0
        self.spent: dict[str, list[float]] = {name: [0.0, 0] for name in teachers}
        """seconds each teacher took to answer, and the decisions it answered"""
        self._writer = ThreadPoolExecutor(1)
        self._writing: deque[tuple[ScheduledGame, int, Future]] = deque()
        self._started = self._told = time.monotonic()

    # -- the run's folder ----------------------------------------------------------------------

    def _manifest(self) -> dict[str, Any]:
        """All that decides which games are played. A folder holds the games of one such set."""
        c, s = self.config, self.schedule
        return {
            "seed": c.seed,
            "crforge": c.crforge,
            "data_version": c.data_version,
            "mix": asdict(c.mix),
            "teachers": {
                name: {"weights_sha256": self.hashes[name], "temperature": e.temperature,
                       "probabilities": e.probabilities, "license": e.license,
                       "ratings": {d.id: e.rating_on(d.id) for d in s.decks}}
                for name, e in self.entries.items()
            },
            "decks": {d.id: [list(d.cards), list(d.slots)] for d in s.decks},
            "test_decks": {d.id: list(d.cards) for d in s.tests},
        }  # fmt: skip

    def _open_folder(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / "run.json"
        manifest = json.loads(json.dumps(self._manifest()))
        if path.exists():
            before = json.loads(path.read_text(encoding="utf-8"))
            changed = [key for key in manifest if manifest[key] != before.get(key)]
            if changed:
                raise RuntimeError(
                    f"{self.folder} holds games of another schedule ({', '.join(changed)} "
                    "changed): give this run its own folder"
                )
        else:
            _write_text(path, json.dumps(manifest, indent=1))
        for part in self.folder.glob("*.part"):
            part.unlink()

    def _games(self) -> list[ScheduledGame]:
        return self.schedule.games(self.config.games)

    def _missing(self) -> deque[tuple[ScheduledGame, int]]:
        """The games still to play, each with the attempt it is on."""
        done = {path.stem for path in self.folder.glob(f"*{self.SUFFIX}")}
        failed: Counter = Counter()
        log = self.folder / "discarded.jsonl"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    failed[json.loads(line)["id"]] += 1
                except json.JSONDecodeError:
                    pass  # cut short by a kill
        games = self._games()
        self.done_before = sum(game.id in done for game in games)
        self.given_up = sum(failed[g.id] >= ATTEMPTS and g.id not in done for g in games)
        return deque(
            (game, failed[game.id] + 1)
            for game in games
            if game.id not in done and failed[game.id] < ATTEMPTS
        )

    # -- playing -------------------------------------------------------------------------------

    def run(self) -> int:
        """Plays what is missing. The number of games written."""
        self._open_folder()
        self.todo = self._missing()
        self.say(f"{self.done_before} of {self.config.games} games are there, "
                 f"{len(self.todo)} to play, {self.given_up} given up")  # fmt: skip
        self._started = time.monotonic()
        self._tell(force=True)
        try:
            while self._busy() and self.pace.wait(self._tell):
                self._decide()
                self._collect()
                self._tell()
        finally:
            self._collect(wait=True)
            self._writer.shutdown()
            left = len(self.todo) + sum(live.game is not None for live in self.live)
            self._tell(force=True, ended=self.pace.reason or ("done" if not left else "error"))
            for name, (seconds, rows) in self.spent.items():
                if rows:
                    self.say(f"{name}: {seconds / rows * 1000:.1f} ms a decision, "
                             f"{seconds:.0f} s in all")  # fmt: skip
            self.pace.close()
        return self.finished

    def _busy(self) -> bool:
        """Whether a game is under way, once free battles are given what is left to play."""
        if not any(live.game for live in self.live):
            self._collect(wait=True)  # a game that fails its last check is played again
        for place, live in enumerate(self.live):
            if live.game is None and self.todo:
                self._next(place)
        return any(live.game for live in self.live)

    def _next(self, place: int) -> None:
        """Starts the next game of the schedule in a free battle."""
        live = self.live[place]
        live.game = None
        if not self.todo:
            return
        game, live.attempt = self.todo.popleft()
        live.seed = game.seed if live.attempt == 1 else seed_of(game.id, live.attempt)
        (deck0, deck1) = game.decks
        live.battle.reset([live.seed], deck0.cards, deck1.cards, deck0.slots, deck1.slots)
        seats = []
        for s, name in enumerate(game.teachers):
            full = self.entries[name].probabilities
            factor = self.config.mix.temperature_factor if game.more_random and full else 1.0
            rng = np.random.default_rng([live.seed, s, 2])
            seats.append(Seat(self.layout, name, factor, full, rng))
            deck = game.decks[s]
            own = np.random.default_rng([live.seed, s, 3])
            self.views[name].fill(place, s, live.battle)
            self.teachers[name].begin(place, s, Assignment(deck.cards, deck.slots, own))
        live.seats, live.game = tuple(seats), game

    def _decide(self) -> None:
        """One decision in every battle."""
        rows: dict[str, list[tuple[int, int]]] = {name: [] for name in self.teachers}
        for place, live in enumerate(self.live):
            if live.game is None:
                continue
            for s, seat in enumerate(live.seats):
                rows[seat.teacher].append((place, s))
                self.views[seat.teacher].fill(place, s, live.battle)
                seat.see(live.battle.observations[0, s], live.battle.masks[0, s])
        bad: dict[int, str] = {}
        for name, own in rows.items():
            size = self.teachers[name].max_batch or max(len(own), 1)
            for start in range(0, len(own), size):
                part = own[start : start + size]
                asked = time.perf_counter()
                try:
                    self._ask(name, part)
                except Exception as error:  # noqa: BLE001 - whatever a bot raises costs its games
                    for place, _ in part:
                        bad[place] = f"{name}: {type(error).__name__}: {error}"[:300]
                self.spent[name][0] += time.perf_counter() - asked
                self.spent[name][1] += len(part)
        for place, live in enumerate(self.live):
            if live.game is None:
                continue
            try:
                if place in bad:
                    raise BadGameError(bad[place])
                self._step(place, live)
            except BadGameError as error:
                self._end(place, live)
                self._discard(live.game, live.attempt, str(error))
                self._next(place)

    def _ask(self, name: str, rows: Sequence[tuple[int, int]]) -> None:
        teacher = self.teachers[name]
        places, seats = np.array(rows, np.int32).T
        if not self.entries[name].probabilities:
            actions = np.asarray(teacher.actions(places, seats))
            if actions.shape != (len(rows),):
                raise ValueError(f"{len(rows)} actions were asked for, not {actions.shape}")
        else:
            choice: Choice = teacher.probabilities(places, seats)
            actions = np.array([
                self.live[place].seats[s].draw(
                    float(choice.act[i]), choice.option[i], lambda card, i=i: choice.tile(i, card)
                )
                for i, (place, s) in enumerate(rows)
            ])  # fmt: skip
            teacher.played(places, seats, actions)
        for (place, s), action in zip(rows, actions.tolist(), strict=True):
            self.live[place].seats[s].actions.append(int(action))

    def _step(self, place: int, live: Live) -> None:
        battle = live.battle
        actions = [seat.actions[-1] for seat in live.seats]
        for s, action in enumerate(actions):
            if not 0 <= action < self.layout.actions or not battle.masks[0, s, action]:
                raise BadGameError(f"{live.seats[s].teacher}: action {action} is closed")
        battle.step(np.array([actions], np.int32))
        info = battle.info(0)
        for s, seat in enumerate(live.seats):
            if info[f"illegal_{s}"]:
                raise BadGameError(f"{seat.teacher}: crforge refused action {actions[s]}")
            for name, codes in self.refusals.items():
                code = int(battle.observations[0, s, self.layout.one(name)])
                if code:
                    seat.refused[codes.get(str(code), f"code {code}")] += 1
        if info["fault"]:
            fault = battle.fault(0)
            raise BadGameError(f"crforge {fault.kind}: {fault.message}"[:300])
        if battle.dones[0]:
            if info["truncated"] or info["winner"] < 0:
                raise BadGameError("the battle was cut short")
            self._end(place, live)
            while len(self._writing) >= 2:  # each waiting game holds its observations
                self._collect(wait=True)
            job = self._writer.submit(
                _keep, self.write, self.folder, live.seats, self._describe(live, info),
                self.kept_layout,
            )  # fmt: skip
            self._writing.append((live.game, live.attempt, job))
            self._next(place)
        elif len(live.seats[0].actions) >= MAX_DECISIONS:
            raise BadGameError(f"no end after {MAX_DECISIONS} decisions")

    def _end(self, place: int, live: Live) -> None:
        for s, seat in enumerate(live.seats):
            self.teachers[seat.teacher].end(place, s)
            self.views[seat.teacher].clear(place, s)

    def _describe(self, live: Live, info: Mapping[str, int]) -> dict[str, Any]:
        game, winner = live.game, info["winner"]
        seats = []
        for s, seat in enumerate(live.seats):
            entry, deck = self.entries[seat.teacher], game.decks[s]
            seats.append({
                "teacher": seat.teacher,
                "weights_sha256": self.hashes[seat.teacher],
                "license": entry.license,
                "temperature": entry.temperature,
                "temperature_used": entry.temperature * seat.factor,
                "more_random": seat.factor != 1,
                "rating": entry.rating_on(deck.base),
                "weight": self.schedule.weights[deck.base][seat.teacher],
                "deck": deck.id,
                "base_deck": deck.base,
                "cards": list(deck.cards),
                "slots": list(deck.slots),
                "illegal": 0,
                "refused": dict(seat.refused),
            })  # fmt: skip
        return {
            "id": game.id,
            "index": game.index,
            "seed": live.seed,
            "attempt": live.attempt,
            "crforge": self.config.crforge,
            "data_version": self.config.data_version,
            "level": LEVEL,
            "swapped": game.swapped,
            "more_random": game.more_random,
            "result": f"seat{winner}" if winner in (0, 1) else "draw",
            "crowns": [info["crowns_0"], info["crowns_1"]],
            "end_tick": info["tick"],
            "seats": seats,
        }

    # -- keeping count -------------------------------------------------------------------------

    def _discard(self, game: ScheduledGame, attempt: int, why: str) -> None:
        self.discarded += 1
        line = {"id": game.id, "attempt": attempt, "teachers": game.teachers, "why": why}
        with open(self.folder / "discarded.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
        self.say(f"discarded {game.id} (attempt {attempt}): {why}")
        if attempt < ATTEMPTS:
            self.todo.append((game, attempt + 1))
        else:
            self.given_up += 1
        if self.discarded >= 10 and self.discarded > 0.1 * self.finished:
            self.pace.stop(f"{self.discarded} games discarded against {self.finished} kept")

    def _collect(self, wait: bool = False) -> None:
        while self._writing and (wait or self._writing[0][2].done()):
            game, attempt, job = self._writing.popleft()
            try:
                job.result()
                self.finished += 1
            except BadGameError as error:
                self._discard(game, attempt, str(error))
            except OSError as error:
                self.pace.stop(f"could not write {game.id}: {error}")

    def status(self, ended: str | None = None) -> str:
        done = self.done_before + self.finished
        total = self.config.games - self.given_up
        worked = max(time.monotonic() - self._started - self.pace.idle_seconds, 1e-3) / 3600
        under_way = (
            sum(len(live.seats[0].actions) for live in self.live if live.game) / USUAL_DECISIONS
        )
        speed = (self.finished + len(self._writing) + under_way) / worked
        state = f"ended ({ended})" if ended else f"idle ({self.pace.idle})" if self.pace.idle else (
            "playing")  # fmt: skip
        parts = [
            time.strftime("%Y-%m-%d %H:%M:%S"), state,
            f"{done}/{self.config.games} games ({done / max(self.config.games, 1):.1%})",
            f"{self.discarded} discarded", f"{speed:.0f} games/h",
            "GPU not read" if self.pace.degrees is None else f"GPU {self.pace.degrees:.0f} C",
        ]  # fmt: skip
        if speed > 0 and not ended:
            hours = max(total - done, 0) / speed
            end = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + hours * 3600))
            parts.append(f"{hours:.1f} h left, about {end}")
        return " | ".join(parts)

    def _tell(self, force: bool = False, ended: str | None = None) -> None:
        if force or time.monotonic() - self._told >= 60:
            self._told = time.monotonic()
            line = self.status(ended)
            _write_text(self.folder / "status.txt", line + "\n")
            self.say(line)


def _write_text(path: Path, text: str) -> None:
    part = path.with_suffix(".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def _keep(
    write: Callable, folder: Path, seats: Sequence[Seat], meta: dict[str, Any], layout: dict
) -> Path:
    """Checks and writes one finished game."""
    game = RecordedGame(tuple(seat.record() for seat in seats), {**meta, "layout": layout})
    for seat, about in zip(game.seats, meta["seats"], strict=True):
        about.update(count_plays(seat, game.layout))
    found = problems(game)
    if found:
        raise BadGameError("; ".join(found))
    return write(folder, game)


def count_plays(seat: SeatGame, layout: Layout) -> dict[str, Any]:
    """What a seat did, in numbers, for a report that need not open the observations."""
    la, actions = layout, seat.actions
    cards = (actions > 0) & (actions < la.first_ability)
    slot = (actions[cards] - 1) // la.tiles
    hand = seat.observations[cards][:, list(la.header["hand_card"])]
    names = [la.vocabulary[i] for i in hand[np.arange(len(slot)), slot]]
    elixir = seat.observations[:, la.one("elixir")] / la.scales["elixir_scale"]
    return {
        "decisions": len(actions),
        "waits": int((actions == 0).sum()),
        "could_act": int(seat.masks[:, 1:].any(-1).sum()),
        "plays": dict(Counter(names)),
        "abilities": int((actions >= la.first_ability).sum()),
        "mean_elixir": round(float(elixir.mean()), 2),
        "full_elixir": round(float((elixir >= FULL_ELIXIR * la.max_elixir).mean()), 3),
        "wasted_elixir": round(float(wasted_elixir(seat.observations, la).sum()), 1),
    }


def generate(
    config: Config, say: Callable[[str], None] = print, kind: type[Generator] = Generator
) -> tuple[int, str | None]:
    """Plays a config's games in crforge. How many were written, and why it stopped early."""
    os.nice(config.limits.nice)
    config.output.mkdir(parents=True, exist_ok=True)
    pace = Pace(config.output, config.limits)
    facts = card_facts(Tables(os.environ["CRFORGE_TABLES"], LEVEL))
    teachers = {entry.name: entry.make() for entry in config.teachers}
    fields = any(teacher.needs_fields for teacher in teachers.values())

    generator = kind(config, facts, teachers, lambda: open_battle(fields), pace, say)
    pace.catch_signals()  # after the JVM has started, which takes them for itself
    written = generator.run()
    return written, pace.reason
