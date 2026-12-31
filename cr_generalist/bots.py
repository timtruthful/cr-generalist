"""Bots as opponents while the network trains: they answer on the CPU, in processes of their own,
while the graphics card works out our moves.

They are the :class:`~cr_generalist.teachers.Teacher` adapters that also play the recorded games,
and are shown the same: their own seat alone. Any process can play any bot, and opens it when it is
first needed. A game stays in one process, which for a new game is the one with the least to do.

A bot that fails costs the games it was asked about, never the run.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .generate import draw
from .layout import Layout
from .schedule import ScheduledGame
from .teachers import (
    Assignment,
    PublicFields,
    TeacherEntry,
    View,
    refuse_held_out,
    refuse_held_out_weights,
)

FACTS = ("card_types", "spell_facts", "unit_facts")
FIRST_ANSWER_SECONDS = 300.0
ANSWER_SECONDS = 60.0
"""how long a process may take for one round of answers, before it is taken for hung"""


def check_bots(entries: Sequence[TeacherEntry]) -> dict[str, str]:
    """The hash of each bot's weights. Raises ValueError if the held-out bot is among them."""
    refuse_held_out(entries)
    hashes = {entry.name: entry.weights_sha256() for entry in entries}
    if len(hashes) != len(entries):
        raise ValueError("two bots have the same name")
    for name, sha in hashes.items():
        refuse_held_out_weights(name, sha)
    return hashes


def facts_of(battle) -> dict[str, Any]:
    """What a :class:`View` is made from, without the battle: it can go to another process."""
    facts = {name: getattr(battle, name, None) for name in View._STATIC}
    facts["metadata"] = battle.metadata
    for name in ("observations", "masks", "fields"):
        array = getattr(battle, name)
        facts[name] = None if array is None else array.shape[1:]
    for name in FACTS:
        facts[name] = getattr(battle, name)() if hasattr(battle, name) else {}
    return facts


def _stand_in(facts: Mapping[str, Any]) -> SimpleNamespace:
    """A battle nobody plays, with the facts of the real ones."""
    battle = SimpleNamespace(**facts)
    for name in ("observations", "masks", "fields"):
        shape = facts[name]
        setattr(battle, name, None if shape is None else np.empty((0, *shape)))
    for name in FACTS:
        setattr(battle, name, lambda value=facts[name]: value)
    return battle


class _Desk:
    """Inside a process: the bots opened so far and the games they play."""

    def __init__(self, entries: Sequence[TeacherEntry], facts: Mapping[str, Any], battles: int):
        self.entries = {entry.name: entry for entry in entries}
        self.battle, self.battles = _stand_in(facts), battles
        self.layout = Layout(facts["metadata"])
        self.teachers, self.views, self.games = {}, {}, {}

    def open(self, name: str):
        if name not in self.teachers:
            teacher, metadata = self.entries[name].make(), self.battle.metadata
            tables = os.environ.get("CRFORGE_TABLES")
            view = View(self.battle, self.battles, Path(tables) if tables else None,
                        teacher.needs_fields)  # fmt: skip
            registry = None
            if teacher.needs_fields:
                from crforge_env.fields import Registry

                registry = PublicFields(
                    Registry.from_metadata(metadata["fields"]), teacher.hidden_reads
                )
            teacher.bind(view, registry)
            self.teachers[name], self.views[name] = teacher, view
        return self.teachers[name]

    def fill(self, name: str, place: int, seat: int, row, mask, fields) -> None:
        whole = np.zeros(self.layout.seat_ints, np.int32)
        whole[: len(row)] = row
        open_ = np.unpackbits(mask, count=self.layout.actions)
        shown = SimpleNamespace(observations={(0, seat): whole}, masks={(0, seat): open_},
                                fields=[fields])  # fmt: skip
        self.views[name].fill(place, seat, shown)

    def begin(self, place, seat, name, deck, slots, seed, row, mask, fields) -> None:
        teacher = self.open(name)
        rngs = [np.random.default_rng([seed, seat, k]) for k in (2, 3)]
        self.games[place, seat] = name, rngs[0]
        self.fill(name, place, seat, row, mask, fields)
        teacher.begin(place, seat, Assignment(deck, slots, rngs[1]))

    def end(self, place, seat) -> None:
        name, _ = self.games.pop((place, seat), (None, None))
        if name is not None:
            self.teachers[name].end(place, seat)
            self.views[name].clear(place, seat)

    def answer(self, asked) -> tuple[list[tuple[int, int, int | None, str]], dict[str, tuple]]:
        """An action for each row asked about, or None and why not; and the seconds and rows of
        each bot."""
        answers, spent, by_bot = [], {}, defaultdict(list)
        for place, seat, *seen in asked:
            if (place, seat) not in self.games:
                answers.append((place, seat, None, "the game did not begin"))
                continue
            name = self.games[place, seat][0]
            self.fill(name, place, seat, *seen)
            by_bot[name].append((place, seat))
        for name, rows in by_bot.items():
            size, started = self.teachers[name].max_batch or len(rows), time.perf_counter()
            for first in range(0, len(rows), size):
                part = rows[first : first + size]
                try:
                    actions, why = self._ask(name, part), ""
                except Exception as error:  # noqa: BLE001 - whatever a bot raises costs its games
                    why = f"{name}: {type(error).__name__}: {error}"[:300]
                    actions = [None] * len(part)
                answers += [(*row, a, why) for row, a in zip(part, actions, strict=True)]
            spent[name] = time.perf_counter() - started, len(rows)
        return answers, spent

    def _ask(self, name: str, rows: Sequence[tuple[int, int]]) -> list[int]:
        teacher = self.teachers[name]
        places, seats = np.array(rows, np.int32).T
        if not self.entries[name].probabilities:
            actions = np.asarray(teacher.actions(places, seats))
            if actions.shape != (len(rows),):
                raise ValueError(f"{len(rows)} actions were asked for, not {actions.shape}")
            return actions.tolist()
        choice = teacher.probabilities(places, seats)
        actions = np.array([
            draw(self.layout, self.games[row][1], float(choice.act[i]), choice.option[i],
                 lambda card, i=i: choice.tile(i, card))[0]
            for i, row in enumerate(rows)
        ])  # fmt: skip
        teacher.played(places, seats, actions)
        return actions.tolist()


def _work(pipe, entries, facts, battles, nice) -> None:
    for number in (signal.SIGINT, signal.SIGHUP):  # the trainer says when to end
        signal.signal(number, signal.SIG_IGN)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.nice(nice)
    desk = _Desk(entries, facts, battles)
    while True:
        try:
            what, *given = pipe.recv()
        except (EOFError, OSError):  # the trainer is gone
            return
        if what == "close":
            return
        try:
            if what == "describe":
                pipe.send({name: bool(desk.open(name).needs_fields) for name in given[0]})
            elif what == "answer":
                begins, ends, asked = given
                for place, seat in ends:
                    desk.end(place, seat)
                failed = {}
                for game in begins:
                    try:
                        desk.begin(*game)
                    except Exception as error:  # noqa: BLE001
                        failed[game[0], game[1]] = f"{game[2]}: {type(error).__name__}: {error}"
                        desk.games.pop((game[0], game[1]), None)
                answers, spent = desk.answer(asked)
                answers = [(p, s, a, failed.get((p, s), why)[:300]) for p, s, a, why in answers]
                pipe.send((answers, spent))
        except Exception as error:  # noqa: BLE001 - said to the trainer, which decides
            pipe.send(error)


class BotError(RuntimeError):
    """A process of the bots is gone or does not answer."""


class Bots:
    """The trainer's side. Each decision: :meth:`ask`, then the network's own work, then
    :meth:`answers`."""

    def __init__(
        self, entries: Sequence[TeacherEntry], battle, battles: int, processes: int = 3,
        threads: int = 1, nice: int = 0,
    ):  # fmt: skip
        self.hashes = check_bots(entries)
        self.names = tuple(entry.name for entry in entries)
        self.layout, self.battle = Layout(battle.metadata), battle
        context = multiprocessing.get_context("spawn")
        before = {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        self.pipes, self.processes = [], []
        try:
            os.environ.update(dict.fromkeys(before, str(threads)))  # read as a process starts
            for i in range(processes):
                ours, theirs = context.Pipe()
                process = context.Process(
                    target=_work, args=(theirs, entries, facts_of(battle), battles, nice),
                    name=f"bots-{i}", daemon=True,
                )  # fmt: skip
                process.start()
                theirs.close()
                self.pipes.append(ours)
                self.processes.append(process)
        finally:
            for name, value in before.items():
                os.environ.pop(name) if value is None else os.environ.update({name: value})
        self.home: dict[tuple[int, int], tuple[int, str]] = {}
        """the process and the bot of each seat they play"""
        self._begins = [[] for _ in self.pipes]
        self._ends = [[] for _ in self.pipes]
        self._waiting: list[int] = []
        self._answered = False
        self.cost = dict.fromkeys(self.names, 0.004)
        """seconds a decision, lately"""
        self.needs_fields: set[str] = set()

    def describe(self) -> None:
        """Opens every bot once, so that one that does not work is known before the run starts,
        and learns which read crforge's field export."""
        for i, pipe in enumerate(self.pipes):
            pipe.send(("describe", self.names[i :: len(self.pipes)]))
        for i in range(len(self.pipes)):
            told = self._receive(i, FIRST_ANSWER_SECONDS)
            self.needs_fields |= {name for name, needs in told.items() if needs}

    def _receive(self, i: int, seconds: float):
        try:
            if not self.pipes[i].poll(seconds):
                raise BotError(f"the bots' process {i} gave no answer in {seconds:.0f} s")
            answer = self.pipes[i].recv()
        except (EOFError, OSError) as error:
            raise BotError(f"the bots' process {i} ended") from error
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _seen(self, battle, seat: int, name: str) -> tuple:
        row = battle.observations[0, seat]
        used = np.flatnonzero(row)
        fields = battle.fields[0].copy() if name in self.needs_fields else None
        return (row[: used[-1] + 1 if len(used) else 0].copy(),
                np.packbits(battle.masks[0, seat] != 0), fields)  # fmt: skip

    def begin(self, place: int, seat: int, name: str, game: ScheduledGame, battle) -> None:
        load = [0.0] * len(self.pipes)
        for i, playing in self.home.values():
            load[i] += self.cost[playing]
        i = int(np.argmin(load))
        self.home[place, seat] = i, name
        deck = game.decks[seat]
        self._begins[i].append((place, seat, name, deck.cards, deck.slots, game.seed,
                                *self._seen(battle, seat, name)))  # fmt: skip

    def end(self, place: int, seat: int) -> None:
        i, _ = self.home.pop((place, seat))
        self._begins[i] = [g for g in self._begins[i] if g[:2] != (place, seat)]
        self._ends[i].append((place, seat))

    def ask(self, battles) -> None:
        """Sends what every bot now sees: ``battles[place]`` is a game's battle."""
        rows = [[] for _ in self.pipes]
        for (place, seat), (i, name) in self.home.items():
            rows[i].append((place, seat, *self._seen(battles[place], seat, name)))
        self._waiting = [i for i, own in enumerate(rows) if own or self._ends[i]]
        for i in self._waiting:
            try:
                self.pipes[i].send(("answer", self._begins[i], self._ends[i], rows[i]))
            except OSError as error:
                raise BotError(f"the bots' process {i} ended") from error
            self._begins[i], self._ends[i] = [], []

    def answers(self) -> dict[tuple[int, int], tuple[int | None, str]]:
        """By battle and seat: the action, or None and why there is none."""
        out = {}
        for i in self._waiting:
            answers, spent = self._receive(
                i, ANSWER_SECONDS if self._answered else FIRST_ANSWER_SECONDS
            )
            for name, (seconds, rows) in spent.items():
                self.cost[name] += 0.05 * (seconds / rows - self.cost[name])
            out |= {(place, seat): (action, why) for place, seat, action, why in answers}
        # A bot opened for the first time in a process may take long: only later is it a hang.
        self._answered = self._answered or bool(out)
        self._waiting = []
        return out

    def close(self) -> None:
        for pipe in self.pipes:
            try:
                pipe.send(("close",))
            except OSError:
                pass
        for process in self.processes:
            process.join(5)
            if process.is_alive():
                process.terminate()
        self.processes = []
