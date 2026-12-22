"""Teachers: what a bot must offer to play recorded games, and the list of them in a config file.

No bot is part of this repository. A config entry names a folder outside it and a function there
that opens the bot as a :class:`Teacher`. An adapter around a TowerBench bot is a few lines: the
view a teacher is given has what TowerBench's ``BotView`` has, and :meth:`Teacher.begin` gets what
its ``Game`` tells a bot.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

HELD_OUT = "buttercup"
"""never a teacher, so that it can test what was learned from the others (issue #12)"""
HELD_OUT_WEIGHTS = "59d9221f90a27f2e9ba860c8e954569c8e239b1f844aafd80478416a292de770"
PUBLIC_READS = (
    "enemy.ability.champion.true",
    "enemy.ability.state.true",
    "enemy.ability.cooldown_ms.true",
    "enemy.ability.charges.true",
)
"""the fields crforge tags hidden that TowerBench lets a bot read, as a player sees them
(``ENEMY_ABILITY_PUBLIC_READS``, towerbench-eval docs/spec.md, "Adapters & Diagnostics")"""


@dataclass
class Assignment:
    """What a teacher is told as a game starts: its own side only, and nothing of the enemy's deck
    or the battle's seed."""

    deck: tuple[str, ...]
    slots: tuple[int, ...]
    rng: np.random.Generator = field(repr=False)
    tower: str = "King_PrincessTowers"
    enemy_tower: str = "King_PrincessTowers"
    level: int = 11


@dataclass
class Choice:
    """A teacher's probabilities for a batch of decisions, at its author's temperature."""

    act: np.ndarray
    """(rows,) chance of acting rather than waiting"""
    option: np.ndarray
    """(rows, 6) over the hand cards and abilities given acting; 0 for what is closed"""
    tile: Callable[[int, int], np.ndarray]
    """``tile(row, card)``: over the 576 tiles, 0 where closed. Asked for the drawn card only."""


class Teacher:
    """A bot that plays any number of battles at once. Battles are named by their place in the
    view's arrays, so ``view.observations[battle, seat]`` is what the seat sees."""

    gives_probabilities = False
    """True: the teacher answers :meth:`probabilities`. False: it answers :meth:`actions`."""
    max_batch: int | None = None
    """the most rows it takes in one call"""
    needs_fields = False
    """whether it reads crforge's field export, through the registry it is given"""
    hidden_reads: tuple[str, ...] = ()
    """of :data:`PUBLIC_READS`, those it reads"""

    def bind(self, view: View, registry: PublicFields | None) -> None:
        self.view = view

    def begin(self, battle: int, seat: int, assignment: Assignment) -> None:
        pass

    def probabilities(self, battles: np.ndarray, seats: np.ndarray) -> Choice:
        raise NotImplementedError

    def actions(self, battles: np.ndarray, seats: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def played(self, battles: np.ndarray, seats: np.ndarray, actions: np.ndarray) -> None:
        """After :meth:`probabilities`: what was drawn from them, for a bot that remembers it."""

    def end(self, battle: int, seat: int) -> None:
        pass


class View:
    """What a teacher sees: the rows of its own seats, copied in before each decision, and the
    static facts of the tables. Every other row stays zero, and nothing here can be written."""

    _STATIC = (
        "schema", "vocabulary", "vocabulary_size", "data_version", "content_sha",
        "vocabulary_hash", "buff_names", "max_elixir", "mask_version", "id_version",
    )  # fmt: skip

    def __init__(self, battle, count: int, tables_dir: Path | None = None, fields: bool = False):
        for name in self._STATIC:
            setattr(self, name, getattr(battle, name, None))
        self.metadata, self.count, self.tables_dir = battle.metadata, count, tables_dir
        self.card_level = self.tower_level = battle.metadata["config"]["level"]
        self._facts = {
            name: getattr(battle, name)() if hasattr(battle, name) else {}
            for name in ("card_types", "spell_facts", "unit_facts")
        }
        self._observations = np.zeros((count, *battle.observations.shape[1:]), np.int32)
        self._masks = np.zeros((count, *battle.masks.shape[1:]), np.uint8)
        self._fields = np.zeros((count, *battle.fields.shape[1:]), np.int32) if fields else None
        self.observations, self.masks = _locked(self._observations), _locked(self._masks)
        self.fields = None if self._fields is None else _locked(self._fields)

    def fill(self, battle: int, seat: int, source) -> None:
        self._observations[battle, seat] = source.observations[0, seat]
        self._masks[battle, seat] = source.masks[0, seat]
        if self._fields is not None:
            self._fields[battle] = source.fields[0]

    def clear(self, battle: int, seat: int) -> None:
        self._observations[battle, seat] = 0
        self._masks[battle, seat] = 0

    def card_id(self, name: str) -> int:
        return self.vocabulary.index(name)

    def card_types(self) -> dict:
        return dict(self._facts["card_types"])

    def spell_facts(self, level: int | None = None) -> dict:
        return dict(self._facts["spell_facts"])

    def unit_facts(self, level: int | None = None) -> dict:
        return dict(self._facts["unit_facts"])


def _locked(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


class PublicFields:
    """crforge's field registry, refusing what is hidden from the seat."""

    def __init__(self, registry, allowed: Iterable[str] = ()):
        self._registry, self.allowed = registry, tuple(allowed)
        self.version = getattr(registry, "version", None)
        wrong = set(self.allowed) - set(PUBLIC_READS)
        if wrong:
            raise PermissionError(f"hidden fields no teacher may read: {sorted(wrong)}")

    def field(self, name: str):
        found = self._registry.field(name)
        if found.tag == "hidden" and name not in self.allowed:
            raise PermissionError(f"{name} is hidden from the seat")
        return found

    def view(self, block: np.ndarray, names: Iterable[str]):
        names = list(names)
        for name in names:
            self.field(name)
        return self._registry.view(block, names)


@dataclass(frozen=True)
class TeacherEntry:
    """One ``[[teachers]]`` table of the config."""

    name: str
    open: str
    """``module:function``, called with ``weights``, ``temperature`` and ``args``"""
    weights: Path
    temperature: float
    """the author's own setting"""
    probabilities: bool
    license: str
    path: Path | None = None
    """the folder ``module`` is in"""
    rating: float | None = None
    """overall, used for a deck without a rating of its own"""
    ratings: Mapping[str, float] = field(default_factory=dict)
    """by popular deck"""
    args: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def read(table: Mapping[str, Any], folder: Path) -> TeacherEntry:
        table = dict(table)
        for key in ("weights", "path"):
            if table.get(key):
                table[key] = (folder / Path(table[key]).expanduser()).resolve()
        try:
            return TeacherEntry(**table)
        except TypeError as error:
            raise ValueError(f"teacher {table.get('name')!r}: {error}") from None

    def rating_on(self, deck: str) -> float:
        rating = self.ratings.get(deck, self.rating)
        if rating is None:
            raise ValueError(f"teacher {self.name} has no rating on {deck} and none overall")
        return float(rating)

    def weights_sha256(self) -> str:
        digest = hashlib.sha256()
        with open(self.weights, "rb") as file:
            while block := file.read(1 << 20):
                digest.update(block)
        return digest.hexdigest()

    def make(self) -> Teacher:
        if self.path and str(self.path) not in sys.path:
            sys.path.insert(0, str(self.path))
        module, _, function = self.open.partition(":")
        teacher = getattr(importlib.import_module(module), function)(
            weights=str(self.weights), temperature=self.temperature, **self.args
        )
        if bool(teacher.gives_probabilities) != self.probabilities:
            raise ValueError(
                f"teacher {self.name}: the config says probabilities = {self.probabilities}, "
                f"its adapter {teacher.gives_probabilities}"
            )
        return teacher


def refuse_held_out(entries: Iterable[TeacherEntry]) -> None:
    """Raises ValueError if the held-out bot is listed, under its own name or by its files."""
    for entry in entries:
        named = (entry.name, entry.open, str(entry.path), str(entry.weights), repr(entry.args))
        if any(HELD_OUT in text.lower() for text in named):
            raise ValueError(f"teacher {entry.name}: {HELD_OUT} is held out and never a teacher")


def refuse_held_out_weights(name: str, sha256: str) -> None:
    if sha256 == HELD_OUT_WEIGHTS:
        raise ValueError(f"teacher {name}: these are the held-out {HELD_OUT} weights")
