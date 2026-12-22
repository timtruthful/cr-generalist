"""The card table: one row of stats for every card and unit, keyed by name (docs/adr/0008, 0014).

A name can stand for several things: ``GoblinHut`` is a card, and also the row of a building that
card no longer places. So a row's key is a name and a role: ``card`` as the hand and the plays
name it, ``unit``, ``projectile`` or ``area`` as an entity row's kind says. What is learned about
a name is shared between its roles.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .stats import STAT_NAMES, STATS, Resolved, Resolver
from .tables import CARD_TABLES, FORM_TABLES, UNIT_TABLES, Tables

ROLES = ("card", "unit", "projectile", "area")
FORMS = ("plain", "evolved", "hero")
_FORMAT = 1


def normalise(values: np.ndarray) -> np.ndarray:
    """Raw stats (NaN where not valid) to roughly 0..1, with 0 where not valid."""
    out = np.zeros(values.shape, np.float32)
    for i, rule in enumerate(STATS.values()):
        column = np.nan_to_num(values[..., i], nan=0.0)
        if rule[0] == "log":
            column = np.log1p(np.maximum(column, 0)) / np.log1p(rule[1])
        elif rule[0] == "lin":
            column = column / rule[1]
        out[..., i] = np.clip(column, -4, 4)
    return out


@dataclass
class CardTable:
    """Row 0 stands for "nothing" and has no stats."""

    names: list[str]
    """each row's name"""
    roles: np.ndarray
    """each row's index in :data:`ROLES`"""
    values: np.ndarray
    """raw stats, NaN where a value does not apply or is not known"""
    bases: list[str]
    """the name whose learned vector a row uses: the plain card's or unit's for a form"""
    corrections: list[str]
    """the form card whose correction a row adds, empty for none"""
    forms: np.ndarray
    """each row's index in :data:`FORMS`"""
    evolution_need: np.ndarray
    """for an evolved form's card row, the plays between two evolved ones, else 0"""
    corner: np.ndarray
    """for a card row, whether its building lands on a tile's corner and not its centre"""
    level: int
    data_version: str
    content_sha: str
    unresolved: list[str] = field(default_factory=list)
    deck_cards: list[str] = field(default_factory=list)
    """every card a deck may hold, by name"""
    in_play: list[str] = field(default_factory=list)
    """those of them the game shows to players"""
    forms_in_play: list[str] = field(default_factory=list)
    """the evolved and hero cards the game offers, by name"""

    def __post_init__(self):
        self.row_of = {
            (ROLES[role], name): i
            for i, (role, name) in enumerate(zip(self.roles, self.names, strict=True))
            if i
        }

    def __len__(self) -> int:
        return len(self.names)

    @property
    def valid(self) -> np.ndarray:
        return ~np.isnan(self.values)

    def features(self) -> np.ndarray:
        """What the network reads of each row: the normalised stats, then their validity flags."""
        return np.concatenate([normalise(self.values), self.valid.astype(np.float32)], axis=-1)

    def stat(self, role: str, name: str, stat: str) -> float | None:
        value = self.values[self.row_of[role, name], STAT_NAMES.index(stat)]
        return None if np.isnan(value) else float(value)

    def form_row(self, name: str, form: int) -> int:
        """The card row of a plain card played in a form; the plain row when it has none."""
        return self._form_rows().get((name, form), self.row_of.get(("card", name), 0))

    def _form_rows(self) -> dict[tuple[str, int], int]:
        if not hasattr(self, "_forms_cache"):
            self._forms_cache = {
                (self.bases[i], int(self.forms[i])): i
                for i in range(1, len(self))
                if self.forms[i] and ROLES[self.roles[i]] == "card"
            }
        return self._forms_cache

    # -- files ---------------------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        info = {
            "format": _FORMAT,
            "stats": list(STAT_NAMES),
            "names": self.names,
            "bases": self.bases,
            "corrections": self.corrections,
            "level": self.level,
            "data_version": self.data_version,
            "content_sha": self.content_sha,
            "unresolved": self.unresolved,
            "deck_cards": self.deck_cards,
            "in_play": self.in_play,
            "forms_in_play": self.forms_in_play,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            np.savez_compressed(
                file,
                info=np.array(json.dumps(info)),
                roles=self.roles,
                values=self.values,
                forms=self.forms,
                evolution_need=self.evolution_need,
                corner=self.corner,
            )

    @staticmethod
    def load(path: str | Path) -> CardTable:
        with np.load(path, allow_pickle=False) as file:
            info = json.loads(str(file["info"]))
            arrays = {k: file[k] for k in ("roles", "values", "forms", "evolution_need", "corner")}
        if info.pop("format") != _FORMAT or tuple(info.pop("stats")) != STAT_NAMES:
            raise ValueError(f"{path} was built by another version of this package: rebuild it")
        return CardTable(**info, **arrays)

    # -- reports -------------------------------------------------------------------------------

    def coverage(self) -> str:
        """How many rows of each kind have each stat."""
        deck = set(self.deck_cards)
        card = self.roles == ROLES.index("card")
        groups = {
            "cards": card & np.array([n in deck for n in self.names]),
            "forms": card & (self.forms > 0),
            "units": self.roles == ROLES.index("unit"),
            "projectiles": self.roles == ROLES.index("projectile"),
            "areas": self.roles == ROLES.index("area"),
        }
        for mask in groups.values():
            mask[0] = False
        lines = [
            f"{'stat':<24}"
            + "".join(f"{k + ' ' + str(int(m.sum())):>17}" for k, m in groups.items())
        ]
        for i, name in enumerate(STAT_NAMES):
            lines.append(
                f"{name:<24}"
                + "".join(f"{int(self.valid[mask, i].sum()):>17}" for mask in groups.values())
            )
        return "\n".join(lines)


def build(folder: str | Path, level: int = 11) -> CardTable:
    """Builds the table from a crforge game-tables folder."""
    tables = Tables(folder, level)
    resolver = Resolver(tables)
    form_cards, form_units = resolver.forms()

    names, roles, values, bases, corrections = [""], [0], [[np.nan] * len(STAT_NAMES)], [""], [""]
    forms, needs, corners = [0], [0], [False]
    unresolved: list[str] = []
    listed = {name for card in tables.cards() for name in card.list("EvolvedSpells")}

    in_play = [c.name for c in tables.cards() if not (c.flag("NotVisible") or c.flag("NotInUse"))]

    def add(
        role: str, name: str, result: Resolved, base: str, form_card: str, need=0, corner=False
    ):
        names.append(name)
        roles.append(ROLES.index(role))
        values.append([np.nan if v is None else float(v) for v in result.values.values()])
        bases.append(base)
        corrections.append(form_card)
        forms.append(FORMS.index(form_cards[form_card][1]) if form_card else 0)
        needs.append(need)
        corners.append(corner)

    for table in (*CARD_TABLES, *FORM_TABLES):
        for name, row in tables.rows[table].items():
            result = resolver.card(row)
            base, form = form_cards.get(name, (name, None))
            need, corner = row.int("DarkElixirCost"), resolver.lands_on_corner(row)
            add("card", name, result, base, name if form else "", need, corner)
            if name in in_play or name in listed:
                unresolved += [f"card {name}: no {what} found" for what in result.missing]
    for table in UNIT_TABLES:
        for name in tables.rows[table]:
            if table == "buildings" and name in tables.rows["characters"]:
                continue
            base, form_card = form_units.get((table, name), (name, ""))
            add("unit", name, resolver.unit(name), base, form_card)
    for table, role in (("projectiles", "projectile"), ("area_effect_objects", "area")):
        for name in tables.rows[table]:
            base, form_card = form_units.get((table, name), (name, ""))
            add(role, name, resolver.effect(table, name), base, form_card)
    deck_cards = [row.name for row in tables.cards()]
    return CardTable(
        names=names,
        roles=np.array(roles, np.int64),
        values=np.array(values, np.float64),
        bases=bases,
        corrections=corrections,
        forms=np.array(forms, np.int64),
        evolution_need=np.array(needs, np.int64),
        corner=np.array(corners, bool),
        level=level,
        data_version=tables.version,
        content_sha=tables.content_sha,
        unresolved=unresolved,
        deck_cards=deck_cards,
        in_play=in_play,
        forms_in_play=sorted(listed & set(form_cards)),
    )


def describe(table: CardTable, role: str, names: Sequence[str]) -> str:
    """The known stats of some rows, for reading."""
    lines = []
    for name in names:
        row = table.values[table.row_of[role, name]]
        known = {s: f"{v:g}" for s, v in zip(STAT_NAMES, row, strict=True) if v == v and v != 0}
        lines.append(f"{role} {name}: " + ", ".join(f"{k}={v}" for k, v in known.items()))
    return "\n".join(lines)


def summary(table: CardTable) -> str:
    counts = Counter(ROLES[role] for role in table.roles[1:])
    parts = ", ".join(f"{count} {role} rows" for role, count in counts.items())
    return f"data {table.data_version}, level {table.level}: {parts}"
