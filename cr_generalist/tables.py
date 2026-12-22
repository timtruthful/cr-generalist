"""Reading a crforge game-tables folder, and the game's level scaling.

The scaling rules follow crforge v16.635.13 (commit 1f4243c4aec474199ba83edc329b651686c350c6):
``core/.../pathfinding/combat/LevelScaling.java``, ``RarityTable.java`` and ``ScalingGlobals.java``
for the levels, ``core/.../battle/unit/BuffComponent.java`` for damage over time,
``core/.../pathfinding/target/DirectHit.java`` for the crown towers' share, and
``core/.../battle/data/UnitRecords.java`` for the mass and speed a row is loaded at. The numbers
themselves (multipliers, percentages, base stats) are read from the tables, never written here.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CARD_TABLES = {
    "spells_characters": "troop",
    "spells_buildings": "building",
    "spells_other": "spell",
}
FORM_TABLES = {"spells_evolved": "evolved", "spells_hero_form": "hero"}
UNIT_TABLES = ("characters", "buildings")
VOCABULARY_TABLES = (*CARD_TABLES, *FORM_TABLES, *UNIT_TABLES, "projectiles", "area_effect_objects")
_OTHER_TABLES = (
    "character_buffs",
    "character_abilities",
    "damage_types",
    "game_object_filters",
    "rarities",
    "globals",
)
_LARGE_MULTIPLIER = 100_000


def _trunc_div(a: int, b: int) -> int:
    """Integer division that truncates towards zero, as Java's does."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


class Row:
    """One table row: its columns under the game's names, empty cells read as absent."""

    def __init__(self, table: str, name: str, columns: dict[str, Any]):
        self.table, self.name, self.columns = table, name, columns

    def get(self, column: str, default: Any = None) -> Any:
        value = self.columns.get(column)
        return default if value is None or value == "" or value == [] else value

    def int(self, column: str, default: int = 0) -> int:
        value = self.get(column, default)
        return int(value) if isinstance(value, (int, float)) else default

    def flag(self, column: str) -> bool:
        return self.get(column, False) is True

    def list(self, column: str) -> list:
        value = self.get(column, [])
        return value if isinstance(value, list) else [value]


class Tables:
    """The tables of one data version, with stats scaled to one level."""

    def __init__(self, folder: str | Path, level: int = 11):
        self.folder = Path(folder).expanduser()
        if not (self.folder / "characters.json").is_file():
            raise FileNotFoundError(f"no crforge game tables at {self.folder}")
        self.level = level
        self.rows: dict[str, dict[str, Row]] = {}
        for table in (*VOCABULARY_TABLES, *_OTHER_TABLES):
            document = json.loads((self.folder / f"{table}.json").read_text(encoding="utf-8"))
            self.version = document["version"]
            self.rows[table] = {
                name: Row(table, name, row["columns"]) for name, row in document["rows"].items()
            }
        document = json.loads((self.folder / "actions.json").read_text(encoding="utf-8"))
        self.content_sha = document["content_sha"]
        self.actions: dict[str, dict] = {
            name: action.get("fields") or {} for name, action in document["actions"].items()
        }

    # -- finding rows --------------------------------------------------------------------------

    def find(self, table: str, name: str | None) -> Row | None:
        return self.rows[table].get(name) if name else None

    def unit(self, name: str | None) -> Row | None:
        """A character's or a building's row, in the order crforge looks it up."""
        return self.find("characters", name) or self.find("buildings", name)

    def vocabulary(self) -> list[str]:
        """Every name an observation can show, sorted as crforge sorts it."""
        return sorted({name for table in VOCABULARY_TABLES for name in self.rows[table]})

    def cards(self) -> Iterator[Row]:
        for table in CARD_TABLES:
            yield from self.rows[table].values()

    # -- level scaling -------------------------------------------------------------------------

    def _global(self, name: str) -> int:
        return self.rows["globals"][name].int("NumberValue")

    def _rarity(self, row: Row) -> Row:
        return self.rows["rarities"][row.get("Rarity", "Common")]

    def steps(self, row: Row) -> int:
        """Levels above the first level of the row's own rarity."""
        return max(self.level - 1 - self._rarity(row).int("RelativeLevel"), 0)

    def card_scale(self, base: int, row: Row) -> int:
        """A card stat at the level: the base times its rarity's multiplier, in hundredths.

        The tables may carry only the first multipliers. Past them a tenth is added per level,
        truncated, which is crforge's own rule and gives its published numbers up to level 16.
        """
        steps = self.steps(row)
        if steps == 0 or not base:
            return base
        multipliers = self._rarity(row).list("PowerLevelMultiplier")
        if steps <= len(multipliers):
            multiplier = multipliers[steps - 1]
        else:
            multiplier = 100
            for _ in range(steps):
                multiplier += multiplier // 10
        return _trunc_div(base * multiplier, 100)

    def tower_scale(self, base: int, row: Row, kind: str, king: bool) -> int:
        """A crown tower's stat at the level: percentages compounded level by level.

        ``kind`` is ``DAMAGE`` or ``HITPOINT``.
        """
        who = "KING" if king else "TOWER"
        name = f"{kind}_INCREASE_PERCENT_PER_{who}_LEVEL"
        below, at_cap, after = (
            self._global(name),
            self._global(f"{name}_AT_TOURNAMENTCAP"),
            self._global(f"{name}_AFTER_TOURNAMENTCAP"),
        )
        cap = self._global("TOWER_SCALING_START_EXP_LEVEL") - self._rarity(row).int("RelativeLevel")
        multiplier = 100
        for step in range(self.steps(row)):
            percent = 100 + (at_cap if step == cap - 1 else below if step < cap else after)
            if multiplier < _LARGE_MULTIPLIER:
                multiplier = percent * multiplier // 100
            else:
                multiplier = percent * (multiplier // 100)
        return _trunc_div(base * multiplier, 100)

    def hitpoints(self, row: Row) -> int:
        base = row.int("Hitpoints")
        if row.flag("IsSummoner") or row.flag("IsSummonerTower"):
            return self.tower_scale(base, row, "HITPOINT", row.flag("IsSummoner"))
        return self.card_scale(base, row)

    def damage(self, base: int, row: Row) -> int:
        """Damage written on a row, at the level, by the row's own scaling rule."""
        mode = row.get("DamageScalingMode")
        king = row.flag("IsSummoner") or mode == "KingTower"
        if king or row.flag("IsSummonerTower") or mode == "PrincessTower":
            return self.tower_scale(base, row, "DAMAGE", king)
        return self.card_scale(base, row)

    @staticmethod
    def tower_share(damage: int, percent: int) -> int:
        """What a crown tower takes: the damage changed by a percentage, rounded up."""
        return (damage * (max(percent, -100) + 100) + 99) // 100

    def buff_damage(self, buff: Row) -> tuple[int, int, int]:
        """A buff's damage over time: per hit, per hit on a crown tower, and ms between hits."""
        frequency = buff.int("HitFrequency")
        second = self.card_scale(buff.int("DamagePerSecond"), buff)
        if 1 <= frequency <= 1000:
            step = 1000 // frequency
            second = second // step * step
        if buff.int("CrownTowerDamagePerHit") >= 1:
            tower = self.card_scale(buff.int("CrownTowerDamagePerHit"), buff)
        else:
            tower = self.tower_share(second, buff.int("CrownTowerDamagePercent"))
            tower = tower * max(frequency, 0) // 1000
        return second * frequency // 1000, tower, frequency


def loaded_mass(row: Row) -> int:
    mass, radius = row.int("Mass"), row.int("CollisionRadius")
    if mass == 0:
        mass = (radius * radius // 250) * radius // 62500
    return max(min(mass, 20), 1)


def loaded_speed(row: Row) -> int:
    """The speed crforge loads: raised for a unit that walks and waits in turns."""
    speed, walk = row.int("Speed"), row.int("StopMovementAfterMS")
    if walk < 1:
        return speed
    return (row.int("WaitMS") + walk) * 1000 // walk * speed // 1000
