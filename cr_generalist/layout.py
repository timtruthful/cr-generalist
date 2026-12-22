"""The observation's layout, read from the metadata crforge exports (schema version 4).

Nothing about places or sizes is written here: :class:`Layout` takes the document
``VectorBattle.write_metadata`` makes (or ``VectorBattle.metadata``), so no JVM is needed to read
saved observations.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 4


class Layout:
    def __init__(self, metadata: Mapping[str, Any] | str | Path):
        if not isinstance(metadata, Mapping):
            metadata = json.loads(Path(metadata).read_text(encoding="utf-8"))
        s = metadata["schema"]
        if int(s["version"]) != SCHEMA_VERSION:
            raise ValueError(
                f"observation schema {s['version']}, this package reads {SCHEMA_VERSION}"
            )
        self.seat_ints = int(s["seat_ints"])
        self.header_ints = int(s["header_ints"])
        self.entity_ints = int(s["entity_ints"])
        self.max_entities = int(s["max_entities"])
        self.actions = int(s["actions"])
        self.cols, self.rows = int(s["cols"]), int(s["rows"])
        self.tiles = self.cols * self.rows
        self.hand_slots = int(s["hand_slots"])
        self.ability_slots = int(s["ability_slots"])
        self.options = self.hand_slots + self.ability_slots
        self.first_ability = int(s["first_ability"])
        self.buff_slots = int(s["buff_slots"])
        self.scales = {k: int(v) for k, v in s["scales"].items()}
        self.tile_units = self.scales["tile_units"]
        self.width, self.height = self.scales["width_units"], self.scales["height_units"]
        self.play_delay_ticks = int(s["play_delay_ticks"])
        self.states = tuple(s["state_names"])
        self.flags = {name: 1 << bit for bit, name in enumerate(s["flag_names"])}
        self.play_kinds = tuple(s["play_kind_names"])
        self.play_flags = {name: 1 << bit for bit, name in enumerate(s["play_flag_names"])}
        header: dict[str, list[int]] = {}
        for i, name in enumerate(s["header_fields"]):
            if name != "reserved":
                header.setdefault(name, []).append(i)
        self.header = {name: tuple(places) for name, places in header.items()}
        self.entity = {n: i for i, n in enumerate(s["entity_fields"]) if n != "reserved"}
        if self.seat_ints != self.header_ints + self.max_entities * self.entity_ints:
            raise ValueError("the metadata's seat size is not its header and entity rows")
        if self.first_ability != 1 + self.hand_slots * self.tiles:
            raise ValueError("the metadata's first ability is not after the wait and every play")

        fields = metadata.get("fields") or {}
        enums = fields.get("enums") or {}
        self.kinds = {v: int(k) for k, v in enums.get("entity_kind", {}).items()} or {
            "character": 1,
            "tower": 2,
            "projectile": 3,
            "area": 4,
        }
        self.ability_states = max((int(k) for k in enums.get("ability_state", {})), default=14) + 1
        self.section_types = len(enums.get("section_type", {})) or 3
        rules = {name: int(k) for k, name in enums.get("bar_rule", {}).items()}
        rows = fields.get("rows") or {}
        self.hit_speed_ms = list((rows.get("hit_speed_ms") or {}).get("values") or [])
        """per vocabulary id: the time between two hits, 0 or -1 for what has none"""
        facts = (rows.get("bar_rule") or {}).get("values") or []
        self.unhurt_without_bar = [value == rules.get("damaged") for value in facts]
        """per vocabulary id: an enemy unit shown without a health bar is known to be undamaged"""

        vocabulary = metadata.get("vocabulary") or {}
        self.vocabulary: list[str] = list(vocabulary.get("names", []))
        self.buff_names: list[str] = list(vocabulary.get("buff_names", []))
        self.data_version: str | None = vocabulary.get("data_version")
        self.max_elixir = int(vocabulary.get("max_elixir", 10))
        self.decision_ticks = int((metadata.get("config") or {}).get("decision_ticks", 5))

    def one(self, name: str) -> int:
        """The place of a header field that has one value."""
        (place,) = self.header[name]
        return place

    # -- actions -------------------------------------------------------------------------------

    def play(self, slot: int, col: int, row: int) -> int:
        return 1 + slot * self.tiles + row * self.cols + col

    def ability(self, slot: int) -> int:
        return self.first_ability + slot
