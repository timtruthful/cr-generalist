"""From crforge's integer observations to the tensors the network reads.

The encoder has no learned part. It turns amounts into numbers of about size one, codes into
one-hot values, and names into rows of the card table. Whatever crforge writes as -1 for "not
known" or "none" becomes a zero amount next to a flag that says so; it is never read as an amount.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor, nn

from .cardtable import FORMS, CardTable
from .layout import Layout

_HP = 5000.0
_SECOND = 1000.0
_TICKS = 20.0
_MOST = 5.0


@dataclass
class Slots:
    """A list of cards: the table row of each and what is known of it here."""

    rows: Tensor
    """(..., slots), rows of the card table; :attr:`Encoder.unknown` for a name not known"""
    numbers: Tensor
    """(..., slots, numbers)"""
    used: Tensor
    """(..., slots), whether the slot holds anything"""


@dataclass
class Units:
    rows: Tensor
    numbers: Tensor
    used: Tensor
    buffs: Tensor
    """(..., units, buff slots), 1 + the buff's id, 0 for none"""
    place: Tensor
    """(..., units, 2), x and y in tiles"""
    tile: Tensor
    """(..., units), the tile each stands on"""
    target: Tensor
    """(..., units), the place in this list of each unit's target, -1 for none shown"""


@dataclass
class Encoded:
    situation: Tensor
    hand: Slots
    queue: Slots
    deck: Slots
    enemy_cards: Slots
    enemy_plays: Slots
    pending: Slots
    abilities: Slots
    units: Units

    def index(self, where) -> Encoded:
        """The same for a part of the batch."""

        def cut(value):
            if isinstance(value, Tensor):
                return value[where]
            return type(value)(*(cut(getattr(value, f.name)) for f in fields(value)))

        return cut(self)


def _one_hot(codes: Tensor, count: int) -> Tensor:
    """One-hot, all zero for a code outside the range."""
    return (codes[..., None] == torch.arange(count, device=codes.device)).float()


class Encoder(nn.Module):
    def __init__(self, layout: Layout, table: CardTable):
        super().__init__()
        self.layout, self.table = layout, table
        self.unknown = len(table)
        """the row of a name the table does not have, or that the screen does not show"""
        la = layout
        size = len(la.vocabulary)

        def look_up(*roles: str) -> list[int]:
            rows = []
            for name in la.vocabulary:
                found = (table.row_of.get((role, name)) for role in roles)
                rows.append(next((row for row in found if row is not None), self.unknown))
            return rows

        cards = torch.full((len(FORMS), size + 1), self.unknown)
        for i, row in enumerate(look_up("card", "unit", "projectile", "area")):
            cards[:, i] = row
            if row != self.unknown:
                for form in range(1, len(FORMS)):
                    cards[form, i] = table.form_row(la.vocabulary[i], form)
        # By entity kind; the last place of each list, reached by index -1, is a name not shown.
        entities = torch.full((max(la.kinds.values()) + 1, size + 1), self.unknown)
        orders = {
            "character": ("unit", "projectile", "area", "card"),
            "tower": ("unit", "projectile", "area", "card"),
            "projectile": ("projectile", "area", "unit", "card"),
            "area": ("area", "projectile", "unit", "card"),
        }
        for kind, roles in orders.items():
            entities[la.kinds[kind], :size] = torch.tensor(look_up(*roles))
        need = torch.zeros(self.unknown + 1)
        need[: self.unknown] = torch.from_numpy(table.evolution_need).float()
        unhurt = torch.zeros(size + 1, dtype=torch.bool)
        unhurt[: len(la.unhurt_without_bar)] = torch.tensor(la.unhurt_without_bar, dtype=torch.bool)
        pace = torch.zeros(size + 1)
        pace[: len(la.hit_speed_ms)] = torch.tensor(la.hit_speed_ms).clamp(min=0).float()
        for name, value in (
            ("_pace", pace),
            ("_cards", cards),
            ("_entities", entities),
            ("_need", need),
            ("_unhurt", unhurt),
            ("_flag_bits", torch.tensor(list(la.flags.values()))),
            ("_play_bits", torch.tensor(list(la.play_flags.values()))),
        ):
            self.register_buffer(name, value, persistent=False)

        # The widths, from an empty observation.
        with torch.no_grad():
            nothing = torch.zeros(1, la.seat_ints, dtype=torch.int32)
            empty = self(nothing)
            self.hidden_width = self.hidden(nothing)[0].numbers.shape[-1]
        self.widths = {
            f.name: (v if isinstance(v := getattr(empty, f.name), Tensor) else v.numbers).shape[-1]
            for f in fields(empty)
        }

    # -- helpers -------------------------------------------------------------------------------

    def _head(self, obs: Tensor, name: str) -> Tensor:
        """A header field, ``(..., values)`` or ``(...)`` for a field of one value."""
        places = self.layout.header[name]
        if len(places) == 1:
            return obs[..., places[0]]
        first, last = places[0], places[-1]
        step = (last - first) // (len(places) - 1)
        return obs[..., first : last + 1 : step]

    def _card_rows(self, ids: Tensor, forms: Tensor | None = None) -> Tensor:
        forms = torch.zeros_like(ids) if forms is None else forms.clamp(0, len(FORMS) - 1)
        return self._cards[forms.long(), ids.long()]

    @staticmethod
    def _bits(values: Tensor, bits: Tensor) -> Tensor:
        return ((values[..., None] & bits) != 0).float()

    def _point(self, x: Tensor, y: Tensor, shown: Tensor) -> list[Tensor]:
        """A point as two numbers in -1..1, zero when it is not shown."""
        la = self.layout
        return [
            (2 * x.float() / la.width - 1) * shown,
            (2 * y.float() / la.height - 1) * shown,
        ]

    # -- the parts -----------------------------------------------------------------------------

    def forward(self, obs: Tensor) -> Encoded:
        """Encodes observations ``(..., seat_ints)`` of integers."""
        head = {name: self._head(obs, name) for name in self.layout.header}
        return Encoded(
            situation=self._situation(head),
            hand=self._hand(head),
            queue=self._queue(head),
            deck=self._deck(head),
            enemy_cards=self._enemy_cards(head),
            enemy_plays=self._enemy_plays(head),
            pending=self._pending(head),
            abilities=self._abilities(head),
            units=self._units(obs),
        )

    def _situation(self, h: dict[str, Tensor]) -> Tensor:
        la = self.layout
        elixir = la.scales["elixir_scale"] * la.max_elixir
        parts = [
            h["elixir"] / elixir,
            h["elixir_reserved"] / elixir,
            (h["elixir"] - h["elixir_reserved"]) / elixir,
            h["enemy_elixir"] / elixir,
            h["crowns"] / 3,
            h["crowns_enemy"] / 3,
            h["time_ms"] / 300_000,
            h["section_left_ms"] / 120_000,
            h["section"] / 4,
            h["full_bar_ms"] / 28_000,
            h["overtime"].float(),
            h["play_open_in_ticks"] / 100,
            h["hand_refill_ms"] / _SECOND,
            h["pending_count"] / la.hand_slots,
            h["decision_ticks"] / _TICKS,
            h["play_delay_ticks"] / _TICKS,
            h["entity_count"] / 50,
            h["enemy_play_count"].float().clamp(min=0).log1p() / 5,
            # Which side of its tile a building of even width stands on depends on the seat.
            h["seat"].float(),
        ]
        parts += [
            (h[name] != 0).float()
            for name in ("last_refusal", "last_run_refusal", "last_ability_run_refusal")
        ]
        for side in ("own", "enemy"):
            for tower in ("king", "left", "right"):
                hp, most = h[f"{side}_{tower}_hp"], h[f"{side}_{tower}_max_hp"]
                parts += [hp / most.clamp(min=1), hp / _HP, (hp > 0).float()]
        # Between two decisions elixir moves by a hundredth of the bar. When it matters is often one
        # exact amount, so the whole elixir and the part of the next are given apart as well.
        fine = []
        for amount in (h["elixir"], h["elixir"] - h["elixir_reserved"]):
            amount = amount.clamp(min=0)
            parts.append((amount % la.scales["elixir_scale"]) / la.scales["elixir_scale"])
            fine.append(_one_hot(amount // la.scales["elixir_scale"], la.max_elixir + 1))
        kinds = _one_hot(h["section_type"], la.section_types)
        return torch.cat([torch.stack(parts, -1), kinds, *fine], -1)

    def _hand(self, h: dict[str, Tensor]) -> Slots:
        la = self.layout
        ids, form = h["hand_card"], h["hand_form"]
        used = ids >= 0
        free = (h["elixir"] - h["elixir_reserved"])[..., None] / la.scales["elixir_scale"]
        cost = h["hand_cost"]
        short = (free - cost) / la.max_elixir
        numbers = [cost / la.max_elixir, short, (short >= 0).float(), h["hand_pending"].float()]
        numbers = torch.cat([torch.stack(numbers, -1), _one_hot(form, len(FORMS))], -1)
        return self._slots(self._card_rows(ids, form), numbers, used)

    def _slots(self, rows: Tensor, numbers: Tensor, used: Tensor) -> Slots:
        return Slots(torch.where(used, rows, 0), numbers * used[..., None], used)

    def _queue(self, h: dict[str, Tensor]) -> Slots:
        ids = h["queue"]
        place = torch.eye(ids.shape[-1], device=ids.device).expand(*ids.shape, -1)
        return self._slots(self._card_rows(ids), place, ids >= 0)

    def _deck(self, h: dict[str, Tensor]) -> Slots:
        ids, slot, count = h["deck"], h["deck_slot"], h["deck_evolution"]
        evolves = (slot & 1) != 0
        # The need is a stat of the card's evolved row.
        need = self._need[self._card_rows(ids, evolves.long() * FORMS.index("evolved"))] * evolves
        known = evolves & (count >= 0)
        numbers = [
            evolves.float(),
            ((slot & 2) != 0).float(),
            known.float(),
            need / 4,
            count * known / need.clamp(min=1),
            (known & (count >= need)).float(),
            h["deck_level"] / 16,
        ]
        return self._slots(self._card_rows(ids), torch.stack(numbers, -1), ids >= 0)

    def _enemy_cards(self, h: dict[str, Tensor]) -> Slots:
        ids = h["enemy_seen"]
        count, need = h["enemy_seen_evolution"], h["enemy_seen_evolution_need"]
        marked = count >= 0
        numbers = [
            marked.float(),
            need * marked / 4,
            count * marked / need.clamp(min=1),
            (marked & (count >= need)).float(),
        ]
        order = torch.eye(ids.shape[-1], device=ids.device).expand(*ids.shape, -1)
        numbers = torch.cat([torch.stack(numbers, -1), order], -1)
        return self._slots(self._card_rows(ids), numbers, ids >= 0)

    def _enemy_plays(self, h: dict[str, Tensor]) -> Slots:
        """The enemy's last plays. The row is what was cast: the evolved row, or a Mirror's card."""
        la = self.layout
        kind, flags, cast = h["enemy_play_kind"], h["enemy_play_flags"], h["enemy_play_cast"]
        age = h["enemy_play_ticks"].float().clamp(min=0)
        point = (flags & la.play_flags["point_shown"]) != 0
        since = h["enemy_play_point_ticks"].float().clamp(min=0) * point
        numbers = [
            (cast >= 0).float(),
            age.log1p() / 6,
            torch.exp(-age / 100),
            since.log1p() / 6,
            *self._point(h["enemy_play_x"], h["enemy_play_y"], point),
        ]
        numbers = torch.cat(
            [
                torch.stack(numbers, -1),
                _one_hot(h["enemy_play_form"], len(FORMS)),
                _one_hot(kind, len(la.play_kinds)),
                self._bits(flags, self._play_bits),
            ],
            -1,
        )
        return self._slots(self._card_rows(cast), numbers, kind > 0)

    def _pending(self, h: dict[str, Tensor]) -> Slots:
        ids = h["pending_card"]
        numbers = [
            h["pending_ticks"] / _TICKS,
            *self._point(h["pending_x"], h["pending_y"], ids >= 0),
        ]
        return self._slots(self._card_rows(ids), torch.stack(numbers, -1), ids >= 0)

    def _abilities(self, h: dict[str, Tensor]) -> Slots:
        ids, charges = h["ability_champion"], h["ability_charges"]
        counted = charges >= 0
        numbers = [
            (h["ability_unit"] >= 0).float(),
            h["ability_cooldown_ms"] / (10 * _SECOND),
            counted.float(),
            charges * counted / 3,
            h["ability_command_ticks"] / _TICKS,
        ]
        states = _one_hot(h["ability_state"], self.layout.ability_states)
        rows = self._entities[self.layout.kinds["character"], ids.long()]
        return self._slots(rows, torch.cat([torch.stack(numbers, -1), states], -1), ids >= 0)

    def _units(self, obs: Tensor) -> Units:
        la = self.layout
        count = obs[..., la.one("entity_count")]
        # Unused rows are at the end: only as many as the fullest observation has are read.
        most = max(int(count.max()), 1) if count.numel() else 1
        body = obs[..., la.header_ints : la.header_ints + most * la.entity_ints]
        body = body.reshape(*obs.shape[:-1], most, la.entity_ints)
        e = {name: body[..., i] for name, i in la.entity.items()}
        used = torch.arange(most, device=obs.device) < count[..., None]
        kind, name = e["kind"], e["row"].long()

        enemy = e["side"] == 1
        shown = e["hp"] >= 0
        unhurt = ~shown & (name >= 0) & self._unhurt[name]  # it would show a bar if it were hurt
        hp = torch.where(shown, e["hp"], torch.where(unhurt, e["max_hp"], 0))
        max_hp, shield = e["max_hp"].clamp(min=0), e["shield"].clamp(min=0)

        links = (e["target"][..., None] == e["id"][..., None, :]) & used[..., None, :]
        links &= (e["target"] >= 0)[..., None]
        target = torch.where(links.any(-1), links.long().argmax(-1), -1)
        aims = e["target"] >= 0
        flying = kind == la.kinds["projectile"]
        aimed = flying & ~((e["aim_x"] == -1) & (e["aim_y"] == -1))
        cast = e["ability_ticks"] >= 0
        x, y = e["x"], e["y"]

        # The timer runs on, and a hit lands whenever it crosses a multiple of the hit speed.
        attacked, pace = e["attack_ms"].float(), self._pace[name]
        to_hit = (pace - attacked % pace.clamp(min=1)) * (attacked > 0) * (pace > 0)

        def ahead(to: Tensor, at: Tensor, known: Tensor) -> Tensor:
            return (to - at) * known / (8.0 * la.tile_units)

        numbers = [
            *self._point(x, y, used),
            (x % la.tile_units) / la.tile_units - 0.5,
            (y % la.tile_units) / la.tile_units - 0.5,
            e["dx"] / la.tile_units,
            e["dy"] / la.tile_units,
            (shown | unhurt).float(),
            hp / max_hp.clamp(min=1),
            hp / _HP,
            hp.float().log1p() / 9,
            max_hp.float().log1p() / 9,
            (e["shield"] >= 0).float(),
            shield.float().log1p() / 9,
            (e["level"] >= 0).float(),
            e["level"].clamp(min=0) / 16,
            e["deploy_ms"] / _SECOND,
            attacked / _SECOND,
            to_hit / _SECOND,
            e["load_ms"] / _SECOND,
            e["speed_percent"] / 100,
            e["hit_speed_percent"] / 100,
            aims.float(),
            ahead(e["target_x"], x, aims),
            ahead(e["target_y"], y, aims),
            aimed.float(),
            ahead(e["aim_x"], x, aimed),
            ahead(e["aim_y"], y, aimed),
            e["time_left_ms"] / (5 * _SECOND),
            e["radius"] / (4.0 * la.tile_units),
            cast.float(),
            torch.exp(-e["ability_ticks"].clamp(min=0) / 60.0) * cast,
            e["buff_count"] / 3,
        ]
        buffs = []
        for i in range(la.buff_slots):
            ids, left = e[f"buff_{i}"], e[f"buff_ms_{i}"]
            on = ids >= 0
            numbers += [(on & (left < 0)).float(), left.clamp(min=0) * on / (5 * _SECOND)]
            buffs.append(torch.where(on & used, ids + 1, 0))
        numbers = torch.cat(
            [
                # Some timers run for minutes: past a few seconds the exact time tells nothing.
                torch.stack([n.float() for n in numbers], -1).clamp(-_MOST, _MOST),
                torch.stack([enemy, e["side"] == 0], -1).float(),
                _one_hot(kind, max(la.kinds.values()) + 1),
                _one_hot(e["state"], len(la.states)),
                self._bits(e["flags"], self._flag_bits),
            ],
            -1,
        )
        col = (x // la.tile_units).clamp(0, la.cols - 1)
        row = (y // la.tile_units).clamp(0, la.rows - 1)
        rows = self._entities[kind.clamp(0, len(self._entities) - 1).long(), name]
        return Units(
            rows=torch.where(used, rows, 0),
            numbers=numbers * used[..., None],
            used=used,
            buffs=torch.stack(buffs, -1).long(),
            place=torch.stack([x, y], -1) / la.tile_units,
            tile=(row * la.cols + col).long(),
            target=target,
        )

    def hidden(self, enemy_obs: Tensor) -> tuple[Slots, Tensor]:
        """What only the value may read, from the enemy seat's own observation: its hand and what
        comes next, and its elixir."""
        h = {
            name: self._head(enemy_obs, name)
            for name in ("elixir", "elixir_reserved", "hand_card", "hand_form", "hand_cost",
                         "hand_pending", "queue")
        }  # fmt: skip
        hand, queue = self._hand(h), self._queue(h)
        held = nn.functional.pad(hand.numbers, (0, queue.numbers.shape[-1]))
        coming = nn.functional.pad(queue.numbers, (hand.numbers.shape[-1], 0))
        slots = Slots(
            torch.cat([hand.rows, queue.rows], -1),
            torch.cat([held, coming], -2),
            torch.cat([hand.used, queue.used], -1),
        )
        full = self.layout.scales["elixir_scale"] * self.layout.max_elixir
        elixir = torch.stack([h["elixir"] / full, h["elixir_reserved"] / full], -1)
        return slots, elixir
