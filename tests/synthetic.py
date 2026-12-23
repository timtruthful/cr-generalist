"""A made-up card table and observation layout, so most tests need neither crforge nor its data.

The layout names crforge's fields but puts them in another order, with other sizes: code that
knew a place or a size by heart would read the wrong numbers.
"""

import numpy as np

from cr_generalist import games
from cr_generalist.cardtable import CardTable
from cr_generalist.games import FULL_PROBABILITIES, NO_PROBABILITIES, RecordedGame, SeatGame
from cr_generalist.layout import Layout
from cr_generalist.stats import STAT_NAMES

HEADER = {
    "tick": 1, "seat": 1, "enemy_play_card": 3, "enemy_play_cast": 3, "enemy_play_form": 3,
    "enemy_play_ticks": 3, "enemy_play_x": 3, "enemy_play_y": 3, "enemy_play_kind": 3,
    "enemy_play_flags": 3, "enemy_play_point_ticks": 3, "elixir": 1, "elixir_reserved": 1,
    "enemy_elixir": 1, "hand_form": 4, "hand_card": 4, "hand_cost": 4, "hand_pending": 4,
    "queue": 4, "deck": 8, "deck_slot": 8, "deck_level": 8, "deck_evolution": 8, "enemy_seen": 8,
    "enemy_seen_evolution": 8, "enemy_seen_evolution_need": 8, "ability_champion": 2,
    "ability_unit": 2, "ability_state": 2, "ability_cooldown_ms": 2, "ability_charges": 2,
    "ability_command_ticks": 2, "pending_card": 4, "pending_x": 4, "pending_y": 4,
    "pending_ticks": 4, "own_right_hp": 1, "own_left_hp": 1, "own_king_hp": 1,
    "own_right_max_hp": 1, "own_left_max_hp": 1, "own_king_max_hp": 1, "enemy_right_hp": 1,
    "enemy_left_hp": 1, "enemy_king_hp": 1, "enemy_right_max_hp": 1, "enemy_left_max_hp": 1,
    "enemy_king_max_hp": 1, "crowns": 1, "crowns_enemy": 1, "time_ms": 1, "section": 1,
    "section_type": 1, "section_left_ms": 1, "full_bar_ms": 1, "overtime": 1,
    "play_open_in_ticks": 1, "hand_refill_ms": 1, "pending_count": 1, "decision_ticks": 1,
    "play_delay_ticks": 1, "entity_count": 1, "enemy_play_count": 1, "last_refusal": 1,
    "last_run_refusal": 1, "last_ability_run_refusal": 1,
}  # fmt: skip
ENTITY = [
    "kind", "id", "row", "side", "y", "x", "max_hp", "hp", "shield", "flags", "state", "level",
    "dy", "dx", "target", "target_x", "target_y", "deploy_ms", "attack_ms", "load_ms",
    "speed_percent", "hit_speed_percent", "buff_count", "buff_0", "buff_ms_0", "buff_1",
    "buff_ms_1", "aim_y", "aim_x", "time_left_ms", "radius", "ability_ticks",
]  # fmt: skip
CARDS = ["Runner", "Shooter", "Blast", "Hut", "Burrow", "Queen", "Swarm", "Flyer"]
FORMS = {"Runner_EV": ("Runner", 1), "Shooter_HERO": ("Shooter", 2)}
UNITS = ["Runner", "Shooter", "Hut", "Burrow", "Queen", "Flyer", "RunnerEvolved"]
BUFFS = ["Slow", "Stun"]


def metadata(names=None, buffs=None) -> dict:
    names = names or ["Other", *CARDS, *FORMS, "RunnerEvolved", "Shot", "Cloud", "NeverHeardOf"]
    flat = [name for name, count in HEADER.items() for _ in range(count)]
    # crforge interleaves its lists; the plays are here one play after another too.
    plays = [n for n in HEADER if n.startswith("enemy_play_") and HEADER[n] == 3]
    flat = [n for n in flat if n not in plays] + plays * 3
    cols, rows, hand = 6, 8, 4
    schema = {
        "version": 4,
        "header_fields": flat,
        "header_ints": len(flat),
        "entity_fields": ENTITY,
        "entity_ints": len(ENTITY),
        "max_entities": 12,
        "seat_ints": len(flat) + 12 * len(ENTITY),
        "cols": cols,
        "rows": rows,
        "hand_slots": hand,
        "ability_slots": 2,
        "first_ability": 1 + hand * cols * rows,
        "actions": 3 + hand * cols * rows,
        "buff_slots": 2,
        "play_delay_ticks": 20,
        "scales": {
            "elixir_scale": 10000,
            "tile_units": 1000,
            "width_units": 1000 * cols,
            "height_units": 1000 * rows,
        },
        "state_names": ["standing", "moving", "attacking"],
        "flag_names": ["alive", "hidden", "air"],
        "play_kind_names": ["none", "troop", "area"],
        "play_flag_names": ["card_shown", "point_shown"],
    }
    vocabulary = {"names": names, "buff_names": buffs or BUFFS, "max_elixir": 10}
    return {"schema": schema, "vocabulary": vocabulary}


def layout(**changes) -> Layout:
    return Layout(metadata(**changes))


def table(cards=None) -> CardTable:
    """A few cards with random stats, some of them not known."""
    rng = np.random.default_rng(0)
    cards = cards or CARDS
    rows = [("card", c, c, "", 0) for c in cards]
    rows += [("card", f, base, f, form) for f, (base, form) in FORMS.items()]
    rows += [("unit", u, u, "", 0) for u in UNITS if u != "RunnerEvolved"]
    rows += [("unit", "RunnerEvolved", "Runner", "Runner_EV", 1)]
    rows += [("projectile", "Shot", "Shot", "", 0), ("area", "Cloud", "Cloud", "", 0)]
    values = rng.uniform(1, 100, (len(rows) + 1, len(STAT_NAMES)))
    values[rng.random(values.shape) < 0.3] = np.nan
    values[0] = np.nan
    roles = {"card": 0, "unit": 1, "projectile": 2, "area": 3}
    return CardTable(
        names=["", *(r[1] for r in rows)],
        roles=np.array([0, *(roles[r[0]] for r in rows)]),
        values=values,
        bases=["", *(r[2] for r in rows)],
        corrections=["", *(r[3] for r in rows)],
        forms=np.array([0, *(r[4] for r in rows)]),
        evolution_need=np.array([0, *(2 * (r[1] == "Runner_EV") for r in rows)]),
        corner=np.array([False, *(r[0] == "card" and r[1] == "Burrow" for r in rows)]),
        level=11,
        data_version="made up",
        content_sha="",
    )


def observations(la: Layout, count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random observations that keep crforge's rules for what is unknown or unused, and masks."""
    rng = np.random.default_rng(seed)
    obs = np.zeros((count, la.seat_ints), np.int32)
    h, e, size = la.header, la.entity, len(la.vocabulary)

    def put(name, values):
        obs[:, list(h[name])] = np.asarray(values).reshape(count, -1)

    put("seat", rng.integers(0, 2, count))
    put("elixir", rng.integers(0, 100_000, count))
    put("enemy_elixir", rng.integers(0, 100_000, count))
    for name in ("hand_card", "queue", "deck", "enemy_seen", "ability_champion", "pending_card"):
        put(name, rng.integers(-1, size, (count, len(h[name]))))
    put("hand_form", rng.integers(0, 3, (count, 4)))
    put("hand_cost", rng.integers(1, 9, (count, 4)))
    put("deck_slot", rng.integers(0, 4, (count, 8)))
    put("deck_evolution", rng.integers(-1, 3, (count, 8)))
    put("enemy_seen_evolution", rng.integers(-1, 3, (count, 8)))
    used = obs[:, list(h["pending_card"])] >= 0
    put("pending_x", rng.integers(0, la.width, (count, 4)) * used)
    put("pending_y", rng.integers(0, la.height, (count, 4)) * used)
    flags = rng.integers(0, 4, (count, 3))
    shown = (flags & la.play_flags["point_shown"]) != 0
    put("enemy_play_flags", flags)
    put("enemy_play_kind", rng.integers(0, 3, (count, 3)))
    put("enemy_play_cast", rng.integers(-1, size, (count, 3)))
    put("enemy_play_x", np.where(shown, rng.integers(0, la.width, (count, 3)), -1))
    put("enemy_play_y", np.where(shown, rng.integers(0, la.height, (count, 3)), -1))
    for side in ("own", "enemy"):
        for tower in ("king", "left", "right"):
            put(f"{side}_{tower}_max_hp", np.full(count, 3000))
            put(f"{side}_{tower}_hp", rng.integers(0, 3000, count))
    for b in range(count):
        units = int(rng.integers(1, la.max_entities + 1))
        obs[b, la.one("entity_count")] = units
        rows = obs[b, la.header_ints :].reshape(la.max_entities, -1)[:units]
        rows[:, e["id"]] = rng.permutation(50)[:units]
        rows[:, e["kind"]] = rng.integers(1, 5, units)
        rows[:, e["side"]] = rng.integers(0, 2, units)
        rows[:, e["row"]] = rng.integers(-1, size, units)
        rows[:, e["x"]] = rng.integers(0, la.width, units)
        rows[:, e["y"]] = rng.integers(0, la.height, units)
        rows[:, e["dx"]] = rng.integers(-300, 300, units)
        rows[:, e["max_hp"]] = 1000
        rows[:, e["hp"]] = np.where(rng.random(units) < 0.3, -1, rng.integers(1, 1000, units))
        rows[:, e["flags"]] = rng.integers(0, 8, units)
        rows[:, e["ability_ticks"]] = -1
        aim = rows[:, e["kind"]] == la.kinds["projectile"]
        rows[aim, e["aim_x"]] = rng.integers(0, la.width, aim.sum())
        rows[aim, e["aim_y"]] = rng.integers(0, la.height, aim.sum())
        hidden = aim & (rng.random(units) < 0.4)
        rows[hidden, e["aim_x"]] = rows[hidden, e["aim_y"]] = -1
        for i in range(units):
            rows[i, e["target"]] = -1
            if rng.random() < 0.6:
                other = rows[rng.integers(units)]
                rows[i, [e["target"], e["target_x"], e["target_y"]]] = other[
                    [e["id"], e["x"], e["y"]]
                ]
        rows[:, e["buff_0"]] = rng.integers(-1, len(la.buff_names), units)
        rows[:, e["buff_ms_0"]] = np.where(rows[:, e["buff_0"]] >= 0, 500, 0)
        rows[:, e["buff_1"]] = -1
    masks = np.zeros((count, la.actions), np.uint8)
    masks[:, 0] = 1
    for b in range(count):
        for slot in range(la.hand_slots):
            if rng.random() < 0.5:
                first = la.play(slot, 0, 0)
                masks[b, first : first + la.tiles] = rng.random(la.tiles) < 0.4
        masks[b, la.first_ability :] = rng.random(la.ability_slots) < 0.3
    masks[0, 1:] = 0  # one decision where only waiting is open
    return obs, masks


def write_game(folder, name: str, *, count=40, seed=0, weights=(1.0, 0.5), full=True,
               result="seat0", document=None, decks="ab",
               ratings=(1500, 1400)) -> None:  # fmt: skip
    """A made-up recorded game."""
    document = document or metadata()
    la, rng = Layout(document), np.random.default_rng(seed)
    seats, about = [], []
    for seat in (0, 1):
        obs, mask = observations(la, count, seed=seed + 100 * seat)
        obs[:, la.one("seat")] = seat
        action = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        action[rng.random(count) < 0.4] = 0
        probabilities = {}
        if full:
            p_option = rng.random((count, la.options))
            p_tile = np.zeros((count, la.tiles))
            for t in np.flatnonzero((action > 0) & (action < la.first_ability)):
                p_tile[t] = rng.dirichlet(np.ones(la.tiles))
            probabilities = {
                "p_act": rng.random(count),
                "p_option": p_option / p_option.sum(-1, keepdims=True),
                "p_tile": p_tile,
            }
        kind = np.full(count, FULL_PROBABILITIES if full else NO_PROBABILITIES)
        seats.append(SeatGame(obs, mask, action, kind, **probabilities))
        about.append({"teacher": "one two".split()[seat], "deck": decks[seat],
                      "weight": weights[seat], "rating": ratings[seat], "decisions": count,
                      "waits": int((action == 0).sum())})  # fmt: skip
    meta = {"id": name, "result": result, "seats": about, "layout": document}
    games.write_game(folder, RecordedGame(tuple(seats), meta))
