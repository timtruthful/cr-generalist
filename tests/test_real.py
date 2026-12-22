"""Against crforge and its game tables. Skipped where they are missing."""

import numpy as np
import pytest
import torch

from cr_generalist.cardtable import ROLES, CardTable
from cr_generalist.config import SMALL
from cr_generalist.encoder import Encoder
from cr_generalist.layout import Layout
from cr_generalist.mirror import Mirror
from cr_generalist.model import Model


def test_table_is_saved_whole(card_table, tmp_path):
    card_table.save(tmp_path / "table.npz")
    again = CardTable.load(tmp_path / "table.npz")
    assert again.names == card_table.names and again.bases == card_table.bases
    assert np.array_equal(again.values, card_table.values, equal_nan=True)
    assert np.array_equal(again.features(), card_table.features())


def test_table_covers_the_cards_in_play(card_table):
    """What must be known of every card a player can hold is."""
    card = ROLES.index("card")
    assert len(card_table.in_play) > 100
    for name in (*card_table.in_play, *card_table.forms_in_play):
        row = card_table.row_of["card", name]
        assert card_table.roles[row] == card
        assert card_table.stat("card", name, "elixir") is not None or name.startswith("Mirror")
        spell = card_table.stat("card", name, "is_spell")
        assert spell or card_table.stat("card", name, "hitpoints"), name
    features = card_table.features()
    assert np.isfinite(features).all() and np.abs(features).max() <= 4


def test_table_against_crforges_own_readers(card_table, open_real):
    battles = open_real(1)
    names = battles.vocabulary
    wrong, compared = [], 0
    for i, unit in battles.unit_facts(card_table.level).items():
        name = names[i]
        for stat, value in (("hitpoints", unit.hitpoints), ("range", unit.range)):
            ours = card_table.stat("card", name, stat)
            if ours is None or name == "GoblinDrill":  # they read the drill still under way
                continue
            compared += 1
            wrong += [(name, stat, ours, value)] if ours != value else []
    for i, spell in battles.spell_facts(card_table.level).items():
        name = names[i]
        waves = card_table.stat("card", name, "projectile_count") or 1
        for stat, value in (("damage", spell.damage), ("tower_damage", spell.tower_damage)):
            if value:
                compared += 1
                ours = card_table.stat("card", name, stat) * waves
                wrong += [(name, stat, ours, value)] if ours != value else []
    battles.close()
    assert compared > 200 and wrong == []


def test_layout_fields_are_evenly_spaced(recorded):
    """The encoder reads a field of several values as one slice."""
    for name, places in recorded[0].header.items():
        assert len({b - a for a, b in zip(places, places[1:], strict=False)}) <= 1, name


def test_encoder_reads_real_observations(card_table, recorded):
    layout, observations, _, _ = recorded
    obs = observations.reshape(-1, layout.seat_ints)
    encoder = Encoder(layout, card_table)
    seen = encoder(torch.from_numpy(obs))
    h, e = layout.header, layout.entity
    hand = obs[:, list(h["hand_card"])]
    for b, slot in ((0, 0), (900, 1), (2500, 2), (5000, 3)):
        if hand[b, slot] >= 0:
            row = int(seen.hand.rows[b, slot])
            name = layout.vocabulary[hand[b, slot]]
            form = obs[b, h["hand_form"][slot]]
            assert row == card_table.form_row(name, int(form))
    rows = obs[:, layout.header_ints :].reshape(len(obs), layout.max_entities, -1)
    count = seen.units.used.shape[1]
    rows = rows[:, :count]
    used = seen.units.used.numpy()
    assert (used.sum(1) == obs[:, layout.one("entity_count")]).all()
    # Every named row is found in the table, as the thing its kind says.
    table_rows = seen.units.rows.numpy()
    named = used & (rows[..., e["row"]] >= 0)
    assert (table_rows[named] != encoder.unknown).all()
    assert (table_rows[used & ~named] == encoder.unknown).all()
    for kind, role in (("character", "unit"), ("tower", "unit"), ("projectile", "projectile")):
        mine = named & (rows[..., e["kind"]] == layout.kinds[kind])
        assert mine.any() and (card_table.roles[table_rows[mine]] == ROLES.index(role)).all()
    names = np.array(card_table.names, object)[table_rows[named]]
    assert (names == np.array(layout.vocabulary, object)[rows[..., e["row"]][named]]).all()
    # A target points at the row that carries its id.
    target = seen.units.target.numpy()
    b, i = np.nonzero(target >= 0)
    assert len(b) and (rows[b, target[b, i], e["id"]] == rows[b, i, e["target"]]).all()
    assert (rows[..., e["kind"]][used & (table_rows == 0)] == -1).all()
    everything = [seen.situation, seen.units.numbers]
    everything += [getattr(seen, n).numbers for n in ("hand", "deck", "enemy_plays", "abilities")]
    for numbers in everything:
        assert torch.isfinite(numbers).all() and numbers.abs().max() < 20


def test_unhurt_enemies_without_a_health_bar_are_known_to_be_whole(card_table, recorded):
    layout, observations, _, _ = recorded
    obs = observations.reshape(-1, layout.seat_ints)
    e = layout.entity
    rows = obs[:, layout.header_ints :].reshape(len(obs), layout.max_entities, -1)
    b, i = np.nonzero((rows[..., e["hp"]] == -1) & (rows[..., e["row"]] >= 0))
    assert len(b)
    numbers = Encoder(layout, card_table)(torch.from_numpy(obs[b])).units.numbers
    known, share = numbers[torch.arange(len(b)), i][:, 6:8].T
    rule = np.array(layout.unhurt_without_bar)[rows[b, i, e["row"]]]
    assert torch.equal(known.bool(), torch.from_numpy(rule))
    assert (share[known.bool()] == 1).all() and not share[~known.bool()].any()


def test_mirroring_real_games_twice_is_the_identity(card_table, recorded):
    layout, observations, masks, actions = recorded
    mirror = Mirror(layout, card_table)
    once = mirror.observations(observations)
    assert np.array_equal(mirror.observations(once), observations)
    flipped = mirror.masks(masks, observations)
    assert np.array_equal(mirror.masks(flipped, once), masks)
    moved = mirror.actions(actions, observations)
    assert np.array_equal(mirror.actions(moved, once), actions)
    assert np.take_along_axis(flipped, moved[..., None], -1).all()


@pytest.mark.parametrize("seat", [0, 1])
def test_a_mirrored_play_is_what_crforge_shows_of_the_mirrored_play(card_table, open_real, seat):
    """Buildings, one of them on a tile's corner, and a spell, which crforge plays alike on both
    sides: the mirrored record of one battle is the other battle's record."""
    battles = open_real(2, decision_ticks=1)
    layout = Layout(battles.metadata)
    mirror = Mirror(layout, card_table)
    deck = ["Tesla", "Cannon", "Fireball", "Mortar", "Zap", "InfernoTower", "BombTower", "Rocket"]
    battles.reset([9, 9], deck, deck)
    ids = [layout.entity[n] for n in ("kind", "side", "row", "x", "y", "hp", "max_hp", "state")]

    def rows(observation):
        table = observation[layout.header_ints :].reshape(layout.max_entities, -1)
        return sorted(map(tuple, table[: observation[layout.one("entity_count")]][:, ids].tolist()))

    header = [i for name, at in layout.header.items() if name != "ability_unit" for i in at]
    played = set()
    for tick in range(900):
        battles.actions[:] = 0
        view, mask = battles.observations[0, seat].copy(), battles.masks[0, seat].copy()
        want = mirror.masks(mask, view)
        assert np.array_equal(want, battles.masks[1, seat]), tick
        plays = np.flatnonzero(mask[1 : layout.first_ability]) + 1
        if tick % 60 == 0 and len(plays):
            action = plays[(tick * 7) % len(plays)]
            card = view[layout.header["hand_card"][(action - 1) // layout.tiles]]
            played.add(layout.vocabulary[card])
            battles.actions[0, seat] = action
            battles.actions[1, seat] = mirror.actions(action, view)
        battles.step()
        for side in (0, 1):
            ours = mirror.observations(battles.observations[0, side])
            theirs = battles.observations[1, side]
            assert np.array_equal(ours[header], theirs[header]), (tick, side)
            assert rows(ours) == rows(theirs), (tick, side)
    battles.close()
    assert len(played) >= 4 and "Tesla" in played


def test_the_network_plays_a_battle_within_the_mask(card_table, open_real):
    """No action crforge refuses, over a battle played by an untrained network on both seats."""
    torch.manual_seed(0)
    battles = open_real(2)
    layout = Layout(battles.metadata)
    model = Model(SMALL, layout, card_table).eval()
    deck = ["Knight", "Archer", "Tesla", "ArcherQueen", "Fireball", "Minions", "Miner", "Log"]
    battles.reset([5, 6], deck, deck)
    state = model.initial_state(4)
    start = torch.ones(4, dtype=torch.bool)
    abilities = plays = 0
    with torch.inference_mode():
        for _ in range(150):
            obs = torch.from_numpy(battles.observations).view(4, -1)
            masks = torch.from_numpy(battles.masks).view(4, -1)
            out = model.step(obs, masks, state, start)
            actions, _ = out.policy.choose()
            assert masks.gather(1, actions[:, None]).all()
            plays += int((actions > 0).sum())
            abilities += int((actions >= layout.first_ability).sum())
            state = out.state
            battles.step(actions.view(2, 2).numpy())
            start = torch.from_numpy(battles.dones.astype(bool)).repeat_interleave(2)
            assert not battles.observations[:, :, layout.one("illegal")].any()
    battles.close()
    assert plays > 20


def test_step_and_sequence_agree_on_a_real_game(card_table, recorded):
    torch.manual_seed(0)
    layout, observations, masks, actions = recorded
    model = Model(SMALL, layout, card_table).eval()
    span = slice(200, 232)
    obs, mask = (torch.from_numpy(a[span, :2, 0]).transpose(0, 1) for a in (observations, masks))
    act = torch.from_numpy(actions[span, :2, 0]).transpose(0, 1)
    state = model.initial_state(2)
    with torch.inference_mode():
        whole = model.sequence(obs, mask, state).policy.log_prob(act)
        for t in range(obs.shape[1]):
            out = model.step(obs[:, t], mask[:, t], state)
            state = out.state
            torch.testing.assert_close(
                out.policy.log_prob(act[:, t]), whole[:, t], atol=1e-4, rtol=1e-4
            )
    assert torch.isfinite(whole).all() and (act > 0).any()
