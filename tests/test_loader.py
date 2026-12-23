import numpy as np
import pytest
import synthetic

from cr_generalist.games import FULL_PROBABILITIES, RecordedGame, SeatGame, write_game
from cr_generalist.loader import GameSet, Lanes
from cr_generalist.mirror import Mirror


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> GameSet:
    folder = tmp_path_factory.mktemp("games")
    for i, count in enumerate((37, 20, 5, 64)):
        weights = (1.0, 0.0) if i == 2 else (1.0, 0.5)
        synthetic.write_game(folder, f"g{i}", count=count, seed=i, weights=weights)
    (folder / "broken.npz").write_bytes(b"PK half a file")
    return GameSet.scan(folder)


def lanes(data, **changes):
    setting = {"lanes": 3, "length": 16, "passes": 2, "seed": 5} | changes
    return Lanes(data, data.games, **setting)


def drain(reader) -> list:
    out = []
    while not reader.finished:
        out.append(reader.batch())
    return out


def test_a_broken_file_is_left_out_and_named(data):
    assert [g.id for g in data.games] == ["g0", "g1", "g2", "g3"]
    assert len(data.unreadable) == 1 and "broken" in data.unreadable[0]


def test_games_of_two_layouts_are_refused(tmp_path):
    synthetic.write_game(tmp_path, "a")
    synthetic.write_game(tmp_path, "b", document=synthetic.metadata(buffs=["Other"]))
    with pytest.raises(ValueError, match="another observation layout"):
        GameSet.scan(tmp_path)


def test_the_list_of_games_is_saved_whole(data, tmp_path):
    data.save(tmp_path / "list.json")
    assert GameSet.load(tmp_path / "list.json", data.folder).games == data.games


def test_every_decision_comes_once_a_pass_and_in_order(data):
    """Each lane reads whole games from their first decision to their last."""
    reader = lanes(data)
    batches = drain(reader)
    valid = np.concatenate([b.valid.numpy() for b in batches], 1)
    start = np.concatenate([b.start.numpy() for b in batches], 1)
    action = np.concatenate([b.action.numpy() for b in batches], 1)
    weight = np.concatenate([b.weight.numpy() for b in batches], 1)
    seen = []
    for lane in range(3):
        count = valid[lane].sum()
        assert valid[lane, :count].all()  # nothing missing in the middle
        first = np.flatnonzero(start[lane])
        assert first[0] == 0
        for a, b in zip(first, [*first[1:], count], strict=True):
            assert len(set(weight[lane, a:b])) == 1
            seen.append((tuple(action[lane, a:b]), weight[lane, a]))
    want = []
    for game in data.games:
        for seat in (0, 1):
            if game.weights[seat]:
                want.append((tuple(data.read(game, seat).action), game.weights[seat]))
    assert sorted(seen) == sorted(2 * want)
    assert valid.sum() == reader.total


def test_a_position_resumes_exactly(data):
    mirror = Mirror(data.layout, synthetic.table())
    setting = {"mirror": mirror, "mirror_probability": 0.5}
    whole = drain(lanes(data, **setting))
    first = lanes(data, **setting)
    for _ in range(4):
        first.batch()
    second = lanes(data, **setting)
    second.load_state_dict(first.state_dict())
    rest = drain(second)
    assert len(rest) == len(whole) - 4 > 0
    for a, b in zip(rest, whole[4:], strict=True):
        for name in vars(a):
            np.testing.assert_array_equal(getattr(a, name).numpy(), getattr(b, name).numpy())


def test_a_mirrored_game_is_the_mirror_image(data):
    """All of it, the enemy's header and the tiles' probabilities included."""
    la, mirror = data.layout, Mirror(data.layout, synthetic.table())
    game = data.read(data.games[0], 1)
    plain, turned = game.chunk(0, len(game), None), game.chunk(0, len(game), mirror)
    for name in ("obs", "enemy"):
        assert not np.array_equal(plain[name], turned[name])
        np.testing.assert_array_equal(mirror.observations(turned[name]), plain[name])
    np.testing.assert_array_equal(turned["p_option"], plain["p_option"])
    plays = np.flatnonzero((plain["action"] > 0) & (plain["action"] < la.first_ability))
    assert len(plays) > 5
    goes = mirror.action_map(plain["obs"])
    for t in plays:
        first = 1 + (plain["action"][t] - 1) // la.tiles * la.tiles
        assert turned["action"][t] == goes[t, plain["action"][t]]
        for tile in range(la.tiles):
            assert turned["p_tile"][t, goes[t, first + tile] - first] == plain["p_tile"][t, tile]


def test_games_are_mirrored_whole_about_half_the_time(data):
    reader = lanes(data, passes=100, mirror_probability=0.5)
    drawn = {}
    for place in range(100 * len(reader.seats)):
        game, _, mirrored = reader._at(place)
        drawn.setdefault((place // len(reader.seats), game.id), set()).add(mirrored)
    assert all(len(both) == 1 for both in drawn.values())
    assert 0.4 < np.mean([both == {True} for both in drawn.values()]) < 0.6


def test_a_game_keeps_its_side_of_the_split(data):
    many = [data.games[0].__class__(**{**vars(data.games[0]), "id": str(i)}) for i in range(2000)]
    whole = GameSet(data.folder, many, data.metadata)
    train, check = whole.split(0.1)
    assert not {g.id for g in train} & {g.id for g in check}
    assert 150 < len(check) < 250
    fewer = GameSet(data.folder, many[::3], data.metadata).split(0.1)[1]
    assert {g.id for g in fewer} == {g.id for g in check} & {g.id for g in many[::3]}


def test_a_press_that_can_only_be_refused_is_taught_as_a_wait(tmp_path):
    """The first ability is pressed at decision 2 and again, for nothing, at 6. The second has two
    charges, so its second press at 11 is a real one."""
    document = synthetic.metadata()
    la, count = synthetic.layout(), 16
    first, second = la.first_ability, la.first_ability + 1
    obs = np.zeros((count, la.seat_ints), np.int32)
    obs[:, la.one("tick")] = 100 + 5 * np.arange(count)
    obs[:, la.one("play_delay_ticks")] = 20
    charges = np.array(la.header["ability_charges"])
    obs[:7, charges[0]] = 1  # still shown 20 ticks after the press, gone 25 after it
    obs[:, charges[1]] = 2
    mask = np.zeros((count, la.actions), bool)
    mask[:, [0, 1, second]] = True
    mask[:7, first] = True
    action = np.zeros(count, np.int32)
    action[[2, 6]], action[[9, 11]], action[4] = first, second, 1
    option = np.zeros((count, la.options))
    option[:, la.hand_slots], option[:, 0] = 0.75, 0.25
    tile = np.zeros((count, la.tiles))
    tile[:, 0] = 1
    kind = np.full(count, FULL_PROBABILITIES)
    seat = SeatGame(obs, mask, action, kind, np.full(count, 0.8), option, tile)
    about = {"teacher": "a", "deck": "b", "weight": 1.0, "decisions": count, "waits": 11}
    meta = {"id": "g", "result": "seat0", "seats": [about, about], "layout": document}
    write_game(tmp_path, RecordedGame((seat, seat), meta))
    data = GameSet.scan(tmp_path)
    read = data.read(data.games[0], 0)

    assert read.repeats == 1
    want = action.copy()
    want[6] = 0
    np.testing.assert_array_equal(read.action, want)
    # Its chance goes to waiting where it was pressed and where it could have been, 3 to 6.
    useless = np.isin(np.arange(count), [3, 4, 5, 6])
    np.testing.assert_allclose(read.p_act, np.where(useless, 0.2, 0.8), atol=1e-3)
    np.testing.assert_allclose(read.p_option[useless][:, 0], 1)
    np.testing.assert_allclose(read.p_option[~useless], option[~useless])
