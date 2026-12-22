import numpy as np
import synthetic

from cr_generalist.mirror import Mirror


def make():
    la = synthetic.layout()
    return la, Mirror(la, synthetic.table())


def test_twice_is_the_identity():
    la, mirror = make()
    obs, masks = synthetic.observations(la, 64)
    once = mirror.observations(obs)
    assert not np.array_equal(once, obs)
    assert np.array_equal(mirror.observations(once), obs)
    assert np.array_equal(mirror.masks(mirror.masks(masks, obs), once), masks)
    for action in range(la.actions):
        actions = np.full(len(obs), action)
        moved = mirror.actions(actions, obs)
        assert np.array_equal(mirror.actions(moved, once), actions)


def test_an_action_stays_open_or_closed():
    la, mirror = make()
    obs, masks = synthetic.observations(la, 32)
    mirrored = mirror.masks(masks, obs)
    for action in range(la.actions):
        moved = mirror.actions(np.full(len(obs), action), obs)
        assert np.array_equal(mirrored[np.arange(len(obs)), moved], masks[:, action])


def test_what_is_not_shown_stays_so():
    la, mirror = make()
    obs, _ = synthetic.observations(la, 64)
    once = mirror.observations(obs)
    rows, moved = (o[:, la.header_ints :].reshape(len(o), la.max_entities, -1) for o in (obs, once))
    e = la.entity
    hidden = (rows[..., e["aim_x"]] == -1) & (rows[..., e["aim_y"]] == -1)
    assert hidden.any() and (moved[hidden][:, e["aim_x"]] == -1).all()
    aimless = rows[..., e["target"]] == -1
    assert (moved[aimless][:, e["target_x"]] == 0).all()
    unused = np.arange(la.max_entities) >= obs[:, la.one("entity_count")][:, None]
    assert not moved[unused].any()
    shown = obs[:, list(la.header["enemy_play_x"])] != -1
    assert (once[:, list(la.header["enemy_play_x"])][~shown] == -1).all()


def test_towers_and_tiles_change_sides():
    la, mirror = make()
    obs, _ = synthetic.observations(la, 8)
    once = mirror.observations(obs)
    assert np.array_equal(once[:, la.one("own_left_hp")], obs[:, la.one("own_right_hp")])
    assert np.array_equal(once[:, la.one("enemy_right_hp")], obs[:, la.one("enemy_left_hp")])
    hand = la.header["hand_card"]
    obs[:, hand[0]] = la.vocabulary.index("Runner")
    obs[:, hand[1]] = la.vocabulary.index("Burrow")  # stands on a corner of its tile
    obs[:4, la.one("seat")], obs[4:, la.one("seat")] = 0, 1
    centre = mirror.actions(np.full(8, la.play(0, 1, 5)), obs)
    assert (centre == la.play(0, la.cols - 2, 5)).all()
    corner = mirror.actions(np.full(8, la.play(1, 1, 5)), obs)
    assert (corner[:4] == la.play(1, la.cols - 3, 5)).all()
    assert (corner[4:] == la.play(1, la.cols - 1, 5)).all()


def test_a_game_is_mirrored_whole_or_not_at_all():
    la, mirror = make()
    obs, masks = synthetic.observations(la, 20)
    actions = np.array([np.flatnonzero(m)[-1] for m in masks])
    rng = np.random.default_rng(0)
    count = 0
    for _ in range(200):
        o, m, a, done = mirror.game(obs, masks, actions, probability=0.5, rng=rng)
        count += done
        want = mirror.observations(obs) if done else obs
        assert np.array_equal(o, want)
        assert m[np.arange(len(a)), a].all()
    assert 70 < count < 130
