"""Our network as a player: it must see and answer exactly what it does in training."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from synthetic import metadata, table, write_game

from cr_generalist.config import preset
from cr_generalist.games import game_files, read_game
from cr_generalist.layout import Layout
from cr_generalist.loader import GameSet, Lanes
from cr_generalist.model import Model
from cr_generalist.player import NetworkPlayer, at_temperature
from cr_generalist.teachers import View

TINY = preset("small", card_width=16, unit_width=32, unit_heads=4, unit_layers=1, map_channels=16,
              map_blocks=1, slot_width=16, state_width=32, memory_width=32, head_width=16,
              value_width=16)  # fmt: skip


def _view(count: int) -> View:
    document = {**metadata(), "config": {"level": 11}}
    la = Layout(document)
    return View(
        SimpleNamespace(
            metadata=document,
            observations=np.zeros((1, 2, la.seat_ints)),
            masks=np.zeros((1, 2, la.actions)),
        ),
        count,
    )


def _shown(seat: int, recorded, t: int) -> SimpleNamespace:
    """A recorded decision as a battle shows it."""
    return SimpleNamespace(
        observations={(0, seat): recorded.observations[t]}, masks={(0, seat): recorded.masks[t]}
    )


@pytest.fixture
def weights(tmp_path):
    torch.manual_seed(0)
    model = Model(TINY, Layout(metadata()), table())
    with torch.no_grad():  # a new network's steps are almost even: make them differ
        for head in (model.act[-1], model.option[-1], model.tile_body[-1]):
            head.weight.normal_(std=1.0)
    model.save(tmp_path / "weights.pt")
    return tmp_path / "weights.pt"


def test_it_sees_what_training_sees(tmp_path, weights):
    """Recorded games replayed through the player, several at a time and not in step, against the
    loader's batches: the same chances for the same decisions."""
    folder = tmp_path / "games"
    folder.mkdir()
    for i, count in enumerate((30, 45, 20)):
        write_game(folder, f"g{i}", count=count, seed=i, weights=(1.0, 1.0))
    player = NetworkPlayer(weights, table())
    view = _view(2)
    player.bind(view, None)
    data = GameSet.scan(folder)

    # What play says, by game and seat. The third game takes the place of the first one over.
    files = {file.stem: read_game(file) for file in game_files(folder)}
    played = {(name, s): [] for name in files for s in (0, 1)}
    waiting, now = ["g0", "g1", "g2"], [None, None]
    while waiting or any(now):
        for battle in (0, 1):
            if now[battle] is None and waiting:
                now[battle] = [waiting.pop(0), 0]
                for seat in (0, 1):
                    player.begin(battle, seat, None)
        rows = [(battle, seat) for battle in (0, 1) if now[battle] for seat in (0, 1)]
        for battle, seat in rows:
            name, t = now[battle]
            of = files[name].seats[seat]
            view.fill(battle, seat, _shown(seat, of, t))
        policy = player.look(*np.array(rows).T)
        actions = [files[now[b][0]].seats[s].actions[now[b][1]] for b, s in rows]
        with torch.inference_mode():
            for (battle, seat), p in zip(
                rows, policy.log_prob(torch.tensor(actions)).tolist(), strict=True
            ):
                played[now[battle][0], seat].append(p)
        for battle in (0, 1):
            if now[battle]:
                now[battle][1] += 1
                if now[battle][1] == len(files[now[battle][0]].seats[0]):
                    now[battle] = None

    model = Model.load(weights, data.layout, table()).eval()
    lanes = Lanes(data, data.games, lanes=2, length=16, shuffle=False)
    trained = {key: [] for key in played}
    seen, state = [None, None], None
    order = iter([(g.id, s) for g in data.games for s in (0, 1)])
    while not lanes.finished:
        batch = lanes.batch()
        with torch.inference_mode():
            out = model.sequence(batch.obs, batch.mask, state, batch.start, batch.enemy)
            state, log_p = out.state, out.policy.log_prob(batch.action)
        for lane in (0, 1):
            for t in range(batch.valid.shape[1]):
                if batch.valid[lane, t]:
                    if batch.start[lane, t]:
                        seen[lane] = next(order)
                    trained[seen[lane]].append(float(log_p[lane, t]))
    lanes.close()
    for key, values in played.items():
        # The loader turns presses that do nothing into waits; none is made up here.
        assert np.allclose(values, trained[key], atol=1e-4), key
    assert len({round(v, 3) for values in played.values() for v in values}) > 50


def test_its_chances_are_the_networks(tmp_path, weights):
    write_game(tmp_path, "g", count=20)
    seat = read_game(tmp_path / "g.npz").seats[0]
    view, choices = _view(1), {}
    view.fill(0, 0, _shown(0, seat, 3))
    la = Layout(metadata())
    open_ = seat.masks[3][1 : la.first_ability].reshape(la.hand_slots, la.tiles)
    card = int(open_.any(-1).argmax())
    for name, heat in (("own", (1, 1)), ("cool", (0.5, 1)), ("likeliest", (0, 0))):
        player = NetworkPlayer(weights, table(), *heat)
        player.bind(view, None)
        choice = player.probabilities(np.array([0]), np.array([0]))
        choices[name] = choice.act, choice.option[0], choice.tile(0, card)
        for p in choices[name][1:]:
            assert p.sum() == pytest.approx(1)
        assert not choices[name][2][~open_[card]].any()
    own, cool, likeliest = choices.values()
    assert cool[0] == own[0] and likeliest[0] in (0, 1)
    for i in (1, 2):
        assert np.allclose(cool[i], own[i] ** 2 / (own[i] ** 2).sum())
        assert likeliest[i].max() == 1 and likeliest[i].argmax() == own[i].argmax()


def test_a_row_with_nothing_open_has_no_chances():
    log_p = torch.tensor([[-torch.inf, -torch.inf], [0.0, -torch.inf]])
    for temperature in (0, 0.5, 1):
        assert at_temperature(log_p, temperature).tolist() == [[0, 0], [1, 0]]
