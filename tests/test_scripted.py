"""Recording and playing against crforge's scripted bot. Skipped without crforge."""

import importlib.util
from pathlib import Path

import pytest
import torch
from test_model import TINY

from cr_generalist.battles import CrforgeMissingError
from cr_generalist.imitation import LossWeights, imitation_loss, report
from cr_generalist.layout import Layout
from cr_generalist.loader import GameSet, Lanes
from cr_generalist.mirror import Mirror
from cr_generalist.model import Model
from cr_generalist.scripted import decks_to_play, open_by_the_rules


def script(name: str):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def or_skip(run, *arguments):
    try:
        return run(*arguments)
    except CrforgeMissingError as error:
        pytest.skip(f"no crforge to play battles with: {error}")


def test_recorded_battles_can_be_learned_from(card_table, tmp_path):
    """Every move of a real game is open in its mask, as played and mirrored."""
    or_skip(script("overfit").record, tmp_path, 1, 70)
    data = GameSet.scan(tmp_path)
    (game,) = data.games
    assert game.decisions == 70 and sum(game.moves) > 0 and game.winner is None
    model = Model(TINY, data.layout, card_table)
    for mirrored in (0.0, 1.0):
        mirror = {"mirror": Mirror(data.layout, card_table), "mirror_probability": mirrored}
        lanes = Lanes(data, data.games, lanes=2, length=70, **mirror)
        batch = lanes.batch()
        assert lanes.finished and batch.valid.all()
        assert batch.mask.gather(2, batch.action[..., None]).all()
        out = model.sequence(batch.obs, batch.mask, None, batch.start, batch.enemy)
        loss, sums = imitation_loss(out, batch, LossWeights())
        assert loss.isfinite() and report(sums)["closed"] == 0


def test_the_play_check_plays_both_seats(card_table):
    decks = or_skip(decks_to_play, "test")
    battles = or_skip(open_by_the_rules, 2)
    model = Model(TINY, Layout(battles.metadata), card_table).eval()
    check = script("play_check")
    with torch.no_grad():
        model.act[-1].bias.fill_(-12.0)  # it does nothing
    sums = check.play(
        model, battles, decks, 2, seed=1, greedy=False, most_decisions=120, say=lambda text: None
    )
    battles.close()
    assert sums["games"] == sums["faults"] == 2 and sums["illegal"] == 0  # cut short
    assert sums["decisions"] == 240 and sums["bot_moves"] > 0
    # From 5 elixir and at 1 in 2.8 s, the bar is full for more than half of these 30 s.
    assert 4 < sums["wasted"] / 2 < 8 and "2 without a result" in check.describe(sums)
