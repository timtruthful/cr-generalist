import csv
import math
import shutil

import pytest
import synthetic
import torch
from test_model import TINY

from cr_generalist import imitation as imitation_module
from cr_generalist import trainer as trainer_module
from cr_generalist.imitation import LossWeights, imitation_loss, report
from cr_generalist.loader import GameSet, Lanes
from cr_generalist.model import Model
from cr_generalist.pace import Limits, Pace
from cr_generalist.trainer import TrainConfig, Trainer

CONFIG = TrainConfig(
    lanes=2, length=16, accumulate=2, passes=2, warmup_steps=3, check_share=0.3, check_games=2,
    report_every=5, check_every=4, keep_every=1000,
)  # fmt: skip


@pytest.fixture(scope="module")
def games(tmp_path_factory):
    folder = tmp_path_factory.mktemp("games")
    for i in range(8):
        synthetic.write_game(folder, f"g{i}", count=30 + i, seed=i, full=i % 2 == 0)
    return folder


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setattr(trainer_module, "preset", lambda size, **changes: TINY)


def make(folder, games, **changes) -> Trainer:
    keep = {k: changes.pop(k) for k in ("pace", "change", "read_slice") if k in changes}
    config = TrainConfig(**{**vars(CONFIG), **changes})
    return Trainer(folder, games, synthetic.table(), config, say=lambda text: None, **keep)


def weights_of(trainer) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in trainer.model.parameters()])


# -- the loss ----------------------------------------------------------------------------------


def one_batch(folder, *, full: bool, count=40):
    synthetic.write_game(folder, "g", count=count, seed=3, full=full)
    data = GameSet.scan(folder)
    torch.manual_seed(0)
    model = Model(TINY, data.layout, synthetic.table()).eval()
    batch = Lanes(data, data.games, lanes=2, length=count, shuffle=False).batch()
    return model, batch


def forward(model, batch):
    return model.sequence(batch.obs, batch.mask, None, batch.start, batch.enemy)


def test_played_moves_give_their_likelihood(tmp_path):
    """Without saved probabilities the loss is minus the log-chance of the moves played."""
    model, batch = one_batch(tmp_path, full=False)
    out = forward(model, batch)
    loss, sums = imitation_loss(out, batch, LossWeights(value=0.0))
    want = -(out.policy.log_prob(batch.action) * batch.weight).sum()
    torch.testing.assert_close(loss, want, rtol=1e-4, atol=1e-3)
    assert sums[0] == batch.valid.sum()


def test_saved_probabilities_are_the_target(tmp_path):
    """The gradient vanishes exactly where the network says what the teacher does."""
    model, batch = one_batch(tmp_path, full=True)
    out = forward(model, batch)
    policy = out.policy
    act, option = (p.detach() for p in policy.step_log_probabilities())
    batch.p_act = act[:, 1].exp().view(batch.p_act.shape)
    batch.p_option = option.exp().view(batch.p_option.shape)
    la = model.layout
    plays = ((batch.action > 0) & (batch.action < la.first_ability)).flatten().nonzero()[:, 0]
    slot = (batch.action.flatten()[plays] - 1) // la.tiles
    tiles = policy.tile_log_probabilities(slot, plays).detach()
    batch.p_tile = batch.p_tile.float()
    batch.p_tile.flatten(0, 1)[plays] = tiles.exp()
    loss, sums = imitation_loss(out, batch, LossWeights(value=0.0))
    numbers = report(sums)
    for step in ("act", "option", "tile"):
        assert numbers[f"{step}_loss"] == pytest.approx(numbers[f"{step}_floor"], abs=1e-4)
    loss.backward()
    total = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert total.norm() < 1e-2 * batch.valid.sum()
    assert numbers["act_rate"] == pytest.approx(1, abs=1e-3)


def test_the_combined_loss_by_hand(tmp_path):
    """Every step's cross-entropy, weighted by the seat, over the decisions that could act."""
    model, batch = one_batch(tmp_path, full=True)
    batch.full[1] = False  # one seat with saved probabilities, one without
    out = forward(model, batch)
    la, policy = model.layout, out.policy
    act, option = (p.detach().double() for p in policy.step_log_probabilities())
    total = floor = can = 0.0
    for i, action in enumerate(batch.action.flatten().tolist()):
        seat, t = divmod(i, batch.action.shape[1])
        weight = float(batch.weight[seat, t])
        if not batch.mask[seat, t, 1:].any():
            continue
        can += weight
        saved, plays = seat == 0, 0 < action < la.first_ability
        slot = (action - 1) // la.tiles if plays else la.hand_slots + action - la.first_ability
        # Each step: how much it counts, the target and what the network says.
        chance = float(batch.p_act[seat, t]) if saved else float(action > 0)
        steps = [(1.0, torch.tensor([1 - chance, chance]), act[i])]
        if saved:
            steps.append((chance, batch.p_option[seat, t], option[i]))
        elif action > 0:
            steps.append((1.0, torch.eye(la.options)[slot], option[i]))
        if plays:
            tiles = policy.tile_log_probabilities(torch.tensor([slot]), torch.tensor([i]))[0]
            played = torch.eye(la.tiles)[(action - 1) % la.tiles]
            steps.append((1.0, batch.p_tile[seat, t] if saved else played, tiles.detach()))
        for counts, target, says in steps:
            target = target.double() * says.isfinite()
            target = target / target.sum()
            some = target > 0
            total -= weight * counts * float((target[some] * says[some]).sum())
            floor -= weight * counts * float((target[some] * target[some].log()).sum())
    numbers = report(imitation_loss(out, batch, LossWeights(option=3.0, value=0.5))[1])
    assert numbers["loss"] == pytest.approx(total / can, rel=1e-4)
    assert numbers["loss_floor"] == pytest.approx(floor / can, rel=1e-4)


def test_a_move_the_mask_closes_teaches_nothing(tmp_path):
    model, batch = one_batch(tmp_path, full=False)
    move = (batch.action[0] > 0).nonzero()[0, 0]
    batch.mask[0, move, batch.action[0, move]] = 0
    loss, sums = imitation_loss(forward(model, batch), batch, LossWeights())
    assert loss.isfinite() and report(sums)["closed"] == 1


def test_always_waiting_does_not_look_good(tmp_path):
    model, batch = one_batch(tmp_path, full=False)
    batch.action[:, 4:] = 0  # as in real games, nearly all are waits
    with torch.no_grad():
        model.act[-1].bias.fill_(-12.0)
    numbers = report(imitation_loss(forward(model, batch), batch, LossWeights())[1])
    assert numbers["act_recall"] == 0 and numbers["act_learned"] < 0
    assert numbers["act_rate"] < 0.01


def test_the_value_is_beside_the_policy(tmp_path):
    """With its weight at 0 it changes nothing, and a game without a result teaches it nothing."""
    model, batch = one_batch(tmp_path, full=False)
    out = forward(model, batch)
    with_value, sums = imitation_loss(out, batch, LossWeights(value=0.5))
    without, _ = imitation_loss(out, batch, LossWeights(value=0.0))
    value_error = report(sums)["value_loss"] * float(batch.weight.sum())
    assert float((with_value - without).detach()) == pytest.approx(0.5 * value_error, rel=1e-3)
    batch.outcome[:] = math.nan
    no_result, _ = imitation_loss(out, batch, LossWeights(value=0.5))
    torch.testing.assert_close(no_result, without)


# -- training ----------------------------------------------------------------------------------


def test_reading_in_slices_gives_the_same_gradients(tmp_path):
    grads = []
    for read_slice in (0, 7):
        model, batch = one_batch(tmp_path, full=True)
        model.read_slice = read_slice
        imitation_loss(forward(model, batch), batch, LossWeights())[0].backward()
        grads.append([p.grad for p in model.parameters() if p.grad is not None])
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)


def test_working_in_groups_changes_nothing(tmp_path):
    """The units are compared in groups of decisions, and the maps read in groups."""
    results = []
    for group in (1000, 9):
        model, batch = one_batch(tmp_path, full=True)
        model.unit_group = model.map.group = group
        out = forward(model, batch)
        loss, _ = imitation_loss(out, batch, LossWeights())
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        results.append([out.policy.context, out.policy.field, out.value, loss, *grads])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)


class StopAt(Pace):
    """Asks the run to stop once it reached a step."""

    def __init__(self, folder, step):
        folder.mkdir(exist_ok=True)
        super().__init__(folder, Limits(hot_c=None, free_gb=0))
        self.at, self.trainer = step, None

    def wait(self, tell=lambda: None):
        if self.trainer.step >= self.at:
            self.stop("asked")
        return super().wait(tell)


def test_a_stopped_run_goes_on_exactly(tmp_path, games):
    whole = make(tmp_path / "whole", games)
    final = whole.run()
    assert final["trained_on"] == whole.lanes.total and whole.step > 8

    pace = StopAt(tmp_path / "parts", 6)
    first = pace.trainer = make(tmp_path / "parts", games, pace=pace)
    assert first.run() is None and first.step == 6
    # What a killed run wrote after its last checkpoint is not in the curves twice.
    with (tmp_path / "parts/curves.csv").open("a") as file:
        file.write("train,7" + "," * (len(first_row(tmp_path / "whole/curves.csv")) - 2) + "\n")
    second = make(tmp_path / "parts", games)
    assert second.step == 6
    assert second.run() == pytest.approx(final, nan_ok=True)
    assert torch.equal(weights_of(second), weights_of(whole))
    a, b = (rows(tmp_path / name / "curves.csv") for name in ("whole", "parts"))
    for x, y in zip(a, b, strict=True):
        x.pop("speed"), y.pop("speed")
        assert x == y
    record = (tmp_path / "parts/record.md").read_text()
    assert "stopped" in record and "went on" in record and "Final numbers" in record


def rows(path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def first_row(path) -> dict:
    return rows(path)[0]


def without_speed(path) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "speed"} for row in rows(path)]


def test_going_back_to_a_backup(tmp_path, games):
    """It gives what never stopping gives, and nothing of the abandoned stretch stays in place."""
    whole, folder = tmp_path / "whole", tmp_path / "run"
    final = make(whole, games, keep_every=3).run()
    pace = StopAt(folder, 8)
    first = pace.trainer = make(folder, games, keep_every=3, pace=pace)
    assert first.run() is None
    # The abandoned stretch differs, as it would after a change, and got to its end.
    for name in ("weights-0000006.pt", "state-0000006.pt", "weights-0000099.pt"):
        (folder / name).write_bytes(b"abandoned")
    (folder / "final-games.csv").write_text("game,step\ng0,99\n")

    shutil.copy(folder / "state-0000003.pt", folder / "state.pt")
    again = make(folder, games, keep_every=3)
    assert again.step == 3
    late = {"weights-0000006.pt", "state-0000006.pt", "weights-0000099.pt", "final-games.csv"}
    assert {file.name for file in (folder / "abandoned").iterdir()} == late
    assert not any((folder / name).exists() for name in late)
    assert (folder / "weights-0000003.pt").exists() and (folder / "state-0000003.pt").exists()
    assert "moved to abandoned/" in again.record.file.read_text()

    assert again.run() == pytest.approx(final, nan_ok=True)
    assert without_speed(folder / "curves.csv") == without_speed(whole / "curves.csv")
    assert rows(folder / "final-games.csv") == rows(whole / "final-games.csv")
    kept = sorted(file.name for file in whole.glob("weights-*.pt"))
    assert len(kept) > 3 and kept == sorted(file.name for file in folder.glob("weights-*.pt"))
    for name in kept:
        a, b = (Model.load(at / name, again.layout, synthetic.table()) for at in (whole, folder))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            assert torch.equal(x, y)


def test_stale_weights_of_the_same_step_are_replaced(tmp_path, games):
    folder = tmp_path / "run"
    pace = StopAt(folder, 3)
    first = pace.trainer = make(folder, games, pace=pace)
    first.run()
    (folder / "weights-0000003.pt").write_bytes(b"of another run")
    path = make(folder, games).keep()
    model = Model.load(path, first.layout, synthetic.table())
    assert torch.equal(model.act[-1].weight, first.model.act[-1].weight)


def test_a_run_from_before_the_new_files_goes_on(tmp_path, games):
    """Its curves get the columns they did not have, empty in the old rows."""
    folder = tmp_path / "run"
    pace = StopAt(folder, 6)
    first = pace.trainer = make(folder, games, pace=pace)
    first.run()
    curves, new = folder / "curves.csv", ("loss", "loss_floor")
    old = [{k: v for k, v in row.items() if k not in new} for row in rows(curves)]
    with curves.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(old[0]))
        writer.writeheader()
        writer.writerows(old)
    assert make(folder, games).run() is not None
    after = rows(curves)
    assert len(after) > len(old)
    for a, b in zip(after, old, strict=False):
        assert a == {**b, "loss": "", "loss_floor": ""}
    for row in after[len(old) :]:
        assert None not in row and float(row["loss"]) > float(row["loss_floor"])


def test_the_last_check_game_by_game(tmp_path, monkeypatch):
    """Several games in a batch, of other lengths and weights, one seat that does not count: the
    games' sums add up to the check's, and each is what a check of that game alone gives."""
    folder = tmp_path / "games"
    folder.mkdir()
    for i, weights in enumerate([(1.0, 0.5), (0.3, 1.0), (1.0, 0.0), (0.6, 0.6), (0.2, 1.0)]):
        synthetic.write_game(folder, f"g{i}", count=9 + 8 * i, seed=i, full=i % 2 == 0,
                             weights=weights, decks="ab" if i < 3 else "cd")  # fmt: skip
    trainer = make(tmp_path / "run", folder, check_share=0.0)
    listed = trainer.data.games
    seen, good = [], trainer_module.imitation_loss

    def watched(*arguments):
        loss, sums = good(*arguments)
        seen.append(sums)
        return loss, sums

    monkeypatch.setattr(trainer_module, "imitation_loss", watched)
    numbers = trainer.check(listed, "final")
    whole = dict(zip(imitation_module._SUMS, sum(seen).tolist(), strict=True))
    table = rows(tmp_path / "run/final-games.csv")
    assert [row["game"] for row in table] == [game.id for game in listed]
    assert [int(row["decisions"]) for row in table] == [18, 34, 25, 66, 82]
    for name in imitation_module.GAME_SUMS:
        assert sum(float(row[name]) for row in table) == pytest.approx(whole[name], rel=1e-5)
    losses = [float(row["loss"]) * float(row["can"]) for row in table]
    assert sum(losses) / whole["can"] == pytest.approx(numbers["loss"], rel=1e-5)
    for game, row in zip(listed, table, strict=True):
        alone = trainer.check([game], "check")
        assert float(row["loss"]) == pytest.approx(alone["loss"], rel=1e-4)


def test_a_change_needs_a_reason_and_some_are_refused(tmp_path, games):
    pace = StopAt(tmp_path / "run", 2)
    first = pace.trainer = make(tmp_path / "run", games, pace=pace)
    first.run()
    with pytest.raises(ValueError, match="say why"):
        make(tmp_path / "run", games, learning_rate=1e-5)
    with pytest.raises(ValueError, match="cannot change its length"):
        make(tmp_path / "run", games, length=8, change="shorter")
    again = make(tmp_path / "run", games, learning_rate=1e-5, change="the loss jumps")
    assert again.rate() < 1e-5
    assert (
        "learning_rate from 0.0003 to 1e-05. Why: the loss jumps" in again.record.file.read_text()
    )


def test_steps_that_are_not_finite_are_skipped_and_end_the_run(tmp_path, games):
    trainer = make(tmp_path / "run", games, passes=50, length=4, accumulate=1)
    before = weights_of(trainer).clone()
    good, trainer._forward = trainer._forward, None

    def broken(*arguments):
        loss, sums, kept = good(*arguments)
        return loss * math.nan, sums, kept

    trainer._forward = broken
    with pytest.raises(trainer_module.NotFiniteError):
        trainer.run()
    assert trainer.skipped == 25 and torch.equal(weights_of(trainer), before)


def test_kept_weights_load_and_are_written_once(tmp_path, games):
    trainer = make(tmp_path / "run", games)
    path = trainer.keep()
    model = Model.load(path, trainer.layout, synthetic.table())
    assert torch.equal(model.act[-1].weight, trainer.model.act[-1].weight)
    before = path.stat().st_mtime_ns
    trainer.keep()
    assert path.stat().st_mtime_ns == before


# -- the computer ------------------------------------------------------------------------------


def test_a_hot_gpu_is_let_cool_in_the_middle_of_a_step(tmp_path, games):
    degrees = iter([60, 60, 89, 85, 82, *[80] * 1000])
    pace = Pace(tmp_path, Limits(free_gb=0), temperature=lambda: next(degrees),
                sleep=lambda seconds: None, look_every=0)  # fmt: skip
    trainer = make(tmp_path / "run", games, pace=pace)  # one reading; none before the first part
    trainer.train_step()  # one between its two parts
    assert trainer.coolings == 0
    trainer.train_step()  # here at 89, until 82
    assert trainer.coolings == 1 and trainer.cooling_seconds > 0 and next(degrees) == 80


def test_a_pause_saves_first_and_a_stop_file_ends_it(tmp_path, games):
    folder = tmp_path / "run"
    folder.mkdir()
    naps = []

    def sleep(seconds):
        naps.append((folder / "state.pt").exists())
        assert "idle (pause file)" in (folder / "status.txt").read_text()
        (folder / "pause").unlink()
        (folder / "stop").touch()

    pace = Pace(folder, Limits(hot_c=None, free_gb=0), sleep=sleep, look_every=0)
    trainer = make(folder, games, pace=pace)
    trainer._saved_at -= 120
    (folder / "pause").touch()
    assert trainer.run() is None and naps == [True] and trainer.paused_seconds > 0
    assert not (folder / "stop").exists()  # the same command goes on
    assert "stopped (stop file)" in (folder / "status.txt").read_text()
    assert make(folder, games).run() is not None
