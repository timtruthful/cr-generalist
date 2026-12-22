"""Stopping, pausing and cooling down, with a made-up clock and thermometer."""

import pytest

from cr_generalist import pace as module
from cr_generalist.pace import Limits, Pace


class World:
    """Time passes only in ``sleep``; each nap may change something."""

    def __init__(self, degrees=60.0):
        self.now, self.degrees, self.naps, self.events = 0.0, degrees, [], {}

    def sleep(self, seconds):
        self.now += seconds
        self.naps.append(seconds)
        self.events.pop(len(self.naps), lambda: None)()

    def pace(self, folder, **limits):
        limits = Limits(**{"free_gb": 0, **limits})
        return Pace(folder, limits, temperature=lambda: self.degrees, clock=lambda: self.now,
                    sleep=self.sleep)  # fmt: skip


def test_goes_on_when_nothing_is_wrong(tmp_path):
    world = World()
    assert world.pace(tmp_path).wait() and not world.naps


def test_stop_file_ends_it_once(tmp_path):
    pace = World().pace(tmp_path)
    (tmp_path / "stop").touch()
    assert not pace.wait() and pace.reason == "stop file"
    pace.close()
    assert World().pace(tmp_path).wait()


def test_pause_file_idles_until_removed(tmp_path):
    world, told = World(), []
    pace = world.pace(tmp_path)
    (tmp_path / "pause").touch()
    world.events[4] = (tmp_path / "pause").unlink
    assert pace.wait(lambda: told.append(pace.idle))
    assert told == ["pause file"] * 4 and pace.idle is None and pace.idle_seconds == 4


def test_stop_works_while_paused(tmp_path):
    world = World()
    pace = world.pace(tmp_path)
    (tmp_path / "pause").touch()
    world.events[2] = lambda: pace.stop("SIGINT")
    assert not pace.wait() and pace.reason == "SIGINT"


def test_cools_down_to_the_lower_limit(tmp_path):
    world, seen = World(85.0), []
    pace = world.pace(tmp_path, hot_c=85.0, cool_c=75.0, target_c=None)
    for nap, degrees in ((1, 80.0), (2, 76.0), (3, 75.0)):
        world.events[nap] = lambda degrees=degrees: setattr(world, "degrees", degrees)
    assert pace.wait(lambda: seen.append(pace.degrees))
    assert seen == [85.0, 80.0, 76.0]
    world.degrees, world.now = 80.0, world.now + 10  # warm again, under the upper limit
    assert pace.wait() and len(seen) == 3


def test_idles_when_the_temperature_is_lost(tmp_path):
    world = World()
    pace = world.pace(tmp_path)
    world.degrees = None
    world.events[1] = lambda: setattr(world, "degrees", 60.0)
    assert pace.wait() and len(world.naps) == 1


def test_refuses_to_run_without_a_thermometer(tmp_path):
    with pytest.raises(RuntimeError, match="hot_c"):
        World(None).pace(tmp_path)
    assert World(None).pace(tmp_path, hot_c=None).wait()


def test_rests_for_its_share(tmp_path):
    world = World()
    pace = world.pace(tmp_path, work_share=0.25)
    pace.wait()
    world.now += 1.0
    pace.wait()
    assert world.naps[-1] == pytest.approx(3.0)


def test_stops_when_the_disk_fills(tmp_path, monkeypatch):
    usage = type("Usage", (), {"free": 29e9})
    monkeypatch.setattr(module.shutil, "disk_usage", lambda place: usage)
    pace = World().pace(tmp_path, free_gb=30)
    assert not pace.wait() and "29.0 GB free" in pace.reason


class Card(World):
    """A GPU: its chip warms and cools in seconds, the metal around it in minutes."""

    def __init__(self, room=35.0, chip=14.0, metal=48.0):
        super().__init__()
        self.room, self.gains = room, (chip, metal)
        self.warm = [0.0, 15.0]

    @property
    def degrees(self):
        return float(round(self.room + sum(self.warm)))  # it reads whole degrees

    @degrees.setter
    def degrees(self, value): ...

    def _pass(self, seconds, working):
        self.now += seconds
        for i, (gain, time) in enumerate(zip(self.gains, (3.0, 90.0), strict=True)):
            self.warm[i] += (gain * working - self.warm[i]) * min(seconds / time, 1.0)

    def sleep(self, seconds):
        self.naps.append(seconds)
        self._pass(seconds, 0.0)

    def run(self, pace, seconds, step=0.5):
        """Works at full power whenever allowed; the readings at the end of each step."""
        end, seen = self.now + seconds, []
        while self.now < end:
            self._pass(step, 1.0)
            seen.append(self.degrees)
            assert pace.wait()
        return seen


@pytest.mark.parametrize("room", [30.0, 38.0])
@pytest.mark.parametrize("step", [0.05, 1.2])
def test_settles_at_the_target_without_pausing(tmp_path, room, step):
    card = Card(room)
    pace = card.pace(tmp_path)
    warming = card.run(pace, 600, step)
    assert max(warming) < 88 and pace.idle_seconds == 0
    settled = card.run(pace, 600, step)
    assert abs(sum(settled) / len(settled) - 84) < 1.5
    assert max(settled) - min(settled) <= 4
    assert 0.5 < pace.share < 0.95 and max(card.naps) < 1.0


def test_a_cool_card_is_not_held_back(tmp_path):
    card = Card(room=15.0)
    pace = card.pace(tmp_path)
    card.run(pace, 300)
    assert pace.share == 1 and max(card.run(pace, 300)) < 80


def test_the_share_given_by_hand_stays_the_most(tmp_path):
    card = Card(room=15.0)
    pace = card.pace(tmp_path, work_share=0.4)
    card.run(pace, 300)
    assert pace.share == pytest.approx(0.4)


def test_a_card_too_hot_for_rests_is_paused(tmp_path):
    card = Card()
    pace = card.pace(tmp_path)
    card.run(pace, 300)
    card.room, seen = 60.0, []  # something covers the fan
    card._pass(10, 1.0)
    pace.wait(lambda: seen.append(card.degrees) or setattr(card, "room", 38.0))
    assert seen[0] >= 88 and card.degrees <= 82


def test_the_target_is_below_the_pause():
    with pytest.raises(ValueError, match="target_c"):
        Limits(target_c=88.0)
