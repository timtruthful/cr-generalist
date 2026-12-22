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
    pace = world.pace(tmp_path)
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
