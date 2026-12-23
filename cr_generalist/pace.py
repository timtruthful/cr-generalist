"""Keeping a long run out of the laptop's way: stop, pause, heat, load and disk.

Files in the run's folder steer it from outside: ``stop`` ends the run cleanly and ``pause`` makes
it idle until the file is removed. Ctrl-C and a kill signal end it like ``stop`` does.

The GPU is held near a target temperature by short rests between steps, not by letting it swing
between two limits: a proportional-integral controller sets the share of the time that is worked.
Only a card that gets hotter all the same is stopped until it has cooled.
"""

from __future__ import annotations

import ctypes
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Limits:
    hot_c: float | None = 88.0
    """the GPU temperature that makes the run idle; None plays without looking"""
    cool_c: float = 82.0
    """the temperature it goes on at"""
    target_c: float | None = 84.0
    """the GPU temperature that rests between steps hold it at; None makes no such rests"""
    work_share: float = 1.0
    """the most of the time it works, the rest it sleeps: 0.5 halves the load and the speed"""
    nice: int = 10
    """how far it steps back for other programs, 0 to 19"""
    free_gb: float = 30.0
    """free disk space it stops at"""
    also_watch: Sequence[str] = ()
    """other folders whose disk must keep that much free, such as the one a virtual disk is on"""

    def __post_init__(self):
        if not 0 < self.work_share <= 1:
            raise ValueError("work_share is above 0 and at most 1")
        if self.hot_c is not None and self.cool_c >= self.hot_c:
            raise ValueError("cool_c must be below hot_c")
        if None not in (self.hot_c, self.target_c) and self.target_c >= self.hot_c:
            raise ValueError("target_c must be below hot_c")


def _driver() -> tuple | None:
    """NVIDIA's management library and its GPUs, None where it cannot be used."""
    global _library
    if _library is False:
        _library = None
        try:
            nvml, count = ctypes.CDLL("libnvidia-ml.so.1"), ctypes.c_uint()
            if nvml.nvmlInit_v2() == 0 and nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) == 0:
                gpus = [ctypes.c_void_p() for _ in range(count.value)]
                found = [nvml.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(gpu))
                         for i, gpu in enumerate(gpus)]  # fmt: skip
                if gpus and not any(found):
                    _library = nvml, gpus
        except (OSError, AttributeError):
            pass
    return _library


_library: tuple | None | bool = False


def gpu_temperature() -> float | None:
    """The hottest GPU's temperature, None where the driver gives none. Asked of the driver itself:
    starting nvidia-smi takes a tenth of a second, which a run would lose every two seconds."""
    if (driver := _driver()) is not None:
        nvml, gpus = driver
        degrees = [ctypes.c_uint() for _ in gpus]
        if not any(nvml.nvmlDeviceGetTemperature(gpu, 0, ctypes.byref(into))
                   for gpu, into in zip(gpus, degrees, strict=True)):  # fmt: skip
            return float(max(into.value for into in degrees))
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout  # fmt: skip
        return max(float(line) for line in out.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Thermostat:
    """The share of the time to work that settles a GPU at a temperature."""

    LEAST = 0.15
    PER_DEGREE = 0.04
    """what each degree off the target changes at once"""
    PER_DEGREE_SECOND = 0.0015
    """what it changes for every second it lasts"""

    def __init__(self, target: float, most: float = 1.0):
        self.target, self.most, self.least = target, most, min(self.LEAST, most)
        # Below full speed, so that it eases off on the way up, some degrees before the target.
        self._base = 0.75 * most
        self.share = most

    def read(self, degrees: float, seconds: float) -> float:
        """The share after a reading, ``seconds`` after the one before."""
        off = self.target - degrees
        wanted = self._base + self.PER_DEGREE * off
        # At a bound, being off further must not pile up: it would take as long to undo.
        if not (wanted > self.most and off > 0) and not (wanted < self.least and off < 0):
            self._base += self.PER_DEGREE_SECOND * off * min(seconds, 10.0)
            self._base = min(max(self._base, self.least), self.most)
        self.share = min(max(self._base + self.PER_DEGREE * off, self.least), self.most)
        return self.share


class Pace:
    """Ask :meth:`wait` between decisions: it sleeps as long as needed and says when to stop."""

    def __init__(
        self,
        folder: str | Path,
        limits: Limits,
        *,
        temperature: Callable[[], float | None] = gpu_temperature,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        look_every: float = 2.0,
    ):
        self.folder, self.limits, self.look_every = Path(folder), limits, look_every
        self._temperature, self._clock, self._sleep = temperature, clock, sleep
        self.reason: str | None = None
        """why the run stops, once it does"""
        self.idle: str | None = None
        """why it idles, while it does"""
        self.idle_seconds = 0.0
        self.rest_seconds = 0.0
        """slept between steps, which is not idling"""
        self.degrees: float | None = None
        self.share = limits.work_share
        """of the time, what is worked now"""
        self._thermostat = None
        if limits.hot_c is not None and limits.target_c is not None:
            self._thermostat = Thermostat(limits.target_c, limits.work_share)
        self._hot = False
        self._looked = float("-inf")
        self._woke = clock()
        if limits.hot_c is not None and temperature() is None:
            raise RuntimeError(
                "no GPU temperature from the driver or nvidia-smi: the run could overheat unseen. "
                "Set hot_c to false in [limits] to play without watching it"
            )

    def catch_signals(self) -> None:
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(number, lambda number, _: self.stop(signal.Signals(number).name))

    def stop(self, reason: str) -> None:
        self.reason = self.reason or reason

    def _look(self) -> None:
        if (self.folder / "stop").exists():
            self.stop("stop file")
        for place in (self.folder, *map(Path, self.limits.also_watch)):
            free = shutil.disk_usage(place).free / 1e9
            if free < self.limits.free_gb:
                self.stop(f"{free:.1f} GB free at {place}, under {self.limits.free_gb:g}")
        self.idle = "pause file" if (self.folder / "pause").exists() else None
        if self.limits.hot_c is not None:
            self.degrees = self._temperature()
            if self.degrees is None:
                self.idle = self.idle or "no GPU temperature"
            else:
                limit = self.limits.cool_c if self._hot else self.limits.hot_c
                self._hot = self.degrees > limit if self._hot else self.degrees >= limit
                if self._hot:
                    self.idle = self.idle or f"GPU at {self.degrees:.0f} C"
                if self._thermostat is not None and not self.idle:
                    since = self._clock() - self._looked
                    self.share = self._thermostat.read(self.degrees, since)
        self._looked = self._clock()

    def wait(self, tell: Callable[[], None] = lambda: None) -> bool:
        """Sleeps while the run should idle (calling ``tell`` now and then) and for its share of
        rest. True to go on, False to stop."""
        stopped = self._clock()
        worked, idled = stopped - self._woke, False
        # Looked at before the rest: the end of a piece of work is when the card is hottest.
        if stopped - self._looked >= self.look_every:
            self._look()
            since = self._clock()
            while self.idle and not self.reason:
                idled = True
                tell()
                self._sleep(1.0 if self.idle == "pause file" else self.look_every)
                self._look()
            self.idle_seconds += self._clock() - since
        if self.share < 1 and not idled and not self.reason:
            # The card rested while it was being looked at too.
            rest = min(worked * (1 / self.share - 1), 5.0) - (self._clock() - stopped)
            if rest > 0:
                self._sleep(rest)
            self.rest_seconds += self._clock() - stopped
        self._woke = self._clock()
        return self.reason is None

    def close(self) -> None:
        """Removes a stop file that was obeyed, so the same command goes on next time."""
        (self.folder / "stop").unlink(missing_ok=True)
