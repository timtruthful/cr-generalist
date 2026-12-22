"""Keeping a long run out of the laptop's way: stop, pause, heat, load and disk.

Files in the run's folder steer it from outside: ``stop`` ends the run cleanly and ``pause`` makes
it idle until the file is removed. Ctrl-C and a kill signal end it like ``stop`` does.
"""

from __future__ import annotations

import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Limits:
    hot_c: float | None = 85.0
    """the GPU temperature that makes the run idle; None plays without looking"""
    cool_c: float = 75.0
    """the temperature it goes on at"""
    work_share: float = 1.0
    """the share of the time it works, the rest it sleeps: 0.5 halves the load and the speed"""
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


def gpu_temperature() -> float | None:
    """The hottest GPU's temperature, None where nvidia-smi gives none."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout  # fmt: skip
        return max(float(line) for line in out.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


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
        look_every: float = 5.0,
    ):
        self.folder, self.limits, self.look_every = Path(folder), limits, look_every
        self._temperature, self._clock, self._sleep = temperature, clock, sleep
        self.reason: str | None = None
        """why the run stops, once it does"""
        self.idle: str | None = None
        """why it idles, while it does"""
        self.idle_seconds = 0.0
        self.degrees: float | None = None
        self._hot = False
        self._looked = float("-inf")
        self._woke = clock()
        if limits.hot_c is not None and temperature() is None:
            raise RuntimeError(
                "no GPU temperature from nvidia-smi: the run could overheat unseen. Set hot_c to "
                "false in [limits] to play without watching it"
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
        self._looked = self._clock()

    def wait(self, tell: Callable[[], None] = lambda: None) -> bool:
        """Sleeps while the run should idle (calling ``tell`` now and then) and for its share of
        rest. True to go on, False to stop."""
        worked = self._clock() - self._woke
        if self.limits.work_share < 1:
            self._sleep(min(worked * (1 / self.limits.work_share - 1), 5.0))
        if self._clock() - self._looked >= self.look_every:
            self._look()
            since = self._clock()
            while self.idle and not self.reason:
                tell()
                self._sleep(1.0 if self.idle == "pause file" else self.look_every)
                self._look()
            self.idle_seconds += self._clock() - since
        self._woke = self._clock()
        return self.reason is None

    def close(self) -> None:
        """Removes a stop file that was obeyed, so the same command goes on next time."""
        (self.folder / "stop").unlink(missing_ok=True)
