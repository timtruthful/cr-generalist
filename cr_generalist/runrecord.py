"""The record of a training run (docs/adr/0007): how it was made, and everything done to it.

``record.md`` states the setting at the start and then only grows: starts, stops, changes with
their reasons, kept weights and final numbers, each with its time and step. Copy it to
``docs/runs/<run>.md``. The curves are in ``curves.csv``. Neither holds a path of the computer.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import subprocess
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path

import torch

from .pace import Pace


def commit() -> str:
    """The code's commit, and whether something was changed since."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(Path(__file__).resolve().parent), *arguments]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + (" with changes" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def hardware(device: torch.device) -> str:
    name = platform.processor() or platform.machine()
    if device.type == "cuda":
        memory = torch.cuda.get_device_properties(device).total_memory / 2**30
        name = f"{torch.cuda.get_device_name(device)} ({memory:.0f} GB)"
    return f"{name}, torch {torch.__version__}, {torch.get_num_threads()} CPU threads"


class RunRecord:
    def __init__(self, folder: Path, name: str):
        self.folder, self.name = folder, name
        self.file, self.curves = folder / "record.md", folder / "curves.csv"

    def begin(self, *, setting: dict, data: dict, facts: dict[str, str], teachers: str) -> None:
        lines = [f"# {self.name}", "", f"Started {_now()}.", ""]
        lines += [f"- {what}: {value}" for what, value in facts.items()]
        for title, values in (("Setting", setting), ("Data", data)):
            lines += ["", f"## {title}", "", "```json", json.dumps(values, indent=2), "```"]
        lines += ["", "## Teachers", "", teachers, "", "## Log", "", ""]
        self.file.write_text("\n".join(lines), encoding="utf-8")

    def log(self, step: int, seen: int, text: str) -> None:
        with self.file.open("a", encoding="utf-8") as file:
            file.write(f"- {_now()}, step {step:,} ({seen:,} decisions): {text}\n")

    def numbers(self, title: str, values: dict) -> None:
        rounded = {k: round(v, 4) if isinstance(v, float) else v for k, v in values.items()}
        with self.file.open("a", encoding="utf-8") as file:
            file.write(f"\n{title}:\n\n```json\n{json.dumps(rounded, indent=2)}\n```\n\n")

    def curve(self, row: dict) -> None:
        new = not self.curves.exists()
        with self.curves.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, list(row))
            if new:
                writer.writeheader()
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})

    def rewind(self, step: int) -> None:
        """Drops the curves' rows after a step: what a killed run wrote after its last checkpoint
        is about to be written again."""
        if not self.curves.exists():
            return
        with self.curves.open(encoding="utf-8", newline="") as file:
            head, *rows = file.read().splitlines()
        at = head.split(",").index("step")
        kept = [row for row in rows if row.count(",") == head.count(",")
                and int(row.split(",")[at]) <= step]  # fmt: skip
        replace_text(self.curves, "\n".join([head, *kept]) + "\n")


class StatusLine:
    """One line on where a run is, written about once a minute, and how fast it goes."""

    def __init__(self, file: Path, total: int, every: float = 60.0):
        self.file, self.total, self.every = file, total, every
        self._written = -float("inf")
        self._speeds: deque[tuple[float, int]] = deque(maxlen=200)

    def progress(self, seen: int, paused_seconds: float) -> None:
        self._speeds.append((time.monotonic() - paused_seconds, seen))

    def speed(self) -> float:
        """Decisions a second lately, with the rests and the cooling, without the pauses."""
        if len(self._speeds) < 2:
            return 0.0
        (first, a), (last, b) = self._speeds[0], self._speeds[-1]
        return (b - a) / max(last - first, 1e-9)

    def write(self, what: str, seen: int, pace: Pace, now: bool = False) -> None:
        if not now and time.monotonic() - self._written < self.every:
            return
        self._written, speed = time.monotonic(), self.speed()
        parts = [
            f"{datetime.now():%Y-%m-%d %H:%M:%S}", what,
            f"{seen:,}/{self.total:,} decisions ({seen / max(self.total, 1):.1%})",
            f"{speed:.0f} decisions/s",
            "GPU not read" if pace.degrees is None else f"GPU {pace.degrees:.0f} C",
            f"working {pace.share:.0%} of the time",
        ]  # fmt: skip
        if speed > 0 and seen < self.total:
            left = timedelta(seconds=(self.total - seen) / speed)
            end = datetime.now() + left
            hours = left.total_seconds() / 3600
            parts.append(f"{hours:.1f} h left, about {end:%Y-%m-%d %H:%M} if it runs through")
        replace_text(self.file, " | ".join(parts) + "\n")


def replace_text(path: Path, text: str) -> None:
    """Writes a file whole or not at all."""
    scratch = path.with_name(path.name + ".new")
    scratch.write_text(text, encoding="utf-8")
    os.replace(scratch, path)


def _now() -> str:
    return f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC"


def save_whole(what: dict, path: Path) -> None:
    """Writes a checkpoint so that a kill at any moment leaves the old one or the new one."""
    scratch = path.with_name(path.name + ".new")
    with scratch.open("wb") as file:
        torch.save(what, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(scratch, path)
