"""Opening crforge from environment variables, for the scripts and tests that play battles.

- ``CRFORGE_INSTALL``: the env module's installed distribution (``env/build/install/env``)
- ``CRFORGE_TABLES``: the game-tables folder of a data version
- ``CRFORGE_PYTHON``: crforge's ``python`` folder, when its package is not installed
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

EVOLUTION, HERO = 1, 2


class CrforgeMissingError(RuntimeError):
    """crforge, its Python package or the game tables were not found."""


def _folder(variable: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise CrforgeMissingError(f"{variable} is not set")
    if not Path(value).is_dir():
        raise CrforgeMissingError(f"{variable} names no folder")
    return Path(value)


def open_battles(count: int, threads: int = 1, *, jvm_args=None, fields=False, **config):
    """A ``VectorBattle`` of Ladder battles; ``config`` goes to crforge's ``LadderConfig``, and
    ``fields`` asks for its field export."""
    if jvm_args is None:
        jvm_args = ["-Xmx700m", "-XX:+UseSerialGC", f"-XX:ActiveProcessorCount={threads}"]
    install, tables = _folder("CRFORGE_INSTALL"), _folder("CRFORGE_TABLES")
    if os.environ.get("CRFORGE_PYTHON"):
        sys.path.insert(0, str(_folder("CRFORGE_PYTHON")))
    try:
        from crforge_env import LadderConfig, VectorBattle
    except ImportError as error:
        raise CrforgeMissingError(f"crforge's Python package does not import: {error}") from None
    return VectorBattle(
        count,
        threads,
        install=install,
        tables=tables,
        config=LadderConfig(**config),
        jvm_args=list(jvm_args),
        fields=fields,
    )
