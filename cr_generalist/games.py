"""The file format of a recorded game: one compressed ``.npz`` for both seats.

Written whole under a temporary name and then renamed, so a file named ``<game id>.npz`` is always
complete. For each seat ``s`` in 0, 1, over its ``T`` decisions:

==================  ==================  =========================================================
``obs_s``           int32 (T, ints)     crforge's schema 4 observation, exactly as the seat saw it
``mask_s``          uint8 (T, bytes)    the action mask, packed with ``numpy.packbits``
``action_s``        int32 (T,)          the crforge action the teacher chose
``probs_kind_s``    uint8 (T,)          0: no probabilities kept, 1: the teacher's full ones
``p_act_s``         float16 (T,)        chance of acting rather than waiting
``p_option_s``      float16 (T, 6)      over the 4 hand cards and 2 abilities, given acting
``p_tile_s``        float16 (T, 576)    over the tiles, for the card played (0 when none was)
==================  ==================  =========================================================

The last three are there only for a teacher that gives its probabilities. They are the teacher's
own at its author's temperature, before any randomness added for messier positions. ``meta`` is a
JSON text: see :func:`cr_generalist.generate.describe`.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .layout import Layout

FORMAT_VERSION = 1
NO_PROBABILITIES, FULL_PROBABILITIES = 0, 1
END_BYTES = 1 << 16
"""of a file, enough for the description, which is about 20,000, and the list of its arrays"""


@dataclass
class SeatGame:
    """One seat's decisions."""

    observations: np.ndarray
    masks: np.ndarray
    """bool (T, actions), unpacked"""
    actions: np.ndarray
    probs_kind: np.ndarray
    p_act: np.ndarray | None = None
    p_option: np.ndarray | None = None
    p_tile: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.actions)


@dataclass
class RecordedGame:
    seats: tuple[SeatGame, SeatGame]
    meta: dict[str, Any]

    @property
    def layout(self) -> Layout:
        return Layout(self.meta["layout"])


def layout_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """The part of crforge's metadata export that is needed to read observations, which
    :class:`~cr_generalist.layout.Layout` takes as it takes the whole."""
    fields = metadata.get("fields") or {}
    rows = fields.get("rows") or {}
    kept = {key: metadata[key] for key in ("schema", "vocabulary", "config") if key in metadata}
    kept["fields"] = {
        "enums": fields.get("enums") or {},
        "rows": {name: rows[name] for name in ("hit_speed_ms", "bar_rule") if name in rows},
    }
    return kept


def write_game(folder: str | Path, game: RecordedGame) -> Path:
    arrays: dict[str, np.ndarray] = {}
    for s, seat in enumerate(game.seats):
        arrays[f"obs_{s}"] = np.asarray(seat.observations, np.int32)
        arrays[f"mask_{s}"] = np.packbits(np.asarray(seat.masks, bool), axis=-1)
        arrays[f"action_{s}"] = np.asarray(seat.actions, np.int32)
        arrays[f"probs_kind_{s}"] = np.asarray(seat.probs_kind, np.uint8)
        for name in ("p_act", "p_option", "p_tile"):
            value = getattr(seat, name)
            if value is not None:
                arrays[f"{name}_{s}"] = np.asarray(value, np.float16)
    meta = {"format": FORMAT_VERSION, **game.meta}
    arrays["meta"] = np.array(json.dumps(meta))
    path = Path(folder) / f"{meta['id']}.npz"
    part = path.with_suffix(".part")
    try:
        with open(part, "wb") as file:
            np.savez_compressed(file, **arrays)
            file.flush()
            os.fsync(file.fileno())
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return path


def _meta(data) -> dict[str, Any]:
    meta = json.loads(str(data["meta"]))
    if meta["format"] != FORMAT_VERSION:
        raise ValueError(f"game format {meta['format']}, this package reads {FORMAT_VERSION}")
    return meta


def read_meta(path: str | Path) -> dict[str, Any]:
    """The description alone. It is the last thing in the file, so one short read has it."""
    with open(path, "rb", buffering=0) as file:
        file.seek(max(file.seek(0, os.SEEK_END) - END_BYTES, 0))
        end = file.read(END_BYTES)
    try:
        with zipfile.ZipFile(io.BytesIO(end)) as data:
            text = np.lib.format.read_array(io.BytesIO(data.read("meta.npy")), allow_pickle=False)
        return _meta({"meta": text})
    except (zipfile.BadZipFile, ValueError):  # a longer one
        with np.load(path, allow_pickle=False) as data:
            return _meta(data)


def read_about(path: str | Path) -> tuple[dict[str, Any], list[np.ndarray]]:
    """The description and each seat's ``probs_kind``, in one opening of the file."""
    with np.load(path, allow_pickle=False) as data:
        return _meta(data), [data[f"probs_kind_{s}"] for s in (0, 1)]


def read_game(path: str | Path) -> RecordedGame:
    with np.load(path, allow_pickle=False) as data:
        meta = _meta(data)
        count = int(meta["layout"]["schema"]["actions"])
        seats = []
        for s in (0, 1):
            masks = np.unpackbits(data[f"mask_{s}"], axis=-1, count=count).astype(bool)
            optional = {
                name: data[f"{name}_{s}"] if f"{name}_{s}" in data else None
                for name in ("p_act", "p_option", "p_tile")
            }
            seats.append(
                SeatGame(
                    data[f"obs_{s}"], masks, data[f"action_{s}"], data[f"probs_kind_{s}"],
                    **optional,
                )
            )  # fmt: skip
    return RecordedGame(tuple(seats), meta)


def game_files(folder: str | Path) -> Iterator[Path]:
    yield from sorted(Path(folder).glob("*.npz"))


def problems(game: RecordedGame) -> list[str]:
    """What is wrong with a recorded game; an empty list for one fit to learn from."""
    found = []
    layout = game.layout
    lengths = {len(seat) for seat in game.seats}
    if len(lengths) != 1 or 0 in lengths:
        found.append(f"seats of {sorted(lengths)} decisions")
    for s, seat in enumerate(game.seats):
        t = len(seat)
        if seat.observations.shape != (t, layout.seat_ints) or seat.masks.shape != (
            t,
            layout.actions,
        ):
            found.append(f"seat {s}: arrays of the wrong shape")
            continue
        ok = (seat.actions >= 0) & (seat.actions < layout.actions)
        legal = seat.masks[np.arange(t), np.where(ok, seat.actions, 0)] & ok
        if not legal.all():
            found.append(f"seat {s}: {int((~legal).sum())} actions closed in the mask")
        if (seat.observations[:, layout.one("seat")] != s).any():
            found.append(f"seat {s}: another seat's observations")
        full = seat.probs_kind == FULL_PROBABILITIES
        if full.any():
            if seat.p_act is None or seat.p_option is None or seat.p_tile is None:
                found.append(f"seat {s}: probabilities are said to be full but are missing")
                continue
            acted = full & (seat.actions != 0)
            card = acted & (seat.actions < layout.first_ability)
            sums = [p.astype(np.float64).sum(-1) for p in (seat.p_option, seat.p_tile)]
            values = np.concatenate([seat.p_act, seat.p_option.ravel(), seat.p_tile.ravel()])
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                found.append(f"seat {s}: probabilities outside 0 to 1")
            elif (abs(sums[0][acted] - 1) > 0.02).any() or (abs(sums[1][card] - 1) > 0.05).any():
                found.append(f"seat {s}: probabilities that do not add up to 1")
            elif (seat.p_act[acted] <= 0).any():
                found.append(f"seat {s}: acted where the teacher never would")
    return found
