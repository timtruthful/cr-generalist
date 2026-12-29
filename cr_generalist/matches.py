"""Win rates: our network against one opponent at a time, as docs/adr/0015 asks.

A pair is one battle played twice, from the same seed, with the same decks in the same seats and the
two players changed over. So neither a deck's advantage nor a seat's counts. The decks and seeds
are those of the generator's schedule and the same for every opponent and all weights.

Only a description of each game is kept, never its observations, so nothing here can be trained on.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import fmean
from typing import Any

from .games import RecordedGame
from .generate import Config, Generator, _write_text
from .report import players, points, table
from .schedule import Mix, ScheduledGame
from .teachers import TeacherEntry

NETWORK = "network"
"""the name our network plays under"""
RESOURCES = ("device", "batch", "threads", "card_table")
"""an adapter's settings that say how it is run, not how it plays"""
INACTIVE = 2.0
"""an opponent that plays fewer cards a minute than this in a game hardly took part"""


def rule_name(temperature: float, act_temperature: float) -> str:
    if temperature == act_temperature == 0:
        return "most-likely"
    return f"t{temperature:g}" + (f"-act{act_temperature:g}" if act_temperature != 1 else "")


def match_config(
    config: Config,
    opponent: str,
    weights: str | Path,
    card_table: str | Path,
    pairs: int,
    temperature: float = 1.0,
    act_temperature: float = 1.0,
    **settings,
) -> Config:
    """``config`` made into a match of ``weights`` against the one of its teachers named
    ``opponent``, in a folder of its own below the config's. ``settings`` go to the player."""
    weights = Path(weights).resolve()
    found = [entry for entry in config.teachers if entry.name == opponent]
    if not found:
        names = ", ".join(entry.name for entry in config.teachers)
        raise ValueError(f"the config has no {opponent}, it has {names}")
    if opponent == NETWORK:
        raise ValueError(f"an opponent cannot be called {NETWORK}")
    ours = TeacherEntry(
        NETWORK, "cr_generalist.player:make", weights, temperature, True, "ours",
        args={"act_temperature": act_temperature, "card_table": str(card_table), **settings},
    )  # fmt: skip
    # Ratings would decide who plays what, and here everyone plays everything.
    entries = tuple(replace(entry, rating=0.0, ratings={}) for entry in (ours, *found))
    name = f"{weights.stem}-{ours.weights_sha256()[:8]}-{rule_name(temperature, act_temperature)}"
    return replace(
        config, games=2 * pairs, teachers=entries, mix=Mix(swapped=0, more_random=0),
        output=config.output / opponent / name,
    )  # fmt: skip


class Matches(Generator):
    HELD_OUT = True
    SUFFIX = ".json"

    def _games(self) -> list[ScheduledGame]:
        a, b = self.entries
        return [
            replace(game, id=f"{game.id}-{k}", index=2 * game.index + k, teachers=teachers)
            for game in self.schedule.games(self.config.games // 2)
            for k, teachers in enumerate(((a, b), (b, a)))
        ]

    def _manifest(self) -> dict[str, Any]:
        settings = {
            name: {"open": e.open, **{k: v for k, v in e.args.items() if k not in RESOURCES}}
            for name, e in self.entries.items()
        }
        card_table = Path(self.entries[NETWORK].args["card_table"]).read_bytes()
        return {
            **super()._manifest(),
            "players": settings,
            "card_table_sha256": hashlib.sha256(card_table).hexdigest(),
        }

    @staticmethod
    def write(folder: Path, game: RecordedGame) -> Path:
        path = folder / f"{game.meta['id']}.json"
        kept = {key: value for key, value in game.meta.items() if key != "layout"}
        _write_text(path, json.dumps(kept))
        return path


def interval(scores: Sequence[float]) -> tuple[float, float]:
    """The 95% interval of the mean of the pairs' scores, each from 0 to 1.

    It is Wilson's, which stays within 0 and 1 and says something even when every game was lost.
    How much a pair tells, against one game that is won or lost, is measured on the pairs:
    ``spread`` is 1 if both games always end alike and a half if they have nothing to do with each
    other. A few pairs say little about that, so four pairs' worth of a half are added. Near 0 and
    1 it cannot be under a half, as nothing is left to cancel out."""
    n, mean, z = len(scores), fmean(scores), 1.96
    most = mean * (1 - mean)
    seen = sum((x - mean) ** 2 for x in scores) / most if most > 0 else 0.0
    side = min(mean, 1 - mean)
    spread = max((seen + 4 * 0.5) / (n - 1 + 4), (0.5 - side) / (1 - side))
    games = n / spread
    middle = mean + z * z / (2 * games)
    reach = z * math.sqrt(most / games + (z / (2 * games)) ** 2)
    whole = 1 + z * z / games
    return max((middle - reach) / whole, 0.0), min((middle + reach) / whole, 1.0)


@dataclass(frozen=True)
class Result:
    """Of the pairs of which both games were played."""

    games: list[dict[str, Any]]
    pairs: list[float]
    """our score in each"""
    alone: int
    """games left out, as the other of their pair is missing"""

    @staticmethod
    def read(folder: str | Path) -> Result:
        by_pair = defaultdict(list)
        for path in sorted(Path(folder).glob("*-[01].json")):
            by_pair[path.stem[:-2]].append(json.loads(path.read_text(encoding="utf-8")))
        whole = [pair for pair in by_pair.values() if len(pair) == 2]
        return Result(
            [game for pair in whole for game in pair],
            [fmean(points(game, our_seat(game)) for game in pair) for pair in whole],
            sum(len(pair) == 1 for pair in by_pair.values()),
        )

    def count(self, score: float) -> int:
        """The games that were won (1), drawn (0.5) or lost (0)."""
        return sum(points(game, our_seat(game)) == score for game in self.games)

    @property
    def score(self) -> float:
        """A draw is half a win."""
        return fmean(self.pairs)


def our_seat(game: Mapping[str, Any]) -> int:
    return [seat["teacher"] for seat in game["seats"]].index(NETWORK)


def describe(result: Result) -> str:
    """The text of a match."""
    if not result.pairs:
        return "no pair of games yet"
    low, high = interval(result.pairs)
    lines = [
        f"score {result.score:.1%} (95%: {low:.1%} to {high:.1%}, over {len(result.pairs)} pairs); "
        f"{len(result.games)} games: {result.count(1)} won, {result.count(0.5)} drawn, "
        f"{result.count(0)} lost"
    ]
    if result.alone:
        lines.append(f"left out: {result.alone} games without the other of their pair")
    lines += ["", *players(result.games)]
    lines += ["", "a game, and the opponent's part in it"]
    ours, theirs, decks = [], [], defaultdict(list)
    for game in result.games:
        s = our_seat(game)
        ours.append(game["seats"][s])
        theirs.append(sum(game["seats"][1 - s]["plays"].values()) / (game["end_tick"] / 1200))
        decks[game["seats"][s]["base_deck"]].append(points(game, s))
    lines += [
        f"  elixir wasted at a full bar: {fmean(seat['wasted_elixir'] for seat in ours):.1f}",
        f"  minutes: {fmean(game['end_tick'] for game in result.games) / 1200:.1f}",
        f"  the opponent played {fmean(theirs):.1f} cards a minute; under {INACTIVE:g} in "
        f"{sum(rate < INACTIVE for rate in theirs)} games",
    ]
    lines += ["", "our score with each deck, the worst first"]
    lines += table(
        ["", "games", "score"],
        [[deck, len(own), f"{fmean(own):.1%}"]
         for deck, own in sorted(decks.items(), key=lambda item: (fmean(item[1]), item[0]))],
    )  # fmt: skip
    return "\n".join(lines)
