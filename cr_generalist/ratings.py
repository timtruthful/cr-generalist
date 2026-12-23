"""Teachers' ratings corrected by the results of our own recorded games (docs/adr/0017).

The published rating of each teacher on each deck is the starting point. Added to it are a shift
for the teacher, a shift for the deck, the same for all teachers, and a deviation of the teacher
on that deck. A difference of two ratings gives the expected score as in chess: 400 points are ten
to one. Each part is pulled towards 0, as if drawn from a normal distribution around it, so a few
games change little. How wide the three distributions are is chosen by how well games left out are
predicted, and a width of 0 leaves the part out. A few games predict one another by luck, so a
wider one has to be better by more than a little in all; with thousands of games that is nothing.

Only games in which both teachers played at their author's temperature say how strong they are.
Decks with swapped cards count as the popular deck they were made from.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .loader import Game

WIDTHS = (0.0, 20.0, 40.0, 80.0)
"""rating points that each part may typically differ from 0 by"""
USUAL_WIDTH = 40.0
"""how wide a part is expected to be before any game is seen, itself drawn from a normal
distribution of this width around 0"""
FOLDS = 5
"""parts the games are split into, each predicted from the others"""
POINT = math.log(10) / 400


@dataclass(frozen=True)
class Corrected:
    ratings: dict[str, dict[str, float]]
    """``ratings[deck][teacher]``"""
    games: dict[str, dict[str, int]]
    """how many of the games fitted on the teacher played with that deck"""
    fitted: int
    """the games fitted on"""
    widths: Sequence[float]
    """of the shifts per teacher and per deck, and of the deviations; 0 for a part left out"""


class _Results:
    """The games that count, as pairs of cells; a cell is a teacher on a deck."""

    def __init__(self, games: Sequence[Game]):
        published: dict[tuple[str, str], float] = {}
        for game in games:
            if game.ratings is None:
                raise ValueError(f"{game.file} does not say its teachers' published ratings")
            for *cell, rating in zip(game.bases, game.teachers, game.ratings, strict=True):
                if published.setdefault(tuple(cell), rating) != rating:
                    raise ValueError(f"{game.file} gives {cell[1]} another rating on {cell[0]}")
        self.cells = sorted(published)
        self.published = np.array([published[cell] for cell in self.cells])
        place = {cell: i for i, cell in enumerate(self.cells)}
        counted = [g for g in games if g.normal and g.winner is not None]
        self.pairs = np.array(
            [[place[c] for c in zip(g.bases, g.teachers, strict=True)] for g in counted], int
        ).reshape(-1, 2)
        self.score = np.array([(1 + g.outcome(0)) / 2 for g in counted])
        # Which shifts and which deviation each cell has.
        decks, teachers = (sorted({cell[i] for cell in self.cells}) for i in (0, 1))
        self.parts = np.repeat([0, 1, 2], [len(teachers), len(decks), len(self.cells)])
        self.has = np.hstack([
            [[teacher == t for t in teachers] for _, teacher in self.cells],
            [[deck == d for d in decks] for deck, _ in self.cells],
            np.eye(len(self.cells)),
        ]).astype(float)  # fmt: skip

    def fit(self, widths: Sequence[float], which: np.ndarray) -> np.ndarray:
        """The corrected rating of each cell, from the games in ``which``."""
        width = np.array(widths)[self.parts]
        has = (self.has * width)[:, width > 0] * POINT
        count = len(self.cells)
        # Games between the same cells are taken together, so more games cost no more time.
        pair, where = np.unique(self.pairs[which] @ [count, 1], return_inverse=True)
        a, b = np.divmod(pair, count)
        played, won = np.bincount(where), np.bincount(where, self.score[which])
        found = np.zeros(has.shape[1])
        for _ in range(50 if len(found) and len(pair) else 0):  # Newton's method
            now = self.published * POINT + has @ found
            expected = 1 / (1 + np.exp(now[b] - now[a]))
            over = won - played * expected
            slope = np.bincount(a, over, count) - np.bincount(b, over, count)
            sure = np.bincount(pair, played * expected * (1 - expected), count**2)
            sure = sure.reshape(count, count)
            sure = sure + sure.T
            bend = has.T @ (np.diag(sure.sum(0)) - sure) @ has + np.eye(len(found))
            step = np.linalg.solve(bend, has.T @ slope - found)
            found += step
            if abs(step).max() < 1e-6:
                break
        return self.published + has @ found / POINT

    def loss(self, ratings: np.ndarray, which: np.ndarray) -> np.ndarray:
        """Minus the log-chance given to each game's result."""
        a, b = self.pairs[which].T
        ahead = (ratings[a] - ratings[b]) * POINT
        return np.logaddexp(0, ahead) - self.score[which] * ahead

    def folds(self, which: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """The games to fit on and those left out, for each part."""
        part = np.random.default_rng(0).permutation(len(which)) % FOLDS
        return [(which[part != k], which[part == k]) for k in range(FOLDS)]

    def choose(self, which: np.ndarray) -> tuple[float, float, float]:
        """The widths that predict games left out best, weighed against how unusual they are."""
        folds = self.folds(which)

        def left_out(widths) -> float:
            return sum(self.loss(self.fit(widths, kept), out).sum() for kept, out in folds)

        def unusual(widths) -> float:
            return sum((width / USUAL_WIDTH) ** 2 for width in widths) / 2

        return min(product(WIDTHS, repeat=3), key=lambda w: left_out(w) + unusual(w))


def correct(games: Sequence[Game]) -> Corrected:
    results = _Results(games)
    every = np.arange(len(results.score))
    widths = results.choose(every)
    ratings: dict[str, dict[str, float]] = {}
    counts: dict[str, dict[str, int]] = {}
    for i, rating in enumerate(results.fit(widths, every)):
        deck, teacher = results.cells[i]
        ratings.setdefault(deck, {})[teacher] = round(float(rating), 1)
        counts.setdefault(deck, {})[teacher] = int((results.pairs == i).any(1).sum())
    return Corrected(ratings, counts, len(every), list(widths))


def gain(games: Sequence[Game]) -> tuple[float, float, float]:
    """How well the published ratings predict games left out, how much better the corrected ones
    do, and the standard error of that: the mean of minus the log-chance given to the result, for
    which a coin has 0.693. The widths are chosen anew without the games left out."""
    results = _Results(games)
    folds = results.folds(np.arange(len(results.score)))
    before = np.concatenate([results.loss(results.published, out) for _, out in folds])
    after = np.concatenate(
        [results.loss(results.fit(results.choose(kept), kept), out) for kept, out in folds]
    )
    better = before - after
    return before.mean(), better.mean(), better.std() / math.sqrt(max(len(better), 1))
