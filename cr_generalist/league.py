"""Who we play against, and the rules by which a PPO run goes on: when a version is promoted, when
the run goes back to one, and how the learning rate and exploration are steered (docs/adr/0018).

Nothing here touches the network. All of it reads only the results of the training games, and its
state is plain data that goes into the checkpoint.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .ppoconfig import PPOConfig

KINDS = ("itself", "best", "older", "bots")
STEPS = ("act", "card", "tile")


def bounds(score: float, games: float, z: float) -> tuple[float, float]:
    """Wilson's bounds of a share: with ``z`` 2.326, each is wrong once in a hundred times."""
    if not games:
        return 0.0, 1.0
    whole = 1 + z * z / games
    middle = score + z * z / (2 * games)
    reach = z * math.sqrt(score * (1 - score) / games + (z / (2 * games)) ** 2)
    return (middle - reach) / whole, (middle + reach) / whole


def mean(scores) -> float:
    return sum(scores) / len(scores) if scores else math.nan


@dataclass(frozen=True)
class Event:
    """Something the rules decided. ``text`` goes into the run's record."""

    kind: str
    """promoted, back, plateau, waiting or alarm"""
    text: str


class League:
    """The versions, the results against them and the bots, and what follows from these."""

    def __init__(self, config: PPOConfig, bots: tuple[str, ...]):
        if config.opponents.bots and not bots:
            raise ValueError("no bots are listed, but games are to be played against them")
        self.config, self.bots = config, bots
        rules, recent = config.rules, config.opponents.recent_games
        self.versions: list[dict[str, Any]] = []
        """number, file, decisions, score: those promoted, the starting weights first"""
        self.tower = config.reward.tower
        self.rate = config.learning.rate
        self.cut = 1.0
        """what the upper limit of the learning rate is multiplied by"""
        self.bonus = {step: getattr(config.explore, step) for step in STEPS}
        """for the entropy of each step of a move"""
        self.levels: dict[str, float] | None = None
        """the entropies in the warm-up, which the floors are a share of"""
        self.against_best: deque[float] = deque(maxlen=rules.newest_games)
        """scores against the best since the last promotion or return"""
        self.against_older: dict[int, deque[float]] = {}
        self.against_bots = {name: deque(maxlen=recent) for name in bots}
        self.games_against: dict[str, int] = {}
        """of each kind, bot and version, over the whole run"""
        self.mark = 0
        """the decisions at the last promotion or plateau"""
        self.plateau_cuts = 0
        self.returns = 0
        """returns to the best since the last promotion"""
        self.started = dict.fromkeys(KINDS, 0)
        self._older: list[int] = [0, 0]  # the version now drawn, and its games left

    # -- the state ---------------------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        plain = {name: getattr(self, name) for name in (
            "versions", "tower", "rate", "cut", "bonus", "levels", "games_against", "mark",
            "plateau_cuts", "returns", "started")}  # fmt: skip
        return plain | {
            "against_best": list(self.against_best),
            "against_older": {str(k): list(v) for k, v in self.against_older.items()},
            "against_bots": {k: list(v) for k, v in self.against_bots.items()},
        }

    def load(self, state: dict[str, Any]) -> None:
        state = dict(state)
        self.against_best.extend(state.pop("against_best"))
        self.against_older = {int(k): self._recent(v)
                              for k, v in state.pop("against_older").items()}  # fmt: skip
        for name, scores in state.pop("against_bots").items():
            if name in self.against_bots:  # one no longer listed is forgotten
                self.against_bots[name].extend(scores)
        for name, value in state.items():
            setattr(self, name, value)

    def _recent(self, scores=()) -> deque[float]:
        return deque(scores, maxlen=self.config.opponents.recent_games)

    # -- opponents ---------------------------------------------------------------------------

    @property
    def best(self) -> dict[str, Any]:
        return self.versions[-1]

    def bot_weights(self) -> dict[str, float]:
        """Most games go where we win some and lose some. A bot not met yet counts as even."""
        least = self.config.opponents.least_weight
        weights = {}
        for name, scores in self.against_bots.items():
            w = (sum(scores) + 1) / (len(scores) + 2)
            weights[name] = max(w * (1 - w), least)
        total = sum(weights.values())
        return {name: weight / total for name, weight in weights.items()}

    def next(self, rng: np.random.Generator) -> tuple[str, str | int | None]:
        """The next game's opponent: its kind, and the bot's name or the version's number. The
        kind furthest below its share of the games is next."""
        shares = self.config.opponents.shares()
        total = sum(self.started.values()) + 1
        kind = max(KINDS, key=lambda k: shares[k] * total - self.started[k])
        self.started[kind] += 1
        if kind == "bots":
            weights = self.bot_weights()
            return kind, list(weights)[rng.choice(len(weights), p=list(weights.values()))]
        if kind == "best":
            return kind, self.best["number"]
        if kind == "older":
            older = [v["number"] for v in self.versions[:-1]] or [self.best["number"]]
            if self._older[1] <= 0 or self._older[0] not in older:
                self._older = [int(rng.choice(older)), self.config.opponents.older_turn]
            self._older[1] -= 1
            return kind, self._older[0]
        return kind, None

    def record(self, kind: str, who: str | int | None, score: float, *, counts: bool) -> None:
        """Our score in a finished game: 1, 0.5 or 0. One against the best only ``counts`` if it
        began after the last promotion or return and outside the warm-up."""
        name = kind if kind == "itself" else f"{kind}:{who}"
        self.games_against[name] = self.games_against.get(name, 0) + 1
        if kind == "bots":
            self.against_bots[who].append(score)
        elif kind == "best" and counts and who == self.best["number"]:
            self.against_best.append(score)
        elif kind == "older":
            self.against_older.setdefault(who, self._recent()).append(score)

    # -- the rules ---------------------------------------------------------------------------

    def ready(self) -> bool:
        """Whether the latest has beaten the best clearly enough to take its place."""
        r, scores = self.config.rules, self.against_best
        if len(scores) < r.promote_games:
            return False
        return bounds(mean(scores), len(scores), r.promote_z)[0] > 0.5

    def lost_it(self) -> bool:
        """Whether the latest is clearly worse than the best."""
        r = self.config.rules
        scores = list(self.against_best)[-r.back_games :]
        if len(scores) < r.back_games:
            return False
        return bounds(mean(scores), len(scores), r.back_z)[1] < r.back_below

    def add(self, file: str, decisions: int, text: str = "") -> dict[str, Any]:
        """A new best version."""
        self.versions.append({"number": len(self.versions), "file": file,
                              "decisions": decisions, "about": text})  # fmt: skip
        self.against_best.clear()
        self.mark, self.returns = decisions, 0
        return self.best

    def settle(self, file: str, decisions: int) -> None:
        """The end of the warm-up: the first version is now the one whose value has learned, and
        the rules count from here."""
        self.versions[0] |= {"file": file, "decisions": decisions}
        self.mark = decisions

    def promoted(self, file: str, decisions: int) -> Event:
        """The latest becomes the best and the tower bonus fades. Nothing else changes."""
        r, scores = self.config.reward, self.against_best
        low, _ = bounds(mean(scores), len(scores), self.config.rules.promote_z)
        text = f"{mean(scores):.1%} against version {self.best['number']} in {len(scores)} games "
        text += f"(lower bound {low:.1%})"
        if bots := ", ".join(f"{k} {mean(s):.0%}" for k, s in self.against_bots.items() if s):
            text += f"; against the bots: {bots}"
        before, self.tower = self.tower, self.tower * r.fade
        if 3 * self.tower < r.least:
            self.tower = 0.0
        best = self.add(file, decisions, text)
        return Event("promoted", f"**promoted** version {best['number']} ({file}): {text}. Tower "
                     f"bonus from {before:.4g} to {self.tower:.4g} a tower")  # fmt: skip

    def go_back(self, why: str) -> Event:
        """The run returns to the best at a lower rate, which a promotion in between allows again:
        otherwise the second time it stops."""
        self.returns += 1
        self.against_best.clear()
        if self.returns > 1:
            return Event("alarm", f"**stopped** for the second time without a promotion in "
                         f"between: {why}. The weights are those of version "
                         f"{self.best['number']}")  # fmt: skip
        self.cut *= self.config.rules.back_cut
        self._move_rate(self.config.rules.back_cut)
        return Event("back", f"**went back** to version {self.best['number']}: {why}. "
                     f"Rate now {self.rate:.3g}")  # fmt: skip

    def why_back(self) -> str:
        scores = list(self.against_best)[-self.config.rules.back_games :]
        high = bounds(mean(scores), len(scores), self.config.rules.back_z)[1]
        return (f"{mean(scores):.1%} against it in the last {len(scores)} games "
                f"(upper bound {high:.1%})")  # fmt: skip

    def after_update(self, kl: float) -> None:
        """Steers the rate by the KL to the policy that played, at the end of the last update."""
        c = self.config.learning
        if kl > c.kl_aim * c.kl_band:
            self._move_rate(1 / c.rate_step)
        elif kl < c.kl_aim / c.kl_band:
            self._move_rate(c.rate_step)

    def _move_rate(self, by: float) -> None:
        c = self.config.learning
        most = c.rate_most * self.cut
        self.rate = min(max(self.rate * by, c.rate_least), max(most, c.rate_least))

    def floor(self, step: str) -> float:
        """The entropy this step of a move should not fall below."""
        c = self.config.explore
        return getattr(c, f"{step}_floor") or c.floor * self.levels[step]

    def explore(self, entropies: dict[str, float]) -> None:
        """Raises a bonus while its step's entropy in the last update was below the floor, and
        brings it back to the ordinary one above. Without a warm-up the first update gives the
        levels."""
        if self.levels is None:
            self.levels = dict(entropies)
        c = self.config.explore
        for step, now in entropies.items():
            if math.isfinite(now):
                bonus = self.bonus[step]
                if now < self.floor(step):
                    self.bonus[step] = min(bonus * c.step, getattr(c, f"{step}_most"))
                else:
                    self.bonus[step] = max(bonus / c.step, getattr(c, step))

    def held(self, step: str) -> str:
        """Whether this step's bonus is raised, for the status."""
        c, bonus = self.config.explore, self.bonus[step]
        if bonus >= getattr(c, f"{step}_most"):
            return " ON ITS FLOOR, the bonus at its limit"
        return " on its floor" if bonus > getattr(c, step) else ""

    def plateau(self, decisions: int) -> Event | None:
        """What a long time without a promotion leads to."""
        r = self.config.rules
        if decisions - self.mark < r.plateau:
            return None
        text = f"no promotion in {decisions - self.mark:,} decisions"
        self.mark = decisions
        if (n := len(self.against_best)) > 0:
            text += f", {mean(self.against_best):.1%} against the best in the last {n} games"
        if self.plateau_cuts >= r.plateau_cuts:
            return Event("waiting", f"**a decision is needed**: {text}, and the rate's limit has "
                         f"been cut {self.plateau_cuts} times for that already. The run goes on "
                         "as it is")  # fmt: skip
        self.plateau_cuts += 1
        self.cut *= r.plateau_cut
        self._move_rate(1.0)
        return Event("plateau", f"**plateau**: {text}. The rate's upper limit is now "
                     f"{self.config.learning.rate_most * self.cut:.3g}")  # fmt: skip
