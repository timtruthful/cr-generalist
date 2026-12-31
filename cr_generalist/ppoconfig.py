"""Every number of the PPO run (docs/adr/0018), read from a file such as ``configs/ppo.toml``."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .pace import Limits


@dataclass(frozen=True)
class Play:
    battles: int = 64
    """played side by side"""
    rollout: int = 512
    """decisions of each battle between two updates: a round of about 65 finished games"""
    length: int = 64
    """decisions in a sequence, which starts from the memory the player had there"""
    mirror: float = 0.5
    """of our seats, those that see their whole game left-right mirrored"""
    swapped: float = 0.25
    """of the games, those on popular decks with 1 to 3 cards swapped"""
    random: float = 0.15
    """of the games, those in which both decks are drawn from all the cards; never against bots"""
    step_threads: int = 2
    """that step the battles"""
    bot_processes: int = 3
    bot_threads: int = 1
    """of each of these processes"""


@dataclass(frozen=True)
class Opponents:
    """Shares of the games."""

    itself: float = 0.60
    best: float = 0.10
    older: float = 0.10
    bots: float = 0.20
    least_weight: float = 0.03
    """a bot is chosen by max(w(1 - w), this), with w our recent score against it"""
    recent_games: int = 200
    """against each bot, those its recent score is made of"""
    older_turn: int = 20
    """games against one older version before another is drawn: each at once costs a forward pass"""

    def __post_init__(self):
        if abs(sum(self.shares().values()) - 1) > 1e-9 or min(self.shares().values()) < 0:
            raise ValueError("the shares of the opponents must add up to 1")

    def shares(self) -> dict[str, float]:
        return {"itself": self.itself, "best": self.best, "older": self.older, "bots": self.bots}


@dataclass(frozen=True)
class Reward:
    """A win is 1, a loss -1 and a draw 0."""

    tower: float = 0.1
    """for the full hit points of one tower; the enemy's gain is our loss"""
    fade: float = 0.7
    """what a promotion multiplies the tower bonus by"""
    least: float = 0.05
    """dropped to 0 once a whole game can give no more than this"""
    discount: float = 0.9995
    """a decision"""
    gae: float = 0.98


@dataclass(frozen=True)
class Learning:
    rate: float = 5e-5
    """the rate at the start; from then on the KL to the policy that played steers it"""
    rate_least: float = 1e-5
    rate_most: float = 5e-5
    """an update is mostly noise, and a higher rate walks along it faster than the network learns"""
    rate_step: float = 1.2
    """what the rate is multiplied or divided by when that KL is off its aim"""
    kl_aim: float = 0.01
    """that KL at the end of an update, mean of a decision"""
    kl_band: float = 1.5
    """it is off when outside the aim by more than this factor"""
    kl_stop: float = 0.03
    """an update ends early once it passes this"""
    clip: float = 0.2
    value: float = 0.25
    """the weight of the value's squared error"""
    minibatch: int = 6000
    """decisions to one step of the optimizer, about"""
    lanes: int = 3
    """sequences in one forward and backward pass"""
    gradient_clip: float = 0.5
    warmup: int = 1_500_000
    """decisions at the start from which only the value learns"""
    warmup_rate: float = 3e-4
    """the rate meanwhile: only the value's own few layers are trained then"""


@dataclass(frozen=True)
class Explore:
    """A small bonus for the entropy of each step of a move. It only rises while that entropy is
    below a floor: the network may become as sure as it likes above it. Nothing lowers a floor or
    an ordinary bonus but a person."""

    act: float = 0.002
    """the ordinary bonus, for acting or waiting where acting is possible"""
    card: float = 0.02
    """for the card or ability, by the chance of acting"""
    tile: float = 0.004
    """for the tile of a card played"""
    act_most: float = 0.006
    """the most it rises to"""
    card_most: float = 0.08
    tile_most: float = 0.016
    floor: float = 0.5
    """of the level each step had in the warm-up, over decisions with a choice in it"""
    act_floor: float = 0.0
    """an entropy to take instead, if above 0"""
    card_floor: float = 0.0
    tile_floor: float = 0.0
    step: float = 1.2
    """what a bonus is multiplied by after an update below the floor, and divided by above it until
    it is the ordinary one again"""
    lean_share: float = 0.25
    """of the seats in games against itself, those that lean towards acting or waiting for a whole
    game, so that it sees what saving up or pressing on leads to"""
    lean: float = 0.0
    """by how much, up or down: 0.7 doubles or halves the odds of acting at each decision"""


@dataclass(frozen=True)
class Launch:
    """KL(imitation || policy), over decisions where acting is possible, is held down only while
    the value is still learning to judge our games. After that it is measured, never a limit."""

    strength: float = 0.1
    """at the end of the warm-up"""
    decisions: int = 25_000_000
    """after the warm-up, over which it falls in a straight line to 0"""
    share: float = 0.25
    """of our seats' games, those the imitation reads too"""
    measure_every: int = 5_000_000
    """decisions from one measurement to the next, once the strength is 0; 0 for never"""
    measure_updates: int = 6
    """updates a measurement lasts: it can only follow games from their start"""


@dataclass(frozen=True)
class Rules:
    promote_games: int = 400
    """against the best since the last promotion, before the next"""
    newest_games: int = 600
    """only so many count"""
    promote_z: float = 3.09
    """one-sided 99.9%: at 99%, looked at after every update, a version that is no better would be
    promoted in 14% to 20% of the stretches of 30 million decisions; so it is 2% to 4%"""
    plateau: int = 50_000_000
    """decisions without a promotion after which the rate's upper limit is cut"""
    plateau_cut: float = 0.5
    plateau_cuts: int = 2
    """after so many it only says so, and a person decides"""
    back_games: int = 300
    back_z: float = 2.326
    back_below: float = 0.35
    """the run returns to the best once the upper bound of its score against it is under this: a
    dip is allowed, as relearning a habit can cost strength for a while"""
    back_cut: float = 0.5
    """what the rate and its upper limit are multiplied by then"""


@dataclass(frozen=True)
class Keeping:
    save_minutes: float = 30.0
    report_updates: int = 3
    """updates to a row of the curves"""


SECTIONS = {
    "play": Play, "opponents": Opponents, "reward": Reward, "learning": Learning,
    "explore": Explore, "launch": Launch,
    "rules": Rules, "keeping": Keeping, "limits": Limits,
}  # fmt: skip


@dataclass(frozen=True)
class PPOConfig:
    seed: int = 1
    play: Play = field(default_factory=Play)
    opponents: Opponents = field(default_factory=Opponents)
    reward: Reward = field(default_factory=Reward)
    learning: Learning = field(default_factory=Learning)
    explore: Explore = field(default_factory=Explore)
    launch: Launch = field(default_factory=Launch)
    rules: Rules = field(default_factory=Rules)
    keeping: Keeping = field(default_factory=Keeping)
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self):
        if self.play.rollout % self.play.length:
            raise ValueError("a rollout must be a whole number of sequences")
        if 3 * self.reward.tower >= 1:
            raise ValueError("the tower bonus could outweigh the win")
        if self.play.swapped + self.play.random > 1 or self.play.random > 1 - self.opponents.bots:
            raise ValueError("more games on swapped or random decks than there are")
        if self.rules.back_games > self.rules.newest_games:
            raise ValueError("a return would look at more games than are kept")

    @staticmethod
    def of(document: Mapping[str, Any]) -> PPOConfig:
        document = dict(document)
        parts: dict[str, Any] = {"seed": document.pop("seed", 1)}
        for name, kind in SECTIONS.items():
            values = dict(document.pop(name, {}))
            if name == "limits":
                values = {k: None if v is False else v for k, v in values.items()}
            if unknown := set(values) - {f.name for f in fields(kind)}:
                raise ValueError(f"[{name}] has no {', '.join(sorted(unknown))}")
            parts[name] = kind(**values)
        if document:
            raise ValueError(f"unknown in the config: {', '.join(sorted(document))}")
        return PPOConfig(**parts)

    @staticmethod
    def read(path: str | Path) -> PPOConfig:
        with open(path, "rb") as file:
            return PPOConfig.of(tomllib.load(file))

    def flat(self) -> dict[str, Any]:
        """Each number by ``section.name``, without the limits, which belong to the computer."""
        out = {}
        for name, value in asdict(self).items():
            if name == "limits":
                continue
            if isinstance(value, dict):
                out |= {f"{name}.{k}": v for k, v in value.items()}
            else:
                out[name] = value
        return out
