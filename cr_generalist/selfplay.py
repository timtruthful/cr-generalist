"""Playing the games PPO learns from: many battles side by side, our latest network in at least one
seat of each, and against it the network itself, an earlier version or a bot (docs/adr/0018).

A battle's two seats are the rows ``2 * battle`` and ``2 * battle + 1`` of every array here. A row
is ours while the latest network plays it, and only then learned from. The seat across is always
kept too, because the value reads its hand and elixir.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from .bots import Bots
from .cardtable import CardTable
from .decks import CardFacts, random_deck, test_decks, training_decks
from .generate import MAX_DECISIONS, wasted_elixir
from .layout import Layout
from .league import League
from .mirror import Mirror
from .model import Model, State
from .ppoconfig import PPOConfig
from .schedule import Mix, Schedule, ScheduledGame, seed_of

TOWERS = ("king", "left", "right")


class Decks:
    """The decks of each game: the recordings' schedule for the popular ones and their swaps, and
    in some games two random ones. No game an earlier start of the run had comes again: ``played``
    is how many it had begun."""

    def __init__(self, seed: int, played: int, config: PPOConfig, facts: Mapping[str, CardFacts]):
        play, self.facts, self.tests = config.play, facts, test_decks()
        decks, seed = training_decks(), seed_of(seed, "from", played)
        self.cards = sorted({card for deck in decks for card in deck.cards})
        self.rng = np.random.default_rng([seed, 3])
        # Bots only play the decks they were made for, or ones close to these.
        self.random = play.random / max(1 - config.opponents.bots, 1e-9)
        self.swapped = play.swapped / max(1 - play.random, 1e-9)
        ratings = {deck.id: {"": 0.0} for deck in decks}
        mixes = [Mix(swapped=share, more_random=0) for share in (0, 1)]
        self.schedules = [
            iter(Schedule(seed_of(seed, share), ratings, facts, decks, self.tests, mix))
            for share, mix in enumerate(mixes)
        ]
        self.index = played

    def next(self, bot: bool) -> ScheduledGame:
        """The next game, against a bot or not. Who plays it is not the schedule's to say."""
        both = self.rng.random(2)
        game = next(self.schedules[int(both[1] < self.swapped)])
        if not bot and both[0] < self.random:
            decks = tuple(random_deck(self.cards, self.facts, self.tests, self.rng)
                          for _ in (0, 1))  # fmt: skip
            game = replace(game, decks=decks, swapped=False)
        game = replace(game, index=self.index)
        self.index += 1
        return game


class Towers:
    """The hit points of the towers, as one seat sees them."""

    def __init__(self, layout: Layout):
        def places(side: str, what: str) -> list[int]:
            return [layout.one(f"{side}_{tower}_{what}") for tower in TOWERS]

        self._own, self._enemy = places("own", "hp"), places("enemy", "hp")
        self._own_full = places("own", "max_hp")
        self._enemy_full = places("enemy", "max_hp")

    def lead(self, observations: np.ndarray) -> np.ndarray:
        """What is left of our three towers less what is left of theirs, in whole towers."""

        def left(hp, full):
            return np.maximum(observations[..., hp], 0) / np.maximum(observations[..., full], 1)

        own, enemy = left(self._own, self._own_full), left(self._enemy, self._enemy_full)
        return (own - enemy).sum(-1)


def returns(
    reward: np.ndarray, value: np.ndarray, done: np.ndarray, cut: np.ndarray, last: np.ndarray,
    discount: float, gae: float,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """The advantage of each decision and what its value should have been (GAE), over ``(time,
    rows)``. ``done`` marks a game's last decision: nothing follows it. A game that was ``cut``
    short has no result, so its end counts as no surprise. ``last`` is the value of what follows
    the last decision here."""
    advantage = np.zeros_like(value)
    ahead, following = np.zeros_like(last), last
    for t in range(len(value) - 1, -1, -1):
        goes_on = ~(done[t] | cut[t])
        error = reward[t] + discount * following * goes_on - value[t]
        ahead = np.where(cut[t], 0.0, error + discount * gae * ahead * goes_on)
        advantage[t], following = ahead, value[t]
    return advantage, advantage + value


class _Clock:
    """Adds the time since it was last asked to a sum."""

    def __init__(self, spent: Counter):
        self.spent, self.last = spent, time.perf_counter()

    def __call__(self, what: str) -> None:
        now = time.perf_counter()
        self.spent[what] += now - self.last
        self.last = now


class Seen:
    """What every row saw at one decision, each kept up to its own last entity: a third of the
    memory a common width takes."""

    def __init__(self, seen: np.ndarray, ends: np.ndarray):
        self.at = np.concatenate([[0], np.cumsum(ends)])
        self.flat = seen[np.arange(seen.shape[1]) < ends[:, None]]

    def row(self, row: int) -> np.ndarray:
        return self.flat[self.at[row] : self.at[row + 1]]


@dataclass
class Rollout:
    """A stretch of decisions of every battle. Lists have an entry per decision, arrays are
    ``(time, rows)``."""

    observations: list[Seen]
    """as the network that played saw them"""
    masks: np.ndarray
    """packed"""
    action: np.ndarray
    log_prob: np.ndarray
    value: np.ndarray
    ours: np.ndarray
    start: np.ndarray
    read: np.ndarray
    """ours, in a game the reference reads too"""
    lean: np.ndarray
    """added to the logit of acting for this whole game"""
    lead: np.ndarray
    won: np.ndarray
    """1 for the last decision of a game won, -1 for one lost"""
    done: np.ndarray
    cut: np.ndarray
    states: list[State] = field(default_factory=list)
    """the memory of every row at the start of each sequence"""
    last_value: np.ndarray | None = None

    @staticmethod
    def empty(time: int, rows: int, mask_bytes: int) -> Rollout:
        def zeros(kind):
            return np.zeros((time, rows), kind)

        return Rollout(
            [], np.zeros((time, rows, mask_bytes), np.uint8), zeros(np.int64),
            *(zeros(np.float32) for _ in range(2)), *(zeros(bool) for _ in range(3)),
            *(zeros(np.float32) for _ in range(3)), *(zeros(bool) for _ in range(2)),
        )  # fmt: skip

    def rewards(self, tower: float) -> np.ndarray:
        """The result, and ``tower`` for each whole tower's worth of damage. The two seats of a
        battle add up to exactly zero."""
        return self.won + np.float32(tower) * self.lead


@dataclass
class Seated:
    """A game under way."""

    game: ScheduledGame
    kind: str
    who: str | int | None
    ours: tuple[bool, bool]
    mirrored: tuple[bool, bool]
    read: tuple[bool, bool]
    lean: tuple[float, float]
    counts: bool
    decisions: int = 0
    lead: float = 0.0
    values: list[tuple[float, float]] = field(default_factory=list)
    leads: list[float] = field(default_factory=list)


class SelfPlay:
    """``open_battle`` opens one battle; ``load(number)`` gives an earlier version's network."""

    def __init__(
        self,
        config: PPOConfig,
        model: Model,
        league: League,
        table: CardTable,
        open_battle: Callable[[], Any],
        decks: Decks,
        load: Callable[[int], Model],
        bots: Bots | None = None,
        *,
        seed: int = 0,
        wait: Callable[[], bool] = lambda: True,
        say: Callable[[str], None] = print,
    ):
        self.config, self.model, self.league = config, model, league
        self.layout, self.decks, self.load, self.bots = model.layout, decks, load, bots
        self.wait, self.say = wait, say
        count = config.play.battles
        self.battles = [open_battle() for _ in range(count)]
        self.device = model.map.ground.device
        self.mirror, self.towers = Mirror(self.layout, table), Towers(self.layout)
        self.rng = np.random.default_rng([seed, 7])
        self.state = model.initial_state(2 * count)
        self.versions: dict[int, Model] = {}
        self.seated: list[Seated | None] = [None] * count
        self.start = np.ones(2 * count, bool)
        self.counting = False
        """whether games against the best that start now count for the rules"""
        self.reading = False
        """whether the imitation reads some of the games that start now"""
        self.discarded: Counter = Counter()
        self.tally: Counter = Counter()
        """sums over our seats' games that ended since the trainer last took them"""
        self.so_far = {name: np.zeros(2 * count) for name in ("cards", "abilities", "wasted")}
        """the same of each seat's game in play"""
        self.cards: Counter = Counter()
        self.spent: Counter = Counter()
        """seconds, by what they went to"""
        self.true: deque[tuple[float, float]] = deque(maxlen=50_000)
        """the value of some decisions beside what the game then gave"""
        threads = max(1, min(config.play.step_threads, count))
        self._pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self._threads = threads

    # -- games -------------------------------------------------------------------------------

    def restart(self) -> None:
        """Gives up every game in play; each battle starts another at the next decision."""
        for place, seated in enumerate(self.seated):
            if seated is not None:
                self._leave(place)

    def _leave(self, place: int) -> None:
        seated = self.seated[place]
        if seated.kind == "bots":
            self.bots.end(place, seated.ours.index(False))
        self.seated[place] = None

    def _next(self, place: int) -> None:
        kind, who = self.league.next(self.rng)
        game = self.decks.next(kind == "bots")
        ours = (True, True)
        if kind != "itself":
            seat = int(self.rng.integers(2))
            ours = (seat == 0, seat == 1)
        p, share = self.config.play.mirror, self.config.launch.share * self.reading
        mirrored = [bool(self.rng.random() < p) for _ in ours]
        read = tuple(own and bool(self.rng.random() < share) for own in ours)
        if kind == "bots":
            mirrored[ours.index(False)] = False
        (one, other), battle = game.decks, self.battles[place]
        battle.reset([game.seed], one.cards, other.cards, one.slots, other.slots)
        lean = (0.0, 0.0)
        if kind == "itself":  # never where a score counts
            e = self.config.explore
            lean = tuple(float(e.lean * self.rng.choice((-1, 1)) * (self.rng.random()
                         < e.lean_share)) for _ in ours)  # fmt: skip
        seated = Seated(game, kind, who, ours, tuple(mirrored), read, lean, self.counting)
        seated.lead = float(self.towers.lead(battle.observations[0, 0]))
        self.seated[place] = seated
        self.start[2 * place : 2 * place + 2] = True
        for amounts in self.so_far.values():
            amounts[2 * place : 2 * place + 2] = 0
        if kind == "bots":
            self.bots.begin(place, ours.index(False), who, game, battle)
        elif who is not None and who not in self.versions:
            self.versions[who] = self.load(who).to(self.device).eval()

    def read_no_more(self) -> None:
        """The imitation has left; it can only read a game from its start."""
        self.reading = False
        for seated in self.seated:
            if seated is not None:
                seated.read = (False, False)

    def _forget_versions(self) -> None:
        playing = {s.who for s in self.seated if s is not None and s.kind in ("best", "older")}
        for number in set(self.versions) - playing - {self.league.best["number"]}:
            del self.versions[number]

    # -- a rollout ---------------------------------------------------------------------------

    @torch.no_grad()
    def collect(self) -> Rollout | None:
        """The next stretch of every battle, None if the run is to stop."""
        steps, length = self.config.play.rollout, self.config.play.length
        rows, la = 2 * len(self.battles), self.layout
        roll = Rollout.empty(steps, rows, -(-la.actions // 8))
        self._forget_versions()
        for t in range(steps):
            if not self.wait():
                return None
            clock = _Clock(self.spent)
            for place, seated in enumerate(self.seated):
                if seated is None:
                    self._next(place)
            if t % length == 0:
                roll.states.append(tuple(part.clone() for part in self.state))
            seen, masks, mirrored, raw = self._see()
            count = raw[:, self.layout.one("entity_count")]
            roll.observations.append(Seen(seen, la.header_ints + count * la.entity_ints))
            roll.masks[t] = np.packbits(masks != 0, axis=-1)
            roll.start[t] = self.start
            for s in (0, 1):
                roll.ours[t, s::2] = [seated.ours[s] for seated in self.seated]
                roll.read[t, s::2] = [seated.read[s] for seated in self.seated]
                roll.lean[t, s::2] = [seated.lean[s] for seated in self.seated]
            clock("looking")
            if self.bots is not None:
                self.bots.ask(self.battles)
            clock("asking the bots")
            self._decide(roll, t, seen, masks, clock)
            action = roll.action[t].copy()
            if mirrored.any():
                action[mirrored] = self.mirror.actions(action[mirrored], seen[mirrored])
            self._count(raw, roll.ours[t], action)
            clock("counting")
            bad = self._bots_moves(action)
            clock("waiting for the bots")
            self._step(action, bad)
            clock("battles")
            self._outcomes(roll, t, bad)
            self.start[:] = False
            for place, seated in enumerate(self.seated):
                if seated is None:
                    self.start[2 * place : 2 * place + 2] = True
            clock("counting")
        roll.last_value = self._what_follows()
        return roll

    def _see(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """What each seat's network sees now, its masks, which rows are mirrored, and what crforge
        shows."""
        la = self.layout
        count = max(int(b.observations[0, 0, la.one("entity_count")]) for b in self.battles)
        count = max(count, *(int(b.observations[0, 1, la.one("entity_count")])
                             for b in self.battles), 1)  # fmt: skip
        width = la.header_ints + count * la.entity_ints
        raw = np.concatenate([b.observations[0, :, :width] for b in self.battles])
        masks = np.concatenate([b.masks[0] for b in self.battles])
        mirrored = np.array([m for s in self.seated for m in (s.mirrored if s else (False,) * 2)])
        seen = raw
        if mirrored.any():
            seen = raw.copy()
            seen[mirrored] = self.mirror.observations(raw[mirrored])
            masks[mirrored] = self.mirror.masks(masks[mirrored], raw[mirrored])
        return seen, masks, mirrored, raw

    def _run(self, model: Model, rows: np.ndarray, seen, masks, ours: bool, lean=None):
        """One decision of some rows by one network. The new memory is not yet kept."""
        at = torch.from_numpy(rows).to(self.device)
        enemy = seen[rows ^ 1, : self.layout.header_ints]
        return at, model.step(
            torch.from_numpy(seen[rows]).to(self.device),
            torch.from_numpy(masks[rows]).to(self.device),
            tuple(part[:, at] for part in self.state),
            torch.from_numpy(self.start[rows]).to(self.device),
            torch.from_numpy(enemy).to(self.device) if ours else None,
            None if lean is None else torch.from_numpy(lean[rows]).to(self.device),
        )

    def _decide(self, roll: Rollout, t: int, seen, masks, clock) -> None:
        groups: dict[int | None, list[int]] = defaultdict(list)
        for place, seated in enumerate(self.seated):
            for s in (0, 1):
                if seated.ours[s]:
                    groups[None].append(2 * place + s)
                elif seated.kind != "bots":
                    groups[seated.who].append(2 * place + s)
        for who, rows in groups.items():
            rows = np.array(rows)
            model = self.model if who is None else self.versions[who]
            at, out = self._run(model, rows, seen, masks, who is None,
                                roll.lean[t] if who is None else None)  # fmt: skip
            for kept, new in zip(self.state, out.state, strict=True):
                kept[:, at] = new
            action, log_prob = out.policy.choose()
            if who is None:
                told = torch.stack([action.double(), log_prob.double(), out.value.double()])
                roll.action[t, rows], roll.log_prob[t, rows], roll.value[t, rows] = (
                    told.cpu().numpy()
                )
                for row in rows:
                    place, s = divmod(int(row), 2)
                    if s == self.seated[place].ours.index(True):
                        self.seated[place].values.append(float(roll.value[t, row]))
            else:
                roll.action[t, rows] = action.cpu().numpy()
            clock("our network" if who is None else "earlier versions")

    def _what_follows(self) -> np.ndarray:
        """The value of each battle's present position, which the next rollout decides on."""
        value = np.zeros(2 * len(self.battles), np.float32)
        rows = [2 * place + s for place, seated in enumerate(self.seated) if seated is not None
                for s in (0, 1) if seated.ours[s]]  # fmt: skip
        if rows:
            seen, masks, _, _ = self._see()
            _, out = self._run(self.model, np.array(rows), seen, masks, True)
            value[rows] = out.value.cpu().numpy()
        return value

    def _bots_moves(self, action: np.ndarray) -> dict[int, str]:
        """Puts the bots' answers in; by battle, why a game cannot go on."""
        bad: dict[int, str] = {}
        if self.bots is None:
            return bad
        for (place, seat), (move, why) in self.bots.answers().items():
            if self.seated[place] is None:
                continue
            masks = self.battles[place].masks[0, seat]
            if move is None:
                bad[place] = why
            elif not 0 <= move < self.layout.actions or not masks[move]:
                bad[place] = f"{self.seated[place].who}: action {move} is closed"
            else:
                action[2 * place + seat] = move
        return bad

    def _step(self, action: np.ndarray, bad: Mapping[int, str]) -> None:
        def step(places: Sequence[int]) -> None:
            for place in places:
                self.battles[place].step(action[2 * place : 2 * place + 2][None].astype(np.int32))

        places = [place for place in range(len(self.battles)) if place not in bad]
        if self._pool is None:
            step(places)
        else:
            parts = [places[i :: self._threads] for i in range(self._threads)]
            list(self._pool.map(step, parts))

    def _outcomes(self, roll: Rollout, t: int, bad: Mapping[int, str]) -> None:
        for place, seated in enumerate(self.seated):
            first, battle, why = 2 * place, self.battles[place], bad.get(place)
            seated.decisions += 1
            info = None
            if why is None:
                info = battle.info(0)
                if info["fault"]:
                    fault = battle.fault(0)
                    why = f"crforge {fault.kind}: {fault.message}"
                elif info["illegal_0"] or info["illegal_1"]:
                    why = "crforge refused an action the mask had open"
                elif battle.dones[0] and (info["truncated"] or info["winner"] < 0):
                    why = "the battle was cut short"
                elif not battle.dones[0] and seated.decisions >= MAX_DECISIONS:
                    why = f"no end after {MAX_DECISIONS} decisions"
            if why is not None:
                roll.cut[t, first : first + 2] = True
                self.discarded[why[:80]] += 1
                self.say(f"discarded a game ({seated.kind} {seated.who or ''}): {why[:300]}")
                self._leave(place)
                continue
            lead = float(self.towers.lead(battle.observations[0, 0]))
            gained = np.float32(lead - seated.lead)
            seated.lead = lead
            roll.lead[t, first], roll.lead[t, first + 1] = gained, -gained
            seated.leads.append(float(gained))
            if battle.dones[0]:
                won = {0: 1.0, 1: -1.0}.get(info["winner"], 0.0)
                roll.won[t, first], roll.won[t, first + 1] = won, -won
                roll.done[t, first : first + 2] = True
                self._finished(place, won)

    def _finished(self, place: int, won: float) -> None:
        """``won`` is seat 0's result."""
        seated = self.seated[place]
        seat = seated.ours.index(True)
        sign = 1 if seat == 0 else -1
        self.league.record(seated.kind, seated.who, (sign * won + 1) / 2, counts=seated.counts)
        self.tally["games"] += 1
        self.tally["our_seats"] += sum(seated.ours)
        for name, amounts in self.so_far.items():
            self.tally[name] += float(amounts[2 * place : 2 * place + 2][list(seated.ours)].sum())
        # What the game gave from each decision on, beside what the value said of it then.
        ahead, c, tower = sign * won, self.config.reward, self.league.tower
        for i in range(len(seated.leads) - 1, -1, -1):
            if i < len(seated.leads) - 1:
                ahead *= c.discount
            ahead += tower * sign * seated.leads[i]
            if i % 20 == 0:
                self.true.append((seated.values[i], ahead))
        self._leave(place)

    def _count(self, raw: np.ndarray, ours: np.ndarray, action: np.ndarray) -> None:
        la = self.layout
        played = ours & (action > 0) & (action < la.first_ability)
        self.so_far["wasted"][ours] += wasted_elixir(raw[ours], la)
        self.so_far["abilities"] += ours & (action >= la.first_ability)
        self.so_far["cards"] += played
        rows = np.flatnonzero(played)
        slot = (action[rows] - 1) // la.tiles
        names = raw[rows][:, list(la.header["hand_card"])][np.arange(len(rows)), slot]
        self.cards.update(la.vocabulary[i] for i in names)

    def value_explained(self) -> float:
        """How much of what the finished games gave the value had foreseen: 1 is all, 0 is no
        better than always saying the mean."""
        if len(self.true) < 2:
            return float("nan")
        said, was = np.array(self.true).T
        spread = was.var()
        return float(1 - ((said - was) ** 2).mean() / spread) if spread > 0 else float("nan")

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
        for battle in self.battles:
            if hasattr(battle, "close"):
                battle.close()
