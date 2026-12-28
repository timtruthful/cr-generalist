"""Recorded games, read as the stretches of decisions the network trains on.

A game is one file with both seats (:mod:`cr_generalist.games`). Training reads *lanes*:
a lane plays one seat's game from its first decision to its last, a chunk at a time, then goes on
with the next game. The memory's state is carried from a lane's chunk to its next one and emptied
where a game starts. So the state is what it would be in play, from the first decision of the
game, and every decision is learned from exactly once a pass. The other way, warming the memory up
on some decisions before each chunk, would spend a good part of the time on decisions nothing is
learned from and still start from a wrong state. The price of carrying is that a state is a few
updates old by the time it is used, which is small at this learning rate, and that a lane's
chunks follow each other, which the number of lanes makes up for.

Everything drawn here (the order of the games, which are mirrored) follows from the seed, the pass
and the game, so a position in the data is a few numbers and a run resumes exactly.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .games import FULL_PROBABILITIES, game_files, read_about, read_game, read_meta
from .layout import Layout
from .mirror import Mirror
from .ratings import Corrected, correct
from .schedule import weights as agreed_weights

MOST_WEIGHT = 3.0
"""the most a decision counts in the loss, where 1 is the mean. A teacher with very few games on a
deck would need more to have its agreed influence, and those few games would be learned by heart"""


@dataclass(frozen=True)
class Game:
    """What is known of a recorded game without reading its observations."""

    file: str
    """below the data folder"""
    id: str
    decisions: int
    agreed: tuple[float, float]
    """the weight of each seat's teacher on its deck: 1 for the best. As recorded, which is by the
    published ratings, or by the corrected ones"""
    winner: int | None
    """the seat that won, -1 for a draw, None where there is no result"""
    teachers: tuple[str, str]
    decks: tuple[str, str]
    bases: tuple[str, str]
    """the popular deck each was made from by swapping cards, or is"""
    moves: tuple[int, int]
    """how many decisions of each seat did something"""
    full: tuple[int, int]
    """how many decisions of each seat have the teacher's own probabilities"""
    weights: tuple[float, float] = (0.0, 0.0)
    """how much each decision of a seat counts in the loss: see :func:`balance`"""
    ratings: tuple[float, float] | None = None
    """the published rating of each seat's teacher on its deck"""
    normal: bool = True
    """both teachers played at their author's temperature"""

    def outcome(self, seat: int) -> float | None:
        """1 won, 0 drawn, -1 lost."""
        if self.winner is None:
            return None
        return 0.0 if self.winner < 0 else 1.0 if self.winner == seat else -1.0


def layout_key(metadata: dict) -> str:
    """The same for all games whose observations mean the same."""
    parts = {name: metadata.get(name) for name in ("schema", "vocabulary")}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def _game(file: str, meta: dict, kinds: list[np.ndarray]) -> Game:
    if not len(kinds[0]) or len(kinds[0]) != len(kinds[1]):
        raise ValueError("the seats have no or not the same number of decisions")
    seats = meta["seats"]
    ratings = tuple(float(seat["rating"]) for seat in seats if seat.get("rating") is not None)
    return Game(
        file=file,
        id=str(meta["id"]),
        decisions=len(kinds[0]),
        agreed=tuple(float(seat["weight"]) for seat in seats),
        winner={"seat0": 0, "seat1": 1, "draw": -1}.get(meta["result"]),
        teachers=tuple(str(seat["teacher"]) for seat in seats),
        decks=tuple(str(seat["deck"]) for seat in seats),
        bases=tuple(str(seat.get("base_deck", seat["deck"])) for seat in seats),
        moves=tuple(int(seat["decisions"] - seat["waits"]) for seat in seats),
        full=tuple(int((k == FULL_PROBABILITIES).sum()) for k in kinds),
        ratings=ratings if len(ratings) == 2 else None,
        normal=not any(seat.get("more_random") for seat in seats),
    )


def weigh(games: list[Game], corrected: Corrected | None) -> list[Game]:
    """The games with their weights, by the corrected ratings if there are any."""
    if corrected is not None:
        agreed = {deck: agreed_weights(of) for deck, of in corrected.ratings.items()}
        games = [
            replace(game, agreed=tuple(
                agreed[base][teacher] if own > 0 else 0.0
                for base, teacher, own in zip(game.bases, game.teachers, game.agreed, strict=True)
            ))
            for game in games
        ]  # fmt: skip
    return balance(games)


def described(folder: str | Path) -> tuple[list[Game], int]:
    """The games of a folder by their descriptions alone, which is quick: enough for ratings and
    weights, not to train on. And how many files could not be read."""

    def look(path: Path) -> Game | None:
        try:
            meta = read_meta(path)
            return _game(path.name, meta, [np.empty(seat["decisions"]) for seat in meta["seats"]])
        except Exception:  # as in GameSet.scan
            return None

    with ThreadPoolExecutor(8) as readers:
        found = list(readers.map(look, game_files(folder)))
    games = [game for game in found if game is not None]
    return games, len(found) - len(games)


def balance(games: list[Game], most: float = MOST_WEIGHT) -> list[Game]:
    """The games with the weights of the loss, so that on each deck every teacher's influence, its
    decisions times their weight, is in proportion to its agreed weight.

    The schedule already gives the better teachers more games. Multiplying the loss by the agreed
    weight as well would count it twice. So a seat's weight is the agreed one over the share its
    teacher has of the decisions on that popular deck, swapped versions included. The mean over
    each deck's decisions is 1, so decks count by their decisions, not by how many of their teachers
    are good. No weight is above ``most``."""
    decisions: Counter = Counter()
    agreed: Counter = Counter()
    for game in games:
        for base, teacher, weight in zip(game.bases, game.teachers, game.agreed, strict=True):
            if weight > 0:
                decisions[base, teacher] += game.decisions
                agreed[base, teacher] += game.decisions * weight
    of_deck: Counter = Counter()
    total: defaultdict[str, float] = defaultdict(float)
    for (base, teacher), count in decisions.items():
        of_deck[base] += count
        total[base] += agreed[base, teacher] / count

    def weight(base: str, teacher: str, own: float) -> float:
        if own <= 0:
            return 0.0
        share = decisions[base, teacher] / of_deck[base]
        return min(own / total[base] / share, most)

    return [
        replace(game, weights=tuple(map(weight, game.bases, game.teachers, game.agreed)))
        for game in games
    ]


class GameSet:
    """The games of a folder, all of one observation layout."""

    def __init__(
        self,
        folder: str | Path,
        games: list[Game],
        metadata: dict,
        unreadable=(),
        corrected: Corrected | None = None,
    ):
        self.folder, self.games, self.metadata = Path(folder), games, metadata
        self.corrected = corrected
        """the ratings the weights come from; None if they are the published ones"""
        self.unreadable: list[str] = list(unreadable)
        self.layout = Layout(metadata)

    @classmethod
    def scan(cls, folder: str | Path, ratings: str = "published") -> GameSet:
        """Reads what every file says of its game. A file that cannot be read is left out and
        named in ``unreadable``; games of two layouts are refused. The weights come from the
        ``published`` ratings or from the ``corrected`` ones, fitted on all these games."""
        folder = Path(folder)
        games, unreadable, metadata, key = [], [], None, None

        def look(path: Path) -> tuple[str, dict | None, Game | Exception]:
            try:
                meta, kinds = read_about(path)
                return path.name, meta["layout"], _game(path.name, meta, kinds)
            except Exception as error:  # a damaged zip raises any of a dozen kinds
                return path.name, None, error

        with ThreadPoolExecutor(4) as readers:  # much of it is waiting for the disk
            for name, layout, game in readers.map(look, game_files(folder)):
                if isinstance(game, Exception):
                    unreadable.append(f"{name}: {game}")
                    continue
                if metadata is None:
                    metadata, key = layout, layout_key(layout)
                elif layout_key(layout) != key:
                    raise ValueError(f"{name} was recorded with another observation layout or data")
                games.append(game)
        if not games:
            raise ValueError(f"no readable games in {folder} ({len(unreadable)} unreadable)")
        corrected = correct(games) if ratings == "corrected" else None
        return cls(folder, weigh(games, corrected), metadata, unreadable, corrected)

    def save(self, path: str | Path) -> None:
        document = {
            "games": [list(asdict(game).values()) for game in self.games],
            "metadata": self.metadata,
            "unreadable": self.unreadable,
            "corrected": None if self.corrected is None else asdict(self.corrected),
        }
        Path(path).write_text(json.dumps(document), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, folder: str | Path) -> GameSet:
        """The games as they were listed when :meth:`save` wrote them."""
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        names = [f.name for f in fields(Game)]
        games = [
            Game(**{n: tuple(v) if isinstance(v, list) else v for n, v in zip(names, row)})  # noqa: B905
            for row in document["games"]
        ]
        corrected = document.get("corrected")
        return cls(
            folder, games, document["metadata"], document["unreadable"],
            corrected and Corrected(**corrected),
        )  # fmt: skip

    def split(self, share: float) -> tuple[list[Game], list[Game]]:
        """The games to train on and the games to check with, ``share`` of them. It goes by the
        game's id alone, so a game keeps its side whatever else is in the folder."""
        sides = [], []
        for game in self.games:
            drawn = int.from_bytes(hashlib.sha256(game.id.encode()).digest()[:8], "big") / 2**64
            sides[drawn < share].append(game)
        return sides

    def read(self, game: Game, seat: int) -> SeatStream:
        return SeatStream(self.folder / game.file, game, seat, self.layout)


def summary(games: list[Game]) -> dict:
    """What a run record says of its data."""
    decisions = 2 * sum(game.decisions for game in games)
    return {
        "games": len(games),
        "decisions": decisions,
        "moves": sum(sum(game.moves) for game in games),
        "decisions_with_probabilities": sum(sum(game.full) for game in games),
        "decks": len({deck for game in games for deck in game.decks}),
        "results": dict(Counter("none" if g.winner is None else "draw" if g.winner < 0
                                else f"seat {g.winner}" for g in games)),
        "seats_by_teacher": dict(sorted(Counter(t for g in games for t in g.teachers).items())),
        "most_weight": MOST_WEIGHT,
        "seats_at_most_weight": sum(w >= MOST_WEIGHT for g in games for w in g.weights),
    }  # fmt: skip


def influence(games: list[Game], corrected: Corrected | None = None) -> str:
    """A table for the run record: on each deck, each teacher's published and corrected rating and
    the games the correction rests on, the weight agreed for that rating, what share of the
    decisions it has, what they count in the loss, and the influence that gives it."""
    kept: defaultdict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(3))
    published = {}
    for g in games:
        for key in zip(g.bases, g.teachers, g.agreed, g.weights, strict=True):
            kept[key[:2]] += g.decisions * np.array([1.0, *key[2:]])
        published.update(zip(zip(g.bases, g.teachers, strict=True), g.ratings or (), strict=False))
    decks: defaultdict[str, np.ndarray] = defaultdict(lambda: np.zeros(3))
    for (base, _), sums in kept.items():
        decks[base] += sums
    heads = ("Deck", "Teacher", "Published", "Corrected", "Games fitted", "Agreed weight",
             "Decisions", "Weight in the loss", "Influence")  # fmt: skip
    lines = [f"| {' | '.join(heads)} |", "|---" * len(heads) + "|"]
    for (base, teacher), (count, agreed, weight) in sorted(kept.items()):
        rating = f"{published[base, teacher]:.0f}" if (base, teacher) in published else "-"
        own = "- | -"
        if corrected is not None:
            own = f"{corrected.ratings[base][teacher]:.0f} | {corrected.games[base][teacher]}"
        lines.append(
            f"| {base} | {teacher} | {rating} | {own} | {agreed / count:.3f} "
            f"| {count / decks[base][0]:.1%} "
            f"| {weight / count:.3f} | {weight / max(decks[base][2], 1e-9):.1%} |"
        )
    return "\n".join(lines)


def teachers_table(games: list[Game], corrected: Corrected | None) -> str:
    """:func:`influence` of all games, those kept to check with included, and what it rests on."""
    if corrected is None:
        about = "The weights come from the published ratings."
    else:
        teacher, deck, both = corrected.widths
        about = (
            f"The weights come from ratings corrected by {corrected.fitted:,} games at normal "
            f"temperature. Typical size of a correction, as chosen: {teacher:.0f} points per "
            f"teacher, {deck:.0f} per deck, {both:.0f} per teacher on a deck (0: left out)."
        )
    return f"{about}\n\n{influence(games, corrected)}"


def useless_presses(observations: np.ndarray, actions: np.ndarray, layout: Layout) -> np.ndarray:
    """Where pressing an ability could only be refused, ``(decisions, abilities)``: it was pressed
    already, and what was pressed takes every charge there is.

    A press runs some ticks after it is given, and until the decision after that crforge shows the
    charge as still there and the ability as open. Teachers often press again then, which does
    nothing."""
    la = layout
    ticks = observations[:, la.one("tick")]
    delay = observations[:, la.one("play_delay_ticks")]
    charges = observations[:, list(la.header["ability_charges"])]
    under_way = np.zeros_like(charges)
    for t in np.flatnonzero(actions >= la.first_ability):
        after = slice(t + 1, np.searchsorted(ticks, ticks[t] + delay[t], side="right"))
        under_way[after, actions[t] - la.first_ability] += 1
    return (under_way > 0) & (charges > 0) & (under_way >= charges)


class SeatStream:
    """One seat's game in memory: about 10 MB, as unused entity rows are dropped."""

    def __init__(self, path: Path, game: Game, seat: int, layout: Layout):
        la, self.layout, self.game = layout, layout, game
        recorded = read_game(path).seats
        own, enemy = recorded[seat], recorded[1 - seat]
        if len(own) != game.decisions or len(enemy) != game.decisions:
            raise ValueError(f"{game.file} does not have the decisions it had when listed")
        most = int(own.observations[:, la.one("entity_count")].max())
        self.obs = own.observations[:, : la.header_ints + most * la.entity_ints].copy()
        # The value reads the enemy's hand and elixir: they are in the header.
        self.enemy = enemy.observations[:, : la.header_ints].copy()
        self.mask, self.action = own.masks, own.actions.astype(np.int64)
        self.full = own.probs_kind == FULL_PROBABILITIES
        self.p_act, self.p_option, self.p_tile = (
            np.zeros((len(own), *shape), np.float16) if saved is None else saved
            for saved, shape in (
                (own.p_act, ()), (own.p_option, (la.options,)), (own.p_tile, (la.tiles,))
            )
        )  # fmt: skip
        self.repeats = 0
        """how many of the teacher's presses are taught as waits"""
        self._drop_useless_presses(useless_presses(own.observations, self.action, la))
        self.weight, self.outcome = game.weights[seat], game.outcome(seat)

    def _drop_useless_presses(self, useless: np.ndarray) -> None:
        """Makes them waits: the action played, and the teacher's chance of it wherever it could
        have pressed, or the network would learn the habit from the decisions it did not."""
        la, where = self.layout, np.flatnonzero(useless.any(-1))
        if not len(where):
            return
        again = self.action[where] - la.first_ability
        pressed = where[(again >= 0) & useless[where, np.maximum(again, 0)]]
        self.action = self.action.copy()
        self.action[pressed] = 0
        self.repeats = len(pressed)
        where = where[self.full[where]]
        option = self.p_option[where].astype(np.float32)
        kept = option.copy()
        kept[:, la.hand_slots :][useless[where]] = 0
        whole, left = option.sum(-1), kept.sum(-1)
        share = np.divide(left, whole, out=np.ones_like(whole), where=whole > 0)
        self.p_act, self.p_option = self.p_act.copy(), self.p_option.copy()
        self.p_act[where] = self.p_act[where] * share
        kept = np.divide(kept, left[:, None], out=kept, where=left[:, None] > 0)
        self.p_option[where] = kept

    def __len__(self) -> int:
        return len(self.action)

    def chunk(self, first: int, last: int, mirror: Mirror | None) -> dict[str, np.ndarray]:
        """The decisions from ``first`` up to ``last``; mirrored if ``mirror`` is given."""
        la, part = self.layout, slice(first, last)
        obs, enemy, action = self.obs[part], self.enemy[part], self.action[part]
        mask, p_tile = self.mask[part], self.p_tile[part]
        if mirror is not None:
            # The tiles' probabilities belong to the card played.
            plays = np.flatnonzero((action > 0) & (action < la.first_ability))
            if len(plays):
                first_tile = 1 + (action[plays] - 1) // la.tiles * la.tiles
                goes = mirror.action_map(obs[plays])
                tiles = first_tile[:, None] + np.arange(la.tiles)
                goes = np.take_along_axis(goes, tiles, -1) - first_tile[:, None]
                p_tile = p_tile.copy()
                p_tile[plays] = np.take_along_axis(p_tile[plays], goes, -1)
            mask, action = mirror.masks(mask, obs), mirror.actions(action, obs)
            obs, enemy = mirror.observations(obs), mirror.observations(enemy)
        return {
            "obs": obs, "enemy": enemy, "mask": mask, "action": action, "full": self.full[part],
            "p_act": self.p_act[part], "p_option": self.p_option[part], "p_tile": p_tile,
        }  # fmt: skip


@dataclass
class Batch:
    """Chunks of several lanes, ``(lanes, length, ...)``."""

    obs: Tensor
    enemy: Tensor
    """the enemy seat's header, for the value alone"""
    mask: Tensor
    action: Tensor
    full: Tensor
    """whether the teacher's own probabilities are known"""
    p_act: Tensor
    p_option: Tensor
    p_tile: Tensor
    start: Tensor
    """a game's first decision"""
    valid: Tensor
    """false after the last game of a lane"""
    weight: Tensor
    outcome: Tensor
    """1 won, 0 drawn, -1 lost, NaN where there is no result"""
    game: Tensor
    """the number of its game in the list the lanes were given; 0 where not valid"""

    def to(self, device) -> Batch:
        moved = (getattr(self, f.name).to(device, non_blocking=True) for f in fields(self))
        return Batch(*moved)


class Lanes:
    """``lanes`` lanes over ``passes`` passes of the games, both seats of each."""

    def __init__(
        self,
        data: GameSet,
        games: list[Game],
        *,
        lanes: int,
        length: int,
        passes: int = 1,
        seed: int = 0,
        mirror: Mirror | None = None,
        mirror_probability: float = 0.0,
        shuffle: bool = True,
        say=print,
    ):
        self.data, self.games, self.length, self.seed = data, games, length, seed
        self.mirror, self.mirror_probability, self.shuffle = mirror, mirror_probability, shuffle
        self._number = {game.file: g for g, game in enumerate(games)}
        self.seats = [(g, s) for g in range(len(games)) for s in (0, 1) if games[g].weights[s] > 0]
        if not self.seats:
            raise ValueError("no game has a seat that counts")
        self.passes, self.say = passes, say
        self.total = passes * sum(games[g].decisions for g, _ in self.seats)
        """the decisions of all passes"""
        weights = [games[g].weights[s] * games[g].decisions for g, s in self.seats]
        self.mean_weight = passes * sum(weights) / self.total
        self._order: tuple[int, np.ndarray] | None = None
        self._reader = ThreadPoolExecutor(1, thread_name_prefix="games")
        self._ahead: dict[int, Future] = {}
        self._failures = 0
        self.next = 0
        """the place of the next game to hand out, counted over all passes"""
        self.places: list[tuple[int, int] | None] = [None] * lanes
        """of each lane: the place of its game and the next decision of it"""
        self._open: list[tuple[SeatStream, bool] | None] = [None] * lanes

    # -- which game comes when -----------------------------------------------------------------

    def _at(self, place: int) -> tuple[Game, int, bool]:
        """The game, seat and mirroring of a place."""
        number, i = divmod(place, len(self.seats))
        if self._order is None or self._order[0] != number:
            order = np.arange(len(self.seats))
            if self.shuffle:
                order = np.random.default_rng([self.seed, number, 1]).permutation(order)
            self._order = number, order
        g, seat = self.seats[self._order[1][i]]
        # One draw for a whole game.
        drawn = np.random.default_rng([self.seed, number, 2, g]).random()
        return self.games[g], seat, bool(drawn < self.mirror_probability)

    def _read(self, place: int) -> tuple[SeatStream, bool]:
        game, seat, mirrored = self._at(place)
        if place not in self._ahead:
            self._ahead[place] = self._reader.submit(self.data.read, game, seat)
        read = self._ahead.pop(place).result()
        return read, mirrored

    def _read_ahead(self, count: int = 2) -> None:
        for place in range(self.next, min(self.next + count, self.passes * len(self.seats))):
            if place not in self._ahead:
                game, seat, _ = self._at(place)
                self._ahead[place] = self._reader.submit(self.data.read, game, seat)

    def _take(self, lane: int) -> bool:
        """Gives a lane the next game; false when there is none."""
        while self.next < self.passes * len(self.seats):
            place = self.next
            self.next += 1
            try:
                self._open[lane] = self._read(place)
            except Exception as error:  # one damaged file must not end a run of weeks
                self._failures += 1
                self.say(f"skipped a game: {error}")
                if self._failures > 20 + self.next // 20:
                    raise RuntimeError("too many games cannot be read") from error
                continue
            self.places[lane] = place, 0
            self._read_ahead()
            return True
        return False

    # -- batches -------------------------------------------------------------------------------

    @property
    def finished(self) -> bool:
        over = self.next >= self.passes * len(self.seats)
        return over and all(place is None for place in self.places)

    def batch(self, first: int = 0, last: int | None = None) -> Batch:
        """The next chunk of the lanes from ``first`` up to ``last``."""
        la, length = self.data.layout, self.length
        lanes = range(first, len(self.places) if last is None else last)
        parts, starts = [], np.zeros((len(lanes), length), bool)
        for b, lane in enumerate(lanes):
            t = 0
            while t < length and (self.places[lane] is not None or self._take(lane)):
                (place, at), (game, mirrored) = self.places[lane], self._open[lane]
                count = min(length - t, len(game) - at)
                starts[b, t] = at == 0
                chunk = game.chunk(at, at + count, self.mirror if mirrored else None)
                parts.append((b, t, count, game, chunk))
                t, at = t + count, at + count
                self.places[lane] = (place, at)
                if at == len(game):
                    self.places[lane] = self._open[lane] = None

        shape = len(lanes), length
        widest = max((c["obs"].shape[-1] for *_, c in parts), default=la.header_ints)
        whole = {
            "obs": np.zeros((*shape, max(widest, la.header_ints + la.entity_ints)), np.int32),
            "enemy": np.zeros((*shape, la.header_ints), np.int32),
            "mask": np.zeros((*shape, la.actions), bool),
            "action": np.zeros(shape, np.int64),
            "full": np.zeros(shape, bool),
            "p_act": np.zeros(shape, np.float32),
            "p_option": np.zeros((*shape, la.options), np.float32),
            "p_tile": np.zeros((*shape, la.tiles), np.float16),
        }
        valid = np.zeros(shape, bool)
        weight, outcome = np.zeros(shape, np.float32), np.full(shape, np.nan, np.float32)
        number = np.zeros(shape, np.int64)
        for b, t, count, game, chunk in parts:
            where = b, slice(t, t + count)
            for name, values in chunk.items():
                whole[name][where][..., : values.shape[-1] if values.ndim > 1 else None] = values
            valid[where], weight[where] = True, game.weight
            number[where] = self._number[game.game.file]
            if game.outcome is not None:
                outcome[where] = game.outcome
        whole.update(start=starts, valid=valid, weight=weight, outcome=outcome, game=number)
        return Batch(**{name: torch.from_numpy(values) for name, values in whole.items()})

    # -- resuming ------------------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {"next": self.next, "places": [list(p) if p else None for p in self.places]}

    def load_state_dict(self, state: dict) -> None:
        if len(state["places"]) != len(self.places):
            raise ValueError("the saved position has another number of lanes")
        self.next = state["next"]
        self.places = [tuple(p) if p else None for p in state["places"]]
        self._open = [self._read(place[0]) if place else None for place in self.places]
        self._read_ahead()

    def close(self) -> None:
        self._reader.shutdown(cancel_futures=True)
