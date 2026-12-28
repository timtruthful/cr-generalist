"""Training the network to copy the teachers' recorded games (docs/adr/0002).

One :class:`Trainer` is one run. Its folder holds everything of it: the setting, the list of
games, the last checkpoint, the weights kept, a backup of the checkpoint with each of them, the
curves, the record and the status line. Made again on the same folder it goes on from the last
checkpoint, with the same numbers as if it had never stopped.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from .cardtable import CardTable
from .config import preset
from .imitation import GAME_SUMS, LossWeights, imitation_loss, no_sums, report
from .loader import Game, GameSet, Lanes, summary, teachers_table
from .mirror import Mirror
from .model import Model
from .pace import Limits, Pace
from .runrecord import RunRecord, StatusLine, commit, hardware, save_whole


@dataclass(frozen=True)
class TrainConfig:
    """What makes the run what it is. A change to it during a run needs a reason."""

    size: str = "large"
    lanes: int = 3
    """games read side by side in one forward and backward pass"""
    length: int = 64
    """decisions of each lane in it; the memory learns across no more than these"""
    accumulate: int = 11
    """such passes, each over its own lanes, to one step of the optimizer"""
    passes: int = 3
    """over the games"""
    learning_rate: float = 3e-4
    final_rate: float = 0.05
    """the learning rate at the end, as a share of the highest"""
    warmup_steps: int = 500
    weight_decay: float = 0.01
    clip: float = 1.0
    option_weight: float = 1.0
    tile_weight: float = 1.0
    value_weight: float = 0.1
    mirror: float = 0.5
    stat_hiding: float | None = None
    """how often a card's stats are hidden; None leaves it to the network's own setting"""
    amp: str = "off"
    """mixed precision on the GPU: off, float16 or bfloat16. On a GTX 1650 off is the fastest
    as well as the most exact: cuDNN has no bfloat16 convolutions there, so they are worked out one
    map at a time, and its float16 ones are slower still, with gradients that are not finite"""
    seed: int = 0
    ratings: str = "corrected"
    """what the teachers' weights come from: corrected by the results of these games
    (docs/adr/0017), or published"""
    check_share: float = 0.02
    """of the games, kept from training to check with"""
    check_games: int = 40
    """of those, how many are read at each check; the last check reads them all"""
    report_every: int = 50
    """steps, for a row of the curves"""
    check_every: int = 1000
    keep_every: int = 2500
    """steps between the weights that are kept for good, each with a backup of the checkpoint"""


FIXED = ("size", "lanes", "length", "accumulate", "seed", "ratings", "check_share")
"""cannot change during a run: the position in the data, the weights in the loss or the
network depend on them"""


class NotFiniteError(RuntimeError):
    """Too many steps in a row had a loss or gradient that was not finite."""


class Trainer:
    def __init__(
        self,
        folder: str | Path,
        data_folder: str | Path,
        table: CardTable,
        config: TrainConfig,
        *,
        device: str | torch.device = "cpu",
        pace: Pace | None = None,
        read_slice: int = 0,
        save_minutes: float = 5.0,
        start_from: str | Path | None = None,
        change: str | None = None,
        say=print,
    ):
        self.folder, self.device, self.say = Path(folder), torch.device(device), say
        self.folder.mkdir(parents=True, exist_ok=True)
        self.save_minutes, self._saved_at = save_minutes, time.monotonic()
        self.state_file = self.folder / "state.pt"
        self.record = RunRecord(self.folder, self.folder.resolve().name)
        saved = self._saved(config, change)
        self.config = config

        listed = self.folder / "games.json"
        data = GameSet.load(listed, data_folder) if listed.exists() else None
        # A run stopped before its first checkpoint may start again with the other ratings.
        if data is None or (data.corrected is None) != (config.ratings == "published"):
            say("listing the games")
            data = GameSet.scan(data_folder, config.ratings)
            data.save(listed)
        if data.unreadable:
            say(f"{len(data.unreadable)} files could not be read, the first: {data.unreadable[0]}")
        self.data, self.layout, self.table = data, data.layout, table
        self.train_games, self.check_games = data.split(config.check_share)

        torch.manual_seed(config.seed)
        if start_from is not None and saved is None:
            self.model = Model.load(start_from, self.layout, table)
        else:
            changes = {}
            if config.stat_hiding is not None:
                changes["stat_hide_probability"] = config.stat_hiding
            self.model = Model(preset(config.size, **changes), self.layout, table)
        self.model.read_slice = read_slice
        self.model.to(self.device).train()
        fused = True if self.device.type == "cuda" else None
        groups = _groups(self.model, config.weight_decay)
        self.optimizer = torch.optim.AdamW(groups, lr=0.0, fused=fused)
        amp = config.amp if self.device.type == "cuda" else "off"
        self.cast = {
            "device_type": self.device.type,
            "enabled": amp != "off",
            "dtype": torch.float32 if amp == "off" else getattr(torch, amp),
        }
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=amp == "float16", init_scale=2.0**12, growth_interval=500
        )
        self.weights = LossWeights(config.option_weight, config.tile_weight, config.value_weight)
        self.lanes = Lanes(
            data, self.train_games, lanes=config.lanes * config.accumulate, length=config.length,
            passes=config.passes, seed=config.seed, mirror=Mirror(self.layout, table),
            mirror_probability=config.mirror, say=say,
        )  # fmt: skip
        self.memory = [self.model.initial_state(config.lanes) for _ in range(config.accumulate)]
        self.step = self.seen = self.skipped = 0
        self.sums = no_sums(self.device)
        self.norms = [0.0, 0]
        self.not_finite_in_a_row = 0
        self._kept: int | None = None
        """the step whose weights this process wrote last"""
        self.pace = pace or Pace(self.folder, Limits(hot_c=None, free_gb=0))
        self.status = StatusLine(self.folder / "status.txt", self.lanes.total)
        self.coolings, self.cooling_seconds, self.paused_seconds = 0, 0.0, 0.0
        """how often the heat stopped the work, and how long that and the pauses took"""

        if saved is None:
            self._begin(start_from)
        else:
            self._resume(saved, change)

    # -- starting and resuming -----------------------------------------------------------------

    def _saved(self, config: TrainConfig, change: str | None) -> dict | None:
        """The checkpoint to go on from, once it is clear that the setting is still the run's."""
        file = self.folder / "config.json"
        self._changed = {}
        if file.exists() and self.state_file.exists():
            old = {"ratings": "published", **json.loads(file.read_text(encoding="utf-8"))}
            new = asdict(config)
            self._changed = {k: (old.get(k), v) for k, v in new.items() if old.get(k) != v}
            if fixed := [k for k in self._changed if k in FIXED]:
                raise ValueError(f"a run cannot change its {', '.join(fixed)}; start a new one")
            if self._changed and not change:
                raise ValueError(
                    "the setting is not the run's: "
                    + ", ".join(f"{k} was {a}, now {b}" for k, (a, b) in self._changed.items())
                    + ". To change it, say why (--change)"
                )
            saved = torch.load(self.state_file, map_location="cpu", weights_only=True)
        else:
            saved = None
        file.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        return saved

    def _begin(self, start_from) -> None:
        self.record.begin(
            setting={**asdict(self.config), "network": asdict(self.model.config)},
            data={
                "training": summary(self.train_games),
                "checking": summary(self.check_games) if self.check_games else {"games": 0},
                "unreadable_files": len(self.data.unreadable),
            },
            facts={
                "Code": commit(),
                "crforge data": str(self.layout.data_version),
                "Hardware": hardware(self.device),
                "Parameters": f"{self.model.parameter_counts()['total']:,}",
                "Starting weights": Path(start_from).name if start_from else "none, from scratch",
            },
            teachers=teachers_table(self.data.games, self.data.corrected),
        )
        self.record.log(0, 0, "started")
        self._set_aside()

    def _resume(self, saved: dict, change: str | None) -> None:
        cards = self.model.cards
        if [saved["names"], saved["forms"]] != [cards.names, cards.forms]:
            raise ValueError("the card table is not the one the run started with")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        if self.scaler.is_enabled() and saved["scaler"]:
            self.scaler.load_state_dict(saved["scaler"])
        for group, decay in zip(self.optimizer.param_groups, (self.config.weight_decay, 0.0),
                                strict=True):  # fmt: skip
            group["weight_decay"] = decay
        self.lanes.load_state_dict(saved["lanes"])
        self.memory = [tuple(p.to(self.device) for p in state) for state in saved["memory"]]
        self.step, self.seen, self.skipped = saved["step"], saved["seen"], saved["skipped"]
        self.sums, self.norms = saved["sums"].to(self.device), saved["norms"]
        torch.set_rng_state(saved["random"])
        if self.device.type == "cuda" and saved["random_cuda"] is not None:
            torch.cuda.set_rng_state(saved["random_cuda"], self.device)
        self.record.rewind(self.step)
        self.record.log(self.step, self.seen, f"went on, code {commit()}")
        self._set_aside()
        if self._changed:
            what = ", ".join(f"{k} from {a} to {b}" for k, (a, b) in self._changed.items())
            self.record.log(self.step, self.seen, f"**changed** {what}. Why: {change}")
        elif change:
            self.record.log(self.step, self.seen, f"**note** {change}")
        self.say(f"going on from step {self.step:,}, {self.seen:,} of {self.lanes.total:,}")

    def _set_aside(self) -> None:
        """What a run left that went further than this one is now is not this one's."""
        if names := self.record.set_aside(self.step):
            what = f"moved to abandoned/, as from after this step: {', '.join(names)}"
            self.record.log(self.step, self.seen, what)
            self.say(what)

    def save(self) -> None:
        self._save(self.state_file)
        self._saved_at = time.monotonic()

    def _save(self, path: Path) -> None:
        cuda = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        cards = self.model.cards
        save_whole(
            {
                "names": cards.names, "forms": cards.forms, "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                "lanes": self.lanes.state_dict(), "memory": self.memory,
                "step": self.step, "seen": self.seen, "skipped": self.skipped,
                "sums": self.sums, "norms": self.norms,
                "random": torch.get_rng_state(), "random_cuda": cuda,
            },
            path,
        )  # fmt: skip

    def keep(self) -> Path:
        """Writes the weights to a file of their own, and a backup of the checkpoint beside it.
        Files of this step that another process left are replaced: they may be of a stretch that
        was abandoned by going back to a backup."""
        path = self.folder / f"weights-{self.step:07d}.pt"
        if self._kept != self.step:
            scratch = path.with_suffix(".new")
            self.model.save(scratch)
            scratch.replace(path)
            self._save(self.folder / f"state-{self.step:07d}.pt")
            self._kept = self.step
        self.record.log(self.step, self.seen, f"kept {path.name}")
        return path

    # -- training ------------------------------------------------------------------------------

    def rate(self) -> float:
        """The learning rate of the next step: up over the first steps, then down along half a
        cosine by how much of the data is done."""
        c = self.config
        done = min(self.seen / self.lanes.total, 1.0)
        fall = c.final_rate + (1 - c.final_rate) * (1 + math.cos(math.pi * done)) / 2
        return c.learning_rate * fall * min((self.step + 1) / max(c.warmup_steps, 1), 1.0)

    def _forward(self, model: Model, batch, state, by_game=None):
        with torch.autocast(**self.cast):
            enemy = batch.enemy if self.weights.value else None
            out = model.sequence(batch.obs, batch.mask, state, batch.start, enemy)
            loss, sums = imitation_loss(out, batch, self.weights, by_game)
        # A state that is not finite would spoil the rest of its game: keep the one before.
        new = [part.detach().float() for part in out.state]
        sound = torch.stack([part.isfinite().all(-1) for part in new]).all(0)[..., None]
        kept = tuple(torch.where(sound, a, b) for a, b in zip(new, state, strict=True))
        return loss, sums, kept

    def train_step(self) -> None:
        c = self.config
        # A constant, so that a decision weighs the same whatever else is in its batch.
        share = 1 / (c.lanes * c.length * c.accumulate * self.lanes.mean_weight)
        before = self.seen
        self.optimizer.zero_grad(set_to_none=True)
        for part in range(c.accumulate):
            if part:  # a step may take many seconds, too long to heat up unseen
                self._wait()
            batch = self.lanes.batch(part * c.lanes, (part + 1) * c.lanes)
            count = int(batch.valid.sum())
            if not count:
                continue
            batch = batch.to(self.device)
            loss, sums, self.memory[part] = self._forward(self.model, batch, self.memory[part])
            self.scaler.scale(loss * share).backward()
            self.sums += torch.nan_to_num(sums, 0.0, 0.0, 0.0)
            self.seen += count
            if self.device.type == "cuda":  # so that the time worked is known
                torch.cuda.synchronize()
        if self.seen == before:  # the last games could not be read
            return
        self.scaler.unscale_(self.optimizer)
        norm = float(nn.utils.clip_grad_norm_(self.model.parameters(), c.clip))
        for group in self.optimizer.param_groups:
            group["lr"] = self.rate()
        if math.isfinite(norm):
            self.scaler.step(self.optimizer)
            self.norms = [self.norms[0] + norm, self.norms[1] + 1]
            self.not_finite_in_a_row = 0
        else:  # float16 overflowed: the scaler lowers its scale and the next step may do
            self.skipped += 1
            self.not_finite_in_a_row += 1
        self.scaler.update()
        self.step += 1
        if self.device.type == "cuda":
            # Memory taken for one crowded board is kept. Where the driver lends the computer's own
            # memory instead of refusing, as on Windows, all later steps would be slow from it.
            whole = torch.cuda.get_device_properties(self.device).total_memory
            if torch.cuda.memory_reserved(self.device) > 0.85 * whole:
                torch.cuda.empty_cache()
        if self.not_finite_in_a_row >= 25:
            raise NotFiniteError(
                "25 steps in a row were not finite and were skipped, so the weights are as they "
                "were before them. Go on with another --amp, and say why with --change"
            )

    def run(self) -> dict | None:
        """Trains to the end, or until asked to stop. The final numbers, None if stopped."""
        c = self.config
        self.status.progress(self.seen, self.paused_seconds)
        while not self.lanes.finished:
            if not self._wait(between_steps=True):
                return self._stopped()
            self.train_step()
            self.status.progress(self.seen, self.paused_seconds)
            self.status.write("training", self.seen, self.pace)
            if self.step % c.report_every == 0:
                self._report()
            if self.step % c.check_every == 0 and self.check_games:
                if self.check(self.check_games[: c.check_games], "check") is None:
                    # Stopped in the middle of it: it is not made up for.
                    return self._stopped()
            if self.step % c.keep_every == 0:
                self.keep()
            if time.monotonic() - self._saved_at > 60 * self.save_minutes:
                self.save()
        if self.sums[0] > 0:
            self._report()
        self.save()
        final = {"steps": self.step, "trained_on": self.seen, "steps_skipped": self.skipped}
        if self.check_games:
            checked = self.check(self.check_games, "final")
            if checked is None:
                return self._stopped()
            final.update(checked)
        path = self.keep()
        self.record.log(self.step, self.seen, f"finished; final weights {path.name}")
        self.record.numbers("Final numbers, on the games kept from training", final)
        self.status.write("finished", self.seen, self.pace, now=True)
        return final

    def _wait(self, *, between_steps: bool = False) -> bool:
        """Sleeps as long as the pace asks for. False if the run is to stop, which it does once
        the step it is in is done."""
        why = None

        def tell() -> None:
            nonlocal why
            if why is None:
                self.say(f"idle: {self.pace.idle}")
                paused = self.pace.idle == "pause file"
                # Only between two steps is there something to save. Cooling down comes often.
                if between_steps and paused and time.monotonic() - self._saved_at > 60:
                    self.save()
                if paused and self.device.type == "cuda":  # leave the card to whoever paused
                    torch.cuda.empty_cache()
            why = self.pace.idle
            self.status.write(f"idle ({why})", self.seen, self.pace)

        start = time.monotonic()
        go_on = self.pace.wait(tell)
        if why is not None:
            took = time.monotonic() - start
            if why == "pause file":
                self.paused_seconds += took
            else:
                self.coolings, self.cooling_seconds = self.coolings + 1, self.cooling_seconds + took
        return go_on

    def _stopped(self) -> None:
        self.save()
        self.pace.close()
        self.record.log(self.step, self.seen, f"stopped ({self.pace.reason})")
        self.status.write(f"stopped ({self.pace.reason})", self.seen, self.pace, now=True)
        self.say(f"stopped at step {self.step:,}; the same command goes on from here")

    def _row(self, kind: str, numbers: dict, rate: float, norm: float) -> None:
        self.record.curve(
            {
                "kind": kind, "step": self.step, "seen": self.seen, "rate": rate, "norm": norm,
                "skipped": self.skipped, "speed": self.status.speed(), **numbers,
            }
        )  # fmt: skip
        self.say(
            f"{kind:<6} {self.step:>7,}  loss {numbers['loss']:.4f} "
            f"(floor {numbers['loss_floor']:.4f})  act {numbers['act_loss']:.4f} "
            f"(floor {numbers['act_floor']:.4f}, learned {numbers['act_learned']:.0%}, "
            f"recall {numbers['act_recall']:.0%}, precision {numbers['act_precision']:.0%})  "
            f"card {numbers['option_loss']:.3f} ({numbers['option_accuracy']:.0%})  "
            f"tile {numbers['tile_loss']:.3f} ({numbers['tile_accuracy']:.0%}, "
            f"near {numbers['tile_near']:.0%})  value {numbers['value_loss']:.3f}"
        )

    def _report(self) -> None:
        norm = self.norms[0] / self.norms[1] if self.norms[1] else math.nan
        self._row("train", report(self.sums), self.optimizer.param_groups[0]["lr"], norm)
        self.sums, self.norms = no_sums(self.device), [0.0, 0]

    @torch.no_grad()
    def check(self, games: list[Game], kind: str) -> dict | None:
        """The numbers on some games as they were played, neither mirrored nor learned from.
        None if asked to stop meanwhile. Those of the ``final`` check are also written game by
        game, to compare two runs on the same games."""
        lanes = Lanes(
            self.data, games, lanes=self.config.lanes, length=self.config.length, shuffle=False,
            say=self.say,
        )  # fmt: skip
        state, sums = self.model.initial_state(self.config.lanes), no_sums(self.device)
        by_game = None
        if kind == "final":
            by_game = sums.new_zeros(len(games), len(GAME_SUMS))
        self.model.eval()
        try:
            while not lanes.finished:
                if not self._wait():
                    return None
                _, part, state = self._forward(
                    self.model, lanes.batch().to(self.device), state, by_game
                )
                sums += part
                float(sums[0])  # wait for the GPU, so that the time worked is known
                self.status.write(f"{kind} of {len(games)} games", self.seen, self.pace)
        finally:
            self.model.train()
            lanes.close()
        numbers = report(sums)
        self._row(kind, numbers, 0.0, math.nan)
        if by_game is not None:
            self._write_games(games, by_game.tolist())
        return numbers

    def _write_games(self, games: list[Game], by_game: list[list[float]]) -> None:
        """Each game's sums over both seats, in which a decision counts by its seat's weight, as in
        the check's own numbers. ``decisions`` are plain."""
        rows = []
        for game, values in zip(games, by_game, strict=True):
            row = dict(zip(GAME_SUMS, values, strict=True))
            row["decisions"] = int(row["decisions"])
            if row["decisions"]:  # else no seat of it counts, or it could not be read
                loss = sum(values[2:]) / row["can"] if row["can"] else math.nan
                rows.append({"game": game.id, "step": self.step, **row, "loss": loss})
        if rows:
            self.record.games(rows)


def _groups(model: Model, decay: float) -> list[dict]:
    """Weight decay is for the matrices of the layers. The learned vectors of the cards start at
    zero and are left alone: a rare card's would be pulled back between its games."""
    vectors = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    matrices = [p for p in model.parameters() if p.ndim > 1 and id(p) not in vectors]
    others = [p for p in model.parameters() if p.ndim <= 1 or id(p) in vectors]
    return [
        {"params": matrices, "weight_decay": decay},
        {"params": others, "weight_decay": 0.0},
    ]
