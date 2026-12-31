"""One PPO run (docs/adr/0018): play, learn, apply the rules, and keep all of it.

Its folder holds the setting, the last checkpoint and some older ones, every promoted version, the
record, the curves and the status. Made again on the same folder it goes on from the last
checkpoint; only the games in play are lost.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from .bots import Bots
from .cardtable import CardTable
from .decks import CardFacts, training_decks
from .generate import check_rules
from .layout import Layout
from .league import STEPS, Event, League, mean
from .model import Model
from .pace import Pace
from .ppo import SUMS, Learner, numbers
from .ppoconfig import PPOConfig
from .runrecord import RunRecord, commit, hardware, replace_text, save_whole
from .schedule import seed_of
from .selfplay import Decks, SelfPlay
from .teachers import TeacherEntry

HOUR, DAY = 3600.0, 86400.0


class AlarmError(RuntimeError):
    """The run went wrong twice, or was already stopped for that: a person must look at it."""


def thin_out(files: Mapping[str, float], now: float, newest: int = 4) -> list[str]:
    """Which old checkpoints to delete, given when each was written. Kept are the newest few, the
    first of each day for a week, of each week for eight, and of each four weeks after that."""
    by_age = sorted(files, key=files.get, reverse=True)
    kept, buckets = set(by_age[:newest]), {}
    for name in reversed(by_age):
        age, period = now - files[name], 28 * DAY
        if age < 7 * DAY:
            period = DAY
        elif age < 56 * DAY:
            period = 7 * DAY
        buckets.setdefault((period, files[name] // period), name)
    return [name for name in by_age if name not in kept | set(buckets.values())]


class PPOTrainer:
    def __init__(
        self,
        folder: str | Path,
        config: PPOConfig,
        table: CardTable,
        facts: Mapping[str, CardFacts],
        open_battle: Callable[[], Any],
        *,
        start_from: str | Path | None = None,
        bots: Sequence[TeacherEntry] = (),
        data_version: str | None = None,
        about: Mapping[str, str] | None = None,
        device: str | torch.device = "cpu",
        pace: Pace | None = None,
        change: str | None = None,
        say: Callable[[str], None] = print,
    ):
        """``open_battle`` opens one battle by the rules, with crforge's fields if a bot reads
        them. ``about`` are facts for the record, such as crforge's release."""
        self.folder, self.config, self.say = Path(folder), config, say
        self.device, self.table = torch.device(device), table
        (self.folder / "versions").mkdir(parents=True, exist_ok=True)
        self.record = RunRecord(self.folder, self.folder.resolve().name)
        self.state_file, self.alarm = self.folder / "state.pt", self.folder / "alarm.txt"
        self.waiting = self.folder / "decision-needed.txt"
        self.pace = pace or Pace(self.folder, replace(config.limits, hot_c=None, free_gb=0))
        if self.alarm.exists() and not change:
            raise AlarmError(f"{self.alarm.read_text(encoding='utf-8').strip()}\nTo go on all the "
                             "same, say why (--change)")  # fmt: skip
        saved, changed = self._saved(change)
        if saved is None and start_from is None:
            raise ValueError("a new run needs weights to start from")

        first = open_battle()
        if data_version is not None:
            check_rules(first, data_version)
        self.layout = Layout(first.metadata)
        self.bots = None
        if config.opponents.bots:
            self.bots = Bots(bots, first, config.play.battles, config.play.bot_processes,
                             config.play.bot_threads)  # fmt: skip
        self.league = League(config, self.bots.names if self.bots else ())
        self.updates = self.seen = 0
        self.coolings, self.paused_seconds = 0, 0.0
        self.cards_then: Counter = Counter()
        """the cards played before anything but the value had learned"""
        self.cards_lately: deque[Counter] = deque(maxlen=5)
        self.measured, self.measuring = 0, 0
        """the decisions at the last measurement of the way from imitation, and the updates that
        are left of the present one"""
        self.free = torch.zeros(len(SUMS), dtype=torch.float64)
        """the sums of the warm-up, which say how freely it moves before it learns"""
        self.apart: list | None = None
        """how far it was from imitation when last measured, and at which decision"""
        if saved is None:
            self.model = self._load(Path(start_from))
        else:
            self.league.load(saved["league"])
            self.updates, self.seen = saved["updates"], saved["seen"]
            self.cards_then = Counter(saved["cards_then"])
            self.cards_lately.extend(Counter(c) for c in saved["cards_lately"])
            self.measured, self.apart, self.free = saved["measured"], saved["apart"], saved["free"]
            self.model = self._load(self.folder / self.league.best["file"])
            self.model.load_state_dict(saved["model"])
        self.model.to(self.device).eval()
        seed = seed_of(config.seed, "update", self.updates)
        torch.manual_seed(seed)
        self.learner = Learner(self.model, config.learning, seed)
        if saved is None:
            self._begin(start_from, bots, about or {})
        else:
            self.learner.load(saved["optimizer"])
            self._resume(changed, change, saved)
        self.learner.warm_up(self.warming_up)

        opened = [first]
        if self.bots is not None:
            self.bots.describe()
        self.play = SelfPlay(
            config, self.model, self.league, table, lambda: opened.pop() if opened else
            open_battle(), Decks(config.seed, sum(self.league.started.values()), config, facts),
            self._version, self.bots, seed=seed, wait=self._wait, say=say,
        )  # fmt: skip
        self.reference: Model | None = None
        self.reference_state = None
        self.sums = torch.zeros(len(SUMS), dtype=torch.float64)
        self.last: dict[str, float] = {}
        self.lately = Counter()
        self.kinds: list[dict[str, float]] = []
        self._speeds: deque[tuple[float, int]] = deque([(self._clock(), self.seen)], maxlen=60)
        self._saved_at = time.monotonic()
        self._status_at = -math.inf

    # -- starting and going on ---------------------------------------------------------------

    @property
    def warming_up(self) -> bool:
        return self.seen < self.config.learning.warmup

    def _load(self, path: Path) -> Model:
        model = Model.load(path, self.layout, self.table)
        # Hiding stats would make the learner see another game than the player did.
        model.config = replace(model.config, stat_hide_probability=0.0)
        return model

    def _version(self, number: int) -> Model:
        return self._load(self.folder / self.league.versions[number]["file"])

    @property
    def tie(self) -> float:
        """How strongly the network is held to imitation: from the end of the warm-up it falls in
        a straight line to exactly 0."""
        c = self.config.launch
        if self.warming_up:
            return 0.0  # nothing it could hold is learning
        since = self.seen - self.league.versions[0]["decisions"]
        return c.strength * max(0.0, 1 - since / c.decisions) if c.decisions else 0.0

    def _mind_reference(self) -> None:
        """Has the imitation at hand while it holds the network or its distance is measured, and
        not a moment longer."""
        c, play = self.config.launch, self.play
        if self.warming_up:
            play.reading = True  # so that it can go on with these games when the launch begins
            return
        tied, measuring = self.tie > 0, self.measuring > 0
        if tied:
            self.measured = self.seen
        elif self.measuring:
            self.measuring -= 1
            if not self.measuring:
                self.measured = self.seen
        elif c.measure_every and self.seen - self.measured >= c.measure_every:
            self.measuring = c.measure_updates
        wanted = tied or self.measuring > 0
        if wanted and self.reference is None:
            self.reference = play.versions.get(0) or self._version(0).to(self.device).eval()
            # While tied this is right after the warm-up, whose games the same moves were made in,
            # or all games are new. A measurement only follows games from their start.
            self.reference_state = (
                tuple(part.clone() for part in play.state) if tied
                else self.model.initial_state(len(play.start))
            )  # fmt: skip
        elif not wanted and (self.reference is not None or play.reading):
            self.reference = self.reference_state = None
            play.read_no_more()
            if not measuring:
                self._log("the tie to imitation is 0 and the imitation is unloaded: from here on "
                          "the network learns from its own games alone")  # fmt: skip
        play.reading = wanted

    def _saved(self, change: str | None) -> tuple[dict | None, dict]:
        file, new = self.folder / "config.json", self.config.flat()
        saved, changed = None, {}
        if self.state_file.exists():
            old = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
            changed = {k: (old.get(k), v) for k, v in new.items() if old.get(k) != v}
            if changed and not change:
                raise ValueError(
                    "the setting is not the run's: "
                    + ", ".join(f"{k} was {a}, now {b}" for k, (a, b) in changed.items())
                    + ". To change it, say why (--change)"
                )
            saved = torch.load(self.state_file, map_location="cpu", weights_only=True)
        replace_text(file, json.dumps(new, indent=2))
        return saved, changed

    def _begin(self, start_from, bots: Sequence[TeacherEntry], about: Mapping[str, str]) -> None:
        lines = ["none"]
        if bots and self.bots:
            lines = ["| Bot | Temperature | Weights (SHA-256) | Licence |", "|---|---|---|---|"]
            lines += [f"| {b.name} | {b.temperature:g} | {self.bots.hashes[b.name][:12]} "
                      f"| {b.license} |" for b in bots]  # fmt: skip
        self.record.begin(
            setting=self.config.flat(),
            data={"games": "played as it learns", "opponents": self.config.opponents.shares()},
            facts={
                "Code": commit(),
                "crforge data": str(self.layout.data_version),
                **about,
                "Hardware": hardware(self.device),
                "Parameters": f"{self.model.parameter_counts()['total']:,}",
                "Starting weights": Path(start_from).name,
            },
            teachers="\n".join(lines),
        )
        name = self._write_version(0)
        self.league.add(name, 0, f"the starting weights, {Path(start_from).name}")
        self._log("started; until "
                  f"{self.config.learning.warmup:,} decisions only the value learns")  # fmt: skip

    def _resume(self, changed: Mapping, change: str | None, saved: Mapping) -> None:
        self.record.rewind(self.updates)
        self._log(f"went on, code {commit()}")
        if names := self.record.set_aside(self.updates):
            self._log(f"moved to abandoned/, as from after this point: {', '.join(names)}")
        if changed:
            what = ", ".join(f"{k} from {a} to {b}" for k, (a, b) in changed.items())
            self._log(f"**changed** {what}. Why: {change}")
            if "reward.tower" in changed and changed["reward.tower"][0]:
                before, now = changed["reward.tower"]
                self.league.tower *= now / before
                self._log(f"tower bonus now {self.league.tower:.4g} a tower")
            for step in STEPS:
                if f"explore.{step}" in changed:
                    self.league.bonus[step] = changed[f"explore.{step}"][1]
            if "learning.rate" in changed:
                self.league.rate = changed["learning.rate"][1]
        elif change:
            self._log(f"**note** {change}")
        if self.alarm.exists():
            self.alarm.unlink()
            self.league.returns = 0
        self.say(f"going on from update {self.updates:,}, {self.seen:,} decisions")

    def _log(self, text: str) -> None:
        self.record.log(self.updates, self.seen, text)

    # -- keeping -----------------------------------------------------------------------------

    def _write_version(self, number: int) -> str:
        """Writes the present weights for good."""
        name = f"versions/version-{number:03d}-{self.seen:011d}.pt"
        path = self.folder / name
        scratch = path.with_suffix(".new")
        self.model.save(scratch)
        os.replace(scratch, path)
        return name

    def save(self) -> None:
        save_whole(
            {
                "model": self.model.state_dict(),
                "optimizer": self.learner.optimizer.state_dict(),
                "league": self.league.state(), "updates": self.updates, "seen": self.seen,
                "cards_then": dict(self.cards_then),
                "cards_lately": [dict(c) for c in self.cards_lately],
                "measured": self.measured, "apart": self.apart, "free": self.free,
            },
            self.state_file,
        )  # fmt: skip
        backup = self.folder / f"state-{self.updates:07d}.pt"
        backup.unlink(missing_ok=True)
        os.link(self.state_file, backup)  # the same file twice, until the next one is written
        files = {f.name: f.stat().st_mtime for f in self.folder.glob("state-*.pt")}
        for name in thin_out(files, time.time()):
            (self.folder / name).unlink()
        self._saved_at = time.monotonic()

    # -- the run -----------------------------------------------------------------------------

    def run(self, decisions: int | None = None) -> str:
        """Goes on until asked to stop, or to so many ``decisions`` in all. Why it ended."""
        try:
            while decisions is None or self.seen < decisions:
                if not self._round():
                    break
            reason = self.pace.reason or f"{decisions:,} decisions done"
            self.save()
            self._log(f"stopped ({reason})")
            self._status(f"stopped ({reason})", now=True)
            return reason
        finally:
            self.close()

    def close(self) -> None:
        self.pace.close()
        self.play.close()
        if self.bots is not None:
            self.bots.close()

    def _round(self) -> bool:
        """One rollout and one update. False if the run is to stop."""
        warm, c = self.warming_up, self.config
        self.play.counting = not warm
        self._mind_reference()
        tie = 0.0 if warm else self.tie
        started = self._clock()
        self._status("warming up the value" if warm else "playing")
        roll = self.play.collect()
        if roll is None:
            return False
        played = self._clock()
        self._status("warming up the value" if warm else "learning")
        update = self.learner.update(
            roll, tower=self.league.tower, discount=c.reward.discount, gae=c.reward.gae,
            rate=c.learning.warmup_rate if warm else self.league.rate, length=c.play.length,
            bonus=self.league.bonus, tie=tie, reference=self.reference,
            reference_state=self.reference_state, warm_up=warm, wait=self._wait,
        )  # fmt: skip
        self.updates += 1
        self.seen += int(roll.ours.sum())
        self._speeds.append((self._clock(), self.seen))
        self.sums += update.sums.cpu()
        self.kinds.append({
            "early": float(update.early), "kl_last": update.kl, "norm": update.norm,
            "ratio_error": update.ratio_error,
            "value_explained": update.explained, "play_seconds": played - started,
            "learn_seconds": self._clock() - played,
        })  # fmt: skip
        events = self._rules(warm, update)
        if self.updates % c.keeping.report_updates == 0:
            self._report()
        if events or time.monotonic() - self._saved_at > 60 * c.keeping.save_minutes:
            self.save()
        if self.device.type == "cuda":
            # As in the imitation trainer: memory once taken for a crowded board is given back,
            # before the driver starts to lend the computer's own, which is slow.
            whole = torch.cuda.get_device_properties(self.device).total_memory
            if torch.cuda.memory_reserved(self.device) > 0.85 * whole:
                torch.cuda.empty_cache()
        return True

    def _rules(self, warm: bool, update) -> list[Event]:
        league, events = self.league, []
        if warm:
            if not update.finite:
                self._stop_for_good(Event("alarm", "**stopped**: a loss was not finite while only "
                                          "the value learned"))  # fmt: skip
            self.free += update.sums.cpu()
            if not self.warming_up:
                self.league.levels = _entropies(self.free)
                self.cards_then += self.play.cards
                self.learner.warm_up(False)
                self.learner.reset()
                league.settle(self._write_version(0), self.seen)
                bots = ", ".join(f"{name} {mean(s):.0%} in {len(s)}"
                                 for name, s in league.against_bots.items() if s)  # fmt: skip
                self._log("the warm-up is over: now the whole network learns. The value foresees "
                          f"{self._foresees()} of the results. Score against the "
                          f"bots: {bots or 'not met'}. The entropy of each step, and its floor: "
                          + ", ".join(f"{k} {league.levels[k]:.3f}, {league.floor(k):.3f}"
                                      for k in STEPS))  # fmt: skip
                events.append(Event("begins", ""))
            return events
        if not update.finite:
            events.append(self._go_back("a loss or gradient was not finite"))
            return events
        league.after_update(update.kl)
        league.explore(_entropies(update.sums))
        if league.lost_it():
            events.append(self._go_back(league.why_back()))
        elif league.ready():
            name = self._write_version(len(league.versions))
            events.append(league.promoted(name, self.seen))
            self.waiting.unlink(missing_ok=True)
        elif (event := league.plateau(self.seen)) is not None:
            events.append(event)
        for event in events:
            if event.kind != "back":  # said already
                self._log(event.text)
            self.say(event.text)
            if event.kind == "waiting":
                replace_text(self.waiting, event.text + "\n")
        return events

    def _go_back(self, why: str) -> Event:
        event = self.league.go_back(why)
        best = torch.load(self.folder / self.league.best["file"], map_location="cpu",
                          weights_only=True)  # fmt: skip
        self.model.load_state_dict(best["weights"])
        self.learner.reset()
        self.play.restart()
        if event.kind == "alarm":
            self._stop_for_good(event)
        self._log(event.text)
        return event

    def _stop_for_good(self, event: Event) -> None:
        self._log(event.text)
        self.save()
        replace_text(self.alarm, event.text + "\n")
        self._status("ALARM: " + event.text, now=True)
        raise AlarmError(event.text)

    # -- telling -----------------------------------------------------------------------------

    def _clock(self) -> float:
        return time.monotonic() - self.paused_seconds

    def _wait(self) -> bool:
        """Sleeps as long as the pace asks for. False if the run is to stop."""
        why = None

        def tell() -> None:
            nonlocal why
            first = why is None
            if first:
                self.say(f"idle: {self.pace.idle}")
                if self.pace.idle == "pause file" and self.device.type == "cuda":
                    torch.cuda.empty_cache()  # leave the card to whoever paused
            why = self.pace.idle
            self._status(f"idle ({why})", now=first)

        started = time.monotonic()
        go_on = self.pace.wait(tell)
        if why == "pause file":
            self.paused_seconds += time.monotonic() - started
        elif why is not None:
            self.coolings += 1
        return go_on

    def speed(self) -> float:
        """Learned decisions a second lately, with the rests, without the pauses."""
        (first, a), (last, b) = self._speeds[0], self._speeds[-1]
        return (b - a) / max(last - first, 1e-9)

    def _report(self) -> None:
        league, tally = self.league, self.play.tally
        rounds, self.kinds = self.kinds, []
        seats = tally["our_seats"] or math.nan
        self.last = {
            **{k: mean([r[k] for r in rounds]) for k in rounds[0]},
            **numbers(self.sums),
            "ratio_error": max(r["ratio_error"] for r in rounds),
            "value_foresees": self.play.value_explained(),
            "cards_a_game": tally["cards"] / seats,
            "abilities_a_game": tally["abilities"] / seats,
            "wasted_a_game": tally["wasted"] / seats,
            "games": sum(n for k, n in league.games_against.items()),
            "discarded": sum(self.play.discarded.values()),
        }
        if self.device.type == "cuda":
            self.last["gpu_mb"] = torch.cuda.max_memory_reserved(self.device) / 2**20
            torch.cuda.reset_peak_memory_stats(self.device)
        self.last["ram_mb"] = _resident_mb()
        if math.isfinite(self.last["kl_imitation"]):
            self.apart = [self.last["kl_imitation"], self.seen]
        self.record.curve({
            "step": self.updates, "seen": self.seen, "warming_up": int(self.warming_up),
            "speed": self.speed(), "degrees": self.pace.degrees or 0, "version":
            league.best["number"], "rate": league.rate, "tower": league.tower,
            "tie": self.tie, **{f"bonus_{k}": v for k, v in league.bonus.items()},
            "score_best": mean(league.against_best), "games_best": len(league.against_best),
            **{f"score_{name}": s for name, s in self._bot_scores().items()}, **self.last,
        })  # fmt: skip
        cards = self.play.cards
        self.cards_lately.append(Counter(cards))
        if self.warming_up:
            self.cards_then += cards
        names = sorted({card for deck in training_decks() for card in deck.cards})
        total = max(sum(cards.values()), 1)
        self.record.curve(
            {"step": self.updates, "seen": self.seen, "plays": sum(cards.values()),
             **{name: cards[name] / total for name in names}}, self.record.cards,
        )  # fmt: skip
        self.sums.zero_()
        self.play.tally, self.play.cards = Counter(), Counter()
        self._status("training", now=True)
        self.say(self.text().replace("\n", " | "))

    def _bot_scores(self) -> dict[str, float]:
        return {name: mean(scores) for name, scores in self.league.against_bots.items()}

    def _foresees(self) -> str:
        share = self.play.value_explained()
        return "an unknown share" if math.isnan(share) else f"{share:.0%}"

    def fading_cards(self, most: int = 5) -> list[tuple[str, float]]:
        """The cards played least often compared with the first version, and by what factor."""
        now = sum(self.cards_lately, Counter())
        whole, before = sum(now.values()), sum(self.cards_then.values())
        if not whole or not before:
            return []
        change = {
            name: (now[name] + 1) / (whole + 1) / ((n + 1) / (before + 1))
            for name, n in self.cards_then.items()
        }
        return sorted(change.items(), key=lambda item: item[1])[:most]

    def text(self) -> str:
        """Where the run stands, for a person."""
        league, n = self.league, self.last
        games = league.games_against

        def share(scores) -> str:
            return f"{mean(scores):.0%} ({len(scores)})" if scores else "- (0)"

        older = ", ".join(f"v{k} {share(s)}" for k, s in sorted(league.against_older.items()))
        lines = [
            f"decisions {self.seen:,}, {self.speed():.0f}/s | updates {self.updates:,} | games "
            f"{sum(games.values()):,} | best: version {league.best['number']} of "
            f"{league.best['decisions']:,} decisions | GPU "
            + (f"{self.pace.degrees:.0f} C" if self.pace.degrees is not None else "not read")
            + f", working {self.pace.share:.0%} of the time, cooled down {self.coolings} times",
            f"score (games counted): best {share(league.against_best)}, older {older or '-'}",
            "bots: " + (", ".join(f"{k} {share(s)}" for k, s in league.against_bots.items())
                        or "none"),
        ]  # fmt: skip
        if n:
            shown = {k: "-" if math.isnan(v) else f"{v:.{places}{kind}}" for keys, places, kind in (
                (("kl_last", "entropy_act", "entropy_card", "entropy_tile"), 4, "f"),
                (("clip_share", "early", "value_explained", "value_foresees"), 0, "%"),
                (("cards_a_game", "abilities_a_game", "wasted_a_game"), 1, "f"),
            ) for k in keys for v in (n[k],)}  # fmt: skip
            apart = "not measured yet"
            if self.apart is not None:
                apart = f"{self.apart[0]:.4f} at {self.apart[1]:,} decisions"
            lines += [
                "KL to the player at an update's end {kl_last}, updates ended early {early}, "
                "clipped {clip_share}".format(**shown)
                + f" | rate {league.rate:.3g} | tower bonus {league.tower:.3g}",
                f"imitation: tied with strength {self.tie:.3g}, KL {apart}",
                "exploration (entropy, floor, bonus): "
                + ", ".join(
                    f"{k} {shown[f'entropy_{k}']} {league.floor(k) if league.levels else 0:.4f} "
                    f"{league.bonus[k]:.2g}" + league.held(k)
                    for k in STEPS
                ),
                "value explains {value_explained} of the returns, foresees {value_foresees} of the "
                "results".format(**shown),
                "a game: {cards_a_game} cards, {abilities_a_game} abilities, {wasted_a_game} "
                "elixir wasted".format(**shown)
                + f" | discarded games {n['discarded']:.0f}",
            ]
        if not self.warming_up and (fading := self.fading_cards()):
            lines.append("cards played least, as a share of what they were at the start: "
                         + ", ".join(f"{name} {x:.0%}" for name, x in fading))  # fmt: skip
        return "\n".join(lines)

    def _status(self, what: str, now: bool = False) -> None:
        if not now and time.monotonic() - self._status_at < 60:
            return
        self._status_at = time.monotonic()
        if self.waiting.exists():
            what += ": " + self.waiting.read_text(encoding="utf-8").strip()
        replace_text(self.folder / "status.txt",
                     f"{datetime.now():%Y-%m-%d %H:%M:%S} | {what}\n{self.text()}\n")  # fmt: skip


def _entropies(sums: torch.Tensor) -> dict[str, float]:
    told = numbers(sums)
    return {step: told[f"entropy_{step}"] for step in STEPS}


def _resident_mb() -> float:
    try:
        text = Path("/proc/self/status").read_text(encoding="utf-8")
        return int(text.split("VmRSS:")[1].split()[0]) / 1024
    except (OSError, IndexError, ValueError):
        return 0.0
