"""What a folder of recorded games holds: the text a trial run is judged by."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from .games import RecordedGame, game_files, problems, read_game, read_meta


def points(meta: Mapping[str, Any], seat: int) -> float:
    return {"draw": 0.5, f"seat{seat}": 1.0}.get(meta["result"], 0.0)


def table(head: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    rows = [[str(cell) for cell in row] for row in rows]
    widths = [max(map(len, column)) for column in zip(head, *rows, strict=True)]
    return [
        "  " + "  ".join(
            cell.ljust(w) if i == 0 else cell.rjust(w)
            for i, (cell, w) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in (head, *rows)
    ]  # fmt: skip


def players(metas: Sequence[Mapping[str, Any]]) -> list[str]:
    """How each teacher did and played, a row each."""
    by_teacher = defaultdict(list)
    for m in metas:
        for s, seat in enumerate(m["seats"]):
            by_teacher[seat["teacher"]].append((m, s, seat))

    def played(seat) -> int:
        return sum(seat["plays"].values())

    rows = []
    for name, own in sorted(by_teacher.items()):
        them = [seat for _, _, seat in own]
        plays = sum(map(played, them))
        refused = sum(sum(seat["refused"].values()) for seat in them)
        rows.append([
            name, len(own), f"{fmean(points(m, s) for m, s, _ in own):.1%}",
            f"{plays / len(own):.1f}", f"{fmean(x['abilities'] for x in them):.1f}",
            f"{sum(x['waits'] for x in them) / sum(x['decisions'] for x in them):.1%}",
            f"{fmean(x['mean_elixir'] for x in them):.1f}",
            f"{fmean(x['full_elixir'] for x in them):.1%}",
            f"{refused / max(plays, 1):.2%}", min(map(played, them)),
            f"{fmean(x['weight'] for x in them):.2f}",
        ])  # fmt: skip
    lines = ["teachers (refused: plays that could not run a second after they were given)"]
    lines += table(
        ["", "seats", "score", "cards", "abilities", "waits", "elixir", "full", "refused",
         "fewest cards", "weight"], rows,
    )  # fmt: skip
    return lines


def summary(metas: Sequence[Mapping[str, Any]], size: int, discarded: Sequence[Mapping]) -> str:
    """The numbers over many games."""
    if not metas:
        return "no games"
    n = len(metas)
    seats = [(m, s, seat) for m in metas for s, seat in enumerate(m["seats"])]
    minutes = fmean(m["end_tick"] for m in metas) / 1200
    lines = [
        f"{n} games, {size / 1e9:.2f} GB, {size / n / 1e6:.2f} MB a game, "
        f"{fmean(s['decisions'] for _, _, s in seats):.0f} decisions a seat, "
        f"{minutes:.1f} minutes a game",
        f"swapped decks {fmean(m['swapped'] for m in metas):.1%}, more random "
        f"{fmean(m['more_random'] for m in metas):.1%} of games and "
        f"{fmean(s['more_random'] for _, _, s in seats):.1%} of seats",
        f"seat 0 scores {fmean(points(m, 0) for m in metas):.1%}, draws "
        f"{fmean(m['result'] == 'draw' for m in metas):.1%}",
        f"discarded tries: {len(discarded)}; illegal actions kept: "
        f"{sum(s['illegal'] for _, _, s in seats)}",
    ]
    lines += [f"  {k} x {why}" for why, k in Counter(d["why"] for d in discarded).most_common(5)]

    by_deck = defaultdict(list)
    pairs = defaultdict(list)
    for m, s, seat in seats:
        by_deck[seat["base_deck"]].append((m, s, seat))
        other = m["seats"][1 - s]["teacher"]
        if seat["teacher"] < other:
            pairs[seat["teacher"], other].append(points(m, s))

    names = sorted({seat["teacher"] for _, _, seat in seats})
    lines += ["", *players(metas)]
    lines += ["", "teacher pairs (score of the first)"]
    lines += table(
        ["", "games", "score"],
        [[f"{a} - {b}", len(p), f"{fmean(p):.1%}"] for (a, b), p in sorted(pairs.items())],
    )
    lines += ["", "decks (score, and seats by teacher)"]
    lines += table(
        ["", "seats", "swapped", "score", *names],
        [
            [deck, len(own), sum(seat["deck"] != deck for _, _, seat in own),
             f"{fmean(points(m, s) for m, s, _ in own):.1%}",
             *(sum(seat["teacher"] == t for _, _, seat in own) for t in names)]
            for deck, own in sorted(by_deck.items())
        ],
    )  # fmt: skip
    held, plays = Counter(), Counter()
    for _, _, seat in seats:
        held.update(seat["cards"])
        plays.update(seat["plays"])
    lines += ["", f"cards ({len(held)}): seats that held it / plays per seat"]
    cells = [f"{c} {k} / {plays[c] / k:.1f}" for c, k in sorted(held.items())]
    lines += ["  " + "".join(cell.ljust(32) for cell in cells[i : i + 3]).rstrip()
              for i in range(0, len(cells), 3)]  # fmt: skip
    return "\n".join(lines)


def tell(game: RecordedGame, most: int = 40) -> str:
    """One game as a person would follow it: who played what, where and when."""
    meta, la = game.meta, game.layout
    lines = [
        f"game {meta['id']}: {meta['result']} {meta['crowns'][0]}-{meta['crowns'][1]} at "
        f"{_clock(meta['end_tick'])}, checks: {'; '.join(problems(game)) or 'fine'}"
    ]
    events = []
    for s, (seat, about) in enumerate(zip(game.seats, meta["seats"], strict=True)):
        lines.append(
            f"  seat {s}: {about['teacher']} (weight {about['weight']:.2f}, temperature "
            f"{about['temperature_used']:g}) with {about['deck']}"
        )
        for t in np.flatnonzero(seat.actions):
            action, seen = int(seat.actions[t]), seat.observations[t]
            tick, elixir = (
                int(seen[la.one("tick")]),
                seen[la.one("elixir")] / la.scales["elixir_scale"],
            )
            sure = f", chance of acting {seat.p_act[t]:.2f}" if seat.probs_kind[t] else ""
            if action >= la.first_ability:
                what = f"ability {action - la.first_ability}"
            else:
                slot, tile = divmod(action - 1, la.tiles)
                name = la.vocabulary[seen[la.header["hand_card"][slot]]]
                if seat.probs_kind[t]:
                    sure += f", card {seat.p_option[t, slot]:.2f}, tile {seat.p_tile[t, tile]:.2f}"
                what = f"{name} at column {tile % la.cols}, row {tile // la.cols}"
            events.append((tick, s, f"{_clock(tick)} seat {s}: {what} ({elixir:.1f} elixir{sure})"))
    events.sort()
    lines += ["  " + text for _, _, text in events[:most]]
    if len(events) > most:
        lines.append(f"  ... and {len(events) - most} more plays")
    return "\n".join(lines)


def _clock(tick: int) -> str:
    return f"{tick // 1200}:{tick // 20 % 60:02d}"


def report(folder: str | Path, games: int = 3) -> str:
    """The whole report: the numbers, then ``games`` games spread over the folder told in words."""
    folder = Path(folder)
    files = list(game_files(folder))
    log = folder / "discarded.jsonl"
    discarded = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                discarded.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # cut short by a kill
    text = [summary([read_meta(f) for f in files], sum(f.stat().st_size for f in files), discarded)]
    for f in files[:: max(len(files) // games, 1)][:games] if games else []:
        text.append(tell(read_game(f)))
    return "\n\n".join(text)
