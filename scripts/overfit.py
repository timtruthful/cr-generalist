"""Can the network learn at all? Records a few battles of crforge's scripted bot against itself and
trains on nothing else until it copies them. Anything short of nearly perfect is a wiring error.

    python scripts/overfit.py --folder /tmp/overfit
    python scripts/overfit.py --folder /tmp/overfit --size large --device cuda

The large network copied every move of two battles after about 140,000 decisions, some twenty
minutes on a GTX 1650. The quick version takes the first moves only, and three minutes on a CPU:

    python scripts/overfit.py --folder /tmp/overfit --decisions 60 --lanes 2 --length 30 --passes 80

Games are not mirrored and no card's stats are hidden here: with both towers level the bot draws
the lane it attacks in, so a battle and its mirror image contradict each other, and only a network
that sees each decision as it was can learn those draws by heart.

Needs CRFORGE_INSTALL, CRFORGE_TABLES and CARD_TABLE (see the README).
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from cr_generalist.cardtable import CardTable
from cr_generalist.config import PRESETS
from cr_generalist.games import (
    NO_PROBABILITIES,
    RecordedGame,
    SeatGame,
    layout_metadata,
    problems,
    write_game,
)
from cr_generalist.generate import count_plays
from cr_generalist.gpu import add_limits, pace_of
from cr_generalist.layout import Layout
from cr_generalist.scripted import decks_to_play, open_by_the_rules, scripted_bot
from cr_generalist.trainer import TrainConfig, Trainer


def record(folder: Path, games: int, decisions: int, seed: int = 0) -> None:
    """Writes the first decisions of some battles as recorded games."""
    folder.mkdir(parents=True, exist_ok=True)
    battles = open_by_the_rules(1)
    bot, layout = scripted_bot(battles), Layout(battles.metadata)
    order = np.random.default_rng(seed).permutation(len(decks := decks_to_play("training")))
    for number in range(games):
        pair = [decks[order[(2 * number + seat) % len(decks)]] for seat in (0, 1)]
        battles.reset([seed + number + 1], *(d.cards for d in pair), *(d.slots for d in pair))
        rngs = [np.random.default_rng([seed, number, seat]) for seat in (0, 1)]
        seen, masks, moves = [], [], []
        while len(moves) < decisions and not battles.dones[0]:
            seen.append(battles.observations[0].copy())
            masks.append(battles.masks[0].astype(bool))
            moves.append([bot(seen[-1][s], battles.masks[0, s], rngs[s]) for s in (0, 1)])
            battles.step(np.array([moves[-1]], np.int32))
        seen, masks, moves = np.stack(seen), np.stack(masks), np.array(moves)
        winner = battles.info(0)["winner"] if battles.dones[0] else None
        result = {None: "none", 0: "seat0", 1: "seat1"}.get(winner, "draw")
        seats = tuple(
            SeatGame(seen[:, s], masks[:, s], moves[:, s],
                     np.full(len(moves), NO_PROBABILITIES, np.uint8))
            for s in (0, 1)
        )  # fmt: skip
        about = [
            {"teacher": "scripted", "deck": deck.id, "weight": 1.0, **count_plays(seat, layout)}
            for seat, deck in zip(seats, pair, strict=True)
        ]
        meta = {"id": f"scripted-{seed}-{number}", "seed": seed + number + 1, "result": result,
                "seats": about, "layout": layout_metadata(battles.metadata)}  # fmt: skip
        game = RecordedGame(seats, meta)
        if found := problems(game):
            raise RuntimeError("; ".join(found))
        write_game(folder, game)
        print(f"{meta['id']}: {pair[0].id} against {pair[1].id}, {len(moves)} decisions, "
              f"{(moves > 0).sum()} moves, result {result}")  # fmt: skip
    battles.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", type=Path, required=True, help="for the games and the run")
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--decisions", type=int, default=300, help="the most to keep of a battle")
    parser.add_argument("--size", choices=PRESETS, default="small")
    parser.add_argument("--passes", type=int, default=120)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", default="bfloat16", choices=("off", "float16", "bfloat16"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    add_limits(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if not (args.folder / "games").exists():
        record(args.folder / "games", args.games, args.decisions)
    config = TrainConfig(
        size=args.size, lanes=args.lanes, length=args.length, accumulate=args.accumulate,
        passes=args.passes, learning_rate=args.learning_rate, warmup_steps=20, weight_decay=0.0,
        mirror=0.0, stat_hiding=0.0, amp=args.amp, check_share=0.0, report_every=25,
        keep_every=10**9,
    )  # fmt: skip
    table = CardTable.load(args.card_table)
    run = args.folder / "run"
    run.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(run, args.folder / "games", table, config, device=args.device,
                      pace=pace_of(args, run, args.device))  # fmt: skip
    start = time.monotonic()
    if trainer.run() is None:
        return
    print(f"trained on {trainer.seen:,} decisions in {time.monotonic() - start:.0f} s")
    print("\nread through once more, learning nothing:")
    numbers = trainer.check(trainer.train_games, "copied") or {}
    for name, value in numbers.items():
        print(f"  {name:<16} {value:.4f}")


if __name__ == "__main__":
    main()
