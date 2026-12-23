"""Measures the real training step on recorded games: memory, speed, and the time for a pass.

    python scripts/bench_training.py --games games/ --size large --shapes 2x64 3x64 4x64/64

A shape is LANESxLENGTH, with /SLICE to read the units and the map in slices of so many decisions
(``Model.read_slice``: less memory, more time). A step has all a run does: the reading of the games,
the mirroring, the loss and the optimizer, once for ``--accumulate`` such passes. Memory grows with
the fullest boards met, so measure long enough to meet some.

The card is kept within the temperature limits as in a run, and that decides how fast a long run
is. So each line first warms up (``--warm-seconds``), then is timed for ``--seconds`` with the rests
and the cooling in it, and gives the temperatures read in the meantime. The speed while working is
given beside it. The hours are with the rests, for one pass over ``--of-games`` games of
``--decisions`` decisions a seat. ``--warm-seconds 0 --seconds 8`` is a quick look at memory.

Needs CARD_TABLE (see the README).
"""

import argparse
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

from cr_generalist.cardtable import CardTable
from cr_generalist.config import PRESETS
from cr_generalist.generate import USUAL_DECISIONS
from cr_generalist.gpu import add_limits, pace_of
from cr_generalist.pace import gpu_temperature
from cr_generalist.trainer import TrainConfig, Trainer


def measure(args, table, size: str, amp: str, shape: str) -> None:
    numbers = re.fullmatch(r"(\d+)x(\d+)(?:/(\d+))?", shape).groups()
    lanes, length, read_slice = (int(n or 0) for n in numbers)
    cuda = torch.device(args.device).type == "cuda"
    amp = amp if cuda else "off"
    label = f"{size:<7} {amp:<9} {shape:<10}"
    config = TrainConfig(size=size, lanes=lanes, length=length, accumulate=args.accumulate,
                         passes=10_000, amp=amp, check_share=0.0)  # fmt: skip
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as folder:
        pace = pace_of(args, folder, args.device)
        trainer = Trainer(folder, args.games, table, config, device=args.device, pace=pace,
                          read_slice=read_slice, say=lambda text: None)  # fmt: skip
        try:
            work(trainer, pace, args.warm_seconds)
            readings: list[float] = []
            over = threading.Event()
            watch = threading.Thread(target=read_heat, args=(readings, over), daemon=True)
            if cuda:
                watch.start()
            first, rested = trainer.seen, pace.rest_seconds + pace.idle_seconds
            took = work(trainer, pace, args.seconds)
            over.set()
        except torch.cuda.OutOfMemoryError:
            print(f"{label} out of memory", flush=True)
            return
        finally:
            trainer.lanes.close()
        seen, rested = trainer.seen - first, pace.rest_seconds + pace.idle_seconds - rested
        hours = args.of_games * 2 * args.decisions / (seen / took) / 3600
        text = f"{torch.cuda.max_memory_reserved() / 2**20:5.0f} MiB  " if cuda else ""
        text += f"{seen / (took - rested):4.0f} decisions/s working, {seen / took:4.0f} in all  "
        text += f"{hours:4.0f} h a pass"
        if readings:
            text += (f"  GPU {min(readings):.0f} to {max(readings):.0f} C, "
                     f"mean {np.mean(readings):.1f}, spread {np.std(readings):.1f}")  # fmt: skip
        text += f"  {trainer.skipped} of {trainer.step} steps NOT FINITE" * bool(trainer.skipped)
        print(f"{label} {text}", flush=True)


def work(trainer: Trainer, pace, seconds: float) -> float:
    """At least one step; how long it took."""
    start = time.monotonic()
    while True:
        if not pace.wait():
            raise SystemExit(f"stopped: {pace.reason}")
        trainer.train_step()
        if (took := time.monotonic() - start) >= seconds:
            return took


def read_heat(into: list[float], over: threading.Event) -> None:
    while not over.wait(0.5):
        if (degrees := gpu_temperature()) is not None:
            into.append(degrees)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=Path, required=True)
    parser.add_argument("--size", nargs="+", choices=PRESETS, default=["large"])
    parser.add_argument("--shapes", nargs="+", default=["2x64"])
    parser.add_argument("--accumulate", type=int, default=TrainConfig.accumulate)
    parser.add_argument("--amp", nargs="+", default=[TrainConfig.amp])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--warm-seconds", type=float, default=60)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--decisions", type=int, default=USUAL_DECISIONS, help="of a seat's game")
    parser.add_argument("--of-games", type=int, default=20_000)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    add_limits(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    table = CardTable.load(args.card_table)
    for size in args.size:
        for amp in args.amp:
            for shape in args.shapes:
                measure(args, table, size, amp, shape)


if __name__ == "__main__":
    main()
