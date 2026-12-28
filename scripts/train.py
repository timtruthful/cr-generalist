"""Trains the network to copy the teachers' recorded games.

    python scripts/train.py --run runs/first --games games/
    python scripts/train.py --run runs/first --games games/ --work-share 0.6 --target-c 78

The same command starts a run and goes on with it. In the run's folder:

- ``status.txt``: one line on where it is, written every minute
- ``touch pause`` makes it idle until the file is removed; ``touch stop`` or Ctrl-C ends it after
  the step it is in, some seconds later. A kill loses what came after the last checkpoint
  (``--save-minutes``)
- ``record.md`` and ``curves.csv``: what was done and how it went, for ``docs/runs``
- ``weights-*.pt``: kept weights, for ``scripts/play_check.py``
- ``state-*.pt``: with each of them, a backup of the whole checkpoint
- ``final-games.csv``: the last check's numbers for each game, to compare two runs game by game

To go back to a backup, stop the run, copy the backup over the checkpoint and give the same command
as always::

    cp runs/first/state-0002500.pt runs/first/state.pt

The run goes on from that step with the same numbers as if it had never gone further. What it had
made after that step is moved to ``abandoned/`` in its folder, where a later time replaces files of
the same name; its rows in ``curves.csv`` are dropped. Delete what is not needed: a backup is about
three times the size of the weights.

The options under "the computer" may differ each time. The others are the run's setting: to change
one during a run, say why with ``--change``, and it goes into the record.

Needs CARD_TABLE (see the README).
"""

import argparse
import os
import sys
from dataclasses import fields
from pathlib import Path

import torch

from cr_generalist.cardtable import CardTable
from cr_generalist.config import PRESETS
from cr_generalist.gpu import add_limits, pace_of
from cr_generalist.trainer import TrainConfig, Trainer

CHOICES = {
    "size": tuple(PRESETS),
    "amp": ("off", "float16", "bfloat16"),
    "ratings": ("corrected", "published"),
}


def main() -> int:
    form = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=form)
    parser.add_argument("--run", required=True, type=Path, help="the run's folder")
    parser.add_argument("--games", required=True, type=Path, help="the folder of recorded games")
    parser.add_argument("--start-from", type=Path, help="weights a new run starts with")
    parser.add_argument("--change", metavar="WHY", help="why the setting changes, for the record")
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    setting = parser.add_argument_group("the run's setting")
    for field in fields(TrainConfig):
        kind = float if field.default is None else type(field.default)
        setting.add_argument(
            f"--{field.name.replace('_', '-')}",
            type=kind,
            default=field.default,
            choices=CHOICES.get(field.name),
            help=f"default {field.default}",
        )
    computer = parser.add_argument_group("the computer")
    computer.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    add_limits(computer, disk=True)
    computer.add_argument("--threads", type=int, default=3, help="CPU threads")
    computer.add_argument("--nice", type=int, default=10, help="lower priority for the CPU")
    computer.add_argument("--read-slice", type=int, default=0, metavar="DECISIONS",
                          help="less memory for more time (Model.read_slice); 0: off")  # fmt: skip
    computer.add_argument("--save-minutes", type=float, default=5)
    args = parser.parse_args()
    if not args.card_table:
        parser.error("name the card table with CARD_TABLE or --card-table")

    os.nice(args.nice)
    torch.set_num_threads(args.threads)
    config = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    args.run.mkdir(parents=True, exist_ok=True)
    try:
        Trainer(
            args.run, args.games, CardTable.load(args.card_table), config,
            device=args.device, pace=pace_of(args, args.run, args.device),
            read_slice=args.read_slice, save_minutes=args.save_minutes,
            start_from=args.start_from, change=args.change,
        ).run()  # fmt: skip
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
