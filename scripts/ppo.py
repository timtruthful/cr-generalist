"""Trains the network with PPO on games against itself, its earlier versions and other bots.

    python scripts/ppo.py configs/ppo.toml --run runs/ppo --bots bots.toml \\
        --start-from runs/first/weights-0023053.pt

The same command starts a run and goes on with it. The first config holds every number of the
design (docs/adr/0018); the second, kept outside the repository, lists the bots as the
generator's does (configs/generate.example.toml), without the held-out one. In the run's folder:

- ``status.txt``: where it stands, written every minute
- ``touch pause`` makes it idle within seconds until the file is removed; ``touch stop`` or Ctrl-C
  ends it, a minute later at most. The games in play are lost, and after a kill also what came after
  the last checkpoint
- ``record.md``: what was done, and every promotion, return, rate cut and change with its numbers
- ``curves.csv`` and ``cards.csv``: how it went, and how often each card was played
- ``versions/``: every version that was promoted, kept for good, for ``scripts/win_rate.py``
- ``state-*.pt``: checkpoints, fewer the older they are. To go back to one, stop the run, copy it
  over ``state.pt`` and give the same command
- ``alarm.txt``: it went wrong twice and stopped. It only goes on when told why (``--change``)
- ``decision-needed.txt``: it has stopped getting better and waits, paused

A change to the config during a run needs ``--change "why"``, which goes into the record.

Bots are untrusted programs: run this in a sandbox without network. Needs CRFORGE_INSTALL,
CRFORGE_TABLES and CARD_TABLE (see the README).
"""

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    form = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=form)
    parser.add_argument("config", type=Path)
    parser.add_argument("--run", required=True, type=Path, help="the run's folder")
    parser.add_argument("--bots", type=Path, help="the config that lists the bots")
    parser.add_argument("--start-from", type=Path, help="weights a new run starts with")
    parser.add_argument("--change", metavar="WHY", help="why the setting changes, for the record")
    parser.add_argument("--decisions", type=int, help="end at so many learned decisions in all")
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads of the network")
    args = parser.parse_args()
    if not args.card_table:
        parser.error("name the card table with CARD_TABLE or --card-table")

    import torch

    from cr_generalist.cardtable import CardTable
    from cr_generalist.decks import card_facts
    from cr_generalist.generate import LEVEL, Config, open_battle
    from cr_generalist.pace import Pace
    from cr_generalist.ppoconfig import PPOConfig
    from cr_generalist.ppotrainer import PPOTrainer
    from cr_generalist.tables import Tables

    config = PPOConfig.read(args.config)
    bots, about, data_version = (), {}, None
    if args.bots:
        listed = Config.read(args.bots)  # refuses the held-out bot
        bots, data_version = listed.teachers, listed.data_version
        about = {"crforge release": listed.crforge}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.nice(config.limits.nice)
    torch.set_num_threads(args.threads)
    args.run.mkdir(parents=True, exist_ok=True)
    pace = Pace(args.run, config.limits)
    try:
        trainer = PPOTrainer(
            args.run, config, CardTable.load(args.card_table),
            card_facts(Tables(os.environ["CRFORGE_TABLES"], LEVEL)),
            lambda: open_battle(bool(bots), config.play.step_threads),
            start_from=args.start_from, bots=bots, data_version=data_version, about=about,
            device=device, pace=pace, change=args.change,
            say=lambda text: print(text, flush=True),
        )  # fmt: skip
        pace.catch_signals()  # after the JVM has started, which takes them for itself
        print("ended:", trainer.run(args.decisions), flush=True)
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr, flush=True)
        return 3 if type(error).__name__ == "AlarmError" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
