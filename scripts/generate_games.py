"""Plays teacher bots against each other and records every game, as a config file says.

    python scripts/generate_games.py config.toml --plan      # what would be played
    python scripts/generate_games.py config.toml             # play what is missing
    python scripts/generate_games.py config.toml --games 300 # only the schedule's first 300

The same command goes on where the last one stopped. To steer a run, in its output folder:

    touch stop      # end it cleanly (as Ctrl-C does)
    touch pause     # make it idle until the file is removed
    cat status.txt  # progress, speed, temperature and the estimated end

Teachers are untrusted programs: run this in a sandbox without network. Needs CRFORGE_INSTALL and
CRFORGE_TABLES (see the README); configs/generate.example.toml explains the config.
"""

import argparse
import fcntl
import os
import sys
from dataclasses import replace
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--games", type=int, help="play only so many games of the schedule")
    parser.add_argument("--output", type=Path, help="another folder than the config's")
    parser.add_argument("--plan", action="store_true", help="print the coverage and play nothing")
    args = parser.parse_args()

    from cr_generalist.generate import LEVEL, Config, generate

    config = Config.read(args.config)
    if args.games is not None:
        config = replace(config, games=args.games)
    if args.output is not None:
        config = replace(config, output=args.output.resolve())
    os.environ["OMP_NUM_THREADS"] = str(config.threads)
    if args.plan:
        from cr_generalist.decks import card_facts
        from cr_generalist.schedule import coverage
        from cr_generalist.tables import Tables

        schedule = config.schedule(card_facts(Tables(os.environ["CRFORGE_TABLES"], LEVEL)))
        print(coverage(schedule.games(config.games), schedule.cards))
        return 0
    config.output.mkdir(parents=True, exist_ok=True)
    with open(config.output / ".lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"another run is writing to {config.output}")
        written, reason = generate(config, lambda line: print(line, flush=True))
    print(f"{written} games written" + (f"; stopped early: {reason}" if reason else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
