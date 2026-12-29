"""Plays saved weights against one bot and reports the win rate.

    python scripts/win_rate.py opponents.toml --opponent my-bot \\
        --weights runs/first/weights-0002500.pt --pairs 100
    python scripts/win_rate.py ... --pairs 200      # 100 pairs more
    python scripts/win_rate.py ... --pairs 0        # only the report

The config is one like the generator's (configs/generate.example.toml): the opponents are its
``[[teachers]]``, and here the held-out bot may be one. Results are kept below its output folder,
apart for each opponent, weights and playing rule, and without what training reads.

It draws the network's moves from its own chances. ``--temperature 0.5`` draws the card and the tile
more sharply, ``--act-temperature`` does the same for acting or waiting, and 0 always takes the
likeliest. ``--greedy`` is 0 for both.

Bots are untrusted programs: run this in a sandbox without network. Needs CRFORGE_INSTALL,
CRFORGE_TABLES and CARD_TABLE (see the README).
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
    parser.add_argument("--opponent", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=100, help="in all, with those there already")
    parser.add_argument("--temperature", type=float, default=1.0, help="of the card and the tile")
    parser.add_argument("--act-temperature", type=float, default=1.0)
    parser.add_argument("--greedy", action="store_true", help="always the likeliest")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, help="of the network; else the config's")
    parser.add_argument("--output", type=Path, help="another folder than the config's")
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    args = parser.parse_args()
    if not args.card_table:
        parser.error("--card-table or CARD_TABLE")

    from cr_generalist.generate import Config, generate
    from cr_generalist.matches import Matches, Result, describe, match_config

    config = Config.read(args.config, held_out=True)
    if args.output is not None:
        config = replace(config, output=args.output.resolve())
    config = match_config(
        config, args.opponent, args.weights, args.card_table, args.pairs,
        temperature=0.0 if args.greedy else args.temperature,
        act_temperature=0.0 if args.greedy else args.act_temperature,
        device=args.device, threads=args.threads or config.threads,
    )  # fmt: skip
    reason = None
    if args.pairs:
        os.environ["OMP_NUM_THREADS"] = str(config.threads)
        config.output.mkdir(parents=True, exist_ok=True)
        with open(config.output / ".lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(f"another match is writing to {config.output}")
            _, reason = generate(config, lambda line: print(line, flush=True), Matches)
    print(f"\n{args.weights.name} against {args.opponent}, {config.output.name}")
    print(describe(Result.read(config.output)))
    if reason:
        print(f"stopped early: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
