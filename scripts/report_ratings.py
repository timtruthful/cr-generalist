"""Prints the teachers' ratings corrected by a folder of recorded games, and the weights they give
in training, as in a run's record.md. Reads only the games' descriptions and starts no run.

python scripts/report_ratings.py games
python scripts/report_ratings.py games --ratings published    # the weights without correction
"""

import argparse
from pathlib import Path

from cr_generalist.loader import described, teachers_table, weigh
from cr_generalist.ratings import correct, gain

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--ratings", choices=("corrected", "published"), default="corrected")
    args = parser.parse_args()
    games, unreadable = described(args.folder)
    if not games:
        parser.error(f"no readable games in {args.folder}")
    corrected = correct(games) if args.ratings == "corrected" else None
    print(f"{len(games):,} games, {unreadable} files that could not be read.\n")
    print(teachers_table(weigh(games, corrected), corrected))
    if corrected is not None and corrected.fitted > 1:
        before, better, error = gain(games)
        print(
            f"\nGames left out are predicted with a loss of {before:.4f} by the published ratings "
            f"and {before - better:.4f} by corrected ones, {better:.4f} ± {error:.4f} better (one "
            "standard error; a coin has 0.6931)."
        )
