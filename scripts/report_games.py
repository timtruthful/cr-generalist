"""Prints what a folder of recorded games holds, to judge a trial run by.

python scripts/report_games.py games
python scripts/report_games.py games --tell 5    # and five games in words
"""

import argparse
from pathlib import Path

from cr_generalist.report import report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tell", type=int, default=3, help="how many games to tell in words")
    args = parser.parse_args()
    print(report(args.folder, args.tell))
