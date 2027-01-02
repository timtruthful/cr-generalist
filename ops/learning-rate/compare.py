# History, not maintained: see docs/runs/2026-12-29-learning-rate.md
"""The learning rates against the one chosen, on the games kept from training: the difference of the
loss in each game, and its 95% interval over the games.
usage: compare.py <chosen final-games.csv> <another final-games.csv> ...
"""

import csv
import math
import sys


def read(path):
    with open(path, newline="") as file:
        return {row["game"]: float(row["loss"]) for row in csv.DictReader(file)}


chosen = read(sys.argv[1])
for path in sys.argv[2:]:
    other = read(path)
    gaps = [other[game] - loss for game, loss in chosen.items()]
    n, mean = len(gaps), sum(gaps) / len(gaps)
    error = math.sqrt(sum((gap - mean) ** 2 for gap in gaps) / (n - 1) / n)
    print(
        f"{path}: loss {mean:+.4f} +- {1.96 * error:.4f} a game against the chosen one, "
        f"higher in {sum(gap > 0 for gap in gaps)} of {n}"
    )
