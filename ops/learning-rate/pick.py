# History, not maintained: see docs/runs/2026-12-29-learning-rate.md
"""Links 3,000 games into one folder: a random draw (fixed seed) from both recordings, in the
proportions of all games. usage: pick.py <output folder> <first games folder> <second>
"""

import random
import sys
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
sets = [sorted(Path(folder).resolve().glob("*.npz")) for folder in sys.argv[2:4]]
total = sum(map(len, sets))
first = round(3000 * len(sets[0]) / total)
for files, n in zip(sets, (first, 3000 - first), strict=False):
    for f in random.Random(1).sample(files, n):
        (out / f.name).symlink_to(f)
    print(n, "of", len(files), files[0].name)
