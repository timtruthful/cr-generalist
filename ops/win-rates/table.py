"""One line per opponent from the results in /out. usage: table.py <opponents.toml> <weights> [rule
as for win_rate.py] -- <opponent ...>
"""

import argparse
import sys

from cr_generalist.generate import Config
from cr_generalist.matches import Result, interval, match_config, our_seat
from cr_generalist.report import table

i = sys.argv.index("--")
who = sys.argv[i + 1 :]
p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("weights")
p.add_argument("--temperature", type=float, default=1.0)
p.add_argument("--act-temperature", type=float, default=1.0)
p.add_argument("--greedy", action="store_true")
a = p.parse_args(sys.argv[1:i])
if a.greedy:
    a.temperature = a.act_temperature = 0.0
config = Config.read(a.config, held_out=True)
rating = {t.name: t.rating for t in config.teachers}
rows = []
for o in sorted(who, key=lambda n: -rating[n]):
    r = Result.read(
        match_config(
            config, o, a.weights, "/card_table.npz", 1, a.temperature, a.act_temperature
        ).output
    )
    name = o + (" (held out)" if o == "buttercup" else "")
    if not r.pairs:
        rows.append([name, 0, "-", "-", "-", "-", "-", "-", "-", f"{rating[o]:.0f}"])
        continue
    low, high = interval(r.pairs)
    ours = [g["seats"][our_seat(g)] for g in r.games]
    theirs = [g["seats"][1 - our_seat(g)] for g in r.games]

    def cards(x):
        return f"{sum(sum(s['plays'].values()) for s in x) / len(x):.1f}"

    rows.append(
        [
            name,
            len(r.games),
            f"{r.score:.1%}",
            f"{low:.1%} to {high:.1%}",
            r.count(1),
            r.count(0.5),
            r.count(0),
            cards(ours),
            cards(theirs),
            f"{rating[o]:.0f}",
        ]
    )
print(
    f"{a.weights.split('/')[-1]}, card and tile at temperature {a.temperature:g}, acting at "
    f"{a.act_temperature:g} (0: the likeliest)"
)
print(
    "\n".join(
        table(
            [
                "opponent",
                "games",
                "score",
                "95% interval",
                "wins",
                "draws",
                "losses",
                "our cards",
                "its cards",
                "public rating",
            ],
            rows,
        )
    )
)
