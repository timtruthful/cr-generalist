# History, not maintained: see docs/runs/2026-12-31-towerbench.md
"""Builds the card table from TowerBench's tables and compares it with the one of training. Writes
/out/check/card_table.npz, cards.txt
"""

import json
import os

from cr_generalist.cardtable import CardTable, build
from cr_generalist.stats import STAT_NAMES

os.makedirs("/out/check", exist_ok=True)
new = build(os.environ["CRFORGE_TABLES"])
new.save("/out/check/card_table.npz")
old = CardTable.load("/old_card_table.npz")
print(
    "old",
    old.data_version,
    len(old),
    "rows; new",
    new.data_version,
    len(new),
    "rows; unresolved new",
    len(new.unresolved),
    "old",
    len(old.unresolved),
)
for u in sorted(set(new.unresolved) - set(old.unresolved)):
    print("  newly unresolved:", u)
decks = json.load(open("/repo/cr_generalist/decks/training.json"))["decks"]
cards = sorted({c for d in decks for c in d["cards"]})
snap = json.load(open("/tbcache/snapshots/17.456.261213/latest.json"))
board = sorted({c for d in snap["decks"] for c in d["cards"]})
print(
    len(cards),
    "trained cards;",
    len(board),
    "cards on the board;",
    len(set(board) - set(cards)),
    "of them untrained:",
    ", ".join(sorted(set(board) - set(cards))),
)
missing = [k for k in old.row_of if k[0] == "card" and k[1] in cards and k not in new.row_of]
print("trained cards missing in new:", missing)


def diff(k):
    a, b = old.values[old.row_of[k]], new.values[new.row_of[k]]
    return [
        f"{s} {x:g}->{y:g}"
        for s, x, y in zip(STAT_NAMES, a, b, strict=False)
        if not (x == y or (x != x and y != y))
    ]


forms = {n for n, b in zip(old.names, old.bases, strict=False) if b in cards}
units = {}
same = changed = 0
for role in ("card", "unit", "projectile", "area"):
    keys = [k for k in old.row_of if k[0] == role]
    gone = [k[1] for k in keys if k not in new.row_of]
    ds = {k[1]: diff(k) for k in keys if k in new.row_of}
    ds = {n: d for n, d in ds.items() if d}
    print(f"\n{role}: {len(keys)} old rows, {len(gone)} gone, {len(ds)} with changed stats")
    if role == "card":
        for n, d in ds.items():
            if n in forms:
                print("  TRAINED", n, "|", "; ".join(d))
        print("  untrained changed:", ", ".join(n for n in ds if n not in forms))
    else:
        for n, d in ds.items():
            print("  ", n, "|", "; ".join(d))
    if gone:
        print("  gone:", ", ".join(gone[:60]))
print(
    "\nnew rows:", ", ".join(f"{r}:{n}" for r, n in new.row_of if (r, n) not in old.row_of)[:3000]
)
print("\nuntrained board cards, new stats known:")
for c in sorted(set(board) - set(cards)):
    r = new.values[new.row_of["card", c]]
    print(
        f"  {c}: in old table {('card', c) in old.row_of}; {int((r == r).sum())} stats; "
        + ", ".join(f"{s}={v:g}" for s, v in zip(STAT_NAMES, r, strict=False) if v == v and v != 0)
    )
