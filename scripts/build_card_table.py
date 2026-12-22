"""Builds the card table from a crforge game-tables folder.

    python scripts/build_card_table.py --tables $CRFORGE_TABLES --out $CARD_TABLE

The table is made from the game's data: keep it out of the repository.
"""

import argparse
import os

from cr_generalist.cardtable import build, describe, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", default=os.environ.get("CRFORGE_TABLES"))
    parser.add_argument("--out", default=os.environ.get("CARD_TABLE"))
    parser.add_argument("--level", type=int, default=11)
    parser.add_argument("--show", nargs="*", default=[], metavar="ROLE:NAME")
    args = parser.parse_args()
    if not args.tables or not args.out:
        parser.error("give --tables and --out, or set CRFORGE_TABLES and CARD_TABLE")
    table = build(args.tables, args.level)
    table.save(args.out)
    print(summary(table))
    print("\nrows with a value, per stat")
    print(table.coverage())
    print(f"\nnot resolved ({len(table.unresolved)}), of the cards and forms in play")
    print("\n".join(f"  {line}" for line in table.unresolved) or "  nothing")
    for item in args.show:
        role, name = item.split(":", 1)
        print(describe(table, role, [name]))


if __name__ == "__main__":
    main()
