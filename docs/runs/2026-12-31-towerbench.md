# The first version on TowerBench: 934

The network of [the first imitation run](2026-12-29-imitation.md), measured with TowerBench's own tool on its own game version, as [0015](../adr/0015-measuring-progress.md) asks. Done on 30 and 31 December 2026, on our computer; nothing was submitted. This record was written later, on 2 January 2027.

- **Result: 934, 95% interval 879 to 989**, from 612 games, of which it won 107 (17.5%). That would be 12th of 14 on the board of 30 December.
- **Our own reading is a little wider, 850 to 1010.** Drawing whole pairs of games again gives 892 to 970. Rated on RoyaleFish alone it has 1009 (917 to 1102), on all the others 845 (764 to 926), so it does better against the weak bot than one number can say.
- **Player:** `weights-0023053.pt` (SHA-256 `50bc7c9452c2…`), timing drawn, likeliest card and tile. Code `1691338` with one fix, below.
- **Setup:** towerbench-eval 0.3.1 (`2bf04759`), crforge `d2488107`, data 17.456.261213, snapshot `17.456.261213-20261230`, seeds 42, 44, 45 and 46. The tool's 3-second limit for a move was off.
- **Scripts:** [ops/towerbench](../../ops/towerbench), with the adapter that makes our network a TowerBench bot. The games were shared between processes by `shard.py`; the rating is the tool's own fit.

| Opponent | Games | Won | 95% interval |
|---|---|---|---|
| RoyaleFish 12M | 162 | 51.2% | 44 to 59% |
| Kylmaro u280 | 120 | 7.5% | 4 to 14% |
| JI-1.0 | 178 | 5.1% | 3 to 9% |
| Kylmaro entityv2 | 120 | 5.0% | 2 to 10% |
| Mastermind v1 | 16 | 0% | 0 to 19% |
| CRYPtonite v0.6 | 16 | 0% | 0 to 19% |

**Decks with cards it never trained on did not hurt.** With decks of known cards it won 42 of 274 games (916, 835 to 997), with the others 65 of 338 (951, 878 to 1023). It reads the new cards by their stats alone. The known decks are not fully known either: two have a hero form and two a tower troop it never met in training.

## A fault found on the way, still open

In data 17.456 the damage over time of a buff stands in another column. `buff_damage` in `cr_generalist/tables.py` does not know it, so Poison, Tornado, Earthquake, Void, Goblin Curse and Vines get 0 damage in the card table. This was corrected only in the copy that was measured: [card-table-fix.diff](../../ops/towerbench/card-table-fix.diff). Our training data, 16.635.8, is not affected. The change has to be made before a card table is built from 17.456.

The published board used for these places moves as bots are added. The rating can only be compared with a board of the same snapshot.
