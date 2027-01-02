# The first recording: 20,000 teacher games

The games the first version ([0016](../adr/0016-first-version.md)) learned from, played by five bots against each other from 22 December 2026, 23:40 UTC, to 23 December, 22:32 UTC. The games are not published. This record was written later, on 2 January 2027, from the recording's own files.

- **Code:** `d3c9d28` with [several-processes.patch](../../ops/recording/several-processes.patch), which lets several processes share one folder and was never merged. crforge v16.635.13 (range 16.635.10 to 16.635.13), data 16.635.8.
- **Config:** [first.toml](../../ops/recording/first.toml): seed 1, 20% of games with one to three cards swapped, 20% with the teachers more random, 2 processes of 24 battles on a GTX 1650.
- **Result:** 20,000 games, 8.9 GB, 1,479,372 plays. One attempt was discarded and played again.
- **Scripts:** [ops/recording](../../ops/recording).

## Before it

- **Trial of 400 games:** none discarded, all 29,171 plays ran 20 ticks after the decision, 8 of 8 replayed games came out identical. 416 plays were refused by the game: 239 abilities without a charge, 150 because the battle was over, 26 without a champion, 1 with the king tower gone. Speed 760 games an hour.
- **Adapters against the bots' own code:** no action differed, chances within 2e-6 on the processor and 7e-6 on the graphics card.
- **Kylmaro** normally takes its best card. That was compared with drawing the card from its chances: 56.8% ± 14.8 over 22 pairs of games, which does not tell them apart. It draws.
- **Plan C's** two empty inputs were compared with filled ones on 850 decisions: its choices differ in at most 0.6%. They stayed empty.
- **Temperatures** are the authors' own: GolemSmash 1 for waiting and 0.25 for card and tile, Plan C and Kylmaro 1, RoyaleFish 0.5.

## Checks on all games

- Every game loads and none has a problem. All plays that ran did so 20 ticks after the decision; 7,714 were refused.
- 40 of 40 replayed games are identical.
- Seat 0 scores 50.2% ± 0.7.
- The teachers' plays agree with the chances they gave.

## Who played, and how they did

Scores are against the other teachers, with 95% intervals. "Ratings say" is what TowerBench's ratings of 21 December predict.

| Teacher | Seats | Games against others | Scored | Ratings say |
|---|---|---|---|---|
| GolemSmash v1 | 12,440 | 8,554 | 63.5% ± 1.0 | 62.4% |
| GolemSmash v2 | 11,761 | 8,333 | 65.9% ± 1.0 | 60.1% |
| Kylmaro | 6,535 | 5,477 | 37.0% ± 1.2 | 40.8% |
| Plan C | 6,227 | 5,201 | 34.4% ± 1.2 | 40.6% |
| RoyaleFish v3634 | 3,037 | 2,767 | 15.7% ± 1.4 | 17.0% |

GolemSmash v2 is stronger here than its rating and Plan C and Kylmaro weaker, by far more than chance. TowerBench runs another crforge version, which may be why. This led to [ratings corrected by our own games](2026-12-23-ratings.md).

Being more random costs Kylmaro more than Plan C: 31.5% instead of 38.3%, against 32.2% instead of 34.9%.
