# The second recording: two stronger teachers, 8,000 games

Two bots that came onto TowerBench's board after the first recording were tested against our teachers and then added, as Mastermind v1 and Ss-babaaini. The games were played on 28 December 2026 from 08:22 to 20:11 UTC and are not published. This record was written later, on 2 January 2027, from the recording's own files.

- **Code:** `3aaec38` with [several-processes.patch](../../ops/recording/several-processes.patch); crforge v16.635.13 (range 16.635.10 to 16.635.13), data 16.635.8.
- **Config:** [second.toml](../../ops/recording/second.toml): seed 2, 3 processes of 32 battles on a GTX 1650.
- **Result:** 8,000 games, 3.6 GB, 608,335 plays. With the first recording that makes 28,000.
- **Scripts:** [ops/recording](../../ops/recording).

## Are they better?

Matches on our release with the 20 popular decks, each deal played twice with the seats changed over, 95% intervals over the pairs:

| Against | Games each | Mastermind v1 | Ss-babaaini |
|---|---|---|---|
| GolemSmash v2 | 200 | 75.8% (70.1 to 81.5) | 72.5% (65.9 to 79.1) |
| GolemSmash v1 | 120 | 70.0% ± 6.7 | 65.0% ± 7.8 |
| Kylmaro | 80 | 85.0% ± 7.2 | 88.8% ± 6.6 |
| Plan C | 80 | 91.2% ± 6.0 | 78.8% ± 8.5 |

Against each other Mastermind scored 55.0% ± 8.6 in 120 games.

- **Ratings.** The board of 27 December is on a moved scale. From 1,080 of these games the two were put on the scale of 21 December that the others have: Mastermind 1792 (moved by −4 ± 34), Ss-babaaini 1716 (+22 ± 32).
- **Ss-babaaini's clock.** Its author plans for plays that land after 25 ticks; ours land after 20. Told 20 instead, it scored 59.5% ± 5.7 against itself told 25. It is told 20.
- **Adapters:** chances within 7e-6 of the bots' own code, and the saved ones within 0.00025 of a fresh copy.
- **Sources:** Mastermind `ca07ef4e`, AGPL-3.0-only. Ss-babaaini `6a5cb626`, CC BY-NC 4.0: no commercial use, and it must be credited.

## How many games

Before recording, the influence of each teacher on the loss was worked out for different numbers of new games. With 8,000 the two new ones have 62.8% of it: Mastermind 35.2%, Ss-babaaini 27.6%, GolemSmash v2 14.5%, GolemSmash v1 13.1%, Kylmaro 4.8%, Plan C 3.8%, RoyaleFish 1.0%. Weighting so unevenly has a price: all 28,000 games teach as much as 10,834 equally weighted ones.

## Checks on all games

- Every game loads and none has a problem. All plays that ran did so 20 ticks after the decision; 2,768 were refused.
- 12 of 12 replayed games are identical. Seat 0 scores 50.1% ± 1.1.
- Plays against the chances given: one of the many comparisons is 2.75 standard deviations off, the others less.
- Mastermind scored 50.2% ± 2.6 against Ss-babaaini in 1,325 games, where the ratings say 56.2%. The correction of [0017](../adr/0017-ratings-corrected-by-our-games.md) takes that into account.

| Teacher | Seats |
|---|---|
| Mastermind v1 | 5,167 |
| Ss-babaaini | 4,073 |
| GolemSmash v1 | 1,756 |
| GolemSmash v2 | 1,698 |
| Plan C | 1,208 |
| Kylmaro | 1,204 |
| RoyaleFish v3634 | 894 |
