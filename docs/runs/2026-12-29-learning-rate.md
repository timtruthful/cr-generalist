# Which learning rate for the imitation?

Three short runs that differ only in the learning rate, to choose the one of [the first imitation run](2026-12-29-imitation.md). They ran one after the other from 28 December 2026, 21:01 UTC, to 29 December, 12:19 UTC. This record was written later, on 2 January 2027, from the runs' own records.

- **Code:** `9f65e869570b62eb55ae558bcff8ee443880769c`; data 16.635.8; GTX 1650.
- **Games:** 3,000 drawn from both recordings in proportion, with a fixed seed. 2,865 were learned from and 135 kept apart for checking, the same ones in all three.
- **Setting:** the large network from scratch, one pass, 2,416 steps, 5,079,364 decisions, all else as in the later run.
- **Result:** **3e-4 is best and was used.** On the games kept apart, 1.5e-4 has a loss 0.0113 ± 0.0012 higher a game, worse in 127 of 135 games. 6e-4 has 0.0044 ± 0.0009 more, worse in 111. These 95% intervals are over the games. They do not cover how much another random start would change, as each rate ran once.
- **Scripts:** [ops/learning-rate](../../ops/learning-rate). `compare.py` was written with this record; it gives the intervals above.

| At the end | 1.5e-4 | 3e-4 | 6e-4 |
|---|---|---|---|
| Loss for each decision where acting is possible (a perfect copy: 0.1246) | 0.3879 | **0.3753** | 0.3790 |
| Act or wait | 0.1581 | 0.1570 | 0.1591 |
| Card | 1.0261 | 0.9458 | 0.9551 |
| Tile | 3.3046 | 3.1701 | 3.1901 |
| The teacher's card is the likeliest | 51.8% | 58.8% | 58.7% |
| The likeliest tile is within one of the teacher's | 41.1% | 44.3% | 45.2% |
| The value names the winner | 62.6% | 63.0% | 61.9% |

**A false start.** The first try was made with a Python environment that had no CUDA and an old copy of the package. It was noticed and stopped at step 10, and nothing of it was used. Since then the start script checks both before it trains.

**Files**, for each rate: the curve over the run ([1.5e-4](2026-12-29-learning-rate/1.5e-4-curves.csv), [3e-4](2026-12-29-learning-rate/3e-4-curves.csv), [6e-4](2026-12-29-learning-rate/6e-4-curves.csv)) and the last check of each game ([1.5e-4](2026-12-29-learning-rate/1.5e-4-final-games.csv), [3e-4](2026-12-29-learning-rate/3e-4-final-games.csv), [6e-4](2026-12-29-learning-rate/6e-4-final-games.csv)).
