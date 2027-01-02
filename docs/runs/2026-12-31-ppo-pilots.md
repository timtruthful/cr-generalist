# Three pilots before the first PPO run

Short runs on 31 December 2026 to find out whether PPO from [the imitation weights](2026-12-29-imitation.md) learns at all and with which settings. The first got weaker. Finding out why gave the settings of [the long run](2026-12-31-ppo.md) and [0018](../adr/0018-ppo-first-run.md). This record was written later, on 2 January 2027, from the pilots' own records and the outputs of the matches.

- **All three** start from `weights-0023053.pt`, on a GTX 1650 with data 16.635.8 and crforge v16.635.13, with 96 battles side by side. Only the value learns for the first 200,000 decisions, then the tie to imitation falls to 0 over 300,000.
- **Scripts and configs:** [ops/pilots](../../ops/pilots). **Curves:** [pilot 1](2026-12-31-ppo-pilots/pilot1-curves.csv), [2](2026-12-31-ppo-pilots/pilot2-curves.csv), [3](2026-12-31-ppo-pilots/pilot3-curves.csv); share of each card: [1](2026-12-31-ppo-pilots/pilot1-cards.csv), [2](2026-12-31-ppo-pilots/pilot2-cards.csv), [3](2026-12-31-ppo-pilots/pilot3-cards.csv).

| | Pilot 1 | Pilot 2 | Pilot 3 |
|---|---|---|---|
| Time, UTC | 06:18 to 07:45 | 07:47 to 08:41 | 09:26 to 12:59 |
| Code (from before #22 was merged) | `5c5a74a8813d` | `60f351f5` | `dae74dc5` |
| Config | [pilot1.toml](../../ops/pilots/pilot1.toml) | [pilot2.toml](../../ops/pilots/pilot2.toml) | [pilot3.toml](../../ops/pilots/pilot3.toml) |
| Decisions, updates | 927,429, 47 | 869,602, 11 | 3,224,221, 41 |
| Decisions a battle in a round | 128 | 512 | 512 |
| Minibatch | 3,000 | 6,000 | 6,000 |
| Learning rate | 1e-4, up to 3e-4 | 1e-4, up to 3e-4 | 5e-5, never more |
| Floor under exploration | none | yes | yes |
| KL to the imitation at the end | 0.106 | 0.034 | 0.054 |

The code of the pilots was on a branch. #22 was merged as one commit, so these commits are not in the history of `main`.

## Did they get stronger?

Matches against the starting network, apart from the training: 100 deals, each played twice with the seats changed over, the same deals for all. Everybody draws from its chances. 95% intervals over the pairs.

| Player | Games won | Score | 95% interval |
|---|---|---|---|
| Pilot 1 after its warm-up, which changes no move (a check) | 104 of 200 | 52% | 46.1 to 57.9 |
| Pilot 1 at about 0.83 million decisions | 64 of 200 | **32%** | 25.7 to 38.3 |
| Pilot 2 at 0.87 million | 97 of 200 | 48.5% | 42.7 to 54.3 |
| Pilot 3 at 0.87 million | 107 of 200 | 53.5% | 47.7 to 59.3 |
| Pilot 3 at 3.2 million | 120 of 200 | **60%** | 53.9 to 66.1 |

## What each taught

**Pilot 1: it got clearly weaker.** Its rate had climbed to the limit of 3e-4, because the rule that steers it saw each update move the policy only a little. Before blaming the settings, the parts were checked for faults:

- Battles in which one seat never plays: the other wins all of them, and the tower lead has the right sign from both seats.
- Rewards were worked out again from crforge for 189 real games and agreed.
- The start against itself with the decks exchanged, 400 games: 49.2% (43.8 to 54.7), so neither seat is favoured.
- On a toy game the trainer goes from 55% to 100%.

No fault was found. What remained was noise.

**The noise, measured.** Three rounds of the starting network, 282,000 decisions, were split into 36 groups, and their gradients compared. Where groups agree is signal, the rest noise. Needed until half of an Adam step is signal:

| Part of the loss | Decisions | Points the same way as lambda 0.98 (cosine) |
|---|---|---|
| Policy, GAE lambda 0.98 (used) | 1,600,000 | 1 |
| Policy, lambda 0.95 | 800,000 | 0.90 |
| Policy, lambda 0.8 | 280,000 | 0.54 |
| Value | 110,000 | 0.03 |

A round of pilot 1 had about 20,000 decisions, later ones 80,000. So each step is mostly noise, and with a high rate the network walks away from its start at random. The KL cannot see that.

**Pilot 2: larger rounds and minibatches** stopped most of the loss, but it did not get better. The floor under exploration was new as well, yet no step came near it.

**Pilot 3: a low limit for the rate.** It differs from pilot 2 in the rate alone, and got better with more decisions. At the same 0.87 million the intervals of the two overlap, so the gain of the low rate rests on the explanation above and on what came after. In training it scored 52 to 62% against the start. No card was given up; the least played, Golem, stayed at 54% of its share.

**In general:** a pilot of less than about 1.6 million decisions cannot show whether these settings learn.

## Leaning a whole game towards acting or waiting

An idea for exploration: one seat plays a whole game with its chance to act pushed up or down. Pilot 3's last network with a lean against itself without, 200 games each:

| Lean on the logit of acting | Score | 95% interval |
|---|---|---|
| +1 | 39% | 33.3 to 44.7 |
| +0.5 | 44% | 38.0 to 50.0 |
| −0.5 | 49% | 43.4 to 54.6 |
| −1 | 39% | 32.5 to 45.5 |

It costs games, so it is built in but switched off (`lean = 0` in the config). Trying it is an open item of [#11](https://github.com/timtruthful/cr-generalist/issues/11).

## From pilot 3 to the long run

The long run has pilot 3's settings with a longer warm-up (1.5 million decisions), a longer tie (25 million) and a rate that may fall to 1e-5. How sure a promotion must be was worked out by simulation: looked at again and again, an equal version would pass in 2 to 4% of stretches of 30 million decisions, and one that wins 55% in 92%.
