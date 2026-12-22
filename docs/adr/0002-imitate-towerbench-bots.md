# 0002. Imitation data from TowerBench bots playing each other

- Status: Accepted
- Date: 2026-12-22

## Context

RL from scratch was slow in earlier runs, and with many decks it would be slower. The strong bots on TowerBench's bot-vs-bot leaderboard (crforge `00739ac`, data 17.456.261213, level 11) start from imitation. Their weights are public on GitHub or Hugging Face. A human replay set exists too (IL_Replay_1115, 156k games recorded on 16.635.8), but it was not chosen.

## Decision

Download the public TowerBench bots, have them play each other in crforge, and train the first policy by imitating their moves.

## Consequences

- We generate as much data as we want, on the exact simulator and data version we train on, with every observation and action in crforge's own schema.
- A student can at best match its teachers (hence [0004](0004-ppo-after-imitation.md)).
- Each bot has to run in our harness: weight format, the simulator and data version it was built for, and card vocabulary remapping are per-bot work.
- Licenses need checking bot by bot (SF-Net states none, Buttercup "Other", Q7 GPL-3.0).
- The teachers can't be the only yardstick: a student looks good against the teachers it copied.
