# 0015. Measure against several opponents, with cr-rl held out

- Status: Accepted; its held-out bot (cr-rl) is superseded by [0016](0016-first-version.md)
- Date: 2026-12-23

## Context

No single opponent tells us whether the policy is good. Earlier runs and the TowerBench bots show how a number can mislead:

- The Hog 2.6 run beat the scripted bot about 100% of the time, then lost 4-0 to a human.
- Version C improved against itself but got worse against version B.
- FirstLight's 80% win rate came mostly from games where the opponent barely acted.
- A student looks good against the teachers it copied ([0002](0002-imitate-towerbench-bots.md)).

A win rate between two decks also mixes skill with deck advantage ([0001](0001-goal-generalist.md)).

## Decision

**Opponents.** Each answers a different question:

| Opponent | What it tells us |
|---|---|
| Our own older versions | Is it improving? |
| The teacher bots | Has it caught up with them? |
| A strong bot it never trains on | Is it good, or only good at copying? |
| TowerBench's own evaluation | How does it rate from the outside? |
| A strong human player, at milestones | Does it hold up against a person? |

TowerBench runs 17.456, so our model plays there through the card remap of [0006](0006-crforge-release-level-11-full-scope.md).

**Held out.** The bot it never trains on is cr-rl. It is never a teacher and never a training opponent. This narrows [0002](0002-imitate-towerbench-bots.md) and [0005](0005-towerbench-bots-usable.md). If cr-rl can't run on our crforge release, another strong bot takes its place.

**Decks.** Every matchup is played twice with the decks swapped, so deck advantage cancels. We use common decks plus some that never appear in training.

**Games.** 200 games for a quick check that only spots breakage. 2,000 or more before we claim progress. These counts are for measuring a version. Checks during training may use fewer games, or whatever works for training. Such a check shows a trend; it is not enough to claim progress.

**Reported.** One overall rating with its confidence interval, plus the worst decks.

**Behaviour.** Alongside the rating we track elixir wasted, cards per game, abilities used, and whether the opponent was active.

**Rule for "better".** A new version replaces the old one only if it beats it head to head and does not get worse against the held-out bot.

## Consequences

- Holding cr-rl out costs us one teacher.
- cr-rl and Plan C have the same author. If Plan C is a teacher, the two may share habits, and the held-out test is less independent.
- None of the bots has been confirmed to run on our release yet (issue #6).
- Small gains are expensive to prove. Detecting a 50-point rating gain (57% wins) takes about 400 games, and 20 points about 2,400 (95% confidence, 80% power, treating games as independent).
- Which decks we use is still to be decided.
- How results are combined into the rating (for example Bradley-Terry, as TowerBench does) is still to be decided.
