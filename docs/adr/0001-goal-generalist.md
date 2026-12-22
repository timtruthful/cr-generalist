# 0001. One policy for any deck against any deck

- Status: Accepted
- Date: 2026-12-22

## Context

Earlier attempts each trained one matchup. Versions A-D (Nov 2026) and the Hog 2.6 PPO run (Dec 2026, released as timtruthful/hog26-ppo) both played Hog 2.6 against Hog 2.6. Handed any other deck, the Hog model runs but plays it badly. TowerBench rates bots across 20 meta archetypes.

## Decision

Train one policy that plays any deck against any deck in crforge.

## Consequences

- The network can't learn cards only as ids; it has to cope with decks and matchups it saw rarely.
- Evaluation has to separate skill from deck advantage (open, see the plan issue).
- Much harder than the single-matchup runs.
