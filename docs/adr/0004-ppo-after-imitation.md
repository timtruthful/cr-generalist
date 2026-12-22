# 0004. PPO self-play after imitation

- Status: Accepted
- Date: 2026-12-22

## Context

Imitation can at best reach its teachers' level ([0002](0002-imitate-towerbench-bots.md)). The top TowerBench bots go further by fine-tuning their imitation policy with PPO.

## Decision

After imitation, improve the policy with PPO self-play, starting from the imitation weights.

## Consequences

- PPO can drift away from what imitation taught it. How to keep it close at first (a KL penalty to the imitation policy, its strength, when to relax it) is still to be decided.
- The opponents for PPO (self, past snapshots, the teacher bots) are still to be decided.
- The Hog run's lessons apply: the scripted bot stops telling you anything early, and changing several things at once hides which one did the harm.
