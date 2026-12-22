# 0012. The value may see the enemy's hand and elixir during training

- Status: Accepted
- Date: 2026-12-23

## Context

PPO ([0004](0004-ppo-after-imitation.md)) needs a value: a judgement of who is winning. In play, the enemy's real hand and elixir are hidden. In training they are available, because crforge writes both seats' observations. SF-Net's value sees hidden enemy cards.

## Decision

Let the value see the enemy's real hand and elixir during training. The policy never receives them.

We want a strong model. Hidden information is fine where it helps training, as long as the model doesn't use it in play.

## Consequences

- The value is used in PPO only. It is dropped for play, so the released policy doesn't cheat.
- The risk: the value can credit moves that were right only because of cards the policy could not see.
