# 0011. Act or wait first, then the card, then the tile

- Status: Accepted
- Date: 2026-12-23

## Context

The TowerBench bots split the action choice into steps, in two ways:

- **Act or wait first, then what to play:** GolemSmash v2, FirstLight and its derivatives, SF-Net, Buttercup, ClashFormer.
- **Waiting and the cards in one combined choice:** Plan C, Kylmaro, cr-rl, RoyaleFish v3634, Q7.

The two designs can express the same behaviour, and the leaderboard doesn't decide between them.

## Decision

Choose a move in three steps:

1. act or wait;
2. which of the 4 cards or 2 abilities;
3. for a card, which of the 576 tiles.

Every step sees the full situation. The tile step also sees the chosen card and the full map ([0009](0009-board-reading.md)).

We chose this because it gives more control at no real compute cost.

## Consequences

- Timing and card choice can be trained, measured and explored separately.
- The number of affordable cards doesn't shift the balance between acting and waiting.
