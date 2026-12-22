# 0009. Compare units with each other, then place them on a map

- Status: Accepted
- Date: 2026-12-23

## Context

The board arrives as a list of units, each with its position and its current target. What matters is both how units relate to each other and where they stand.

The TowerBench bots use a map in two ways. GolemSmash (v1 and v2) uses its map for placement only: traced in the published ONNX files, its card choice and value do not depend on it. cr-rl and FirstLight also feed a map summary into their LSTM. This doesn't show that either way is better, since the bots differ in much else.

## Decision

- Compare units with each other first: attention over the units, with pairwise distances and targets supplied.
- Then write each unit's resulting vector to its tile on an 18x32 map, and run convolutions over the map.
- Use the map for the whole decision, not only placement: its summary also feeds the memory ([0010](0010-memory.md)) and the card choice ([0011](0011-action-steps.md)).

## Consequences

- The map summary can be switched off, so its worth can be tested.
- We are unlikely to run that comparison if testing both needs a lot of compute. In that case the design stays whole, and the summary's benefit stays unproven.
