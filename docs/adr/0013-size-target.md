# 0013. Aim for about 15M parameters

- Status: Accepted
- Date: 2026-12-23

## Context

We want the strongest model we can train, and training runs on a GTX 1650 (4 GB).

Bigger is not automatically stronger. The top two TowerBench bots are about 9M, while the 35M and 39M bots rank 5 and 15. A larger network also gets fewer matches in the same time.

## Decision

Start from a large network of about 15M parameters:

- 6 attention layers, 320 wide;
- an LSTM of 768;
- a map with 4 residual blocks of 96 channels.

The parameter count is a rough estimate, not a measurement.

## Consequences

- A speed and memory test on the GTX 1650 comes before real training.
- If the card can handle more, the size may go up.
- If it doesn't fit, the numbers go back for a new decision. The size is not shrunk silently.
