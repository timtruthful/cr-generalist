# 0010. LSTM memory, with the current situation sent around it

- Status: Accepted
- Date: 2026-12-23

## Context

Most TowerBench bots have some memory. Plan C, cr-rl and FirstLight use an LSTM, Buttercup and Q7 a GRU. GolemSmash, the top bot, has no recurrent layer.

If everything has to pass through the memory, details of the present can be squeezed out. FirstLight avoids this by also sending the current situation around its memory.

## Decision

Use an LSTM. Send the current situation around it as well, straight to each action step ([0011](0011-action-steps.md)).

## Consequences

- The action steps see both what the memory kept and the present in full detail.
- Training needs stretches of consecutive decisions, not single ones, which is heavier on 4 GB.
