# 0008. Cards as a learned vector per name, real stats and a form correction

- Status: Accepted
- Date: 2026-12-23

## Context

The policy has to cope with cards it saw rarely, so cards can't be learned only as ids ([0001](0001-goal-generalist.md)). Card ids also move between data versions, and we move with every crforge release ([0006](0006-crforge-release-level-11-full-scope.md)). Evolutions, heroes and champions are all in scope.

crforge 16.635.13 gives form and evolution progress directly: `hand_form`, `deck_evolution`, `enemy_play_form`, `enemy_seen_evolution`, `enemy_seen_evolution_need` and the ability rows. An evolved or hero unit on the board has its own `row` id.

## Decision

Represent each card by:

- one learned vector per card name;
- the card's real stats;
- for each evolved or hero form, a separate learned correction that starts at zero.

Champions are ordinary cards with their own names. Evolution cycle progress and ability state are extra inputs.

## Consequences

- Vectors are keyed by name, so they survive ids moving between data versions.
- The stats help with cards that are rare in the data.
- A correction that sees few examples stays near zero, so a rare form is treated as its base card.
- Nothing on our side has to count evolution cycles.
- The stats table is rebuilt for each crforge release.
- Which stats go in is still to be decided (issue #7).
