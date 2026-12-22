# 0006. Newest crforge release, level 11, everything in scope

- Status: Accepted
- Date: 2026-12-22
- Correction (2026-12-23): the full release tag is `v16.635.13-range-16.635.10-16.635.13`; the short form `v16.635.13` used below does not resolve. The decision is unchanged.

## Context

The Hog run trained at level 16 on data 16.635.3, and its model had to be remapped to TowerBench's data. upstream crforge (voonhous/crforge) tags releases per client version. On 2026-12-22 the newest is `v16.635.13` (data 16.635, Dec 1). `main` is already on 17.456, the version TowerBench runs (`00739ac`, 17.456.261213).

## Decision

- Always run on the newest **tagged release** of upstream crforge, `v16.635.13` today, and move when a new release is tagged.
- Play every match at level 11: cards and towers.
- Everything is in scope: evolutions, heroes and champions.

## Consequences

- The TowerBench bots were built for 17.456. Running them on 16.635 needs a card-name vocabulary remap, and a card missing from 16.635 needs a proxy or keeps its bot out.
- Our model faces TowerBench through the same remap in the other direction (as the Hog model did).
- Each new release means rebuilding the tables and remapping saved models by card name.
- Evolution slots, hero slots and champion abilities must be handled in decks, observation and actions from the start.
