# 0016. First version: imitation only, on 86 cards

- Status: Accepted; the rating behind the weights is superseded by [0017](0017-ratings-corrected-by-our-games.md)
- Date: 2026-12-23

## Context

The earlier records leave several points open: how a rating becomes a weight ([0003](0003-per-deck-rating-weights.md)), which bots are the teachers, and whether the network fits our graphics card ([0013](0013-size-target.md)). Some points are easier to settle once we have seen a model play.

cr-rl was to be the held-out bot ([0015](0015-measuring-progress.md)), but its weights are no longer published.

## Decision

Build a first version, see how it plays, then settle the rest. It learns by imitation only ([0002](0002-imitate-towerbench-bots.md)). Self-play ([0004](0004-ppo-after-imitation.md)) comes later. The any-deck goal ([0001](0001-goal-generalist.md)) stays, and cards and decks widen after this version.

**Cards.** The 86 used by TowerBench's 20 popular decks. The card table has room, with stats, for every card.

**Decks.** About 80% of games use the 20 popular decks. About 20% use the same decks with 1-3 cards swapped within the 86.

**Teachers.** GolemSmash v1 and v2, Kylmaro, Plan C, and RoyaleFish v3634 with a small share for variety. SF-Net is left out because of doubts about where it comes from.

**Weights.** This fills the open point in [0003](0003-per-deck-rating-weights.md):

- The best teacher on a deck counts fully. Every 100 rating points below it halve the weight.
- The weight counts once. Better teachers already get more games, so the loss corrects for each teacher's share of a deck's decisions. No decision counts more than 3 times the mean.
- Four decks have no board rating of their own: goblin-giant, mega-knight, miner and three-musketeers. They use the teacher's overall rating.

**Temperature.** About 80% of games are played at each author's own setting. In about 20% the temperature of the card and the tile is doubled, for messier positions. The saved probabilities are always those at the author's setting, and we learn from them.

**Mirroring.** Games are flipped left-right at random when loaded for training.

**Refused ability presses.** A repeated press that the game can only refuse is taught as a wait.

**Held out.** Buttercup takes the place of cr-rl. It is never a teacher and never a training opponent. It learned from human games, so it is the most independent of the teachers. The rest of [0015](0015-measuring-progress.md) stands.

**Amount.** 20,000 games first, and about 60,000 if more games still help.

**Size and training.** The large network of [0013](0013-size-target.md), 15.7M parameters. Full precision, learning rate 3e-4, 3 passes over the games.

**No pass marks up front.** We measure it as in [0015](0015-measuring-progress.md), a human plays it, and we judge the results then.

## Consequences

- Adding a card later needs more training, but no redesign.
- The network fits the GTX 1650. It takes 3.0 GB on crowded boards and learns from about 371 decisions a second while the card is held at 84 °C. A pass over 20,000 games takes 26 to 28 hours.
- The held-out bot no longer shares an author with Plan C, which was a worry in [0015](0015-measuring-progress.md).
- Plan C, and Kylmaro which is built on it, are under the MITNC-1.0 licence. We read it as excluding one company, not independent people who do their own training. Its notice goes with any games or weights we publish that were made from these bots.
- About 20 test decks that it never trains on are still to be decided.
- Which learning rate is best over days is still open.
