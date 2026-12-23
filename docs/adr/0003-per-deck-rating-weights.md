# 0003. Weight imitation games by the bot's per-deck rating

- Status: Accepted; the rating behind the weight is superseded by [0017](0017-ratings-corrected-by-our-games.md)
- Date: 2026-12-22

## Context

Bots differ in strength, and so does each bot from deck to deck. TowerBench publishes an overall rating and a rating per deck archetype. GolemSmash is about 1535 overall but about 1400 on Hog 2.6. With overall ratings as weights, most of the Hog 2.6 data would come from a bot that's weaker with that deck.

## Decision

Weight each game's moves by the playing bot's TowerBench rating on the deck it played in that game.

## Consequences

- Each deck is learned mostly from the bots that play it best.
- Needs the per-deck tables, and a rule for decks or bots missing from them.
- How the rating turns into a weight (linear, softmax with a temperature, a cutoff) is still to be decided.
