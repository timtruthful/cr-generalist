# 0017. Teacher weights use ratings corrected by our own games

- Status: Accepted
- Date: 2026-12-23

## Context

Each teacher's weight on a deck came from its TowerBench rating there ([0003](0003-per-deck-rating-weights.md), [0016](0016-first-version.md)). Those ratings were measured on another crforge version. On ours the teachers do not play quite as they say. In our first 2,052 recorded games, counting those at normal temperature, GolemSmash v2 played about 40 points above its rating and Plan C about 45 below.

The recorded games already tell us how strong each teacher is here.

## Decision

The weights in the loss come from ratings corrected by the results of our own recorded games.

**Starting point.** The published rating of each teacher on each deck. Three corrections are added to it:

- a shift for the teacher
- a shift for the deck, the same for all teachers
- a deviation of the teacher on that deck

**Few games change little.** Each correction is pulled towards 0. How strongly is chosen by how well games left out are predicted, with a mild preference for small corrections. A part that does not help is left out.

**Which games count.** Those where both teachers played at their author's setting. Decks with swapped cards count as the deck they were made from. Games of a teacher against itself count too, because they tell us about the decks.

**From rating to weight.** The rule of [0016](0016-first-version.md) stays: the best teacher on a deck counts fully, every 100 points below it halve the weight, it counts once, and no decision counts more than 3 times the mean.

**The schedule stays.** Published ratings still decide who plays how many games. The games are not recorded again.

**Once per run.** The ratings are worked out when a run starts and stay the same until it ends. The run's record shows them beside the published ones. A run can also use the published ratings.

## Consequences

- We learn more from the teachers that play well on our version, and less from those that only did elsewhere.
- Two runs on different sets of games may have slightly different weights. Each run's record says which it used.
- The ratings say how the teachers do against each other, not against other bots.
- A shift for a deck changes no weight, as all teachers on the deck share it. It is there so that a strong deck is not taken for a strong teacher.
