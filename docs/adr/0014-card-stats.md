# 0014. Card stats as a starting point, the learned vector carries most

- Status: Accepted
- Date: 2026-12-23

## Context

[0008](0008-card-representation.md) gives each card a learned vector, its real stats and a form correction, and left open which stats go in.

The stats give a card seen rarely a sensible starting point. But they don't say everything about a card, so the network shouldn't depend on them heavily. The learned vector has to carry a lot of information too.

## Decision

These stats go in:

- **Card:** elixir cost; troop, building or spell; number of units; deploy time; whether it can be placed on the enemy side.
- **Toughness:** hit points, shield, size, weight, immunity to pushback.
- **Attack:** damage per hit, hit speed, damage per second, first-hit delay, splash radius, projectile speed, number of projectiles.
- **Reach:** range, minimum range, sight range.
- **Targets:** hits ground, hits air, only buildings.
- **Movement:** speed, flying, jumps the river.
- **Special:** charge or dash damage, dies when it attacks, what it spawns and how often, death damage and death spawns, building lifetime.
- **Spells and effects:** radius, duration, damage to crown towers, stun, slow, knockback.
- **Ability:** elixir cost, cooldown, duration.

These stay out:

- **Rarity:** it only affects levels, and every match is level 11 ([0006](0006-crforge-release-level-11-full-scope.md)).
- **Role labels** such as "win condition": they are opinions, and the network can work them out.
- **Live values** such as current health or slows: crforge gives them per unit.

The balance between stats and learned vector:

- The learned vector is much wider than the stats and carries most of the information.
- It starts at zero, so an unseen card is its stats. What the games teach takes over as evidence builds.
- Stats are sometimes hidden during training, so the network can't lean on them.

## Consequences

- A card that is rare in the data still leans on its stats.
- Base values have to be converted to level 11 when the table is built.
- Damage is not always on the unit's own row. Of the 171 units that cards summon in the 17.456.261206 tables, 82 list it directly. Others, such as Musketeer, carry it on the projectile.
- The table's values are spot-checked against known cards.
- Some effects are not plain stats, such as the evolved Knight's damage reduction. The form correction has to learn them.
- Odd cards (Mirror, Graveyard, Tornado, Goblin Barrel) rely mostly on the learned vector.
- The exact width of the vector and how often stats are hidden are still to be decided.
