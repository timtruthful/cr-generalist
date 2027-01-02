# Do the published bots run on our release?

Before choosing teachers ([0005](../adr/0005-towerbench-bots-usable.md)), each bot on TowerBench's board was run on crforge as we use it. Done on 22 and 23 December 2026. This record was written later, on 2 January 2027, from the report and outputs of the time.

- **Setup:** crforge v16.635.13 (`1f4243c4`), data 16.635.8, level 11, plays 20 ticks after the decision. TowerBench's own runner (`towerbench-eval` `b4301987`, `towerbench-adapters` `2596bde9`) played each bot against crforge's ScriptedBot: two decks, each once from both seats, so 4 games a bot.
- **Result:** 13 of the 15 bots ran. All finished 4 of 4 games with no error and no illegal action. cr-rl could not run because its weights are no longer published; SF-Net was left alone because it has no licence and was not published by its makers.
- **Four games do not show who is stronger.** This check makes no claim about strength.
- **Scripts:** [ops/teacher-check](../../ops/teacher-check).

| Bot | Source commit | Licence as stated | What came out |
|---|---|---|---|
| GolemSmash v1, v2 | `d7f3ee9b` | MIT | usable; v2 needs card names translated from data 17.456 |
| RoyaleFish v275, v1881, 12M, v3634 | `706c5c9a` | Apache-2.0 | usable; the first two are slow (0.2 to 0.6 s a decision on the processor) |
| FirstLight Everlight | `d29716d5` | Apache-2.0 | usable, slow |
| Light Probe v7 | `b8aa76f7` | MIT | usable, slow, made for one deck |
| Kylmaro | `4c6e0567` | MIT stated, built on Plan C | usable, made for one deck; no ability in 793 chances |
| Plan C | `df6874e0` | MITNC-1.0 | usable; two inputs (30 combat values a unit, and the enemy's card cycle) are filled with zeros |
| ClashFormer v4 | `13c7b623` | Apache-2.0 | runs, but has no output for abilities |
| Q7 | `0eb79d88` | GPL-3.0 | runs, but wants a decision every tick: at our 5 ticks it is at full elixir 14% of the time instead of 2% |
| Buttercup | `28427bf5` | Buttercup Attribution License | runs; chosen as the **held-out bot** |

**Do they see the board the right way round?** Of the cards played off the centre on a bot's own half while an enemy unit was there, 143 of 172 went to that enemy's side in seat 0 and 129 of 156 in seat 1, 83% each. A random player had 16 of 32. A mirrored seat would show as half or less. For one bot in one seat the counts are small.

**Abilities** are rarely used by any of them. For Plan C and Kylmaro the chances were read out: an ability was offered whenever it was ready and got 0.0001 to 0.03. So that is how they play and not a fault of the adapter.

**Cards known.** The data has 123 playable cards, 45 evolved and 18 hero forms. Every bot has an entry for all 123; a few forms are missing in Plan C, Kylmaro, RoyaleFish and Buttercup. An entry does not mean it was trained on.

**Why Buttercup is held out.** Its documentation says it learned from about 227,000 human replays, so it shares less with the teachers than the other bots do. It was made for data 16.635.3 and reads Minion Giant as Baby Dragon and the hero Ice Wizard as the plain one. Decks with those cards are no fair test against it.
