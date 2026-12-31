# Architecture decision records

One file per decision: `NNNN-short-title.md`, numbered in order. A decision that is replaced is not edited. A new record supersedes it, and the old one's status says which record replaced it.

| # | Decision | Status |
|---|---|---|
| [0001](0001-goal-generalist.md) | One policy for any deck against any deck | Accepted |
| [0002](0002-imitate-towerbench-bots.md) | Imitation data from TowerBench bots playing each other | Accepted |
| [0003](0003-per-deck-rating-weights.md) | Weight imitation games by the bot's per-deck rating | Accepted; the rating behind the weight superseded by [0017](0017-ratings-corrected-by-our-games.md) |
| [0004](0004-ppo-after-imitation.md) | PPO self-play after imitation | Accepted; completed by [0018](0018-ppo-first-run.md) |
| [0005](0005-towerbench-bots-usable.md) | Bots submitted to TowerBench may be used | Accepted |
| [0006](0006-crforge-release-level-11-full-scope.md) | Newest crforge release, level 11, everything in scope | Accepted |
| [0007](0007-record-the-whole-process.md) | Record how the model was made, not only what it is | Accepted |
| [0008](0008-card-representation.md) | Cards as a learned vector per name, real stats and a form correction | Accepted |
| [0009](0009-board-reading.md) | Compare units with each other, then place them on a map | Accepted |
| [0010](0010-memory.md) | LSTM memory, with the current situation sent around it | Accepted |
| [0011](0011-action-steps.md) | Act or wait first, then the card, then the tile | Accepted |
| [0012](0012-training-only-privileged-value.md) | The value may see the enemy's hand and elixir during training | Accepted |
| [0013](0013-size-target.md) | Aim for about 15M parameters | Accepted |
| [0014](0014-card-stats.md) | Card stats as a starting point, the learned vector carries most | Accepted |
| [0015](0015-measuring-progress.md) | Measure against several opponents, with cr-rl held out | Accepted; held-out bot superseded by [0016](0016-first-version.md) |
| [0016](0016-first-version.md) | First version: imitation only, on 86 cards, with Buttercup held out | Accepted; the rating behind the weights superseded by [0017](0017-ratings-corrected-by-our-games.md) |
| [0017](0017-ratings-corrected-by-our-games.md) | Teacher weights use ratings corrected by our own games | Accepted |
| [0018](0018-ppo-first-run.md) | PPO: imitation is a launch, then it learns from its own games | Accepted |
