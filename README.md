# cr-generalist

One policy that plays any Clash Royale deck against any deck, in the [crforge](https://github.com/voonhous/crforge) simulator: imitation first, then reinforcement learning.

The design is recorded in [docs/adr](docs/adr), every run and evaluation in [docs/runs](docs/runs/README.md). [How we work](docs/how-we-work.md) goes through the steps from recorded games to a run under way, and [ops](ops) has the scripts and configs that started, watched and checked our runs.

What exists so far is the card table, the observation encoder, the network, left-right mirroring, the generator of teacher games, the training that imitates them, the PPO training that goes on from there with games of its own, and the measuring of win rates.

- **The first imitation run is finished** ([record](docs/runs/2026-12-29-imitation.md)). Its network wins 2 to 40% against its seven teachers and 52% against a bot it never learned from ([record](docs/runs/2026-12-31-win-rates.md)), and has a rating of 934 on TowerBench, 95% interval 879 to 989 ([record](docs/runs/2026-12-31-towerbench.md)).
- **The first PPO run is under way** since 31 December 2026 ([record](docs/runs/2026-12-31-ppo.md)).
- **No weights are published yet.**

Work is tracked in this repository's [issues](https://github.com/timtruthful/cr-generalist/issues) and pull requests.

## Usage

Python 3.11 or newer:

```sh
pip install -e ".[dev]"            # the package, pytest and ruff
pip install -e ".[dev,crforge]"    # and what crforge's Python package needs, to play battles
```

The scripts, and the tests that play real battles, need a crforge build and its game tables. No game data is in this repository; keep what you build from it out as well.

| Variable | What it names |
|---|---|
| `CRFORGE_INSTALL` | crforge's installed `env` module (`env/build/install/env`) |
| `CRFORGE_TABLES` | the game-tables folder of a data version |
| `CRFORGE_PYTHON` | crforge's `python` folder, if its package is not installed |
| `CARD_TABLE` | the card table file, written by the first script and read by the others |

```sh
python scripts/build_card_table.py     # builds the card table and prints its coverage
python scripts/spot_check.py           # compares it with what happens in battles
python scripts/check_symmetry.py       # does crforge play a mirrored battle as the mirror image?
python scripts/check_symmetry.py --games 60
python scripts/bench.py --preset large --device cuda --lengths 16 32 64 --batches 2 4 8 16
pytest                                 # what needs crforge is skipped without it
```

Rebuild the card table for each crforge data version. Saved weights carry their card names, so `Model.load` fits them to a table with other cards.

```python
import torch
from cr_generalist import CardTable, Layout, Mirror, Model, preset

table = CardTable.load("card_table.npz")
layout = Layout(battles.metadata)              # of a crforge VectorBattle, or its exported JSON
model = Model(preset("large"), layout, table)  # or "medium", "small"; preset("large", map_summary=False)

# Play: one decision for each battle of a batch.
state = model.initial_state(batch)
out = model.step(obs, mask, state, start)      # start: true where an episode begins
actions, log_prob = out.policy.choose()        # crforge action numbers, always open in the mask
state = out.state

# Train: stretches of decisions, (batch, time, ...). The enemy seat's observations are for the
# value alone.
out = model.sequence(obs, mask, state, start, enemy_obs)
log_prob = out.policy.log_prob(actions)

# Mirror a recorded game as it is loaded, half the time.
mirror = Mirror(layout, table)
obs, masks, actions, mirrored = mirror.game(obs, masks, actions, probability=0.5, rng=rng)
```

### Recording teacher games

`scripts/generate_games.py` lets teacher bots play each other and records what each seat saw and did ([0002](docs/adr/0002-imitate-towerbench-bots.md)). No bot, weights or game is in this repository. A config file outside it lists the teachers; [configs/generate.example.toml](configs/generate.example.toml) explains each setting, and `cr_generalist/teachers.py` what an adapter must offer.

```sh
python scripts/generate_games.py config.toml --plan       # what would be played, and its coverage
python scripts/generate_games.py config.toml --games 300  # a trial: the schedule's first 300 games
python scripts/generate_games.py config.toml              # the rest
python scripts/report_games.py games                      # what a folder of games holds
```

- **Run it in a sandbox without network.** Bots are other people's programs. They need to read the build, the tables and their own files, and to write to the output folder only.
- **It can be stopped at any time.** The same command goes on with exactly the missing games. In the output folder, `touch stop` ends it, `touch pause` makes it idle until the file is removed, and `status.txt` says how far it is. Only the games in play are lost.
- **It keeps out of the way.** Short rests hold the GPU near a target temperature, it idles if the card gets hotter all the same, works only a share of the time if told to (`work_share`), and stops when the disk fills up. If the output is on a virtual disk, name the disk below it in `also_watch`: a virtual disk may claim more free space than there is.
- **Any first part of the schedule is a balanced sample of the whole**, and more games can be asked for later.
- Matches follow [TowerBench's rules](https://github.com/ofthevalley/towerbench-eval/blob/main/docs/spec.md): a decision every 5 ticks, plays that run 20 ticks later, level 11, each teacher shown its own seat alone.

`cr_generalist/games.py` describes the file format and reads it:

```python
from cr_generalist.games import game_files, read_game

for path in game_files("games"):
    game = read_game(path)
    for seat, about in zip(game.seats, game.meta["seats"]):
        seat.observations, seat.masks, seat.actions   # and p_act, p_option, p_tile where given
        about["weight"]                               # of this teacher on this deck
```

The 20 decks in `cr_generalist/decks/test.json` are never trained on: each differs in at least 3 cards from every deck the generator plays, swapped ones included.

### Training on recorded games

The first version copies the teachers' recorded games: no self-play and no reward.

```sh
python scripts/overfit.py --folder /tmp/overfit          # can it learn a few battles by heart?
python scripts/bench_training.py --games games --size large --shapes 2x64 4x64/64
python scripts/report_ratings.py games                   # the teachers' ratings and weights
python scripts/train.py --run runs/first --games games   # starts the run, or goes on with it
python scripts/play_check.py --weights runs/first/weights-0002500.pt --games 200
```

- **Better teachers count more, once.** On each deck a teacher's influence is its agreed weight ([0003](docs/adr/0003-per-deck-rating-weights.md)). The schedule already gives the better ones more games, so a decision's weight in the loss is the agreed one over the share of that deck's decisions its teacher has. The mean is 1 and the most 3 (`MOST_WEIGHT`). `record.md` lists both numbers and the influence for every deck and teacher.
- **How good a teacher is comes from our own games** ([0017](docs/adr/0017-ratings-corrected-by-our-games.md)). Its published rating on each deck is corrected by the results of the recorded games, once, when a run starts (`cr_generalist/ratings.py`). `report_ratings.py` prints the same table for a folder without starting a run, and how much better the corrected ratings predict games left out. `--ratings published` goes without the correction.
- **A press of an ability that can only be refused is taught as a wait.** Until 20 ticks after a press the ability still looks ready, and teachers often press again for nothing. Their chance of doing so goes to waiting too (`useless_presses` in `loader.py`).
- **It can be stopped at any time.** The same command goes on with the same numbers as if it had never stopped. In the run's folder, `touch stop` (or Ctrl-C) ends it after the step it is in, `touch pause` makes it idle until the file is removed, and `status.txt` says how far it is. A kill loses at most the last five minutes.
- **It can go back.** Each time it keeps weights, every 2,500 steps, it also keeps a backup of the whole checkpoint, such as `state-0002500.pt`. Copy that over `state.pt` and give the same command. What the run had made after that step moves to `abandoned/`.
- **It keeps out of the way**, by the same limits as the generator: short rests hold the GPU at 84 °C (`--target-c`), it idles at 88 °C until 82 °C (`--hot-c`, `--cool-c`), and `--work-share 0.6` works at most 60% of the time. Every script that uses the GPU keeps to these.
- **If the network does not fit in memory, keep its size and give up time:** fewer `--lanes` with more `--accumulate` is the same step in smaller parts, `--read-slice` works part of the forward pass out twice, and only a shorter `--length` costs the memory something.
- **Full precision is the default, because it is the fastest on a GTX 1650.** That card's library has no `bfloat16` convolutions, so they run one map at a time, and its `float16` ones are slower still and give gradients that are not finite. Another card may differ: `bench_training.py --amp off bfloat16` measures it. Steps that are not finite are skipped, and 25 in a row end the run.
- **`record.md` and `curves.csv` are the run's record** for `docs/runs` ([0007](docs/adr/0007-record-the-whole-process.md)). Changing the setting during a run needs `--change "why"`, which goes in there.

Most decisions are waits, so each step of a move is reported apart. Read `act_learned` first: 0 is a network that only knows how often the teacher acts, 1 is a perfect copy, and one that always waits is below 0. To compare networks, `loss` is all three steps together for each decision where acting is possible, and `final-games.csv` has it for each game of the last check. Where a teacher's probabilities are saved, a perfect copy's loss is not 0 but the teacher's own uncertainty, the `floor` columns.

### Learning from its own games

`scripts/ppo.py` goes on from imitation weights with PPO ([0018](docs/adr/0018-ppo-first-run.md)). It plays against itself, its best and older versions and other bots, and learns while it plays. [configs/ppo.toml](configs/ppo.toml) holds every number of the design. The bots are listed in a second config like the generator's, kept outside this repository; the held-out one is refused.

```sh
python scripts/ppo.py configs/ppo.toml --run runs/ppo --bots bots.toml --start-from runs/first/weights-0023053.pt
```

- **Run it in a sandbox without network**, like the generator: bots are other people's programs. They run on the CPU in processes of their own and answer while the GPU works. A bot that fails costs only its game; the run counts and names such games.
- **It starts from imitation, but is not held to it.** First only the value learns, then a tie to the imitation network falls to exactly 0. From there on it learns from its own games alone.
- **It can be stopped at any time.** The same command goes on. In the run's folder, `touch stop` (or Ctrl-C) ends it once the update it is in is done, about a minute at most, and `touch pause` makes it idle within seconds until the file is removed. The games in play are lost. A kill also loses what came after the last checkpoint, at most half an hour.
- **`status.txt`** says where it stands: speed, the score against each bot and version with the games counted, how far an update moves the policy, how freely each step of a move still varies and whether it is on its floor, what the value foresees, cards and wasted elixir a game, and the cards it plays less than at the start. `curves.csv` and `cards.csv` keep these over time.
- **`record.md`** gets every promotion, return, plateau and change with its numbers. Changing the config during a run needs `--change "why"`, which goes in there.
- **Promoted versions are kept for good** in `versions/`, and `scripts/win_rate.py` can play them. Of the checkpoints it keeps the newest few, then one a day, one a week and one every four weeks. To go back, stop it, copy one over `state.pt` and give the same command.
- **It asks for a person** in two files: `decision-needed.txt` when it has stopped getting better, where it goes on all the same, and `alarm.txt` when it went wrong twice and stopped.
- **It can move to another computer.** Change `battles`, `rollout`, `minibatch`, `lanes` and `bot_processes` to fit it, say so with `--change`, and it goes on from its checkpoint.
- **It keeps out of the way**, by the same heat limits as the imitation training.

The scores in its status come from training games, with changed decks and a changing network. For a real comparison use the next script.

### Win rates against other bots

`scripts/win_rate.py` plays saved weights against one bot, as [0015](docs/adr/0015-measuring-progress.md) asks. The opponents are the `[[teachers]]` of a config like the generator's, kept outside this repository, and here the held-out bot may be one.

```sh
python scripts/win_rate.py opponents.toml --opponent my-bot --weights runs/first/weights-0002500.pt --pairs 100
python scripts/win_rate.py opponents.toml --opponent my-bot --weights runs/first/weights-0002500.pt --pairs 200  # 100 more
```

- **Each battle is played twice** with the two players changed over, so neither a deck nor a seat counts. The 95% interval is worked out over these pairs. The decks and seeds are the same for every opponent and all weights.
- **It prints** the score, wins, draws and losses, our score with each deck, and how both played: cards, abilities, waits, elixir wasted, and whether the opponent took part.
- **The network's moves are drawn from its own chances.** `--temperature` sharpens the card and the tile, `--act-temperature` acting or waiting, and `--greedy` always takes the likeliest step.
- **More games are added, never mixed.** Results are kept apart for each opponent, weights and playing rule. Only what happened in a game is kept, not its observations, so training cannot read it.

`cr_generalist/player.py` is the network behind the same `Teacher` interface as the bots.

The bots we learned from, play against and measure with are other people's work; [docs/runs](docs/runs/README.md) names them with their licences. The held-out one is Buttercup by B).

For simulator research only. Not affiliated with or endorsed by Supercell.
