# cr-generalist

One policy that plays any Clash Royale deck against any deck, in the [crforge](https://github.com/voonhous/crforge) simulator: imitation first, then reinforcement learning.

The design is recorded in [docs/adr](docs/adr). What exists so far is the card table, the observation encoder, the network, left-right mirroring and the generator of teacher games to imitate; there is no training yet.

Work is tracked in this repository's issues and pull requests.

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
- **It keeps out of the way.** It idles when the GPU gets hot, works only a share of the time if told to (`work_share`), and stops when the disk fills up. If the output is on a virtual disk, name the disk below it in `also_watch`: a virtual disk may claim more free space than there is.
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

For simulator research only. Not affiliated with or endorsed by Supercell.
