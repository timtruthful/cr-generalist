# cr-generalist

One policy that plays any Clash Royale deck against any deck, in the [crforge](https://github.com/voonhous/crforge) simulator: imitation first, then reinforcement learning.

The design is recorded in [docs/adr](docs/adr). What exists so far is the card table, the observation encoder, the network and left-right mirroring; there is no training yet.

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

For simulator research only. Not affiliated with or endorsed by Supercell.
