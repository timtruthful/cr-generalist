# ops: what started, watched and checked our runs

The programs are in `scripts/`. Here is what we put around them on our own computer: managers that start and stop runs, sandboxes, the configs really used, and the checks behind numbers in [docs/runs](../docs/runs/README.md). The steps are described in [how we work](../docs/how-we-work.md).

- **In use** means the script belongs to work going on now. **History** means it is kept to show how a number came about; it is not maintained and may need an older commit.
- **Changed since they ran:** paths of our computer became variables, runs got folders by name, and the code was tidied to the repository's lint rules. After that all were checked for syntax, and the sandboxes, the `status` commands and some of the checks were run again. No recording, training or match was repeated with them.

## Before anything runs

Copy [paths.example.sh](paths.example.sh) to a place outside the repository, fill it in, and name it in `CRG_PATHS`. It explains each variable. Needed besides: Linux with [bubblewrap](https://github.com/containers/bubblewrap), for the sandboxes. Their `--gpu` mounts are those of WSL2 (`/dev/dxg`, `/usr/lib/wsl`); another system needs its own.

## What is here

| Folder | What | |
|---|---|---|
| [ppo](ppo) | `run.sh` manages the PPO run with [configs/ppo.toml](../configs/ppo.toml), `sandbox.sh` is its sandbox, `bots.toml` its seven bots | In use |
| [win-rates](win-rates) | `play.sh` plays weights against the bots of `opponents.toml` and prints one table (`table.py`), in `sandbox.sh` | In use |
| | `rules.sh` with `rules.toml` compared rules for playing; `same_as_training.py` compares the player with the training | History |
| [pilots](pilots) | `pilot1.toml`, `pilot2.toml` and `pilot3.toml`, the configs of the three PPO pilots | History |
| | `duel.py`, started by `duels.sh`: two networks against each other | History |
| | `play_round.py` saves rounds of games, `agree.py` measures signal and noise in their gradients | History |
| | `signs.py` checks winner and tower lead for both seats; `sim_rules.py` and `window.py` simulate the rule for promotions | History |
| [imitation](imitation) | `run.sh` managed the first imitation run | History |
| [learning-rate](learning-rate) | `pick.py` drew the 3,000 games, `run.sh` ran the three rates, `compare.py` gives the intervals in the record | History |
| [recording](recording) | `run.sh` managed both recordings in `sandbox.sh`, with `first.toml` and `second.toml` | History |
| | `several-processes.patch`, see below | History |
| | `checks/`: `judge.py` checks a folder of games, `split.py` and `results.py` count results, `h2h.py` plays matches of two bots, `level.py` puts them on our scale of ratings, `influence.py` weighs old and new games, `same_schedule.py` guards an update during a recording | History |
| [ratings](ratings) | `left_out.py`: do corrected ratings predict games left out better? | History |
| [teacher-check](teacher-check) | `harness.py` played each bot against the scripted one, `coverage.py` compared the cards they know | History |
| [towerbench](towerbench) | `ours.py` makes our network a TowerBench bot; `shard.py`, started by `play.sh`, plays part of the tool's schedule; `rate.py` and `redraw.py` rate the games; `cards.py` and `live.py` check the other game version; `card-table-fix.diff` is the fix the copy had | History |

`level.py` reads the published ratings from copies of TowerBench's board, which are not here. The ratings we used are in the configs. `harness.py` needs a list of bots beside it; its first lines say what form it has.

## The patch for several processes

One recording can be shared by several processes that write into the same folder. That is `recording/several-processes.patch`. Both recordings were made with it, on top of `d3c9d28` and `3aaec38`, and it applies to those commits. It was **never merged** and does not apply to today's `main`. Whether it is merged is open in [#12](https://github.com/timtruthful/cr-generalist/issues/12).

## Adapters to other people's bots

No adapter is here but our own network's. The others follow the code of the bot they open, for example how it draws from its chances, or build on TowerBench's adapters, so they are not wholly ours to publish. The configs name them in `open`:

| Adapter | Opens |
|---|---|
| `golem_teacher.py` | GolemSmash v1 and v2 |
| `planc_teacher.py` | Plan C and Kylmaro |
| `rf_teacher.py` | RoyaleFish v3634 |
| `mm_teacher.py` | Mastermind v1 |
| `ss_teacher.py` | Ss-babaaini |
| `buttercup_teacher.py` | Buttercup, the held-out bot, for win rates only |

To write one, offer a function `make(weights, temperature, **args)` that returns a `Teacher` of [teachers.py](../cr_generalist/teachers.py):

- `bind(view, registry)` is called once. The view has what every seat sees and may do; the adapter reads its own seats only.
- `begin(battle, seat, assignment)` tells it that a game starts, with its own deck. `end` tells it that one is over.
- `probabilities(...)` answers a batch of decisions with a `Choice`: the chance of acting, of each of the four cards and two abilities, and a function for the chances of the 576 tiles. `played` then tells the adapter what was drawn.
- A bot that gives no chances answers `actions(...)` with the moves themselves.

`args` in a config goes to `make` as it is. Ours take `device`, `batch`, `threads` and, for a bot trained on other data, `vocabulary`, the data version whose card names it knows.
