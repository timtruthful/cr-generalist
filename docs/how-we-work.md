# How we work

The steps from recorded games to a run under way, which script does each, and how a run is handled and recorded. The scripts in `scripts/` do the work and are described in the [README](../README.md). The ones in [ops](../ops) start them, in a sandbox and on one computer with one graphics card.

## The steps

| | Step | Script | Record |
|---|---|---|---|
| 1 | **Check a bot** before it becomes a teacher: does it run on our release, in both seats, without illegal moves? | `ops/teacher-check/harness.py` | [teacher check](runs/2026-12-22-teacher-check.md) |
| 2 | **Write an adapter** and compare it with the bot's own code on the same positions. Measure a stronger bot in matches against our teachers | `ops/recording/checks/h2h.py`, `results.py`, `level.py` | [second recording](runs/2026-12-28-second-recording.md) |
| 3 | **Record games:** look at the plan, play a trial of a few hundred, judge it, then play the rest | `scripts/generate_games.py` by `ops/recording/run.sh`; judged by `ops/recording/checks/judge.py` | [first](runs/2026-12-23-first-recording.md) and [second](runs/2026-12-28-second-recording.md) recording |
| 4 | **Rate the teachers** by our own games; each training run does it by itself when it starts | `scripts/report_ratings.py` shows it | [ratings](runs/2026-12-23-ratings.md) |
| 5 | **Choose the setting** in short runs that differ in one thing | `ops/learning-rate/run.sh`, `compare.py` | [learning rate](runs/2026-12-29-learning-rate.md) |
| 6 | **Imitate** | `scripts/train.py` by `ops/imitation/run.sh` | [imitation](runs/2026-12-29-imitation.md) |
| 7 | **Measure it** against single bots, the held-out one among them, and on TowerBench | `scripts/win_rate.py` by `ops/win-rates/play.sh`; `ops/towerbench` | [win rates](runs/2026-12-31-win-rates.md), [TowerBench](runs/2026-12-31-towerbench.md) |
| 8 | **Pilot the next stage** in short runs, each judged by separate matches against its start | `ops/ppo/run.sh` with the configs of `ops/pilots` (named in `PPO_CONFIG`); `ops/pilots/duel.py` | [pilots](runs/2026-12-31-ppo-pilots.md) |
| 9 | **Start the long run** and watch it | `scripts/ppo.py` by `ops/ppo/run.sh` | [PPO](runs/2026-12-31-ppo.md) |

Decisions come before the step they are for, as an [ADR](adr) in a pull request. Open questions are issues.

## Handling a run

Every run has a manager, a `run.sh` in its folder of `ops`. They need the file with the paths of the computer, see [ops](../ops/README.md):

```sh
export CRG_PATHS=~/crg-paths.sh
ops/ppo/run.sh update main     # once, and between runs: the run's own copy of the code, at a commit
ops/ppo/run.sh start           # starts it, or goes on from the last checkpoint; survives the terminal
ops/ppo/run.sh status          # where it stands; only reads
ops/ppo/run.sh pause           # leaves processor and graphics card free within seconds, keeps its memory
ops/ppo/run.sh resume
ops/ppo/run.sh stop            # saves and ends within about a minute; start goes on from there
```

The managers of the recordings, the imitation and the learning rate test have the same commands, except that the last two have no `update`.

- **A run has its own copy of the code and the config.** Working on the repository cannot disturb it, and its record names the commit.
- **To change a setting,** edit `configs/ppo.toml`, `stop`, then `start --change "why"`. Without a reason a changed config is refused. The change and the reason go into the run's `record.md`.
- **To change the code,** `stop`, `update <commit>`, `start`.
- **To go back,** `stop`, copy a kept checkpoint over `state.pt` in the run's folder, `start`.
- **A crash** is tried again by the manager. `alarm.txt` and `decision-needed.txt` in the run's folder ask for a person and are shown by `status`.
- **Bots run without network** in a sandbox that sees only what it needs, read-only but for the output folder.
- **Everything shares one graphics card.** While a run is going on, other work stays on the processor, with few threads and low priority, or the run is paused.

## Keeping the record

[0007](adr/0007-record-the-whole-process.md) says what a record must hold. In practice:

1. The run writes `record.md` itself: commit, release, data, hardware, config, starting weights, and a dated line for each event and change. It also writes `curves.csv`, and PPO `cards.csv`.
2. The record in [docs/runs](runs/README.md) has what a reader needs first at the top (what, when, result, what was seen), and the run's own record below. The CSV files go into a folder of the same name.
3. For a run that is still going on, it says up to which step it goes. To bring it up to date, copy the files again, add what happened as dated entries, and change that step. What was written before stays; a wrong reading is corrected in the open.
4. An evaluation gets a record with opponents, decks, seeds, number of games and interval. Configs and scripts behind a number go into `ops`.
5. Games, weights, logs, game tables and other people's bots stay out of the repository.

So far every record was written after the event, and each says so. The PPO run's was begun two days after the run.

## Lessons that became habits

- **A few hundred games are noisy.** With 200 games a score is known to about ±7 points. Give the number of games with every score.
- **Play every deal twice** with the seats changed over, and work the interval out over the pairs.
- **Training scores are not results.** The network draws its moves, changes as it plays and meets changed decks. Only separate matches compare versions.
- **Change one thing at a time**, or nobody can tell what helped.
- **Check the setup before the run.** One test began in the wrong Python environment; the managers now refuse to start in it.
