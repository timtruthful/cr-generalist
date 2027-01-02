# Run records

What was run, with which settings and what came out, as [0007](../adr/0007-record-the-whole-process.md) asks. In order of time. How the steps follow each other is in [how we work](../how-we-work.md); the scripts are in [ops](../../ops).

| Record | What | Result |
|---|---|---|
| [22 Dec: teacher check](2026-12-22-teacher-check.md) | do the published bots run on our release? | 13 of 15 do; Buttercup is held out |
| [23 Dec: first recording](2026-12-23-first-recording.md) | 20,000 games of five teachers | all sound; some teachers differ from their ratings |
| [23 Dec: ratings](2026-12-23-ratings.md) | do our own games rate the teachers better? | yes, on games left out |
| [28 Dec: second recording](2026-12-28-second-recording.md) | two stronger teachers, 8,000 games | both beat all earlier teachers; added |
| [29 Dec: learning rate](2026-12-29-learning-rate.md) | 1.5e-4, 3e-4 or 6e-4 for the imitation | 3e-4 |
| [29 Dec: first imitation run](2026-12-29-imitation.md) | the large network from scratch, one pass | finished; loss 0.295, a perfect copy has 0.128 |
| [31 Dec: win rates](2026-12-31-win-rates.md) | that network against eight bots | 2 to 40% against its teachers, 52% against Buttercup |
| [31 Dec: TowerBench](2026-12-31-towerbench.md) | that network on TowerBench's own setup | 934 (879 to 989) |
| [31 Dec: three PPO pilots](2026-12-31-ppo-pilots.md) | does PPO learn, and with which settings? | the first got weaker; a low rate and large rounds learn |
| [31 Dec: first PPO run](2026-12-31-ppo.md) | the long run from the imitation weights | **under way**; two better versions, then a slow slide |

All of these were written after the event, and each says so. Speed and memory of the training were measured in [#17](https://github.com/timtruthful/cr-generalist/pull/17).

"±" and "95%" are 95% intervals unless a record says otherwise. Games, weights and logs are not in the repository. Where a record names bots, their code and weights are not either.
