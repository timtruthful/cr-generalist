# 0007. Record how the model was made, not only what it is

- Status: Accepted
- Date: 2026-12-22

## Context

Code and weights show the end state of a model, not how it got there. The earlier runs show what gets lost:

- The Hog 2.6 run changed its rewards, entropy, opponent pool and learning rate at check-ins, tried a taper that failed, and rolled back.
- Some of that reached the release's TRAINING.md afterwards. Most lived only in session notes. The exact weights of one candidate were overwritten.
- In the version C runs, a conclusion was once drawn from too few games and had to be corrected.

Someone reading the repository, including us later, can't reproduce or trust a result without knowing what was changed, when, why, and on what evidence.

## Decision

Everything we do is recorded in the repository, in the open, as it happens:

1. **Design decisions** are ADRs (`docs/adr/`), merged through a PR. A changed decision gets a new ADR that supersedes the old one; the old one is never edited away.
2. **Every training run** has a run record (`docs/runs/<run>.md`) from its start, stating:
   - the code commit, the crforge release and data version, the config, and the hardware;
   - the starting weights.
3. **Every change during a run** (config, reward, opponents, data, code, a resume from an earlier checkpoint, a rollback) is a dated entry in that run record, before or as it is applied. The entry gives:
   - what changed and at which point (step, simulated hours, wall-clock time);
   - why: the observation that prompted it, with the numbers and how many games they came from;
   - what we expected it to do;
   - and later, what it actually did.
4. **Evaluations** are recorded with their setup (opponents, decks, seeds, number of games, confidence interval), so a number can be checked again.
5. **Failures and dead ends stay in the record**: abandoned runs, reverted changes, wrong conclusions and their corrections.
6. **Released weights** name the run record and the exact checkpoint they come from. A checkpoint that is released or cited in a record is kept, never overwritten.

## Consequences

- Anyone can follow how a model was made and reproduce or question each step, not only rerun the final code.
- Writing records slows each change slightly. Changes made without one don't count; they get recorded after the fact, marked as late.
- Run records hold no private data (no personal accounts, paths or names beyond the repo's own); large artifacts (weights, logs, labelled data) live outside git and are linked.
- Issues track open questions; the run records and ADRs are the permanent account.
