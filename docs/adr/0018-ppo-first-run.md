# 0018. PPO: imitation is a launch, then it learns from its own games

- Status: Accepted
- Date: 2026-12-31

Completes [0004](0004-ppo-after-imitation.md), which left the reward, the closeness to imitation and the opponents open.

## Context

The first version ([0016](0016-first-version.md)) only copies its teachers and stays below most of them: it wins 2 to 12% of its games against six of the seven, 40% against the weakest.

**The intent.** This is not fine-tuning a finished model. Imitation was a starting point. The goal is the best model possible, where more compute means a better model, and it should learn all the fundamentals itself, even those its teachers lacked. So nothing ties it to the teachers for good, it keeps trying other things (when to wait, which card, where), and the run has no planned end.

**The means** are one GTX 1650 for now: about 21 million learned decisions a day. The design must also carry to a bigger computer.

## Decision

### Reward

- +1 for a win, -1 for a loss, 0 for a draw.
- A small tower bonus: the damage done minus the damage taken, 0.1 for the full hit points of one tower, so at most 0.3 a game. What one side gains the other loses. Winning always outweighs it. It is a signal in games against bots that beat us almost every time.
- The bonus fades with proven progress, not by the clock: times 0.7 at each promotion, and dropped once a whole game can give no more than 0.05.
- Nothing for elixir, trades or the use of cards. The Hog 2.6 run changed several such things at once and could not tell which did the harm.
- Discount 0.9995 a decision, a quarter of a second. GAE lambda 0.98, about 12 seconds, long enough for a push to land.

### Imitation is a launch, not an anchor

A penalty on KL(imitation || policy) over the whole move (act, card, tile) bridges the start, while the value is still learning to judge our games. Its strength is 0.1 and falls in a straight line to exactly 0 over 25 million decisions. Then the imitation network is unloaded. It does not come back at promotions either. After that only PPO's own limits hold a single update back, and older versions among the opponents punish forgetting.

To save time the imitation reads a quarter of our games. It reads these from their first decision, so that its own memory is exact. Later it is loaded for a short while every 5 million decisions, only to record how far the network has moved.

### Opponents, by share of games

| Share | Opponent |
|---|---|
| 60% | itself, and both seats learn |
| 10% | the best version so far, frozen; these games are also the promotion test |
| 10% | older versions, spread over the whole run |
| 20% | the seven teacher bots at their authors' settings, as sparring partners, never as examples |

A bot is drawn with weight max(w(1 - w), 0.03), where w is our recent score against it, so the games move to stronger bots by themselves. The held-out bot is refused here as it is among the teachers.

### Decks

60% of the games use the 20 popular decks, 25% those with 1 to 3 cards swapped, and 15% two random decks from all 86 cards. No teacher's knowledge fits a random deck, so elixir, defence, counters and timing have to be learned as such. Bots never get random decks. The test decks stay out.

### Learning

- One pass over each round of 512 decisions a battle, about 65 finished games, in sequences of 64 that start from the memory the player had there. An unchanged network gives each move exactly the chance the player gave it.
- Adam without weight decay. The rate starts at its upper limit of 5e-5. The KL to the policy that played can lower it, down to 1e-5: it aims at 0.01 an update. Minibatches hold 6,000 decisions. An update ends early above 0.03.
- PPO clip 0.2, gradient clip 0.5, value loss 0.25. The value sees the enemy's hand and elixir ([0012](0012-training-only-privileged-value.md)).
- Stat hiding is off, as it would make the learner differ from the player. Half of our seats see their whole game mirrored, so mirroring costs nothing and stays exact.

### Exploring

- **A small bonus for the entropy of each step**, to keep it trying what the teachers rarely did: card 0.02, tile 0.004, act 0.002.
- **A floor under it.** The reward has nothing for variety, and the network must be free to become sure where its results justify it. Only while a step's entropy is below half its level in the warm-up does its bonus rise, up to 0.08, 0.016 and 0.006. Above the floor it goes back to the ordinary one. The levels count decisions with a real choice only.
- **Nothing lowers exploration by itself.** Lowering a floor as the network gets stronger is a person's decision.
- **Waiting or acting can be explored by whole games too.** A random press at a single moment mostly just spends elixir and never shows what saving up is worth. So in a quarter of the seats in games against itself, the network can lean towards waiting or towards acting for the whole game: one number added to the logit of acting. The learner adds the same, so each move keeps its exact chance. Games against other versions and bots never lean, so scores stay clean. **The run starts with this off** (`lean = 0`). It is tried later from a saved point of the run.

An average can hide one card being given up, so the status also names the cards played least compared with the start.

### How it changes over time

1. **Warm-up**, 1.5 million decisions: only the value learns.
2. **Launch**, 25 million: the tie to imitation falls to 0.
3. **Free learning**, without an end.

These rules read only the training games:

- **Promotion.** The latest becomes the best once it has at least 400 games against the best since the last promotion, and the one-sided 99.9% lower bound of its score in the newest 600 is above 50%. It joins the older versions and the tower bonus shrinks. Nothing else changes: a promotion is a measuring mark and a safe point to go back to.
- **Plateau.** 50 million decisions without a promotion halve the rate's upper limit, twice at most. Exploration stays as it is. After a third it says so, goes on, and a person decides.
- **Going back.** A dip is allowed, since relearning a habit can cost strength for a while. Only when the 99% upper bound against the best is under 35% over 300 games, or a loss is not finite, does it return to the best with half the rate. The second time without a promotion in between it stops.

### Measuring

No separate games are played automatically. Win rates against all bots, the held-out one and TowerBench are run on demand, and only on those is a version called better in public ([0015](0015-measuring-progress.md)).

## Why these numbers

- **A low limit for the rate.** An update is mostly noise. Measured on 282,000 decisions of the starting network, half of an Adam step is signal only at about 1.6 million decisions, and a round has about 80,000. The KL to the player cannot see that: it reads small noisy steps as room to go faster. Three pilots from the same start, with a warm-up of 0.2 and a launch of 0.3 million decisions, each against the starting network over 200 games:

  | Round, minibatch, rate limit | Decisions | Games won | 95% range |
  |---|---|---|---|
  | 128 a battle, 3,000, 3e-4 | 0.83 million | 32% | 26 to 38% |
  | 512 a battle, 6,000, 3e-4 | 0.87 million | 48.5% | 43 to 54% |
  | 512 a battle, 6,000, 5e-5 | 0.87 million | 53.5% | 48 to 59% |
  | the same, going on | 3.2 million | 60% | 54 to 66% |

  The larger round came together with the floor under exploration, but no step came near its floor. Between the last two settings only the rate differs. In the first two the KL to the imitation grew with the sum of the squared steps, as a random walk does. No fault was found in rewards, seats, advantages or the games that scored it, and the start after its warm-up, which changes no move, won 52% against itself. So a pilot of less than about 1.6 million decisions cannot show whether it learns.
- **The value's gradient reaches the shared layers.** It is half as large as the policy's and half signal at 0.1 million decisions, so its noise is not what disturbs.
- **GAE lambda 0.95 is worth a try later.** On the same decisions it needs half as many for the same share of signal and points nearly the same way (cosine 0.90). With 0.8 it needs a sixth, but points elsewhere (0.54): it trusts more in what the value already believes.
- **99.9% and not 99%.** The test is looked at after every update, and each look is another chance to be lucky. In 20,000 simulated stretches of 30 million decisions, the 99% test promoted a version that is no better in 14 to 20% of them, the 99.9% test in 2 to 4%.
- **600 games are enough.** A true 55% version is promoted within 30 million decisions in 92% of the simulated stretches, and within 50 million in 99%. A window of 1,500 games would give 95% and 99.7%, but would judge a changing network by older games.
- **Ending the tie.** Every known bot that went from imitation to reinforcement learning kept a KL term to its imitation policy. That suits refining a policy. Here it would hold on to what the teachers did not know.

## Left out on purpose

- Search, in play or in training: a later pass on top of this run's network. It needs a value that has learned from our own games, and it would take computing time from the games that teach it.
- Starting from nothing: on this computer it would spend weeks relearning what imitation gives in a day.
- Practice from chosen positions in the middle of games, and opponents trained only to beat us: candidates once self-play gains flatten.
- New cards and a bigger network: later, on top of this.

## Consequences

- Strength may fall for a while when the tie ends, and the rules let it.
- A score against the best version or a bot in the run's curves is a training number: decks are partly swapped or random, moves are drawn at temperature 1, and the network changes while the games are counted.
- Nothing is tied to this graphics card. The device, the battles, the rollout and the minibatch come from the config, and a checkpoint goes on with other numbers of them.
- Which bonuses, rate and shares are best over months is not known. Every change to them during the run goes into its record with the reason ([0007](0007-record-the-whole-process.md)).
