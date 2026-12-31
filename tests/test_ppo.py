"""PPO on made-up battles: what is learned from is what was played, and it learns."""

import csv
import math
import os
import signal
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import synthetic
import torch
from arena import DECKS, FACTS, TINY, Battle, ToyGame

from cr_generalist import ppotrainer, selfplay
from cr_generalist.bots import BotError, Bots
from cr_generalist.decks import CardFacts
from cr_generalist.league import League
from cr_generalist.model import Model
from cr_generalist.pace import Limits, Pace
from cr_generalist.ppo import (
    Learner,
    ask_reference,
    divergence,
    entropy,
    freedom,
    make_batch,
    numbers,
    ppo_loss,
)
from cr_generalist.ppoconfig import (
    Explore,
    Keeping,
    Launch,
    Learning,
    Opponents,
    Play,
    PPOConfig,
    Reward,
    Rules,
)
from cr_generalist.ppotrainer import AlarmError, PPOTrainer
from cr_generalist.selfplay import Decks, SelfPlay, returns
from cr_generalist.teachers import TeacherEntry

ALONE = Opponents(itself=0.6, best=0.25, older=0.15, bots=0.0)
CONFIG = PPOConfig(
    play=Play(battles=6, rollout=32, length=8, swapped=0.0, random=0.0, step_threads=2),
    opponents=ALONE,
    learning=Learning(minibatch=100, warmup=0),
    explore=Explore(lean=0.8, lean_share=0.5),
    launch=Launch(decisions=10**6),
    keeping=Keeping(report_updates=2),
)

NONE = {"act": 0.0, "card": 0.0, "tile": 0.0}


@pytest.fixture(autouse=True)
def decks(monkeypatch):
    monkeypatch.setattr(selfplay, "training_decks", lambda: DECKS)
    monkeypatch.setattr(selfplay, "test_decks", lambda: [])
    monkeypatch.setattr(ppotrainer, "training_decks", lambda: DECKS)
    monkeypatch.setattr(Battle, "faults", set())


def network(seed=0) -> Model:
    torch.manual_seed(seed)
    model = Model(replace(TINY, stat_hide_probability=0.0), Battle().layout, synthetic.table())
    with torch.no_grad():  # a new network's steps are almost even: make them differ
        for head in (model.act[-1], model.option[-1], model.tile_body[-1], model.value[-1]):
            head.weight.normal_(std=0.5)
    return model.eval()


def player(config=CONFIG, model=None, battle=Battle, **more) -> SelfPlay:
    league = League(config, more.pop("bots_listed", ()))
    league.add("v0", 0)
    league.add("v1", 0)
    torch.manual_seed(5)
    play = SelfPlay(
        config, model or network(), league, synthetic.table(), battle,
        Decks(1, 0, config, FACTS), lambda number: network(10 + number),
        say=lambda text: None, **more,
    )  # fmt: skip
    play.reading = True
    return play


# -- the player and the learner ------------------------------------------------------------------


def test_the_learner_reads_what_the_player_saw():
    """Every chance and value of three rollouts, once as sequences and once game by game from the
    first decision, one at a time: both seats, mirrored or not, across sequences and game starts."""
    play = player()
    model, la = play.model, play.layout
    rolls = [play.collect() for _ in range(3)]
    seen = {"starts": 0, "decisions": 0}
    for roll in rolls:
        rows = roll.ours.shape[1]
        everything = [(k, row) for k in range(4) for row in range(rows)]
        batch = make_batch(roll, everything, 8, roll.value, roll.value, la, "cpu")
        with torch.no_grad():
            out = model.sequence(
                batch.obs, batch.mask, batch.state, batch.start, batch.enemy, batch.lean
            )
        apart = (out.policy.log_prob(batch.action) - batch.log_prob)[batch.ours].abs()
        assert float(apart.max()) < 1e-4
        assert float((out.value - batch.target)[batch.ours].abs().max()) < 1e-4
        seen["starts"] += int((roll.start & roll.ours)[1:].sum())
        seen["decisions"] += int(roll.ours.sum())
    assert seen["starts"] > 20 and seen["decisions"] > 700
    leans = np.concatenate([r.lean for r in rolls])
    assert np.unique(leans).tolist() == pytest.approx([-0.8, 0.0, 0.8])
    ours_ = np.concatenate([r.ours for r in rolls])
    both = ours_[:, ::2] & ours_[:, 1::2]
    assert not leans[~np.repeat(both, 2, 1)].any(), "only in games against itself"

    ours = np.concatenate([r.ours for r in rolls])
    start = np.concatenate([r.start for r in rolls])
    checked = 0
    for row in range(ours.shape[1]):
        state = None
        for t in range(len(ours)):
            roll, i = rolls[t // 32], t % 32
            if start[t, row]:
                state = model.initial_state(1)
            if not ours[t, row] or state is None:
                continue
            obs = np.zeros((2, la.seat_ints), np.int32)
            for into, seen_ in zip(obs, (row, row ^ 1), strict=True):
                shown = roll.observations[i].row(seen_)
                into[: len(shown)] = shown
            mask = np.unpackbits(roll.masks[i, row], count=la.actions)
            with torch.no_grad():
                out = model.step(torch.from_numpy(obs[:1]), torch.from_numpy(mask[None]), state,
                                 None, torch.from_numpy(obs[1:]),
                                 torch.from_numpy(roll.lean[i, [row]]))  # fmt: skip
            state = out.state
            action = torch.tensor([roll.action[i, row]])
            assert float(out.policy.log_prob(action)) == pytest.approx(
                roll.log_prob[i, row], abs=1e-4
            )
            assert float(out.value) == pytest.approx(roll.value[i, row], abs=1e-4)
            checked += 1
    assert checked == seen["decisions"]


def test_a_mirrored_seat_plays_the_mirrored_move():
    play = player(replace(CONFIG, play=replace(CONFIG.play, mirror=1.0)))
    given = []
    for battle in play.battles:
        step = battle.step

        def watched(actions, battle=battle, step=step):
            given.append((battle.observations[0].copy(), battle.masks[0].copy(), actions[0].copy()))
            step(actions)

        battle.step = watched
    play._pool = None
    roll = play.collect()
    moved = 0
    for t in range(32):
        for place in range(6):
            raw, masks, actions = given[t * 6 + place]
            for s in (0, 1):
                shown = roll.observations[t].row(2 * place + s)
                assert np.array_equal(shown, play.mirror.observations(raw[s][: len(shown)]))
                back = play.mirror.actions(np.array([actions[s]]), raw[s][None])[0]
                assert back == roll.action[t, 2 * place + s] or not roll.ours[t, 2 * place + s]
                assert masks[s, actions[s]]
                moved += back != actions[s]
    assert moved > 100


def test_rewards_add_up_to_zero_and_are_the_damage_done():
    play = player(replace(CONFIG, play=replace(CONFIG.play, rollout=64)))
    first = [play.towers.lead(b.observations[0, 0]) for b in play.battles]
    assert first == [0] * 6
    games, done = [[] for _ in play.battles], []
    ends = {}
    for place, battle in enumerate(play.battles):
        step = battle.step

        def watched(actions, place=place, battle=battle, step=step):
            step(actions)
            if battle.dones[0]:
                ends.setdefault(place, []).append((battle.hp.copy(), battle.winner))

        battle.step = watched
    roll = play.collect()
    for tower in (0.1, 0.07, 0.0):
        reward = roll.rewards(tower)
        assert (reward[:, ::2] + reward[:, 1::2] == 0).all()
    reward = roll.rewards(0.1)
    for t in range(64):
        for place in range(6):
            games[place].append(reward[t, 2 * place])
            if roll.done[t, 2 * place]:
                done.append((place, sum(games[place])))
                games[place] = []
    assert len(done) > 10
    for place, total in done:
        hp, winner = ends[place].pop(0)
        damage = (hp[0] - hp[1]).sum() / 3000
        result = {0: 1, 1: -1}.get(winner, 0)
        assert total == pytest.approx(result + 0.1 * damage, abs=1e-5)
        assert not result or total * result >= 0.7 - 1e-6, "the win always outweighs it"


def test_returns_against_the_plain_sums():
    """GAE as it is defined: for each decision, the sum of the discounted errors that follow in
    its game."""
    rng = np.random.default_rng(0)
    time, rows, discount, gae = 60, 5, 0.99, 0.9
    reward, value = rng.normal(size=(2, time, rows)).astype(np.float32)
    last = rng.normal(size=rows).astype(np.float32)
    end = rng.random((time, rows))
    done, cut = end < 0.05, (end >= 0.05) & (end < 0.08)
    advantage, target = returns(reward, value, done, cut, last, discount, gae)
    for row in range(rows):
        for t in range(time):
            total, factor = 0.0, 1.0
            for k in range(t, time):
                if cut[k, row]:
                    break  # no result: nothing is known of it, good or bad
                following = value[k + 1, row] if k + 1 < time else last[row]
                error = reward[k, row] + discount * following * (not done[k, row]) - value[k, row]
                total += factor * error
                factor *= discount * gae
                if done[k, row]:
                    break
            assert advantage[t, row] == pytest.approx(total, abs=1e-4)
    assert np.allclose(target, advantage + value)


def test_decks_come_in_their_shares(monkeypatch):
    from cr_generalist.decks import check, test_decks, too_close, training_decks

    real = PPOConfig()
    pool = sorted({card for deck in training_decks() for card in deck.cards})
    facts = {card: CardFacts(1 + i % 7, i % 3 == 0, i % 5 == 0, i in (4, 9, 11))
             for i, card in enumerate(pool)}  # fmt: skip
    for deck in training_decks():  # the forms these decks use must exist
        for card, slot in zip(deck.cards, deck.slots, strict=True):
            f = facts[card]
            facts[card] = replace(f, evolution=f.evolution or slot == 1, hero=f.hero or slot == 2,
                                  champion=False)  # fmt: skip
    monkeypatch.setattr(selfplay, "training_decks", training_decks)
    monkeypatch.setattr(selfplay, "test_decks", test_decks)
    decks, kinds = Decks(1, 0, real, facts), Counter()
    rng, held = np.random.default_rng(0), Counter()
    seeds = set()
    for i in range(3000):
        bot = bool(rng.random() < 0.2)
        game = decks.next(bot)
        kind = game.decks[0].base if game.decks[0].base == "random" else game.swapped
        kinds[kind] += 1
        assert game.index == i and not (bot and kind == "random")
        assert (game.decks[0].base == "random") == (game.decks[1].base == "random")
        seeds.add(game.seed)
        for deck in game.decks:
            check(deck, facts)
            assert not too_close(deck, test_decks())
            if kind == "random":
                held.update(deck.cards)
    shares = {k: n / 3000 for k, n in kinds.items()}
    assert shares == pytest.approx({False: 0.60, True: 0.25, "random": 0.15}, abs=0.03)
    assert len(seeds) == 3000 and len(held) == 86
    assert max(held.values()) < 2.5 * min(held.values()), "every card about as often"
    assert Decks(1, 7, real, facts).next(False).seed not in seeds


def test_cards_are_counted_by_finished_games():
    play = player()
    played, given = np.zeros(12), []
    finished = play._finished

    def ended(place, won):
        ours = play.seated[place].ours
        given.append(sum(played[2 * place + s] for s in (0, 1) if ours[s]))
        played[2 * place : 2 * place + 2] = 0
        finished(place, won)

    count = play._count

    def counted(raw, ours, action):
        played[:] += ours & (action > 0) & (action < play.layout.first_ability)
        count(raw, ours, action)

    play._finished, play._count = ended, counted
    play.collect()
    play.collect()
    assert play.tally["cards"] == sum(given) > 0 and play.tally["games"] == len(given) > 10
    assert sum(play.cards.values()) == sum(given) + sum(played), "the shares count every play"


def test_the_value_alone_sees_the_enemy():
    play = player()
    roll = play.collect()
    model = play.model
    batch = make_batch(roll, [(0, 0), (1, 1)], 8, roll.value, roll.value, model.layout,
                       "cpu")  # fmt: skip
    with torch.no_grad():
        one = model.sequence(batch.obs, batch.mask, batch.state, batch.start, batch.enemy)
        other = model.sequence(batch.obs, batch.mask, batch.state, batch.start, 0 * batch.enemy)
    assert torch.equal(one.policy.act_logits, other.policy.act_logits)
    assert torch.equal(one.policy.option_logits, other.policy.option_logits)
    assert not torch.equal(one.value, other.value)


# -- the loss -----------------------------------------------------------------------------------


def exact_divergence(model, reference, batch, state) -> torch.Tensor:
    """KL(reference || policy) over every action there is."""
    la = model.layout
    ours = model.sequence(batch.obs, batch.mask, batch.state, batch.start).policy
    theirs = reference.sequence(batch.obs, batch.mask, state, batch.start).policy
    count = len(ours.act_logits)
    total = torch.zeros(count)
    for action in range(la.actions):
        actions = torch.full((count,), action)
        p = theirs.log_prob(actions).flatten()
        q = ours.log_prob(actions).flatten()
        open_ = p.isfinite()
        total += torch.where(open_, p.exp() * (torch.where(open_, p, 0) - torch.where(open_, q, 0)),
                             0.0)  # fmt: skip
    return total


def test_the_tie_is_the_divergence_of_the_whole_move():
    play = player(replace(CONFIG, launch=replace(CONFIG.launch, share=1.0)))
    roll = play.collect()
    model, reference = play.model, network(3)
    part = [(k, row) for k in range(4) for row in range(4)]
    batch = make_batch(roll, part, 8, roll.value, roll.value, model.layout, "cpu")
    state = reference.initial_state(len(part))
    reads = (batch.read & batch.mask[..., 1:].bool().any(-1)).flatten()
    with torch.no_grad():
        exact = float(exact_divergence(model, reference, batch, state)[reads].mean())
        out = model.sequence(batch.obs, batch.mask, batch.state, batch.start, batch.enemy)
        generator, drawn = torch.Generator().manual_seed(0), []
        for _ in range(150):
            told, _ = ask_reference(reference, batch, state, generator)
            _, sums, _ = ppo_loss(out, batch, CONFIG.learning, told, decisions=1.0, bonus=NONE)
            drawn.append(numbers(sums)["kl_imitation"])
        same, _ = ask_reference(model, batch, batch.state, generator)
        _, sums, _ = ppo_loss(out, batch, CONFIG.learning, same, decisions=1.0, bonus=NONE)
    error = np.std(drawn) / math.sqrt(len(drawn))
    assert np.mean(drawn) == pytest.approx(exact, abs=4 * error + 1e-4) and exact > 0.05
    assert numbers(sums)["kl_imitation"] == pytest.approx(0, abs=1e-5)


def test_a_bonus_raises_the_entropy():
    """The levels are those of a new pass over the same decisions, only decisions with a choice
    count, the lean of a game does not, and a higher bonus makes the network try more."""
    play = player()
    roll, model = play.collect(), play.model
    part = [(k, row) for k in range(4) for row in range(12)]
    batch = make_batch(roll, part, 8, roll.value, roll.value, model.layout, "cpu")
    with torch.no_grad():
        out = model.sequence(batch.obs, batch.mask, batch.state, batch.start, None, batch.lean)
        plain = model.sequence(batch.obs, batch.mask, batch.state, batch.start)
        taken, free = plain.policy.taken(batch.action), {}
        ours = batch.ours.flatten()
        (free, (can, choices, plays)) = freedom(out.policy.taken(batch.action), ours)
    amounts = [0.0] * 6
    for i in np.flatnonzero(ours.numpy()):
        act = taken.act[i].exp()
        if act[1] == 0:
            continue
        amounts[0] += float(-(act * act.log()).sum())
        amounts[3] += 1
        cards = taken.option[i].exp()
        cards = cards[cards > 0]
        if len(cards) > 1:
            amounts[1] += float(act[1] * -(cards * cards.log()).sum())
            amounts[4] += float(act[1])
    for tiles, i in zip(taken.tiles.exp(), taken.where.tolist(), strict=True):
        tiles = tiles[tiles > 0]
        if ours[i] and len(tiles) > 1:
            amounts[2] += float(-(tiles * tiles.log()).sum())
            amounts[5] += 1
    said = [*free.values(), can, choices, plays]
    assert [float(x) for x in said] == pytest.approx(amounts, rel=1e-4)

    level = {}
    for bonus in (0.0, 1.0):
        model = network()
        learner = Learner(model, replace(CONFIG.learning, kl_stop=1e9))
        for _ in range(6):
            update = learner.update(roll, tower=0.1, discount=0.99, gae=0.95, rate=1e-3, length=8,
                                    bonus=dict.fromkeys(NONE, bonus))  # fmt: skip
        level[bonus] = numbers(update.sums)
    for step in NONE:
        assert level[1.0][f"entropy_{step}"] > level[0.0][f"entropy_{step}"], step


def test_divergence_and_entropy():
    p = torch.tensor([[0.5, 0.5, 0.0], [0.9, 0.1, 0.0]]).log()
    q = torch.tensor([[0.25, 0.75, 0.0], [0.9, 0.1, 0.0]]).log()
    assert divergence(p, q).tolist() == pytest.approx([0.5 * math.log(4 / 3), 0], abs=1e-6)
    assert entropy(p)[0].item() == pytest.approx(math.log(2))


def test_the_reference_keeps_its_own_memory():
    """Read rollout by rollout, it says what it says of whole games."""
    play = player(replace(CONFIG, launch=replace(CONFIG.launch, share=1.0)))
    reference = network(3)
    learner = Learner(play.model, CONFIG.learning)
    carried, whole = reference.initial_state(12), reference.initial_state(12)
    for _ in range(2):
        roll = play.collect()
        told = learner.read(reference, roll, 8, carried, lambda: None)
        for t in range(32):
            obs = np.zeros((12, play.layout.seat_ints), np.int32)
            for row in range(12):
                shown = roll.observations[t].row(row)
                obs[row, : len(shown)] = shown
            obs = torch.from_numpy(obs)
            mask = torch.from_numpy(np.unpackbits(roll.masks[t], axis=-1,
                                                  count=play.layout.actions))  # fmt: skip
            with torch.no_grad():
                out = reference.step(obs, mask, whole, torch.from_numpy(roll.start[t]))
            whole = out.state
            act = out.policy.step_log_probabilities()[0].exp()
            for row in np.flatnonzero(roll.read[t]):
                said = told[t // 8, row].act[t % 8].exp()
                assert torch.allclose(said, act[row], atol=1e-5)


def test_an_update():
    play = player()
    learner = Learner(play.model, replace(CONFIG.learning, rate=1e-3, kl_stop=9))
    roll = play.collect()
    dealt = learner.minibatches(roll, 8)
    flat = [s for part in dealt for s in part]
    assert len(set(flat)) == len(flat) and len(dealt) == round(roll.ours.sum() / 100)
    held = sum(roll.ours[k * 8 : k * 8 + 8, row].sum() for k, row in flat)
    assert held == roll.ours.sum(), "every decision of ours once"
    settings = {"tower": 0.1, "discount": 0.99, "gae": 0.95, "length": 8, "tie": 0.1, "bonus": NONE,
                "reference": network(3),
                "reference_state": play.model.initial_state(12)}  # fmt: skip
    before = [p.detach().clone() for p in play.model.parameters()]
    update = learner.update(roll, rate=1e-3, **settings)
    assert update.finite and update.steps == len(dealt) and update.ratio_error < 1e-4
    assert any(not torch.equal(a, b) for a, b in
               zip(before, play.model.parameters(), strict=True))  # fmt: skip

    update = learner.update(play.collect(), rate=1e-3, **settings, wait=lambda: False)
    assert update.steps == 1 and not update.early, "asked to stop, it ends this minibatch"

    learner.config = replace(learner.config, minibatch=10**9)
    update = learner.update(play.collect(), rate=1e-3, **settings)
    assert update.steps == 1 and update.kl > 0, "measured after the step, or it would be 0"

    small = CONFIG.learning.minibatch  # and now the second one is too far
    learner.config = replace(learner.config, minibatch=small, kl_stop=1e-9)
    update = learner.update(play.collect(), rate=1e-3, **settings)
    assert update.early and update.steps < len(dealt)

    with torch.no_grad():
        play.model.act[-1].weight[0, 0] = math.nan
    kept = play.model.map.ground.detach().clone()
    update = learner.update(roll, rate=1e-3, **settings)
    assert not update.finite and update.steps == 0
    assert torch.equal(kept, play.model.map.ground)


def test_only_the_value_learns_in_the_warm_up():
    play = player()
    learner = Learner(play.model, CONFIG.learning)
    learner.warm_up(True)
    before = {k: v.clone() for k, v in play.model.state_dict().items()}
    roll, losses = play.collect(), []
    for _ in range(25):
        update = learner.update(roll, tower=0.1, discount=0.99, gae=0.95, rate=1e-2, length=8,
                                bonus=NONE, warm_up=True)  # fmt: skip
        losses.append(numbers(update.sums)["value_loss"])
    assert losses[-1] < 0.6 * losses[0], losses
    changed = {k.split(".")[0] for k, v in play.model.state_dict().items()
               if not torch.equal(v, before[k])}  # fmt: skip
    assert changed == {"value", "enemy_hand"}


def test_games_cut_short_teach_nothing_of_their_end():
    play = player()
    seeds = [play.decks.next(False).seed for _ in range(3)]
    Battle.faults = {seeds[1]}
    play.decks = Decks(1, 0, CONFIG, FACTS)
    roll = play.collect()
    assert roll.cut.sum() == 2 and sum(play.discarded.values()) == 1
    t, row = (int(x[0]) for x in roll.cut.nonzero())
    advantage, _ = returns(roll.rewards(0.1), roll.value, roll.done, roll.cut, roll.last_value,
                           0.99, 0.9)  # fmt: skip
    assert advantage[t, row] == 0 and roll.start[t + 1, row]


# -- bots ----------------------------------------------------------------------------------------

ADAPTER = """
import numpy as np
from cr_generalist.teachers import Choice, Teacher

class Made(Teacher):
    gives_probabilities = True
    max_batch = 2
    def __init__(self, kind): self.kind, self.asked = kind, {}
    def begin(self, battle, seat, assignment):
        assert len(assignment.deck) == 8; self.asked[battle, seat] = 0
    def end(self, battle, seat): del self.asked[battle, seat]
    def probabilities(self, battles, seats):
        masks = self.view.masks[battles, seats] != 0
        assert self.view.observations[battles, seats].any(-1).all()
        assert self.view.observations.any(-1).sum() == len(self.asked)
        for row in zip(battles.tolist(), seats.tolist()):
            self.asked[row] += 1
            if self.kind == "breaks" and self.asked[row] > 4: raise RuntimeError("made up")
        tiles = (masks.shape[1] - 3) // 4
        plays = masks[:, 1 : 1 + 4 * tiles].reshape(-1, 4, tiles)
        open_ = np.concatenate([plays.any(-1), masks[:, -2:]], 1).astype(float)
        self.plays = plays
        option = open_ / np.maximum(open_.sum(-1, keepdims=True), 1)
        return Choice(0.5 * open_.any(-1), option, lambda i, c: plays[i, c] / plays[i, c].sum())

def make(weights, temperature, kind="fine"): return Made(kind)
"""


@pytest.fixture
def entries(tmp_path):
    (tmp_path / "made_adapter.py").write_text(ADAPTER, encoding="utf-8")
    (tmp_path / "weights").write_bytes(b"made up")

    def entry(name, **args):
        return TeacherEntry(name, "made_adapter:make", tmp_path / "weights", 0.5, True, "MIT",
                            tmp_path, args=args)  # fmt: skip

    return entry


def test_bots_play_and_a_broken_one_costs_only_its_games(entries):
    listed = [entries("fine"), entries("broken", kind="breaks")]
    config = replace(CONFIG, opponents=Opponents(itself=0.2, best=0.1, older=0.1, bots=0.6),
                     play=replace(CONFIG.play, random=0.4))  # fmt: skip
    bots = Bots(listed, Battle(), config.play.battles, processes=2)
    try:
        bots.describe()
        play = player(config, bots=bots, bots_listed=("fine", "broken"))
        for _ in range(4):
            roll = play.collect()
        scores = play.league.against_bots
        assert len(scores["fine"]) > 3 and play.discarded
        assert all("made up" in why for why in play.discarded)
        assert not any("fine" in why for why in play.discarded)
        across = roll.ours[:, ::2] ^ roll.ours[:, 1::2]
        assert across.any() and (roll.ours[:, ::2] | roll.ours[:, 1::2]).all()
        playing = {(p, s.ours.index(False)) for p, s in enumerate(play.seated)
                   if s is not None and s.kind == "bots"}  # fmt: skip
        assert set(bots.home) == playing
        play.restart()
        assert not bots.home
        assert play.collect() is not None
        os.kill(bots.processes[0].pid, signal.SIGKILL)
        os.kill(bots.processes[1].pid, signal.SIGKILL)
        with pytest.raises(BotError):
            play.collect()
    finally:
        bots.close()


def test_the_held_out_bot_is_refused(entries, monkeypatch):
    with pytest.raises(ValueError, match="held out"):
        Bots([entries("Buttercup-e8")], Battle(), 2)
    import hashlib

    from cr_generalist import teachers

    monkeypatch.setattr(teachers, "HELD_OUT_WEIGHTS", hashlib.sha256(b"made up").hexdigest())
    with pytest.raises(ValueError, match="held-out"):
        Bots([entries("another-name")], Battle(), 2)


# -- the run ---------------------------------------------------------------------------------------


def trainer(folder, config=CONFIG, battle=Battle, start=True, **more) -> PPOTrainer:
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder.parent / "start.pt"
    if not weights.exists():
        network().save(weights)
    pace = Pace(folder, Limits(hot_c=None, free_gb=0), look_every=0, sleep=lambda s: None)
    return PPOTrainer(folder, config, synthetic.table(), FACTS, battle, pace=pace,
                      start_from=weights if start else None, say=lambda text: None,
                      **more)  # fmt: skip


def rows(folder, name="curves.csv") -> list[dict]:
    with (folder / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_a_run_stops_and_goes_on(tmp_path):
    folder = tmp_path / "run"
    config = replace(CONFIG, learning=replace(CONFIG.learning, warmup=800))
    run = trainer(folder, config)
    assert run.warming_up
    run.run(decisions=2000)
    record = (folder / "record.md").read_text(encoding="utf-8")
    assert "the warm-up is over" in record and "start.pt" in record and str(tmp_path) not in record
    assert run.league.versions[0]["decisions"] >= 800
    assert (folder / run.league.best["file"]).exists() and run.cards_then
    assert (
        "The entropy of each step, and its floor: act" in record
        and min(run.league.levels.values()) > 0
    )
    status = (folder / "status.txt").read_text(encoding="utf-8")
    assert "stopped (2,000 decisions done)" in status and "imitation: tied with strength" in status
    curves = rows(folder)
    assert [int(r["step"]) for r in curves] == list(range(2, run.updates + 1, 2))
    assert curves[0]["warming_up"] == "1" and curves[-1]["warming_up"] == "0"
    assert float(curves[-1]["ratio_error"]) < 1e-4
    shares = rows(folder, "cards.csv")[-1]
    assert 0.3 < sum(float(shares[c]) for c in synthetic.CARDS) <= 1

    # Killed after more was done than saved: it goes on from what was saved.
    weights = {k: v.clone() for k, v in run.model.state_dict().items()}
    league, updates, seen = run.league.state(), run.updates, run.seen
    optimizer = run.learner.optimizer.state_dict()["state"]
    again = trainer(folder, config, start=False)
    assert all(torch.equal(v, weights[k]) for k, v in again.model.state_dict().items())
    assert again.league.state() == league and (again.updates, again.seen) == (updates, seen)
    after = again.learner.optimizer.state_dict()["state"]
    assert all(torch.equal(after[k]["exp_avg"], v["exp_avg"]) for k, v in optimizer.items())
    for _ in range(4):
        again._round()
    again.close()
    third = trainer(folder, config, start=False)
    assert third.updates == updates and int(rows(folder)[-1]["step"]) <= updates
    (folder / "stop").touch()
    assert third.run() == "stop file" and not (folder / "stop").exists()

    changed = replace(config, reward=Reward(tower=0.05))
    with pytest.raises(ValueError, match="reward.tower was 0.1, now 0.05"):
        trainer(folder, changed, start=False)
    fourth = trainer(folder, changed, start=False, change="to see")
    fourth.close()
    assert fourth.league.tower == pytest.approx(0.05)
    assert "Why: to see" in (folder / "record.md").read_text(encoding="utf-8")


def test_pausing(tmp_path):
    folder = tmp_path / "run"
    run = trainer(folder)
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 3:
            assert "idle (pause file)" in (folder / "status.txt").read_text(encoding="utf-8")
            (folder / "pause").unlink()

    run.pace._sleep = sleep
    (folder / "pause").touch()
    run.run(decisions=300)
    assert len(slept) >= 3 and run.seen >= 300 and run.paused_seconds > 0


def test_promotion_return_and_alarm_in_a_run(tmp_path):
    folder = tmp_path / "run"
    config = replace(CONFIG, rules=Rules(promote_games=20, newest_games=30, back_games=20))
    run = trainer(folder, config)
    run._round()
    run.league.against_best.extend([1.0] * 25)
    run._round()
    assert run.league.best["number"] == 1 and run.league.tower == pytest.approx(0.07)
    promoted = {k: v.clone() for k, v in run.model.state_dict().items()}
    start = network().state_dict()
    assert all(torch.equal(v, start[k]) for k, v in run.reference.state_dict().items()), (
        "a promotion moves nothing the network is held to"
    )
    run._round()
    assert not all(torch.equal(v, promoted[k]) for k, v in run.model.state_dict().items())
    run.league.against_best.extend([0.0] * 30)
    before = run.league.rate
    run._round()
    assert all(torch.equal(v, promoted[k]) for k, v in run.model.state_dict().items())
    assert run.league.rate <= 0.6 * before + 1e-9 and run.league.best["number"] == 1
    assert all(s is None for s in run.play.seated)
    run._round()
    run.league.against_best.extend([0.0] * 30)
    with pytest.raises(AlarmError):
        run.run()
    record = (folder / "record.md").read_text(encoding="utf-8")
    for word in ("**promoted** version 1", "**went back** to version 1", "**stopped**"):
        assert record.count(word) == 1, word
    assert len(list((folder / "versions").glob("version-001-*.pt"))) == 1
    with pytest.raises(AlarmError, match="second time"):
        trainer(folder, config, start=False)
    again = trainer(folder, config, start=False, change="looked at it")
    again.close()
    assert again.league.returns == 0 and not (folder / "alarm.txt").exists()


def test_after_three_plateaus_it_says_so_and_goes_on(tmp_path):
    folder = tmp_path / "run"
    run = trainer(folder, replace(CONFIG, rules=Rules(plateau=1)))
    for _ in range(4):
        run._round()
    run.close()
    assert (folder / "decision-needed.txt").exists() and not (folder / "pause").exists()
    assert run.league.cut == 0.25


def test_the_tie_to_imitation_ends(tmp_path):
    """From its full strength at the end of the warm-up to exactly 0; then the imitation is gone,
    learning goes on without it, and it only comes back to be measured against."""
    folder = tmp_path / "run"
    config = replace(
        CONFIG, learning=replace(CONFIG.learning, warmup=500),
        launch=Launch(decisions=1000, share=1.0, measure_every=800, measure_updates=2),
        keeping=Keeping(report_updates=1),
    )  # fmt: skip
    run = trainer(folder, config)
    ties, there = [], []
    update = run.learner.update

    def watched(*args, **more):
        ties.append((run.seen, more["tie"]))
        there.append(more["reference"] is not None)
        return update(*args, **more)

    run.learner.update = watched
    before = None
    while run.seen < 4500:
        run._round()
        if ties[-1][1] == 0 and ties[-1][0] > 500 and before is None:
            before = {k: v.clone() for k, v in run.model.state_dict().items()}
    run.close()
    began = run.league.versions[0]["decisions"]
    for seen, tie in ties:
        expected = 0.1 * max(0, 1 - (seen - began) / 1000) if seen >= began else 0
        assert tie == pytest.approx(expected, abs=1e-12)
    launch = [i for i, (seen, tie) in enumerate(ties) if tie > 0]
    after = range(launch[-1] + 1, len(ties))
    assert ties[launch[0]][1] == 0.1 and len(launch) > 2 and len(after) > 7
    assert all(there[i] for i in launch) and all(ties[i][1] == 0.0 for i in after)
    measured = [i for i in after if there[i]]
    assert not there[launch[-1] + 1] and 2 <= len(measured) < len(after) / 2
    assert not all(torch.equal(v, before[k]) for k, v in run.model.state_dict().items())
    rows_ = rows(folder)
    said = [math.isfinite(float(r["kl_imitation"])) for r in rows_]
    assert said[launch[0]] and sum(said) <= len(launch) + len(measured)
    first = float(rows_[launch[0]]["kl_imitation"])
    assert first < float(rows_[launch[-1]]["kl_imitation"]), "at first it is the imitation still"
    assert run.apart[1] > ties[launch[-1]][0]
    record = (folder / "record.md").read_text(encoding="utf-8")
    assert record.count("the imitation is unloaded") == 1


def test_a_run_moves_to_a_bigger_computer(tmp_path):
    """Its checkpoint goes on with other numbers of battles, rollouts, sequences and minibatches."""
    folder = tmp_path / "run"
    run = trainer(folder)
    run.run(decisions=600)
    bigger = replace(CONFIG, play=replace(CONFIG.play, battles=11, rollout=48, length=16),
                     learning=replace(CONFIG.learning, minibatch=333, lanes=5))  # fmt: skip
    again = trainer(folder, bigger, start=False, change="a bigger computer")
    steps = next(iter(again.learner.optimizer.state_dict()["state"].values()))["step"]
    assert steps > 0 and again.seen == run.seen
    for _ in range(3):
        again._round()
    again.close()
    assert again.kinds[-1]["ratio_error"] < 1e-4 and again.seen > run.seen + 1000


def test_it_learns_a_game_that_can_be_learned(tmp_path):
    """The positive control. The first version plays at random; the right card on the right half
    of the board wins. Its score against the first version must rise far above a half, by itself
    and through the whole of the run's machinery."""
    config = PPOConfig(
        play=Play(battles=24, rollout=24, length=12, swapped=0.0, random=0.0, step_threads=1),
        opponents=Opponents(itself=0.6, best=0.4, older=0.0, bots=0.0),
        reward=Reward(discount=0.99, gae=0.9),
        learning=Learning(rate=1e-3, rate_most=3e-3, minibatch=250, lanes=24, warmup=1500,
                          warmup_rate=3e-3),
        launch=Launch(decisions=8000),
        rules=Rules(promote_games=10**6, back_z=99),
    )  # fmt: skip
    weights = tmp_path / "start.pt"
    torch.manual_seed(0)
    Model(TINY, ToyGame().layout, synthetic.table()).save(weights)
    run = trainer(tmp_path / "run", config, ToyGame)
    scores = run.league.against_best
    while run.warming_up:
        run._round()
    for _ in range(40):
        run._round()
    early, late = np.mean(list(scores)[:40]), np.mean(list(scores)[-100:])
    run.close()
    assert late > 0.85 and late > early + 0.1, (early, late)
