"""Playing and learning in crforge itself, whole games long. Skipped where it or its tables are
missing."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from arena import TINY

from cr_generalist.decks import card_facts
from cr_generalist.layout import Layout
from cr_generalist.league import League
from cr_generalist.model import Model
from cr_generalist.ppo import make_batch
from cr_generalist.ppoconfig import Explore, Opponents, Play, PPOConfig
from cr_generalist.selfplay import Decks, SelfPlay
from cr_generalist.tables import Tables


def test_whole_games_are_learned_from_as_they_were_played(open_real, tables_folder, card_table):
    """Mirrored and not, on popular, swapped and random decks, across sequences, rollouts and game
    starts: the learner gives each move the chance the player gave it, the rewards of the two seats
    cancel out, and what a game gives is its result and the damage done."""
    config = PPOConfig(
        play=Play(battles=3, rollout=192, length=64, swapped=0.3, random=0.4, step_threads=2),
        opponents=Opponents(itself=0.7, best=0.3, older=0.0, bots=0.0),
        explore=Explore(lean=0.7, lean_share=0.5),
    )
    layout = Layout(json.loads(json.dumps(open_real(1).metadata)))
    torch.manual_seed(0)
    made = replace(TINY, stat_hide_probability=0.0)
    model, other = (Model(made, layout, card_table).eval() for _ in range(2))
    for network in (model, other):  # acting now and then, as a trained network does
        with torch.no_grad():
            network.act[-1].bias.fill_(-2.5)
    league = League(config, ())
    league.add("v0", 0)
    play = SelfPlay(
        config, model, league, card_table, lambda: open_real(1),
        Decks(3, 0, config, card_facts(Tables(tables_folder, 11))), lambda number: other,
        say=lambda text: pytest.fail(text),
    )  # fmt: skip
    ends, given = [], []
    leave = play._leave

    def left(place):
        seated = play.seated[place]
        ends.append((place, seated.lead, play.battles[place].info(0)["winner"]))
        leave(place)

    play._leave = left
    furthest, starts, total = 0.0, 0, np.zeros(3)
    for number in range(7):
        roll = play.collect()
        # Every other one is enough to learn from: each starts from the memory of all before it.
        parts = [(k, row) for k in range(3) for row in range(6)] if number % 2 == 0 else []
        for i in range(0, len(parts), 6):
            batch = make_batch(roll, parts[i : i + 6], 64, roll.value, roll.value,
                               layout, "cpu")  # fmt: skip
            with torch.no_grad():
                out = model.sequence(batch.obs, batch.mask, batch.state, batch.start, batch.enemy,
                                     batch.lean)  # fmt: skip
                apart = (out.policy.log_prob(batch.action) - batch.log_prob)[batch.ours]
                error = (out.value - batch.target)[batch.ours]
            furthest = max(furthest, float(apart.abs().max()), float(error.abs().max()))
        starts += int((roll.start & roll.ours)[1:].sum())
        reward = roll.rewards(0.1)
        assert (reward[:, ::2] + reward[:, 1::2] == 0).all() and not roll.cut.any()
        for t in range(192):
            total += reward[t, ::2]
            for place in np.flatnonzero(roll.done[t, ::2]):
                given.append((place, total[place]))
                total[place] = 0
    play.close()
    assert furthest < 1e-4 and starts >= 3 and len(ends) >= 3
    for (place, lead, winner), (same, gave) in zip(ends, given, strict=True):
        result = {0: 1, 1: -1}.get(winner, 0)
        assert place == same and gave == pytest.approx(result + 0.1 * lead, abs=1e-4)
        assert result == 0 or gave * result > 0.69
