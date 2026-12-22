"""Plays saved weights against crforge's scripted bot, with TowerBench's timing.

    python scripts/play_check.py --weights runs/first/weights-0002500.pt --games 200

Every battle is played twice, once from each side: the same seed, decks and seats, with the policy
and the bot changed over, so a deck's advantage cancels out. ``--decks test`` plays the decks no
teacher game has. It prints how often the policy won, with a 95% interval, and how it played: moves
a game, elixir wasted at a full bar, moves crforge did not take. Few games show breakage, not
progress (docs/adr/0015), and the scripted bot is weak: beating it says little.

Needs CRFORGE_INSTALL, CRFORGE_TABLES and CARD_TABLE (see the README).
"""

import argparse
import itertools
import os
import tempfile
from collections import Counter

import numpy as np
import torch

from cr_generalist.cardtable import CardTable
from cr_generalist.decks import Deck
from cr_generalist.generate import DECISION_TICKS, MAX_DECISIONS
from cr_generalist.gpu import add_limits, pace_of
from cr_generalist.layout import Layout
from cr_generalist.model import Model
from cr_generalist.scripted import decks_to_play, open_by_the_rules, scripted_bot

TICK_MS = 50


def interval(wins: float, games: int) -> tuple[float, float]:
    """Wilson's 95% interval of a share."""
    z, p = 1.96, wins / games
    whole = 1 + z * z / games
    middle = p + z * z / (2 * games)
    spread = z * np.sqrt(p * (1 - p) / games + (z / 2 / games) ** 2)
    return (middle - spread) / whole, (middle + spread) / whole


@torch.inference_mode()
def play(
    model: Model,
    battles,
    decks: list[Deck],
    games: int,
    *,
    seed: int,
    greedy: bool,
    most_decisions: int = MAX_DECISIONS,
    pace=None,
    say=print,
) -> Counter:
    """Counts over the games, from the policy's seat."""
    device = model.map.ground.device
    la, s, count = model.layout, battles.schema, battles.count
    bot, sums = scripted_bot(battles), Counter()
    rng = np.random.default_rng(seed)
    pairs = [[decks[i] for i in rng.choice(len(decks), 2)] for _ in range((games + count) // 2 + 1)]
    generator = torch.Generator(device).manual_seed(seed)
    battles.set_autoreset(True)  # crforge steps all battles or none
    full = la.scales["elixir_scale"] * la.max_elixir
    for first in range(0, games, count):
        number = first + np.arange(count)  # of each battle's game
        ours, playing = number % 2, number < games
        sides = list(zip(*(pairs[n // 2] for n in number), strict=True))
        battles.reset(
            [seed * 100_003 + int(n) // 2 for n in number],
            *([deck.cards for deck in side] for side in sides),
            *([deck.slots for deck in side] for side in sides),
        )
        rngs = [np.random.default_rng([seed, int(n)]) for n in number]
        rows, state = np.arange(count), model.initial_state(count)
        for decision in itertools.count(1):
            if not playing.any():
                break
            if pace is not None and not pace.wait():
                raise SystemExit(f"stopped: {pace.reason}")
            obs = battles.observations[rows, ours].copy()
            out = model.step(
                torch.from_numpy(obs).to(device),
                torch.from_numpy(battles.masks[rows, ours].copy()).to(device),
                state,
            )
            state = out.state
            chosen = out.policy.choose(greedy=greedy, generator=generator)[0].cpu().numpy()
            actions = np.zeros((count, 2), np.int32)
            for i in np.flatnonzero(playing):
                actions[i, ours[i]] = chosen[i]
                other = 1 - ours[i]
                theirs = bot(battles.observations[i, other], battles.masks[i, other], rngs[i])
                actions[i, other] = theirs
                sums["bot_moves"] += int(theirs > 0)
                sums["cards"] += int(0 < chosen[i] < la.first_ability)
                sums["abilities"] += int(chosen[i] >= la.first_ability)
                sums["decisions"] += 1
                sums["late_refusals"] += int(obs[i, la.one("last_run_refusal")] != 0)
                if obs[i, la.one("elixir")] >= full:
                    sums["full_decisions"] += 1
                    bar = max(int(obs[i, la.one("full_bar_ms")]), 1)
                    sums["wasted"] += la.max_elixir * DECISION_TICKS * TICK_MS / bar
            battles.step(actions)
            for i in np.flatnonzero(playing):
                info = battles.infos[i]
                sums["illegal"] += int(info[s.info[f"illegal_{ours[i]}"]])
                if not battles.dones[i] and decision < most_decisions:
                    continue
                playing[i] = False
                winner = int(info[s.info["winner"]]) if battles.dones[i] else None
                won, lost = winner == ours[i], winner == 1 - ours[i]
                sums["won" if won else "lost" if lost else
                     "drawn" if winner == s.winner_draw else "faults"] += 1  # fmt: skip
                sums["games"] += 1
                sums["crowns"] += int(info[s.info[f"crowns_{ours[i]}"]])
                sums["crowns_lost"] += int(info[s.info[f"crowns_{1 - ours[i]}"]])
        say(f"  {sums['games']} games, {sums['won']} won")
    return sums


def describe(sums: Counter) -> str:
    games = sums["games"]
    counted = max(games - sums["faults"], 1)
    points = sums["won"] + sums["drawn"] / 2
    low, high = interval(points, counted)
    each = {k: v / games for k, v in sums.items()}
    return "\n".join(
        [
            f"games            {games}: {sums['won']} won, {sums['drawn']} drawn, "
            f"{sums['lost']} lost, {sums['faults']} without a result",
            f"win rate         {points / counted:.1%} (95%: {low:.1%} to {high:.1%}; "
            "a draw is half a win)",
            f"crowns a game    {each['crowns']:.2f} for, {each.get('crowns_lost', 0):.2f} against",
            f"cards a game     {each.get('cards', 0):.1f}, abilities {each.get('abilities', 0):.1f}"
            f"; the bot's moves {each.get('bot_moves', 0):.1f}",
            f"elixir wasted    {each.get('wasted', 0):.1f} a game at a full bar "
            f"({sums['full_decisions'] / sums['decisions']:.1%} of the time)",
            f"illegal actions  {sums['illegal']}; refused when their time came "
            f"{sums['late_refusals']}",
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--games", type=int, default=64)
    parser.add_argument("--decks", choices=("training", "test"), default="training")
    parser.add_argument("--battles", type=int, default=16, help="played at a time")
    parser.add_argument("--greedy", action="store_true",
                        help="the likeliest choice at each step instead of a draw")  # fmt: skip
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    add_limits(parser)
    args = parser.parse_args()
    if args.games < 2 or args.games % 2:
        parser.error("an even number of games: each battle is played from both seats")
    torch.set_num_threads(args.threads)
    battles = open_by_the_rules(min(args.battles, args.games))
    layout = Layout(battles.metadata)
    model = Model.load(args.weights, layout, CardTable.load(args.card_table))
    model.to(args.device).eval()
    with tempfile.TemporaryDirectory() as folder:
        sums = play(
            model, battles, decks_to_play(args.decks), args.games, seed=args.seed,
            greedy=args.greedy, pace=pace_of(args, folder, args.device),
        )  # fmt: skip
    battles.close()
    print(describe(sums))


if __name__ == "__main__":
    main()
