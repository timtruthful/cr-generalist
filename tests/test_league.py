"""The rules a PPO run goes on by, on made-up results."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from cr_generalist.league import League, bounds
from cr_generalist.ppoconfig import Learning, Opponents, PPOConfig, Reward, Rules
from cr_generalist.ppotrainer import DAY, thin_out

BOTS = ("hard", "even")


RATES = Learning(rate=1e-4, rate_least=3e-5, rate_most=3e-4)


def league(**rules) -> League:
    made = League(PPOConfig(rules=replace(Rules(), **rules), learning=RATES), BOTS)
    made.add("v0.pt", 0)
    return made


def feed(made: League, share: float, games: int, kind="best", who=0) -> None:
    """Results that hold the share as evenly as they can."""
    for i in range(games):
        won = math.floor((i + 1) * share + 1e-6) - math.floor(i * share + 1e-6)
        made.record(kind, who, float(won), counts=True)


def test_bounds():
    low, high = bounds(0.5, 600, 2.326)
    assert low == pytest.approx(0.4527, abs=1e-3) and high == pytest.approx(1 - low)
    assert bounds(0.0, 20, 2.326)[0] == pytest.approx(0) and bounds(0.0, 20, 2.326)[1] > 0.15
    assert bounds(math.nan, 0, 2.326) == (0, 1)


def test_shares_of_the_games_and_the_choice_of_bots():
    made, rng = league(), np.random.default_rng(0)
    made.add("v1.pt", 10)
    made.add("v2.pt", 20)
    feed(made, 0.02, 200, "bots", "hard")
    feed(made, 0.5, 200, "bots", "even")
    drawn = [made.next(rng) for _ in range(4000)]
    kinds = [kind for kind, _ in drawn]
    shares = {kind: kinds.count(kind) / 4000 for kind in set(kinds)}
    assert shares == pytest.approx({"itself": 0.6, "best": 0.1, "older": 0.1, "bots": 0.2},
                                   abs=1e-3)  # fmt: skip
    assert {who for kind, who in drawn if kind == "best"} == {2}
    older = [who for kind, who in drawn if kind == "older"]
    assert set(older) == {0, 1}, "the starting weights always among them"
    assert sum(a != b for a, b in zip(older, older[1:], strict=False)) <= 20, "one at a time"
    bots = [who for kind, who in drawn if kind == "bots"]
    assert bots.count("hard") / len(bots) == pytest.approx(0.03 / 0.28, abs=0.03)


def test_promotion():
    made = league()
    feed(made, 0.60, 399)
    assert not made.ready(), "too few games"
    made.record("best", 0, 1.0, counts=True)
    assert made.ready() and not made.lost_it()
    event = made.promoted("v1.pt", 5_000_000)
    assert event.kind == "promoted" and "60.0%" in event.text and "400 games" in event.text
    assert made.best["number"] == 1 and made.mark == 5_000_000 and not made.against_best
    assert made.tower == pytest.approx(0.07) and made.rate == 1e-4
    made.record("best", 0, 1.0, counts=True)  # begun against the version before
    made.record("best", 1, 1.0, counts=False)  # begun before the promotion
    assert not made.against_best

    old = league()  # only the newest count: a good start long ago does not
    feed(old, 0.7, 400)
    feed(old, 0.5, 600)
    assert not old.ready()


def test_the_bonus_fades_to_nothing():
    made = league()
    seen = [made.tower]
    while made.tower:
        made.promoted("v.pt", 1)
        seen.append(made.tower)
    assert seen[:3] == pytest.approx([0.1, 0.07, 0.049])
    assert len(seen) == 7 and 3 * seen[-2] >= 0.05 > 3 * seen[-2] * 0.7
    with pytest.raises(ValueError, match="outweigh"):
        PPOConfig(reward=Reward(tower=0.34))


def test_going_back_and_the_alarm():
    made = league()
    feed(made, 0.2, 299)
    assert not made.lost_it()
    made.record("best", 0, 1.0, counts=True)
    assert made.lost_it() and "20.0%" in made.why_back()
    event = made.go_back(made.why_back())
    assert event.kind == "back" and not made.against_best
    assert made.rate == 5e-5 and made.cut == 0.5, "it cannot be steered straight up again"
    assert made.go_back("again").kind == "alarm"

    better = league()
    better.go_back("once")
    better.promoted("v1.pt", 1)
    assert better.go_back("after a promotion").kind == "back"

    dip = league()
    feed(dip, 0.30, 300)
    assert not dip.lost_it(), "a dip is allowed"


def test_plateaus():
    made = league(plateau=50, plateau_cuts=2)
    made.rate = 3e-4
    bonus = dict(made.bonus)
    assert made.plateau(49) is None
    assert made.plateau(50).kind == "plateau" and made.rate == 1.5e-4
    assert made.plateau(51) is None and made.plateau(100).kind == "plateau"
    assert made.rate == 0.75e-4
    assert made.plateau(150).kind == "waiting", "a person decides, and it goes on"
    assert made.rate == 0.75e-4 and made.plateau(151) is None
    made.promoted("v1.pt", 160)
    assert made.plateau(209) is None and made.plateau(210).kind == "waiting"
    assert made.bonus == bonus, "nothing but a person lowers exploration"


def test_the_rate_is_steered():
    made = league()
    for kl, rate in ((0.01, 1), (0.014, 1), (0.007, 1), (0.016, 1 / 1.2), (0.006, 1), (0.001, 1.2),
                     (math.nan, 1.2)):  # fmt: skip
        made.after_update(kl)
        assert made.rate == pytest.approx(1e-4 * rate)
    for _ in range(20):
        made.after_update(0.001)
    assert made.rate == 3e-4
    for _ in range(40):
        made.after_update(1.0)
    assert made.rate == 3e-5
    made.cut = 0.5
    for _ in range(40):
        made.after_update(0.0)
    assert made.rate == 1.5e-4


def test_exploration_has_a_floor():
    made, usual = league(), {"act": 0.002, "card": 0.02, "tile": 0.004}
    made.levels = {"act": 0.13, "card": 0.70, "tile": 2.3}
    for card in (0.70, 0.36, 0.9):  # it may become surer, or freer, as it learns
        made.explore({"act": 0.066, "card": card, "tile": 1.16})
        assert made.bonus == usual
    made.explore({"act": 0.13, "card": 0.34, "tile": math.nan})
    assert made.bonus == pytest.approx(usual | {"card": 0.024})
    for _ in range(20):
        made.explore({"act": 0.13, "card": 0.34, "tile": 2.3})
    assert made.bonus["card"] == 0.08 and "at its limit" in made.held("card")
    made.explore({"act": 0.13, "card": 0.36, "tile": 2.3})
    assert made.bonus["card"] == pytest.approx(0.08 / 1.2)
    assert made.held("card") == " on its floor" and made.held("act") == ""
    for _ in range(20):
        made.explore({"act": 0.13, "card": 0.36, "tile": 2.3})
    assert made.bonus == usual, "above the floor it is the ordinary one again, never less"

    # Whatever pulls the entropy down: a made-up network that sharpens under the ordinary bonus.
    made, card, seen = league(), 0.70, []
    made.levels = {"act": 0.13, "card": 0.70, "tile": 2.3}
    for _ in range(300):
        card += made.bonus["card"] - 0.03
        made.explore({"act": 0.13, "card": card, "tile": 2.3})
        seen.append(card)
    assert min(seen) > 0.25 and 0.25 < seen[-1] < 0.5

    chosen = League(PPOConfig(explore=replace(made.config.explore, card_floor=0.6)), BOTS)
    chosen.explore({"act": 0.1, "card": 0.7, "tile": 2.0})
    assert chosen.floor("card") == 0.6 and chosen.floor("act") == 0.05


def test_state_goes_through_json():
    made, rng = league(), np.random.default_rng(1)
    feed(made, 0.6, 450)
    feed(made, 0.3, 50, "bots", "even")
    made.settle("v0b.pt", 7)
    made.after_update(0.2)
    made.explore({"act": 0.1, "card": 0.7, "tile": 2.0})
    made.bonus["card"] = 0.05
    made.promoted("v1.pt", 900)
    feed(made, 0.4, 30, "older", 0)
    for _ in range(10):
        made.next(rng)
    state = json.loads(json.dumps(made.state()))
    again = League(made.config, ("even", "new"))  # a bot dropped, another added
    again.load(state)
    for name in ("versions", "tower", "rate", "cut", "bonus", "levels", "mark",
                 "against_best", "against_older",
                 "games_against", "started"):  # fmt: skip
        assert getattr(again, name) == getattr(made, name), name
    assert len(again.against_bots["even"]) == 50 and not again.against_bots["new"]


def chance(true: float, stretches: int, games: int, rng, **rules) -> tuple[float, float]:
    """How many stretches of so many games against the best promoted a version of this true score,
    or went back, looked at after every game."""
    made = league(**rules)
    promoted = returned = 0
    for _ in range(stretches):
        made.against_best.clear()
        up = down = False
        for score in (rng.random(games) < true).astype(float).tolist():
            made.against_best.append(score)
            if len(made.against_best) >= 300:
                up, down = up or made.ready(), down or made.lost_it()
        promoted, returned = promoted + up, returned + down
    return promoted / stretches, returned / stretches


def test_a_version_no_better_is_rarely_promoted():
    """30 million decisions are about 2,000 games against the best. At the 99% of the first design
    one stretch in six promoted a version that is no better. (The figures in ADR 0018 are from
    20,000 stretches; this keeps the rules here to them.)"""
    rng = np.random.default_rng(0)
    promoted, returned = chance(0.5, 300, 2000, rng)
    assert promoted <= 0.05 and returned <= 0.03
    loose, _ = chance(0.5, 100, 2000, rng, promote_z=2.326)
    assert loose > 0.06
    better, returned = chance(0.57, 40, 2000, rng)
    assert better > 0.9 and returned == 0
    assert chance(0.25, 40, 1000, rng)[1] > 0.9
    assert chance(0.40, 40, 1000, rng)[1] < 0.1


def test_config_refuses_what_it_does_not_know():
    with pytest.raises(ValueError, match="rat"):
        PPOConfig.of({"learning": {"rat": 1}})
    with pytest.raises(ValueError, match="lerning"):
        PPOConfig.of({"lerning": {}})
    with pytest.raises(ValueError, match="add up"):
        Opponents(itself=0.7)
    with pytest.raises(ValueError, match="random decks"):
        PPOConfig.of({"play": {"random": 0.9}})
    assert PPOConfig.of({"limits": {"hot_c": False}}).limits.hot_c is None


def test_the_config_file_is_the_design():
    from pathlib import Path

    read = PPOConfig.read(Path(__file__).parents[1] / "configs" / "ppo.toml")
    assert read.flat() == pytest.approx(PPOConfig().flat(), rel=1e-3)


def test_old_checkpoints_are_thinned_out():
    now, hours = 400 * DAY, 0
    files: dict[str, float] = {}
    while hours < 200 * 24:  # one an hour for 200 days
        moment = now - 200 * DAY + hours * 3600
        files[str(hours)] = moment
        for name in thin_out(files, moment):
            del files[name]
        hours += 1
    ages = sorted((now - t) / DAY for t in files.values())
    assert ages[:4] == pytest.approx([1 / 24, 2 / 24, 3 / 24, 4 / 24])
    assert 15 <= len(files) <= 27
    assert sum(1 < age < 7 for age in ages) >= 5 and sum(7 < age < 56 for age in ages) >= 6
    assert ages[-1] > 150
