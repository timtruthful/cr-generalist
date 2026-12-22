import json
import os

import numpy as np
import pytest

from cr_generalist.battles import CrforgeMissingError, open_battles
from cr_generalist.cardtable import CardTable, build
from cr_generalist.layout import Layout

DECKS = (
    ["Knight", "Archer", "Tesla", "GoblinDrill", "Fireball", "Minions", "Miner", "Log"],
    [
        "Valkyrie",
        "Musketeer",
        "ArcherQueen",
        "GoblinBarrel",
        "Zap",
        "Tombstone",
        "HogRider",
        "Poison",
    ],
)
SLOTS = ([1, 1, 0, 0, 0, 0, 0, 0], [1, 2, 0, 0, 0, 0, 0, 0])


@pytest.fixture(scope="session")
def tables_folder():
    folder = os.environ.get("CRFORGE_TABLES")
    if not folder or not os.path.isdir(folder):
        pytest.skip("CRFORGE_TABLES names no crforge game-tables folder")
    return folder


@pytest.fixture(scope="session")
def card_table(tables_folder) -> CardTable:
    return build(tables_folder)


@pytest.fixture(scope="session")
def open_real(tables_folder):
    """Opens crforge battles, or skips the test."""

    def opened(count, **config):
        try:
            return open_battles(count, **config)
        except CrforgeMissingError as error:
            pytest.skip(f"no crforge to play battles with: {error}")

    return opened


@pytest.fixture(scope="session")
def recorded(open_real):
    """Real observations and masks of both seats over three minutes of random plays:
    (layout, observations (time, battles, 2, ints), masks, actions, vector metadata)."""
    battles = open_real(4)
    layout = Layout(json.loads(json.dumps(battles.metadata)))
    battles.reset([1, 2, 3, 4], DECKS[0], DECKS[1], slots0=SLOTS[0], slots1=SLOTS[1])
    rng = np.random.default_rng(0)
    kept = [[], [], []]
    for _ in range(700):
        actions = np.zeros((4, 2), np.int32)
        for b in range(4):
            for seat in (0, 1):
                open_ = np.flatnonzero(battles.masks[b, seat][1:]) + 1
                if len(open_) and rng.random() < 0.15:
                    actions[b, seat] = rng.choice(open_)
        for into, what in zip(kept, (battles.observations, battles.masks, actions), strict=True):
            into.append(what.copy())
        battles.step(actions)
    battles.close()
    return layout, *(np.stack(part) for part in kept)
