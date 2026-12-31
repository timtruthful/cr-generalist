"""Made-up battles for the tests of PPO: random ones that show everything an observation can hold,
and a small game in which one card on one half of the board wins."""

from types import SimpleNamespace

import numpy as np
import synthetic

from cr_generalist.config import preset
from cr_generalist.decks import CardFacts, Deck
from cr_generalist.layout import Layout

TINY = preset("small", card_width=16, unit_width=32, unit_heads=4, unit_layers=1, map_channels=16,
              map_blocks=1, slot_width=16, state_width=32, memory_width=32, head_width=16,
              value_width=16)  # fmt: skip
DECKS = [Deck(f"deck{i}", f"deck{i}", synthetic.CARDS[0], tuple(synthetic.CARDS), (0,) * 8)
         for i in range(3)]  # fmt: skip
FACTS = {card: CardFacts(3) for card in synthetic.CARDS}


def metadata() -> dict:
    made = synthetic.metadata()
    made["config"] = {"decision_ticks": 5, "level": 11, "tower_level": 11, "max_ticks": 0}
    made["mask_version"] = 2
    made["vocabulary"] = {**made["vocabulary"], "data_version": "made-up"}
    return made


class Battle:
    """Shows random observations. Its seed decides its length, who wins and how the towers fall;
    a seed in ``faults`` breaks in the middle."""

    faults: set = set()

    def __init__(self):
        self.metadata, self.fields = metadata(), None
        self.layout = la = Layout(self.metadata)
        self.vocabulary = la.vocabulary
        self.observations = np.zeros((1, 2, la.seat_ints), np.int32)
        self.masks = np.zeros((1, 2, la.actions), np.uint8)
        self.dones = np.zeros(1, np.uint8)

    def reset(self, seeds, *decks_and_slots):
        self.seed, self.time = int(seeds[0]), 0
        self.rng = np.random.default_rng(self.seed)
        self.length = int(self.rng.integers(5, 40))
        self.hp = np.full((2, 3), 3000)
        self.dones[0], self.winner = 0, -1
        self.show()

    def show(self):
        la = self.layout
        for seat in (0, 1):
            obs, mask = synthetic.observations(la, 2, seed=int(self.rng.integers(2**31)))
            # The first of two has nothing open.
            pick = int(self.rng.random() < 0.8)
            self.observations[0, seat], self.masks[0, seat] = obs[pick], mask[pick]
            self.observations[0, seat, la.one("seat")] = seat
        self.show_towers()

    def show_towers(self):
        la = self.layout
        for seat in (0, 1):
            seen = self.observations[0, seat]
            for i, tower in enumerate(("king", "left", "right")):
                for side, of in (("own", seat), ("enemy", 1 - seat)):
                    seen[la.one(f"{side}_{tower}_max_hp")] = 3000
                    seen[la.one(f"{side}_{tower}_hp")] = self.hp[of, i]

    def step(self, actions):
        assert not self.dones[0], "stepped after its end"
        for seat in (0, 1):
            assert self.masks[0, seat, actions[0, seat]], "a closed action"
        self.time += 1
        self.play(actions[0])
        self.show()

    def play(self, actions):
        hit = self.rng.integers(0, 400, (2, 3)) * (self.rng.random((2, 3)) < 0.2)
        self.hp = np.maximum(self.hp - hit, 0)
        if self.time >= self.length:
            self.dones[0], self.winner = 1, int(self.rng.integers(0, 3))

    def info(self, index):
        broken = self.seed in self.faults and self.time >= 3
        return {"winner": self.winner, "truncated": 0, "illegal_0": 0, "illegal_1": 0,
                "fault": int(broken)}  # fmt: skip

    def fault(self, index):
        return SimpleNamespace(kind="bug", message="made up")


class ToyGame(Battle):
    """Twelve decisions. Of the four cards in hand only ``Blast`` hurts the enemy's towers, and
    only in the board's upper half. The hand is dealt anew each time; whoever did more wins."""

    def show(self):
        la = self.layout
        self.observations[:], self.masks[:] = 0, 1
        self.masks[..., la.first_ability :] = 0
        for seat in (0, 1):
            seen = self.observations[0, seat]
            seen[la.one("seat")] = seat
            seen[la.one("elixir")] = 5 * la.scales["elixir_scale"]
            for name in ("queue", "deck", "enemy_seen", "ability_champion", "pending_card"):
                seen[list(la.header[name])] = -1
            hand = self.rng.permutation(4)
            seen[list(la.header["hand_card"])] = [
                la.vocabulary.index(synthetic.CARDS[c]) for c in hand
            ]
            seen[list(la.header["hand_cost"])] = 3
        self.show_towers()

    def play(self, actions):
        la = self.layout
        for seat, action in enumerate(actions):
            if 0 < action < la.first_ability:
                slot, tile = divmod(int(action) - 1, la.tiles)
                card = self.observations[0, seat, la.header["hand_card"][slot]]
                if la.vocabulary[card] == "Blast" and tile // la.cols >= la.rows // 2:
                    self.hp[1 - seat, self.time % 3] -= 500
        if self.time >= 12:
            left = self.hp.sum(1)
            self.dones[0] = 1
            self.winner = 2 if left[0] == left[1] else int(left[1] > left[0])
