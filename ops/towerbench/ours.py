# History, not maintained: see docs/runs/2026-12-31-towerbench.md
"""cr-generalist's first version as a TowerBench bot, for measuring only.

The network's own player (cr_generalist.player.NetworkPlayer) is used unchanged. It finds every
field, card, unit and buff by NAME in the metadata of the battle it is bound to, so it runs on
TowerBench's game version directly: no VocabRemap. Its card table is built from TowerBench's own
tables, so every card shows its present stats, and a card the training never saw is its stats
plus a learned part of zero, as docs/adr/0008 intends.

Schema 5 has schema 4's layout. One thing differs: places of the seat's own queue it cannot know
yet are -1.
"""

import os

import numpy as np
import towerbench as tb

from cr_generalist import layout
from cr_generalist.player import make as make_player

layout.SCHEMA_VERSION = 5 if os.environ["CRFORGE_TABLES"].split("/")[-1].startswith("17.") else 4


class Ours(tb.Bot):
    def __init__(self, weights="/ours/weights-0023053.pt", device=None):
        # The playing rule of the win rates: timing drawn, likeliest card and tile.
        self.player = make_player(
            weights,
            0.0,
            act_temperature=1.0,
            device=device or os.environ.get("TB_OURS_DEVICE", "cpu"),
            threads=int(os.environ.get("OMP_NUM_THREADS", 1)),
        )
        self.rngs = {}

    def bind(self, vector, registry=None, oracle=None):
        super().bind(vector, registry, oracle)
        self.player.bind(vector, None)
        self.la = la = self.player.model.layout
        # The first use of the graphics card loads its code from disk for many seconds, which the
        # tool would count as a hang: do it before the first game. begin() forgets this memory.
        import torch

        model, device = self.player.model, self.player.device
        with torch.inference_mode():
            for n in (1, 2, len(self.player.start)):
                obs = torch.zeros(n, la.seat_ints, dtype=torch.int32, device=device)
                obs[:, la.one("entity_count")] = 5
                policy = model.step(
                    obs,
                    torch.ones(n, la.actions, dtype=torch.bool, device=device),
                    model.initial_state(n),
                    torch.ones(n, dtype=torch.bool, device=device),
                ).policy
                [x.double().cpu() for x in policy.step_log_probabilities()]
                policy.tile_log_probabilities(
                    torch.tensor([0], device=device), torch.tensor([0], device=device)
                ).cpu()

    def begin(self, env, seat, game):
        self.rngs[env, seat] = game.rng
        self.player.begin(env, seat, None)

    def end(self, env, seat):
        self.rngs.pop((env, seat), None)

    def act(self, envs, seats):
        choice, la = self.player.probabilities(np.asarray(envs), np.asarray(seats)), self.la
        out = np.zeros(len(envs), np.int32)
        for i, key in enumerate(
            zip(envs.tolist(), seats.tolist(), strict=False)
        ):  # as cr_generalist.generate's Recorder.draw
            if self.rngs[key].random() >= choice.act[i]:
                continue
            slot = int(choice.option[i].argmax())
            if slot >= la.hand_slots:
                out[i] = la.ability(slot - la.hand_slots)
            else:
                out[i] = 1 + slot * la.tiles + int(choice.tile(i, slot).argmax())
        return out

    def describe(self):
        return {
            "kind": "cr-generalist first version",
            "weights": str(self.player.weights),
            "device": self.player.device,
            "rule": "timing drawn, likeliest card and tile",
            "queue": os.environ.get("TB_OURS_QUEUE", "as-shown"),
        }


def make():
    return Ours()
