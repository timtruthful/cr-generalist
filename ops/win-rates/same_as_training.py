# History, not maintained: see docs/runs/2026-12-31-win-rates.md
"""Replays recorded games through the player, both seats, one decision at a time, and compares its
chances with Model.sequence on the loader's batches of the same decisions. usage:
same_as_training.py <weights> <games folder with a few games> <decisions a game>
"""

import os
import resource
import sys
import time
from types import SimpleNamespace as NS

import numpy as np
import torch

from cr_generalist.cardtable import CardTable
from cr_generalist.games import read_game
from cr_generalist.loader import GameSet, Lanes
from cr_generalist.model import Model
from cr_generalist.player import NetworkPlayer
from cr_generalist.teachers import View

torch.set_grad_enabled(False)
torch.set_num_threads(1)
t0 = time.time()
most = int(sys.argv[3])
table = CardTable.load(os.environ["CARD_TABLE"])
data = GameSet.scan(sys.argv[2])
la = data.layout
games = data.games
recs = [read_game(data.folder / g.file) for g in games]
n = len(games)
meta = {**data.metadata, "config": {**(data.metadata.get("config") or {}), "level": 11}}
view = View(
    NS(
        metadata=meta,
        observations=np.zeros((1, 2, la.seat_ints)),
        masks=np.zeros((1, 2, la.actions)),
    ),
    n,
)
player = NetworkPlayer(sys.argv[1], table)
player.bind(view, None)
model = Model.load(sys.argv[1], la, table).eval()
for b in range(n):
    for s in (0, 1):
        player.begin(b, s, None)
e, s = (x.ravel() for x in np.meshgrid(np.arange(n), [0, 1], indexing="ij"))
play = []
for t in range(most):
    for b, r in enumerate(recs):
        for q in (0, 1):
            view.fill(
                b,
                q,
                NS(
                    observations={(0, q): r.seats[q].observations[t]},
                    masks={(0, q): r.seats[q].masks[t]},
                ),
            )
    p = player.look(e, s)
    act, opt = p.step_log_probabilities()
    lp = p.log_prob(torch.tensor([recs[b].seats[q].actions[t] for b, q in zip(e, s, strict=False)]))
    play.append((act.exp(), opt.exp(), lp))
play = [torch.stack(x, 1) for x in zip(*play, strict=False)]
lanes = Lanes(data, games, lanes=2 * n, length=16, shuffle=False)
state, seq = None, []
for _ in range(-(-most // 16)):
    b = lanes.batch()
    assert b.valid.all()
    with torch.inference_mode():
        out = model.sequence(b.obs, b.mask, state, b.start, b.enemy)
        state = out.state
        a, o = out.policy.step_log_probabilities()

        def f(x):
            return x.reshape(2 * n, 16, -1)

    raw = torch.tensor(
        np.stack(
            [recs[g].seats[q].actions[_ * 16 : _ * 16 + 16] for g, q in zip(e, s, strict=False)]
        )
    )
    lp = out.policy.log_prob(raw).reshape(2 * n, 16)
    seq.append((f(a).exp(), f(o).exp(), lp))
seq = [torch.cat(x, 1)[:, :most] for x in zip(*seq, strict=False)]
moves = sum(int((r.seats[q].actions[:most] > 0).sum()) for r in recs for q in (0, 1))
for name, a, b in zip(
    ("act or wait", "card or ability", "log-chance of what was played"), play, seq, strict=False
):
    d = (a - b).abs().nan_to_num(0)
    print(f"{name}: largest difference {float(d.max()):.2e}")
print(
    f"{2 * n} seats x {most} decisions, {moves} moves; mean chance of acting "
    f"{float(play[0][..., 1].mean()):.4f}, over 0.5 in "
    f"{float((play[0][..., 1] > 0.5).float().mean()):.2%}; {time.time() - t0:.0f} s, "
    f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB at most"
)
