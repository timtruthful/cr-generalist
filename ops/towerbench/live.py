# History, not maintained: see docs/runs/2026-12-31-towerbench.md
"""The same battles on both game versions. `live.py play <file>` (sandbox --old): the network plays
both seats on our version; what it saw, its chances and its actions are kept. `live.py again
<file>` (TowerBench's version): the same seeds, decks and actions; everything is compared BY
NAME, field by field.
"""

import json
import os
import pickle
import sys
import time

import numpy as np
import ours
import torch
from towerbench import runner

t0 = time.time()
torch.set_grad_enabled(False)
decks = {
    d["slug"]: d
    for d in json.load(
        open(
            "/tbcache/snapshots/latest.json"
            if os.path.exists("/tbcache/snapshots/latest.json")
            else sys.argv[3]
        )
    )["decks"]
}
use = [
    "x-bow",
    "golem",
    "lava-hound",
    "elixir-golem",
    "royal-giant",
    "hog-26",
    "pump-bridge-spam",
    "mortar",
    "mk-wall-breakers",
    "miner-balloon",
    "pump-bow",
    "ice-bow",
]
pairs = [(a, b) for a, b in zip(use[::2], use[1::2], strict=False)]
n = len(pairs)
T = 400
v = runner.make_vector(
    n,
    os.environ["CRFORGE_INSTALL"],
    os.environ["CRFORGE_TABLES"],
    False,
    ["-Xmx500m"],
    expected_data_version=None,
)
pool = {
    k: runner.deck_setup(v, runner_entry)
    for k, runner_entry in (
        (
            k,
            __import__("towerbench")
            .Deck.from_dict(decks[k], tables=os.environ["CRFORGE_TABLES"])
            .to_pool_entry(k),
        )
        for k in use
    )
}
S = [[pool[p[s]] for p in pairs] for s in (0, 1)]
v.reset(
    list(range(100, 100 + n)),
    [x[0] for x in S[0]],
    [x[0] for x in S[1]],
    [x[1] for x in S[0]],
    [x[1] for x in S[1]],
    [x[2] for x in S[0]],
    [x[2] for x in S[1]],
)
bot = ours.make()
bot.bind(v)
P = bot.player
la = P.model.layout
e, s = (x.ravel() for x in np.meshgrid(np.arange(n), [0, 1], indexing="ij"))
for a, b in zip(e, s, strict=False):
    P.begin(a, b, None)
again = sys.argv[1] == "again"
kept = pickle.load(open(sys.argv[2], "rb")) if again else None
rng = np.random.default_rng(1)
Ob, C, K, A = [], [], [], []
for t in range(T):
    Ob.append(v.observations.copy())
    pol = P.look(e, s)
    act, opt = pol.step_log_probabilities()
    C.append(act.exp()[:, 1].cpu().numpy())
    K.append(opt.exp().nan_to_num(0).cpu().numpy())
    if again:
        a = kept["A"][t]
    else:
        a = np.zeros((n, 2), np.int32)
        for i in range(2 * n):
            if rng.random() < C[-1][i]:
                o = int(K[-1][i].argmax())
                d = torch.tensor([i], device=P.device)
                a[e[i], s[i]] = (
                    la.ability(o - la.hand_slots)
                    if o >= la.hand_slots
                    else 1
                    + o * la.tiles
                    + int(
                        pol.tile_log_probabilities(torch.tensor([o], device=P.device), d)[
                            0
                        ].argmax()
                    )
                )
        a = np.where(np.take_along_axis(v.masks, a[..., None], -1)[..., 0] > 0, a, 0)
    A.append(a)
    v.step(a)
Ob, C, K = np.stack(Ob), np.stack(C), np.stack(K)
names = np.array([*la.vocabulary, None], dtype=object)
bn = np.array([*la.buff_names, None], dtype=object)
if not again:
    pickle.dump(
        {
            "O": Ob,
            "C": C,
            "K": K,
            "A": np.stack(A),
            "names": names,
            "bn": bn,
            "header": la.header,
            "entity": la.entity,
        },
        open(sys.argv[2], "wb"),
    )
    print(
        "plays", int((np.stack(A) > 0).sum()), "decisions", T * 2 * n, f"{time.time() - t0:.0f} s"
    )
    sys.exit()
cards = {
    "hand_card",
    "next_card",
    "deck",
    "enemy_seen",
    "pending_card",
    "ability_champion",
    "enemy_play_card",
    "enemy_play_cast",
    "queue",
}
first = {}
ec = Ob[..., la.header["entity_count"][0]]
same_until = np.full(n, T)
H, En = la.header_ints, la.entity_ints
q = set(la.header["queue"])
for b in range(n):
    for t in range(T):
        for seat in (0, 1):
            o, k = Ob[t, b, seat], kept["O"][t, b, seat]
            diff = []
            for f, ix in la.header.items():
                for i in ix:
                    x, y = o[i], k[i]
                    if f in cards:
                        x, y = names[x], kept["names"][y]
                    if x != y and not (f == "queue" and x is None):
                        diff.append((f, x, y))
            if not any(f == "entity_count" for f, *_ in diff):
                for r in range(o[la.header["entity_count"][0]]):
                    x, y = o[H + r * En :][:En], k[H + r * En :][:En]
                    for f, i in la.entity.items():
                        a_, b_ = x[i], y[i]
                        if f == "row":
                            a_, b_ = names[a_], kept["names"][b_]
                        if (
                            f in ("buff_0", "buff_1", "buff_2")
                            and int(f[-1]) < x[la.entity["buff_count"]]
                        ):
                            a_, b_ = bn[a_], kept["bn"][b_]
                        if a_ != b_:
                            diff.append((f"{names[x[la.entity['row']]]}.{f}", a_, b_))
            if diff and b not in first:
                first[b] = (t, seat, diff[:6])
                same_until[b] = t
c0, c1 = kept["C"], C
for b in range(n):
    u = same_until[b]
    w = slice(2 * b, 2 * b + 2)
    d = abs(c0[:, w] - c1[:, w])
    print(
        pairs[b],
        "identical for",
        u,
        "decisions; chance of acting, largest difference until then",
        f"{d[:u].max() if u else 0:.5f}; mean chance over all {T}: {c0[:, w].mean():.4f} / "
        f"{c1[:, w].mean():.4f}; first difference",
        first.get(b),
    )
print(f"{time.time() - t0:.0f} s")
