# History, not maintained: see docs/runs/2026-12-31-ppo-pilots.md
"""Signal and noise in the gradient of saved rounds, for other advantages and parts of the loss.
usage: agree.py <weights> <round files...> Each group is some battles of one round. Agreement is
the mean product of different groups' gradients over the mean square of one's.
"""

import math
import os
import pickle
import sys
import time
from dataclasses import replace

import numpy as np
import torch


def main():
    from cr_generalist.cardtable import CardTable
    from cr_generalist.generate import open_battle
    from cr_generalist.layout import Layout
    from cr_generalist.model import Model
    from cr_generalist.ppo import make_batch
    from cr_generalist.selfplay import returns

    table = CardTable.load(os.environ["CARD_TABLE"])
    la = Layout(open_battle(False, 1).metadata)
    torch.set_num_threads(3)
    s = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    m = Model.load(os.environ["BASE"], la, table)
    m.load_state_dict(s["model"] if "model" in s else s["weights"])
    m.config = replace(m.config, stat_hide_probability=0.0)
    m.cuda().train()
    lambdas = (0.98, 0.95, 0.8)
    names = [f"policy, lambda {x}" for x in lambdas] + ["value"]
    H = int(os.environ.get("GROUPS", 12))
    gen = torch.Generator().manual_seed(0)
    ps = list(m.parameters())
    pick = [(torch.rand(p.numel(), generator=gen) < 0.12).nonzero()[:, 0].cuda() for p in ps]
    G = {n: [] for n in names}
    size = []
    for f in sys.argv[2:]:
        roll = pickle.load(open(f, "rb"))
        roll.states = [tuple(q.cuda() for q in st) for st in roll.states]
        o = roll.ours
        T, R = o.shape
        t0 = time.time()
        adv = {}
        for lam in lambdas:
            a, t = returns(
                roll.rewards(0.1), roll.value, roll.done, roll.cut, roll.last_value, 0.9995, lam
            )
            adv[f"policy, lambda {lam}"] = (a - a[o].mean()) / a[o].std()
            print(f"{os.path.basename(f)} lambda {lam}: advantage sd {a[o].std():.3f}", flush=True)
            if lam == 0.98:
                target = t

        for g in range(H):
            seq = [
                (k, 2 * p + q)
                for k in range(T // 64)
                for p in range(g, R // 2, H)
                for q in (0, 1)
                if o[k * 64 : (k + 1) * 64, 2 * p + q].any()
            ]
            n = sum(int(o[k * 64 : (k + 1) * 64, r].sum()) for k, r in seq)
            size.append(n)
            acc = {x: [torch.zeros(len(i), device="cuda") for i in pick] for x in names}
            for i in range(0, len(seq), 3):
                b = make_batch(roll, seq[i : i + 3], 64, adv[names[0]], target, la, "cuda")
                out = m.sequence(b.obs, b.mask, b.state, b.start, b.enemy, b.lean)
                lp = out.policy.taken(b.action).log_prob
                w = b.ours.flatten()
                lp = torch.where(w, lp, 0.0)
                L = [
                    -(
                        lp
                        * torch.from_numpy(
                            np.stack([adv[x][k * 64 : (k + 1) * 64, r] for k, r in seq[i : i + 3]])
                        )
                        .cuda()
                        .flatten()
                    ).sum()
                    / n
                    for x in names[:-1]
                ] + [0.25 * (b.ours * (out.value - b.target).square()).sum() / n]
                for j, (x, loss) in enumerate(zip(names, L, strict=False)):
                    gr = torch.autograd.grad(
                        loss, ps, retain_graph=j < len(L) - 1, allow_unused=True
                    )
                    for z, q, ix in zip(acc[x], gr, pick, strict=False):
                        if q is not None:
                            z += q.flatten()[ix]
            for x in names:
                G[x].append(torch.cat(acc[x]).half().cpu())
            if g == 0:
                print("   a group takes %.0f s" % (time.time() - t0), flush=True)
    per = np.mean(size)
    shared = torch.cat(
        [
            torch.full((len(i),), not (n.startswith("value.") or n.startswith("enemy_hand")))
            for (n, _), i in zip(m.named_parameters(), pick, strict=False)
        ]
    )

    def told(x, Y, label):
        D = (Y @ Y.T).double()
        k = len(D)
        off = D - torch.diag(D.diagonal())
        own = float(D.trace() / k)
        c = float(off.sum() / (k * (k - 1))) / own
        jack = []
        for i in range(k):
            keep = [j for j in range(k) if j != i]
            E = D[keep][:, keep]
            q = k - 1
            jack.append(float((E.sum() - E.trace()) / (q * (q - 1)) / (E.trace() / q)))
        se = math.sqrt((k - 1) * np.var(jack))
        print(
            f"   {x:22} {label:9} size {math.sqrt(own / 0.12):.3f} agreement {c:+.5f} +- "
            f"{se:.5f}  half signal at {(1 - c) / c * per if c > 0 else float('inf'):12,.0f} "
            f"decisions",
            flush=True,
        )

    print(len(size), "groups of", round(per), "decisions")
    for x in names:
        X = torch.stack(G[x]).float()[:, shared]
        told(x, X, "plain")
        told(x, X / (X.square().mean(0).sqrt() + 1e-8), "as Adam")
    M = {x: torch.stack(G[x]).float()[:, shared].mean(0) for x in names}
    print(
        "cosine with lambda 0.98 of the whole:",
        {x: round(float(torch.cosine_similarity(M[x], M[names[0]], 0)), 3) for x in names},
    )


main()
