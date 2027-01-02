# History, not maintained: see docs/runs/2026-12-31-towerbench.md
"""Plays part of TowerBench's own schedule, so that several processes can share it. The schedule is
Evaluator._build_schedule's for the WHOLE list of opponents; this process plays the pairs of ONE
of them. rate.py then fits the rating of all games together.
usage: shard.py <run name> <all opponents, comma> <games of the whole schedule> <seed>
<opponent> <part> <parts> [envs] [stop after s]
"""

import os
import resource
import sys
import time
from pathlib import Path

import towerbench as tb
from ours import make
from towerbench import runner

name, everyone, games, seed, opponent, part, parts = sys.argv[1:8]
envs = int(sys.argv[8]) if len(sys.argv) > 8 else 8
stop = float(sys.argv[9]) if len(sys.argv) > 9 else 1e9
t0 = time.time()
everyone = everyone.split(",")
# The tool's ONNX opponents run on the CPU unless told.
if os.environ.get("TOWERBENCH_TORCH_DEVICE") == "cuda":
    import towerbench.bots.refs.cryptonite_v05 as C
    import towerbench.bots.refs.ji_1_0 as J

    if os.environ.get("ONNX_CUDA"):
        for cls in (C.CRYPtoniteV05Bot, J.JI10Bot):
            init = cls.__init__
            cls.__init__ = lambda self, *a, _i=init, **k: _i(self, *a, **{**k, "device": "cuda"})
# A reference bot in our place, to check that it plays here as on the board.
cand = os.environ.get("CAND")
ev = tb.Evaluator(
    opponents=",".join((everyone if opponent == "all" else [opponent]) + ([cand] if cand else [])),
    games=int(games),
    seed=int(seed),
    snapshot="17.456.261213-20261230",
    offline=True,
    envs=envs,
    jvm_args=["-Xmx700m"],
)
ev.opponent_ids = everyone
specs = ev._build_schedule()
mine = [g for g in specs if opponent in ("all", g.pair[1])]
pairs = sorted({g.matchup for g in mine})
keep = set(pairs[int(part) :: int(parts)])
mine = [g for g in mine if g.matchup in keep]
out = Path(f"/out/{name}/shards/{opponent}-{part}of{parts}.jsonl")
done = runner.done_games(out) if out.exists() else set()
todo = [g for g in mine if g.game not in done]
print(f"{len(specs)} games in all, {len(mine)} here, {len(done)} done", flush=True)
bot = next(b["bot"] for b in ev.opponent_entries if b["id"] == cand) if cand else make()
roster = {
    "bots": [{"id": "__cand__", "bot": bot}, *(b for b in ev.opponent_entries if b["id"] != cand)]
}
spent = {}
calls = [0, time.time()]


def timed(name, act):  # where the time goes: printed every 200 calls of our bot
    def f(*a, **k):
        t = time.perf_counter()
        r = act(*a, **k)
        x = spent.setdefault(name, [0, 0.0, 0])
        x[0] += 1
        x[1] += time.perf_counter() - t
        x[2] += len(a[0])
        if name == "__cand__":
            if calls[0] == 0:
                import torch

                torch.set_num_threads(
                    int(os.environ["OMP_NUM_THREADS"])
                )  # some opponents ask for 4
            calls[0] += 1
            if calls[0] % 200 == 0:
                print(
                    f"[time] {time.time() - calls[1]:.0f} s for 200 steps;",
                    {
                        n: f"{1000 * v[1] / v[0]:.0f} ms, {v[2] / v[0]:.1f} seats"
                        for n, v in spent.items()
                    },
                    flush=True,
                )
                calls[1] = time.time()
                spent.clear()
        return r

    return f


for b in roster["bots"]:
    if hasattr(b.get("bot"), "act"):
        b["bot"].act = timed(b["id"], b["bot"].act)
    else:
        print("not timed", b)

res = runner.play(
    mine,
    roster,
    ev.pool,
    install=ev.install,
    tables=ev.tables,
    out_path=out,
    envs=envs,
    jvm_args=ev.jvm_args,
    log=sys.stdout,
    deadline_ms=None,
    hang_watchdog_s=None,
    expected_data_version=None,
    return_records=True,
    level=ev.card_level,
)
rec = res.get("records") or []
us = [r["seats"].index("__cand__") for r in rec]
score = sum(
    (r["score_seat0"] if s == 0 else 1 - r["score_seat0"])
    for r, s in zip(rec, us, strict=False)
    if r.get("score_seat0") is not None
)
print(
    f"{len(rec)} games in {time.time() - t0:.0f} s, score {score}; faults "
    f"{[r['fault'] for r in rec if r.get('fault')]}; errors "
    f"{sum(sum(r['bot_errors']) for r in rec)}; peak "
    f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB"
)
