"""Measures the network's speed and memory: training on sequences and play one decision at a time.

    python scripts/bench.py --preset small --device cpu
    python scripts/bench.py --preset large --device cuda --lengths 16 32 64 --batches 2 4 8 16

The observations are real ones, from random plays in crforge, so the number of units is that of
real battles. A training step is a forward and backward pass over (batch, length) decisions with a
policy and a value loss, and an optimizer step. Each line gives decisions a second and the peak
memory (on CUDA what the tensors took; on the CPU the whole process, which never shrinks).

Needs CRFORGE_INSTALL, CRFORGE_TABLES and CARD_TABLE (see the README).
"""

import argparse
import os
import resource
import tempfile
import time
from functools import partial

import numpy as np
import torch

from cr_generalist.battles import open_battles
from cr_generalist.cardtable import CardTable
from cr_generalist.config import PRESETS, preset
from cr_generalist.gpu import add_limits, pace_of
from cr_generalist.layout import Layout
from cr_generalist.model import Model


def record(battles_count: int, steps: int, table: CardTable, seed: int = 0):
    """Random plays of random decks, both seats: arrays (battles, steps, 2, ...)."""
    rng = np.random.default_rng(seed)
    cards = [c for c in table.in_play if c not in ("Mirror", "Clone")]
    battles = open_battles(battles_count)
    layout = Layout(battles.metadata)
    decks = [
        [rng.choice(cards, 8, replace=False).tolist() for _ in range(battles_count)] for _ in "ab"
    ]
    battles.reset(list(range(1, battles_count + 1)), *decks)
    kept = [[], [], []]
    for step in range(2 * steps):
        actions = np.zeros((battles_count, 2), np.int32)
        for b in range(battles_count):
            for seat in (0, 1):
                plays = np.flatnonzero(battles.masks[b, seat][1:]) + 1
                if len(plays) and rng.random() < 0.1:
                    actions[b, seat] = rng.choice(plays)
        if step >= steps:  # the first half fills the board
            for into, what in zip(
                kept, (battles.observations, battles.masks, actions), strict=True
            ):
                into.append(what.copy())
        battles.step(actions)
    battles.close()
    return layout, *(torch.from_numpy(np.stack(part, 1)) for part in kept)


class Meter:
    def __init__(self, device: torch.device, pace):
        self.device, self.cuda, self.pace = device, device.type == "cuda", pace

    def wait(self):
        if not self.pace.wait():
            raise SystemExit(f"stopped: {self.pace.reason}")

    def reset(self):
        if self.cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def now(self) -> float:
        if self.cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def peak(self) -> float:
        """MiB"""
        if self.cuda:
            return torch.cuda.max_memory_allocated() / 2**20
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10


def timed(meter: Meter, seconds: float, run) -> float:
    """Runs a second in, after one run to warm up. It waits for the GPU to be cool enough before,
    not in between: these few seconds are the network's speed, not that of a long run (which
    bench_training.py measures)."""
    meter.wait()
    run()
    start, count = meter.now(), 0
    while count < 2 or meter.now() - start < seconds:
        run()
        count += 1
    return count / (meter.now() - start)


def train_step(model, optimizer, scaler, cast: dict, data, losses: list) -> None:
    seen, mask, action, other = data
    with torch.autocast(**cast):
        out = model.sequence(seen, mask, enemy_obs=other)
        loss = out.value.square().mean() - out.policy.log_prob(action).mean()
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    losses.append(loss.detach())


@torch.inference_mode()
def play_step(model, cast: dict, seen, mask, state: list) -> None:
    with torch.autocast(**cast):
        out = model.step(seen, mask, state[0])
        out.policy.choose()[0].cpu()
    state[0] = tuple(part.float() for part in out.state)


def measure(args, model, batch, meter: Meter, amp: str) -> None:
    """Every line of one network at one precision."""
    kind = meter.device.type
    dtype = torch.float32 if amp == "off" else getattr(torch, amp)
    cast = {"device_type": kind, "enabled": amp != "off", "dtype": dtype}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler(kind, enabled=amp == "float16")
    model.train()
    for length in args.lengths:
        for size in args.batches:
            label = f"train  amp {amp:<8} length {length:<4} batch {size:<4}"
            losses = []
            meter.reset()
            try:
                data = batch(size, length)
                run = partial(train_step, model, optimizer, scaler, cast, data, losses)
                rate = timed(meter, args.seconds, run)
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                print(f"{label} out of memory")
                continue
            sound = "" if torch.stack(losses).isfinite().all() else "   LOSS NOT FINITE"
            speed = f"{rate * size * length:8.0f} decisions/s"
            print(f"{label} {speed}   peak {meter.peak():6.0f} MiB{sound}")
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    for size in args.play_batches:
        seen, mask, _, _ = batch(size, 1)
        meter.reset()
        run = partial(play_step, model, cast, seen[:, 0], mask[:, 0], [model.initial_state(size)])
        rate = timed(meter, args.seconds, run)
        label = f"play   amp {amp:<8} {'':11} batch {size:<4}"
        speed = f"{rate * size:8.0f} decisions/s"
        print(f"{label} {speed}   peak {meter.peak():6.0f} MiB   {1000 / rate:.1f} ms a step")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preset", nargs="+", choices=PRESETS, default=["small"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", choices=("off", "float16", "bfloat16"), nargs="+",
                        help="mixed precision; by default off and, on CUDA, float16")  # fmt: skip
    parser.add_argument("--lengths", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--batches", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--play-batches", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--seconds", type=float, default=3, help="measured for each line")
    parser.add_argument("--card-table", default=os.environ.get("CARD_TABLE"))
    add_limits(parser)
    args = parser.parse_args()
    device = torch.device(args.device)
    amps = args.amp or (["off", "float16"] if device.type == "cuda" else ["off"])
    table = CardTable.load(args.card_table)
    layout, obs, masks, actions = record(8, max(args.lengths), table)
    units = obs[..., layout.one("entity_count")]
    print(f"{device}, torch {torch.__version__}, {torch.get_num_threads()} CPU threads")
    print(f"units in an observation: mean {units.float().mean():.0f}, most {units.max()}")

    def batch(size: int, length: int):
        """The two seats' streams, repeated to the batch size."""
        pick = torch.arange(size) % (2 * len(obs))
        battle, seat = pick // 2, pick % 2
        return tuple(
            part[battle, :length, side].to(device)
            for part, side in ((obs, seat), (masks, seat), (actions, seat), (obs, 1 - seat))
        )

    with tempfile.TemporaryDirectory() as folder:
        meter = Meter(device, pace_of(args, folder, device))
        for name in args.preset:
            model = Model(preset(name), layout, table).to(device)
            print(f"\n{name}: {model.parameter_counts()['total']:,} parameters")
            for amp in amps:
                measure(args, model, batch, meter, amp)


if __name__ == "__main__":
    main()
