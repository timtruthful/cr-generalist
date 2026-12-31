"""Learning from the games of :mod:`cr_generalist.selfplay` with PPO (docs/adr/0018): the loss, and
one update from one rollout.

Each sequence is read from the memory the player had at its start, so with unchanged weights the
learner gives every action exactly the chance the player gave it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .layout import Layout
from .model import Model, Output, State, Taken
from .ppoconfig import Learning
from .selfplay import Rollout, returns

SUMS = (
    "decisions", "can", "choices", "plays", "policy", "value", "kl", "clipped",
    "entropy_act", "entropy_card", "entropy_tile", "read", "away",
)  # fmt: skip


@dataclass
class Batch:
    """Sequences side by side, ``(sequences, time, ...)``."""

    obs: Tensor
    enemy: Tensor
    mask: Tensor
    start: Tensor
    state: State
    action: Tensor
    log_prob: Tensor
    advantage: Tensor
    target: Tensor
    ours: Tensor
    read: Tensor
    lean: Tensor


@dataclass
class Told:
    """What the reference said of its sequences' decisions, ``(sequences, time, ...)``."""

    act: Tensor
    option: Tensor
    card: Tensor
    """a card drawn from its own chances"""
    weight: Tensor
    """what the KL of that card's tiles counts, 0 where they were not worked out"""
    tile: dict[tuple[int, int], Tensor]
    """by sequence and decision, where the weight is not 0"""


def make_batch(
    roll: Rollout, sequences: list[tuple[int, int]], length: int, advantage: np.ndarray,
    target: np.ndarray, layout: Layout, device,
) -> Batch:  # fmt: skip
    """``sequences`` are (number of the stretch, row)."""
    header, actions = layout.header_ints, layout.actions
    seen = [[(step.row(row), step.row(row ^ 1)) for step in _of(roll.observations, k, length)]
            for k, row in sequences]  # fmt: skip
    most = max(len(own) for stretch in seen for own, _ in stretch)
    most = max(most, header + layout.entity_ints)  # an empty board still has a place for a unit
    obs = np.zeros((len(sequences), length, most), np.int32)
    enemy = np.zeros((len(sequences), length, header), np.int32)
    for i, stretch in enumerate(seen):
        for t, (own, other) in enumerate(stretch):
            obs[i, t, : len(own)] = own
            enemy[i, t] = other[:header]

    def cut(array: np.ndarray) -> np.ndarray:
        return np.stack([_of(array, k, length)[:, row] for k, row in sequences])

    def tensor(array: np.ndarray) -> Tensor:
        return torch.from_numpy(array).to(device)

    masks = np.unpackbits(cut(roll.masks), axis=-1, count=actions)
    state = tuple(
        torch.cat([roll.states[k][part][:, row : row + 1] for k, row in sequences], 1)
        for part in (0, 1)
    )
    return Batch(
        tensor(obs), tensor(enemy), tensor(masks), tensor(cut(roll.start)), state,
        tensor(cut(roll.action)), tensor(cut(roll.log_prob)), tensor(cut(advantage)),
        tensor(cut(target)), tensor(cut(roll.ours)), tensor(cut(roll.read)),
        tensor(cut(roll.lean)),
    )  # fmt: skip


def _of(whole, k: int, length: int):
    return whole[k * length : (k + 1) * length]


def entropy(log_p: Tensor) -> Tensor:
    return -(log_p.exp() * torch.where(log_p.isfinite(), log_p, 0.0)).sum(-1)


def divergence(reference: Tensor, log_p: Tensor) -> Tensor:
    """KL(reference || policy) of log-probabilities with the same open entries."""
    open_ = reference.isfinite()
    apart = torch.where(open_, reference, 0.0) - torch.where(open_, log_p, 0.0)
    return (reference.exp() * apart).sum(-1)


@torch.no_grad()
def ask_reference(
    model: Model, batch: Batch, state: State, generator=None, tiles_per_act: float = 4.0
) -> tuple[Told, State]:
    """The chances of the reference, from its own memory. The KL of the tiles is worked out for one
    card drawn from its chances, on some decisions, more often where it is likelier to act, and
    weighted so that the mean is that of the whole move."""
    out = model.sequence(batch.obs, batch.mask, state, batch.start)
    act, option = out.policy.step_log_probabilities()
    la, shape = model.layout, batch.obs.shape[:2]
    acts = act[:, 1].exp()
    cards = option[:, : la.hand_slots].exp().nan_to_num(0.0)
    held = cards.sum(-1)
    card = torch.multinomial(cards + 1e-12, 1, generator=generator)[:, 0]
    chance = (acts * tiles_per_act).clamp(max=1.0)
    drawn = torch.rand(chance.shape, device=chance.device, generator=generator) < chance
    drawn &= batch.read.flatten() & (held > 0)
    weight = torch.where(drawn, acts * held / chance.clamp(min=1e-9), 0.0)
    where = drawn.nonzero()[:, 0]
    tile = {}
    if len(where):
        for i, row in zip(where.tolist(), out.policy.tile_log_probabilities(card[where], where),
                          strict=True):  # fmt: skip
            tile[divmod(i, shape[1])] = row
    told = Told(act.unflatten(0, shape), option.unflatten(0, shape), card.view(shape),
                weight.view(shape), tile)  # fmt: skip
    return told, out.state


def freedom(taken: Taken, ours: Tensor) -> tuple[dict[str, Tensor], tuple[Tensor, ...]]:
    """The entropy of each step summed over the decisions with a choice in it, and how many these
    are. The card's counts by the chance of acting, the tile's where a card was played. The lean
    of a game is left out: this is about the network, not about its games."""
    can = ours & taken.plain[:, 1].isfinite()
    choices = taken.plain[:, 1].exp().detach() * (can & (taken.option.isfinite().sum(-1) > 1))
    tile, plays = choices.new_zeros(()), choices.new_zeros(())
    if len(taken.where):
        some = ours[taken.where] & (taken.tiles.isfinite().sum(-1) > 1)
        tile, plays = (some * entropy(taken.tiles)).sum(), some.sum()
    free = {
        "act": (can * entropy(taken.plain)).sum(),
        "card": (choices * entropy(taken.option)).sum(),
        "tile": tile,
    }
    return free, (can.sum(), choices.sum(), plays)


def ppo_loss(
    out: Output, batch: Batch, c: Learning, told: Told | None, *, decisions: float,
    bonus: Mapping[str, float], tie: float = 0.0, read: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:  # fmt: skip
    """The loss of a part of a minibatch of so many ``decisions``, of which the reference read
    ``read`` where acting was possible; the sums :func:`numbers` reads; and the furthest any
    log-probability is from the player's."""
    policy, ours = out.policy, batch.ours.flatten()
    taken = policy.taken(batch.action)
    can = ours & taken.act[:, 1].isfinite()
    apart = torch.where(ours, taken.log_prob - batch.log_prob.flatten(), 0.0)
    ratio, gain = apart.exp(), torch.where(ours, batch.advantage.flatten(), 0.0)
    clipped = ratio.clamp(1 - c.clip, 1 + c.clip)
    policy_loss = -torch.minimum(ratio * gain, clipped * gain).sum()
    value_loss = (ours * (out.value.flatten() - batch.target.flatten()).square()).sum()

    free, counts = freedom(taken, ours)
    loss = policy_loss + c.value * value_loss - sum(bonus[k] * free[k] for k in free)
    loss = loss / decisions

    kept, held = loss.new_zeros(()), loss.new_zeros(())
    if told is not None:
        reads = batch.read.flatten() & can
        kl = divergence(told.act.flatten(0, 1), taken.plain)
        kl = kl + told.act.flatten(0, 1)[:, 1].exp() * divergence(
            told.option.flatten(0, 1), taken.option
        )
        held = (reads * torch.where(reads, kl, 0.0)).sum()
        if told.tile:
            time = batch.obs.shape[1]
            where = torch.tensor([i * time + t for i, t in told.tile], device=held.device)
            reference = torch.stack(list(told.tile.values()))
            tiles = policy.tile_log_probabilities(told.card.flatten()[where], where)
            weight = told.weight.flatten()[where] * can[where]
            held = held + (weight * divergence(reference, tiles)).sum()
        if tie:  # without one it is only measured
            loss = loss + tie * held / max(read, 1.0)
        kept = reads.sum()

    kl = (ours * (ratio - 1 - apart)).sum()
    outside = (ours & ((ratio - 1).abs() > c.clip)).sum()
    sums = [ours.sum(), *counts, policy_loss, value_loss, kl, outside, *free.values(), kept, held]
    sums = torch.stack([torch.as_tensor(s, device=loss.device).detach().double() for s in sums])
    return loss, sums, apart.detach().abs().max()


def numbers(sums: Tensor) -> dict[str, float]:
    """- ``kl_player``: to the policy that played, mean of a decision
    - ``kl_imitation``: from the imitation, mean of a decision where acting is possible
    - ``clip_share``: decisions whose ratio left the clip range
    - ``entropy_*``: of each step, a decision with a choice in it, as :func:`freedom` counts"""
    s = dict(zip(SUMS, sums.tolist(), strict=True))

    def over(part: str, whole: str) -> float:
        return s[part] / s[whole] if s[whole] else math.nan

    return {
        "policy_loss": over("policy", "decisions"),
        "value_loss": over("value", "decisions"),
        "kl_player": over("kl", "decisions"),
        "kl_imitation": over("away", "read"),
        "clip_share": over("clipped", "decisions"),
        "entropy_act": over("entropy_act", "can"),
        "entropy_card": over("entropy_card", "choices"),
        "entropy_tile": over("entropy_tile", "plays"),
    }


@dataclass
class Update:
    sums: Tensor
    steps: int
    early: bool
    finite: bool
    ratio_error: float
    """in the first minibatch, before anything was learned: the furthest a log-probability was from
    the player's. More than rounding means that the learner does not read what the player saw"""
    norm: float
    kl: float
    """to the policy that played, once the update is done, on a sample of the round"""
    explained: float
    """share of the variance of the returns the player's value had foreseen"""


class Learner:
    """Holds the optimizer and learns from rollouts."""

    def __init__(self, model: Model, config: Learning, seed: int = 0):
        self.model, self.config = model, config
        self.rng = np.random.default_rng([seed, 11])
        self.device = model.map.ground.device
        self.generator = torch.Generator(self.device).manual_seed(seed + 11)
        self.value_only = [*model.value.parameters(), *model.enemy_hand.parameters()]
        self.reset()

    def reset(self) -> None:
        """A new optimizer, which knows nothing of the gradients before."""
        fused = True if self.device.type == "cuda" else None
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.rate, eps=1e-5, fused=fused
        )

    def load(self, state: dict) -> None:
        """Goes on with a saved optimizer, on whatever device this one is."""
        fused = [group["fused"] for group in self.optimizer.param_groups]
        self.optimizer.load_state_dict(state)
        for group, how in zip(self.optimizer.param_groups, fused, strict=True):
            group["fused"] = how

    def warm_up(self, on: bool) -> None:
        """While on, only what the value alone uses learns."""
        for parameter in self.model.parameters():
            parameter.requires_grad_(not on)
        for parameter in self.value_only:
            parameter.requires_grad_(True)

    def minibatches(self, roll: Rollout, length: int) -> list[list[tuple[int, int]]]:
        """Every sequence with a decision of ours once, dealt out so that each minibatch has about
        as many decisions, and as many that the reference read."""
        stretches = len(roll.action) // length
        count = {(k, row): int(_of(roll.ours, k, length)[:, row].sum())
                 for k in range(stretches) for row in range(roll.ours.shape[1])}  # fmt: skip
        used = [s for s, n in count.items() if n]
        self.rng.shuffle(used)
        used.sort(key=lambda s: (_of(roll.read, s[0], length)[:, s[1]].any(), count[s]))
        parts = max(1, round(sum(count.values()) / self.config.minibatch))
        dealt = [[tuple(s) for s in used[i::parts]] for i in range(parts)]
        for part in dealt:
            self.rng.shuffle(part)
        self.rng.shuffle(dealt)
        return [[tuple(s) for s in part] for part in dealt if len(part)]

    def read(
        self, reference: Model, roll: Rollout, length: int, state: State, wait: Callable
    ) -> dict[tuple[int, int], Told]:
        """The reference's chances for the games it reads, in the order they were played. ``state``
        is its own memory of every row, brought forward in place."""
        told = {}
        nothing = np.zeros_like(roll.value)
        for k in range(len(roll.action) // length):
            rows = np.flatnonzero(_of(roll.read, k, length).any(0)).tolist()
            for first in range(0, len(rows), 2 * self.config.lanes):
                wait()
                part = [(k, row) for row in rows[first : first + 2 * self.config.lanes]]
                batch = make_batch(roll, part, length, nothing, nothing,
                                   self.model.layout, self.device)  # fmt: skip
                at = [row for _, row in part]
                said, after = ask_reference(
                    reference, batch, tuple(p[:, at] for p in state), self.generator
                )
                for kept, new in zip(state, after, strict=True):
                    kept[:, at] = new
                for i, sequence in enumerate(part):
                    told[sequence] = Told(
                        said.act[i], said.option[i], said.card[i], said.weight[i],
                        {t: v for (j, t), v in said.tile.items() if j == i},
                    )  # fmt: skip
        return told

    def _told(self, said: dict, part: list[tuple[int, int]], length: int) -> Told | None:
        """Of some sequences; those the reference did not read count nothing."""
        if not any(s in said for s in part):
            return None
        some = next(said[s] for s in part if s in said)
        got = [said.get(s) for s in part]
        fill = [
            torch.stack([getattr(t, name) if t else torch.full_like(getattr(some, name), nothing)
                         for t in got])
            for name, nothing in (("act", -torch.inf), ("option", -torch.inf), ("card", 0),
                                  ("weight", 0.0))
        ]  # fmt: skip
        tile = {(i, t): v for i, one in enumerate(got) if one for t, v in one.tile.items()}
        return Told(*fill, tile)

    def update(
        self, roll: Rollout, *, tower: float, discount: float, gae: float, rate: float,
        length: int, bonus: Mapping[str, float], tie: float = 0.0, reference: Model | None = None,
        reference_state: State | None = None, warm_up: bool = False,
        wait: Callable[[], object] = lambda: None,
    ) -> Update:  # fmt: skip
        """One pass over a rollout. Without a finite loss it stops, before that step is taken. If
        ``wait`` says False, it stops after the minibatch it is in."""
        go_on = True
        c = self.config
        advantage, target = returns(roll.rewards(tower), roll.value, roll.done, roll.cut,
                                    roll.last_value, discount, gae)  # fmt: skip
        ours = roll.ours
        spread = float(target[ours].var())
        explained = float(1 - advantage[ours].var() / spread) if spread > 0 else math.nan
        advantage = (advantage - advantage[ours].mean()) / (advantage[ours].std() + 1e-8)
        said = {}
        if reference is not None and not warm_up:
            said = self.read(reference, roll, length, reference_state, wait)
        self.model.train()  # cuDNN's memory only learns in this mode; nothing else differs
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        lanes = c.lanes * (4 if warm_up else 1)  # then hardly anything is kept to go backward
        whole = torch.zeros(len(SUMS), dtype=torch.float64, device=self.device)
        update = Update(whole, 0, False, True, 0.0, 0.0, 0.0, explained)
        for number, minibatch in enumerate(self.minibatches(roll, length)):
            decisions = sum(int(_of(ours, k, length)[:, row].sum()) for k, row in minibatch)
            read = sum(int((said[s].act[:, 1].isfinite()
                            & torch.from_numpy(_of(roll.read, s[0], length)[:, s[1]])
                            .to(self.device)).sum()) for s in minibatch if s in said)  # fmt: skip
            sums = torch.zeros_like(whole)
            self.optimizer.zero_grad(set_to_none=True)
            for first in range(0, len(minibatch), lanes):
                go_on = wait() is not False and go_on
                part = minibatch[first : first + lanes]
                batch = make_batch(roll, part, length, advantage, target,
                                   self.model.layout, self.device)  # fmt: skip
                loss, some, furthest = self._loss(
                    batch,
                    self._told(said, part, length),
                    warm_up,
                    decisions=decisions,
                    bonus=bonus,
                    tie=tie,
                    read=read,
                )
                loss.backward()
                sums += some
                if not number:
                    update.ratio_error = max(update.ratio_error, float(furthest))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            norm = float(nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.grad is not None], c.gradient_clip
            ))  # fmt: skip
            if not (math.isfinite(norm) and bool(sums.isfinite().all())):
                update.finite = False
                break
            whole += sums
            update.kl = float(sums[SUMS.index("kl")]) / max(decisions, 1)
            if update.kl > c.kl_stop:
                update.early = True
                break
            self.optimizer.step()
            update.steps += 1
            update.norm += norm
            if not go_on:
                break
        self.optimizer.zero_grad(set_to_none=True)
        if update.finite and not warm_up:
            update.kl = self._apart(roll, length)
        self.model.eval()
        update.norm /= max(update.steps, 1)
        return update

    @torch.no_grad()
    def _apart(self, roll: Rollout, length: int, sequences: int = 24) -> float:
        """The KL of what is played now to what was played, estimated on some sequences."""
        nothing, apart, ours = np.zeros_like(roll.value), 0.0, 0
        used = self.minibatches(roll, length)[0][:sequences]
        for first in range(0, len(used), self.config.lanes):
            batch = make_batch(roll, used[first : first + self.config.lanes], length, nothing,
                               nothing, self.model.layout, self.device)  # fmt: skip
            out = self.model.sequence(batch.obs, batch.mask, batch.state, batch.start, None,
                                      batch.lean)  # fmt: skip
            log_ratio = (out.policy.log_prob(batch.action) - batch.log_prob)[batch.ours]
            apart += float((log_ratio.exp() - 1 - log_ratio).sum())
            ours += int(batch.ours.sum())
        return apart / max(ours, 1)

    def _loss(self, batch: Batch, told, warm_up: bool, *, decisions: float, **more):
        out = self.model.sequence(
            batch.obs, batch.mask, batch.state, batch.start, batch.enemy, batch.lean
        )
        if not warm_up:
            return ppo_loss(out, batch, self.config, told, decisions=decisions, **more)
        ours = batch.ours
        error = (ours * (out.value - batch.target).square()).sum()
        with torch.no_grad():  # how freely it moves before it learns
            free, counts = freedom(out.policy.taken(batch.action), ours.flatten())
        sums = torch.zeros(len(SUMS), dtype=torch.float64, device=self.device)
        said = {"decisions": ours.sum(), "value": error.detach()}
        said |= dict(zip(("can", "choices", "plays"), counts, strict=True))
        said |= {f"entropy_{step}": amount for step, amount in free.items()}
        for name, amount in said.items():
            sums[SUMS.index(name)] = amount.double()
        return error / decisions, sums, error.new_zeros(())
