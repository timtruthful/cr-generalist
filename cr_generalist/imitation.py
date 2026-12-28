"""The loss for copying a teacher, one part for each step of a move (docs/adr/0011).

The chance the network gives a teacher's move is that of acting, times that of the card or ability
given acting, times that of the tile given the card. So its cross-entropy is the sum of three:

- act or wait, on every decision where anything but waiting is open;
- which card or ability, on the decisions where the teacher acts, or where its own probabilities
  are saved, on all of them by its chance of acting;
- which tile, on the decisions where it plays a card (its probabilities are saved for that card).

Each is summed and divided by the number of decisions, which is the plain likelihood of the whole
move. Most decisions are waits, so the sums are reported apart, each over its own decisions, with
measures that a network which always waits fails.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .loader import Batch
from .model import Output

_SUMS = (
    "decisions",  # all, unweighted
    "closed",  # moves the mask closes, unweighted; nothing is learned from them
    "can", "act_ce", "act_floor", "act_teacher", "act_model",
    "acts", "act_on_acts", "act_on_waits", "said_act", "said_act_right",
    "options", "option_ce", "option_floor", "option_right",
    "tiles", "tile_ce", "tile_floor", "tile_right", "tile_near",
    "values", "value_error", "value_right", "value_decided",
)  # fmt: skip
GAME_SUMS = ("decisions", "can", "act_ce", "option_ce", "tile_ce")
"""of the sums, those that can be had for each game apart"""


@dataclass(frozen=True)
class LossWeights:
    option: float = 1.0
    tile: float = 1.0
    value: float = 0.1
    """of the squared error of the value on the game's result; 0 leaves the value out"""


def _entropy(target: Tensor) -> Tensor:
    return -torch.xlogy(target, target).sum(-1)


def _share(probabilities: Tensor, open_: Tensor) -> tuple[Tensor, Tensor]:
    """Saved probabilities over what is open, adding up to one, and whether there are any."""
    kept = probabilities.float() * open_
    total = kept.sum(-1, keepdim=True)
    return kept / total.clamp(min=1e-6), total[..., 0] > 1e-3


def imitation_loss(
    out: Output, batch: Batch, weights: LossWeights, by_game: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """The summed loss of a batch, each decision times its seat's weight
    (:func:`~cr_generalist.loader.balance`), and the sums
    :func:`report` makes numbers of. The caller divides by the number of decisions. To ``by_game``,
    a row for each of the lanes' games, each game's own :data:`GAME_SUMS` are added."""
    policy, la = out.policy, out.policy.model.layout
    action, full, valid = batch.action.flatten(), batch.full.flatten(), batch.valid.flatten()
    weight = batch.weight.flatten()
    act, option = policy.step_log_probabilities()

    acts = action > 0
    plays = acts & (action < la.first_ability)
    slot = torch.where(plays, (action - 1) // la.tiles, 0)
    slot = torch.where(action >= la.first_ability, la.hand_slots + action - la.first_ability, slot)
    was_open = policy.mask.gather(1, action[:, None])[:, 0]
    closed = valid & acts & ~was_open
    good = valid & ~closed
    can = good & act[:, 1].isfinite()

    # Act or wait.
    chance = torch.where(full, batch.p_act.flatten().float().clamp(0, 1), acts.float())
    target = torch.stack([1 - chance, chance], -1)
    act_ce = -(target * torch.where(can[:, None], act, 0.0)).sum(-1)
    on_can, on_acts = weight * can, weight * (good & acts)

    # Which card or ability.
    open_options = option.isfinite()
    saved, usable = _share(batch.p_option.flatten(0, 1), open_options)
    from_saved = full & usable
    played = torch.nn.functional.one_hot(slot, la.options).float()
    target_option = torch.where(from_saved[:, None], saved, played)
    on_option = weight * can * torch.where(from_saved, chance, acts.float())
    option_ce = -(target_option * torch.where(open_options, option, 0.0)).sum(-1)
    option_ce = torch.where(on_option > 0, option_ce, 0.0)

    # Which tile. Worked out only where a card is played.
    where = (good & plays).nonzero()[:, 0]
    nothing = act.new_zeros(())
    tile_sums = [nothing] * 5
    if len(where):
        tiles = policy.tile_log_probabilities(slot[where], where)
        open_tiles = tiles.isfinite()
        saved, usable = _share(batch.p_tile.flatten(0, 1)[where], open_tiles)
        tile = (action[where] - 1) % la.tiles
        played = torch.nn.functional.one_hot(tile, la.tiles).float()
        target_tile = torch.where((full[where] & usable)[:, None], saved, played)
        tile_ce = -(target_tile * torch.where(open_tiles, tiles, 0.0)).sum(-1)
        w, best = weight[where], tiles.argmax(-1)
        off = torch.maximum(
            (best % la.cols - tile % la.cols).abs(), (best // la.cols - tile // la.cols).abs()
        )
        tile_sums = [
            w.sum(), (w * tile_ce).sum(), (w * _entropy(target_tile)).sum(),
            (w * (off == 0)).sum(), (w * (off <= 1)).sum(),
        ]  # fmt: skip
        if by_game is not None:
            of_tile = by_game[:, GAME_SUMS.index("tile_ce")]
            of_tile.index_add_(0, batch.game.flatten()[where], (w * tile_ce).detach().double())
    if by_game is not None:
        rest = [valid, on_can, on_can * act_ce, on_option * option_ce]
        rest = torch.stack([part.detach().double() for part in rest], -1)
        by_game[:, : rest.shape[-1]].index_add_(0, batch.game.flatten(), rest)

    act_sum, option_sum = (on_can * act_ce).sum(), (on_option * option_ce).sum()
    loss = act_sum + weights.option * option_sum + weights.tile * tile_sums[1]

    value_sums = [nothing] * 4
    if out.value is not None:
        outcome = batch.outcome.flatten()
        known = valid & outcome.isfinite()
        outcome, value = torch.where(known, outcome, 0.0), out.value.flatten()
        error = (weight * known * (value - outcome).square()).sum()
        loss = loss + weights.value * error
        decided = weight * known * (outcome != 0)
        right = (decided * (value * outcome > 0)).sum()
        value_sums = [(weight * known).sum(), error, right, decided.sum()]

    said, p_act = act[:, 1] > act[:, 0], act[:, 1].exp()
    sums = [
        valid.sum(), closed.sum(),
        on_can.sum(), act_sum, (on_can * _entropy(target)).sum(), (on_can * chance).sum(),
        (on_can * p_act).sum(),
        on_acts.sum(), (on_acts * p_act).sum(), (on_can * ~acts * p_act).sum(),
        (on_can * said).sum(), (on_acts * said).sum(),
        on_option.sum(), option_sum, (on_option * _entropy(target_option)).sum(),
        (on_acts * (option.argmax(-1) == slot)).sum(),
        *tile_sums, *value_sums,
    ]  # fmt: skip
    return loss, torch.stack([torch.as_tensor(s, device=loss.device).detach().double()
                              for s in sums])  # fmt: skip


def no_sums(device=None) -> Tensor:
    return torch.zeros(len(_SUMS), dtype=torch.float64, device=device)


def report(sums: Tensor) -> dict[str, float]:
    """Numbers for people. Losses are in nats; ``*_floor`` is the teacher's own uncertainty, which
    is what a perfect copy would score.

    - ``loss``: the three steps together for each decision where acting is possible, the one number
      to compare networks by. The value is not in it, nor are the loss's own weights of the steps
    - ``act_learned``: how far the act-or-wait loss got from that of a network that only knows how
      often the teacher acts (0) to a perfect copy's (1); below 0 for one that always waits
    - ``act_rate``: how often the network would act over how often the teacher does
    - ``p_act_on_acts``, ``p_act_on_waits``: its mean chance of acting where the teacher did, and
      where it could have but waited
    - ``act_recall``, ``act_precision``: taking the likelier of the two, how many of the teacher's
      moves it would have made, and how many of its own moves the teacher made
    - ``option_accuracy``, ``tile_accuracy``, ``tile_near``: on the teacher's moves, how often its
      likeliest card or ability, tile (given the card) and tile within one is the teacher's
    """
    s = dict(zip(_SUMS, sums.tolist(), strict=True))

    def over(part: str, whole: str) -> float:
        return s[part] / s[whole] if s[whole] else math.nan

    rate = over("act_teacher", "can")
    base = 0.0 if not 0 < rate < 1 else -rate * math.log(rate) - (1 - rate) * math.log(1 - rate)
    act, floor = over("act_ce", "can"), over("act_floor", "can")
    steps = "act", "option", "tile"
    return {
        "decisions": s["decisions"],
        "closed": s["closed"],
        "loss": sum(over(f"{step}_ce", "can") for step in steps),
        "loss_floor": sum(over(f"{step}_floor", "can") for step in steps),
        "act_loss": act,
        "act_floor": floor,
        "act_learned": (base - act) / (base - floor) if base - floor > 1e-9 else math.nan,
        "act_rate": over("act_model", "act_teacher"),
        "p_act_on_acts": over("act_on_acts", "acts"),
        "p_act_on_waits": s["act_on_waits"] / w if (w := s["can"] - s["acts"]) > 0 else math.nan,
        "act_recall": over("said_act_right", "acts"),
        "act_precision": over("said_act_right", "said_act"),
        "option_loss": over("option_ce", "options"),
        "option_floor": over("option_floor", "options"),
        "option_accuracy": over("option_right", "acts"),
        "tile_loss": over("tile_ce", "tiles"),
        "tile_floor": over("tile_floor", "tiles"),
        "tile_accuracy": over("tile_right", "tiles"),
        "tile_near": over("tile_near", "tiles"),
        "value_loss": over("value_error", "values"),
        "value_accuracy": over("value_right", "value_decided"),
    }
