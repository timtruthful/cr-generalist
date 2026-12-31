"""The network: cards by name, units compared and then placed on a map, a memory, and three steps
to an action (docs/adr/0008 to 0013).

Play uses :meth:`Model.step`, one decision at a time. Training uses :meth:`Model.sequence`, whole
stretches of decisions; both run the same code and give the same outputs. The value is worked out
beside the policy: what it reads of the enemy never reaches an action.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .cardtable import CardTable
from .config import ModelConfig
from .encoder import Encoded, Encoder, Slots, Units
from .layout import Layout

State = tuple[Tensor, Tensor]


def mlp(inside: int, hidden: int, outside: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inside, hidden), nn.GELU(), nn.Linear(hidden, outside))


class Cards(nn.Module):
    """One vector per row of the card table: what is learned of its name, its stats encoded, and
    for an evolved or hero form a correction. The learned vectors and the corrections start at
    zero, so a card the training never touches is exactly its stats."""

    def __init__(self, table: CardTable, width: int):
        super().__init__()
        self.names = ["", *sorted({base for base in table.bases if base})]
        """who each learned vector belongs to; the first and the one after the last stand for
        nothing and for a name not known"""
        self.forms = ["", *sorted({form for form in table.corrections if form})]
        name_of = {name: i for i, name in enumerate(self.names)}
        form_of = {name: i for i, name in enumerate(self.forms)}
        features = torch.from_numpy(table.features())
        blank = torch.zeros(1, features.shape[1])
        rows_name = [name_of[base] for base in table.bases] + [len(self.names)]
        rows_form = [form_of[form] for form in table.corrections] + [0]
        self.register_buffer("features", torch.cat([features, blank]), persistent=False)
        self.register_buffer("name", torch.tensor(rows_name), persistent=False)
        self.register_buffer("form", torch.tensor(rows_form), persistent=False)
        self.register_buffer("has_stats", self.features.any(-1), persistent=False)

        self.learned = nn.Embedding(len(self.names) + 1, width, padding_idx=0)
        self.correction = nn.Embedding(len(self.forms), width, padding_idx=0)
        nn.init.zeros_(self.learned.weight)
        nn.init.zeros_(self.correction.weight)
        self.stats = mlp(features.shape[1], 2 * width, width)

    def forward(self) -> tuple[Tensor, Tensor]:
        """The learned part and the stats part of every row's vector; a row is their sum."""
        learned = self.learned(self.name) + self.correction(self.form)
        return learned, self.stats(self.features) * self.has_stats[:, None]

    def draw_hidden(self, sequences: int, probability: float) -> Tensor:
        """For each sequence, the names whose stats are hidden throughout it."""
        shape = (sequences, len(self.names) + 1)
        return torch.rand(shape, device=self.features.device) < probability


@dataclass
class CardVectors:
    """The card table's vectors for one forward pass."""

    cards: Cards
    learned: Tensor
    stats: Tensor
    hidden: Tensor | None
    """(decisions, names), true where a name's stats are hidden"""

    def __call__(self, rows: Tensor) -> Tensor:
        """The vectors of table rows ``(decisions, ...)``."""
        stats = F.embedding(rows, self.stats)
        if self.hidden is not None:
            names = self.cards.name[rows]
            hide = self.hidden.gather(1, names.flatten(1)).view(names.shape)
            stats = stats * ~hide[..., None]
        return F.embedding(rows, self.learned) + stats


class SlotEncoder(nn.Module):
    """A token per card of a list, and one vector for the whole list."""

    def __init__(self, card_width: int, numbers: int, width: int):
        super().__init__()
        self.token = mlp(card_width + numbers, width, width)
        self.norm = nn.LayerNorm(width)
        self.pool = nn.Linear(2 * width, width)

    def forward(self, slots: Slots, vectors: CardVectors) -> tuple[Tensor, Tensor]:
        tokens = self.token(torch.cat([vectors(slots.rows), slots.numbers], -1))
        tokens = self.norm(tokens) * slots.used[..., None]
        count = slots.used.sum(-1, keepdim=True).clamp(min=1)
        pooled = torch.cat([tokens.sum(-2) / count, tokens.amax(-2)], -1)
        return tokens, self.pool(pooled)


class UnitLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        width, self.heads = config.unit_width, config.unit_heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.bias = nn.Linear(config.pair_width, self.heads)
        self.out = nn.Linear(width, width)
        self.feed = nn.Sequential(nn.LayerNorm(width), mlp(width, 4 * width, width))

    def forward(self, x: Tensor, pairs: Tensor, blocked: Tensor) -> Tensor:
        batch, count, width = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(batch, count, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        )
        bias = self.bias(pairs).permute(0, 3, 1, 2).to(q.dtype)
        bias = bias.masked_fill(blocked[:, None, None], float("-inf"))
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(mixed.transpose(1, 2).reshape(batch, count, width))
        return x + self.feed(x)


class UnitReader(nn.Module):
    """Attention over the units, given how far apart each two are and who targets whom."""

    def __init__(self, config: ModelConfig, numbers: int, situation: int, buffs: int):
        super().__init__()
        width = config.unit_width
        self.unit = mlp(config.card_width + numbers, width, width)
        self.buffs = nn.Embedding(buffs + 1, width, padding_idx=0)
        nn.init.zeros_(self.buffs.weight)
        self.whole = nn.Linear(situation, width)  # a token for the whole board
        self.pairs = nn.Sequential(mlp(8, 2 * config.pair_width, config.pair_width), nn.GELU())
        self.layers = nn.ModuleList(UnitLayer(config) for _ in range(config.unit_layers))
        self.norm = nn.LayerNorm(width)

    @staticmethod
    def relations(units: Units) -> Tensor:
        """(decisions, 1 + units, 1 + units, 8); the board's own token is the first."""
        away = units.place[:, None] - units.place[:, :, None]  # from each unit to each other
        far = away.norm(dim=-1)
        count = units.target.shape[1]
        targets = units.target[..., None] == torch.arange(count, device=far.device)
        both = units.used[:, :, None] & units.used[:, None]
        pairs = torch.stack(
            [
                away[..., 0] / 8,
                away[..., 1] / 8,
                far / 8,
                torch.exp(-far / 2),
                torch.exp(-far / 6),
                targets.float(),
                targets.transpose(1, 2).float(),
                torch.ones_like(far),
            ],
            -1,
        )
        return F.pad(pairs * both[..., None], (0, 0, 1, 0, 1, 0))

    def forward(self, units: Units, vectors: CardVectors, situation: Tensor):
        tokens = self.unit(torch.cat([vectors(units.rows), units.numbers], -1))
        tokens = tokens + self.buffs(units.buffs).sum(-2)
        x = torch.cat([self.whole(situation)[:, None], tokens], 1)
        blocked = F.pad(~units.used, (1, 0), value=False)
        pairs = self.pairs(self.relations(units))
        for layer in self.layers:
            x = layer(x, pairs, blocked)
        x = self.norm(x)
        return x[:, 1:] * units.used[..., None], x[:, 0]


class MapBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, channels), nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels), nn.GELU(), nn.Conv2d(channels, channels, 3, padding=1),
        )  # fmt: skip

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class MapReader(nn.Module):
    """Each unit's vector added to the tile it stands on, then convolutions over the map."""

    def __init__(self, config: ModelConfig, layout: Layout):
        super().__init__()
        self.rows, self.cols = layout.rows, layout.cols
        channels = config.map_channels
        # No bias: it would add up over the empty rows, which are as many as the batch needs.
        self.place = nn.Linear(config.unit_width, channels, bias=False)
        self.whole = nn.Linear(config.unit_width, channels)
        self.ground = nn.Parameter(torch.randn(channels, self.rows, self.cols) * 0.02)
        self.blocks = nn.Sequential(*(MapBlock(channels) for _ in range(config.map_blocks)))
        self.group = 128
        """how many maps go through the convolutions at a time. For 256 at once cuDNN takes another
        way to the gradient, which on a GTX 1650 is five times slower for each map"""

    def forward(self, tokens: Tensor, whole: Tensor, tiles: Tensor) -> Tensor:
        values = self.place(tokens)
        field = values.new_zeros(len(values), self.rows * self.cols, values.shape[-1])
        field = field.scatter_add(1, tiles[..., None].expand_as(values), values)
        field = field.transpose(1, 2).unflatten(2, (self.rows, self.cols))
        field = field + self.ground + self.whole(whole)[..., None, None]
        if len(field) <= self.group:
            return self.blocks(field)
        return torch.cat([self.blocks(part) for part in field.split(self.group)])


@dataclass
class Taken:
    """The log-probabilities of a batch of actions, whole and step by step."""

    log_prob: Tensor
    """(decisions,), of the whole action; -inf for a closed one"""
    act: Tensor
    """(decisions, 2), of waiting and acting, with the lean"""
    plain: Tensor
    """the same without it"""
    option: Tensor
    """(decisions, options), of the cards and abilities given acting"""
    where: Tensor
    """the decisions that played a card"""
    tiles: Tensor | None
    """(those, tiles), for the card each played; None if none did"""


@dataclass
class Policy:
    """The chances of every action for a batch of decisions, in three steps."""

    model: Model
    context: Tensor
    options: Tensor
    field: Tensor
    act_logits: Tensor
    option_logits: Tensor
    mask: Tensor
    """(decisions, actions), crforge's own mask"""
    shape: torch.Size
    """what the decisions' leading axes were"""
    lean: Tensor | None = None
    """(decisions,), added to the act step's logit: above 0 towards acting, below towards waiting"""

    @property
    def _open_options(self) -> Tensor:
        la = self.model.layout
        plays = self.mask[:, 1 : la.first_ability].unflatten(1, (la.hand_slots, la.tiles))
        return torch.cat([plays.any(-1), self.mask[:, la.first_ability :]], -1)

    def step_log_probabilities(self, lean: bool = True) -> tuple[Tensor, Tensor]:
        """Of waiting and acting (decisions, 2), and of the cards and abilities given acting."""
        can_act = self._open_options
        logits = self.act_logits.float()
        if lean and self.lean is not None:
            logits = logits + self.lean
        act = torch.stack([-logits, logits], -1) / 2
        act = torch.stack([act[:, 0], act[:, 1].masked_fill(~can_act.any(-1), -torch.inf)], -1)
        return F.log_softmax(act, -1), masked_log_softmax(self.option_logits, can_act)

    def tile_log_probabilities(self, option: Tensor, where: Tensor | None = None) -> Tensor:
        """Of the tiles for the card chosen in each decision (of a part ``where`` of them)."""
        la = self.model.layout
        take = slice(None) if where is None else where
        logits = self.model.tile_logits(
            self.context[take], self.options[take], self.field[take], option
        )
        plays = self.mask[take][:, 1 : la.first_ability].unflatten(1, (la.hand_slots, la.tiles))
        open_tiles = plays[torch.arange(len(option), device=option.device), option]
        return masked_log_softmax(logits, open_tiles)

    def taken(self, actions: Tensor) -> Taken:
        """How likely each step of some crforge actions was, one action per decision."""
        la = self.model.layout
        actions = actions.reshape(-1).long()
        act, option = self.step_log_probabilities()
        plain = act if self.lean is None else self.step_log_probabilities(lean=False)[0]
        acts, plays = actions > 0, (actions > 0) & (actions < la.first_ability)
        slot = torch.where(plays, (actions - 1) // la.tiles, 0)
        slot = torch.where(actions >= la.first_ability,
                           la.hand_slots + actions - la.first_ability, slot)  # fmt: skip
        chosen = act.gather(1, acts.long()[:, None])[:, 0]
        chosen = chosen + torch.where(acts, option.gather(1, slot[:, None])[:, 0], 0.0)
        where = plays.nonzero()[:, 0]
        tiles = None
        if len(where):  # most decisions wait: the tiles are worked out only where one is chosen
            tile = (actions[where] - 1) % la.tiles
            tiles = self.tile_log_probabilities(slot[where], where)
            chosen = chosen.index_add(0, where, tiles.gather(1, tile[:, None])[:, 0])
        return Taken(chosen, act, plain, option, where, tiles)

    def log_prob(self, actions: Tensor) -> Tensor:
        """The log-probability of crforge actions, one per decision; -inf for a closed one."""
        return self.taken(actions).log_prob.view(self.shape)

    def choose(self, greedy: bool = False, generator=None) -> tuple[Tensor, Tensor]:
        """An action for each decision, and its log-probability. ``greedy`` takes the likeliest
        choice at each of the three steps."""
        la = self.model.layout

        def pick(log_p: Tensor) -> Tensor:
            if greedy:
                return log_p.argmax(-1)
            return torch.multinomial(log_p.exp(), 1, generator=generator)[:, 0]

        act, option = self.step_log_probabilities()
        acts = pick(act)
        actions = torch.zeros_like(acts)
        log_p = act.gather(1, acts[:, None])[:, 0]
        moving = acts.nonzero()[:, 0]
        if len(moving):
            slot = pick(option[moving])
            log_p = log_p.index_add(0, moving, option[moving, slot])
            actions[moving] = la.first_ability + slot - la.hand_slots
            card = slot < la.hand_slots
            where, slot = moving[card], slot[card]
            if len(where):
                tiles = self.tile_log_probabilities(slot, where)
                tile = pick(tiles)
                log_p = log_p.index_add(0, where, tiles.gather(1, tile[:, None])[:, 0])
                actions[where] = 1 + slot * la.tiles + tile
        return actions.view(self.shape), log_p.view(self.shape)


def masked_log_softmax(logits: Tensor, open_: Tensor) -> Tensor:
    """Log-probabilities over the open entries, -inf elsewhere (everywhere if none is open)."""
    logits = logits.float()
    low = torch.finfo(logits.dtype).min
    log_p = F.log_softmax(torch.where(open_, logits, low), -1)
    return torch.where(open_, log_p, -torch.inf)


@dataclass
class Output:
    policy: Policy
    value: Tensor | None
    """(...), only where the enemy seat's observation was given"""
    state: State


class Model(nn.Module):
    def __init__(self, config: ModelConfig, layout: Layout, table: CardTable):
        super().__init__()
        self.config, self.layout = config, layout
        self.read_slice = 0
        """to train in less memory still: how many decisions are read at a time, forgetting what the
        backward pass needs and working it out again there; 0 keeps it all"""
        self.unit_group = 64
        """how many decisions' units are compared at a time, those with a like number of units
        together: comparing takes memory by the square of the most units in a group, and one full
        board would make every decision of a large batch as expensive as itself"""
        self.encoder = Encoder(layout, table)
        self.cards = Cards(table, config.card_width)
        self.buff_names = list(layout.buff_names)
        c, widths = config, self.encoder.widths

        def slots(name: str) -> SlotEncoder:
            return SlotEncoder(c.card_width, widths[name], c.slot_width)

        self.lists = nn.ModuleDict(
            {
                name: slots(name)
                for name in ("hand", "queue", "deck", "enemy_cards", "enemy_plays", "pending",
                             "abilities")
            }
        )  # fmt: skip
        self.board_note = nn.Linear(widths["situation"] + c.slot_width, c.slot_width)
        self.units = UnitReader(c, widths["units"], c.slot_width, len(self.buff_names))
        self.map = MapReader(c, layout)

        present = widths["situation"] + c.slot_width * len(self.lists) + 3 * c.unit_width
        present += 2 * c.map_channels * c.map_summary
        self.present = nn.Sequential(
            nn.Linear(present, c.state_width), nn.GELU(), nn.LayerNorm(c.state_width)
        )
        self.memory = nn.LSTM(c.state_width, c.memory_width, batch_first=True)
        # The present goes round the memory as well, straight to the action steps.
        self.join = nn.Sequential(
            nn.Linear(c.memory_width + c.state_width, c.state_width),
            nn.GELU(),
            nn.LayerNorm(c.state_width),
        )
        self.act = mlp(c.state_width, c.head_width, 1)
        self.option = mlp(c.state_width + c.slot_width, c.head_width, 1)
        self.tile_note = mlp(c.state_width + c.slot_width, c.head_width, 2 * c.map_channels)
        self.tile_body = nn.Sequential(
            nn.GELU(), nn.Conv2d(c.map_channels, c.map_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(c.map_channels, 1, 1),
        )  # fmt: skip
        self.tile_norm = nn.GroupNorm(8, c.map_channels)

        # The value has its own reading of the enemy's hand, which nothing else uses.
        hidden = self.encoder.hidden_width
        self.enemy_hand = SlotEncoder(c.card_width, hidden, c.slot_width)
        self.value = mlp(c.state_width + c.slot_width + 2, c.value_width, 1)
        for head in (self.act[-1], self.option[-1], self.tile_body[-1], self.value[-1]):
            nn.init.normal_(head.weight, std=0.01)  # start close to even chances
            nn.init.zeros_(head.bias)

    # -- running it ----------------------------------------------------------------------------

    def initial_state(self, batch: int, device=None) -> State:
        device = device or self.map.ground.device
        zero = torch.zeros(1, batch, self.config.memory_width, device=device)
        return zero, zero.clone()

    def step(
        self,
        obs: Tensor,
        mask: Tensor,
        state: State,
        start: Tensor | None = None,
        enemy_obs: Tensor | None = None,
        lean: Tensor | None = None,
    ) -> Output:
        """One decision of each of a batch of battles: ``obs`` (batch, seat_ints), ``mask``
        (batch, actions). ``start`` marks battles whose episode begins with this decision; their
        state is forgotten first. ``lean`` is each battle's, see :class:`Policy`."""
        out = self.sequence(
            obs[:, None],
            mask[:, None],
            state,
            None if start is None else start[:, None],
            None if enemy_obs is None else enemy_obs[:, None],
            None if lean is None else lean[:, None],
        )
        out.policy.shape = out.policy.shape[:1]
        return Output(out.policy, None if out.value is None else out.value[:, 0], out.state)

    def sequence(
        self,
        obs: Tensor,
        mask: Tensor,
        state: State | None = None,
        start: Tensor | None = None,
        enemy_obs: Tensor | None = None,
        lean: Tensor | None = None,
    ) -> Output:
        """A stretch of decisions of each battle: ``obs`` (batch, time, seat_ints), ``mask``
        (batch, time, actions), ``start`` (batch, time), true at an episode's first decision.
        ``enemy_obs`` is the other seat's observations, for the value alone; their header is
        enough. ``lean`` is (batch, time)."""
        batch, time = obs.shape[:2]
        state = self.initial_state(batch, obs.device) if state is None else state
        vectors = self._vectors(batch, time)
        seen = self.encoder(obs.flatten(0, 1))
        present, options, field = self._read_in_slices(seen, vectors)
        memory, state = self._remember(present.unflatten(0, (batch, time)), state, start)
        context = self.join(torch.cat([memory.flatten(0, 1), present], -1))

        policy = Policy(
            model=self,
            context=context,
            options=options,
            field=field,
            act_logits=self.act(context)[:, 0],
            option_logits=self.option(
                torch.cat([context[:, None].expand(-1, options.shape[1], -1), options], -1)
            )[..., 0],
            mask=mask.flatten(0, 1).bool(),
            shape=obs.shape[:2],
            lean=None if lean is None else lean.flatten(),
        )
        value = None
        if enemy_obs is not None:
            slots, elixir = self.encoder.hidden(enemy_obs.flatten(0, 1))
            hand = self.enemy_hand(slots, vectors)[1]
            value = self.value(torch.cat([context, hand, elixir], -1)).float().view(batch, time)
        return Output(policy, value, state)

    def _vectors(self, batch: int, time: int) -> CardVectors:
        hidden = None
        if self.training and self.config.stat_hide_probability > 0:
            hidden = self.cards.draw_hidden(batch, self.config.stat_hide_probability)
            hidden = hidden.repeat_interleave(time, 0)
        return CardVectors(self.cards, *self.cards(), hidden)

    def _read_in_slices(self, seen: Encoded, vectors: CardVectors):
        count, size = len(seen.situation), self.read_slice
        if not size or count <= size or not torch.is_grad_enabled():
            return self._read(seen, vectors)

        def read(part: slice):
            hidden = None if vectors.hidden is None else vectors.hidden[part]
            return self._read(seen.index(part), replace(vectors, hidden=hidden))

        parts = [
            checkpoint(read, slice(first, first + size), use_reentrant=False)
            for first in range(0, count, size)
        ]
        return tuple(torch.cat(part) for part in zip(*parts, strict=True))

    def _read(self, seen: Encoded, vectors: CardVectors) -> tuple[Tensor, Tensor, Tensor]:
        """The present situation, a token per card and ability to choose from, and the map."""
        read = {name: part(getattr(seen, name), vectors) for name, part in self.lists.items()}
        note = self.board_note(torch.cat([seen.situation, read["hand"][1]], -1))
        tokens, whole = self._compare(seen.units, vectors, note)
        field = self.map(tokens, whole, seen.units.tile)
        count = seen.units.used.sum(-1, keepdim=True).clamp(min=1)
        parts = [seen.situation, *(pooled for _, pooled in read.values()), whole]
        # The largest over the units there are: how many empty rows follow depends on the batch.
        used = seen.units.used[..., None]
        most = torch.where(used, tokens, torch.finfo(tokens.dtype).min).amax(1)
        parts += [tokens.sum(1) / count, most * used.any(1)]
        if self.config.map_summary:
            parts += [field.mean((2, 3)), field.amax((2, 3))]
        options = torch.cat([read["hand"][0], read["abilities"][0]], 1)
        return self.present(torch.cat(parts, -1)), options, field

    def _compare(self, units: Units, vectors: CardVectors, note: Tensor) -> tuple[Tensor, Tensor]:
        """What :class:`UnitReader` makes of the units, in groups."""
        batch, most = units.used.shape
        if batch <= self.unit_group:
            return self.units(units, vectors, note)
        counts, order = units.used.sum(-1).sort(stable=True)
        groups = order.split(self.unit_group)
        fullest = torch.stack([part[-1] for part in counts.split(self.unit_group)]).tolist()
        tokens, wholes = [], []
        for where, count in zip(groups, fullest, strict=True):
            count = max(count, 1)
            part = Units(*(getattr(units, f.name)[where][:, :count] for f in fields(units)))
            hidden = None if vectors.hidden is None else vectors.hidden[where]
            read, whole = self.units(part, replace(vectors, hidden=hidden), note[where])
            tokens.append(F.pad(read, (0, 0, 0, most - count)))
            wholes.append(whole)
        back = order.argsort()
        return torch.cat(tokens)[back], torch.cat(wholes)[back]

    def _remember(self, x: Tensor, state: State, start: Tensor | None) -> tuple[Tensor, State]:
        """Runs the memory, emptied for each battle where one of its episodes starts."""
        if start is None or not start.any():
            return self.memory(x, state)
        start = start.bool()
        cuts = start.any(0).nonzero()[:, 0].tolist()
        out = []
        for first, last in zip([0, *cuts], [*cuts, x.shape[1]], strict=True):
            if first == last:
                continue
            keep = ~start[:, first][None, :, None]
            part, state = self.memory(x[:, first:last], (state[0] * keep, state[1] * keep))
            out.append(part)
        return torch.cat(out, 1), state

    def tile_logits(self, context: Tensor, options: Tensor, field: Tensor, option: Tensor):
        """(decisions, tiles) for the card chosen in each decision, from the whole map."""
        chosen = options[torch.arange(len(option), device=option.device), option]
        scale, shift = self.tile_note(torch.cat([context, chosen], -1)).chunk(2, -1)
        shaped = self.tile_norm(field) * (1 + scale[..., None, None]) + shift[..., None, None]
        return self.tile_body(shaped).flatten(1)

    # -- weights -------------------------------------------------------------------------------

    def parameter_counts(self) -> dict[str, int]:
        parts = {n: sum(p.numel() for p in m.parameters()) for n, m in self.named_children()}
        return {**{n: count for n, count in parts.items() if count}, "total": sum(parts.values())}

    def save(self, path: str | Path) -> None:
        """Writes the weights with the names they belong to."""
        torch.save(
            {
                "config": asdict(self.config),
                "names": self.cards.names,
                "forms": self.cards.forms,
                "buffs": self.buff_names,
                "weights": self.state_dict(),
            },
            path,
        )

    @staticmethod
    def load(path: str | Path, layout: Layout, table: CardTable) -> Model:
        """Reads weights for any data version: each learned vector goes to its name, wherever the
        new table has it, and a name the weights never knew starts at zero."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = Model(ModelConfig(**saved["config"]), layout, table)
        weights = saved["weights"]
        for key, old, new, extra in (
            ("cards.learned.weight", saved["names"], model.cards.names, 1),
            ("cards.correction.weight", saved["forms"], model.cards.forms, 0),
            ("units.buffs.weight", ["", *saved["buffs"]], ["", *model.buff_names], 0),
        ):
            place = {name: i for i, name in enumerate(old)}
            moved = model.state_dict()[key].clone()
            for i, name in enumerate(new):
                if name in place:
                    moved[i] = weights[key][place[name]]
            if extra:  # the name not known comes last
                moved[-1] = weights[key][-1]
            weights[key] = moved
        model.load_state_dict(weights)
        return model
