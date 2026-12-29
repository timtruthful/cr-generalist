"""Our network as a :class:`~cr_generalist.teachers.Teacher`, so that it plays in the generator's
battles like any bot: a config entry opens it with ``open = "cr_generalist.player:make"``.

It is shown what training showed it: the seat's own observation and mask, and the memory carried
from the game's first decision on.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .cardtable import CardTable
from .layout import Layout
from .model import Model, Policy
from .teachers import Assignment, Choice, PublicFields, Teacher, View


def at_temperature(log_p: Tensor, temperature: float) -> np.ndarray:
    """The chances at a temperature: 0 puts all on the likeliest, 1 changes nothing. A row with
    nothing open is 0 everywhere."""
    log_p = log_p.double()
    if temperature == 0:
        p = torch.zeros_like(log_p).scatter_(-1, log_p.argmax(-1, keepdim=True), 1.0)
        p = p * log_p.isfinite()
    else:
        p = torch.softmax(log_p / temperature, -1).nan_to_num(0.0)
    return p.cpu().numpy()


class NetworkPlayer(Teacher):
    """``temperature`` is that of the card and the tile, ``act_temperature`` that of acting or
    waiting. With both at 0 it always takes the likeliest step."""

    gives_probabilities = True

    def __init__(
        self,
        weights: str | Path,
        table: CardTable,
        temperature: float = 1.0,
        act_temperature: float = 1.0,
        device: str = "cpu",
        threads: int | None = None,
    ):
        if min(temperature, act_temperature) < 0:
            raise ValueError("a temperature is at least 0")
        self.weights, self.table, self.device, self.threads = weights, table, device, threads
        self.temperature, self.act_temperature = temperature, act_temperature

    def bind(self, view: View, registry: PublicFields | None) -> None:
        super().bind(view, registry)
        if self.threads:
            torch.set_num_threads(self.threads)
        self.model = Model.load(self.weights, Layout(view.metadata), self.table)
        self.model.to(self.device).eval()
        # A memory for each battle and seat, and whether its game is about to begin.
        self.state = self.model.initial_state(2 * view.count)
        self.start = torch.ones(2 * view.count, dtype=torch.bool, device=self.device)

    def begin(self, battle: int, seat: int, assignment: Assignment) -> None:
        self.start[2 * battle + seat] = True

    @torch.inference_mode()
    def look(self, battles: np.ndarray, seats: np.ndarray) -> Policy:
        """The network's own chances for these decisions, which its memory then holds."""
        rows = torch.as_tensor(2 * np.asarray(battles) + np.asarray(seats), device=self.device)
        out = self.model.step(
            torch.from_numpy(self.view.observations[battles, seats]).to(self.device),
            torch.from_numpy(self.view.masks[battles, seats]).to(self.device),
            tuple(part[:, rows] for part in self.state),
            self.start[rows],
        )
        for kept, new in zip(self.state, out.state, strict=True):
            kept[:, rows] = new
        self.start[rows] = False
        return out.policy

    @torch.inference_mode()
    def probabilities(self, battles: np.ndarray, seats: np.ndarray) -> Choice:
        policy = self.look(battles, seats)
        act, option = policy.step_log_probabilities()

        @torch.inference_mode()
        def tile(row: int, card: int) -> np.ndarray:
            one = torch.tensor([card], device=self.device), torch.tensor([row], device=self.device)
            return at_temperature(policy.tile_log_probabilities(*one), self.temperature)[0]

        return Choice(
            at_temperature(act, self.act_temperature)[:, 1],
            at_temperature(option, self.temperature),
            tile,
        )


def make(
    weights: str, temperature: float, card_table: str | None = None, **settings
) -> NetworkPlayer:
    """Opens saved weights; the card table is the one ``CARD_TABLE`` names unless told."""
    path = card_table or os.environ.get("CARD_TABLE")
    if not path:
        raise ValueError("no card table: set CARD_TABLE")
    return NetworkPlayer(weights, CardTable.load(path), temperature, **settings)
