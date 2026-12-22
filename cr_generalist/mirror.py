"""Left-right mirroring of recorded games, done as they are loaded.

A mirrored game is the same game seen in a looking glass: every x becomes the arena's width less
x, the left and right towers change places, and so do the tiles of the masks and the actions. Use
one draw for a whole game: a game mirrored halfway would jump.

Tiles need care in one case. A building an even number of tiles wide (the Tesla, the Goblin Drill)
stands on a corner of the tile it is dropped at, and it is the arena's corner of lowest x whichever
seat plays. So the tile that gives the mirrored place is not the mirrored tile but its neighbour,
to the left in seat 0's frame and to the right in seat 1's. Which card a slot holds is read from
the observation, so masks and actions are mirrored together with it.
"""

from __future__ import annotations

import numpy as np

from .cardtable import FORMS, CardTable
from .layout import Layout


class Mirror:
    def __init__(self, layout: Layout, table: CardTable):
        self.layout = la = layout
        h = la.header
        self._pending = np.array(h["pending_x"]), np.array(h["pending_card"])
        self._plays = np.array(h["enemy_play_x"]), np.array(h["enemy_play_flags"])
        self._hand = np.array(h["hand_card"]), np.array(h["hand_form"])
        swaps = [
            (f"{side}_left_{what}", f"{side}_right_{what}")
            for side in ("own", "enemy")
            for what in ("hp", "max_hp")
        ]
        self._left = np.array([la.one(left) for left, _ in swaps])
        self._right = np.array([la.one(right) for _, right in swaps])

        cols = np.arange(la.cols)
        centre = la.cols - 1 - cols
        # The column with no mirrored corner keeps its place: no building can stand there.
        lower = np.where(cols < la.cols - 1, la.cols - 2 - cols, cols)
        upper = np.where(cols > 0, la.cols - cols, cols)
        rows = np.arange(la.rows)[:, None] * la.cols
        self._tiles = np.stack([(rows + c).reshape(-1) for c in (centre, lower, upper)])
        """where each tile goes: a tile's centre, and a corner in seat 0's and in seat 1's frame"""
        self._corner = np.zeros((len(la.vocabulary) + 1, len(FORMS)), bool)  # last row: unknown
        for i, name in enumerate(la.vocabulary):
            for form in range(len(FORMS)):
                self._corner[i, form] = table.corner[table.form_row(name, form)]

    def observations(self, observations: np.ndarray) -> np.ndarray:
        """Mirrored copies of seat observations, ``(..., seat_ints)``; or of their first part, the
        header and as many entity rows as were kept (at least those in use, or none at all)."""
        la = self.layout
        out = np.array(observations)
        x, card = self._pending
        out[..., x] = np.where(out[..., card] != -1, la.width - out[..., x], out[..., x])
        x, flags = self._plays
        shown = (out[..., flags] & la.play_flags["point_shown"]) != 0
        out[..., x] = np.where(shown, la.width - out[..., x], out[..., x])
        both = np.concatenate([self._left, self._right])
        out[..., both] = out[..., np.concatenate([self._right, self._left])]

        kept = (out.shape[-1] - la.header_ints) // la.entity_ints
        count = out[..., la.one("entity_count")]
        rows = out[..., la.header_ints :].reshape(*out.shape[:-1], kept, la.entity_ints)
        used = np.arange(kept) < count[..., None]
        e = la.entity
        rows[..., e["x"]] = np.where(used, la.width - rows[..., e["x"]], rows[..., e["x"]])
        rows[..., e["dx"]] = -rows[..., e["dx"]]
        target = used & (rows[..., e["target"]] != -1)
        rows[..., e["target_x"]] = np.where(
            target, la.width - rows[..., e["target_x"]], rows[..., e["target_x"]]
        )
        # An aim nobody is shown reads -1, -1; what is no projectile has none.
        hidden = (rows[..., e["aim_x"]] == -1) & (rows[..., e["aim_y"]] == -1)
        aimed = used & (rows[..., e["kind"]] == la.kinds["projectile"]) & ~hidden
        rows[..., e["aim_x"]] = np.where(
            aimed, la.width - rows[..., e["aim_x"]], rows[..., e["aim_x"]]
        )
        out[..., la.header_ints :] = rows.reshape(*out.shape[:-1], kept * la.entity_ints)
        return out

    def action_map(self, observations: np.ndarray) -> np.ndarray:
        """The action each action becomes, ``(..., actions)``. It is its own inverse."""
        la = self.layout
        observations = np.asarray(observations)
        card, form = observations[..., self._hand[0]], observations[..., self._hand[1]]
        corner = self._corner[card, np.clip(form, 0, len(FORMS) - 1)]
        seat = observations[..., la.one("seat")]
        kind = np.where(corner, 1 + seat[..., None], 0)
        out = np.empty((*observations.shape[:-1], la.actions), np.int64)
        out[...] = np.arange(la.actions)
        slots = 1 + np.arange(la.hand_slots)[:, None] * la.tiles
        plays = self._tiles[kind] + slots
        out[..., 1 : la.first_ability] = plays.reshape(*plays.shape[:-2], -1)
        return out

    def masks(self, masks: np.ndarray, observations: np.ndarray) -> np.ndarray:
        """Mirrored copies of the action masks given with some observations."""
        return np.take_along_axis(np.asarray(masks), self.action_map(observations), axis=-1)

    def actions(self, actions: np.ndarray, observations: np.ndarray) -> np.ndarray:
        """The mirrored actions of those chosen on some observations."""
        actions = np.asarray(actions)
        index = actions[..., None].astype(np.int64)
        moved = np.take_along_axis(self.action_map(observations), index, axis=-1)
        return moved[..., 0].astype(actions.dtype)

    def game(
        self,
        observations: np.ndarray,
        masks: np.ndarray,
        actions: np.ndarray,
        *,
        probability: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """One whole game (or stretch of one), mirrored with a probability; the last value says
        whether it was. Give the enemy seat's observations through :meth:`observations` when this
        says so and the value reads them."""
        if rng.random() >= probability:
            return observations, masks, actions, False
        return (
            self.observations(observations),
            self.masks(masks, observations),
            self.actions(actions, observations),
            True,
        )
