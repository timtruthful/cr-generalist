"""Every size and switch of the network."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelConfig:
    card_width: int = 256
    """of the learned vector per name, the form corrections and the encoded stats"""
    stat_hide_probability: float = 0.1
    """in training, how often a card's stats are hidden for a whole sequence (docs/adr/0014)"""

    unit_width: int = 320
    unit_layers: int = 6
    unit_heads: int = 8
    pair_width: int = 16
    """of the encoded distance and target relation between two units"""

    map_channels: int = 96
    map_blocks: int = 4
    map_summary: bool = True
    """whether a summary of the map feeds the memory and the card choice (docs/adr/0009)"""

    slot_width: int = 128
    """of each card of the hand, the decks, the plays and of each ability"""
    state_width: int = 448
    """of the current situation, and of what the action steps read"""
    memory_width: int = 768
    head_width: int = 256
    value_width: int = 256

    def __post_init__(self):
        if self.unit_width % self.unit_heads:
            raise ValueError("unit_width must be a multiple of unit_heads")
        if not 0 <= self.stat_hide_probability <= 1:
            raise ValueError("stat_hide_probability is a probability")


LARGE = ModelConfig()
MEDIUM = ModelConfig(
    card_width=160,
    unit_width=256,
    unit_layers=4,
    map_channels=64,
    slot_width=96,
    state_width=320,
    memory_width=448,
    head_width=192,
    value_width=192,
)
SMALL = ModelConfig(
    card_width=128,
    unit_width=192,
    unit_layers=3,
    unit_heads=6,
    map_channels=48,
    map_blocks=3,
    slot_width=80,
    state_width=256,
    memory_width=320,
    head_width=160,
    value_width=160,
)
PRESETS = {"small": SMALL, "medium": MEDIUM, "large": LARGE}


def preset(name: str, **changes) -> ModelConfig:
    return replace(PRESETS[name], **changes)
