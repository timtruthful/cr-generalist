# History, not maintained: see docs/runs/2026-12-31-ppo-pilots.md
"""Plays whole rounds with one network and saves them. usage: play_round.py <weights> <rounds> <out
prefix>
"""

import os
import pickle
import sys
from dataclasses import replace

import torch


def main():
    from cr_generalist.cardtable import CardTable
    from cr_generalist.decks import card_facts
    from cr_generalist.generate import open_battle
    from cr_generalist.layout import Layout
    from cr_generalist.league import League
    from cr_generalist.model import Model
    from cr_generalist.ppoconfig import Opponents, PPOConfig
    from cr_generalist.selfplay import Decks, SelfPlay
    from cr_generalist.tables import Tables

    c = PPOConfig.read("/setup/ppo.toml")
    c = replace(c, opponents=Opponents(itself=0.9, best=0.1, older=0, bots=0))
    torch.set_num_threads(2)
    torch.manual_seed(3)
    table = CardTable.load(os.environ["CARD_TABLE"])
    first = open_battle(False, 2)
    la = Layout(first.metadata)
    s = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    m = Model.load(os.environ["BASE"], la, table)
    m.load_state_dict(s["model"] if "model" in s else s["weights"])
    m.config = replace(m.config, stat_hide_probability=0.0)
    m.cuda().eval()
    lg = League(c, ())
    lg.add("x", 0)
    p = SelfPlay(
        c,
        m,
        lg,
        table,
        lambda: open_battle(False, 2),
        Decks(9, 0, c, card_facts(Tables(os.environ["CRFORGE_TABLES"], 11))),
        lambda n: Model.load(os.environ["BASE"], la, table),
        seed=3,
    )
    for r in range(int(sys.argv[2]) + 1):  # the first is thrown away: all its games begin at once
        roll = p.collect()
        if r:
            roll.states = [tuple(q.cpu() for q in st) for st in roll.states]
            pickle.dump(roll, open(f"{sys.argv[3]}{r}.pkl", "wb"), protocol=5)
            print("round", r, int(roll.ours.sum()), "decisions", flush=True)


main()
