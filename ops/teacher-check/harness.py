# History, not maintained: see docs/runs/2026-12-22-teacher-check.md
"""Plays one bot against crforge's ScriptedBot on crforge v16.635.13 / tables 16.635.8, level 11,
20-tick play delay. Every deck is played twice on one battle seed with the seats swapped, so 2
decks = 4 games. Game loop, legality counting and timing are towerbench.runner.play; Meter only
records what the bot saw and did.
usage: harness.py <bot>    (in a sandbox). It needs a module bots_cfg beside it with
CFG = {name: {"make": a function that opens the bot, "decks": [two names of DECKS],
"vocabulary": the data version whose names it knows, or None}}.
"""

import argparse
import collections
import json
import sys
import time

import numpy as np
import towerbench.runner as RN
from towerbench.bots import Bot
from towerbench.schedule import GameSpec

DATA = "16.635.8"
TABLES = f"/tables/{DATA}"
INSTALL = "/opt/crforge/env/build/install/env"


class Meter(Bot):
    """Pass-through wrapper: logs elixir at every decision and the card/tile of every action."""

    def __init__(self, inner):
        self.inner = inner
        self.log = {}
        for k in ("needs_fields", "hidden_reads", "max_batch"):
            setattr(self, k, getattr(inner, k, getattr(Bot, k)))

    def bind(self, v, reg=None):
        self.v = v
        self.s = v.schema
        self.inner.bind(v, reg)
        self.max_batch = getattr(self.inner, "max_batch", None)

    def begin(self, e, s, g):
        self.log[(e, s)] = {"el": [], "plays": []}
        self.inner.begin(e, s, g)

    def act(self, envs, seats):
        a = np.asarray(self.inner.act(envs, seats))
        self.row_errors = getattr(self.inner, "row_errors", [])
        h = self.s.header
        for e, s, x in zip(envs.tolist(), seats.tolist(), a.tolist(), strict=False):
            o = self.v.observations[e, s]
            L = self.log[(e, s)]
            el = int(o[h["elixir"][0]]) / 1e4
            L["el"].append(el)
            if x:
                fa = 1 + 4 * 576
                tick = int(o[h["tick"][0]]) if "tick" in h else len(L["el"]) * 5
                if x >= fa:
                    L["plays"].append([tick, f"ability{x - fa}", None, None, round(el, 1)])
                else:
                    sl, t = divmod(x - 1, 576)
                    r, c = divmod(t, 18)
                    cid = int(o[h["hand_card"][sl]])
                    V = self.v.vocabulary
                    L["plays"].append(
                        [
                            tick,
                            V[cid] if 0 <= cid < len(V) else f"?{cid}",
                            c,
                            r,
                            round(el, 1),
                            self.lane(o, c, r),
                        ]
                    )
        return a

    def lane(self, o, c, r):
        """Orientation check: an own-half play off the centre while an enemy unit stands on the own
        half. 1: in the lane of the deepest one, 0: in the other."""
        if r >= 16 or 7 <= c <= 10:
            return None
        q = self.s.columns(o)
        k = (
            (q["kind"] == 1)
            & (q["side"] == 1)
            & (q["y"] >= 0)
            & (q["y"] < 16000)
            & (abs(q["x"] - 9000) > 1500)
        )
        if not k.any():
            return None
        x = q["x"][k][q["y"][k].argmin()]
        return int((x < 9000) == (c < 9))

    def end(self, e, s):
        self.inner.end(e, s)

    def game_stats(self, e, s):
        L = self.log[(e, s)]
        el = np.array(L["el"] or [0])
        base = self.inner.game_stats(e, s) if hasattr(self.inner, "game_stats") else None
        return {
            "mean_elixir": round(float(el.mean()), 2),
            "full_share": round(float((el >= 9.95).mean()), 3),
            "plays": L["plays"],
            "inner": base,
        }

    def describe(self):
        return self.inner.describe() if hasattr(self.inner, "describe") else {}


class RandomBot(Bot):
    """Reference for 'random': acts with p=0.03 per decision on a uniformly random legal action."""

    def begin(self, e, s, g):
        self.r = getattr(self, "r", {})
        self.r[(e, s)] = g.rng

    def act(self, envs, seats):
        out = []
        for e, s in zip(envs.tolist(), seats.tolist(), strict=False):
            r = self.r[(e, s)]
            k = np.flatnonzero(self.vector.masks[e, s][1:]) + 1
            out.append(int(r.choice(k)) if len(k) and r.random() < 0.03 else 0)
        return np.array(out)


N, E_, H = "normal", "evo", "hero"


def deck(cards, forms=(), tower="King_PrincessTowers"):
    return {
        "crforge": {"cards": cards, "forms": list(forms) + [N] * (8 - len(forms)), "tower": tower}
    }


DECKS = {
    "golem": deck(
        [
            "Zap",
            "AngryBarbarians",
            "MiniPekka",
            "Golem",
            "Phoenix",
            "Bomber",
            "Fireball",
            "DarkWitch",
        ],
        [E_, E_, H],
    ),
    "hog26": deck(
        [
            "Cannon",
            "Skeletons",
            "Musketeer",
            "HogRider",
            "IceGolemite",
            "IceSpirits",
            "Fireball",
            "Log",
        ],
        [E_, E_, H],
    ),
    "graveyard": deck(
        [
            "BabyDragon",
            "Knight",
            "Tombstone",
            "IceWizard",
            "Graveyard",
            "Poison",
            "Tornado",
            "BarbLog",
        ],
        [E_, E_, H],
    ),
    "furnacegy": deck(
        [
            "FirespiritHut",
            "Knight",
            "IceWizard",
            "BarbLog",
            "GoblinHut",
            "Graveyard",
            "Poison",
            "Skeletons",
        ],
        [E_, E_, H],
    ),
    "minigiant": deck(
        [
            "Bats",
            "Cannon",
            "IceWizard",
            "BarbLog",
            "Knight",
            "Lightning",
            "MinionGiant",
            "Skeletons",
        ],
        [E_, E_, H],
    ),
    "bait": deck(
        [
            "GoblinBarrel",
            "Knight",
            "Princess",
            "GoblinGang",
            "InfernoTower",
            "IceSpirits",
            "Rocket",
            "Log",
        ],
        [E_, E_],
    ),
    "kylmaro": deck(
        [
            "FirespiritHut",
            "BattleRam",
            "ElectroWizard",
            "GiantSkeleton",
            "Assassin",
            "RageBarbarian",
            "Heal",
            "Arrows",
        ],
        [E_, E_, H],
    ),
    "buttercup": deck(
        [
            "AngryBarbarians",
            "BattleRam",
            "Wizard",
            "GiantSkeleton",
            "WitchMother",
            "Vines",
            "BarbLog",
            "MiniSparkys",
        ],
        [E_, E_, H],
    ),
}
OPP = "opp"
DECKS[OPP] = deck(
    ["Valkyrie", "HogRider", "Musketeer", "MegaMinion", "Fireball", "Zap", "Skeletons", "Cannon"]
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bot")
    ap.add_argument("--tag", default="")
    ap.add_argument("--decks", default="")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--opp", default="scripted")
    ap.add_argument("--dticks", type=int, default=5)
    ap.add_argument("--one", type=int, default=0, help="speed test: one game, this many decisions")
    a = ap.parse_args()
    from bots_cfg import CFG

    def build(n):
        c = CFG[n]
        t = time.time()
        inner = c["make"]()
        print(f"[load] {n} ok in {time.time() - t:.1f}s", flush=True)
        ent = {"id": n, "bot": Meter(inner)}
        if c.get("vocabulary"):
            ent["vocabulary"] = c["vocabulary"]
        return ent

    if a.dticks != 5:
        RN.R.DECISION_TICKS = a.dticks
        RN.R.MAX_DECISIONS = 6500 // a.dticks
    cfg = CFG[a.bot]
    me = build(a.bot)
    opp = (
        {"id": a.opp, "factory": "towerbench.bots.scripted:make"}
        if a.opp == "scripted"
        else build(a.opp)
    )
    names = a.decks.split(",") if a.decks else cfg["decks"]
    games = []
    for k, dk in enumerate(names):
        for g in (0, 1):
            games.append(
                GameSpec(
                    "tc",
                    f"{a.bot}~{a.opp}#{dk}/g{g}",
                    f"{dk}",
                    (a.bot, a.opp),
                    a.seed + k,
                    (a.bot, a.opp) if g == 0 else (a.opp, a.bot),
                    (dk, OPP) if g == 0 else (OPP, dk),
                )
            )
    if a.one:
        games = games[:1]
        RN.R.MAX_DECISIONS = a.one
    out = f"/out/{a.bot}{a.tag}.jsonl"
    open(out, "w").close()
    r = RN.play(
        games,
        {"bots": [me, opp]},
        DECKS,
        INSTALL,
        TABLES,
        out,
        envs=len(games),
        jvm_args=["-Xmx1500m"],
        expected_data_version=DATA,
        return_records=True,
        log=sys.stdout,
        hang_watchdog_s=None,
    )
    for g in r["records"]:
        s = g["seats"].index(a.bot)
        st = g["bot_stats"][s]
        card = [p for p in st["plays"] if p[2] is not None]
        cnt = collections.Counter(p[1] for p in card)
        print(
            json.dumps(
                {
                    "deck": g["decks"][s],
                    "seat": s,
                    "won": g["result"] == f"seat{s}",
                    "res": g["result"],
                    "crowns": [g["crowns"][s], g["crowns"][1 - s]],
                    "end_tick": g["end_tick"],
                    "fault": g["fault"],
                    "err": g["bot_errors"][s],
                    "illegal": g["illegal"][s],
                    "run_refused": g["run_refusal_counts"][s],
                    "plays": g["card_plays"][s],
                    "abil": g["ability_plays"][s],
                    "abil_win": g["ability_windows"][s],
                    "opp_plays": g["card_plays"][1 - s],
                    "mean_el": st["mean_elixir"],
                    "full": st["full_share"],
                    "own_half": round(np.mean([p[3] < 16 for p in card]), 2) if card else None,
                    "left": round(np.mean([p[2] < 9 for p in card]), 2) if card else None,
                    "lane": [sum(p[5] == 1 for p in card), sum(p[5] is not None for p in card)],
                    "ms": g["latency_ms"][s],
                    "first": card[:1],
                    "cards": dict(cnt),
                }
            )
        )
        if st.get("inner"):
            print("   inner", json.dumps(st["inner"], default=str)[:900])
        for m in g["error_msgs"]:
            print("   ERR", m)
    print("describe", json.dumps(r["bots"].get(a.bot, {}), default=str)[:600])


if __name__ == "__main__":
    main()
