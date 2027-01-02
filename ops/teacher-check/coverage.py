# History, not maintained: see docs/runs/2026-12-22-teacher-check.md
"""Card coverage, both directions, by name, separately for base / evolved / hero. Runs in the
sandbox. Ours = playable cards of tables 16.635.8: base = not NotInUse/NotVisible and not an
event row; evolved/hero = forms named in the base card's EvolvedSpells and usable. A form counts
as known when the unit (or row) it puts on the board has its own entry in the bot's vocabulary.
Known = has an entry, not = trained on.
"""

import gzip
import json
import sys

import torch

T = "/tables/16.635.8/"


def L(f):
    return {k: v["columns"] for k, v in json.load(open(T + f + ".json"))["rows"].items()}


BASE = {**L("spells_characters"), **L("spells_buildings"), **L("spells_other")}
EV = L("spells_evolved")
HE = L("spells_hero_form")
base = {
    n
    for n, c in BASE.items()
    if not c.get("NotInUse")
    and not c.get("NotVisible")
    and not n.startswith(("Super", "Tournament", "PartyRocket", "Party"))
}
evo, hero = {}, {}
for n in sorted(base):
    for r in BASE[n].get("EvolvedSpells") or []:
        if r in EV and not EV[r].get("NotInUse"):
            evo[n] = r
        if r in HE and HE[r].get("CardForm") == "HeroForm":
            hero[n] = r


def unit(r, tab):
    return tab[r].get("SummonCharacter") or None


champ = {n for n in base if BASE[n].get("HeroAbility")}
print(f"OURS base {len(base)} evolved {len(evo)} hero {len(hero)} champions {len(champ)}")
print(" evolved:", sorted(evo))
print(" hero:", sorted(hero))
print(" base:", sorted(base))
VOC = json.load(open("/opt/tb/towerbench/data/vocabularies/16.635.8.json"))["names"]
res = {}


def rep(bot, kb, ke, kh, extra):
    mb, me, mh = sorted(base - kb), sorted(set(evo) - ke), sorted(set(hero) - kh)
    res[bot] = dict(
        base=f"{len(base) - len(mb)}/{len(base)}",
        evo=f"{len(evo) - len(me)}/{len(evo)}",
        hero=f"{len(hero) - len(mh)}/{len(hero)}",
        ours_unknown_base=mb,
        ours_unknown_evo=me,
        ours_unknown_hero=mh,
        bot_has_we_lack=extra,
    )
    print("==", bot, json.dumps(res[bot]))


def by_names(names, bot, canon=lambda x: x):
    s = {canon(n) for n in names}

    # Known: the form's row, or anything it puts on the board (unit, projectile, area), or a unit
    # named <card/unit>_EV1 / <card/unit>Hero.
    def f(d, tab):
        ok = set()
        for n, r in d.items():
            c = tab[r]
            b = {n, n.rstrip("s"), BASE[n].get("SummonCharacter") or n}
            suf = "_EV1" if tab is EV else "Hero"
            if (
                r in s
                or any(
                    c.get(k) in s
                    for k in ("SummonCharacter", "Projectile", "AreaEffectObject")
                    if c.get(k)
                )
                or any(x + suf in s for x in b)
            ):
                ok.add(n)
        return ok

    rep(
        bot,
        base & s,
        f(evo, EV),
        f(hero, HE),
        sorted(n for n in s - set(VOC) if not n.startswith("<")),
    )


rep("GolemSmash v1 / Q7 (vocabulary = ours, 16.635.8)", set(base), set(evo), set(hero), [])


def V(v):
    return json.load(open(f"/opt/tb/towerbench/data/vocabularies/{v}.json"))["names"]


by_names(V("17.456.261210"), "GolemSmash v2 (17.456.261210)")
by_names(V("17.456.261209"), "ClashFormer v4 (17.456.261209)")
A = "/bots/crrl-attention/cr_ai/assets/"
cv, uv = json.load(open(A + "card_vocab.json")), json.load(open(A + "unit_vocab.json"))
by_names(set(cv) | set(uv), "cr-rl / Plan C / Kylmaro (cr_ai assets)")
print(
    "  cr_ai: base cards only in card vocab check:",
    sorted(base - set(cv)),
    "| card vocab not in our playable set:",
    sorted(set(cv) - base),
)
sys.path[:0] = ["/bots/RoyaleFish"]
m = json.load(open("/bots/RoyaleFish/royalefish12m/meta.json"))
names = m["vocab"]
print(
    "  rf12m vocab size",
    len(names),
    "units",
    len(m["units"]) if hasattr(m["units"], "__len__") else m["units"],
    "sample tail",
    names[-60:],
)
by_names(names, "RoyaleFish 12M / v3634")
for bot, p in (
    ("RoyaleFish v275 / v1881", "/v4rt/rf/rf_native_runner"),
    ("Everlight / Light Probe v7", "/v4rt/ev/rf_native_runner"),
):
    d = json.loads(gzip.open(p + "/data/competitive/card_specs.json.gz").read())
    sp = {s["name"]: s for s in d["specs"]}
    idm = json.load(open("/bots/towerbench-adapters/royalefish/rf_v4/data/idmaps.json"))[
        "deck_card"
    ]
    rid = {v: k for k, v in idm.items()}
    by = {rid.get(int(s["card_id"]), s["name"]): s for s in d["specs"]}
    ab = {a["ability_id"] for a in d["abilities"]}
    ke = {n for n in evo if n in by and by[n]["evolution"]}
    kh = {
        n
        for n in hero
        if n in by and len(by[n]["ability_ids"]) == 1 and by[n]["ability_ids"][0] in ab
    }
    rep(bot, base & set(by), ke, kh, sorted(n for n in by if n not in BASE))
b = torch.load("/weights/buttercup/buttercup-e8.pt", map_location="cpu", weights_only=True)["spec"][
    "vocabulary"
]
al = json.load(open("/bots/buttercup/generated/untrained_hero_forms.json"))
print(
    "  buttercup prefixes",
    __import__("collections").Counter(x.split(":")[0] for x in b if ":" in x),
    [x for x in b if ":" not in x][:10],
)
by_names([x.split(":", 1)[-1] for x in b], "Buttercup")
print("  buttercup aliases", al["alias"], "drop", al["drop"])
json.dump(res, open("/out/coverage.json", "w"), indent=1)
