"""Working out a card's or a unit's stats from the game tables (docs/adr/0014).

A number often sits away from the row it describes: a Musketeer's damage is on its projectile, a
Poison's on the buff its area effect applies, an evolved Skeleton Army's extra soldiers in an
action. :class:`Resolver` follows those links. Every stat is None where it does not apply or was
not found; the caller turns that into the validity flag.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from .tables import CARD_TABLES, FORM_TABLES, Row, Tables, loaded_mass, loaded_speed

# name -> how it is normalised: ("log", x): log1p(value) / log1p(x), ("lin", x): value / x,
# ("flag",): as it is. The scales are round numbers near the largest common value.
STATS: dict[str, tuple] = {
    # card
    "elixir": ("lin", 10),
    "is_troop": ("flag",),
    "is_building": ("flag",),
    "is_spell": ("flag",),
    "unit_count": ("log", 15),
    "deploy_ms": ("lin", 3000),
    "enemy_side": ("flag",),
    # toughness
    "hitpoints": ("log", 4000),
    "shield": ("log", 4000),
    "radius": ("lin", 1000),
    "mass": ("lin", 20),
    "pushback_immune": ("flag",),
    # attack
    "damage": ("log", 1000),
    "hit_speed_ms": ("lin", 3000),
    "dps": ("log", 1000),
    "first_hit_ms": ("lin", 3000),
    "splash_radius": ("lin", 3000),
    "projectile_speed": ("lin", 1000),
    "projectile_count": ("log", 10),
    # reach
    "range": ("lin", 10000),
    "min_range": ("lin", 10000),
    "sight_range": ("lin", 10000),
    # targets
    "hits_ground": ("flag",),
    "hits_air": ("flag",),
    "only_buildings": ("flag",),
    # movement
    "speed": ("lin", 120),
    "flying": ("flag",),
    "jumps_river": ("flag",),
    # special
    "charge_damage": ("log", 1000),
    "dies_on_attack": ("flag",),
    "spawn_hitpoints": ("log", 4000),
    "spawn_damage": ("log", 1000),
    "spawn_count": ("log", 15),
    "spawn_every_ms": ("lin", 10000),
    "death_damage": ("log", 1000),
    "death_spawn_hitpoints": ("log", 4000),
    "death_spawn_damage": ("log", 1000),
    "death_spawn_count": ("log", 15),
    "lifetime_ms": ("lin", 40000),
    # spells and effects
    "effect_radius": ("lin", 5000),
    "effect_ms": ("lin", 10000),
    "tower_damage": ("log", 1000),
    "stun_ms": ("lin", 3000),
    "slow_percent": ("lin", 100),
    "knockback": ("lin", 2000),
    # ability
    "ability_elixir": ("lin", 10),
    "ability_cooldown_ms": ("lin", 20000),
    "ability_ms": ("lin", 10000),
}
STAT_NAMES = tuple(STATS)

_FOREVER_MS = 90_000
"""An effect that lasts at least this long is written as 'for ever' in the tables."""
_SPAWN_KINDS = {
    "AreaEffectType": "area_effect_objects",
    "ProjectileType": "projectiles",
    "BuffType": "character_buffs",
}
_MAX_DEPTH = 14


@dataclass(frozen=True)
class Hit:
    """What one projectile, area effect, buff or action does, with everything it leads to."""

    damage: int = 0
    tower_damage: int = 0
    every_ms: int = 0
    """time between its hits on one target, 0 for a single hit"""
    radius: int = 0
    lasts_ms: int = 0
    stun_ms: int = 0
    slow_percent: int = 0
    knockback: int = 0
    projectile_speed: int = 0
    air: bool | None = None
    ground: bool | None = None
    spawns: tuple[Spawn, ...] = ()

    def __or__(self, other: Hit) -> Hit:
        """This hit with what another part of the same effect adds. The first damage found stays:
        parts are visited nearest first."""
        base = self if self.damage or not other.damage else other
        return replace(
            base,
            radius=self.radius or other.radius,
            lasts_ms=max(self.lasts_ms, other.lasts_ms),
            stun_ms=max(self.stun_ms, other.stun_ms),
            slow_percent=max(self.slow_percent, other.slow_percent),
            knockback=max(self.knockback, other.knockback),
            projectile_speed=self.projectile_speed or other.projectile_speed,
            air=base.air if base.air is not None else (self.air or other.air),
            ground=base.ground if base.ground is not None else (self.ground or other.ground),
            spawns=self.spawns + other.spawns,
        )


@dataclass(frozen=True)
class Spawn:
    unit: str
    count: int = 1
    every_ms: int | None = None


@dataclass
class Resolved:
    """One entry's stats, and what could not be found."""

    values: dict[str, float | None] = field(default_factory=lambda: dict.fromkeys(STAT_NAMES))
    missing: list[str] = field(default_factory=list)


class Resolver:
    def __init__(self, tables: Tables):
        self.t = tables
        self._hits: dict[tuple[str, str], Hit] = {}

    # -- effects -------------------------------------------------------------------------------

    def hit(self, table: str, name: str | None, path: tuple = ()) -> Hit:
        """What a projectile, area effect or buff does, by name."""
        row = self.t.find(table, name)
        key = (table, name or "")
        if row is None or key in path or len(path) > _MAX_DEPTH:
            return Hit()
        if key not in self._hits or path:
            read = {
                "projectiles": self._projectile,
                "area_effect_objects": self._area,
                "character_buffs": self._buff,
            }[table]
            found = read(row, (*path, key))
            if path:
                return found
            self._hits[key] = found
        return self._hits[key]

    def _damage_type(self, value: Any) -> tuple[int, int | None]:
        """The base and the crown tower amount of a damage column: a number, a damage type
        written inline, or the name of one."""
        if isinstance(value, str):
            row = self.t.find("damage_types", value)
            value = row.columns if row else {}
        if isinstance(value, dict):
            tower = value.get("TowerDamage")
            return int(value.get("BaseDamage") or 0), tower if isinstance(tower, int) else None
        return (int(value), None) if isinstance(value, (int, float)) else (0, None)

    def _filter(self, name: str | None) -> tuple[bool | None, bool | None]:
        """Whether an object filter lets air and ground units through."""
        row = self.t.find("game_object_filters", name)
        if row is None:
            return None, None
        excluded = {str(x) for x in row.list("Filters")}
        return "Flying" not in excluded, "Ground" not in excluded

    def _projectile(self, row: Row, path: tuple) -> Hit:
        damage = self.t.damage(row.int("Damage"), row)
        radius = row.int("Radius") or row.int("ProjectileRadius")
        area = radius > 0
        own = Hit(
            damage=damage,
            tower_damage=self.t.tower_share(damage, row.int("CrownTowerDamagePercent")),
            radius=radius,
            knockback=row.int("Pushback"),
            projectile_speed=row.int("Speed"),
            air=row.flag("AoeToAir") if area else None,
            ground=row.flag("AoeToGround") if area else None,
        )
        own |= self._timed_buff(row.get("TargetBuff"), row.int("BuffTime"), path)
        if row.get("SpawnCharacter"):
            count = max(row.int("SpawnCharacterCount"), 1)
            own |= Hit(spawns=(Spawn(row.get("SpawnCharacter"), count),))
        own |= self.hit("projectiles", row.get("SpawnProjectile"), path)
        own |= self.hit("area_effect_objects", row.get("SpawnAreaEffectObject"), path)
        for column in ("OnHitTargetAction", "OnTargetReachedAction", "OnStartingAction"):
            own |= self.action(row.get(column), path)
        return own

    def _area(self, row: Row, path: tuple) -> Hit:
        base, tower = self._damage_type(row.get("Damage"))
        damage = self.t.card_scale(base, row)
        if tower is None:
            towers = self.t.tower_share(damage, row.int("CrownTowerDamagePercent"))
        else:
            towers = self.t.card_scale(tower, row)
        life = row.int("LifeDuration")
        air, ground = self._filter(row.get("Filter"))
        every = row.int("HitSpeed")
        repeats = every > 0 and life > every and not row.flag("OneHitPerTarget")
        own = Hit(
            damage=damage,
            tower_damage=towers,
            every_ms=every if damage and repeats else 0,
            radius=row.int("Radius") or row.int("MaxRadius"),
            lasts_ms=life if 1 < life < _FOREVER_MS else 0,
            knockback=row.int("Pushback"),
            air=air,
            ground=ground,
        )
        own |= self._timed_buff(row.get("Buff"), row.int("BuffTime"), path)
        strike = self.hit("projectiles", row.get("Projectile"), path)
        own |= strike
        if row.get("SpawnCharacter"):
            every = row.int("SpawnInterval") or None
            count = max((life - row.int("SpawnInitialDelay")) // every, 1) if every else 1
            own |= Hit(spawns=(Spawn(row.get("SpawnCharacter"), count, every),))
        own |= self.hit("area_effect_objects", row.get("SpawnAreaEffectObject"), path)
        for column in ("OnHitAction", "OnStartingAction", "OnLifeTimeEndAction"):
            own |= self.action(row.get(column), path)
        return own

    def _timed_buff(self, name: Any, time_ms: int, path: tuple) -> Hit:
        row = self.t.find("character_buffs", name) if isinstance(name, str) else None
        if isinstance(name, dict):  # a buff an action writes inline
            row = Row("character_buffs", str(name.get("Name", "inline")), name)
        if row is None or ("character_buffs", row.name) in path:
            return Hit()
        found = self._buff(row, (*path, ("character_buffs", row.name)))
        time_ms = time_ms if time_ms < _FOREVER_MS else 0
        stops = row.int("SpeedMultiplier") <= -100 and row.int("HitSpeedMultiplier") <= -100
        return replace(found, stun_ms=time_ms if stops else 0, lasts_ms=time_ms)

    def _buff(self, row: Row, path: tuple) -> Hit:
        damage, tower, every = self.t.buff_damage(row)
        speed, attack = row.int("SpeedMultiplier"), row.int("HitSpeedMultiplier")
        slow = max(-speed, -attack, 0)
        own = Hit(
            damage=damage,
            tower_damage=0 if row.flag("NoEffectToCrownTowers") else tower,
            every_ms=every if damage else 0,
            slow_percent=slow if slow < 100 else 0,
        )
        if row.get("DeathSpawn"):
            own |= Hit(spawns=(Spawn(row.get("DeathSpawn"), max(row.int("DeathSpawnCount"), 1)),))
        return own | self.action(row.get("OnStartAction"), path)

    # -- actions -------------------------------------------------------------------------------

    def _fields(self, action: Any, path: tuple) -> tuple[dict | None, tuple]:
        """An action's fields and the path with it, None for one already on the path."""
        if isinstance(action, dict) and set(action) == {"action"}:
            action = action["action"]
        if isinstance(action, str):
            key = ("actions", action)
            if key in path or action not in self.t.actions or len(path) > _MAX_DEPTH:
                return None, path
            return self.t.actions[action], (*path, key)
        return (action if isinstance(action, dict) else None), path

    @staticmethod
    def _nested(fields: dict) -> Iterator[Any]:
        """The actions an action's fields hold, in the order they are written."""
        for key, value in fields.items():
            if key in ("SpawnData", "Damage", "StatsTags"):
                continue
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, dict) and ("action" in item or "ClassType" in item):
                    yield item

    def action(self, action: Any, path: tuple = (), every_ms: int | None = None) -> Hit:
        """What an action does to others: the damage it deals and the effects and units it makes,
        its own first, then those of the actions it runs."""
        fields, path = self._fields(action, path)
        if not fields:
            return Hit()
        kind = fields.get("ClassType", "")
        own = Hit()
        every_ms = fields.get("Interval") or fields.get("SpawnInterval") or every_ms
        if fields.get("Damage"):
            common = Row("", "", {"Rarity": "Common"})
            base, tower = self._damage_type(fields.get("Damage"))
            damage = self.t.card_scale(base, common)
            towers = damage if tower is None else self.t.card_scale(tower, common)
            own = Hit(damage=damage, tower_damage=towers)
        data, spawn = fields.get("SpawnData"), fields.get("SpawnType")
        if spawn == "BuffType":
            own |= self._timed_buff(data, int(fields.get("SpawnTime") or 0), path)
        elif spawn in _SPAWN_KINDS:
            own |= self.hit(_SPAWN_KINDS[spawn], data, path)
        elif isinstance(data, str) and self.t.unit(data):
            count = int(fields.get("SpawnNumber") or fields.get("Count") or 1)
            own |= Hit(spawns=(Spawn(data, count, every_ms),))
        for nested in self._nested(fields):
            own |= self.action(nested, path, every_ms)
        if kind == "ActionLaserBall":
            # Each strike puts on a buff that lives for one hit: the strikes set the pace.
            own = replace(own, every_ms=int(fields.get("HitFrequency") or 0))
        return own

    def _lasts(self, action: Any, path: tuple = ()) -> int:
        """The longest time anything an action starts goes on for, in ms, 0 for none."""
        fields, path = self._fields(action, path)
        if not fields:
            return 0
        times = [
            int(fields[key])
            for key in (
                "SpawnTime",
                "ActionDuration",
                "TotalDuration",
                "Duration",
                "TetherDuration",
            )
            if isinstance(fields.get(key), (int, float))
        ]
        data, spawn = fields.get("SpawnData"), fields.get("SpawnType")
        if isinstance(data, str) and spawn == "AreaEffectType":
            row = self.t.find("area_effect_objects", data)
            times += [row.int("LifeDuration")] if row else []
        elif isinstance(data, str) and spawn == "CharacterType" and self.t.unit(data):
            row = self.t.unit(data)
            times.append(row.int("LifeTime"))
            times.append(self._lasts(row.get("OnStartingAction"), path))
        times += [self._lasts(nested, path) for nested in self._nested(fields)]
        return max((t for t in times if t < _FOREVER_MS), default=0)

    # -- units ---------------------------------------------------------------------------------

    def attack(self, row: Row) -> tuple[Hit, int]:
        """What one attack of a unit does, and how many of its projectiles deal damage."""
        steps = [s for s in row.list("AttackSequenceList") if isinstance(s, dict)]
        first = steps[0] if steps else {}
        damage = self.t.damage(row.int("Damage") or int(first.get("Damage") or 0), row)
        many = max(row.int("MultipleProjectiles"), 1)
        lead = row.get("CustomFirstProjectile") or first.get("CustomFirstProjectile")
        shot = row.get("Projectile") or first.get("Projectile")
        if first.get("Projectile") and not self.hit("projectiles", shot).damage:
            shot = first["Projectile"]
        if damage:
            # A row with damage of its own hits directly; a projectile it names belongs to a
            # later step of its attacks.
            result = Hit(
                damage=damage,
                tower_damage=self.t.tower_share(damage, row.int("CrownTowerDamagePercent")),
                radius=row.int("AreaDamageRadius"),
            )
            many = 1
        else:
            result = self.hit("projectiles", lead or shot)
            if lead and not self.hit("projectiles", shot).damage:
                many = 1  # the rest of the volley is for show
        result |= self._timed_buff(row.get("BuffOnDamage"), row.int("BuffOnDamageTime"), ())
        result |= self.hit("area_effect_objects", row.get("AreaEffectOnHit"))
        if not result.damage:
            for column in ("OnAttackAction", "OnStartingAttackAction", "OnHitTargetAction"):
                result |= self.action(row.get(column))
            result |= self.action(first.get("DoAttackAction"))
        result = replace(
            result,
            knockback=max(result.knockback, int(first.get("MeleePushback") or 0)),
        )
        return result, many

    def death(self, row: Row) -> Hit:
        """What a unit does as it dies."""
        found = self.t.card_scale(row.int("DeathDamage"), row)
        result = Hit(damage=found, tower_damage=found)
        if row.get("DeathSpawnCharacter"):
            count = max(row.int("DeathSpawnCount"), 1)
            result |= Hit(spawns=(Spawn(row.get("DeathSpawnCharacter"), count),))
            if row.get("DeathSpawnCharacter2") and row.int("DeathSpawnCount2"):
                second = Spawn(row.get("DeathSpawnCharacter2"), row.int("DeathSpawnCount2"))
                result |= Hit(spawns=(second,))
        result |= self.hit("area_effect_objects", row.get("DeathAreaEffect"))
        result |= self.hit("projectiles", row.get("DeathSpawnProjectile"))
        for column in ("OnDeathAction", "OnKilledAction", "OnKilledDoneAction"):
            result |= self.action(row.get(column))
        return result

    def _is_bomb(self, row: Row | None) -> bool:
        """A thing left behind only to go off: it has no hit points of its own."""
        return row is not None and row.int("Hitpoints") <= 1

    def _spawner(self, row: Row) -> Spawn | None:
        """What a unit makes while it lives, and how often."""
        if row.get("SpawnCharacter"):
            attached = row.flag("SpawnAttach")
            count = max(row.int("SpawnNumber"), 1)
            every = row.int("SpawnPauseTime") or row.int("SpawnInterval")
            return Spawn(row.get("SpawnCharacter"), count, None if attached else every or None)
        spawns = self.action(row.get("OnStartingAction")).spawns
        spawns = [s for s in spawns if s.every_ms and s.every_ms >= 500 and s.unit != row.name]
        return spawns[0] if spawns else None

    def _spawned(self, out: dict, prefix: str, spawn: Spawn, others: int = 0) -> None:
        unit = self.t.unit(spawn.unit)
        if unit is None:
            return
        out[f"{prefix}_hitpoints"] = self.t.hitpoints(unit)
        out[f"{prefix}_damage"] = self.attack(unit)[0].damage
        out[f"{prefix}_count"] = spawn.count + others

    def unit(self, name: str) -> Resolved:
        """A character's or a building's stats."""
        row = self.t.unit(name)
        result = Resolved()
        if row is None:
            result.missing.append("no unit row")
            return result
        out = result.values
        building = row.flag("IsBuilding")
        out.update(is_troop=float(not building), is_building=float(building), is_spell=0.0)
        out["deploy_ms"] = row.int("DeployTime")
        if row.int("Hitpoints"):
            out["hitpoints"] = self.t.hitpoints(row)
            out["shield"] = self.t.card_scale(row.int("ShieldHitpoints"), row)
        out["radius"] = row.int("CollisionRadius")
        out["mass"] = loaded_mass(row)
        out["pushback_immune"] = float(row.flag("IgnorePushback") or building)
        out.update(spawn_hitpoints=0, spawn_damage=0, spawn_count=0)
        self._attack_stats(row, out)
        out["speed"] = loaded_speed(row)
        out["flying"] = float(row.int("FlyingHeight") > 0)
        out["jumps_river"] = float(row.flag("JumpEnabled") or row.flag("Hovering"))
        out["dies_on_attack"] = float(row.flag("Kamikaze"))
        spawner = self._spawner(row)
        if spawner:
            self._spawned(out, "spawn", spawner)
            out["spawn_every_ms"] = spawner.every_ms
        death = self.death(row)
        out.update(death_damage=death.damage)
        out.update(death_spawn_hitpoints=0, death_spawn_damage=0, death_spawn_count=0)
        left = [s for s in death.spawns if s.unit != name and self.t.unit(s.unit)]
        bombs = [s for s in left if self._is_bomb(self.t.unit(s.unit))]
        left = [s for s in left if s not in bombs]
        for bomb in bombs:
            blast = self.death(self.t.unit(bomb.unit))
            out["death_damage"] = out["death_damage"] or blast.damage
            left += [s for s in blast.spawns if self.t.unit(s.unit)]
        if left:
            same = sum(s.count for s in left[1:])
            self._spawned(out, "death_spawn", left[0], same)
        life = row.int("LifeTime")
        out["lifetime_ms"] = life or None
        self._ability(row, out)
        return result

    def _attack_stats(self, row: Row, out: dict) -> None:
        every = row.int("HitSpeed")
        hit, many = self.attack(row)
        special = max(row.int("DamageSpecial"), row.int("DashDamage"))
        attacks = bool(hit.damage or hit.stun_ms or hit.slow_percent or hit.spawns)
        if attacks and (row.int("Range") or hit.damage):
            out["damage"], out["tower_damage"] = hit.damage, hit.tower_damage
            out["hit_speed_ms"] = every or None
            if every and not row.flag("Kamikaze"):
                out["dps"] = hit.damage * many * 1000 // every
            out["first_hit_ms"] = max(every - row.int("LoadTime"), 0)
            out["splash_radius"] = hit.radius
            if hit.projectile_speed:
                out["projectile_speed"] = hit.projectile_speed
                out["projectile_count"] = max(row.int("MultipleProjectiles"), 1)
            out["range"] = row.int("Range")
            out["min_range"] = row.int("MinimumRange")
            out["sight_range"] = row.int("SightRange")
            out["hits_ground"] = float(row.flag("AttacksGround"))
            out["hits_air"] = float(row.flag("AttacksAir"))
            out["only_buildings"] = float(
                row.flag("TargetOnlyBuildings") or row.flag("TargetOnlyTowers")
            )
            out["charge_damage"] = self.t.card_scale(special, row)
            out["stun_ms"] = hit.stun_ms
            out["slow_percent"] = hit.slow_percent
            out["knockback"] = hit.knockback
            out["effect_ms"] = hit.lasts_ms or None
            if hit.spawns and self.t.unit(hit.spawns[0].unit):
                self._spawned(out, "spawn", hit.spawns[0])

    def _ability(self, row: Row, out: dict) -> bool:
        ability = self.t.find("character_abilities", row.get("Ability"))
        if ability is None:
            return False
        out["ability_elixir"] = ability.int("ManaCost")
        out["ability_cooldown_ms"] = ability.int("Cooldown") or None
        lasts = max(
            ability.int("BuffTime"),
            ability.int("AbilityStateDuration"),
            self._lasts(ability.get("OnActivationAction")),
        )
        out["ability_ms"] = lasts if lasts >= 100 else None  # shorter is only the trigger
        return True

    # -- effects as entries of their own -------------------------------------------------------

    def effect(self, table: str, name: str) -> Resolved:
        """A projectile's or an area effect's stats, as the observation's rows name it."""
        result = Resolved()
        self._effect_stats(self.hit(table, name), result.values)
        result.values.update(is_troop=0.0, is_building=0.0, is_spell=1.0)
        return result

    def _effect_stats(self, hit: Hit, out: dict) -> None:
        out["damage"], out["tower_damage"] = hit.damage, hit.tower_damage
        if hit.every_ms:
            out["hit_speed_ms"] = hit.every_ms
            out["dps"] = hit.damage * 1000 // hit.every_ms
        out["splash_radius"] = out["effect_radius"] = hit.radius
        out["effect_ms"] = hit.lasts_ms
        if hit.projectile_speed:
            out["projectile_speed"] = hit.projectile_speed
        if hit.air is not None or hit.ground is not None:
            out["hits_air"], out["hits_ground"] = float(bool(hit.air)), float(bool(hit.ground))
        out["stun_ms"], out["slow_percent"] = hit.stun_ms, hit.slow_percent
        out["knockback"] = hit.knockback
        spawns = [s for s in hit.spawns if self.t.unit(s.unit)]
        if spawns:
            same = [s for s in spawns if s.unit == spawns[0].unit]
            self._spawned(out, "spawn", spawns[0], sum(s.count for s in same[1:]))
            out["spawn_every_ms"] = spawns[0].every_ms

    # -- cards ---------------------------------------------------------------------------------

    def placed(self, card: Row) -> list[Spawn]:
        """The units a card puts on the field, its main one first. A stand-in that takes no
        damage and does nothing is left out."""
        units = []
        if card.get("SummonCharacter"):
            units.append(Spawn(card.get("SummonCharacter"), max(card.int("SummonNumber"), 1)))
        if card.get("SummonCharacterSecond"):
            second = max(card.int("SummonCharacterSecondCount"), 1)
            units.append(Spawn(card.get("SummonCharacterSecond"), second))
        units += [Spawn(name) for name in card.list("SummonCharactersList")]
        if not units:
            thrown = self.t.find("projectiles", card.get("Projectile"))
            if thrown and thrown.get("SpawnCharacter"):
                count = max(thrown.int("SpawnCharacterCount"), 1)
                units.append(Spawn(thrown.get("SpawnCharacter"), count))
        out = []
        for spawn in units:
            row = self.t.unit(spawn.unit)
            while row is not None and self.t.unit(row.get("SpawnPathfindMorph")):
                row = self.t.unit(row.get("SpawnPathfindMorph"))  # it tunnels, then becomes this
            if row is None:
                continue
            tags = str(row.get("GameTagsToSet", ""))
            if not ("NO_DAMAGE" in tags and len(units) > 1):
                out.append(Spawn(row.name, spawn.count))
        return out

    def lands_on_corner(self, card: Row) -> bool:
        """Whether the card's building spans an even number of tiles, so it is put on a tile's
        corner and not its centre (crforge's ``PlacementSearch.footprint`` and ``snap``)."""
        placed = self.placed(card)
        unit = self.t.unit(placed[0].unit) if placed else None
        if unit is None or not unit.flag("IsBuilding"):
            return False
        tiles = unit.int("TileSizeOverride") or (unit.int("CollisionRadius") + 499) // 500 + 1
        return tiles % 2 == 0

    def card(self, card: Row) -> Resolved:
        """A card's stats: its own, its main unit's, and for a spell its effect's.

        A card played as one of several others by the elixir at hand takes the first one's.
        """
        for option in card.list("Options"):
            chosen = self.t.find("spells_characters", option.get("SpellData"))
            if chosen is not None:
                row = {**chosen.columns, "ManaCost": card.get("ManaCost")}
                return self.card(Row(chosen.table, card.name, row))
        units = self.placed(card)
        body = [u for u in units if not self._is_bomb(self.t.unit(u.unit))]
        effect = self.hit("projectiles", card.get("Projectile"))
        effect |= self.hit("area_effect_objects", card.get("AreaEffectObject"))
        effect |= self.action(card.get("OnExecuteAction"))
        for unit in units:
            if unit not in body:  # a bottle that breaks: what it leaves is the spell
                row = self.t.unit(unit.unit)
                effect |= self.death(row)
                effect |= self.action(row.get("OnStartingAction"))
        if body:
            result = self.unit(body[0].unit)
            out = result.values
            out["unit_count"] = sum(u.count for u in body)
            if effect.radius:
                out["effect_radius"] = effect.radius
            if card.get("CustomDeployTime"):
                out["deploy_ms"] = card.int("CustomDeployTime")
            for name in ("stun_ms", "slow_percent", "knockback"):
                here = getattr(effect, name)
                out[name] = max(out[name] or 0, here) if here else out[name]
        else:
            result = Resolved()
            out = result.values
            self._effect_stats(effect, out)
            waves = max(card.int("ProjectileWaves"), 1)
            if card.get("Projectile"):
                out["projectile_count"] = waves
            if waves > 1:
                out["hit_speed_ms"] = card.int("ProjectileWaveInterval") or None
            if card.int("Radius"):
                # The card's circle is the whole spell's; the projectile's is one missile's.
                out["effect_radius"] = card.int("Radius")
        kind = CARD_TABLES.get(card.table) or self._form_kind(card, body)
        for name in ("troop", "building", "spell"):
            out[f"is_{name}"] = float(kind == name)
        mana = card.get("ManaCost")
        out["elixir"] = None if mana is None else int(mana)
        out["enemy_side"] = float(card.flag("CanDeployOnEnemySide"))
        linked = [card.get("LinkedChampionCharacter")] + [u.unit for u in units]
        if out["ability_elixir"] is None:
            for name in linked:
                row = self.t.unit(name)
                if row is not None and self._ability(row, out):
                    break
        if not any(
            out[k] for k in ("damage", "spawn_damage", "death_damage", "death_spawn_damage")
        ):
            result.missing.append("damage")
        if out["elixir"] is None:
            result.missing.append("elixir")
        return result

    def _form_kind(self, card: Row, body: list[Spawn]) -> str:
        base = self.t_base(card)
        for table, kind in CARD_TABLES.items():
            if base in self.t.rows[table]:
                return kind
        return "troop" if body else "spell"

    def t_base(self, card: Row) -> str | None:
        """The plain card a form's card belongs to: the one that lists it, else by its name."""
        for plain in self.t.cards():
            if card.name in plain.list("EvolvedSpells"):
                return plain.name
        for suffix in ("_EV1", "_hero"):
            if card.name.endswith(suffix):
                stem = card.name.removesuffix(suffix)
                if any(stem in self.t.rows[table] for table in CARD_TABLES):
                    return stem
        return None

    # -- forms ---------------------------------------------------------------------------------

    def _reach(self, card: Row) -> set[tuple[str, str]]:
        """Every row a card's play can bring onto the field: units, projectiles, area effects."""
        seen: set[tuple[str, str]] = set()
        actions: set[str] = set()
        names = {
            **dict.fromkeys(("characters", "buildings", "projectiles", "area_effect_objects")),
        }
        carriers = (*names, "character_buffs", "character_abilities")
        stack: list[Any] = [
            card.get(column)
            for column in (
                "SummonCharacter",
                "SummonCharacterSecond",
                "SummonCharactersList",
                "Projectile",
                "AreaEffectObject",
                "OnExecuteAction",
                "LinkedChampionCharacter",
            )
        ]
        skip = {"Base", "ClonedVersion", "IgnoreBuff", "MatchName", "Name", "Filter", "StatsTags"}
        skip.add("DamageMultiplierPerUnitNames")  # units it treats differently, not makes
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack += [value for key, value in item.items() if key not in skip]
            elif isinstance(item, list):
                stack += item
            elif isinstance(item, str):
                for table in carriers:
                    row = self.t.find(table, item)
                    if row is not None and (table, item) not in seen:
                        seen.add((table, item))
                        stack += [v for k, v in row.columns.items() if k not in skip]
                if item in self.t.actions and item not in actions:
                    actions.add(item)
                    stack.append(self.t.actions[item])
        return {(table, name) for table, name in seen if table in names}

    def forms(self) -> tuple[dict[str, tuple[str, str]], dict[tuple[str, str], tuple[str, str]]]:
        """Which entries are a form of another.

        Returns the form cards, ``name -> (plain card, "evolved" | "hero")``, and the units,
        projectiles and area effects only a form's play brings, ``(table, name) -> (plain row,
        form card)``. The plain row is read from the game's own ``Base`` column. A form's own
        additions, such as the hero Musketeer's turret, have no plain row and stand for
        themselves.
        """
        cards = {}
        listed = {name for card in self.t.cards() for name in card.list("EvolvedSpells")}
        form_rows = [row for table in FORM_TABLES for row in self.t.rows[table].values()]
        # The forms the game offers come first, so that a unit two forms share goes to a real one.
        form_rows.sort(key=lambda row: row.name not in listed)
        for row in form_rows:
            base = self.t_base(row)
            if base is not None:
                cards[row.name] = (base, FORM_TABLES[row.table])
        plain: set[tuple[str, str]] = set()
        for card in self.t.cards():
            plain |= self._reach(card)
        units: dict[tuple[str, str], tuple[str, str]] = {}
        reach = {row.name: self._reach(row) - plain for row in form_rows if row.name in cards}
        main = {
            row.name: {spawn.unit for spawn in self.placed(row)}
            for row in form_rows
            if row.name in cards
        }
        for direct in (True, False):
            for form, keys in reach.items():
                for key in keys:
                    if key in units or (direct and key[1] not in main[form]):
                        continue
                    base = self._plain_row(key, plain)
                    if base is None and key[1] in main[form]:
                        base = self._counterpart(form, cards[form][0])
                    if base is not None:
                        units[key] = (base, form)
        return cards, units

    def _plain_row(self, key: tuple[str, str], plain: set[tuple[str, str]]) -> str | None:
        table, name = key
        for _ in range(8):
            base = str(self.t.rows[table][name].get("Base", "")).rpartition(".")[2]
            tables = (
                ("characters", "buildings") if table in ("characters", "buildings") else (table,)
            )
            found = next((t for t in tables if base in self.t.rows[t]), None)
            if not base or found is None:
                return None
            table, name = found, base
            if (table, name) in plain:
                return name
        return None

    def _counterpart(self, form: str, base: str) -> str | None:
        """The plain card's main unit, for a form's main unit whose row names no base."""
        for table in CARD_TABLES:
            row = self.t.find(table, base)
            if row is not None:
                units = self.placed(row)
                return units[0].unit if units else None
        return None
