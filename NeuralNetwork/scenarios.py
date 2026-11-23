"""Seeded battle scenarios for the network's data, arena and bench set (NN_PLAN Step 2).

A scenario is plain JSON with names only, so stored ones survive id shifts:
    {"trainer": TrainerDB name, "split": its split, "starter": my starter, "player": "Male" | "Female",
     "sets": whether my team took SetTable sets, "my_team": [Pokemon dicts with PokemonConfig's keys]}
scenario_battle builds its battle array. The foe is the whole TrainerDB entry, items and terrain included.

My team, for a trainer of split S (NeuralNetwork/data/availability.json says what S can reach):
- 1-6 Pokemon, one per evolution line, each at the trainer's top level -3 to +2, never above S's level cap
  (SPLIT_TOP, its Gym Leader's top level): no Pokemon over the cap can enter a battle of the split.
- Species: what EncounterDB offers by S (starter line most of the time), evolved by its evolutions where the
  method works by S. ROBUST_SHARE of the slots come from all of PkDB instead, taken as they are.
- Moves: the latest 4 level-up moves, some swapped for older ones, TMs picked up by S, or tutor moves.
  Tutors aren't gated by split.
- Ability from PkDB, random nature and IVs, gender by PkDB's female_share (single_gender species keep theirs),
  exp somewhere in the level so level-ups happen mid-battle, and sometimes a held item S can reach:
  ItemLocationDB's by S, the berries of trees and NPCs by S (availability.json berry_trees, npc_berries),
  vanilla mart items (marts), the wild held items (PkDB wild_items) of species S can catch in a wild slot,
  since Covet and Thief steal from the first split, and Pickup's items once a Pickup species is caught and
  S's levels reach the item's band. Those, and ItemLocationDB's Buyable and Prize items, are UNLIMITED: two
  of my Pokemon may hold the same one. Any other item is one copy per team. Pickup's TMs count for moves.
- Set teams (SET_SHARE of teams, WORTH_PLAN.md Step 6): each member's moves and item come from
  DataBase/SetTable.json instead, the first set of its species and ability that it can have (table_set). A
  member with none keeps the random ones. The rest is drawn the same way.
- Worth: one per member from NeuralNetwork/data/worth_spread.json (Gate W1's spread), drawn after the team.

SAMPLER_VERSION goes into every run.json and the bench set: a change to what a seed draws bumps it, so data
and bench sets from different samplers aren't mixed.
"""
import json
import os
import random
import re
from functools import lru_cache
import numpy as np
from DataBase.loader import pkDB, itemDB, moveDB
from Utils.build import build_battle
from Utils.exp_tables import EXP_TABLE, MAX_LEVEL
from Utils.loader import natures

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(*path):
    with open(os.path.join(_ROOT, *path), encoding="utf-8") as f:
        return json.load(f)


AVAILABILITY = _load("NeuralNetwork", "data", "availability.json")
TRAINERS = _load("DataBase", "TrainerDB.json")
_ENCOUNTERS = _load("DataBase", "EncounterDB.json")
_ITEM_PLACES = _load("DataBase", "ItemLocationDB.json")["locations"]
WORTH_SPREAD = tuple(_load("NeuralNetwork", "data", "worth_spread.json")["worths"])

SAMPLER_VERSION = 3  # 2: berries (trees, NPCs, marts), wild held items, Pickup, gender ratios, level cap
# 3: set teams, a worth per member
SPLITS = tuple(AVAILABILITY["splits"])
_RANK = {s: i for i, s in enumerate(SPLITS)}
_NEVER = len(SPLITS)  # post-game: never drawn

LEVEL_BELOW, LEVEL_ABOVE = 3, 2  # my levels: the trainer's top level -3 to +2
PICKUP_BANDS = 10  # Pickup's level bands: (level - 1) / 10, capped at 9 ([pp] battle_script.c)
STARTER_SHARE = 0.75   # how often my team has the starter's line
ROBUST_SHARE = 0.15    # slots drawn from all of PkDB
EVOLVE_SHARE = 0.9     # an evolution that's possible happens (the rest: Everstone, a choice to wait)
OLD_MOVE_SHARE = 0.2   # per move slot: an older level-up move
TM_SHARE = 0.2         # per move slot: a TM picked up by the split
TUTOR_SHARE = 0.05     # per move slot: a tutor move
ITEM_SHARE = 0.5       # a held item
GENDERS = ("Male", "Female")
_STATS = ("HP", "Attack", "Defense", "Special Attack", "Special Defense", "Speed")
# Encounter methods that are wild grass/cave/water slots, the rest (statics, gifts, trades, eggs) are one-offs
_WILD = ("Grass", "Cave", "Ground", "Surf", "Old Rod", "Good Rod", "Super Rod", "Poké Radar", "Honey Tree",
         "Lost Tower", "Surf and Rods")


def _rank(split):
    return _NEVER if split is None else _RANK[split]


def _location_rank(location):
    return _rank(AVAILABILITY["locations"][location])


def top_level(trainer):
    """The highest level on a TrainerDB entry's team"""
    return max(p["level"] for p in TRAINERS[trainer]["team"])


SPLIT_TOP = {s: max(top_level(t) for t, e in TRAINERS.items() if e["split"] == s) for s in SPLITS}


# ─── what a split can reach ─────────────────────────────────────────────────────

def _method_rank(method):
    """First split an encounter method works in: its base method, and an (After X) mark"""
    base = method.split(" (")[0]
    rank = _rank(AVAILABILITY["methods"][base]) if base in AVAILABILITY["methods"] else 0
    for mark, split in AVAILABILITY["after"].items():
        if mark in method:
            rank = max(rank, _rank(split))
    return rank


def _min_level(level):
    """'20-40' -> 20, '' -> 0"""
    return int(level.split("-")[0]) if level else 0


def _encounter_ranks(wild_only=False):
    """{species: first split rank it can be caught or received in}, wild slots only with wild_only"""
    first = {}
    for location, slots in _ENCOUNTERS["locations"].items():
        loc_rank = _location_rank(location)
        for slot in slots:
            rank = max(loc_rank, _method_rank(slot["method"]))
            wild = slot["method"].split(" (")[0] in _WILD
            if wild_only and not wild:
                continue
            for mon in slot["mons"]:
                r = rank
                if not wild:
                    # A one-off above the split's cap (the level-70 legendaries) waits for a split it fits
                    level = _min_level(mon["level"])
                    while r < _NEVER and level > SPLIT_TOP[SPLITS[r]]:
                        r += 1
                first[mon["name"]] = min(first.get(mon["name"], _NEVER), r)
    return first


def pickup_ranks():
    """{item: first split a Pickup Pokemon can find it in}: a Pickup species caught, and the split's levels
    (its level cap) reaching the lowest level of a band whose slice holds the item"""
    caught = _encounter_ranks()
    holder = min((caught.get(sp, _NEVER) for sp, e in pkDB.items() if "Pickup" in e["abilities"]), default=_NEVER)
    first = {}
    for key, span in (("common", 9), ("rare", 2)):  # a band's slice is table[band:band + span]
        for i, item in enumerate(AVAILABILITY["pickup"][key]):
            bands = [b for b in range(PICKUP_BANDS) if b <= i < b + span]
            if not bands:
                continue
            lowest = 10 * bands[0] + 1
            rank = next((r for r, sp in enumerate(SPLITS) if SPLIT_TOP[sp] >= lowest), _NEVER)
            first[item] = min(first.get(item, _NEVER), max(holder, rank))
    return first


def _item_name(name):
    return AVAILABILITY["item_spelling"].get(name, name)


def _item_ranks():
    """({item: first split rank my side can have it by}, the UNLIMITED items): ItemLocationDB's places,
    availability.json's evolution_items, berry_trees and marts, and the wild_items of species caught wild"""
    first, unlimited = {}, set()

    def add(item, rank, endless):
        first[item] = min(first.get(item, _NEVER), rank)
        if endless:
            unlimited.add(item)

    for location, entries in _ITEM_PLACES.items():
        rank = _location_rank(location)
        for e in entries:
            add(e["item"], rank, "Buyable" in e["how"] or "Prize" in e["how"])
    for item, split in AVAILABILITY["evolution_items"].items():
        add(item, _rank(split), False)
    for key in ("berry_trees", "npc_berries", "marts"):
        for location, items in AVAILABILITY[key].items():
            for item in items:
                add(item, _location_rank(location), True)
    for species, rank in _encounter_ranks(wild_only=True).items():
        for item, _chance in pkDB[species]["wild_items"]:
            add(item, rank, True)
    for item, rank in pickup_ranks().items():
        add(item, rank, True)
    return first, frozenset(unlimited)


def _tm_ranks():
    """{move: first split rank its TM or HM is picked up in}, Pickup's TMs included"""
    first, moves = {}, {}
    for location, entries in _ITEM_PLACES.items():
        rank = _location_rank(location)
        for e in entries:
            if e["kind"] == "tm":
                first[e["move"]] = min(first.get(e["move"], _NEVER), rank)
                moves[e["item"]] = e["move"]
    for item, rank in pickup_ranks().items():
        if item in moves:
            first[moves[item]] = min(first[moves[item]], rank)
    return first


SPECIES_RANK = _encounter_ranks()
ITEM_RANK, UNLIMITED = _item_ranks()
TM_RANK = _tm_ranks()
HELD_ITEMS = sorted(i for i in ITEM_RANK if i in itemDB and itemDB[i]["hold_effect"] != "none")
_LINE = {name: i for i, line in enumerate(_ENCOUNTERS["evolution_lines"]) for name in line}
_PRE = {after["name"]: before for before, afters in _ENCOUNTERS["evolutions"].items() for after in afters}


def line_of(name):
    """Evolution line index, the same for every member"""
    return _LINE[name]


def base_form(name):
    """The first stage of a species' line"""
    while name in _PRE:
        name = _PRE[name]
    return name


# ─── evolutions ─────────────────────────────────────────────────────────────────

# Tyrogue's Atk/Def comparison and Shedinja's empty slot are ignored: level only
_LV = re.compile(
    r"^(?:(Male|Female) )?(?:(?:Plant|Sand|Trash) Cloak )?Lv\. (\d+)"
    r"(?: when Atk [<>=] Def| with an empty slot in team)?$"
)
_USE = re.compile(r"^(?:(Male|Female) )?Use (.+)$")
_HOLD = re.compile(r"^(?:Night Level up holding|Lv\. up during day w/) (.+)$")
_KNOW = re.compile(r"^Level up (?:knowing|with) (.+)$")
# Friendship: mine is MY_FRIENDSHIP
_ALWAYS = ("Level up when friendship high", "Level with Remoraid in team")
_PLACE = {"Level up at Mt. Coronet": "Mt. Coronet"}


def knows_by(species, level):
    """Level-up moves at or below the level, each once, in the order they're learned"""
    seen = {}
    for lv, move in pkDB[species]["learnset"]:
        if lv <= level:
            seen.pop(move, None)
            seen[move] = None
    return list(seen)


def evolution_works(species, how, level, gender, rank):
    """Whether an EncounterDB evolution method can have happened by this level and split rank. An unknown
    method raises, so new data fails the tests instead of evolving nothing"""
    m = _LV.match(how)
    if m:
        return int(m[2]) <= level and (m[1] is None or m[1] == gender)
    m = _USE.match(how)
    if m:
        return ITEM_RANK.get(_item_name(m[2]), _NEVER) <= rank and (m[1] is None or m[1] == gender)
    m = _HOLD.match(how)
    if m:
        return ITEM_RANK.get(_item_name(m[1]), _NEVER) <= rank
    m = _KNOW.match(how)
    if m:
        return m[1] in knows_by(species, level)
    if how in _ALWAYS:
        return True
    if how in _PLACE:
        return _location_rank(_PLACE[how]) <= rank
    raise ValueError(f"Unknown evolution method {how!r} for {species}")


def evolve(rng, species, level, gender, rank):
    """Follow the evolutions that work, each taken EVOLVE_SHARE of the time, a random one when several do"""
    while True:
        options = [e["name"] for e in _ENCOUNTERS["evolutions"].get(species, ())
                   if evolution_works(species, e["how"], level, gender, rank)]
        if not options or rng.random() >= EVOLVE_SHARE:
            return species
        species = rng.choice(options)


# ─── one Pokemon ────────────────────────────────────────────────────────────────

def _gender(rng, species):
    if pkDB[species].get("genderless"):
        return None
    single = AVAILABILITY["single_gender"].get(species)
    if single:
        return single
    return "Female" if rng.random() < pkDB[species].get("female_share", 0.5) else "Male"


def draw_moves(rng, species, level, rank):
    """Latest 4 level-up moves, each slot sometimes an older one, a TM the split has or a tutor move"""
    learned = knows_by(species, level)
    moves = learned[-4:]
    older = learned[:-4]
    tms = [m for m in pkDB[species]["tms"] if TM_RANK.get(m, _NEVER) <= rank]
    tutors = list(pkDB[species]["tutor"])
    for slot in range(4):
        r = rng.random()
        if r < OLD_MOVE_SHARE:
            pool = older
        elif r < OLD_MOVE_SHARE + TM_SHARE:
            pool = tms
        elif r < OLD_MOVE_SHARE + TM_SHARE + TUTOR_SHARE:
            pool = tutors
        else:
            continue
        pool = [m for m in pool if m not in moves and m in moveDB]
        if not pool:
            continue
        if slot < len(moves):
            moves[slot] = rng.choice(pool)
        else:
            moves.append(rng.choice(pool))
    return moves


def draw_exp(rng, species, level):
    """Total exp somewhere inside the level"""
    table = EXP_TABLE[pkDB[species]["growth"]]
    if level >= MAX_LEVEL:
        return int(table[MAX_LEVEL])
    return int(table[level] + rng.random() * (table[level + 1] - table[level]))


def draw_pokemon(rng, species, level, rank, evolve_it=True, taken_items=()):
    """A Pokemon dict for my side"""
    gender = _gender(rng, species)
    if evolve_it:
        species = evolve(rng, species, level, gender, rank)
        gender = AVAILABILITY["single_gender"].get(species, gender)
        if pkDB[species].get("genderless"):
            gender = None
    item = None
    if rng.random() < ITEM_SHARE:
        pool = [i for i in HELD_ITEMS if ITEM_RANK[i] <= rank and (i in UNLIMITED or i not in taken_items)]
        item = rng.choice(pool) if pool else None
    return {
        "name": species,
        "gender": gender,
        "level": level,
        "ability": rng.choice(pkDB[species]["abilities"]),
        "nature": rng.choice(sorted(natures)),
        "moves": draw_moves(rng, species, level, rank),
        "ivs": {s: rng.randint(0, 31) for s in _STATS},
        "item": item,
        "exp": draw_exp(rng, species, level),
    }


# ─── set teams ──────────────────────────────────────────────────────────────────

SET_SHARE = 0.6  # (your call, 2026-11-19) teams whose members take SetTable sets, the rest stay random


@lru_cache(maxsize=1)
def set_rows():
    """DataBase/SetTable.json's rows, read on the first set team. SearchEngine/sets.py reads the same file,
    but it imports this module, so its reader can't be imported here"""
    return _load("DataBase", "SetTable.json")["rows"]


def learnable(species, level, rank):
    """The moves the sampler lets a Pokemon have: level-up moves up to its level, the TMs picked up by the
    split rank, every tutor move"""
    return set(knows_by(species, level)) | set(pkDB[species]["tutor"]) | {
        m for m in pkDB[species]["tms"] if TM_RANK.get(m, _NEVER) <= rank
    }


def table_set(mon, rank, taken=()):
    """(moves, item) of the first SetTable set a Pokemon dict can have, None when there's none. Its species
    and ability's row for the split comes first, then the earlier splits' rows, latest first, each best
    first. A set fits when every move is learnable at the Pokemon's level (Smeargle sketches any, as in the
    table) and its item, if any, is reachable by then and free: unlimited, or not in taken"""
    rows = set_rows()
    moves = learnable(mon["name"], mon["level"], rank)
    for r in range(rank, -1, -1):
        for entry in rows.get(f"{mon['name']}|{mon['ability']}|{SPLITS[r]}", ()):
            item = entry.get("item")
            if item and (ITEM_RANK.get(item, _NEVER) > rank or (item not in UNLIMITED and item in taken)):
                continue
            if mon["name"] == "Smeargle" or set(entry["moves"]) <= moves:
                return list(entry["moves"]), item
    return None


# ─── a scenario ─────────────────────────────────────────────────────────────────

def species_pool(split):
    """Species EncounterDB offers by a split, before evolving"""
    rank = _rank(split)
    return sorted(s for s, r in SPECIES_RANK.items() if r <= rank)


def trainers_of(split, starter, player):
    """A split's TrainerDB entries, rival variants only for this starter and player"""
    return [
        name for name, e in TRAINERS.items()
        if e["split"] == split
        and e.get("if_starter", starter) == starter
        and e.get("if_player", player) == player
    ]


def draw_scenario(rng, split=None, trainer=None, size=None):
    """A scenario dict. rng is a random.Random, split None draws one, trainer fixes the foe, size fixes
    my team's size (a pool too small for it gives fewer)"""
    starter = rng.choice(_ENCOUNTERS["starters"])
    player = rng.choice(GENDERS)
    if trainer is None:
        split = split or rng.choice(SPLITS)
        trainer = rng.choice(trainers_of(split, starter, player))
    else:
        split = TRAINERS[trainer]["split"]
        starter = TRAINERS[trainer].get("if_starter", starter)
        player = TRAINERS[trainer].get("if_player", player)
    rank = _rank(split)
    top = top_level(trainer)
    pool = species_pool(split)
    every = sorted(pkDB)

    drawn = rng.randint(1, 6)
    size = drawn if size is None else size
    team, lines, items = [], set(), set()
    if rng.random() < STARTER_SHARE:
        lines.add(line_of(starter))
        team.append((starter, True))
    for _ in range(1000):  # a pool with fewer lines than the size just gives a smaller team
        if len(team) >= size:
            break
        robust = rng.random() < ROBUST_SHARE
        species = rng.choice(every if robust else pool)
        if line_of(species) in lines:
            continue
        lines.add(line_of(species))
        team.append((species, not robust))

    sets = rng.random() < SET_SHARE
    my_team = []
    for species, evolve_it in team:
        level = min(MAX_LEVEL, SPLIT_TOP[split], max(1, top + rng.randint(-LEVEL_BELOW, LEVEL_ABOVE)))
        mon = draw_pokemon(rng, species, level, rank, evolve_it, items)
        found = table_set(mon, rank, items) if sets else None
        if found:
            mon["moves"], mon["item"] = found
        if mon["item"]:
            items.add(mon["item"])
        my_team.append(mon)
    for mon in my_team:
        mon["worth"] = rng.choice(WORTH_SPREAD)
    return {"trainer": trainer, "split": split, "starter": starter, "player": player, "sets": sets,
            "my_team": my_team}


def scenario(seed, split=None, trainer=None, size=None):
    """The scenario for a seed: the same seed always gives the same one"""
    return draw_scenario(random.Random(seed), split, trainer, size)


def scenario_battle(scn) -> np.ndarray:
    """A fresh battle array for a scenario"""
    entry = TRAINERS[scn["trainer"]]
    return build_battle(
        scn["my_team"], entry["team"], entry.get("trainer_items", []), entry.get("terrain", "plain"),
    )


# ─── the bench set ──────────────────────────────────────────────────────────────

BOSS = re.compile(r"^(Gym Leader|Barry|Lucas|Dawn|Commander|Galactic Boss|Elite Four|Champion) ")
BENCH_PATH = os.path.join(_ROOT, "NeuralNetwork", "data", "bench_set.json")
BENCH_SEED = 20_261_115
ROARK_SET = 300
COST_SAMPLE = 12  # per split
BOSS_SHARE = 0.4


def is_boss(trainer):
    """Gym Leaders, rivals, Galactic commanders and Cyrus, the Elite Four, the Champion"""
    return BOSS.match(trainer) is not None


_VARIANT = re.compile(r"-(?:[PTC]|\d)$")  # Barry 2-P / -T / -C, Champion Cynthia 1-1 to 1-4
LEADER_WEIGHT = 3  # Gym Leaders and the Champion against the other bosses


def fight_name(trainer):
    """A trainer without its variant: Barry 2-P -> Barry 2, Champion Cynthia 1-3 -> Champion Cynthia 1"""
    return _VARIANT.sub("", trainer)


def _boss_fights(names):
    """{fight: [its variants], weight} for a split's bosses, a rival's three variants as one fight"""
    fights = {}
    for t in names:
        if is_boss(t):
            fights.setdefault(fight_name(t), []).append(t)
    weights = [LEADER_WEIGHT if f.startswith(("Gym Leader", "Champion")) else 1 for f in fights]
    return list(fights.values()), weights


def _named_draws(rng, split, n, boss_share, prefix, keep):
    """n scenarios of a split that keep(scenario, seed) accepts, boss_share of the draws against a boss,
    named prefix-001 and up. The seed comes from rng, so a whole set repeats"""
    names = [t for t, e in TRAINERS.items() if e["split"] == split]
    fights, weights = _boss_fights(names)
    others = [t for t in names if not is_boss(t)]
    out = {}
    while len(out) < n:
        if rng.random() < boss_share and fights:
            trainer = rng.choice(rng.choices(fights, weights)[0])
        else:
            trainer = rng.choice(others)
        scn = draw_scenario(rng, trainer=trainer)
        if keep(scn, rng.randrange(2**31)):
            out[f"{prefix}-{len(out) + 1:03d}"] = scn
    return out


def make_bench_set(keep=lambda scn, seed: True):
    """Stage A's Roark-split set and a cost sample from every split, the scenarios keep accepts
    (NeuralNetwork/make_bench_set.py drops the nearly decided ones). Seeded: the same code gives the
    same set. Once written, the file is the set, so later sampler changes don't move it"""
    rng = random.Random(BENCH_SEED)
    return {
        "_doc": "NN_PLAN Step 2 bench set, written by python -m NeuralNetwork.make_bench_set. Names only.",
        "sampler_version": SAMPLER_VERSION,
        "roark": _named_draws(rng, "Roark", ROARK_SET, BOSS_SHARE, "Roark", keep),
        "cost_sample": {
            k: v for split in SPLITS
            for k, v in _named_draws(rng, split, COST_SAMPLE, 0.5, f"cost-{split}", keep).items()
        },
    }


CONTESTED_PATH = os.path.join(_ROOT, "NeuralNetwork", "data", "contested_set.json")
CONTESTED_SEED = 20_261_116
CONTESTED_SET = 300


def make_contested_set(keep):
    """Gate 2's contested Roark-split set (NN_PLAN Step 7): CONTESTED_SET scenarios keep accepts
    (NeuralNetwork/make_bench_set.py --contested keeps arena.contested ones, not in the bench set), drawn
    like the bench set's Roark part from another seed"""
    rng = random.Random(CONTESTED_SEED)
    return {
        "_doc": "NN_PLAN Step 7 contested set, written by python -m NeuralNetwork.make_bench_set --contested. "
                "32-rollout win share from the start above 0 and at most 0.5.",
        "sampler_version": SAMPLER_VERSION,
        "roark": _named_draws(rng, "Roark", CONTESTED_SET, BOSS_SHARE, "Contested", keep),
    }


def make_contested_split(keep, split):
    """Stage B's contested scenarios for a split past Roark (NN_PLAN Step 7): CONTESTED_SET that keep accepts,
    drawn like Roark's from a seed of the split's own, named Contested-<split>-001 and up"""
    rng = random.Random(CONTESTED_SEED + 1 + SPLITS.index(split))
    return _named_draws(rng, split, CONTESTED_SET, BOSS_SHARE, f"Contested-{split}", keep)


def load_contested_set():
    """{"roark": {name: scenario}, one such key per split drawn (the split's name in lower case), "estimates":
    {name: [win share, mean value]}}. Refuses another sampler's"""
    with open(CONTESTED_PATH, encoding="utf-8") as f:
        bench = json.load(f)
    if bench.get("sampler_version") != SAMPLER_VERSION:
        raise ValueError(f"{CONTESTED_PATH} was drawn by sampler version {bench.get('sampler_version')}, this "
                         f"code is version {SAMPLER_VERSION}: redraw it (make_bench_set --contested)")
    return bench


CONTESTED_EXTRA_PATH = os.path.join(_ROOT, "NeuralNetwork", "data", "contested_extra.json")
CONTESTED_EXTRA_SEED = 2_026_112_200
CONTESTED_EXTRA = 1200  # per split, so the loop's arena has 1,500 per split (NN_PLAN Step 8)


def make_contested_extra(keep, split):
    """The loop's extra contested scenarios for a split (NN_PLAN Step 8): CONTESTED_EXTRA that keep accepts,
    drawn like the contested set's from a seed of their own, named Extra-<split>-001 and up"""
    rng = random.Random(CONTESTED_EXTRA_SEED + SPLITS.index(split))
    return _named_draws(rng, split, CONTESTED_EXTRA, BOSS_SHARE, f"Extra-{split}", keep)


def load_contested_extra():
    """{split name in lower case: {name: scenario}, "estimates": {name: [win share, mean value]}}, like
    load_contested_set. Refuses another sampler's"""
    with open(CONTESTED_EXTRA_PATH, encoding="utf-8") as f:
        extra = json.load(f)
    if extra.get("sampler_version") != SAMPLER_VERSION:
        raise ValueError(f"{CONTESTED_EXTRA_PATH} was drawn by sampler version "
                         f"{extra.get('sampler_version')}, this code is version {SAMPLER_VERSION}: redraw it "
                         "(make_bench_set --contested-extra)")
    return extra


def load_bench_set():
    """{"roark": {name: scenario}, "cost_sample": {name: scenario}}. Refuses a set from another sampler"""
    with open(BENCH_PATH, encoding="utf-8") as f:
        bench = json.load(f)
    if bench.get("sampler_version", 1) != SAMPLER_VERSION:
        raise ValueError(f"{BENCH_PATH} was drawn by sampler version {bench.get('sampler_version', 1)}, this "
                         f"code is version {SAMPLER_VERSION}: redraw it (python -m NeuralNetwork.make_bench_set)")
    return bench
