"""Every JSON database entry converts to its array form, and saved teams build"""
import json
import os
import re
import pytest
from DataBase.loader import moveDB, abDB, itemDB, pkDB
from DataBase.support import NOT_IMPLEMENTED, team_lacks, trainer_lacks
from Models.move import Moves
from Models.ability import ability_to_np
from Models.item import item_to_np
from Models.pokemon import Pokemon
from Models.idx_const import MOVE_STRIDE, AB_LEN, ITEM_LEN, POK_LEN, Move, Item
from Models.helper import HoldEffect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Moves in MoveDB.json whose VolStatus/SideCondition/damage type isn't in the engine yet. They
# must still fail to convert: once you implement one, test_move_converts fails and tells you to
# drop it from this set. Trainer and box Pokemon using them are skipped the same way.
UNSUPPORTED_MOVES = set()


def _load_json(*parts):
    with open(os.path.join(ROOT, *parts), "r", encoding="utf-8") as f:
        return json.load(f)


def _team_entry_to_pokemon(entry):
    """Same conversion backend/main.py does for TrainerDB and box entries"""
    return Pokemon(
        entry["name"], entry.get("gender"), entry["level"], entry["ability"],
        entry.get("nature", "Hardy"), [m for m in entry["moves"] if m],
        ivs=entry.get("ivs"), item=entry.get("item"),
    )


def _failures(items, check):
    """Runs check(item) on every item, returns {label: error} for the ones that raise or fail"""
    bad = {}
    for label, item in items:
        try:
            check(item)
        except Exception as e:
            bad[label] = repr(e)
    return bad


def _move_block(entry):
    return Moves(entry).to_array()


def _species_block(name):
    return Pokemon(name, "Male", 50, "Blaze", "Hardy", ["Tackle"]).to_np()


def _team_block(entry):
    return _team_entry_to_pokemon(entry).to_np()


def _block_check(convert, length):
    """Converted block has the right length and a non-zero id (0 means an empty slot)"""
    def check(entry):
        arr = convert(entry)
        assert arr.shape == (length,) and arr[0] != 0, arr[:1]
    return check


def test_move_converts():
    """Every MoveDB entry → move block, and every UNSUPPORTED_MOVES entry still fails"""
    check = _block_check(_move_block, MOVE_STRIDE)
    supported = [(n, moveDB[n]) for n in sorted(moveDB) if n not in UNSUPPORTED_MOVES]
    assert not _failures(supported, check)
    unsupported = [(n, moveDB[n]) for n in sorted(UNSUPPORTED_MOVES)]
    converts = set(UNSUPPORTED_MOVES) - set(_failures(unsupported, check))
    assert not converts, f"Implemented now, drop from UNSUPPORTED_MOVES: {sorted(converts)}"


def test_ability_converts():
    """Every AbilitiesDB entry → ability block"""
    items = [(n, abDB[n]) for n in sorted(abDB)]
    assert not _failures(items, _block_check(ability_to_np, AB_LEN))


def test_item_converts():
    """Every ItemDB entry → item block"""
    items = [(n, itemDB[n]) for n in sorted(itemDB)]
    assert not _failures(items, _block_check(item_to_np, ITEM_LEN))


def test_item_hold_effects():
    """Every ItemDB entry has a hold effect, or "none" for the ones with no battle effect (those have a
    Fling power and no `when`), and the per-type ones (type items, resist berries) carry their type"""
    typed = (HoldEffect.TYPE_BOOST, HoldEffect.WEAKEN_SE, HoldEffect.WEAKEN_NORMAL)
    def check(entry):
        arr = item_to_np(entry)
        effect, effect_type = arr[Item.HOLD_EFFECT - Item.ID], arr[Item.EFFECT_TYPE - Item.ID]
        if entry["hold_effect"] == "none":
            assert effect == HoldEffect.NONE and "when" not in entry and entry["fling_power"] > 0
        else:
            assert effect != 0
        assert (effect_type != 0) == (effect in typed), (effect, effect_type)
    items = [(n, itemDB[n]) for n in sorted(itemDB)]
    assert not _failures(items, check)


def test_species_converts():
    """Every species in PkDB can be built and serialised"""
    items = [(n, n) for n in sorted(pkDB)]
    assert not _failures(items, _block_check(_species_block, POK_LEN))


def _team_items(entries, label):
    """(label, entry) for the team entries that don't use an unsupported move"""
    return [
        (f"{label}-{i}-{e['name']}", e) for i, e in enumerate(entries)
        if not set(e["moves"]) & UNSUPPORTED_MOVES
    ]


TRAINER_DB = _load_json("DataBase", "TrainerDB.json")
SUPPORTED_TRAINERS = {name: t for name, t in TRAINER_DB.items() if not team_lacks(t["team"])}


def test_trainer_pokemon_build():
    """Every Pokemon of a supported trainer builds, catches typos in names/moves/items/abilities"""
    items = [
        it for trainer, data in SUPPORTED_TRAINERS.items() for it in _team_items(data["team"], trainer)
    ]
    assert len(SUPPORTED_TRAINERS) >= 34
    assert not _failures(items, _block_check(_team_block, POK_LEN))


def test_unsupported_trainers_lack_something_real():
    """A name team_lacks gives is missing from its database or in NOT_IMPLEMENTED, and NOT_IMPLEMENTED
    only has names MoveDB / AbilitiesDB know (a typo there would hide nothing)"""
    assert NOT_IMPLEMENTED <= set(moveDB) | set(abDB), sorted(NOT_IMPLEMENTED - set(moveDB) - set(abDB))
    known = set(moveDB) | set(itemDB) | set(abDB)
    wrong = {
        name: lack for name, t in TRAINER_DB.items() for lack in team_lacks(t["team"])
        if lack in known and lack not in NOT_IMPLEMENTED
    }
    assert not wrong


def test_trainer_lacks(monkeypatch):
    """Moves and held items the databases don't have, NOT_IMPLEMENTED ones, unknown trainer items"""
    foe = {"name": "Squirtle", "level": 5, "ability": "Torrent", "moves": ["Tackle", "Tail Whip", "", ""]}
    team = [
        {**foe, "moves": ["Tackle", "Twister", "", ""], "item": "Rocky Helmet"},
        {**foe, "ability": "Color Change"},
    ]
    monkeypatch.setattr("DataBase.support.NOT_IMPLEMENTED", frozenset({"Color Change"}))
    assert trainer_lacks(team, ["Potion", "X Attack"]) == [
        "Color Change", "Rocky Helmet", "Twister", "X Attack"
    ]
    assert not trainer_lacks([foe], ["Full Restore"])


def test_trainer_db_shape():
    """Each trainer has a sprite, a split and 1-6 Pokemon, and the splits come in story order"""
    splits = ["Roark", "Gardenia", "Fantina", "Maylene", "Wake", "Byron", "Candice", "Volkner", "Champion"]
    for trainer, data in TRAINER_DB.items():
        assert "sprite" in data, trainer
        assert data["split"] in splits, trainer
        assert 1 <= len(data["team"]) <= 6, trainer
        for p in data["team"]:
            assert len(p["moves"]) <= 4, (trainer, p["name"])
    assert list(dict.fromkeys(t["split"] for t in TRAINER_DB.values())) == splits


# The starter each rival has, by the starter you chose (the sheet's ROARK SPLIT tab, "IF YOU CHOSE ...").
# Barry takes the one that beats yours, Lucas / Dawn the one left. The key's letter is Barry's rule for
# all of them, so it's wrong for Lucas and Dawn: Lucas 1-P has Turtwig, met if you chose Chimchar
RIVAL_STARTER = {
    "Barry": {"Turtwig": "Chimchar", "Chimchar": "Piplup", "Piplup": "Turtwig"},
    "Lucas": {"Turtwig": "Piplup", "Chimchar": "Turtwig", "Piplup": "Chimchar"},
    "Dawn": {"Turtwig": "Piplup", "Chimchar": "Turtwig", "Piplup": "Chimchar"},
}


def _rival_entries():
    return {name: t for name, t in TRAINER_DB.items() if name.split()[0] in RIVAL_STARTER}


def _rival_fights():
    """'Barry 4' -> its variants' keys"""
    fights = {}
    for name in _rival_entries():
        fights.setdefault(name.rsplit("-", 1)[0], []).append(name)
    return fights


def test_rival_variants_match_the_starter():
    """if_starter on every rival variant says which team the sheet gives that starter, evolved or not"""
    rivals = _rival_entries()
    lines = {s: line for line in _load_json("DataBase", "EncounterDB.json")["evolution_lines"] for s in line}
    assert len(_rival_fights()) == 15
    for name, trainer in rivals.items():
        species = {p["name"] for p in trainer["team"]}
        assert species & set(lines[RIVAL_STARTER[name.split()[0]][trainer["if_starter"]]]), name
    others = [name for name, t in TRAINER_DB.items() if name not in rivals and "if_starter" in t]
    assert not others


@pytest.mark.parametrize("starter", ["Turtwig", "Chimchar", "Piplup"])
def test_a_starter_leaves_one_of_each_rival(starter):
    """A starter leaves one variant of every rival fight. Choosing a gender then drops Lucas's or Dawn's"""
    left = {
        name: t for name, t in TRAINER_DB.items() if t.get("if_starter") == starter
    }
    fights = _rival_fights()
    assert sorted(name.rsplit("-", 1)[0] for name in left) == sorted(fights)
    for player, dropped in (("Female", "Dawn"), ("Male", "Lucas")):
        names = {n.rsplit("-", 1)[0] for n, t in left.items() if t.get("if_player", player) == player}
        assert names == {f for f in fights if not f.startswith(dropped)}


def test_box_pokemon_build():
    """Every saved box entry builds (the committed file is empty: the app starts with an empty box)"""
    empty = os.path.getsize(os.path.join(ROOT, "UserData", "box.json")) == 0
    items = _team_items([] if empty else _load_json("UserData", "box.json"), "box")
    assert not _failures(items, _block_check(_team_block, POK_LEN))



@pytest.mark.parametrize("name, expected", [
    ("Growl", 1),         # Status: defaults to ignoring type immunity
    ("Sand Attack", 1),
    ("Thunder Wave", 0),  # explicit ignoreImmunity: false
    ("Tackle", 0),        # damaging moves respect immunity
])
def test_ignore_immunity_flag(name, expected):
    """Move.IGNORE_IMMUNITY follows Showdown's ignoreImmunity default"""
    assert Moves(moveDB[name]).to_array()[Move.IGNORE_IMMUNITY] == expected


def test_growth_is_gen4():
    """Gen IV Growth raises only Sp. Atk (RP sheet, Showdown gen4 mod)"""
    arr = Moves(moveDB["Growth"]).to_array()
    assert (arr[Move.BOOST_ATK], arr[Move.BOOST_SPATK]) == (0, 1)


def test_gen4_status_sound_moves_hit_the_substitute():
    """Sound moves only bypass a Substitute from Gen VI (Showdown gen5 mod strips the flag);
    Roar keeps it like Whirlwind"""
    bad = [n for n, m in moveDB.items()
           if m["category"] == "Status" and m.get("flags", {}).get("sound")
           and m["flags"].get("bypass_sub") and n != "Roar"]
    assert not bad, bad


@pytest.mark.parametrize("name, stats", [
    ("Azumarill", (110, 50, 80, 80, 80, 50)),
    ("Sudowoodo", (90, 115, 125, 30, 75, 30)),
    ("Qwilfish", (65, 95, 95, 45, 55, 95)),
    ("Delibird", (45, 85, 50, 110, 50, 110)),
    ("Mothim", (70, 70, 50, 110, 50, 100)),
    ("Cresselia", (120, 70, 120, 75, 130, 85)),
])
def test_base_stats_are_rp_complete(name, stats):
    """The RP sheet's DEX tab, COM line (these species held Classic or vanilla numbers)"""
    assert tuple(pkDB[name]["base stats"].values()) == stats


def test_species_learnsets():
    """Every species has level-up moves in level order, and a move the engine has uses MoveDB's spelling"""
    def move_key(name):
        return re.sub(r"[^a-z0-9]", "", name.lower())
    spelling = {move_key(name): name for name in moveDB}
    def check(entry):
        levels = [level for level, _ in entry["learnset"]]
        assert levels and levels == sorted(levels) and levels[0] >= 1 and levels[-1] <= 100, levels
        wrong = [move for _, move in entry["learnset"] if spelling.get(move_key(move), move) != move]
        assert not wrong, wrong
    assert not _failures(sorted(pkDB.items()), check)


def test_species_tms():
    """Every species has a TM/HM list (RP sheet DEX tab) of MoveDB moves that ItemLocationDB places
    as a TM or HM, with no repeats. Mew learns all 100"""
    with open(os.path.join(ROOT, "DataBase", "ItemLocationDB.json"), encoding="utf-8") as f:
        places = json.load(f)["locations"].values()
    taught = {e["move"] for entries in places for e in entries if e["kind"] in ("tm", "hm")}
    def check(entry):
        tms = entry["tms"]
        assert len(tms) == len(set(tms)) and set(tms) <= taught and set(tms) <= set(moveDB), tms
    assert not _failures(sorted(pkDB.items()), check)
    assert set(pkDB["Mew"]["tms"]) == taught and len(taught) == 100
    assert pkDB["Magikarp"]["tms"] == [] and "Earthquake" in pkDB["Garchomp"]["tms"]


def test_species_wild_items_and_female_share():
    """wild_items (RP sheet DEX tab): [item, chance %] pairs, ItemDB's spelling for every item ItemDB has.
    female_share (same tab) only on two-gender species, between 0 and 1"""
    spelled = {re.sub(r"[^A-Z0-9]", "", k.upper()): k for k in itemDB}
    def check(entry):
        for item, chance in entry["wild_items"]:
            assert spelled.get(re.sub(r"[^A-Z0-9]", "", item.upper()), item) == item, item
            assert chance in (1, 5, 50, 100), chance
        if "female_share" in entry:
            assert not entry.get("genderless") and 0 < entry["female_share"] < 1
    assert not _failures(sorted(pkDB.items()), check)
    assert pkDB["Butterfree"]["wild_items"] == [["Silver Powder", 5]]
    assert pkDB["Parasect"]["wild_items"] == [["Tiny Mushroom", 50], ["Big Mushroom", 5]]
    assert pkDB["Bulbasaur"]["female_share"] == 0.125 and "female_share" not in pkDB["Chansey"]
    assert pkDB["Heatran"]["female_share"] == 0.5  # [SD]'s default ratio; the sheet says genderless


def test_genderless_species():
    """[SD] pokedex gender "N" and [pp] GENDER_RATIO_NO_GENDER agree on every species, forms included"""
    assert {name for name, entry in pkDB.items() if entry.get("genderless") is True} == {
        "Magnemite", "Magneton", "Magnezone", "Voltorb", "Electrode", "Staryu", "Starmie", "Ditto",
        "Porygon", "Porygon2", "Porygon_z", "Articuno", "Zapdos", "Moltres", "Mewtwo", "Mew", "Unown",
        "Raikou", "Entei", "Suicune", "Lugia", "Ho_oh", "Celebi", "Shedinja", "Lunatone", "Solrock",
        "Baltoy", "Claydol", "Beldum", "Metang", "Metagross", "Regirock", "Regice", "Registeel", "Kyogre",
        "Groudon", "Rayquaza", "Jirachi", "Deoxys", "Deoxys_attack", "Deoxys_defense", "Deoxys_speed",
        "Bronzor", "Bronzong", "Rotom", "Rotom_heat", "Rotom_wash", "Rotom_frost", "Rotom_fan", "Rotom_mow",
        "Uxie", "Mesprit", "Azelf", "Dialga", "Palkia", "Regigigas", "Giratina", "Giratina_origin",
        "Phione", "Manaphy", "Darkrai", "Shaymin", "Shaymin_sky", "Arceus",
    }
    assert not any("genderless" in entry and entry["genderless"] is not True for entry in pkDB.values())


def test_trainer_genders_follow_the_species():
    """A trainer's Pokemon has no gender only if its species has none"""
    def check(entry):
        assert (not entry.get("gender")) == bool(pkDB[entry["name"]].get("genderless")), entry["gender"]
    trainers = _load_json("DataBase", "TrainerDB.json")
    team = [(f"{name} {m['name']}", m) for name, trainer in trainers.items() for m in trainer["team"]]
    assert not _failures(team, check)


ENCOUNTER_DB = _load_json("DataBase", "EncounterDB.json")


def test_encounter_db_species_exist():
    """Every Pokemon in EncounterDB.json is in PkDB"""
    entries = [
        (f"{location}/{table['method']}", mon["name"])
        for location, tables in ENCOUNTER_DB["locations"].items()
        for table in tables
        for mon in table["mons"]
    ]
    assert not [entry for entry in entries if entry[1] not in pkDB]
    assert not [name for name in ENCOUNTER_DB["starters"] if name not in pkDB]


def test_encounter_db_has_every_species_in_one_evolution_line():
    """The species clause can place every species. 247 lines is what the sheet and Showdown both give"""
    lines = ENCOUNTER_DB["evolution_lines"]
    species = [name for line in lines for name in line]
    assert len(lines) == 247
    assert len(species) == len(set(species)) and set(species) == set(pkDB)


@pytest.mark.parametrize("member, line", [
    ("Eevee", {"Eevee", "Vaporeon", "Jolteon", "Flareon", "Espeon", "Umbreon", "Leafeon", "Glaceon"}),
    ("Wurmple", {"Wurmple", "Silcoon", "Beautifly", "Cascoon", "Dustox"}),  # branches
    ("Tyrogue", {"Tyrogue", "Hitmonlee", "Hitmonchan", "Hitmontop"}),
    ("Pikachu", {"Pichu", "Pikachu", "Raichu"}),                            # a baby
    ("Poliwag", {"Poliwag", "Poliwhirl", "Poliwrath", "Politoed"}),         # the sheet's typo
    ("Skiploom", {"Hoppip", "Skiploom", "Jumpluff"}),
    ("Wormadam_trash", {"Burmy", "Wormadam", "Wormadam_sandy", "Wormadam_trash", "Mothim"}),  # forms
    ("Rotom_mow", {"Rotom", "Rotom_heat", "Rotom_wash", "Rotom_frost", "Rotom_fan", "Rotom_mow"}),
    ("Manaphy", {"Manaphy"}),                                               # no evolution to Phione
    ("Phione", {"Phione"}),
    ("Nidoran_f", {"Nidoran_f", "Nidorina", "Nidoqueen"}),                  # the two are separate
    ("Nidoran_m", {"Nidoran_m", "Nidorino", "Nidoking"}),
])
def test_encounter_db_evolution_lines(member, line):
    """Branches, babies, forms and the near misses land in the right line"""
    assert set(next(l for l in ENCOUNTER_DB["evolution_lines"] if member in l)) == line


def test_encounter_db_tables_have_pokemon():
    """No empty tables or locations"""
    locations = ENCOUNTER_DB["locations"]
    assert all(locations.values())
    assert not [(name, t["method"]) for name, tables in locations.items() for t in tables if not t["mons"]]


def test_encounter_db_rates_fit_their_table():
    """A table's Pokemon all have the same number of rates: morning/day/night for grass, caves and the
    ground, one per Pokemon on a rod, none for a gift. No Rods table is left unsplit"""
    bad = []
    for name, tables in ENCOUNTER_DB["locations"].items():
        for t in tables:
            counts = {len(mon.get("rates", [])) for mon in t["mons"]}
            time_of_day = t["method"].startswith(("Grass", "Cave", "Ground", "Lost Tower"))
            rod = t["method"].endswith((" Rod (10)", " Rod (25)", " Rod (50)"))
            if len(counts) > 1 or (time_of_day and counts != {3}) or (rod and counts != {1}):
                bad.append((name, t["area"], t["method"], counts))
            if t["method"].startswith("Rods"):
                bad.append((name, t["area"], t["method"], "not split"))
    assert not bad


def test_encounter_db_evolutions_stay_in_the_line():
    """Every evolution is to a PkDB species of the same line, and says how"""
    line_of = {name: i for i, line in enumerate(ENCOUNTER_DB["evolution_lines"]) for name in line}
    bad = [
        (name, target["name"])
        for name, targets in ENCOUNTER_DB["evolutions"].items()
        for target in targets
        if target["name"] not in pkDB or line_of[target["name"]] != line_of[name] or not target["how"]
    ]
    assert not bad
    assert [t["name"] for t in ENCOUNTER_DB["evolutions"]["Kirlia"]] == ["Gardevoir", "Gallade"]
    assert len(ENCOUNTER_DB["evolutions"]["Eevee"]) == 7 and "Venusaur" not in ENCOUNTER_DB["evolutions"]


def test_encounter_db_is_by_met_location():
    """Locations are [pp]'s met locations, not the sheet's blocks or section titles"""
    locations = ENCOUNTER_DB["locations"]
    for not_a_location in ("Route 204 (South)", "Lost Tower", "Areas 1 and 2", "Area 1 And 2",
                           "Changing Pokemon", "Post Game", "Bicycle Shop", "Mt Coronet",
                           "Trainer School", "Galactic Building", "Hall Of Origin"):
        assert not_a_location not in locations
    assert {t["area"] for t in locations["Route 204"]} == {"South", "North"}
    assert {"East", "West"} <= {t["area"] for t in locations["Route 211"]}
    assert {"North", "South"} <= {t["area"] for t in locations["Route 210"]}
    assert any("Lost Tower" in t["method"] for t in locations["Route 209"])
    assert "Great Marsh" in locations and "Trainers' School" in locations


def test_encounter_db_starters():
    """The starters are their own list, not a location's gift table"""
    assert ENCOUNTER_DB["starters"] == ["Turtwig", "Chimchar", "Piplup"]


@pytest.mark.parametrize("species, location, wrong", [
    ("Moltres", "Victory Road", "Route 223"),   # its block is two groups wide, under Route 223's
    ("Heatran", "Stark Mountain", None),        # its method line is in the group on the left
    ("Arceus", "Hall of Origin", "Stark Mountain"),
    ("Manaphy", "Pokémon Mansion", None),
    ("Giratina", "Distortion World", None),     # one column over in the sheet
])
def test_encounter_db_layout_traps(species, location, wrong):
    """Pokemon the grid's layout doesn't put under their heading landed in the right location"""
    def has(name):
        return any(m["name"] == species for t in ENCOUNTER_DB["locations"][name] for m in t["mons"])
    assert has(location)
    assert wrong is None or not has(wrong)


ITEM_LOCATION_DB = _load_json("DataBase", "ItemLocationDB.json")
PICKUPS = [(name, e) for name, entries in ITEM_LOCATION_DB["locations"].items() for e in entries]
# Places with pickups the Tracker shows after a location (the old import_items.py PLACED_AFTER)
PLACED_AFTER = {
    "Hearthome City": "Route 208",
    "Solaceon Town": "Route 209",
    "Veilstone City": "Route 215",
    "Snowpoint City": "Acuity Lakefront",
    "Galactic HQ": "Lake Acuity",
    "Fight Area": "Flower Paradise",
}


def test_item_location_db_is_in_the_trackers_story_order():
    """Every location is a Tracker location or a placed one: EncounterDB's order, with each PLACED_AFTER
    place moved to right after its location"""
    order = [name for name in ENCOUNTER_DB["locations"] if name not in PLACED_AFTER]
    for place, after in PLACED_AFTER.items():
        order.insert(order.index(after) + 1, place)
    names = list(ITEM_LOCATION_DB["locations"])
    assert names == [name for name in order if name in names]


def test_item_location_db_counts_and_ids():
    """Every TM and HM, no plates, and one id per pickup for the run to keep"""
    kinds = [e["kind"] for _, e in PICKUPS]
    assert kinds.count("tm") == 100 and set(kinds) == {"item", "key", "tm"}
    # What the Pokémon tab's locks need (nuzlocke.ts METHOD_NEEDS): the rods and HM03 Surf, once each
    assert sorted(e["item"] for _, e in PICKUPS if e["kind"] == "key") == ["Good Rod", "Old Rod", "Super Rod"]
    assert [e["move"] for _, e in PICKUPS if e["item"] == "HM03"] == ["Surf"]
    ids = [e["id"] for _, e in PICKUPS]
    assert len(ids) == len(set(ids))
    assert not [e["id"] for name, e in PICKUPS if e["id"] != "|".join((name, e["area"], e["item"], e["how"]))]


def test_item_location_db_spells_hold_items_like_itemdb():
    """A hold item ItemDB has is spelled ItemDB's way, so the two can be matched by name"""
    def key(name):
        return "".join(ch for ch in name.lower() if ch.isalnum())
    spelling = {key(name): name for name in itemDB}
    assert not [e["item"] for _, e in PICKUPS if spelling.get(key(e["item"]), e["item"]) != e["item"]]


def test_item_location_db_gift_items_follow_the_gifts():
    """Miracle Seed comes with Bulbasaur in Jubilife, Treecko in Oreburgh and Chikorita in Floaroma"""
    held = [name for name, e in PICKUPS if e["item"] == "Miracle Seed" and e["how"].startswith("Held")]
    assert sorted(held) == ["Floaroma Town", "Jubilife City", "Oreburgh City"]
