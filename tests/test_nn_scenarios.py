"""NeuralNetwork/scenarios.py: the availability table covers the data, and sampled scenarios are valid and build"""
import json
import os
import pytest
from DataBase.loader import pkDB, moveDB, abDB, itemDB
from NeuralNetwork import scenarios as S
from Utils.exp_tables import EXP_TABLE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(*path):
    with open(os.path.join(ROOT, *path), encoding="utf-8") as f:
        return json.load(f)


ENCOUNTERS = _load("DataBase", "EncounterDB.json")
ITEM_PLACES = _load("DataBase", "ItemLocationDB.json")["locations"]
PER_SPLIT = 40


def test_availability_covers_every_location():
    """Every EncounterDB and ItemLocationDB location has a split (or null), and only those are listed"""
    locations = S.AVAILABILITY["locations"]
    assert set(locations) == set(ENCOUNTERS["locations"]) | set(ITEM_PLACES)
    assert set(locations.values()) <= set(S.SPLITS) | {None}
    assert set(S.AVAILABILITY["judged"]) <= set(locations)


def test_availability_names_exist():
    methods = {slot["method"].split(" (")[0] for slots in ENCOUNTERS["locations"].values() for slot in slots}
    assert set(S.AVAILABILITY["methods"]) <= methods
    assert set(S.AVAILABILITY["evolution_items"]) <= set(itemDB)
    assert set(S.AVAILABILITY["item_spelling"].values()) <= set(itemDB)
    assert set(S.AVAILABILITY["single_gender"]) <= set(pkDB)
    assert not any(pkDB[s].get("genderless") for s in S.AVAILABILITY["single_gender"])
    assert S.AVAILABILITY["single_gender"]["Chansey"] == "Female"
    assert S.AVAILABILITY["single_gender"]["Tauros"] == "Male"


def test_every_evolution_method_parses_and_its_item_is_placed():
    for species, evolutions in ENCOUNTERS["evolutions"].items():
        for evo in evolutions:
            S.evolution_works(species, evo["how"], 100, "Female", len(S.SPLITS) - 1)
            m = S._USE.match(evo["how"]) or S._HOLD.match(evo["how"])  # pylint: disable=protected-access
            if m:
                item = S._item_name(m.groups()[-1])  # pylint: disable=protected-access
                assert item in itemDB and S.ITEM_RANK.get(item, len(S.SPLITS)) < len(S.SPLITS), item


def test_species_pools_grow_by_split():
    pools = [set(S.species_pool(s)) for s in S.SPLITS]
    assert all(a <= b for a, b in zip(pools, pools[1:]))
    assert {"Turtwig", "Chimchar", "Piplup", "Starly", "Bidoof"} <= pools[0]
    # The level-70 legendaries wait for a split whose cap fits them
    assert "Mewtwo" not in pools[-2] and "Mewtwo" in pools[-1]
    assert "Gible" not in pools[0]


def test_evolutions_follow_the_split():
    """Moon Stone evolutions need the stone placed, levels need the level"""
    assert S.evolution_works("Turtwig", "Lv. 18", 18, "Male", 0)
    assert not S.evolution_works("Turtwig", "Lv. 18", 17, "Male", 0)
    assert not S.evolution_works("Burmy", "Female Plant Cloak Lv. 20", 30, "Male", 0)
    assert S.evolution_works("Gligar", "Night Level up holding Razor Fang", 30, "Male", S.SPLITS.index("Wake"))
    assert not S.evolution_works("Gligar", "Night Level up holding Razor Fang", 30, "Male", 0)


@pytest.mark.parametrize("split", S.SPLITS)
def test_scenarios_are_valid_and_build(split):
    """Each sampled scenario's team is legal for its split and builds a battle"""
    for seed in range(PER_SPLIT):
        scn = S.scenario(seed, split)
        assert scn["split"] == split and S.TRAINERS[scn["trainer"]]["split"] == split
        trainer = S.TRAINERS[scn["trainer"]]
        assert trainer.get("if_starter", scn["starter"]) == scn["starter"]
        assert trainer.get("if_player", scn["player"]) == scn["player"]
        team = scn["my_team"]
        assert 1 <= len(team) <= 6
        assert len({S.line_of(p["name"]) for p in team}) == len(team)
        top = S.top_level(scn["trainer"])
        rank = S.SPLITS.index(split)
        held = [p["item"] for p in team if p["item"]]
        assert len(held) == len(set(held))
        for p in team:
            _check_pokemon(p, top, rank)
        S.scenario_battle(scn)


def _check_pokemon(p, top, rank):
    entry = pkDB[p["name"]]
    level = p["level"]
    assert max(1, top - S.LEVEL_BELOW) <= level <= min(100, top + S.LEVEL_ABOVE)
    assert p["ability"] in entry["abilities"] and p["ability"] in abDB
    moves = p["moves"]
    assert 1 <= len(moves) <= 4 and len(moves) == len(set(moves)) and set(moves) <= set(moveDB)
    learnable = set(S.knows_by(p["name"], level)) | set(entry["tutor"]) | {
        m for m in entry["tms"] if S.TM_RANK[m] <= rank
    }
    assert set(moves) <= learnable, (p["name"], moves)
    if entry.get("genderless"):
        assert p["gender"] is None
    else:
        assert p["gender"] == S.AVAILABILITY["single_gender"].get(p["name"], p["gender"]) in S.GENDERS
    if p["item"]:
        assert p["item"] in S.HELD_ITEMS and S.ITEM_RANK[p["item"]] <= rank
    table = EXP_TABLE[entry["growth"]]
    assert table[level] <= p["exp"] and (level == 100 or p["exp"] < table[level + 1])
    assert all(0 <= v <= 31 for v in p["ivs"].values())


def test_every_trainer_builds_with_a_sampled_team():
    for i, trainer in enumerate(S.TRAINERS):
        scn = S.scenario(i, trainer=trainer)
        assert scn["trainer"] == trainer
        S.scenario_battle(scn)


def test_same_seed_same_scenario():
    assert S.scenario(123) == S.scenario(123)
    assert S.scenario(5, "Byron") == S.scenario(5, "Byron")
    assert len({json.dumps(S.scenario(seed)) for seed in range(20)}) == 20
    assert json.loads(json.dumps(S.scenario(9))) == S.scenario(9)  # plain JSON


def test_sampling_leaves_the_rng_alone():
    """Scenarios use their own random.Random, so drawing one doesn't move the global RNG"""
    import random  # pylint: disable=import-outside-toplevel
    random.seed(1)
    expected = random.random()
    random.seed(1)
    S.scenario(3)
    assert random.random() == expected
