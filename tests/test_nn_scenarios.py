"""NeuralNetwork/scenarios.py: the availability table covers the data, and sampled scenarios are valid and build"""
import json
import os
import random
import pytest
from DataBase.loader import pkDB, moveDB, abDB, itemDB
from Models.idx_const import WORTH_CAP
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
    for key in ("berry_trees", "npc_berries", "marts"):
        assert set(S.AVAILABILITY[key]) <= set(S.AVAILABILITY["locations"])
        # ItemDB has only the berries with a battle effect (no Razz or Pinap): the sampler skips the rest
        assert all(i.endswith(" Berry") for items in S.AVAILABILITY[key].values() for i in items)
    assert "Sitrus Berry" in itemDB and "Razz Berry" not in itemDB


def test_items_my_side_can_reach():
    """Berries by their trees and NPCs, wild held items from the first split a holder is caught wild (Covet
    and Thief work from the first split), vanilla mart berries, Pickup by level band, and which ones are
    unlimited"""
    rank = S.SPLITS.index
    assert S.ITEM_RANK["Pecha Berry"] == rank("Roark")      # Wurmple holds it, caught wild in Roark
    assert S.ITEM_RANK["Oran Berry"] == rank("Gardenia")    # trees on Route 205 and Floaroma Town
    assert S.ITEM_RANK["Sitrus Berry"] == rank("Fantina")   # the Route 208 Berry Master, before the trees
    assert S.ITEM_RANK["Mago Berry"] <= rank(S.AVAILABILITY["locations"]["Veilstone City"])
    assert S.ITEM_RANK["Lum Berry"] == rank(S.AVAILABILITY["locations"]["Route 208"])  # the Berry Master
    assert S.ITEM_RANK["Occa Berry"] == rank(S.AVAILABILITY["locations"]["Pastoria City"])
    pickup = S.pickup_ranks()
    assert pickup["King's Rock"] == rank("Roark")  # a Zigzagoon at 11-30, Roark's levels reach 18
    assert pickup["Dusk Stone"] == rank("Fantina")  # band 3 and up, level 31
    assert "Leftovers" not in pickup or pickup["Leftovers"] == len(S.SPLITS)  # level 81, never by Pickup
    assert {"Pecha Berry", "Oran Berry", "Metal Powder", "Leftovers", "Occa Berry", "King's Rock"} <= S.UNLIMITED
    assert "Scope Lens" not in S.UNLIMITED  # one on the ground in Jubilife City
    assert set(S.UNLIMITED) <= set(S.ITEM_RANK)


def test_gender_follows_female_share():
    rng = random.Random(3)

    def gender(species):
        return S.draw_pokemon(rng, species, 10, 0, evolve_it=False)["gender"]

    females = sum(gender("Bulbasaur") == "Female" for _ in range(2000))
    assert 0.10 < females / 2000 < 0.15  # 12.5%
    assert gender("Chansey") == "Female" and gender("Magnemite") is None


def test_bench_set_from_another_sampler_is_refused(monkeypatch, tmp_path):
    old = tmp_path / "bench.json"
    old.write_text(json.dumps({"roark": {}, "cost_sample": {}}), encoding="utf-8")
    monkeypatch.setattr(S, "BENCH_PATH", str(old))
    with pytest.raises(ValueError, match="sampler version"):
        S.load_bench_set()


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
        held = [p["item"] for p in team if p["item"] and p["item"] not in S.UNLIMITED]
        assert len(held) == len(set(held))  # one copy of an item that isn't unlimited
        for p in team:
            _check_pokemon(p, top, rank)
        S.scenario_battle(scn)


def _check_pokemon(p, top, rank):
    entry = pkDB[p["name"]]
    level = p["level"]
    cap = S.SPLIT_TOP[S.SPLITS[rank]]  # the split's level cap
    assert min(cap, max(1, top - S.LEVEL_BELOW)) <= level <= min(100, cap, top + S.LEVEL_ABOVE)
    assert p["ability"] in entry["abilities"] and p["ability"] in abDB
    moves = p["moves"]
    assert 1 <= len(moves) <= 4 and len(moves) == len(set(moves)) and set(moves) <= set(moveDB)
    learnable = set(S.knows_by(p["name"], level)) | set(entry["tutor"]) | {
        m for m in entry["tms"] if S.TM_RANK[m] <= rank
    }
    # A set team's Smeargle has its SetTable set's sketched moves
    assert set(moves) <= learnable or p["name"] == "Smeargle", (p["name"], moves)
    assert p["worth"] in S.WORTH_SPREAD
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


def test_worths_come_from_the_spread_and_the_seed():
    """Gate W1's spread without the Champion split: 125 worths, 0 to the cap. The same seed draws the same
    worths, other seeds other ones"""
    assert len(S.WORTH_SPREAD) == 125 and all(0 <= w <= WORTH_CAP for w in S.WORTH_SPREAD)

    def worths(seed):
        return [p["worth"] for p in S.scenario(seed, "Gardenia")["my_team"]]
    assert worths(11) == worths(11)
    assert len({tuple(worths(seed)) for seed in range(20)}) > 15


def test_worths_are_drawn_after_the_team(monkeypatch):
    """So the spread doesn't move what a seed's team is"""
    before = S.scenario(4, "Byron")
    monkeypatch.setattr(S, "WORTH_SPREAD", (7,))
    after = S.scenario(4, "Byron")
    assert [dict(p, worth=0) for p in before["my_team"]] == [dict(p, worth=0) for p in after["my_team"]]
    assert all(p["worth"] == 7 for p in after["my_team"])


def test_set_teams_take_table_sets():
    """SET_SHARE of the teams take sets: most of their members carry one of their rows' sets. A random team's
    members carry none"""
    rank = S.SPLITS.index("Wake")
    drawn = [S.scenario(seed, "Wake") for seed in range(150)]
    assert 0.5 < sum(s["sets"] for s in drawn) / len(drawn) < 0.7

    def from_table(p):
        return any((e["moves"], e.get("item")) == (p["moves"], p["item"]) for r in range(rank + 1)
                   for e in S.set_rows().get(f"{p['name']}|{p['ability']}|{S.SPLITS[r]}", ()))
    in_sets = [from_table(p) for s in drawn if s["sets"] for p in s["my_team"]]
    in_random = [from_table(p) for s in drawn if not s["sets"] for p in s["my_team"]]
    assert sum(in_sets) / len(in_sets) > 0.8 and sum(in_random) / len(in_random) < 0.05


def test_table_set_takes_the_first_set_that_fits(monkeypatch):
    """Best first: a set needs every move by the Pokemon's level and a free item, then an earlier split's
    row, then none. Smeargle sketches"""
    rank = S.SPLITS.index("Byron")
    level, late = next((lv, m) for lv, m in sorted(pkDB["Garchomp"]["learnset"], reverse=True)
                       if m not in S.learnable("Garchomp", lv - 1, rank))
    early = S.knows_by("Garchomp", level - 1)[-3:]
    one_copy = next(i for i in S.HELD_ITEMS if i not in S.UNLIMITED and S.ITEM_RANK[i] <= rank)
    endless = next(i for i in S.HELD_ITEMS if i in S.UNLIMITED and S.ITEM_RANK[i] <= rank)
    rows = {
        "Garchomp|Sand Veil|Byron": [
            {"moves": early + [late], "item": None},  # a move it learns one level later
            {"moves": early, "item": one_copy},
            {"moves": early, "item": endless},
        ],
        "Garchomp|Sand Veil|Wake": [{"moves": early[:2]}],
        "Smeargle|Own Tempo|Byron": [{"moves": ["Spore", "Earthquake"], "item": None}],
    }
    monkeypatch.setattr(S, "set_rows", lambda: rows)
    mon = {"name": "Garchomp", "ability": "Sand Veil", "level": level - 1}
    assert S.table_set(mon, rank) == (early, one_copy)
    assert S.table_set(mon, rank, {one_copy}) == (early, endless)
    assert S.table_set(dict(mon, level=level), rank) == (early + [late], None)
    del rows["Garchomp|Sand Veil|Byron"][1:]
    assert S.table_set(mon, rank) == (early[:2], None)
    assert S.table_set(dict(mon, ability="Rough Skin"), rank) is None
    smeargle = {"name": "Smeargle", "ability": "Own Tempo", "level": 5}
    assert S.table_set(smeargle, rank) == (["Spore", "Earthquake"], None)


def test_sampling_leaves_the_rng_alone():
    """Scenarios use their own random.Random, so drawing one doesn't move the global RNG"""
    import random  # pylint: disable=import-outside-toplevel
    random.seed(1)
    expected = random.random()
    random.seed(1)
    S.scenario(3)
    assert random.random() == expected
