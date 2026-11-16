"""Pokemon worth (WORTH_PLAN.md): the fight list and the party projection"""
import pytest
from SearchEngine.worth import fight_list, project, project_pokemon, worth, REGULARS_PER_SPLIT, D_REF
from Models.idx_const import WORTH_CAP
from NeuralNetwork.scenarios import (
    TRAINERS, SPLITS, SPLIT_TOP, LEADER_WEIGHT, ITEM_RANK, is_boss, knows_by, _rank,
)
from DataBase.loader import pkDB


def _mon(name, level, ability, moves, gender="Male", **kw):
    return {"name": name, "gender": gender, "level": level, "ability": ability, "nature": "Jolly",
            "moves": moves, **kw}


GIBLE = _mon("Gible", 20, "Sand Veil", ["Tackle", "Sand Attack", "Dragon Rage", "Sandstorm"], exp=8000)


def test_fight_list_runs_from_the_split_to_the_champion_in_order():
    """Splits in order from the trainer's, TrainerDB order inside a split, ends on the Champion"""
    fights = fight_list("Gym Leader Gardenia 1", "Chimchar", "Male")
    splits = [TRAINERS[t]["split"] for t, _ in fights]
    assert splits[0] == "Gardenia" and splits[-1] == "Champion"
    assert [_rank(s) for s in splits] == sorted(_rank(s) for s in splits)
    order = list(TRAINERS)
    for split in set(splits):
        names = [t for t, _ in fights if TRAINERS[t]["split"] == split]
        assert names == sorted(names, key=order.index)
    assert fights[-1][0].startswith("Champion Cynthia")


def test_fight_list_weights_and_regulars():
    """Every boss, K regulars per split; Gym Leaders weigh LEADER_WEIGHT, a fight's variants share its weight"""
    fights = dict(fight_list("Gym Leader Roark 1", "Turtwig", "Female"))
    for split in SPLITS:
        regular = [t for t in fights if TRAINERS[t]["split"] == split and not is_boss(t)]
        assert len(regular) == REGULARS_PER_SPLIT
        assert all(fights[t] == 1 for t in regular)
    assert fights["Gym Leader Roark 1"] == LEADER_WEIGHT
    assert fights["Commander Mars 1"] == 1
    cynthia = [w for t, w in fights.items() if t.startswith("Champion Cynthia")]
    assert len(cynthia) == 4 and sum(cynthia) == LEADER_WEIGHT
    aaron = [w for t, w in fights.items() if t.startswith("Elite Four Aaron 2-")]
    assert sum(aaron) == 1


def test_fight_list_regulars_are_the_strongest():
    """The regulars picked have the split's highest top levels"""
    fights = dict(fight_list("Gym Leader Roark 1", "Chimchar", "Male"))
    picked = [t for t in fights if TRAINERS[t]["split"] == "Roark" and not is_boss(t)]
    left = [t for t, e in TRAINERS.items() if e["split"] == "Roark" and not is_boss(t) and t not in fights
            and e.get("if_starter", "Chimchar") == "Chimchar" and e.get("if_player", "Male") == "Male"]
    top = lambda t: max(p["level"] for p in TRAINERS[t]["team"])  # pylint: disable=unnecessary-lambda-assignment
    assert min(top(t) for t in picked) >= max(top(t) for t in left)


@pytest.mark.parametrize("starter,player", [("Chimchar", "Male"), ("Piplup", "Female"), ("Turtwig", "Male")])
def test_fight_list_rival_variants_match_the_run(starter, player):
    """Only the rival variants for this starter and player"""
    for trainer, _ in fight_list("Gym Leader Roark 1", starter, player):
        entry = TRAINERS[trainer]
        assert entry.get("if_starter", starter) == starter
        assert entry.get("if_player", player) == player


def test_projection_never_lowers_a_level():
    """A Pokemon above a split's cap keeps its level"""
    high = _mon("Gible", 70, "Sand Veil", ["Tackle"])
    for split in SPLITS:
        assert project_pokemon(high, split)["level"] == max(70, SPLIT_TOP[split])


def test_gible_projected_to_the_champion_is_a_garchomp_with_its_moves():
    """Garchomp at the Champion's cap, with four moves Garchomp knows by then"""
    mon = project([GIBLE], "Champion")[0]
    assert mon["name"] == "Garchomp" and mon["level"] == SPLIT_TOP["Champion"]
    assert len(mon["moves"]) == 4
    assert set(mon["moves"]) <= set(knows_by("Garchomp", mon["level"]))
    assert mon["ability"] == "Sand Veil"  # the same slot
    assert mon["exp"] >= GIBLE["exp"]


def test_stone_evolution_waits_for_the_split_that_reaches_the_stone():
    """Onix evolves with a Metal Coat in RP: not before the split that reaches one"""
    onix = _mon("Onix", 20, "Rock Head", ["Tackle"])
    coat = ITEM_RANK["Metal Coat"]
    for split in SPLITS:
        expected = "Steelix" if _rank(split) >= coat else "Onix"
        assert project_pokemon(onix, split)["name"] == expected


@pytest.mark.parametrize("name,ability,gender", [
    ("Eevee", "Adaptability", "Male"), ("Kirlia", "Trace", "Male"), ("Wurmple", "Shield Dust", "Female"),
])
def test_branching_line_stays_as_it_is(name, ability, gender):
    """Eevee, a male Kirlia (Gardevoir or Gallade) and Wurmple aren't guessed"""
    mon = _mon(name, 20, ability, ["Tackle"], gender=gender)
    assert {project_pokemon(mon, s)["name"] for s in SPLITS} == {name}


def test_one_way_branch_evolves():
    """A female Kirlia can only become Gardevoir, so it does once the level allows"""
    kirlia = _mon("Kirlia", 20, "Trace", ["Confusion"], gender="Female")
    assert project_pokemon(kirlia, "Champion")["name"] == "Gardevoir"


def test_projection_doesnt_touch_the_party():
    """The input dicts stay as they were"""
    party = [dict(GIBLE, moves=list(GIBLE["moves"]))]
    project(party, "Champion")
    assert party[0] == GIBLE


def test_projected_party_builds():
    """Every split's projection builds a battle array"""
    from Utils.build import build_battle  # pylint: disable=import-outside-toplevel
    party = [GIBLE, _mon("Magikarp", 15, "Swift Swim", ["Splash"]), _mon("Onix", 18, "Rock Head", ["Bind"])]
    for split in SPLITS:
        projected = project(party, split)
        assert all(m["name"] in pkDB for m in projected)
        build_battle(projected, TRAINERS["Gym Leader Roark 1"]["team"])


# ─── the estimator ──────────────────────────────────────────────────────────────

SMALL = [_mon("Machop", 14, "Guts", ["Low Kick", "Karate Chop"]), _mon("Smeargle", 14, "Own Tempo", ["Sketch"])]
ONE_FIGHT = [("Gym Leader Roark 1", 1)]


def test_worth_is_deterministic_under_a_seed():
    """The same seed gives the same worths and details"""
    a = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", seed=3, r=4, fights=ONE_FIGHT)
    b = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", seed=3, r=4, fights=ONE_FIGHT)
    assert a == b


def test_worth_shape_range_and_progress():
    """One int per member in [0, WORTH_CAP], progress counts every battle estimate"""
    seen = []
    w, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", r=3, fights=ONE_FIGHT * 2,
                       progress=lambda done, total: seen.append((done, total)))
    assert len(w) == len(details) == 2 and all(0 <= x <= WORTH_CAP for x in w)
    assert all(isinstance(x, int) for x in w)
    assert seen[-1] == (2 * 3, 2 * 3)  # 2 fights x (full party + 2 without one)
    assert [len(d["drops"]) for d in details] == [2, 2]


def test_worth_splits_now_and_later():
    """A later split's fight counts as later, the trainer's own split as now"""
    _, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", r=3,
                       fights=[("Gym Leader Roark 1", 1), ("Gym Leader Gardenia 1", 1)])
    for d in details:
        drops = dict(d["drops"])
        scale = 100 / D_REF / 2
        assert d["now"] == pytest.approx(scale * max(0.0, drops["Gym Leader Roark 1"]))
        assert d["later"] == pytest.approx(scale * max(0.0, drops["Gym Leader Gardenia 1"]))


def test_worth_stops_early():
    """stop() returning True ends with None"""
    assert worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", r=2, fights=ONE_FIGHT,
                 stop=lambda: True) is None


def test_lone_member_is_worth_the_whole_fight():
    """Without the only member the fight is lost, so a member that wins has a drop near a clean win"""
    ace = [_mon("Garchomp", 60, "Rough Skin", ["Earthquake", "Dragon Claw"])]
    _, details = worth(ace, "Gym Leader Roark 1", "Chimchar", "Male", r=3, fights=ONE_FIGHT)
    assert details[0]["drops"][0][1] > 0.5


def test_fight_list_refuses_an_unknown_starter():
    """A starter outside the three would silently drop every rival fight"""
    with pytest.raises(ValueError):
        fight_list("Gym Leader Roark 1", "Pikachu", "Male")
