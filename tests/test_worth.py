"""Pokemon worth (WORTH_PLAN.md): the fight list and the party projection"""
import pytest
from SearchEngine.worth import (
    fight_list, project, project_pokemon, worth, _samples, REGULARS_PER_SPLIT, D_REF,
)
from Models.idx_const import WORTH_CAP
from NeuralNetwork.scenarios import (
    TRAINERS, SPLITS, SPLIT_TOP, LEADER_WEIGHT, ITEM_RANK, is_boss, knows_by, top_level, trainers_of,
    _rank,
)
from DataBase.loader import pkDB


def _mon(name, level, ability, moves, gender="Male", **kw):
    return {"name": name, "gender": gender, "level": level, "ability": ability, "nature": "Jolly",
            "moves": moves, **kw}


GIBLE = _mon("Gible", 20, "Sand Veil", ["Tackle", "Sand Attack", "Dragon Rage", "Sandstorm"], exp=8000)


def _first_of(split):
    """The split's first trainer for a Chimchar / Male run, in TrainerDB order"""
    return trainers_of(split, "Chimchar", "Male")[0]


def test_fight_list_runs_from_the_trainer_to_the_champion_in_order():
    """Starts with the trainer, splits in order, TrainerDB order inside a split, ends on the Champion"""
    fights = fight_list("Gym Leader Gardenia 1", "Chimchar", "Male")
    assert fights[0] == ("Gym Leader Gardenia 1", LEADER_WEIGHT)
    splits = [TRAINERS[t]["split"] for t, _ in fights]
    assert splits[-1] == "Champion"
    assert [_rank(s) for s in splits] == sorted(_rank(s) for s in splits)
    order = list(TRAINERS)
    for split in set(splits):
        names = [t for t, _ in fights if TRAINERS[t]["split"] == split]
        assert names == sorted(names, key=order.index)
    assert fights[-1][0].startswith("Champion Cynthia")


def test_fight_list_drops_the_fights_already_behind():
    """Nothing from the trainer's split that comes before it in TrainerDB"""
    order = list(TRAINERS)
    trainer = "Gym Leader Roark 1"
    names = [t for t, _ in fight_list(trainer, "Chimchar", "Male")]
    assert all(order.index(t) >= order.index(trainer) for t in names if TRAINERS[t]["split"] == "Roark")
    assert "Barry 1-C" not in names and "Barry 2-C" not in names


def test_fight_list_weights_and_regulars():
    """K regulars in the trainer's split only, later splits are bosses; Gym Leaders weigh LEADER_WEIGHT, a
    fight's variants share its weight"""
    first = _first_of("Roark")
    fights = dict(fight_list(first, "Chimchar", "Male"))
    regular = [t for t in fights if not is_boss(t) and t != first]
    assert len(regular) == REGULARS_PER_SPLIT
    assert all(TRAINERS[t]["split"] == "Roark" and fights[t] == 1 for t in regular)
    assert fights["Gym Leader Roark 1"] == LEADER_WEIGHT
    assert fights["Commander Mars 1"] == 1
    cynthia = [w for t, w in fights.items() if t.startswith("Champion Cynthia")]
    assert len(cynthia) == 4 and sum(cynthia) == LEADER_WEIGHT
    aaron = [w for t, w in fights.items() if t.startswith("Elite Four Aaron 2-")]
    assert sum(aaron) == 1


def test_fight_list_regulars_are_the_strongest_ahead():
    """The regulars picked have the highest top levels of those still ahead in the split"""
    first = _first_of("Roark")
    fights = dict(fight_list(first, "Chimchar", "Male"))
    ahead = trainers_of("Roark", "Chimchar", "Male")[1:]
    picked = [t for t in fights if not is_boss(t) and t != first]
    left = [t for t in ahead if not is_boss(t) and t not in fights]
    assert min(top_level(t) for t in picked) >= max(top_level(t) for t in left)


def test_a_regular_trainer_starts_its_own_list():
    """Picking a regular trainer puts it first, at weight 1"""
    fights = fight_list("Youngster Jonathon 1", "Chimchar", "Male")
    assert fights[0] == ("Youngster Jonathon 1", 1)
    assert [t for t, _ in fights].count("Youngster Jonathon 1") == 1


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

SMALL = [_mon("Machop", 14, "Guts", ["Low Kick", "Karate Chop"]), _mon("Smeargle", 14, "Own Tempo", ["Sketch"]),
         _mon("Starly", 14, "Keen Eye", ["Tackle", "Quick Attack"]), _mon("Bidoof", 14, "Simple", ["Tackle"])]
ONE_FIGHT = [("Gym Leader Roark 1", 1)]
FAST = {"samples": 4, "iterations": 20}  # JIT is off in the suite: a few tiny searches


def test_worth_is_deterministic():
    """The same party gives the same worths and details, with or without a cache"""
    a = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, **FAST)
    b = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, cache={}, **FAST)
    assert a == b


def test_worth_shape_range_and_progress():
    """One int per member in [0, WORTH_CAP], progress counts every sub-battle"""
    seen = []
    w, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT * 2,
                       progress=lambda done, total: seen.append((done, total)), **FAST)
    assert len(w) == len(details) == 4 and all(0 <= x <= WORTH_CAP for x in w)
    assert all(isinstance(x, int) for x in w)
    assert seen[-1] == (2 * FAST["samples"], 2 * FAST["samples"])
    assert [len(d["drops"]) for d in details] == [2] * 4


def test_sub_battles_are_three_against_three():
    """Three of mine (party of 4) against three of the foe's, and every member sits some out"""
    picks = _samples(4, 6, "Gym Leader Roark 1", 60)
    assert all(len(mine) == 3 and len(foes) == 3 for mine, foes in picks)
    assert all(any(i not in mine for mine, _ in picks) for i in range(4))
    assert _samples(2, 1, "Gym Leader Roark 1", 5)[0][0].__len__() == 1  # a party of 2 plays 1 at a time


def test_cache_is_filled_and_reused():
    """A rerun reads every sub-battle from the cache: no search, the same answer"""
    cache = {}
    first = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, cache=cache, **FAST)
    assert 0 < len(cache) <= FAST["samples"]
    import SearchEngine.worth as worth_module  # pylint: disable=import-outside-toplevel

    def no_search(*_args):
        raise AssertionError("searched a cached sub-battle")
    original = worth_module._search_value
    worth_module._search_value = no_search
    try:
        again = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, cache=cache, **FAST)
    finally:
        worth_module._search_value = original
    assert again == first


def test_party_order_doesnt_change_worth():
    """Moving the lead around gives each member the same worth"""
    w, _ = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, **FAST)
    shuffled = [SMALL[2], SMALL[0], SMALL[3], SMALL[1]]
    w2, _ = worth(shuffled, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, **FAST)
    assert dict(zip([m["name"] for m in shuffled], w2)) == dict(zip([m["name"] for m in SMALL], w))


def test_worth_splits_now_and_later():
    """A later split's fight counts as later, the trainer's own split as now"""
    _, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male",
                       fights=[("Gym Leader Roark 1", 1), ("Gym Leader Gardenia 1", 1)], **FAST)
    for d in details:
        drops = dict(d["drops"])
        scale = 100 / D_REF / 2
        assert d["now"] == pytest.approx(scale * max(0.0, drops["Gym Leader Roark 1"]))
        assert d["later"] == pytest.approx(scale * max(0.0, drops["Gym Leader Gardenia 1"]))


def test_worth_stops_early():
    """stop() returning True ends with None"""
    assert worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, stop=lambda: True,
                 **FAST) is None


def test_lone_member_is_worth_the_whole_fight():
    """A party of one plays every sub-battle, so its effect is the sub-battles' value against a loss"""
    ace = [_mon("Garchomp", 60, "Rough Skin", ["Earthquake", "Dragon Claw"])]
    _, details = worth(ace, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, **FAST)
    assert details[0]["drops"][0][1] > 0.5


def test_fight_list_refuses_an_unknown_starter():
    """A starter outside the three would silently drop every rival fight"""
    with pytest.raises(ValueError):
        fight_list("Gym Leader Roark 1", "Pikachu", "Male")
