"""Pokemon worth (WORTH_PLAN.md): the fight list and the party projection"""
from types import SimpleNamespace
import pytest
from SearchEngine.worth import (
    fight_list, project, project_pokemon, worth, _samples, move_pool, choose_moves, is_status, choose_items,
    item_pool, REGULARS_PER_SPLIT, D_REF, D_REF_NET, LEFTOVERS_VALUE,
)
from Models.idx_const import WORTH_CAP
import SearchEngine.sets as set_search
from NeuralNetwork.scenarios import (
    TRAINERS, SPLITS, SPLIT_TOP, LEADER_WEIGHT, ITEM_RANK, TM_RANK, is_boss, knows_by, top_level,
    trainers_of,
    _rank,
)
from DataBase.loader import pkDB, moveDB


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


def test_the_trainers_own_fight_keeps_only_its_variant():
    """The trainer is the variant met: its fight's other variants drop out and it keeps the whole weight.
    Later fights still share theirs"""
    assert fight_list("Champion Cynthia 1-3", "Chimchar", "Male") == [("Champion Cynthia 1-3", LEADER_WEIGHT)]
    fights = dict(fight_list("Elite Four Aaron 2-1", "Chimchar", "Male"))
    assert [t for t in fights if t.startswith("Elite Four Aaron 2-")] == ["Elite Four Aaron 2-1"]
    assert fights["Elite Four Aaron 2-1"] == 1
    bertha = [w for t, w in fights.items() if t.startswith("Elite Four Bertha 1-")]
    assert len(bertha) == 4 and sum(bertha) == 1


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

SMALL = [_mon("Machop", 14, "Guts", ["Low Kick", "Karate Chop"]),
         _mon("Smeargle", 14, "Own Tempo", ["Sketch"]),
         _mon("Starly", 14, "Keen Eye", ["Tackle", "Quick Attack"]),
         _mon("Bidoof", 14, "Simple", ["Tackle"])]
ONE_FIGHT = [("Gym Leader Roark 1", 1)]
FAST = {"samples": 4, "iterations": 20}  # JIT is off in the suite: a few tiny searches
# A later split's set choice (Step 4b): a tiny budget, no table, and a judge battle scored by its move count
SET_FAST = {"set_budget": set_search.Budget(iterations=2, repeats=1, screen=1, keep=1, rounds=1, damaging=2,
                                            support_samples=0), "set_rows": {}}


@pytest.fixture
def cheap_judge(monkeypatch):
    monkeypatch.setattr(set_search, "_battle", lambda mon, *_args: 0.1 * len(mon["moves"]))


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
    assert len(_samples(2, 1, "Gym Leader Roark 1", 5)[0][0]) == 1  # a party of 2 plays 1 at a time


def test_cache_is_filled_and_reused(monkeypatch):
    """A rerun reads every sub-battle from the cache: no search, the same answer"""
    cache = {}
    first = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, cache=cache, **FAST)
    assert 0 < len(cache) <= FAST["samples"]

    def no_search(*_args):
        raise AssertionError("searched a cached sub-battle")
    monkeypatch.setattr("SearchEngine.worth._search_value", no_search)
    again = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, cache=cache, **FAST)
    assert again == first


def test_party_order_doesnt_change_worth():
    """Moving the lead around gives each member the same worth"""
    w, _ = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, **FAST)
    shuffled = [SMALL[2], SMALL[0], SMALL[3], SMALL[1]]
    w2, _ = worth(shuffled, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, **FAST)
    assert dict(zip([m["name"] for m in shuffled], w2)) == dict(zip([m["name"] for m in SMALL], w))


@pytest.mark.usefixtures("cheap_judge")
def test_worth_splits_now_and_later():
    """A later split's fight counts as later, the trainer's own split as now"""
    _, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male",
                       fights=[("Gym Leader Roark 1", 1), ("Gym Leader Gardenia 1", 1)], **FAST, **SET_FAST)
    for d in details:
        drops = dict(d["drops"])
        scale = 100 / D_REF / 2
        assert d["now"] == pytest.approx(scale * max(0.0, drops["Gym Leader Roark 1"]))
        assert d["later"] == pytest.approx(scale * max(0.0, drops["Gym Leader Gardenia 1"]))


def test_worth_stops_early():
    """stop() returning True ends with None"""
    assert worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, stop=lambda: True,
                 **FAST) is None


def _stand_in_net(calls):
    """A network for worth's searches: a leaf's value depends on the position, so members differ. Counts its
    leaves in calls"""
    def leaf_value(battle_array):
        calls.append(1)
        return float(int(battle_array.sum()) % 7) / 10, 0.5, 0.0
    return SimpleNamespace(path="C:/models/stand_in.npz", leaf_value=leaf_value)


def test_worth_with_the_network(monkeypatch):
    """With a network every sub-battle is searched with it, a later split's sets come from the table with no
    judge battle, the sub-battles are cached apart from the rollouts', and the scale is D_REF_NET"""
    def no_battle(*_args):
        raise AssertionError("played a judge battle")
    monkeypatch.setattr(set_search, "_battle", no_battle)
    calls, cache = [], {}
    _, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male",
                       fights=[("Gym Leader Roark 1", 1), ("Gym Leader Gardenia 1", 1)], cache=cache,
                       net=_stand_in_net(calls),
                       set_budget=set_search.Budget(support_samples=0), set_rows={}, **FAST)
    assert calls
    assert all(p["source"] == "moves" for d in details for p in d["plans"])  # set_rows has no row
    for d in details:
        drops = dict(d["drops"])
        scale = 100 / D_REF_NET / 2
        assert d["now"] == pytest.approx(scale * max(0.0, drops["Gym Leader Roark 1"]))
        assert d["later"] == pytest.approx(scale * max(0.0, drops["Gym Leader Gardenia 1"]))
    assert any(d["now"] > 0 for d in details)
    rollouts = {}
    worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, cache=rollouts, **FAST)
    assert rollouts and not set(cache) & set(rollouts)


def test_lone_member_is_worth_the_whole_fight():
    """A party of one plays every sub-battle, so its effect is the sub-battles' value against a loss"""
    ace = [_mon("Garchomp", 60, "Rough Skin", ["Earthquake", "Dragon Claw"])]
    _, details = worth(ace, "Gym Leader Roark 1", "Chimchar", "Male", fights=ONE_FIGHT, **FAST)
    assert details[0]["drops"][0][1] > 0.5


def test_fight_list_refuses_an_unknown_starter():
    """A starter outside the three would silently drop every rival fight"""
    with pytest.raises(ValueError):
        fight_list("Gym Leader Roark 1", "Pikachu", "Male")


# ─── moves by a later split ─────────────────────────────────────────────────────

GYARADOS = _mon("Gyarados", 19, "Intimidate", ["Bite", "Water Gun", "Leer", "Protect"])


def test_move_pool_follows_the_splits():
    """TMs only once picked up, every level-up move only from the Relearner's split, tutors from Wake's"""
    early = move_pool(GIBLE, "Gabite", 20, 26, "Gardenia")
    late = move_pool(GIBLE, "Garchomp", 20, 62, "Volkner")
    assert all(TM_RANK.get(m, 99) <= _rank("Gardenia") for m in early
               if m in pkDB["Gabite"]["tms"] and m not in GIBLE["moves"]
               and m not in [x for _, x in pkDB["Gabite"]["learnset"]])
    assert "Tackle" in early  # a current move always stays possible
    relearned = [m for lv, m in pkDB["Garchomp"]["learnset"] if lv <= 20]
    assert set(relearned) & set(moveDB) <= set(late)
    tutors = set(pkDB["Garchomp"]["tutor"]) & set(moveDB)
    assert tutors <= set(late)
    assert not (tutors - set(pkDB["Gabite"]["tms"]) - {m for _, m in pkDB["Gabite"]["learnset"]}
                - set(GIBLE["moves"])) & set(early)


def test_volkner_brings_out_earthquake():
    """Against Volkner's Electric team a Gyarados and a Garchomp both keep Earthquake"""
    foes = TRAINERS["Gym Leader Volkner 1"]["team"]
    for mon in (GYARADOS, GIBLE):
        assert "Earthquake" in project_pokemon(mon, "Volkner", foes)["moves"]


def test_choose_moves_keeps_one_status_move_and_fills_four():
    """Four moves: the first status move it knows, then damaging ones; each damaging move has a worth"""
    foes = TRAINERS["Gym Leader Wake 1"]["team"]
    out = project_pokemon(GYARADOS, "Wake", foes)
    moves, worth_of = out["moves"], out["move_worth"]
    assert len(moves) == 4 and len(set(moves)) == 4
    status = [m for m in moves if is_status(m)]
    assert len(status) == 1 and worth_of[status[0]] is None
    assert all(0.0 <= worth_of[m] <= 1.0 for m in moves if m not in status)


def test_no_status_move_known_means_four_attacks():
    """A Pokemon that knows no status move gets four damaging moves"""
    attacker = dict(GIBLE, moves=["Tackle", "Dragon Breath", "Bulldoze"])
    moves, _ = choose_moves(attacker, move_pool(attacker, "Garchomp", 16, 62, "Volkner"),
                            TRAINERS["Gym Leader Volkner 1"]["team"])
    assert len(moves) == 4 and not any(is_status(m) for m in moves)


def test_projection_without_foes_keeps_the_old_rule():
    """No foes: the level-up moves push out the oldest, no move worth"""
    out = project_pokemon(GIBLE, "Champion")
    assert "move_worth" not in out and set(out["moves"]) <= set(knows_by("Garchomp", out["level"]))


@pytest.mark.usefixtures("cheap_judge")
def test_worth_reports_plans_and_pairs():
    """Later splits give a plan per member with chosen moves, and every other member has a pair effect"""
    _, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=[("Gym Leader Gardenia 1", 1)],
                       **FAST, **SET_FAST)
    for i, d in enumerate(details):
        assert [p["split"] for p in d["plans"]] == ["Gardenia"]
        assert 1 <= len(d["plans"][0]["moves"]) <= 4
        assert set(d["pairs"]) <= set(range(len(SMALL))) - {i}


def test_smeargle_can_sketch_any_move():
    """Smeargle's pool is every move but Struggle, Sketch and Chatter, and Sketch isn't its kept status move"""
    smeargle = _mon("Smeargle", 30, "Own Tempo", ["Sketch", "Spore"])
    pool = move_pool(smeargle, "Smeargle", 30, 50, "Roark")
    assert "Earthquake" in pool and not {"Struggle", "Sketch", "Chatter"} & set(pool)
    moves = project_pokemon(smeargle, "Volkner", TRAINERS["Gym Leader Volkner 1"]["team"])["moves"]
    assert "Spore" in moves and "Sketch" not in moves  # weak Attack: it picks Super Fang, Seismic Toss...
    assert len(moves) == 4 and sum(not is_status(m) for m in moves) == 3


# ─── held items by a later split ────────────────────────────────────────────────

VOLKNER = TRAINERS["Gym Leader Volkner 1"]["team"]


def _volkner_party():
    return project([GIBLE, GYARADOS], "Volkner", VOLKNER)


def test_items_follow_the_split_and_run_out():
    """The pool holds only items reachable by the split, and a one-copy item goes to one member"""
    early, late = item_pool([GIBLE], "Roark"), item_pool([GIBLE], "Volkner")
    assert "Choice Band" not in early and late["Choice Band"] == 1
    party = [project_pokemon(m, "Volkner", VOLKNER) for m in (GIBLE, GYARADOS, GIBLE)]
    items, _ = choose_items(party, {"Choice Band": 1, "Leftovers": 3}, VOLKNER)
    assert items.count("Choice Band") <= 1 and all(i in ("Choice Band", "Leftovers") for i in items)


def test_projected_items_have_a_worth():
    """Projection to a later split hands out items with their worth, a share between 0 and 1"""
    for mon in _volkner_party():
        assert mon["item"] and 0.0 <= mon["item_worth"] <= 1.0


def test_leftovers_is_worth_its_fixed_value():
    """With only Leftovers on offer, its gain is LEFTOVERS_VALUE per foe"""
    party = _volkner_party()[:1]
    items, worth_of = choose_items(party, {"Leftovers": 1}, VOLKNER)
    assert items == ["Leftovers"]
    gain = LEFTOVERS_VALUE * len(VOLKNER)
    base = gain / worth_of[0] - gain  # worth = gain / (base + gain)
    _, worth_twice = choose_items(party, {"Leftovers": 1}, VOLKNER * 2)
    assert worth_twice[0] == pytest.approx(2 * gain / (2 * base + 2 * gain))


def test_a_consumable_counts_once():
    """Focus Sash's gain is one duel's however many foes, so its worth's share falls as foes are added"""
    gyarados = _volkner_party()[1:]
    _, once = choose_items(gyarados, {"Focus Sash": 1}, VOLKNER)
    _, thrice = choose_items(gyarados, {"Focus Sash": 1}, VOLKNER * 3)
    assert once[0] > 0 and thrice[0] < once[0]
    gain = once[0] / (1 - once[0])  # in units of the base score of one pass
    assert thrice[0] == pytest.approx(gain / (3 + gain))


def test_a_member_with_no_gain_keeps_its_item():
    """No item on offer helps: the member keeps what it holds, worth 0"""
    held = dict(_volkner_party()[0], item="Soothe Bell")
    items, worth_of = choose_items([held], {"Soothe Bell": 1}, VOLKNER)
    assert items == ["Soothe Bell"] and worth_of == [0.0]


@pytest.mark.usefixtures("cheap_judge")
def test_plans_carry_the_item():
    """Each plan lists the projected item and its worth"""
    _, details = worth(SMALL, "Gym Leader Roark 1", "Chimchar", "Male", fights=[("Gym Leader Gardenia 1", 1)],
                       **FAST, **SET_FAST)
    for d in details:
        item, item_worth = d["plans"][0]["item"]
        assert item is None or item_worth is None or 0.0 <= item_worth <= 1.0
