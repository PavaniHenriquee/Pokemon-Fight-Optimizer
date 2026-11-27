"""SearchEngine/matchups.py: the best party's duels and combos (docs/PARTY_PLAN.md Step 3c). Relations only
(who wins, who goes first, what a condition changes), since the damage numbers are the engine's"""
import math
from SearchEngine.matchups import (
    Conditions, Fighter, Grid, duel, boosts_of, combos_of, end_of_turn, foe_conditions, trainer_weather,
    WEATHER_ABILITIES, CHIP, LEFTOVERS,
)
from Models.constants import (
    _WEATHER_RAIN, _WEATHER_SANDSTORM, _WEATHER_SUN, _POK_ATTACK_STAT_STAGE, _POK_DEFENSE_STAT_STAGE,
    _POK_SPEED_STAT_STAGE, _SIDECONDITION_REFLECT, _SIDECONDITION_LIGHT_SCREEN,
)
from NeuralNetwork.scenarios import TRAINERS


def _mon(name, level, ability, moves, item=None, nature="Hardy"):
    return {"name": name, "gender": "Male", "level": level, "ability": ability, "nature": nature,
            "moves": moves, "item": item}


SQUIRTLE = _mon("Squirtle", 16, "Torrent", ["Water Gun", "Tackle"])
GEODUDE = _mon("Geodude", 14, "Rock Head", ["Rock Throw", "Tackle"])
MACHOP = _mon("Machop", 14, "Guts", ["Karate Chop", "Low Kick"])


def test_water_beats_rock_ground():
    d = duel(Fighter(SQUIRTLE), Fighter(GEODUDE))
    assert d.wins and d.score == 1.0 and d.my_turns < d.foe_turns


def test_no_damaging_move_cant_win():
    d = duel(Fighter(_mon("Abra", 14, "Synchronize", ["Teleport"])), Fighter(GEODUDE))
    assert not d.wins and d.my_turns == math.inf and d.score == 0.0


def test_trick_room_turns_the_speed_order():
    plain = duel(Fighter(SQUIRTLE), Fighter(GEODUDE))
    room = duel(Fighter(SQUIRTLE), Fighter(GEODUDE), Conditions(trick_room=True))
    assert plain.first != 0.5 and room.first == 1.0 - plain.first


def test_swift_swim_goes_first_in_rain():
    kingdra = Fighter(_mon("Kingdra", 30, "Swift Swim", ["Water Gun"], nature="Brave"))
    fast = Fighter(_mon("Machop", 30, "Guts", ["Karate Chop"], nature="Jolly"))
    plain, rain = duel(kingdra, fast), duel(kingdra, fast, Conditions(weather=_WEATHER_RAIN))
    assert rain.first == 1.0 and rain.first >= plain.first


def test_reflect_slows_the_foes_physical_hits():
    plain = duel(Fighter(SQUIRTLE), Fighter(MACHOP))
    reflect = duel(Fighter(SQUIRTLE), Fighter(MACHOP), Conditions(screens=_SIDECONDITION_REFLECT))
    assert reflect.foe_turns >= plain.foe_turns and reflect.foe_turns > 1


def test_a_baton_pass_boost_helps():
    weak = Fighter(_mon("Machop", 10, "Guts", ["Karate Chop"]))
    foe = Fighter(_mon("Geodude", 14, "Rock Head", ["Tackle"]))
    plain = duel(weak, foe)
    boosted = duel(weak, foe, Conditions(boosts=boosts_of("Swords Dance")))
    assert boosted.my_turns <= plain.my_turns and boosted.score >= plain.score


def test_focus_sash_hangs_on():
    big = Fighter(_mon("Squirtle", 40, "Torrent", ["Water Gun"]))
    plain = duel(big, Fighter(GEODUDE))
    sash = duel(big, Fighter(dict(GEODUDE, item="Focus Sash")))
    assert plain.my_turns == 1 and sash.my_turns == 2


def test_boosts_of():
    assert boosts_of("Swords Dance") == ((_POK_ATTACK_STAT_STAGE, 2),)
    assert set(boosts_of("Curse")) == {(_POK_ATTACK_STAT_STAGE, 1), (_POK_DEFENSE_STAT_STAGE, 1),
                                       (_POK_SPEED_STAT_STAGE, -1)}
    assert boosts_of("Belly Drum") == ((_POK_ATTACK_STAT_STAGE, 6),) and boosts_of("Tackle") == ()


def test_combos_of():
    assert [c.weather for _, c in combos_of(_mon("Politoed", 40, "Drizzle", ["Surf"]))] == [_WEATHER_RAIN]
    setter = _mon("Bronzor", 30, "Levitate", ["Trick Room", "Reflect", "Light Screen", "Sunny Day"])
    names = {name: c for name, c in combos_of(setter)}
    assert names["Trick Room"].trick_room and names["sun"].weather == _WEATHER_SUN
    assert names["screens"].screens == _SIDECONDITION_REFLECT | _SIDECONDITION_LIGHT_SCREEN
    passer = combos_of(_mon("Ninjask", 30, "Speed Boost", ["Baton Pass", "Swords Dance", "Protect"]))
    assert passer == [("Baton Pass (Swords Dance)", Conditions(boosts=boosts_of("Swords Dance")))]
    assert combos_of(SQUIRTLE) == []


def test_end_of_turn():
    assert end_of_turn(Fighter(SQUIRTLE), _WEATHER_SANDSTORM) == CHIP
    assert end_of_turn(Fighter(GEODUDE), _WEATHER_SANDSTORM) == 0.0
    assert end_of_turn(Fighter(dict(SQUIRTLE, item="Leftovers")), 0) == -LEFTOVERS
    assert end_of_turn(Fighter(dict(SQUIRTLE, ability="Rain Dish")), _WEATHER_RAIN) < 0


def test_the_trainers_weather():
    """Roark's Nosepass knows Sandstorm: its own duels are in sand. No ability sets one for the whole team"""
    trainer = "Gym Leader Roark 1"
    assert trainer_weather(trainer) == 0
    conds = foe_conditions(trainer)
    for foe, c in zip(TRAINERS[trainer]["team"], conds):
        assert c.weather == (_WEATHER_SANDSTORM if "Sandstorm" in foe["moves"] else 0)
    assert all(c.weather == _WEATHER_RAIN for c in foe_conditions(trainer, Conditions(weather=_WEATHER_RAIN)))
    ability = [t for t, e in TRAINERS.items() if any(f.get("ability") in WEATHER_ABILITIES for f in e["team"])]
    assert ability and trainer_weather(ability[0]) != 0


def test_a_combo_counts_for_its_partners():
    """A Trick Room setter's partner wins in the room what it loses outside: beaten() and combo_help say so"""
    trainer = "Gym Leader Roark 1"
    setter = _mon("Bronzor", 16, "Levitate", ["Trick Room", "Confusion"])
    team = [setter, SQUIRTLE, MACHOP]
    grid = Grid(team, trainer)
    plain = {j for j, wins in grid.beaten([1, 2]).items() if wins}
    both = grid.beaten([0, 1, 2])
    assert plain <= {j for j, wins in both.items() if wins}
    for name, helped in grid.combo_help([0, 1, 2]).items():
        assert name == "Trick Room" and 0 not in helped
    assert grid.answered([0, 1, 2]) >= grid.answered([1, 2])
