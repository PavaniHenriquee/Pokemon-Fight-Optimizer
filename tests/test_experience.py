"""Exp from a fainted foe and mid-battle level-ups (pokeplatinum BtlCmd_CalcExpGain, BattleScript_GetExpTask)"""
import pytest
from Engine import battle, engine_helper
from Engine.battle import turn_sim, switch_in_action
from Engine.experience import grant_exp, _level_up
from Models.idx_const import Pok, Field
from Models.helper import ActionType, MoveOutcome, VolStatus2
from Models.pokemon import Pokemon
from Utils.exp_tables import EXP_TABLE
from Utils.loader import natures
from DataBase.loader import pkDB
from SearchEngine.models import GameState, NodeSnapshot, reconstruct_battle_array, bench_max_hp
from battle_driver import build, pok_slice, my_active, opp_active

MOVE = ActionType.MOVE
SWITCH = ActionType.SWITCH


def _mon(name, level, moves=("Tackle",), exp="start", item=None, nature="Hardy", ivs=None, ability=None):
    """A Pokemon whose exp starts its level ("start"), a given total, or None (untracked)"""
    ability = ability or {"Rattata": "Run Away", "Geodude": "Sturdy"}.get(name, "Blaze")
    p = Pokemon(name, "Male", level, ability, nature, list(moves), ivs=ivs, item=item)
    if exp == "start":
        exp = int(EXP_TABLE[p.growth, level])
    return Pokemon(name, "Male", level, ability, nature, list(moves), ivs=ivs, item=item, exp=exp)


def _ko(monkeypatch):
    """Every move hits and KOs"""
    monkeypatch.setattr(battle, "calculate_hit_miss", lambda *a: MoveOutcome.HIT)
    monkeypatch.setattr(battle, "calculate_damage", lambda *a, **k: 999)


def _no_damage(monkeypatch):
    monkeypatch.setattr(battle, "calculate_hit_miss", lambda *a: MoveOutcome.HIT)
    monkeypatch.setattr(battle, "calculate_damage", lambda *a, **k: 0)


# Squirtle base exp 66, L10: 66 * 10 // 7 = 94
SQUIRTLE_10 = 66 * 10 // 7


def test_level_up_stats_match_a_fresh_pokemon():
    """Every nature and odd IVs: leveling the array gives the stats the Pokemon has at that level"""
    ivs = {"HP": 17, "Attack": 3, "Defense": 30, "Special Attack": 9, "Special Defense": 22, "Speed": 14}
    stats = (Pok.MAX_HP, Pok.ATTACK, Pok.DEFENSE, Pok.SPECIAL_ATTACK, Pok.SPECIAL_DEFENSE, Pok.SPEED)
    for nature in natures:
        for level in (5, 37, 99):
            arr = _mon("Geodude", level, nature=nature, ivs=ivs).to_np()
            arr[Pok.EXP] = EXP_TABLE[arr[Pok.GROWTH], level + 1]
            _level_up(arr)
            fresh = _mon("Geodude", level + 1, nature=nature, ivs=ivs).to_np()
            assert [arr[s] for s in stats] == [fresh[s] for s in stats], (nature, level)
            assert arr[Pok.LEVEL] == level + 1


def test_trainer_ko_gives_exp_times_1_5(monkeypatch):
    """base exp * level / 7, x150/100 in a trainer battle, to the one that faced it"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"])], [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    start = my_active(arr)[Pok.EXP]
    turn_sim(0, (MOVE, 0), arr)
    assert my_active(arr)[Pok.EXP] - start == SQUIRTLE_10 * 150 // 100
    assert pok_slice(arr, 6)[Pok.BASE_EXP] == 0  # paid
    grant_exp(arr)  # paid once
    assert my_active(arr)[Pok.EXP] - start == SQUIRTLE_10 * 150 // 100


def test_level_up_mid_battle_raises_hp_by_the_max_hp_gain(monkeypatch):
    """Two levels from one KO: stats are the new level's, current HP goes up by what max HP did"""
    _ko(monkeypatch)
    me = _mon("Charmander", 5, ["Scratch"])
    arr = build([me], [_mon("Squirtle", 30, ["Tail Whip"]), _mon("Squirtle", 30, ["Tail Whip"])])
    mine = my_active(arr)
    mine[Pok.CURRENT_HP] = 7
    old_max = mine[Pok.MAX_HP]
    turn_sim(0, (MOVE, 0), arr)
    lvl = mine[Pok.LEVEL]
    assert lvl > 6
    fresh = _mon("Charmander", int(lvl), ["Scratch"]).to_np()
    assert mine[Pok.MAX_HP] == fresh[Pok.MAX_HP]
    assert mine[Pok.ATTACK] == fresh[Pok.ATTACK] and mine[Pok.SPEED] == fresh[Pok.SPEED]
    assert mine[Pok.CURRENT_HP] == 7 + fresh[Pok.MAX_HP] - old_max
    assert EXP_TABLE[mine[Pok.GROWTH], lvl] <= mine[Pok.EXP] < EXP_TABLE[mine[Pok.GROWTH], lvl + 1]


def test_exp_split_between_both_that_faced_it(monkeypatch):
    """The lead and the one switched in both faced the foe: half each"""
    _no_damage(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"]), _mon("Bulbasaur", 50, ["Tackle"])],
                [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    turn_sim(0, (SWITCH, 1), arr)
    assert arr[Field.EXP_MASK] == 0b11
    a, b = pok_slice(arr, 0)[Pok.EXP], pok_slice(arr, 1)[Pok.EXP]
    _ko(monkeypatch)
    turn_sim(0, (MOVE, 0), arr)
    share = SQUIRTLE_10 // 2 * 150 // 100
    assert pok_slice(arr, 0)[Pok.EXP] - a == share
    assert pok_slice(arr, 1)[Pok.EXP] - b == share


def test_new_foe_resets_who_faced_it(monkeypatch):
    """After the replacement comes in only my active faced it"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"]), _mon("Bulbasaur", 50, ["Tackle"])],
                [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    arr[Field.EXP_MASK] = 0b11
    turn_sim(0, (MOVE, 0), arr)
    assert arr[Field.OPP_POK] == 1
    assert arr[Field.EXP_MASK] == 0b01


def test_exp_share_holder_gets_half(monkeypatch):
    """An Exp. Share on the bench takes half, the one that faced it the other half"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"]), _mon("Bulbasaur", 50, item="Exp. Share")],
                [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    a, b = pok_slice(arr, 0)[Pok.EXP], pok_slice(arr, 1)[Pok.EXP]
    turn_sim(0, (MOVE, 0), arr)
    half = SQUIRTLE_10 // 2 * 150 // 100
    assert pok_slice(arr, 0)[Pok.EXP] - a == half
    assert pok_slice(arr, 1)[Pok.EXP] - b == half


def test_lucky_egg(monkeypatch):
    """Lucky Egg x150/100, then the trainer x150/100"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"], item="Lucky Egg")],
                [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    start = my_active(arr)[Pok.EXP]
    turn_sim(0, (MOVE, 0), arr)
    assert my_active(arr)[Pok.EXP] - start == SQUIRTLE_10 * 150 // 100 * 150 // 100


def test_untracked_takes_its_share_and_gains_nothing(monkeypatch):
    """No exp known: it never levels, but still splits the exp like the game would"""
    _no_damage(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"], exp=None), _mon("Bulbasaur", 50, ["Tackle"])],
                [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    turn_sim(0, (SWITCH, 1), arr)
    b = pok_slice(arr, 1)[Pok.EXP]
    _ko(monkeypatch)
    turn_sim(0, (MOVE, 0), arr)
    assert pok_slice(arr, 0)[Pok.EXP] == -1 and pok_slice(arr, 0)[Pok.LEVEL] == 50
    assert pok_slice(arr, 1)[Pok.EXP] - b == SQUIRTLE_10 // 2 * 150 // 100


def test_fainted_participant_gets_nothing(monkeypatch):
    """A fainted one that faced the foe isn't counted, the one replacing it takes it all"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"]), _mon("Bulbasaur", 50, ["Tackle"])],
                [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    arr[Field.EXP_MASK] = 0b11
    pok_slice(arr, 0)[Pok.CURRENT_HP] = 0
    a, b = pok_slice(arr, 0)[Pok.EXP], pok_slice(arr, 1)[Pok.EXP]
    opp_active(arr)[Pok.CURRENT_HP] = 0
    grant_exp(arr)
    assert pok_slice(arr, 0)[Pok.EXP] == a
    assert pok_slice(arr, 1)[Pok.EXP] - b == SQUIRTLE_10 * 150 // 100


def test_double_ko_replacement_faced_only_the_new_foe(monkeypatch):
    """Both fainted: the exp went out before the replacements, then only my new one faced the new foe"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"]), _mon("Bulbasaur", 50, ["Tackle"])],
                [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    my_active(arr)[Pok.CURRENT_HP] = 0
    opp_active(arr)[Pok.CURRENT_HP] = 0
    grant_exp(arr)
    switch_in_action(arr, 1)
    assert arr[Field.EXP_MASK] == 0b10


def test_transformed_level_up_reloads_its_own_stats():
    """pokeplatinum BattleSystem_ReloadPokemon: a Transformed Pokemon gets its own new stats back, and
    switch-out restores those"""
    arr = _mon("Charmander", 20).to_np()
    arr[Pok.VOL_STATUS2] |= VolStatus2.TRANSFORM
    arr[Pok.ATTACK] = 200
    arr[Pok.EXP] = EXP_TABLE[arr[Pok.GROWTH], 21]
    _level_up(arr)
    fresh = _mon("Charmander", 21).to_np()
    assert arr[Pok.ATTACK] == fresh[Pok.ATTACK] == arr[Pok.ORIG_ATTACK]


@pytest.mark.parametrize("exp, expected", [(0, "start"), (10 ** 7, "end")])
def test_exp_kept_inside_its_level(exp, expected):
    """A level edited by hand can't leave exp that levels up at once, or below its level"""
    p = Pokemon("Charmander", "Male", 20, "Blaze", "Hardy", ["Scratch"], exp=exp)
    start, nxt = int(EXP_TABLE[p.growth, 20]), int(EXP_TABLE[p.growth, 21])
    assert p.exp == (start if expected == "start" else nxt - 1)


def test_level_100_gets_nothing(monkeypatch):
    """A level 100 Pokemon gains no exp"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 100, ["Scratch"])], [_mon("Squirtle", 10), _mon("Squirtle", 10)])
    start = my_active(arr)[Pok.EXP]
    turn_sim(0, (MOVE, 0), arr)
    assert my_active(arr)[Pok.EXP] == start


def test_every_species_has_growth_and_exp_yield():
    """PkDB's growth (a row of EXP_TABLE) and base exp, from pokeplatinum's species data"""
    bad = [name for name, d in pkDB.items()
           if d.get("growth") not in range(6) or not isinstance(d.get("base exp"), int) or d["base exp"] <= 0]
    assert not bad, bad


def test_node_rebuilds_a_benched_level_up(monkeypatch):
    """A snapshot keeps the level and exp a benched Pokemon gained (Exp. Share): rebuilt, its stats and max
    HP are the new level's, and the box and Continue see the same max HP"""
    _ko(monkeypatch)
    arr = build([_mon("Charmander", 50, ["Scratch"]), _mon("Bulbasaur", 5, item="Exp. Share")],
                [_mon("Squirtle", 40, ["Tail Whip"]), _mon("Squirtle", 40, ["Tail Whip"])])
    initial = arr.copy()
    turn_sim(0, (MOVE, 0), arr)
    live = pok_slice(arr, 1)
    assert live[Pok.LEVEL] > 5
    snap = NodeSnapshot.from_state(GameState(arr))
    out = reconstruct_battle_array(snap, initial)
    assert (pok_slice(out, 1)[Pok.LEVEL:Pok.SPEED + 1] == live[Pok.LEVEL:Pok.SPEED + 1]).all()
    assert pok_slice(out, 1)[Pok.EXP] == live[Pok.EXP]
    assert bench_max_hp(snap, initial, 1) == live[Pok.MAX_HP]


def test_shedinja_always_has_1_hp():
    """pokeplatinum Pokemon_CalcStats: Shedinja's max HP is 1 at any level, a level-up keeps it there"""
    arr = _mon("Shedinja", 20, ["Scratch"], ability="Wonder Guard").to_np()
    assert arr[Pok.MAX_HP] == arr[Pok.CURRENT_HP] == 1
    arr[Pok.EXP] = EXP_TABLE[arr[Pok.GROWTH], 23]
    _level_up(arr)
    assert arr[Pok.LEVEL] == 23 and arr[Pok.MAX_HP] == arr[Pok.CURRENT_HP] == 1


def test_power_trick_level_up_reloads_its_own_stats():
    """pokeplatinum BattleSystem_ReloadPokemon: under Power Trick a level-up brings its own Attack and Defense
    back and the flag stays. A second Power Trick trades them again, and switch-out ends with its own ones"""
    def leveled():
        arr = _mon("Charmander", 20, ["Power Trick"]).to_np()
        engine_helper.power_trick(arr)
        arr[Pok.EXP] = EXP_TABLE[arr[Pok.GROWTH], 21]
        _level_up(arr)
        return arr
    own = _mon("Charmander", 21).to_np()
    arr = leveled()
    assert (arr[Pok.ATTACK], arr[Pok.DEFENSE]) == (own[Pok.ATTACK], own[Pok.DEFENSE])
    assert arr[Pok.VOL_STATUS2] & VolStatus2.POWER_TRICK
    engine_helper.reset_switch_out(arr)
    assert (arr[Pok.ATTACK], arr[Pok.DEFENSE]) == (own[Pok.ATTACK], own[Pok.DEFENSE])
    arr = leveled()
    engine_helper.power_trick(arr)  # the flag goes off, the stats trade
    assert (arr[Pok.ATTACK], arr[Pok.DEFENSE]) == (own[Pok.DEFENSE], own[Pok.ATTACK])
    engine_helper.reset_switch_out(arr)
    assert (arr[Pok.ATTACK], arr[Pok.DEFENSE]) == (own[Pok.ATTACK], own[Pok.DEFENSE])
