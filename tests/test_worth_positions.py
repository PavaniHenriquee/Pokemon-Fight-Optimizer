"""WORTH_PLAN.md Step 5's positions (benchmarks/worth_positions.py) play out the way their docstring says"""
import pytest
from Models.helper import ActionType
from Models.idx_const import Pok, POK_LEN
from NeuralNetwork.arena import Agent, only_action, seed_all
from SearchEngine.mcts_eval import evaluate_terminal
from SearchEngine.models import GameState
from benchmarks.worth_positions import POSITIONS, position_battle, play_position

FIRST_MOVE, SECOND_MOVE = (ActionType.MOVE, 0), (ActionType.MOVE, 1)
TO_SLOT_1 = (ActionType.SWITCH, 1)


def _hp(arr, slot):
    return int(arr[slot * POK_LEN + Pok.CURRENT_HP])


def _play(name, choices, seed=1):
    """The position played with my choices in order, a forced action (the switch after a faint) taken as it
    comes. The battle array at the end"""
    seed_all(seed)
    state = GameState(position_battle(name, 100, 100))
    choices = list(choices)
    while not state.is_terminal():
        action = only_action(state)
        state.step(action if action is not None else choices.pop(0))
    return state.battle_array


def test_positions_put_hp_and_worths_on_their_slots():
    """The ace and the fodder get their worths wherever they stand, the HPs their slots"""
    arr = position_battle("risk", 235, 18)
    assert (_hp(arr, 0), _hp(arr, 1)) == (148, 144)
    assert (arr[Pok.WORTH], arr[POK_LEN + Pok.WORTH]) == (235, 18)
    arr = position_battle("clean", 235, 18)
    assert (_hp(arr, 0), _hp(arr, 1)) == (144, 148)
    assert (arr[Pok.WORTH], arr[POK_LEN + Pok.WORTH]) == (18, 235)
    assert _hp(position_battle("sacrifice", 100, 100), 6) == 125


def test_the_sacrifice_kills_whoever_stays_in():
    """Fixed damage: staying in loses the ace, switching it out first loses the fodder; both win"""
    ace, fodder = POSITIONS["sacrifice"][3:5]
    stay = _play("sacrifice", [FIRST_MOVE, FIRST_MOVE, FIRST_MOVE])
    assert evaluate_terminal(stay)[1:] == (1, 1) and _hp(stay, ace) == 0 and _hp(stay, fodder) > 0
    switch = _play("sacrifice", [TO_SLOT_1, FIRST_MOVE, FIRST_MOVE, FIRST_MOVE])
    assert evaluate_terminal(switch)[1:] == (1, 1) and _hp(switch, fodder) == 0 and _hp(switch, ace) > 0


def test_protect_blocks_the_explosion():
    """The clean line: Protect, the Electrode still faints, nobody loses HP"""
    end = _play("clean", [SECOND_MOVE])
    assert evaluate_terminal(end)[1:] == (1, 0) and (_hp(end, 0), _hp(end, 1)) == (144, 148)


@pytest.mark.slow
def test_the_explosion_kills_the_ace_on_2_rolls_and_the_fodder_on_5():
    """Its 16 damage rolls, from the engine on a Lapras at full HP: 2 reach the ace's 148, 5 the fodder's
    144"""
    damage = set()
    for seed in range(300):
        seed_all(seed)
        arr = position_battle("risk", 100, 100)
        arr[Pok.CURRENT_HP] = arr[Pok.MAX_HP]
        state = GameState(arr)
        state.step(FIRST_MOVE)
        damage.add(int(arr[Pok.MAX_HP]) - _hp(state.battle_array, 0))
    assert len(damage) == 16
    assert sum(d >= 148 for d in damage) == 2 and sum(d >= 144 for d in damage) == 5


def test_a_position_battle_reports_who_was_hit():
    """play_position runs the arena's search loop; in the clean position every line wins"""
    out = play_position("clean", 235, 18, Agent("tiny", 0.01), 3)
    assert out["win"] == 1 and set(out) >= {"ace_dead", "fodder_dead", "ace_hit", "fodder_hit", "clean"}
    assert out["clean"] == int(not out["ace_hit"] and not out["fodder_hit"])
