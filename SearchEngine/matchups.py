"""Matchups for the best party (docs/PARTY_PLAN.md Step 3c): one-on-one duels between my Pokemon and the
trainer's, with the engine's own damage estimate (NeuralNetwork/models.py _estimate_move, which takes the
weather and the screens) and speed order (Engine/speed.py _speed: the weather, stat stages, Tailwind), and
the combos that change them: weather, Trick Room, screens, Tailwind, Baton Pass. Plain Python. The picker
narrows its lists with them and refuses changes that lose a won duel; its searches still decide.

A duel, in its Conditions:
- each side's best expected share of the other's max HP a turn (worth.py's _damaging and _move_factor: no
  crit, a fixed roll, times the accuracy, half for a charge or recharge move), plus what the end of the turn
  takes or gives back (the weather's sixteenth, Rain Dish, Ice Body, Dry Skin, Solar Power, Leftovers, Black
  Sludge)
- who moves first: the faster, the slower under Trick Room, a tie half and half. A priority move that knocks
  the other out from full goes first. Focus Sash survives a knock-out from full at 1 HP
- the score, as worth.py's _duels: 1 for a win, LOSS_CREDIT times the share of the foe's HP taken before
  falling for a loss
"""
import math
from dataclasses import dataclass
import numpy as np
from DataBase.loader import pkDB, moveDB
from Engine.speed import _speed
from Models.constants import (
    _POK_MAX_HP, _MOVE_PRIORITY, _SIDECONDITION_REFLECT, _SIDECONDITION_LIGHT_SCREEN,
    _WEATHER_SUN, _WEATHER_RAIN, _WEATHER_HAIL, _WEATHER_SANDSTORM,
    _POK_ATTACK_STAT_STAGE, _POK_DEFENSE_STAT_STAGE, _POK_SPECIAL_ATTACK_STAT_STAGE,
    _POK_SPECIAL_DEFENSE_STAT_STAGE, _POK_SPEED_STAT_STAGE,
)
from Models.idx_const import POK_LEN
from NeuralNetwork.models import _estimate_move
from NeuralNetwork.scenarios import TRAINERS
from SearchEngine.packages import BOOSTS
from SearchEngine.worth import _damaging, _move_factor, LOSS_CREDIT
from Utils.build import make_pokemon

WEATHER_ABILITIES = {"Drizzle": _WEATHER_RAIN, "Drought": _WEATHER_SUN, "Sand Stream": _WEATHER_SANDSTORM,
                     "Snow Warning": _WEATHER_HAIL}
WEATHER_MOVES = {"Rain Dance": _WEATHER_RAIN, "Sunny Day": _WEATHER_SUN, "Sandstorm": _WEATHER_SANDSTORM,
                 "Hail": _WEATHER_HAIL}
WEATHER_NAMES = {_WEATHER_RAIN: "rain", _WEATHER_SUN: "sun", _WEATHER_SANDSTORM: "sand",
                 _WEATHER_HAIL: "hail"}
CHIP = 1 / 16
SAFE = {  # the types and abilities a weather doesn't hurt (Magic Guard: no indirect damage)
    _WEATHER_SANDSTORM: (("Rock", "Ground", "Steel"), ("Sand Veil", "Magic Guard")),
    _WEATHER_HAIL: (("Ice",), ("Snow Cloak", "Ice Body", "Magic Guard")),
}
WEATHER_TURN = {  # (ability, weather): the share of max HP it gains (or loses, below 0) at the end of a turn
    ("Rain Dish", _WEATHER_RAIN): 1 / 16, ("Ice Body", _WEATHER_HAIL): 1 / 16,
    ("Dry Skin", _WEATHER_RAIN): 1 / 8, ("Dry Skin", _WEATHER_SUN): -1 / 8,
    ("Solar Power", _WEATHER_SUN): -1 / 8,
}
LEFTOVERS = 1 / 16
SCREENS = {"Reflect": _SIDECONDITION_REFLECT, "Light Screen": _SIDECONDITION_LIGHT_SCREEN}
_STAGES = {"boost_atk": _POK_ATTACK_STAT_STAGE, "boost_def": _POK_DEFENSE_STAT_STAGE,
           "boost_spatk": _POK_SPECIAL_ATTACK_STAT_STAGE, "boost_spdef": _POK_SPECIAL_DEFENSE_STAT_STAGE,
           "boost_speed": _POK_SPEED_STAT_STAGE}
# What MoveDB's boost fields don't say [SD]: Belly Drum maximizes Attack, a non-Ghost's Curse is +1 Attack
# and Defense, -1 Speed. Acupressure's stat is random, so it isn't passed
_MORE_BOOSTS = {"Belly Drum": {"boost_atk": 6}, "Curse": {"boost_atk": 1, "boost_def": 1, "boost_speed": -1}}


@dataclass(frozen=True)
class Conditions:
    """What a duel is fought in: the weather, Trick Room, my side's screens (SIDECONDITION bits), Tailwind on
    my side, and the stat stages my Pokemon starts with ((stage index, stages) pairs, a Baton Pass's)"""
    weather: int = 0
    trick_room: bool = False
    screens: int = 0
    tailwind: bool = False
    boosts: tuple = ()


@dataclass(frozen=True)
class Duel:
    """A duel's result: score (1 a win), wins, first (1 moves first, 0 second, 0.5 a speed tie), and the
    turns each side needs to knock the other out (math.inf: it can't)"""
    score: float
    wins: bool
    first: float
    my_turns: float
    foe_turns: float


class Fighter:
    """A Pokemon dict as a duel needs it: its array, its damaging moves, its types"""

    def __init__(self, mon):
        self.mon = mon
        self.arr = make_pokemon(mon).to_np()
        self.moves = _damaging(mon["moves"])
        self.types = tuple(pkDB[mon["name"]]["type"])
        self.ability, self.item = mon.get("ability"), mon.get("item")

    def boosted(self, boosts):
        """Its array with the stat stages added (at most +6 and at least -6), and its side's party array"""
        arr = self.arr.copy()
        for index, stages in boosts:
            arr[index] = max(-6, min(6, int(arr[index]) + stages))
        party = np.zeros(6 * POK_LEN, dtype=np.int32)
        party[:POK_LEN] = arr
        return arr, party


def boosts_of(move):
    """((stage index, stages), ...) a move raises on its user, empty for a move that raises none"""
    fields = _MORE_BOOSTS.get(move) or {k: v for k, v in moveDB[move].items() if k in _STAGES}
    return tuple((_STAGES[k], v) for k, v in fields.items())


def _best_hit(att, att_arr, att_party, dfn_arr, weather, def_side):
    """(best share of dfn's max HP one of att's moves takes in a turn, the best of its priority moves)"""
    best = first = 0.0
    for name, row in att.moves:
        dmg = _estimate_move(att_arr, dfn_arr, row, weather, False, 0, def_side, att_party)[3]
        share = _move_factor(name, row) * dmg / max(1, dfn_arr[_POK_MAX_HP])
        best = max(best, share)
        if row[_MOVE_PRIORITY] > 0:
            first = max(first, share)
    return best, first


def end_of_turn(f, weather):
    """The share of its max HP f loses at the end of a turn (below 0: it gains)"""
    loss = 0.0
    types, abilities = SAFE.get(weather, ((), ()))
    if weather in SAFE and not set(f.types) & set(types) and f.ability not in abilities:
        loss += CHIP
    loss -= WEATHER_TURN.get((f.ability, weather), 0.0)
    if f.item == "Leftovers" or (f.item == "Black Sludge" and "Poison" in f.types):
        loss -= LEFTOVERS
    return loss


def _turns(per_turn, first_hit, sash):
    """Turns to knock out a Pokemon from full taking per_turn a turn, first_hit the first turn; a Focus Sash
    hangs on at 1 HP from full"""
    if per_turn <= 0:
        return math.inf
    if first_hit >= 1:
        return 2 if sash else 1
    return 1 + math.ceil(max(0.0, 1.0 - first_hit) / per_turn)


def duel(me, foe, cond=Conditions()):
    """me (a Fighter, mine) against foe (a Fighter, the trainer's) in cond"""
    arr, party = me.boosted(cond.boosts)
    foe_party = np.zeros(6 * POK_LEN, dtype=np.int32)
    foe_party[:POK_LEN] = foe.arr
    mine, mine_first = _best_hit(me, arr, party, foe.arr, cond.weather, 0)
    theirs, theirs_first = _best_hit(foe, foe.arr, foe_party, arr, cond.weather, cond.screens)
    mine_turn = mine + end_of_turn(foe, cond.weather)
    theirs_turn = theirs + end_of_turn(me, cond.weather)
    my_turns = _turns(mine_turn, mine, foe.item == "Focus Sash")
    foe_turns = _turns(theirs_turn, theirs, me.item == "Focus Sash")
    fast, slow = _speed(arr, cond.weather, cond.tailwind), _speed(foe.arr, cond.weather, False)
    if cond.trick_room:
        fast, slow = slow, fast
    if mine_first >= 1 > theirs_first:
        first = 1.0
    elif theirs_first >= 1 > mine_first:
        first = 0.0
    else:
        first = 1.0 if fast > slow else 0.0 if fast < slow else 0.5
    win_first = 1.0 if my_turns <= foe_turns else LOSS_CREDIT * min(1.0, mine * foe_turns)
    win_second = 1.0 if my_turns < foe_turns else LOSS_CREDIT * min(1.0, mine * max(0, foe_turns - 1))
    score = first * win_first + (1 - first) * win_second
    return Duel(score, score >= 1.0, first, my_turns, foe_turns)


def foes_of(trainer):
    """The trainer's team as Fighters, in its order"""
    return [Fighter(f) for f in TRAINERS[trainer]["team"]]


def trainer_weather(trainer):
    """The weather the trainer's own abilities set (Roark's Hippowdon's sand), 0 for none. A foe's weather
    move only counts in its own duels (foe_conditions)"""
    for f in TRAINERS[trainer]["team"]:
        if f.get("ability") in WEATHER_ABILITIES:
            return WEATHER_ABILITIES[f["ability"]]
    return 0


def foe_conditions(trainer, cond=Conditions()):
    """cond for each foe's duel: the trainer's ability weather, or the foe's own weather move, unless cond
    has a weather of mine"""
    base = cond.weather or trainer_weather(trainer)
    out = []
    for f in TRAINERS[trainer]["team"]:
        weather = cond.weather or next((WEATHER_MOVES[m] for m in f["moves"] if m in WEATHER_MOVES), base)
        out.append(Conditions(weather, cond.trick_room, cond.screens, cond.tailwind, cond.boosts))
    return out


def combos_of(mon):
    """[(name, Conditions)] the combos a Pokemon sets up for its partners: its weather (an ability or a
    move), Trick Room, Reflect and Light Screen, Tailwind, a Baton Pass of a boost it knows"""
    out = []
    moves = [m for m in mon["moves"] if m]
    if mon.get("ability") in WEATHER_ABILITIES:
        weather = WEATHER_ABILITIES[mon["ability"]]
        out.append((WEATHER_NAMES[weather], Conditions(weather=weather)))
    for m in moves:
        if m in WEATHER_MOVES and all(c.weather != WEATHER_MOVES[m] for _, c in out):
            out.append((WEATHER_NAMES[WEATHER_MOVES[m]], Conditions(weather=WEATHER_MOVES[m])))
    if "Trick Room" in moves:
        out.append(("Trick Room", Conditions(trick_room=True)))
    screens = sum(bit for name, bit in SCREENS.items() if name in moves)
    if screens:
        out.append(("screens", Conditions(screens=screens)))
    if "Tailwind" in moves:
        out.append(("Tailwind", Conditions(tailwind=True)))
    if "Baton Pass" in moves:
        for m in moves:
            if m in BOOSTS and boosts_of(m):
                out.append((f"Baton Pass ({m})", Conditions(boosts=boosts_of(m))))
    return out


class Grid:
    """Duels of a list of my Pokemon dicts against a trainer's team, in plain conditions and in each combo,
    cached by (member index, combo name)"""

    def __init__(self, team, trainer):
        self.team, self.trainer = team, trainer
        self.fighters = [Fighter(m) for m in team]
        self.foes = foes_of(trainer)
        self.combos = [combos_of(m) for m in team]  # what each member sets up
        self._duels = {}

    def duels(self, i, combo=None):
        """Member i's duels against each foe, plain or in a combo (name, Conditions)"""
        key = (i, combo[0] if combo else None)
        if key not in self._duels:
            conds = foe_conditions(self.trainer, combo[1] if combo else Conditions())
            self._duels[key] = [duel(self.fighters[i], foe, c) for foe, c in zip(self.foes, conds)]
        return self._duels[key]

    def beaten(self, party):
        """{foe index: [(member index, the combo name or None)]} the party's wins, its combos included: a
        combo helps the partners of the member that sets it up, and an ability weather its setter too"""
        out = {j: [] for j in range(len(self.foes))}
        for i in party:
            for j, d in enumerate(self.duels(i)):
                if d.wins:
                    out[j].append((i, None))
        for setter in party:
            for combo in self.combos[setter]:
                ability = self.team[setter].get("ability") in WEATHER_ABILITIES and combo[1].weather
                for i in party:
                    if i == setter and not ability:
                        continue
                    for j, d in enumerate(self.duels(i, combo)):
                        if d.wins and all(m != i for m, _ in out[j]):
                            out[j].append((i, combo[0]))
        return out

    def answered(self, party):
        """How many of the trainer's Pokemon the party beats in a duel, its combos included"""
        return sum(1 for wins in self.beaten(party).values() if wins)

    def combo_help(self, party):
        """{combo name: [member indices it turns a lost duel into a won one for]} for the party's combos"""
        out = {}
        for j, wins in self.beaten(party).items():
            for i, combo in wins:
                if combo is not None:
                    out.setdefault(combo, [])
                    if i not in out[combo]:
                        out[combo].append(i)
        return out
