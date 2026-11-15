"""Exp from a fainted foe and the level-ups it brings, mid-battle (pokeplatinum BtlCmd_CalcExpGain,
BattleScript_GetExpTask). Moves a level would teach aren't learned, and no EVs are gained (RP gives none)"""
from Utils.jit import njit
from Utils.exp_tables import EXP_TABLE, MAX_LEVEL
from Models.idx_const import POK_LEN
from DataBase.PkDB import PokemonName
from Models.constants import (
    _FIELD_MY_POK, _FIELD_OPP_POK, _FIELD_EXP_MASK, _ITEM_ID, _ITEMNAMES_EXP_SHARE, _ITEMNAMES_LUCKY_EGG,
    _POK_ID, _POK_LEVEL, _POK_CURRENT_HP, _POK_MAX_HP, _POK_ATTACK, _POK_ORIG_ATTACK, _POK_EXP,
    _POK_GROWTH, _POK_BASE_EXP, _POK_NATURE_PLUS, _POK_NATURE_MINUS, _POK_BASE_IV_HP, _POK_VOL_STATUS2,
    _VOLSTATUS2_TRANSFORM, _VOLSTATUS2_POWER_TRICK, _VOLSTATUS2_POWER_TRICK_UNDONE, _POK_ORIG_ID,
)


SHEDINJA = PokemonName.SHEDINJA


@njit
def flag_exp_gain(battle_array, is_mine):
    """
    A Pokemon entering the field (pokeplatinum BattleSystem_FlagBattlerExpGain): mine joins the
    ones facing the foe while that foe is up, a foe coming in starts over with my active
    """
    my_idx = battle_array[_FIELD_MY_POK]
    if is_mine:
        opp_idx = battle_array[_FIELD_OPP_POK]
        if battle_array[(opp_idx + 6) * POK_LEN + _POK_CURRENT_HP] > 0:
            battle_array[_FIELD_EXP_MASK] |= 1 << my_idx
    else:
        battle_array[_FIELD_EXP_MASK] = 1 << my_idx


@njit
def stat_at_level(pok, k, lvl):
    """Its stat k at a level (pokeplatinum Pokemon_CalcStats, no EVs): 0 max HP, 1-5 Attack to Speed"""
    if k == 0:
        own = pok[_POK_ORIG_ID] if pok[_POK_VOL_STATUS2] & _VOLSTATUS2_TRANSFORM else pok[_POK_ID]
        if own == SHEDINJA:
            return 1
        return pok[_POK_BASE_IV_HP] * lvl // 100 + lvl + 10
    stat = pok[_POK_BASE_IV_HP + k] * lvl // 100 + 5
    if pok[_POK_NATURE_PLUS] == k:
        return stat * 110 // 100
    if pok[_POK_NATURE_MINUS] == k:
        return stat * 90 // 100
    return stat


@njit
def level_to(pok, lvl):
    """A benched Pokemon rebuilt at a level it reached: level, max HP and stats, HP left as it is"""
    pok[_POK_LEVEL] = lvl
    pok[_POK_MAX_HP] = stat_at_level(pok, 0, lvl)
    for k in range(5):
        pok[_POK_ATTACK + k] = stat_at_level(pok, k + 1, lvl)


@njit
def _calc_stats(pok):
    """
    pokeplatinum Pokemon_CalcStats for the new level, then BattleSystem_ReloadPokemon: the HP goes
    up by what the max HP did, and the battle stats are its own ones again, also while Transformed
    (the copy keeps its moves). Under Power Trick the flag stays with its own Attack and Defense back
    """
    lvl = pok[_POK_LEVEL]
    new_max = stat_at_level(pok, 0, lvl)
    pok[_POK_CURRENT_HP] += new_max - pok[_POK_MAX_HP]
    pok[_POK_MAX_HP] = new_max
    transformed = pok[_POK_VOL_STATUS2] & _VOLSTATUS2_TRANSFORM != 0
    for k in range(5):
        stat = stat_at_level(pok, k + 1, lvl)
        pok[_POK_ATTACK + k] = stat
        if transformed:
            pok[_POK_ORIG_ATTACK + k] = stat
    if pok[_POK_VOL_STATUS2] & _VOLSTATUS2_POWER_TRICK:
        pok[_POK_VOL_STATUS2] |= _VOLSTATUS2_POWER_TRICK_UNDONE
    else:
        pok[_POK_VOL_STATUS2] &= ~_VOLSTATUS2_POWER_TRICK_UNDONE


@njit
def _level_up(pok):
    """One level at a time while the exp reaches the next one (pokeplatinum Pokemon_ShouldLevelUp)"""
    growth = pok[_POK_GROWTH]
    while pok[_POK_LEVEL] < MAX_LEVEL and pok[_POK_EXP] >= EXP_TABLE[growth, pok[_POK_LEVEL] + 1]:
        pok[_POK_LEVEL] += 1
        _calc_stats(pok)
    if pok[_POK_LEVEL] >= MAX_LEVEL:
        pok[_POK_EXP] = EXP_TABLE[growth, MAX_LEVEL]


@njit
def grant_exp(battle_array):
    """
    The foe's active fainted: base exp * its level / 7, split among my alive Pokemon that faced it,
    half of it among the alive Exp. Share holders when there is one (each share at least 1). Lucky
    Egg and the trainer battle are x150/100 each (pokeplatinum BtlCmd_CalcExpGain). Paid once: the
    foe's exp yield goes to 0. Mine with untracked exp still take their share, and gain nothing
    """
    opp = (battle_array[_FIELD_OPP_POK] + 6) * POK_LEN
    if battle_array[opp + _POK_CURRENT_HP] > 0 or battle_array[opp + _POK_BASE_EXP] == 0:
        return
    exp = battle_array[opp + _POK_BASE_EXP] * battle_array[opp + _POK_LEVEL] // 7
    battle_array[opp + _POK_BASE_EXP] = 0
    mask = battle_array[_FIELD_EXP_MASK]
    gaining = 0
    sharing = 0
    for i in range(6):
        b = i * POK_LEN
        if battle_array[b + _POK_ID] == 0 or battle_array[b + _POK_CURRENT_HP] <= 0:
            continue
        if mask & (1 << i):
            gaining += 1
        if battle_array[b + _ITEM_ID] == _ITEMNAMES_EXP_SHARE:
            sharing += 1
    if gaining == 0 and sharing == 0:
        return
    if sharing:
        gained = max(1, (exp // 2) // gaining) if gaining else 0
        shared = max(1, (exp // 2) // sharing)
    else:
        gained = max(1, exp // gaining)
        shared = 0
    for i in range(6):
        pok = battle_array[i * POK_LEN:(i + 1) * POK_LEN]
        if (pok[_POK_ID] == 0 or pok[_POK_CURRENT_HP] <= 0 or pok[_POK_EXP] < 0
                or pok[_POK_LEVEL] >= MAX_LEVEL):
            continue
        total = gained if mask & (1 << i) else 0
        if pok[_ITEM_ID] == _ITEMNAMES_EXP_SHARE:
            total += shared
        if total == 0:
            continue
        if pok[_ITEM_ID] == _ITEMNAMES_LUCKY_EGG:
            total = total * 150 // 100
        total = total * 150 // 100
        pok[_POK_EXP] += total
        _level_up(pok)
