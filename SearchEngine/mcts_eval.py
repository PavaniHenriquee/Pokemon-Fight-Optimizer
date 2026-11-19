"""Evaluation of terminal and current state"""
import random
import numpy as np
from Utils.jit import njit
from Utils.helper import get_type_effectiveness
from Models.idx_const import(
    Pok, POK_LEN, OFFSET_MOVE, MOVE_STRIDE, SIDE_TOXIC_SPIKES, SIDE_SPIKES, DEFAULT_WORTH
)
from Models.constants import (
    _FIELD_MY_POK, _FIELD_OPP_POK, _FIELD_WEATHER, _POK_CURRENT_HP, _POK_MAX_HP, _POK_ID, _POK_WORTH,
    _ACTIONTYPE_MOVE, _MOVECATEGORY_STATUS, _MOVE_CATEGORY,
    _POK_TYPE1, _POK_TYPE2, _MOVE_POWER, _SEC_CHANCE, _FIELD_TURN, _FIELD_PHASE,
    _BATTLEPHASE_TURN_START, _FIELD_MY_SIDE_COND, _FIELD_OPP_SIDE_COND, _MOVE_ID,
    _MOVE_SIDE_CONDITION, _MOVE_TARGET, _SIDECONDITION_TOXIC_SPIKES, _FIELD_GRAVITY_TURNS,
    _MOVENAME_GRAVITY, _MOVE_OH_KO, _TYPES_GROUND, _MOVE_STATUS, _MOVE_VOL_STATUS,
    _MOVE_BOOST_ACC, _POK_ACCURACY_STAT_STAGE, _MOVENAME_SUBSTITUTE, _MOVENAME_EMBARGO,
    _MOVENAME_TRICK, _MOVENAME_SWITCHEROO, _ITEM_ID, _SEC_TARGET, _MOVENAME_TORMENT,
    _MOVENAME_IMPRISON, _MOVENAME_SPITE, _POK_VOL_STATUS2, _VOLSTATUS2_TORMENT, _VOLSTATUS2_MEAN_LOOK,
    _MOVENAME_SNORE, _MOVENAME_SLEEP_TALK, _MOVENAME_DREAM_EATER, _MOVENAME_NIGHTMARE,
    _MOVENAME_REST, _MOVENAME_PSYCHO_SHIFT, _POK_STATUS, _STATUS_SLEEP, _POK_VOL_STATUS,
    _VOLSTATUS_NIGHTMARE, _POK_AB_ID, _MOVENAME_HEAL_BLOCK, _SIDECONDITION_SPIKES,
    _MOVENAME_MAGNET_RISE, _FLAGS_FUTURE_MOVE, _SIDECONDITION_FUTURE_SIGHT, _SIDECONDITION_WISH,
    _MOVENAME_WISH, _MOVENAME_STOCKPILE, _MOVENAME_SWALLOW, _MOVENAME_SPIT_UP, _MOVENAME_MIRACLE_EYE,
)
from Models.constants import (
    _MOVENAME_GASTRO_ACID, _MOVENAME_ROLE_PLAY, _MOVENAME_SKILL_SWAP, _FIELD_TERRAIN,
    _MOVENAME_MIMIC, _MOVENAME_SKETCH, _MOVENAME_TRANSFORM,
)
from Models.helper import TARGET_SELF_SIDE
from Models.helper import count_party, count_Id
from Models.trainer_ai_helper import check_immunity_pty, check_resistance_pty
from Models.trainer_ai import return_idx
from SearchEngine.models import valid_actions_array, is_terminal_arr, step_arr
from Engine.damage_calc import calculate_damage, gravity_types, EXPLODE_MOVES
from Engine.engine_helper import (
    calculate_crit, struggle, ohko_fails, ability_immune, sub_blocks_move, substitute_fails,
    has_substitute, heal_blocked, magnet_rise_fails, stockpile_count, spit_up_move, STOCKPILE_MAX,
    imprison_fails, spite_slot, TRAP_MOVES, LOCK_ON_MOVES, status_move_fails, type_move_fails,
)
from Engine.ability_helper import (
    levitates, effective_weather, normalized_type, grounded_by_item, weather_ball_move, magnet_risen
)
from Engine.battle import _move_weather, FOE_SIDE_TARGET, TOXIC_SPIKES_MAX, SPIKES_MAX
from Engine.status_calc import (
    ability_blocks_status, stat_drop_blocked, STAT_MAPPING, sleep_blocked, SLEEP_AB_IM
)
from Engine.speed import check_speed, has_tailwind, trick_room_up
from Models.item import embargoed


@njit
def party_hp_fraction(battle_array, offset, maxp):
    """Compute sum(current_hp / max_hp) across a party (0..6)"""
    total_frac = 0.0
    for i in range(maxp):
        start = offset + i * POK_LEN
        curr = battle_array[start + _POK_CURRENT_HP]
        mx = battle_array[start + _POK_MAX_HP]
        if mx <= 0:
            frac = 0.0
        else:
            frac = max(0.0, curr) / mx
        total_frac += frac
    return total_frac / maxp  # normalized 0..1

def count_fainted(battle_array, offset, maxp):
    """ Opposite of count party"""
    fallen = 0
    for i in range(maxp):
        start = offset + i * POK_LEN
        if battle_array[start + Pok.CURRENT_HP] <= 0:
            fallen += 1
    return fallen


# A win never scores below this, whatever the worths (WORTH_PLAN.md decision 5)
MIN_WIN_VALUE = 0.05
# A win with deaths costs DEATH_STEP, plus DEATH_COST per DEFAULT_WORTH of each Pokemon that died (decision 5)
DEATH_STEP = 0.10
DEATH_COST = 0.33


@njit
def dead_worth(battle_array):
    """Sum of Pok.WORTH over my fainted Pokemon"""
    total = 0
    for i in range(6):
        start = i * POK_LEN
        if battle_array[start + _POK_ID] != 0 and battle_array[start + _POK_CURRENT_HP] <= 0:
            total += battle_array[start + _POK_WORTH]
    return total


@njit
def evaluate_terminal(battle_array):
    """
    Terminal evaluation for MCTS backprop.
    - Loss => 0
    - draw => 0
    - Win starts at 1
    - A win with deaths loses DEATH_STEP, plus DEATH_COST per DEFAULT_WORTH of each fainted Pokemon's worth
    (WORTH_PLAN.md decision 5), never below MIN_WIN_VALUE
    - Win values gets a small penalty for larger number of turns, so it don't stall unnecessarily
    """
    my_pty = battle_array[0:(6 * POK_LEN)]
    opp_pty = battle_array[(6 * POK_LEN):(12 * POK_LEN)]
    my_pty_count = count_Id(my_pty)
    my_alive = count_party(my_pty)
    dead = my_pty_count - my_alive
    if my_alive == 0:
        return 0.0, 0, dead
    opp_alive = count_party(opp_pty)
    if dead:
        win_value = 1.0 - DEATH_STEP - DEATH_COST * (dead_worth(battle_array) / DEFAULT_WORTH)
    else:
        win_value = 1.0

    if opp_alive == 0:
        turn = battle_array[_FIELD_TURN]
        turn_penalty = min(0.10, turn * 0.0005)
        return max(MIN_WIN_VALUE, win_value - turn_penalty), 1, dead

    # Fallback to if the game haven't finished yet, but max depth reached
    opp_pty_count = count_Id(opp_pty)
    my_hp = party_hp_fraction(battle_array, 0, my_pty_count)
    opp_hp = party_hp_fraction(battle_array, 6 * POK_LEN, opp_pty_count)
    heuristic = my_hp / (my_hp + opp_hp + 1e-9)  # 0..1 continuous
    return heuristic * 0.35, 0, dead


@njit
def _weighted_choice(act_types, act_idxs, weights, n):
    best_i = 0
    best_w = weights[0]
    total  = weights[0]
    for i in range(1, n):
        total += weights[i]
        if weights[i] > best_w:
            best_w = weights[i]
            best_i = i

    if best_w >= total * 0.90:
        return act_types[best_i], act_idxs[best_i]

    r = random.randrange(total)
    cum = 0
    for i in range(n):
        cum += weights[i]
        if r < cum:
            return act_types[i], act_idxs[i]
    return act_types[n - 1], act_idxs[n - 1]  # safety fallback


ABILITY_CHANGE_MOVES = (_MOVENAME_GASTRO_ACID, _MOVENAME_ROLE_PLAY, _MOVENAME_SKILL_SWAP)
COPY_MOVES = (_MOVENAME_MIMIC, _MOVENAME_SKETCH, _MOVENAME_TRANSFORM)


@njit
def field_move_fails(move, battle_array):
    """My side or weather move that would do nothing: already up, Toxic Spikes or Spikes at max
    layers, the same weather, or Gravity already up"""
    if move[_MOVE_ID] == _MOVENAME_GRAVITY:
        return battle_array[_FIELD_GRAVITY_TURNS] > 0
    if move[_MOVE_ID] == _MOVENAME_WISH:
        return (battle_array[_FIELD_MY_SIDE_COND] & _SIDECONDITION_WISH) != 0
    cond = move[_MOVE_SIDE_CONDITION]
    if cond:
        side = _FIELD_OPP_SIDE_COND if move[_MOVE_TARGET] == FOE_SIDE_TARGET else _FIELD_MY_SIDE_COND
        if cond == _SIDECONDITION_TOXIC_SPIKES:
            return battle_array[side + SIDE_TOXIC_SPIKES] >= TOXIC_SPIKES_MAX
        if cond == _SIDECONDITION_SPIKES:
            return battle_array[side + SIDE_SPIKES] >= SPIKES_MAX
        return (battle_array[side] & cond) != 0
    move_weather = _move_weather(move[_MOVE_ID])
    return move_weather != 0 and move_weather == battle_array[_FIELD_WEATHER]


@njit
def status_move_blocked(move, me, foe, weather):
    """A status move aimed at the foe that its ability makes useless: the status it gives is one
    ability_blocks_status keeps off, or every stat drop it causes is one stat_drop_blocked stops.
    Also one the foe's Substitute stops, and my Substitute when it would fail. Embargo on a foe
    already under it, Heal Block on a foe already under it, Trick and Switcheroo with no item on
    either side, a Magnet Rise that would fail, Torment, Mean Look, Block or Spider Web on a foe
    already under it, an Imprison or Spite that would fail, Lock-On or Mind Reader while my lock is up,
    Miracle Eye on a foe already identified"""
    if move[_MOVE_ID] == _MOVENAME_SUBSTITUTE:
        return substitute_fails(me)
    if sub_blocks_move(move, me, foe):
        return True
    if move[_MOVE_ID] == _MOVENAME_EMBARGO:
        return embargoed(foe)
    if move[_MOVE_ID] == _MOVENAME_HEAL_BLOCK:
        return heal_blocked(foe)
    if move[_MOVE_ID] == _MOVENAME_TRICK or move[_MOVE_ID] == _MOVENAME_SWITCHEROO:
        return me[_ITEM_ID] == 0 and foe[_ITEM_ID] == 0
    if move[_MOVE_ID] == _MOVENAME_MAGNET_RISE:
        return magnet_rise_fails(me)
    if move[_MOVE_ID] == _MOVENAME_STOCKPILE:
        return stockpile_count(me) >= STOCKPILE_MAX
    if move[_MOVE_ID] == _MOVENAME_SWALLOW:
        return stockpile_count(me) == 0
    if move[_MOVE_ID] == _MOVENAME_TORMENT:
        return foe[_POK_VOL_STATUS2] & _VOLSTATUS2_TORMENT != 0
    if move[_MOVE_ID] in TRAP_MOVES:
        return foe[_POK_VOL_STATUS2] & _VOLSTATUS2_MEAN_LOOK != 0
    if move[_MOVE_ID] == _MOVENAME_IMPRISON:
        return imprison_fails(me, foe)
    if move[_MOVE_ID] == _MOVENAME_SPITE:
        return spite_slot(foe) < 0
    if move[_MOVE_ID] in LOCK_ON_MOVES or move[_MOVE_ID] == _MOVENAME_MIRACLE_EYE:
        return status_move_fails(move, me, foe)
    # Gastro Acid, Role Play or Skill Swap that would fail
    if move[_MOVE_ID] in ABILITY_CHANGE_MOVES:
        return status_move_fails(move, me, foe)
    # Mimic, Sketch or Transform that would fail
    if move[_MOVE_ID] in COPY_MOVES:
        return status_move_fails(move, me, foe)
    if move[_MOVE_TARGET] in TARGET_SELF_SIDE:
        return False
    status = move[_MOVE_STATUS]
    if status:
        return ability_blocks_status(foe, me, status, weather)
    if move[_MOVE_VOL_STATUS]:
        return False
    drops = 0
    for move_idx, stat_idx in STAT_MAPPING:
        boost = move[move_idx]
        if boost > 0:
            return False
        if boost < 0:
            if not stat_drop_blocked(foe, me, stat_idx):
                return False
            drops += 1
    acc = move[_MOVE_BOOST_ACC]
    if acc > 0:
        return False
    if acc < 0:
        if not stat_drop_blocked(foe, me, _POK_ACCURACY_STAT_STAGE):
            return False
        drops += 1
    return drops > 0


@njit
def sleep_move_fails(move, me, foe):
    """The sleep moves that would fail: Snore and Sleep Talk with me awake, Dream Eater and Nightmare
    on a foe that isn't asleep (Dream Eater also behind its Substitute, Nightmare once it has one),
    Rest asleep, at full HP, with Insomnia or Vital Spirit or in an uproar, Psycho Shift with no
    status on me or one on the foe. No ability is revealed"""
    move_id = move[_MOVE_ID]
    if move_id == _MOVENAME_SNORE or move_id == _MOVENAME_SLEEP_TALK:
        return me[_POK_STATUS] != _STATUS_SLEEP
    if move_id == _MOVENAME_DREAM_EATER:
        return foe[_POK_STATUS] != _STATUS_SLEEP or has_substitute(foe)
    if move_id == _MOVENAME_NIGHTMARE:
        return foe[_POK_STATUS] != _STATUS_SLEEP or foe[_POK_VOL_STATUS] & _VOLSTATUS_NIGHTMARE != 0
    if move_id == _MOVENAME_REST:
        return (
            me[_POK_STATUS] == _STATUS_SLEEP
            or me[_POK_CURRENT_HP] >= me[_POK_MAX_HP]
            or me[_POK_AB_ID] in SLEEP_AB_IM
            or sleep_blocked(me, foe)
        )
    if move_id == _MOVENAME_PSYCHO_SHIFT:
        return me[_POK_STATUS] == 0 or foe[_POK_STATUS] != 0
    return False


IMNTY = np.full(6,-1, dtype=np.int16)
RES   = np.full(6,-1, dtype=np.int16)


@njit
def rollout_pref(battle_array, opp_choice, actions) -> tuple:
    """
    Prefer certain moves to reduce noise
    """
    my_idx = battle_array[_FIELD_MY_POK]
    opp_idx = battle_array[_FIELD_OPP_POK]
    c_pok = battle_array[
        (my_idx * POK_LEN):
        ((my_idx+1) * POK_LEN)
    ]
    o_pok = battle_array[
        ((opp_idx+6) * POK_LEN):
        ((opp_idx+7) * POK_LEN)
    ]
    my_pty = battle_array[0:(6 * POK_LEN)]
    weather = effective_weather(battle_array)
    my_side = battle_array[_FIELD_MY_SIDE_COND]
    opp_side = battle_array[_FIELD_OPP_SIDE_COND]
    gravity = battle_array[_FIELD_GRAVITY_TURNS] > 0
    imnty = IMNTY.copy()
    res = RES.copy()
    # Arbitrary number to accommodate when i died and need to switch, so AI don't have an action
    if opp_choice is None:
        opp_choice = -50

    if opp_choice != 10 and opp_choice>=0:  # Struggle
        # Weather Ball with the weather's type and power, as it will run
        o_move = weather_ball_move(
            o_pok[OFFSET_MOVE + opp_choice * MOVE_STRIDE: OFFSET_MOVE + (opp_choice + 1) * MOVE_STRIDE],
            weather
        )
        o_move = spit_up_move(o_move, o_pok)
        if o_move[_MOVE_OH_KO]:
            # Counted as a KO whenever it can work, so the safer path stays in mind
            o_dmg = 0 if ohko_fails(o_pok, c_pok) else c_pok[_POK_CURRENT_HP]
        elif o_move[_FLAGS_FUTURE_MOVE]:
            # Future Sight hits two turns later, not this one
            o_dmg = 0
        else:
            o_dmg = calculate_damage(
                o_pok, c_pok, o_move, weather, calculate_crit(o_pok, c_pok, o_move, my_side), None,
                my_side, gravity, opp_side
            )
        o_mv_type = normalized_type(o_pok, o_move)
        imnty = check_immunity_pty(my_pty, o_pok, o_mv_type, my_idx, gravity, weather)
        res   = check_resistance_pty(my_pty, o_pok, o_mv_type, my_idx, gravity, weather)
    elif opp_choice < 0:  # Switch or potion
        o_dmg = 0
    else:
        o_dmg = struggle(o_pok, c_pok, False, my_side, weather)
    opp_hp_ratio = o_pok[_POK_CURRENT_HP] * 4 // o_pok[_POK_MAX_HP]
    my_speed, opp_speed = check_speed(c_pok, o_pok, weather, has_tailwind(my_side), has_tailwind(opp_side))
    faster = my_speed < opp_speed if trick_room_up(battle_array) else my_speed > opp_speed
    can_survive = o_dmg < c_pok[_POK_CURRENT_HP]
    act_types = np.empty(10, dtype=np.int16)
    act_idxs  = np.empty(10, dtype=np.int16)
    weights   = np.empty(10, dtype=np.int32)
    n_ev = 0

    for i in range(len(actions)):
        a_type = actions[i, 0]
        a_idx  = actions[i, 1]
        weight = np.int32(1)


        if a_type == _ACTIONTYPE_MOVE:
            if a_idx == 10:
                continue
            move = weather_ball_move(
                c_pok[OFFSET_MOVE + a_idx * MOVE_STRIDE: OFFSET_MOVE + (a_idx + 1) * MOVE_STRIDE], weather
            )
            move = spit_up_move(move, c_pok)
            cat = move[_MOVE_CATEGORY]

            if cat == _MOVECATEGORY_STATUS:
                # Status moves: give a small base weight so they're not excluded,
                # unless it's a side or weather move that would fail or the foe's ability stops it
                weight = 0 if (
                    field_move_fails(move, battle_array)
                    or status_move_blocked(move, c_pok, o_pok, weather)
                    or type_move_fails(move, c_pok, o_pok, battle_array[_FIELD_TERRAIN], weather)
                    or sleep_move_fails(move, c_pok, o_pok)
                ) else 1

            else:
                # Cheap type effectiveness first — no damage calc. eff_ratio is in quarters:
                # 0 immune, 1 = 0.25x, 2 = 0.5x, 4 neutral, 8 = 2x, 16 = 4x
                move_type = normalized_type(c_pok, move)
                o_t1, o_t2 = gravity_types(
                    move_type, o_pok[_POK_TYPE1], o_pok[_POK_TYPE2], gravity or grounded_by_item(o_pok)
                )
                eff, den = get_type_effectiveness(move_type, o_t1, o_t2)
                eff_ratio = eff * 4 // den

                if (
                    eff_ratio == 0
                    or (move_type == _TYPES_GROUND and levitates(o_pok, c_pok, gravity))
                    or (move_type == _TYPES_GROUND and magnet_risen(o_pok))
                    or ability_immune(move, c_pok, o_pok, gravity)
                    or sleep_move_fails(move, c_pok, o_pok)
                ):
                    weight = 0  # immune (type, Levitate, an absorbing ability) — never pick this
                elif move[_FLAGS_FUTURE_MOVE]:
                    # Hits two turns later, typeless: no damage calc, it fails while one is waiting
                    weight = 0 if opp_side & _SIDECONDITION_FUTURE_SIGHT else 1
                elif move[_MOVE_ID] == _MOVENAME_SPIT_UP and stockpile_count(c_pok) == 0:
                    weight = 0
                elif move[_MOVE_ID] in EXPLODE_MOVES:
                    # Kills the user: kept out of the damage calc like the trainer AI's
                    # MOVE_EXCEP, so it never gets a KO or effectiveness bonus
                    weight = 1
                elif move[_MOVE_OH_KO]:
                    # No damage calc either, and it never works from a lower level or into Sturdy
                    weight = 0 if ohko_fails(c_pok, o_pok) else 1
                else:
                    # STAB bonus
                    stab = move_type == c_pok[_POK_TYPE1] or move_type == c_pok[_POK_TYPE2]

                    # Only do full damage calc if it looks like a KO candidate
                    likely_strong = (
                        eff_ratio >= 8                          # super effective
                        or (stab and move[_MOVE_POWER] >= 60)   # strong STAB
                        or (opp_hp_ratio == 0 and eff_ratio >= 4 and opp_choice >= 0)  # <25% HP, non-resisted
                        or (opp_hp_ratio == 1 and eff_ratio >= 4 and stab)  # <50% HP, STAB neutral
                    )

                    if likely_strong:
                        dmg = calculate_damage(
                            c_pok, o_pok, move, weather, False, None, opp_side, gravity, my_side
                        )
                        if dmg >= o_pok[_POK_CURRENT_HP] and (faster or can_survive):
                            weight = 100  # KO when safe to do so
                        elif eff_ratio == 16:
                            weight = 30
                        elif eff_ratio == 8:
                            weight = 15
                        elif stab:
                            weight = 4
                    else:
                        # Resisted or neutral, no calc — rough signal only
                        if eff_ratio == 4:
                            weight = 2 if stab else 1
                        else:  # 0.5x
                            weight = 1

                    # Secondary effect scaled by chance. A sure one on the user is the move's
                    # own stat drop (Close Combat), not a bonus
                    if move[_SEC_CHANCE] and not (
                        move[_SEC_CHANCE] == 100 and move[_SEC_TARGET] in TARGET_SELF_SIDE
                    ):
                        weight += move[_SEC_CHANCE] // 10

        else:  # switch
            if o_dmg >= c_pok[_POK_CURRENT_HP] and not faster:
                # Get hp from switching — only consider if it helps survive
                switch_hp = battle_array[(a_idx) * POK_LEN + _POK_CURRENT_HP]
                if switch_hp > o_dmg:
                    if a_idx in imnty:
                        weight = 110
                    elif a_idx in res:
                        weight = 80
                    else:
                        weight = 50

        if weight > 0:
            act_types[n_ev] = a_type
            act_idxs[n_ev]  = a_idx
            weights[n_ev]   = weight
            n_ev += 1

    if n_ev == 0:
        r = random.randint(0, len(actions) - 1)
        return actions[r, 0], actions[r, 1]

    return _weighted_choice(act_types, act_idxs, weights, n_ev)


@njit
def rollout_arr(battle_array, max_depth=100, heuristic_prob=0.48):
    """
    Mixed rollout fully in njit, plays on battle_array in place: sometimes uses the
    rollout heuristic, sometimes a random action, then evaluates the final state.
    Returns (value, win, dead)
    """
    depth = 0
    while depth < max_depth and not is_terminal_arr(battle_array):
        actions = valid_actions_array(battle_array)
        n = len(actions)
        if n == 0:
            break

        if battle_array[_FIELD_PHASE] != _BATTLEPHASE_TURN_START:
            opp_move = -50  # Death or Baton Pass phase, only my replacement is chosen
        else:
            opp_move = return_idx(battle_array)

        if random.random() < heuristic_prob:
            act = rollout_pref(battle_array, opp_move, actions)
            a_type = act[0]
            a_idx = act[1]
        else:
            r = random.randrange(n)
            a_type = actions[r, 0]
            a_idx = actions[r, 1]

        step_arr(battle_array, int(a_type), int(a_idx), opp_move)
        depth += 1
    return evaluate_terminal(battle_array)
