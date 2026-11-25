"""
State encoder: battle_array -> the network's input, fully njit.

encode(battle_array, feats, ids, slot_map) fills three caller-owned buffers and allocates nothing:

  feats (float32, FEATS_LEN):
    MOVES  [SLOTS][4][MOVE_LEN]  per move: static part (MOVE_STATIC_LEN) then dynamic part
    POKS   [SLOTS][POK_LEN_NN]
    FIELD  [FIELD_FEATS]
  ids (int32, IDS_LEN): per slot species, ability, item (POK_ID_NAMES), then per move slot its id.
    Raw engine ids; Step 4 maps them through the weights file's vocabulary.
  slot_map (int32, SLOTS): which battle_array Pokemon (0-11) sits in each slot, -1 for an empty one.

Slot order: my active, my bench by party slot, foe active, foe bench by party slot. A fainted or
empty slot is all zeros (its slot_map entry still names a fainted Pokemon).

The static move part is read from MOVE_TABLE by move id, so it depends on the id alone and can be
cached per id. Everything that changes in battle (type, power, PP, matchup) is in the dynamic part.

Matchups: every live Pokemon's moves against the opposing active, both sides, with the engine's
damage calc at a fixed roll and no crit, so encoding draws no RNG and doesn't touch the array.

Every width is len() of a name tuple. Each _write_* takes (out, offset, ...) and returns the offset
after its block; the tests check that it lands on the declared width.
"""
import hashlib
import numpy as np
from Utils.jit import njit
from Utils.helper import get_type_effectiveness
from Models import constants as _constants, idx_const as _idx_const
from Models.idx_const import (
    POK_LEN, MOVE_STRIDE, OFFSET_MOVE, SIDE_REFLECT_TURNS, SIDE_LIGHT_SCREEN_TURNS, SIDE_MIST_TURNS,
    SIDE_SAFEGUARD_TURNS, SIDE_LUCKY_CHANT_TURNS, SIDE_TAILWIND_TURNS, SIDE_TOXIC_SPIKES, SIDE_SPIKES,
    SIDE_WISH_TURNS, SIDE_FUTURE_TURNS, SIDE_FUTURE_DAMAGE, WORTH_CAP,
)
from Models.helper import (
    VolStatus, VolStatus2, SideCondition, Types, Status, Weather, Potions, Enemy_AI_Knows,
    TARGET_SELF_SIDE,
)
from Models.move import MOVE_TABLE
from Models.constants import (
    _FIELD_MY_POK, _FIELD_OPP_POK, _FIELD_TURN, _FIELD_WEATHER, _FIELD_WEATHER_DURATION,
    _FIELD_TRICKROOM, _FIELD_GRAVITY_TURNS, _FIELD_PHASE, _FIELD_MY_ENTER_FIELD, _FIELD_OPP_ENTER_FIELD,
    _FIELD_MY_SIDE_COND, _FIELD_OPP_SIDE_COND, _FIELD_PENDING_OPP_MOVE,
    _FIELD_MY_LAST_MOVE, _FIELD_AI_TOOK_DMG_LAST_TURN, _FIELD_AI_KNOWS,
    _FIELD_AI_ITEM1, _FIELD_AI_ITEM2, _FIELD_AI_ITEM3, _FIELD_AI_ITEM4,
    _BATTLEPHASE_DEATH_END_OF_TURN, _BATTLEPHASE_BATON_PASS,
    _POK_ID, _POK_LEVEL, _POK_TYPE1, _POK_TYPE2, _POK_CURRENT_HP, _POK_MAX_HP,
    _POK_ATTACK, _POK_DEFENSE, _POK_SPECIAL_ATTACK, _POK_SPECIAL_DEFENSE, _POK_SPEED,
    _POK_ATTACK_STAT_STAGE, _POK_DEFENSE_STAT_STAGE, _POK_SPECIAL_ATTACK_STAT_STAGE,
    _POK_SPECIAL_DEFENSE_STAT_STAGE, _POK_SPEED_STAT_STAGE, _POK_ACCURACY_STAT_STAGE,
    _POK_EVASION_STAT_STAGE, _POK_STATUS, _POK_VOL_STATUS, _POK_VOL_STATUS2,
    _POK_SLEEP_COUNTER, _POK_BADLY_POISON, _POK_CONFUSION_COUNTER, _POK_DMG_TAKEN,
    _POK_CHARGE_RECHARGE, _POK_LOCKED_MOVE, _POK_TURNS, _POK_TURNS_ACTIVE, _POK_GENDER,
    _POK_PROTECT_COUNT, _POK_TRAP_TURNS, _POK_TAUNT_TURNS, _POK_ENCORE_TURNS, _POK_DISABLE_TURNS,
    _POK_YAWN_TURNS, _POK_PERISH_TURNS, _POK_UPROAR_TURNS, _POK_CONSEC_COUNT, _POK_LAST_MOVE_ID,
    _POK_CONSUMED_ITEM, _POK_ITEM_KNOCKED_OFF, _POK_AB_KNOWN, _POK_SEMI_INV_MOVE,
    _POK_METRONOME_COUNT, _POK_SUB_HP, _POK_CHOICE_LOCK, _POK_EMBARGO_TURNS, _POK_HEAL_BLOCK_TURNS,
    _POK_MAGNET_RISE_TURNS, _POK_RAMPAGE_TURNS, _POK_STOCKPILE, _POK_LOCK_ON_TURNS, _POK_AB_ID, _POK_WORTH,
    _ITEM_ID,
    _MOVE_ID, _MOVE_CATEGORY, _MOVE_TARGET, _MOVE_POWER, _MOVE_ACCURACY,
    _MOVE_CRIT_RATIO, _MOVE_WILL_CRIT, _MOVE_OH_KO, _MOVE_PRIORITY, _MOVE_IGNORE_IMMUNITY, _MOVE_PP,
    _MOVE_MULTI_HIT_MIN, _MOVE_MULTI_HIT_MAX, _MOVE_SELF_SWITCH, _MOVE_FORCE_SWITCH, _MOVE_DAMAGE,
    _MOVE_STATUS, _MOVE_VOL_STATUS, _MOVE_HAS_CRASH_DAMAGE, _MOVE_SELFDESTRUCT, _MOVE_SLEEP_USABLE,
    _MOVE_BOOST_ATK, _MOVE_BOOST_DEF, _MOVE_BOOST_SPATK, _MOVE_BOOST_SPDEF, _MOVE_BOOST_SPEED,
    _MOVE_BOOST_ACC, _MOVE_BOOST_EV, _MOVE_SIDE_CONDITION, _MOVE_RECOIL, _MOVE_CHARGE_RECHARGE,
    _MOVE_DRAIN,
    _FLAGS_BYPASS_SUB, _FLAGS_CONTACT, _FLAGS_DEFROST, _FLAGS_FUTURE_MOVE, _FLAGS_GRAVITY,
    _FLAGS_PROTECT, _FLAGS_PUNCH, _FLAGS_REFLECTABLE, _FLAGS_SOUND, _FLAGS_SNATCH,
    _SEC_CHANCE, _SEC_TARGET, _SEC_BOOST_ATK, _SEC_BOOST_DEF, _SEC_BOOST_SPATK, _SEC_BOOST_SPDEF,
    _SEC_BOOST_SPEED, _SEC_BOOST_ACC, _SEC_BOOST_EV, _SEC_VOL_STATUS, _SEC_STATUS, _SEC_CHANCE2,
    _SEC_VOL_STATUS2,
    _MOVECATEGORY_PHYSICAL, _MOVECATEGORY_SPECIAL, _MOVECATEGORY_STATUS,
    _MOVENAME_MAGNITUDE, _MOVENAME_EARTHQUAKE, _TYPES_GROUND, _GENDER_MALE, _GENDER_FEMALE,
    _DAMAGESOURCES_LEVEL, _DAMAGESOURCES_PSYWAVE, _DAMAGESOURCES_HALVE_HP, _DAMAGESOURCES_ENDEAVOR,
    _DAMAGESOURCES_BIDE, _VOLSTATUS_BIDE, _MOVENAME_BEAT_UP, _MOVENAME_PRESENT, _MOVENAME_TRIPLE_KICK,
    _ABILITYNAMES_SKILL_LINK,
)
from DataBase.MoveDB import PHYSICAL, SPECIAL, FIRE_WATER_ELECTRIC
from Engine.damage_calc import (
    calculate_damage, variable_power, matchup_types, is_scrappy, beat_up_base, TRIPLE_KICK_STEP,
)
from Engine.engine_helper import (
    move_blocked, imprisoned, max_pp, ohko_fails, ability_immune, spit_up_move, resist_berry_applies,
)
from Engine.battle import MULTIHIT_PROB
from Engine.ability_helper import (
    effective_weather, normalized_type, weather_ball_move, levitates, magnet_risen,
)
from Engine.speed import check_speed, has_tailwind


def _members(cls):
    """An enum or bitmap class's (name, value) pairs in declaration order"""
    return tuple((k, v) for k, v in vars(cls).items() if k.isupper() and isinstance(v, int))


VOL_BITS = _members(VolStatus)
VOL2_BITS = _members(VolStatus2)
SIDE_BITS = _members(SideCondition)
_VOL_MASKS = tuple(v for _, v in VOL_BITS)
_VOL2_MASKS = tuple(v for _, v in VOL2_BITS)
_SIDE_MASKS = tuple(v for _, v in SIDE_BITS)
_AI_KNOWS_MASKS = tuple(v for _, v in _members(Enemy_AI_Knows))

TYPE_NAMES = tuple(k.lower() for k, _ in _members(Types))          # values 1..N_TYPES
STATUS_NAMES = tuple(k.lower() for k, _ in _members(Status))       # values 1..N_STATUS
WEATHER_NAMES = tuple(k.lower() for k, _ in _members(Weather))     # values 1..N_WEATHER
POTION_NAMES = tuple(k.lower() for k, _ in _members(Potions))      # values 1..N_POTIONS
N_TYPES = len(TYPE_NAMES)
N_STATUS = len(STATUS_NAMES)
N_WEATHER = len(WEATHER_NAMES)
N_POTIONS = len(POTION_NAMES)
N_AI_KNOWS = len(_AI_KNOWS_MASKS)

SLOTS = 12
N_MOVES = 4
FIXED_ROLL = 92            # middle of the 85-100 damage roll
MAGNITUDE_AVG_POWER = 71   # Magnitude 4-10's powers weighted by their odds
MEAN_HITS = sum(MULTIHIT_PROB) / len(MULTIHIT_PROB)  # a 2-5 move's expected hits
PRESENT_POWERS = (40, 80, 120)  # Present's damaging rolls and their odds in tenths (battle._present_move)
PRESENT_TENTHS = (4, 3, 1)

# ── Normalization scales ──────────────────────────────────────────────────────
_STAT = 512.0
_POWER = 250.0
_POWER_CAP = 2.0           # Rollout, Fury Cutter and doubled moves go past 250
_PRIORITY = 7.0
_STAGE = 6.0
_BOOST = 2.0
_TURN = 100.0


def _onehot(prefix, names):
    return tuple(f"{prefix}_{n}" for n in names)


_STAGE_IDX = (
    _POK_ATTACK_STAT_STAGE, _POK_DEFENSE_STAT_STAGE, _POK_SPECIAL_ATTACK_STAT_STAGE,
    _POK_SPECIAL_DEFENSE_STAT_STAGE, _POK_SPEED_STAT_STAGE, _POK_ACCURACY_STAT_STAGE,
    _POK_EVASION_STAT_STAGE,
)
_STAT_IDX = (_POK_ATTACK, _POK_DEFENSE, _POK_SPECIAL_ATTACK, _POK_SPECIAL_DEFENSE, _POK_SPEED)
_BOOST_NAMES = ('atk', 'def', 'spatk', 'spdef', 'speed', 'acc', 'ev')
_MOVE_BOOST_IDX = (
    _MOVE_BOOST_ATK, _MOVE_BOOST_DEF, _MOVE_BOOST_SPATK, _MOVE_BOOST_SPDEF, _MOVE_BOOST_SPEED,
    _MOVE_BOOST_ACC, _MOVE_BOOST_EV,
)
_SEC_BOOST_IDX = (
    _SEC_BOOST_ATK, _SEC_BOOST_DEF, _SEC_BOOST_SPATK, _SEC_BOOST_SPDEF, _SEC_BOOST_SPEED,
    _SEC_BOOST_ACC, _SEC_BOOST_EV,
)
_FLAG_NAMES = (
    'bypass_sub', 'contact', 'defrost', 'future_move', 'gravity', 'protect', 'punch',
    'reflectable', 'sound', 'snatch',
)
_FLAG_IDX = (
    _FLAGS_BYPASS_SUB, _FLAGS_CONTACT, _FLAGS_DEFROST, _FLAGS_FUTURE_MOVE, _FLAGS_GRAVITY,
    _FLAGS_PROTECT, _FLAGS_PUNCH, _FLAGS_REFLECTABLE, _FLAGS_SOUND, _FLAGS_SNATCH,
)

# ── Block names, the widths come from these ───────────────────────────────────
MOVE_STATIC_NAMES = (
    ('present', 'physical', 'special', 'status_move', 'power', 'accuracy', 'always_hits',
     'crit_ratio', 'will_crit', 'ohko', 'priority', 'ignore_immunity', 'multi_hit_min',
     'multi_hit_max', 'self_switch', 'force_switch', 'fixed_damage', 'vol_status', 'crash_damage',
     'selfdestruct', 'sleep_usable', 'targets_self', 'side_condition', 'recoil', 'charge_turn',
     'recharge', 'drain')
    + _onehot('boost', _BOOST_NAMES)
    + _onehot('inflicts', STATUS_NAMES)
    + _onehot('flag', _FLAG_NAMES)
    + ('sec_chance', 'sec_self', 'sec_vol_status', 'sec_chance2', 'sec_vol_status2')
    + _onehot('sec_boost', _BOOST_NAMES)
    + _onehot('sec_inflicts', STATUS_NAMES)
)
MOVE_DYN_NAMES = (
    ('pp_ratio', 'no_pp', 'blocked', 'last_used', 'eff_power')
    + _onehot('eff_type', TYPE_NAMES)
    + ('effectiveness', 'damage', 'ko')
)
MOVE_STATIC_LEN = len(MOVE_STATIC_NAMES)
MOVE_DYN_LEN = len(MOVE_DYN_NAMES)
MOVE_LEN = MOVE_STATIC_LEN + MOVE_DYN_LEN

POK_NAMES = (
    ('alive', 'hp_ratio', 'max_hp', 'attack', 'defense', 'spatk', 'spdef', 'speed', 'level')
    + _onehot('stage', _BOOST_NAMES)
    + _onehot('status', STATUS_NAMES)
    + ('sleep_counter', 'toxic_counter', 'confusion', 'dmg_taken', 'charging', 'recharging',
       'locked', 'turns', 'turns_active', 'male', 'female', 'protect_count', 'trap', 'taunt',
       'encore', 'disable', 'yawn', 'perish', 'uproar', 'consec', 'consumed_item', 'knocked_off',
       'ab_known', 'semi_inv', 'metronome', 'sub_hp', 'choice_locked', 'embargo', 'heal_block',
       'magnet_rise', 'rampage', 'stockpile', 'lock_on', 'has_item')
    + _onehot('type', TYPE_NAMES)
    + _onehot('vol', tuple(k.lower() for k, _ in VOL_BITS))
    + _onehot('vol2', tuple(k.lower() for k, _ in VOL2_BITS))
    + ('worth',)
)
POK_LEN_NN = len(POK_NAMES)

SIDE_NAMES = (
    _onehot('cond', tuple(k.lower() for k, _ in SIDE_BITS))
    + ('reflect', 'light_screen', 'mist', 'safeguard', 'lucky_chant', 'tailwind', 'toxic_spikes',
       'spikes', 'wish', 'future_turns', 'future_damage')
)
_LAST_MOVE_NAMES = ('has_last_move', 'is_physical', 'is_special', 'is_status', 'fire_water_electric')
FIELD_NAMES = (
    ('turn',)
    + _onehot('weather', WEATHER_NAMES) + ('weather_turns',)
    + _onehot('eff_weather', WEATHER_NAMES)
    + ('trick_room', 'gravity', 'phase_death', 'phase_baton_pass', 'pending_opp_move',
       'pending_flinched', 'my_enter_field', 'opp_enter_field', 'faster', 'speed_tie', 'speed_share')
    + _onehot('my', SIDE_NAMES) + _onehot('opp', SIDE_NAMES)
    + tuple(f"ai_item{i + 1}_{n}" for i in range(4) for n in POTION_NAMES)
    + _onehot('my_last', _LAST_MOVE_NAMES)
    + _onehot('took_dmg', TYPE_NAMES)
    + _onehot('ai_knows', tuple(k.lower() for k, _ in _members(Enemy_AI_Knows)))
)
SIDE_LEN = len(SIDE_NAMES)
FIELD_FEATS = len(FIELD_NAMES)

POK_ID_NAMES = ('species', 'ability', 'item')
N_POK_IDS = len(POK_ID_NAMES)

MOVES_OFFSET = 0
POKS_OFFSET = MOVES_OFFSET + SLOTS * N_MOVES * MOVE_LEN
FIELD_OFFSET = POKS_OFFSET + SLOTS * POK_LEN_NN
FEATS_LEN = FIELD_OFFSET + FIELD_FEATS
MOVE_IDS_OFFSET = SLOTS * N_POK_IDS
IDS_LEN = MOVE_IDS_OFFSET + SLOTS * N_MOVES

# The policy head's own inputs per Pokemon of mine (policy_feats). encode doesn't write them, so encoder_hash
# doesn't cover them: policy_hash does
POLICY_NAMES = (
    'best_in', 'second_in', 'ko_in', 'kos_in', 'mean_in', 'best_out', 'ko_out', 'mean_out',
    'speed_ratio', 'faster', 'hp',
)
POLICY_FEATS = len(POLICY_NAMES)
POLICY_VERSION = 1  # bump by hand like ENCODER_VERSION
_DAMAGE_COL = MOVE_STATIC_LEN + MOVE_DYN_NAMES.index('damage')
_KO_COL = MOVE_STATIC_LEN + MOVE_DYN_NAMES.index('ko')

# Bump by hand when a feature's meaning changes without its name changing (a scale, a formula)
ENCODER_VERSION = 1
_LAYOUT_PREFIXES = ("_POK_", "_FIELD_", "_MOVE_", "_FLAGS_", "_SEC_", "_ITEM_")


def _int_attrs(module, prefixes=None):
    return sorted(
        (k, v) for k, v in vars(module).items()
        if isinstance(v, int) and not isinstance(v, bool) and k.lstrip("_").isupper()
        and (prefixes is None or k.startswith(prefixes))
    )


def layout_hash() -> str:
    """The battle_array layout: every slot index and size, not the enum ids (the weights file's
    vocabulary covers those). Raw states stored with one hash don't fit another"""
    text = repr((_int_attrs(_constants, _LAYOUT_PREFIXES), _int_attrs(_idx_const)))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def encoder_hash() -> str:
    """What encode writes: its block names, slot counts and ENCODER_VERSION"""
    text = repr((ENCODER_VERSION, SLOTS, N_MOVES, MOVE_STATIC_NAMES, MOVE_DYN_NAMES, POK_NAMES,
                 FIELD_NAMES, POK_ID_NAMES))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def policy_hash() -> str:
    """What policy_feats writes: POLICY_NAMES and POLICY_VERSION"""
    return hashlib.sha256(repr((POLICY_VERSION, POLICY_NAMES)).encode()).hexdigest()[:16]

# Same order as SIDE_NAMES' timers, relative to the side's SIDE_COND
_SIDE_TIMERS = (
    SIDE_REFLECT_TURNS, SIDE_LIGHT_SCREEN_TURNS, SIDE_MIST_TURNS, SIDE_SAFEGUARD_TURNS,
    SIDE_LUCKY_CHANT_TURNS, SIDE_TAILWIND_TURNS, SIDE_TOXIC_SPIKES, SIDE_SPIKES, SIDE_WISH_TURNS,
    SIDE_FUTURE_TURNS,
)
_SIDE_TIMER_SCALE = (8.0, 8.0, 5.0, 5.0, 5.0, 4.0, 2.0, 3.0, 2.0, 3.0)
_AI_ITEM_IDX = (_FIELD_AI_ITEM1, _FIELD_AI_ITEM2, _FIELD_AI_ITEM3, _FIELD_AI_ITEM4)


# ── Small writers ─────────────────────────────────────────────────────────────

@njit
def _clip(x, hi=1.0):
    return x if x < hi else hi


@njit
def _onehot_value(out, c, value, n):
    """Values 1..n get a bit, 0 or anything else leaves the block zero"""
    if 1 <= value <= n:
        out[c + value - 1] = 1.0
    return c + n


@njit
def _bitmap(out, c, value, masks):
    for i in range(len(masks)):
        if value & masks[i]:
            out[c + i] = 1.0
    return c + len(masks)


# ── Moves ─────────────────────────────────────────────────────────────────────

@njit
def write_move_static(out, c, move_id):
    """The part of a move that depends on its id alone, read from MOVE_TABLE"""
    mv = MOVE_TABLE[move_id]
    cat = mv[_MOVE_CATEGORY]
    acc = mv[_MOVE_ACCURACY]
    out[c] = 1.0
    out[c + 1] = cat == _MOVECATEGORY_PHYSICAL
    out[c + 2] = cat == _MOVECATEGORY_SPECIAL
    out[c + 3] = cat == _MOVECATEGORY_STATUS
    out[c + 4] = _clip(mv[_MOVE_POWER] / _POWER, _POWER_CAP)
    out[c + 5] = 0.0 if acc < 0 else acc / 100.0
    out[c + 6] = acc < 0
    out[c + 7] = mv[_MOVE_CRIT_RATIO] / 4.0
    out[c + 8] = mv[_MOVE_WILL_CRIT] != 0
    out[c + 9] = mv[_MOVE_OH_KO] != 0
    out[c + 10] = mv[_MOVE_PRIORITY] / _PRIORITY
    out[c + 11] = mv[_MOVE_IGNORE_IMMUNITY] != 0
    out[c + 12] = mv[_MOVE_MULTI_HIT_MIN] / 5.0
    out[c + 13] = mv[_MOVE_MULTI_HIT_MAX] / 5.0
    out[c + 14] = mv[_MOVE_SELF_SWITCH] != 0
    out[c + 15] = mv[_MOVE_FORCE_SWITCH] != 0
    out[c + 16] = mv[_MOVE_DAMAGE] != 0
    out[c + 17] = mv[_MOVE_VOL_STATUS] != 0
    out[c + 18] = mv[_MOVE_HAS_CRASH_DAMAGE] != 0
    out[c + 19] = mv[_MOVE_SELFDESTRUCT] != 0
    out[c + 20] = mv[_MOVE_SLEEP_USABLE] != 0
    out[c + 21] = mv[_MOVE_TARGET] in TARGET_SELF_SIDE
    out[c + 22] = mv[_MOVE_SIDE_CONDITION] != 0
    out[c + 23] = mv[_MOVE_RECOIL] / 100.0
    out[c + 24] = mv[_MOVE_CHARGE_RECHARGE] > 0
    out[c + 25] = mv[_MOVE_CHARGE_RECHARGE] < 0
    out[c + 26] = mv[_MOVE_DRAIN] / 100.0
    c += 27
    for i in range(len(_MOVE_BOOST_IDX)):
        out[c + i] = mv[_MOVE_BOOST_IDX[i]] / _BOOST
    c += len(_MOVE_BOOST_IDX)
    c = _onehot_value(out, c, mv[_MOVE_STATUS], N_STATUS)
    for i in range(len(_FLAG_IDX)):
        out[c + i] = mv[_FLAG_IDX[i]] != 0
    c += len(_FLAG_IDX)
    out[c] = mv[_SEC_CHANCE] / 100.0
    out[c + 1] = mv[_SEC_TARGET] in TARGET_SELF_SIDE
    out[c + 2] = mv[_SEC_VOL_STATUS] != 0
    out[c + 3] = mv[_SEC_CHANCE2] / 100.0
    out[c + 4] = mv[_SEC_VOL_STATUS2] != 0
    c += 5
    for i in range(len(_SEC_BOOST_IDX)):
        out[c + i] = mv[_SEC_BOOST_IDX[i]] / _BOOST
    c += len(_SEC_BOOST_IDX)
    return _onehot_value(out, c, mv[_SEC_STATUS], N_STATUS)


@njit
def _one_hit(att, dfn, m, weather, gravity, atk_side, def_side, power, first):
    """One hit at the fixed roll, no crit, with power in place of the move's. A resist berry halves
    the first hit only, since that hit eats it"""
    if power != m[_MOVE_POWER]:
        m = m.copy()
        m[_MOVE_POWER] = power
    dmg = calculate_damage(att, dfn, m, weather, False, FIXED_ROLL, def_side, gravity, atk_side)
    if first and resist_berry_applies(att, dfn, m, dmg, gravity):
        return max(1, dmg // 2)
    return dmg


@njit
def _hits(att, m):
    """Expected hits of a multi-hit move: 3 for 2-5 (5 with Skill Link), its count otherwise"""
    lo = m[_MOVE_MULTI_HIT_MIN]
    hi = m[_MOVE_MULTI_HIT_MAX]
    if lo == 0:
        return 1.0
    if lo != hi:
        return float(hi) if att[_POK_AB_ID] == _ABILITYNAMES_SKILL_LINK else MEAN_HITS
    return float(lo)


@njit
def _fixed_damage(att, dfn, fixed):
    """A move with a DAMAGE source: a fixed amount, or what it reads off the battle"""
    if fixed > 0:
        return float(fixed)
    if fixed == _DAMAGESOURCES_LEVEL or fixed == _DAMAGESOURCES_PSYWAVE:
        return float(att[_POK_LEVEL])  # Psywave's average is the level
    if fixed == _DAMAGESOURCES_HALVE_HP:
        return float(max(1, dfn[_POK_CURRENT_HP] // 2))
    if fixed == _DAMAGESOURCES_ENDEAVOR:
        return float(max(0, dfn[_POK_CURRENT_HP] - att[_POK_CURRENT_HP]))
    if fixed == _DAMAGESOURCES_BIDE and att[_POK_VOL_STATUS] & _VOLSTATUS_BIDE:
        return float(2 * att[_POK_DMG_TAKEN])  # what a Bide under way would release so far
    # Counter, Mirror Coat, Metal Burst: whatever the foe hits it with first, 0 here
    return 0.0


@njit
def _calc_damage(att, dfn, m, weather, gravity, atk_side, def_side, party):
    """A move through the damage calc, its hits added up"""
    move_id = m[_MOVE_ID]
    dmg = 0.0
    if move_id == _MOVENAME_BEAT_UP:
        # One hit per healthy party member, no berry (pokeplatinum BtlCmd_BeatUp)
        for i in range(6):
            member = party[i * POK_LEN:(i + 1) * POK_LEN]
            if member[_POK_CURRENT_HP] > 0 and member[_POK_STATUS] == 0:
                dmg += beat_up_base(member, dfn) * FIXED_ROLL // 100
    elif move_id == _MOVENAME_PRESENT:
        # The damaging rolls weighted by their odds, the heal counts 0
        for i in range(len(PRESENT_POWERS)):
            hit = _one_hit(att, dfn, m, weather, gravity, atk_side, def_side, PRESENT_POWERS[i], True)
            dmg += hit * PRESENT_TENTHS[i] / 10.0
    elif move_id == _MOVENAME_TRIPLE_KICK:
        # Every kick lands, 10, 20 and 30 power
        for i in range(3):
            dmg += _one_hit(
                att, dfn, m, weather, gravity, atk_side, def_side, TRIPLE_KICK_STEP * (i + 1), i == 0
            )
    else:
        # One calc: a resist berry halves the first hit, the rest land in full
        hit = calculate_damage(att, dfn, m, weather, False, FIXED_ROLL, def_side, gravity, atk_side)
        first = max(1, hit // 2) if resist_berry_applies(att, dfn, m, hit, gravity) else hit
        dmg = first + (_hits(att, m) - 1.0) * hit
    return dmg


@njit
def _estimate_move(att, dfn, mv, weather, gravity, atk_side, def_side, party):
    """(type, base power, effectiveness in quarters, expected damage) of att's move into dfn, at a
    fixed roll and no crit. Draws no RNG and writes nothing. party is att's side (6 Pokemon), for
    Beat Up"""
    m = spit_up_move(weather_ball_move(mv, weather), att)
    if m[_MOVE_ID] == _MOVENAME_MAGNITUDE:
        # Earthquake's id keeps the doubling against Dig without Magnitude's power roll
        m = m.copy()
        m[_MOVE_ID] = _MOVENAME_EARTHQUAKE
        m[_MOVE_POWER] = MAGNITUDE_AVG_POWER
    m_type = normalized_type(att, m)
    if m[_MOVE_CATEGORY] == _MOVECATEGORY_STATUS:
        return m_type, 0, 0, 0.0
    t1, t2 = matchup_types(m_type, dfn, gravity, is_scrappy(att))
    eff, den = get_type_effectiveness(m_type, t1, t2)
    quarters = eff * 4 // den
    power = variable_power(att, dfn, m, weather, atk_side, def_side)
    immune = (
        (quarters == 0 and not m[_MOVE_IGNORE_IMMUNITY])
        or (m_type == _TYPES_GROUND and (levitates(dfn, att, gravity) or magnet_risen(dfn)))
        or ability_immune(m, att, dfn, gravity) != 0
    )
    if immune or m[_FLAGS_FUTURE_MOVE]:
        return m_type, power, quarters, 0.0
    if m[_MOVE_OH_KO]:
        return m_type, power, quarters, 0.0 if ohko_fails(att, dfn) else float(dfn[_POK_CURRENT_HP])
    if m[_MOVE_DAMAGE]:
        return m_type, power, quarters, _fixed_damage(att, dfn, m[_MOVE_DAMAGE])
    return m_type, power, quarters, _calc_damage(att, dfn, m, weather, gravity, atk_side, def_side, party)


@njit
def _write_move_dyn(out, c, pok, slot, foe, weather, gravity, atk_side, def_side, party):
    """PP, whether it can be picked, its type and power now, and its matchup against the foe's
    active (zeros when that one has fainted)"""
    mv = pok[OFFSET_MOVE + slot * MOVE_STRIDE:OFFSET_MOVE + (slot + 1) * MOVE_STRIDE]
    move_id = mv[_MOVE_ID]
    pp = mv[_MOVE_PP]
    top = max_pp(pok, slot)
    out[c] = _clip(pp / top) if top > 0 else 0.0
    out[c + 1] = pp <= 0
    out[c + 2] = pp <= 0 or move_blocked(pok, slot, gravity) or imprisoned(foe, move_id)
    out[c + 3] = move_id == pok[_POK_LAST_MOVE_ID]
    m_type, power, quarters, dmg = _estimate_move(pok, foe, mv, weather, gravity, atk_side, def_side, party)
    out[c + 4] = _clip(power / _POWER, _POWER_CAP)
    c = _onehot_value(out, c + 5, m_type, N_TYPES)
    foe_hp = foe[_POK_CURRENT_HP]
    if foe_hp > 0 and mv[_MOVE_CATEGORY] != _MOVECATEGORY_STATUS:
        out[c] = quarters / 16.0
        out[c + 1] = _clip(dmg / foe_hp)
        out[c + 2] = dmg >= foe_hp
    return c + 3


# ── Pokemon ───────────────────────────────────────────────────────────────────

@njit
def _write_counters(out, c, pok, max_hp):
    """Status counters, timers, locks and item flags"""
    out[c] = pok[_POK_SLEEP_COUNTER] / 4.0
    out[c + 1] = _clip(pok[_POK_BADLY_POISON] / 15.0)
    out[c + 2] = pok[_POK_CONFUSION_COUNTER] / 5.0
    out[c + 3] = _clip(pok[_POK_DMG_TAKEN] / max_hp)
    out[c + 4] = pok[_POK_CHARGE_RECHARGE] > 0
    out[c + 5] = pok[_POK_CHARGE_RECHARGE] < 0
    out[c + 6] = pok[_POK_LOCKED_MOVE] != -1
    out[c + 7] = _clip(pok[_POK_TURNS] / 10.0)
    out[c + 8] = _clip(pok[_POK_TURNS_ACTIVE] / 10.0)
    out[c + 9] = pok[_POK_GENDER] == _GENDER_MALE
    out[c + 10] = pok[_POK_GENDER] == _GENDER_FEMALE
    out[c + 11] = _clip(pok[_POK_PROTECT_COUNT] / 3.0)
    out[c + 12] = _clip(pok[_POK_TRAP_TURNS] / 6.0)
    out[c + 13] = _clip(pok[_POK_TAUNT_TURNS] / 5.0)
    out[c + 14] = _clip((pok[_POK_ENCORE_TURNS] // 4) / 8.0)
    out[c + 15] = _clip((pok[_POK_DISABLE_TURNS] // 4) / 7.0)
    out[c + 16] = _clip(pok[_POK_YAWN_TURNS] / 2.0)
    out[c + 17] = _clip(pok[_POK_PERISH_TURNS] / 3.0)
    out[c + 18] = _clip(pok[_POK_UPROAR_TURNS] / 5.0)
    out[c + 19] = _clip(pok[_POK_CONSEC_COUNT] / 5.0)
    out[c + 20] = pok[_POK_CONSUMED_ITEM] != 0
    out[c + 21] = pok[_POK_ITEM_KNOCKED_OFF] != 0
    out[c + 22] = pok[_POK_AB_KNOWN] != 0
    out[c + 23] = pok[_POK_SEMI_INV_MOVE] != 0
    out[c + 24] = _clip(pok[_POK_METRONOME_COUNT] / 10.0)
    out[c + 25] = _clip(pok[_POK_SUB_HP] / max_hp)
    out[c + 26] = pok[_POK_CHOICE_LOCK] != 0
    out[c + 27] = _clip(pok[_POK_EMBARGO_TURNS] / 5.0)
    out[c + 28] = _clip(pok[_POK_HEAL_BLOCK_TURNS] / 5.0)
    out[c + 29] = _clip(pok[_POK_MAGNET_RISE_TURNS] / 5.0)
    out[c + 30] = _clip(pok[_POK_RAMPAGE_TURNS] / 3.0)
    out[c + 31] = _clip(pok[_POK_STOCKPILE] / 3.0)
    out[c + 32] = _clip(pok[_POK_LOCK_ON_TURNS] / 2.0)
    out[c + 33] = pok[_ITEM_ID] != 0
    return c + 34


@njit
def _write_pokemon(out, c, pok):
    max_hp = max(pok[_POK_MAX_HP], 1)
    out[c] = 1.0
    out[c + 1] = pok[_POK_CURRENT_HP] / max_hp
    out[c + 2] = max_hp / _STAT
    for i in range(len(_STAT_IDX)):
        out[c + 3 + i] = pok[_STAT_IDX[i]] / _STAT
    out[c + 8] = pok[_POK_LEVEL] / 100.0
    c += 9
    for i in range(len(_STAGE_IDX)):
        out[c + i] = pok[_STAGE_IDX[i]] / _STAGE
    c += len(_STAGE_IDX)
    c = _onehot_value(out, c, pok[_POK_STATUS], N_STATUS)
    c = _write_counters(out, c, pok, max_hp)
    t1 = pok[_POK_TYPE1]
    t2 = pok[_POK_TYPE2]
    if 1 <= t1 <= N_TYPES:
        out[c + t1 - 1] = 1.0
    if 1 <= t2 <= N_TYPES:
        out[c + t2 - 1] = 1.0
    c += N_TYPES
    c = _bitmap(out, c, pok[_POK_VOL_STATUS], _VOL_MASKS)
    c = _bitmap(out, c, pok[_POK_VOL_STATUS2], _VOL2_MASKS)
    out[c] = pok[_POK_WORTH] / WORTH_CAP
    return c + 1


# ── Field ─────────────────────────────────────────────────────────────────────

@njit
def _write_side(out, c, battle_array, side_idx, active):
    cond = battle_array[side_idx]
    c = _bitmap(out, c, cond, _SIDE_MASKS)
    for i in range(len(_SIDE_TIMERS)):
        out[c + i] = _clip(battle_array[side_idx + _SIDE_TIMERS[i]] / _SIDE_TIMER_SCALE[i])
    c += len(_SIDE_TIMERS)
    future = battle_array[side_idx + SIDE_FUTURE_DAMAGE]
    out[c] = _clip(future / max(active[_POK_MAX_HP], 1))
    return c + 1


@njit
def _write_last_move(out, c, move_id):
    """my_last_move: 0 none yet, -1 Struggle, >0 a move id. What the trainer AI branches on"""
    if move_id != 0:
        is_phys = move_id in PHYSICAL
        is_spec = move_id in SPECIAL
        out[c] = 1.0
        out[c + 1] = is_phys
        out[c + 2] = is_spec
        out[c + 3] = not is_phys and not is_spec
        out[c + 4] = move_id in FIRE_WATER_ELECTRIC
    return c + len(_LAST_MOVE_NAMES)


@njit
def _write_field(out, c, battle_array, my_act, opp_act, weather):
    out[c] = _clip(battle_array[_FIELD_TURN] / _TURN)
    c = _onehot_value(out, c + 1, battle_array[_FIELD_WEATHER], N_WEATHER)
    out[c] = _clip(battle_array[_FIELD_WEATHER_DURATION] / 8.0)
    c = _onehot_value(out, c + 1, weather, N_WEATHER)
    phase = battle_array[_FIELD_PHASE]
    pending = battle_array[_FIELD_PENDING_OPP_MOVE]
    out[c] = _clip(battle_array[_FIELD_TRICKROOM] / 5.0)
    out[c + 1] = _clip(battle_array[_FIELD_GRAVITY_TURNS] / 5.0)
    out[c + 2] = phase == _BATTLEPHASE_DEATH_END_OF_TURN
    out[c + 3] = phase == _BATTLEPHASE_BATON_PASS
    out[c + 4] = pending != 0
    out[c + 5] = pending >= 16
    out[c + 6] = battle_array[_FIELD_MY_ENTER_FIELD] != 0
    out[c + 7] = battle_array[_FIELD_OPP_ENTER_FIELD] != 0
    if my_act[_POK_CURRENT_HP] > 0 and opp_act[_POK_CURRENT_HP] > 0:
        my_spe, opp_spe = check_speed(
            my_act, opp_act, weather,
            has_tailwind(battle_array[_FIELD_MY_SIDE_COND]), has_tailwind(battle_array[_FIELD_OPP_SIDE_COND])
        )
        trick_room = battle_array[_FIELD_TRICKROOM] > 0
        out[c + 8] = my_spe < opp_spe if trick_room else my_spe > opp_spe
        out[c + 9] = my_spe == opp_spe
        out[c + 10] = my_spe / max(my_spe + opp_spe, 1)
    c += 11
    c = _write_side(out, c, battle_array, _FIELD_MY_SIDE_COND, my_act)
    c = _write_side(out, c, battle_array, _FIELD_OPP_SIDE_COND, opp_act)
    for i in range(len(_AI_ITEM_IDX)):
        c = _onehot_value(out, c, battle_array[_AI_ITEM_IDX[i]], N_POTIONS)
    c = _write_last_move(out, c, battle_array[_FIELD_MY_LAST_MOVE])
    c = _onehot_value(out, c, battle_array[_FIELD_AI_TOOK_DMG_LAST_TURN], N_TYPES)
    return _bitmap(out, c, battle_array[_FIELD_AI_KNOWS], _AI_KNOWS_MASKS)


# ── Public API ────────────────────────────────────────────────────────────────

@njit
def fill_slot_map(battle_array, slot_map):
    """Active first, then the bench by party slot, mine then the foe's; -1 for an empty slot"""
    for side in range(2):
        active = battle_array[_FIELD_MY_POK] if side == 0 else battle_array[_FIELD_OPP_POK]
        k = side * 6
        slot_map[k] = side * 6 + active
        k += 1
        for i in range(6):
            if i != active:
                slot_map[k] = side * 6 + i
                k += 1
        for j in range(side * 6, side * 6 + 6):
            if battle_array[slot_map[j] * POK_LEN + _POK_ID] == 0:
                slot_map[j] = -1


@njit
def encode(battle_array, feats, ids, slot_map):
    """Fills feats (FEATS_LEN float32), ids (IDS_LEN int32) and slot_map (SLOTS int32).
    Reads battle_array only and draws no RNG"""
    feats[:] = 0.0
    ids[:] = 0
    fill_slot_map(battle_array, slot_map)
    weather = effective_weather(battle_array)
    gravity = battle_array[_FIELD_GRAVITY_TURNS] > 0
    my_side = battle_array[_FIELD_MY_SIDE_COND]
    opp_side = battle_array[_FIELD_OPP_SIDE_COND]
    my_base = battle_array[_FIELD_MY_POK] * POK_LEN
    opp_base = (battle_array[_FIELD_OPP_POK] + 6) * POK_LEN
    my_act = battle_array[my_base:my_base + POK_LEN]
    opp_act = battle_array[opp_base:opp_base + POK_LEN]

    for s in range(SLOTS):
        p = slot_map[s]
        if p < 0:
            continue
        pok = battle_array[p * POK_LEN:(p + 1) * POK_LEN]
        if pok[_POK_CURRENT_HP] <= 0:
            continue
        mine = s < 6
        foe = opp_act if mine else my_act
        atk_side = my_side if mine else opp_side
        def_side = opp_side if mine else my_side
        party = battle_array[0:6 * POK_LEN] if mine else battle_array[6 * POK_LEN:12 * POK_LEN]
        _write_pokemon(feats, POKS_OFFSET + s * POK_LEN_NN, pok)
        ids[s * N_POK_IDS] = pok[_POK_ID]
        ids[s * N_POK_IDS + 1] = pok[_POK_AB_ID]
        ids[s * N_POK_IDS + 2] = pok[_ITEM_ID]
        for m in range(N_MOVES):
            move_id = pok[OFFSET_MOVE + m * MOVE_STRIDE + _MOVE_ID]
            if move_id == 0:
                continue
            ids[MOVE_IDS_OFFSET + s * N_MOVES + m] = move_id
            c = MOVES_OFFSET + (s * N_MOVES + m) * MOVE_LEN
            c = write_move_static(feats, c, move_id)
            _write_move_dyn(feats, c, pok, m, foe, weather, gravity, atk_side, def_side, party)

    _write_field(feats, FIELD_OFFSET, battle_array, my_act, opp_act, weather)


@njit
def _damage_in(foe, me, weather, gravity, opp_side, my_side, party):
    """(best, second, KO moves, mean) of foe's moves into me, as shares of me's HP up to 1.5"""
    hp = me[_POK_CURRENT_HP]
    best = second = total = 0.0
    kos = n = 0
    for m in range(N_MOVES):
        mv = foe[OFFSET_MOVE + m * MOVE_STRIDE:OFFSET_MOVE + (m + 1) * MOVE_STRIDE]
        if mv[_MOVE_ID] == 0:
            continue
        dmg = _estimate_move(foe, me, mv, weather, gravity, opp_side, my_side, party)[3]
        share = min(1.5, dmg / hp)
        total += share
        n += 1
        if share > best:
            second = best
            best = share
        elif share > second:
            second = share
        if dmg >= hp:
            kos += 1
    return best, second, kos, total / max(n, 1)


@njit
def _damage_out(feats, s):
    """(best, any KO, mean) of slot s's moves into the foe's active, the encoder's numbers"""
    best = ko = total = 0.0
    for k in range(N_MOVES):
        c = MOVES_OFFSET + (s * N_MOVES + k) * MOVE_LEN
        best = max(best, feats[c + _DAMAGE_COL])
        ko = max(ko, feats[c + _KO_COL])
        total += feats[c + _DAMAGE_COL]
    return best, ko, total / N_MOVES


@njit
def policy_feats(battle_array, feats, slot_map, out):
    """The policy head's inputs (POLICY_NAMES) per slot of mine: what the foe's active does to it and how much
    it does back, as shares of the target's HP, then its speed against the foe's and its HP. Zeros for a slot
    that isn't live, and for all of them when the foe's active has fainted. feats and slot_map are encode's.
    Speed is the raw stat, no stages or Tailwind"""
    out[:] = 0.0
    opp_base = (battle_array[_FIELD_OPP_POK] + 6) * POK_LEN
    foe = battle_array[opp_base:opp_base + POK_LEN]
    if foe[_POK_CURRENT_HP] <= 0:
        return
    weather = effective_weather(battle_array)
    gravity = battle_array[_FIELD_GRAVITY_TURNS] > 0
    party = battle_array[6 * POK_LEN:12 * POK_LEN]
    for s in range(SLOTS // 2):
        p = slot_map[s]
        if p < 0:
            continue
        me = battle_array[p * POK_LEN:(p + 1) * POK_LEN]
        if me[_POK_CURRENT_HP] <= 0:
            continue
        best, second, kos, mean = _damage_in(
            foe, me, weather, gravity, battle_array[_FIELD_OPP_SIDE_COND], battle_array[_FIELD_MY_SIDE_COND],
            party,
        )
        out[s, 0] = best
        out[s, 1] = second
        out[s, 2] = kos > 0
        out[s, 3] = kos / N_MOVES
        out[s, 4] = mean
        out[s, 5], out[s, 6], out[s, 7] = _damage_out(feats, s)
        out[s, 8] = min(2.0, me[_POK_SPEED] / max(1, foe[_POK_SPEED])) / 2.0
        out[s, 9] = me[_POK_SPEED] > foe[_POK_SPEED]
        out[s, 10] = me[_POK_CURRENT_HP] / me[_POK_MAX_HP]


def new_buffers():
    """(feats, ids, slot_map) sized for encode"""
    return (
        np.zeros(FEATS_LEN, dtype=np.float32), np.zeros(IDS_LEN, dtype=np.int32),
        np.zeros(SLOTS, dtype=np.int32),
    )


@njit
def to_nn_input(battle_array):
    """encode with its own buffers, for benchmarks and tests: returns feats only"""
    feats = np.zeros(FEATS_LEN, dtype=np.float32)
    ids = np.zeros(IDS_LEN, dtype=np.int32)
    slot_map = np.zeros(SLOTS, dtype=np.int32)
    encode(battle_array, feats, ids, slot_map)
    return feats
