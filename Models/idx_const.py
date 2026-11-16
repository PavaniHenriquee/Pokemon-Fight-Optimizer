"""Fast integer constants for array indexing - no enum overhead"""
from dataclasses import dataclass

def _int_constants(cls):
    return [value for name, value in cls.__dict__.items() if name.isupper() and isinstance(value, int)]


def _length(cls, start_offset=0):
    values = _int_constants(cls)
    return max(values) - start_offset + 1


@dataclass(slots=True)
class Pok:
    """Pokemon array indices"""
    ID                        = 0
    LEVEL                     = ID + 1
    TYPE1                     = LEVEL + 1
    TYPE2                     = TYPE1 + 1
    CURRENT_HP                = TYPE2 + 1
    MAX_HP                    = CURRENT_HP + 1
    ATTACK                    = MAX_HP + 1
    DEFENSE                   = ATTACK + 1
    SPECIAL_ATTACK            = DEFENSE + 1
    SPECIAL_DEFENSE           = SPECIAL_ATTACK + 1
    SPEED                     = SPECIAL_DEFENSE + 1
    ATTACK_STAT_STAGE         = SPEED + 1
    DEFENSE_STAT_STAGE        = ATTACK_STAT_STAGE + 1
    SPECIAL_ATTACK_STAT_STAGE = DEFENSE_STAT_STAGE + 1
    SPECIAL_DEFENSE_STAT_STAGE= SPECIAL_ATTACK_STAT_STAGE + 1
    SPEED_STAT_STAGE          = SPECIAL_DEFENSE_STAT_STAGE + 1
    ACCURACY_STAT_STAGE       = SPEED_STAT_STAGE + 1
    EVASION_STAT_STAGE        = ACCURACY_STAT_STAGE + 1
    STATUS                    = EVASION_STAT_STAGE + 1
    VOL_STATUS                = STATUS + 1
    SLEEP_COUNTER             = VOL_STATUS + 1
    BADLY_POISON              = SLEEP_COUNTER + 1
    CONFUSION_COUNTER         = BADLY_POISON + 1
    DMG_TAKEN                 = CONFUSION_COUNTER + 1
    CHARGE_RECHARGE           = DMG_TAKEN + 1
    LOCKED_MOVE               = CHARGE_RECHARGE + 1
    TURNS                     = LOCKED_MOVE + 1
    TURNS_ACTIVE              = TURNS + 1
    GENDER                    = TURNS_ACTIVE + 1
    WEIGHT                    = GENDER + 1
    PROTECT_COUNT             = WEIGHT + 1
    TRAP_TURNS                = PROTECT_COUNT + 1
    TAUNT_TURNS               = TRAP_TURNS + 1
    ENCORE_TURNS              = TAUNT_TURNS + 1
    DISABLE_TURNS             = ENCORE_TURNS + 1
    YAWN_TURNS                = DISABLE_TURNS + 1
    PERISH_TURNS              = YAWN_TURNS + 1
    UPROAR_TURNS              = PERISH_TURNS + 1
    CONSEC_COUNT              = UPROAR_TURNS + 1
    LAST_MOVE_ID              = CONSEC_COUNT + 1
    CONSUMED_ITEM             = LAST_MOVE_ID + 1
    BASE_AB_ID                = CONSUMED_ITEM + 1
    ITEM_KNOCKED_OFF          = BASE_AB_ID + 1
    AB_KNOWN                  = ITEM_KNOCKED_OFF + 1
    CALLED_MOVE               = AB_KNOWN + 1
    MIRROR_MOVE               = CALLED_MOVE + 1
    SEMI_INV_MOVE             = MIRROR_MOVE + 1
    METRONOME_COUNT           = SEMI_INV_MOVE + 1
    VOL_STATUS2               = METRONOME_COUNT + 1
    HIDDEN_POWER_TYPE         = VOL_STATUS2 + 1
    HIDDEN_POWER_POWER        = HIDDEN_POWER_TYPE + 1
    SUB_HP                    = HIDDEN_POWER_POWER + 1
    NATURE_MINUS              = SUB_HP + 1
    CHOICE_LOCK               = NATURE_MINUS + 1
    EMBARGO_TURNS             = CHOICE_LOCK + 1
    HEAL_BLOCK_TURNS          = EMBARGO_TURNS + 1
    MAGNET_RISE_TURNS         = HEAL_BLOCK_TURNS + 1
    RAMPAGE_TURNS             = MAGNET_RISE_TURNS + 1
    LAST_RESORT               = RAMPAGE_TURNS + 1
    FRIENDSHIP                = LAST_RESORT + 1
    STOCKPILE                 = FRIENDSHIP + 1
    LOCK_ON_TURNS             = STOCKPILE + 1
    BASE_TYPE1                = LOCK_ON_TURNS + 1
    BASE_TYPE2                = BASE_TYPE1 + 1
    SUPPRESSED_AB_ID          = BASE_TYPE2 + 1
    ORIG_MOVE1                = SUPPRESSED_AB_ID + 1
    ORIG_MOVE2                = ORIG_MOVE1 + 1
    ORIG_MOVE3                = ORIG_MOVE2 + 1
    ORIG_MOVE4                = ORIG_MOVE3 + 1
    ORIG_ID                   = ORIG_MOVE4 + 1
    ORIG_ATTACK               = ORIG_ID + 1
    ORIG_DEFENSE              = ORIG_ATTACK + 1
    ORIG_SPECIAL_ATTACK       = ORIG_DEFENSE + 1
    ORIG_SPECIAL_DEFENSE      = ORIG_SPECIAL_ATTACK + 1
    ORIG_SPEED                = ORIG_SPECIAL_DEFENSE + 1
    ORIG_WEIGHT               = ORIG_SPEED + 1
    ORIG_HIDDEN_POWER_TYPE    = ORIG_WEIGHT + 1
    ORIG_HIDDEN_POWER_POWER   = ORIG_HIDDEN_POWER_TYPE + 1
    EXP                       = ORIG_HIDDEN_POWER_POWER + 1  # total exp, -1 untracked (never levels)
    GROWTH                    = EXP + 1
    BASE_EXP                  = GROWTH + 1  # exp yield, 0 once its faint paid out
    NATURE_PLUS               = BASE_EXP + 1
    BASE_IV_HP                = NATURE_PLUS + 1  # 2 * base stat + IV, for the level-up stats
    BASE_IV_ATTACK            = BASE_IV_HP + 1
    BASE_IV_DEFENSE           = BASE_IV_ATTACK + 1
    BASE_IV_SPECIAL_ATTACK    = BASE_IV_DEFENSE + 1
    BASE_IV_SPECIAL_DEFENSE   = BASE_IV_SPECIAL_ATTACK + 1
    BASE_IV_SPEED             = BASE_IV_SPECIAL_DEFENSE + 1
    WORTH                     = BASE_IV_SPEED + 1  # my side: price of its death, 100 = average (WORTH_PLAN.md). Foe 0
    AB_ID                     = WORTH + 1
    AB_WHEN                   = AB_ID + 1
    AB_BREAKABLE              = AB_WHEN + 1
    """AB_CANT_SUPRESS           = AB_BREAKABLE + 1
    AB_FAIL_ROLEPLAY          = AB_CANT_SUPRESS + 1
    AB_FAIL_SKILL_SWAP        = AB_FAIL_ROLEPLAY + 1
    AB_NO_ENTRAIN             = AB_FAIL_SKILL_SWAP + 1
    AB_NO_RECEIVER            = AB_NO_ENTRAIN + 1
    AB_NO_TRACER              = AB_NO_RECEIVER + 1
    AB_NO_TRANSFORM           = AB_NO_TRACER + 1
    AB_SUPRESS_WEATHER        = AB_NO_TRANSFORM + 1"""

@dataclass(slots=True)
class Move:
    """Move array indices - pure integers"""
    ID               = 0
    CATEGORY         = ID + 1
    TYPE             = CATEGORY + 1
    TARGET           = TYPE + 1
    POWER            = TARGET + 1
    ACCURACY         = POWER + 1
    CRIT_RATIO       = ACCURACY + 1
    WILL_CRIT        = CRIT_RATIO + 1
    OH_KO            = WILL_CRIT + 1
    PRIORITY         = OH_KO + 1
    OVERRIDE_OFF_STAT= PRIORITY + 1
    OVERRIDE_DEF_STAT= OVERRIDE_OFF_STAT + 1
    IGNORE_DEF       = OVERRIDE_DEF_STAT + 1
    IGNORE_IMMUNITY  = IGNORE_DEF + 1
    PP               = IGNORE_IMMUNITY + 1
    PP_UP            = PP + 1
    MULTI_HIT_MIN    = PP_UP + 1
    MULTI_HIT_MAX    = MULTI_HIT_MIN + 1
    SELF_SWITCH      = MULTI_HIT_MAX + 1
    FORCE_SWITCH     = SELF_SWITCH + 1
    DAMAGE           = FORCE_SWITCH + 1
    STATUS           = DAMAGE + 1
    VOL_STATUS       = STATUS + 1
    HAS_CRASH_DAMAGE = VOL_STATUS + 1
    SELFDESTRUCT     = HAS_CRASH_DAMAGE + 1
    SLEEP_USABLE     = SELFDESTRUCT + 1
    SMART_TARGET     = SLEEP_USABLE + 1
    BOOST_ATK        = SMART_TARGET + 1
    BOOST_DEF        = BOOST_ATK + 1
    BOOST_SPATK      = BOOST_DEF + 1
    BOOST_SPDEF      = BOOST_SPATK + 1
    BOOST_SPEED      = BOOST_SPDEF + 1
    BOOST_ACC        = BOOST_SPEED + 1
    BOOST_EV         = BOOST_ACC + 1
    SIDE_CONDITION   = BOOST_EV + 1
    RECOIL           = SIDE_CONDITION + 1
    CHARGE_RECHARGE  = RECOIL + 1
    DRAIN            = CHARGE_RECHARGE + 1


BASE_MOVE_LEN = _length(Move)


@dataclass(slots=True)
class Flags:
    """Move Flags indices - pure integers"""
    BYPASS_SUB       = BASE_MOVE_LEN
    BITE             = BYPASS_SUB + 1
    BULLET           = BITE + 1
    CHARGE           = BULLET + 1
    CONTACT          = CHARGE + 1
    DANCE            = CONTACT + 1
    DEFROST          = DANCE + 1
    FAIL_ENCORE      = DEFROST + 1
    FUTURE_MOVE      = FAIL_ENCORE + 1
    GRAVITY          = FUTURE_MOVE + 1
    HEAL             = GRAVITY + 1
    MIRROR           = HEAL + 1
    NO_SLEEP_TALK    = MIRROR + 1
    POWDER           = NO_SLEEP_TALK + 1
    PROTECT          = POWDER + 1
    PULSE            = PROTECT + 1
    PUNCH            = PULSE + 1
    RECHARGE         = PUNCH + 1
    REFLECTABLE      = RECHARGE + 1
    SLICING          = REFLECTABLE + 1
    SOUND            = SLICING + 1
    SNATCH           = SOUND + 1
    #DISTANCE         = DEFROST + 1
    #FAIL_COPYCAT     = DISTANCE + 1
    #FAIL_INSTRUCT    = FAIL_ENCORE + 1
    #FAIL_ME_FIRST    = FAIL_INSTRUCT + 1
    #FAIL_MIMIC       = FAIL_ME_FIRST + 1
    #METRONOME        = HEAL + 1
    #MUST_PRESSURE    = MIRROR + 1
    #NO_ASSIST        = MUST_PRESSURE + 1
    #NO_PARENTAL_BOND = NO_ASSIST + 1
    #NO_SKETCH        = NO_PARENTAL_BOND + 1
    #PLEDGE_COMBO     = NO_SLEEP_TALK + 1
    #SNATCHING        = SLICING + 1
    #CANT_USE_TWICE   = BULLET + 1
    #WIND             = SOUND + 1


FLAGS_LEN = _length(Flags, BASE_MOVE_LEN)
OFFSET_SEC = BASE_MOVE_LEN + FLAGS_LEN


@dataclass(slots=True)
class Sec:
    """Secondary array indices - pure integers"""
    CHANCE      = OFFSET_SEC
    TARGET      = CHANCE + 1
    BOOST_ATK   = TARGET + 1
    BOOST_DEF   = BOOST_ATK + 1
    BOOST_SPATK = BOOST_DEF + 1
    BOOST_SPDEF = BOOST_SPATK + 1
    BOOST_SPEED = BOOST_SPDEF + 1
    BOOST_ACC   = BOOST_SPEED + 1
    BOOST_EV    = BOOST_ACC + 1
    VOL_STATUS  = BOOST_EV + 1
    STATUS      = VOL_STATUS + 1
    CHANCE2     = STATUS + 1
    VOL_STATUS2 = CHANCE2 + 1


SEC_LEN = _length(Sec, OFFSET_SEC)
BASE_LEN      = Pok.AB_ID
AB_LEN        = Pok.AB_BREAKABLE - Pok.AB_ID + 1
MOVE_STRIDE   = BASE_MOVE_LEN + FLAGS_LEN + SEC_LEN
OFFSET_MOVE   = BASE_LEN + AB_LEN
OFFSET_ITEM   = OFFSET_MOVE + (4 * MOVE_STRIDE)

Pok.MOVE1_ID = OFFSET_MOVE
Pok.MOVE2_ID = Pok.MOVE1_ID + MOVE_STRIDE
Pok.MOVE3_ID = Pok.MOVE2_ID + MOVE_STRIDE
Pok.MOVE4_ID = Pok.MOVE3_ID + MOVE_STRIDE
Pok.ITEM_ID  = Pok.MOVE4_ID + MOVE_STRIDE


@dataclass(slots=True)
class Item:
    """Index for Items"""
    ID                 = Pok.ITEM_ID
    WHEN               = ID + 1
    ITEM_TYPE          = WHEN + 1
    FLING_POWER        = ITEM_TYPE + 1
    FLING_STATUS       = FLING_POWER + 1
    FLING_VOLATILE     = FLING_STATUS + 1
    NATURAL_GIFT_POWER = FLING_VOLATILE + 1
    NATURAL_GIFT_TYPE  = NATURAL_GIFT_POWER + 1
    ITEM_USER          = NATURAL_GIFT_TYPE + 1
    HOLD_EFFECT        = ITEM_USER + 1
    EFFECT_PARAM       = HOLD_EFFECT + 1
    EFFECT_TYPE        = EFFECT_PARAM + 1


ITEM_LEN      = Item.EFFECT_TYPE + 1 - Item.ID
POK_LEN       = Pok.ITEM_ID + ITEM_LEN
# Pok.WORTH of an average Pokemon of mine: a death at this worth costs today's 0.10 (WORTH_PLAN.md)
DEFAULT_WORTH = 100
# The highest worth: computed ones are capped here, and the API refuses more (WORTH_PLAN.md decision 7)
WORTH_CAP = 400


@dataclass(slots=True)
class Field:
    """Battlefield indices - pure integers"""
    MY_POK             = POK_LEN * 12
    OPP_POK            = MY_POK + 1
    MY_ENTER_FIELD     = OPP_POK + 1
    OPP_ENTER_FIELD    = MY_ENTER_FIELD + 1
    TURN               = OPP_ENTER_FIELD + 1
    WEATHER            = TURN + 1
    WEATHER_DURATION   = WEATHER + 1
    TRICKROOM          = WEATHER_DURATION + 1
    GRAVITY_TURNS      = TRICKROOM + 1
    MY_SIDE_COND       = GRAVITY_TURNS + 1
    MY_REFLECT_TURNS   = MY_SIDE_COND + 1
    MY_LIGHT_SCREEN_TURNS = MY_REFLECT_TURNS + 1
    MY_MIST_TURNS      = MY_LIGHT_SCREEN_TURNS + 1
    MY_SAFEGUARD_TURNS = MY_MIST_TURNS + 1
    MY_LUCKY_CHANT_TURNS = MY_SAFEGUARD_TURNS + 1
    MY_TAILWIND_TURNS  = MY_LUCKY_CHANT_TURNS + 1
    MY_TOXIC_SPIKES    = MY_TAILWIND_TURNS + 1
    MY_SPIKES          = MY_TOXIC_SPIKES + 1
    MY_WISH_TURNS      = MY_SPIKES + 1
    MY_FUTURE_TURNS    = MY_WISH_TURNS + 1
    MY_FUTURE_DAMAGE   = MY_FUTURE_TURNS + 1
    MY_FUTURE_MOVE     = MY_FUTURE_DAMAGE + 1
    OPP_SIDE_COND      = MY_FUTURE_MOVE + 1
    OPP_REFLECT_TURNS  = OPP_SIDE_COND + 1
    OPP_LIGHT_SCREEN_TURNS = OPP_REFLECT_TURNS + 1
    OPP_MIST_TURNS     = OPP_LIGHT_SCREEN_TURNS + 1
    OPP_SAFEGUARD_TURNS= OPP_MIST_TURNS + 1
    OPP_LUCKY_CHANT_TURNS = OPP_SAFEGUARD_TURNS + 1
    OPP_TAILWIND_TURNS = OPP_LUCKY_CHANT_TURNS + 1
    OPP_TOXIC_SPIKES   = OPP_TAILWIND_TURNS + 1
    OPP_SPIKES         = OPP_TOXIC_SPIKES + 1
    OPP_WISH_TURNS     = OPP_SPIKES + 1
    OPP_FUTURE_TURNS   = OPP_WISH_TURNS + 1
    OPP_FUTURE_DAMAGE  = OPP_FUTURE_TURNS + 1
    OPP_FUTURE_MOVE    = OPP_FUTURE_DAMAGE + 1
    LAST_MOVE          = OPP_FUTURE_MOVE + 1
    TERRAIN            = LAST_MOVE + 1
    PHASE              = TERRAIN + 1
    AI_ITEM1           = PHASE + 1
    AI_ITEM2           = AI_ITEM1 + 1
    AI_ITEM3           = AI_ITEM2 + 1
    AI_ITEM4           = AI_ITEM3 + 1
    MY_LAST_MOVE       = AI_ITEM4 + 1
    AI_TOOK_DMG_LAST_TURN = MY_LAST_MOVE + 1
    AI_KNOWS           = AI_TOOK_DMG_LAST_TURN + 1
    PENDING_OPP_MOVE   = AI_KNOWS + 1  # Baton Pass phase: opp move slot + 1 still to run (+16 flinched), 0 none
    OPP_MOVE_RAN       = PENDING_OPP_MOVE + 1  # This turn: opp move slot + 1 + 16 * PP paid, 0 it didn't move
    EXP_MASK           = OPP_MOVE_RAN + 1  # my slots that faced the foe's active ([pp] sideGetExpMask)

# Last one minus first one +1 because idx 0
FIELD_LEN = Field.EXP_MASK - Field.MY_POK + 1
# Per-side slots relative to that side's SIDE_COND, both sides share the layout
SIDE_REFLECT_TURNS      = Field.MY_REFLECT_TURNS - Field.MY_SIDE_COND
SIDE_LIGHT_SCREEN_TURNS = Field.MY_LIGHT_SCREEN_TURNS - Field.MY_SIDE_COND
SIDE_MIST_TURNS         = Field.MY_MIST_TURNS - Field.MY_SIDE_COND
SIDE_SAFEGUARD_TURNS    = Field.MY_SAFEGUARD_TURNS - Field.MY_SIDE_COND
SIDE_LUCKY_CHANT_TURNS  = Field.MY_LUCKY_CHANT_TURNS - Field.MY_SIDE_COND
SIDE_TAILWIND_TURNS     = Field.MY_TAILWIND_TURNS - Field.MY_SIDE_COND
SIDE_TOXIC_SPIKES       = Field.MY_TOXIC_SPIKES - Field.MY_SIDE_COND
SIDE_SPIKES             = Field.MY_SPIKES - Field.MY_SIDE_COND
SIDE_WISH_TURNS         = Field.MY_WISH_TURNS - Field.MY_SIDE_COND
SIDE_FUTURE_TURNS       = Field.MY_FUTURE_TURNS - Field.MY_SIDE_COND
SIDE_FUTURE_DAMAGE      = Field.MY_FUTURE_DAMAGE - Field.MY_SIDE_COND
SIDE_FUTURE_MOVE        = Field.MY_FUTURE_MOVE - Field.MY_SIDE_COND
