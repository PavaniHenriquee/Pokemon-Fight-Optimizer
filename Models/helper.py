"""Helper for transformation of Names to number, so i can use Numpy efficiently"""
from dataclasses import dataclass
import numpy as np
from Utils.jit import njit
from Models.idx_const import Pok, POK_LEN
from Models.constants import _POK_ID


@dataclass(slots=True)
class Types:
    """Types to numbers"""
    NORMAL = 1
    FIGHTING = 2
    FLYING = 3
    POISON = 4
    GROUND = 5
    ROCK = 6
    BUG = 7
    GHOST = 8
    STEEL = 9
    FIRE = 10
    WATER = 11
    GRASS = 12
    ELECTRIC = 13
    PSYCHIC = 14
    ICE = 15
    DRAGON = 16
    DARK = 17
    FAIRY = 18
    TYPELESS = 19

STEEL_POISON = (Types.STEEL, Types.POISON)


@dataclass(slots=True)
class Status:
    """Status to numbers"""
    SLEEP = 1
    FREEZE = 2
    PARALYSIS = 3
    BURN = 4
    POISON = 5
    TOXIC = 6
StatustoName = {v: k for k, v in Status.__dict__.items() if not k.startswith("__")}


@dataclass(slots=True)
class VolStatus:
    """Volatile status to numbers, using bitmap"""
    FLINCH            = 1
    CONFUSION         = 2
    HEAL_BLOCK        = 4
    LEECH_SEED        = 8
    CURSE             = 16
    ATTRACT           = 32
    BIDE              = 64
    DEFENSE_CURL      = 128
    FOCUS_ENERGY      = 256
    PROTECT           = 512
    ENDURE            = 1024
    FORESIGHT         = 2048
    TAUNT             = 4096
    ENCORE            = 8192
    PARTIALLY_TRAPPED = 16384
    AQUA_RING         = 32768
    INGRAIN           = 65536
    YAWN              = 131072
    DESTINY_BOND      = 262144
    CHARGE            = 524288
    NIGHTMARE         = 1048576
    MUD_SPORT         = 2097152
    WATER_SPORT       = 4194304
    RAGE              = 8388608
    UPROAR            = 16777216
    HELPING_HAND      = 33554432
    FOLLOW_ME         = 67108864
    SEMI_INVULNERABLE = 134217728
    HURT_THIS_TURN    = 268435456
    DISABLE           = 536870912
    PERISH_SONG       = 1073741824


@dataclass(slots=True)
class VolStatus2:
    """Second volatile bitmap, VolStatus is full"""
    MINIMIZE          = 1
    FLASH_FIRE        = 2
    CAN_UNBURDEN      = 4
    SUBSTITUTE        = 8
    MICLE             = 16
    EMBARGO           = 32
    DAMAGED_BY_MOVE   = 64
    POWER_TRICK       = 128
    ROOST             = 256
    MAGNET_RISE       = 512
    GRUDGE            = 1024
    U_TURN            = 2048
    TORMENT           = 4096
    IMPRISON          = 8192
    MEAN_LOOK         = 16384
    LOCK_ON           = 32768
    MIRACLE_EYE       = 65536
    MAGIC_COAT        = 131072
    SNATCH            = 262144
    GASTRO_ACID       = 524288
    CAMOUFLAGE        = 1048576
    TRANSFORM         = 2097152
    ME_FIRST          = 4194304
    IMPRISONED        = 8388608
    POWER_TRICK_UNDONE = 16777216  # a level-up reloaded its own Attack and Defense under Power Trick


@dataclass(slots=True)
class SideCondition:
    """Side condition to numbers"""
    STEALTH_ROCK = 1
    SPIKES = 2
    TOXIC_SPIKES = 4
    STICKY_WEBS = 8
    REFLECT = 16
    LIGHT_SCREEN = 32
    AURORA_VEIL = 64
    MIST = 128
    SAFEGUARD = 256
    LUCKY_CHANT = 512
    TAILWIND = 1024
    WISH = 2048
    FUTURE_SIGHT = 4096
    HEALING_WISH = 8192


@dataclass(slots=True)
class Gender:
    """Gender to numbers"""
    GENDERLESS = 0
    MALE = 1
    FEMALE = 2


def type_to_number(types: list):
    """Receive the types list and transform them in numbers"""
    type1 = getattr(Types, types[0].upper())
    try:
        type2 = getattr(Types, types[1].upper())
    except (KeyError, IndexError):
        type2 = 0

    return type1, type2


def gender_to_number(gender):
    """Transform it to number"""
    if gender is None:
        g = 'Genderless'
    else:
        g = gender

    return getattr(Gender, g.upper())


@dataclass(slots=True)
class Target:
    """Target to numbers"""
    NORMAL = 0
    ADJACENT_ALLY = 1
    ADJACENT_ALLY_OR_SELF = 2
    ADJACENT_FOE = 3
    ALL = 4
    ALL_ADJACENT = 5
    ALL_ADJACENT_FOES = 6
    ALLIES = 7
    ALLY_SIDE = 8
    ALLY_TEAM = 9
    ANY = 10
    FOE_SIDE = 11
    RANDOM_NORMAL = 12
    SCRIPTED = 13
    SELF = 14


@dataclass(slots=True)
class AbilityActivation:
    """When will the ability be used"""
    ON_MODIFY_STAT  = 1
    ON_BASE_POWER   = 2
    ON_CONTACT      = 4
    ON_DAMAGE       = 8
    ON_SWITCH_IN    = 16
    ON_CRITICAL     = 32
    ON_TRY_MOVE     = 64
    ON_MODIFY_SPEED = 128
    ON_RESIDUAL     = 256


@dataclass(slots=True)
class MoveCategory:
    """
    Physical, Special, Status
    """
    PHYSICAL = 1
    SPECIAL = 2
    STATUS = 3


PHYSICAL_SPECIAL = (MoveCategory.PHYSICAL, MoveCategory.SPECIAL)

@dataclass(slots=True)
class ItemType:
    """Types of items"""
    BERRY      = 1
    CONSUMABLE = 2
    CHOICE     = 3
    HELD       = 4
    MEGA       = 5



@dataclass(slots=True)
class ItemActivation:
    """When will the item be used"""
    SWITCH_IN         = 1
    ON_PREPARE_HIT    = 2
    ON_DAMAGE         = 4
    ON_WEATHER_CHANGE = 8
    ON_END            = 16
    ON_RECEIVE_DAMAGE = 32
    ON_SELECTION      = 64


@dataclass(slots=True)
class HoldEffect:
    """Held item effects, named after pokeplatinum's holdEffect. The per-type ones are merged and
    keep their type in Item.EFFECT_TYPE. NONE: an item with no battle effect (or no item)"""
    NONE                = 0
    TYPE_BOOST          = 1
    POWER_UP_PHYS       = 2
    POWER_UP_SE         = 3
    WEAKEN_SE           = 4
    WEAKEN_NORMAL       = 5
    HP_RESTORE          = 6
    HP_PCT_RESTORE      = 7
    PSN_RESTORE         = 8
    SLP_RESTORE         = 9
    STATUS_RESTORE      = 10
    HEAL_INFATUATION    = 11
    ACC_REDUCE          = 12
    CRITRATE_UP         = 13
    SOMETIMES_PRIORITY  = 14
    MAYBE_ENDURE        = 15
    HP_RESTORE_GRADUAL  = 16
    HP_RESTORE_PSN_TYPE = 17
    BRN_USER            = 18
    EXTEND_SCREENS      = 19
    EXTEND_SANDSTORM    = 20
    CHARGE_SKIP         = 21
    SWITCH              = 22
    BOOST_REPEATED      = 23
    CUBONE_ATK_UP       = 24
    PIKA_SPATK_UP       = 25
    EXTEND_RAIN         = 26
    LEECH_BOOST         = 27
    EXTEND_TRAPPING     = 28
    POWER_UP_SPEC       = 29
    CLAMPERL_SPATK      = 30
    CLAMPERL_SPDEF      = 31
    LATI_SPECIAL        = 32
    DIALGA_BOOST        = 33
    PALKIA_BOOST        = 34
    GIRATINA_BOOST      = 35
    CHANSEY_CRITRATE_UP = 36
    FARFETCHD_CRITRATE_UP = 37
    DITTO_DEF_UP        = 38
    DITTO_SPEED_UP      = 39
    EVS_UP_SPEED_DOWN   = 40
    LVLUP_EV_UP         = 41
    SPEED_DOWN_GROUNDED = 42
    PRIORITY_DOWN       = 43
    ACCURACY_UP         = 44
    ACCURACY_UP_SLOWER  = 45
    SOMETIMES_FLINCH    = 46
    HP_DRAIN_ON_ATK     = 47
    HP_RESTORE_ON_DMG   = 48
    ENDURE              = 49
    PSN_USER            = 50
    STATDOWN_RESTORE    = 51
    DMG_USER_CONTACT_XFR = 52
    RECIPROCATE_INFAT   = 53
    PRZ_RESTORE         = 54
    BRN_RESTORE         = 55
    FRZ_RESTORE         = 56
    CONFUSE_RESTORE     = 57
    PP_RESTORE          = 58
    HP_RESTORE_SPICY    = 59
    HP_RESTORE_DRY      = 60
    HP_RESTORE_SWEET    = 61
    HP_RESTORE_BITTER   = 62
    HP_RESTORE_SOUR     = 63
    PINCH_ATK_UP        = 64
    PINCH_DEF_UP        = 65
    PINCH_SPEED_UP      = 66
    PINCH_SPATK_UP      = 67
    PINCH_SPDEF_UP      = 68
    PINCH_CRITRATE_UP   = 69
    PINCH_RANDOM_UP     = 70
    PINCH_ACC_UP        = 71
    PINCH_PRIORITY      = 72
    HP_RESTORE_SE       = 73
    RECOIL_PHYSICAL     = 74
    RECOIL_SPECIAL      = 75
    CHOICE_ATK          = 76
    CHOICE_SPATK        = 77
    CHOICE_SPEED        = 78
    EXTEND_SUN          = 79
    EXTEND_HAIL         = 80


_HP_RAW = tuple(i * POK_LEN + Pok.CURRENT_HP for i in range(6))


@njit
def count_party(pty) -> int:
    """How many pok are alive"""
    n = 0
    for off in _HP_RAW:
        if pty[off] > 0:
            n += 1
    return n


@njit
def count_Id(pty):
    """Pokemon in party, no matter if alive or dead"""
    pok_features = POK_LEN
    return np.count_nonzero(pty[_POK_ID :: pok_features])


@dataclass(slots=True)
class Terrain:
    """Battle terrain, it picks Nature Power's move (pokeplatinum TERRAIN_*, SPECIAL covers the rest)"""
    PLAIN       = 0
    SAND        = 1
    GRASS       = 2
    PUDDLE      = 3
    MOUNTAIN    = 4
    CAVE        = 5
    SNOW        = 6
    WATER       = 7
    ICE         = 8
    BUILDING    = 9
    GREAT_MARSH = 10
    BRIDGE      = 11
    SPECIAL     = 12


@dataclass(slots=True)
class Weather:
    """Types of Weather"""
    SUN       = 1
    RAIN      = 2
    HAIL      = 3
    SANDSTORM = 4


@dataclass(slots=True)
class Enemy_AI_Knows:
    """
    Bit allocation for if the ai knows the moves and the ability
    of facing Pokemon
    """
    ABILITY = 1
    MOVE1 = 2
    MOVE2 = 4
    MOVE3 = 8
    MOVE4 = 16


@dataclass(slots=True)
class ActionType:
    """
    Actions
    """
    MOVE = 1
    SWITCH = 2


@dataclass(slots=True)
class BattlePhase:
    """
    Where i'm at in the battle
    """
    TURN_START = 0
    DEATH_END_OF_TURN = 1
    BATON_PASS = 2  # My Baton Pass went through, I pick who it passes to mid-turn


TARGET_SELF_SIDE = (
    Target.ADJACENT_ALLY,
    Target.ADJACENT_ALLY_OR_SELF,
    Target.ALLIES,
    Target.ALLY_SIDE,
    Target.SELF
)
TARGET_OPP_SIDE = (
    Target.NORMAL,
    Target.ADJACENT_FOE,
    Target.ALL_ADJACENT_FOES,
    Target.ANY,
    Target.FOE_SIDE,
    Target.RANDOM_NORMAL,
    Target.SCRIPTED
)

@dataclass(slots=True)
class Potions():
    """
    Usable Items by the trainer AI
    """
    POTION       = 1  #20
    SUPER_POTION = 2  #50
    HYPER_POTION = 3  #200
    FULL_RESTORE = 4
    FULL_HEAL    = 5
    X_SPECIAL    = 6
    X_DEFEND     = 7
    X_SPEED      = 8


@dataclass(slots=True)
class MoveOutcome:
    """Possible moves outcomes"""
    HIT               = 1
    MISS              = 2
    INVULNERABLE      = 3
    SEMI_INVULNERABLE = 4
    PROTECTED         = 5


@dataclass(slots=True)
class DamageSources:
    """If a move does damage based on something else"""
    BIDE       = -1
    COUNTER    = -2
    MAGIC_COAT = -3
    LEVEL      = -4
    PSYWAVE    = -5
    HALVE_HP    = -6
    ENDEAVOR    = -7
    METAL_BURST = -8
