"""
What the encoder (NeuralNetwork/models.py) does with every slot and bit of the state.

Each name of Pok, Move, Flags, Sec, Item and Field, and each bit of VolStatus, VolStatus2 and
SideCondition, is either ENCODED or ignored with the reason. tests/test_nn_features.py fails on a
name that isn't listed here, so a new slot or bit has to be decided on when it's added.
"""
ENCODED = "encoded"


def ignored(reason):
    """A table entry for a name the encoder leaves out on purpose"""
    return f"ignored: {reason}"


_ID_EMBED = ignored("follows from the id, which goes to an embedding")
_TRANSFORM = ignored("Transform's restore copy, the current values are encoded")
_EXP = ignored("exp bookkeeping, only matters through a mid-battle level-up")
_UNREAD = ignored("the engine doesn't read it")

POK = {
    "ID": ENCODED, "LEVEL": ENCODED, "TYPE1": ENCODED, "TYPE2": ENCODED,
    "CURRENT_HP": ENCODED, "MAX_HP": ENCODED,
    "ATTACK": ENCODED, "DEFENSE": ENCODED, "SPECIAL_ATTACK": ENCODED, "SPECIAL_DEFENSE": ENCODED,
    "SPEED": ENCODED,
    "ATTACK_STAT_STAGE": ENCODED, "DEFENSE_STAT_STAGE": ENCODED, "SPECIAL_ATTACK_STAT_STAGE": ENCODED,
    "SPECIAL_DEFENSE_STAT_STAGE": ENCODED, "SPEED_STAT_STAGE": ENCODED, "ACCURACY_STAT_STAGE": ENCODED,
    "EVASION_STAT_STAGE": ENCODED,
    "STATUS": ENCODED, "VOL_STATUS": ENCODED, "SLEEP_COUNTER": ENCODED, "BADLY_POISON": ENCODED,
    "CONFUSION_COUNTER": ENCODED, "DMG_TAKEN": ENCODED, "CHARGE_RECHARGE": ENCODED,
    "LOCKED_MOVE": ENCODED, "TURNS": ENCODED, "TURNS_ACTIVE": ENCODED, "GENDER": ENCODED,
    "WEIGHT": ignored("reaches the matchup through Low Kick / Grass Knot's power"),
    "PROTECT_COUNT": ENCODED, "TRAP_TURNS": ENCODED, "TAUNT_TURNS": ENCODED,
    "ENCORE_TURNS": ENCODED, "DISABLE_TURNS": ENCODED, "YAWN_TURNS": ENCODED,
    "PERISH_TURNS": ENCODED, "UPROAR_TURNS": ENCODED, "CONSEC_COUNT": ENCODED,
    "LAST_MOVE_ID": ENCODED,  # per move, as last_used
    "CONSUMED_ITEM": ENCODED, "BASE_AB_ID": ignored("the current ability is encoded"),
    "ITEM_KNOCKED_OFF": ENCODED, "AB_KNOWN": ENCODED,
    "CALLED_MOVE": ignored("only set inside a turn"),
    "MIRROR_MOVE": ignored("only Mirror Move reads it"),
    "SEMI_INV_MOVE": ENCODED, "METRONOME_COUNT": ENCODED, "VOL_STATUS2": ENCODED,
    "HIDDEN_POWER_TYPE": ignored("in the move's own type, encoded as eff_type"),
    "HIDDEN_POWER_POWER": ignored("in the move's own power, encoded as eff_power"),
    "SUB_HP": ENCODED,
    "NATURE_MINUS": ignored("already in the stats"), "NATURE_PLUS": ignored("already in the stats"),
    "CHOICE_LOCK": ENCODED, "EMBARGO_TURNS": ENCODED, "HEAL_BLOCK_TURNS": ENCODED,
    "MAGNET_RISE_TURNS": ENCODED, "RAMPAGE_TURNS": ENCODED,
    "LAST_RESORT": ignored("only Last Resort reads it"),
    "FRIENDSHIP": ignored("reaches the matchup through Return / Frustration's power"),
    "STOCKPILE": ENCODED, "LOCK_ON_TURNS": ENCODED,
    "BASE_TYPE1": ignored("the current types are encoded"),
    "BASE_TYPE2": ignored("the current types are encoded"),
    "SUPPRESSED_AB_ID": ignored("Gastro Acid's bit is encoded"),
    "ORIG_MOVE1": _TRANSFORM, "ORIG_MOVE2": _TRANSFORM, "ORIG_MOVE3": _TRANSFORM,
    "ORIG_MOVE4": _TRANSFORM, "ORIG_ID": _TRANSFORM, "ORIG_ATTACK": _TRANSFORM,
    "ORIG_DEFENSE": _TRANSFORM, "ORIG_SPECIAL_ATTACK": _TRANSFORM,
    "ORIG_SPECIAL_DEFENSE": _TRANSFORM, "ORIG_SPEED": _TRANSFORM, "ORIG_WEIGHT": _TRANSFORM,
    "ORIG_HIDDEN_POWER_TYPE": _TRANSFORM, "ORIG_HIDDEN_POWER_POWER": _TRANSFORM,
    "EXP": _EXP, "GROWTH": _EXP, "BASE_EXP": _EXP,
    "BASE_IV_HP": _EXP, "BASE_IV_ATTACK": _EXP, "BASE_IV_DEFENSE": _EXP,
    "BASE_IV_SPECIAL_ATTACK": _EXP, "BASE_IV_SPECIAL_DEFENSE": _EXP, "BASE_IV_SPEED": _EXP,
    "WORTH": ignored("constant in a battle, only evaluate_terminal reads it until WORTH_PLAN.md Step 7"),
    "AB_ID": ENCODED, "AB_WHEN": _ID_EMBED, "AB_BREAKABLE": _ID_EMBED,
    "MOVE1_ID": ENCODED, "MOVE2_ID": ENCODED, "MOVE3_ID": ENCODED, "MOVE4_ID": ENCODED,
    "ITEM_ID": ENCODED,
}

MOVE = {
    "ID": ENCODED, "CATEGORY": ENCODED, "TYPE": ENCODED, "TARGET": ENCODED, "POWER": ENCODED,
    "ACCURACY": ENCODED, "CRIT_RATIO": ENCODED, "WILL_CRIT": ENCODED, "OH_KO": ENCODED,
    "PRIORITY": ENCODED,
    "OVERRIDE_OFF_STAT": _UNREAD, "OVERRIDE_DEF_STAT": _UNREAD, "IGNORE_DEF": _UNREAD,
    "IGNORE_IMMUNITY": ENCODED, "PP": ENCODED, "PP_UP": ENCODED,
    "MULTI_HIT_MIN": ENCODED, "MULTI_HIT_MAX": ENCODED, "SELF_SWITCH": ENCODED,
    "FORCE_SWITCH": ENCODED, "DAMAGE": ENCODED, "STATUS": ENCODED, "VOL_STATUS": ENCODED,
    "HAS_CRASH_DAMAGE": ENCODED, "SELFDESTRUCT": ENCODED, "SLEEP_USABLE": ENCODED,
    "SMART_TARGET": ignored("doubles only"),
    "BOOST_ATK": ENCODED, "BOOST_DEF": ENCODED, "BOOST_SPATK": ENCODED, "BOOST_SPDEF": ENCODED,
    "BOOST_SPEED": ENCODED, "BOOST_ACC": ENCODED, "BOOST_EV": ENCODED,
    "SIDE_CONDITION": ENCODED, "RECOIL": ENCODED, "CHARGE_RECHARGE": ENCODED, "DRAIN": ENCODED,
}

FLAGS = {
    "BYPASS_SUB": ENCODED, "BITE": _UNREAD, "BULLET": _UNREAD, "CHARGE": _UNREAD,
    "CONTACT": ENCODED, "DANCE": _UNREAD, "DEFROST": ENCODED, "FAIL_ENCORE": _UNREAD,
    "FUTURE_MOVE": ENCODED, "GRAVITY": ENCODED, "HEAL": _UNREAD,
    "MIRROR": ignored("only whether Mirror Move can copy it"),
    "NO_SLEEP_TALK": ignored("only what Sleep Talk can call"),
    "POWDER": _UNREAD, "PROTECT": ENCODED, "PULSE": _UNREAD, "PUNCH": ENCODED,
    "RECHARGE": _UNREAD, "REFLECTABLE": ENCODED, "SLICING": _UNREAD, "SOUND": ENCODED,
    "SNATCH": ENCODED,
}

SEC = {
    "CHANCE": ENCODED, "TARGET": ENCODED, "BOOST_ATK": ENCODED, "BOOST_DEF": ENCODED,
    "BOOST_SPATK": ENCODED, "BOOST_SPDEF": ENCODED, "BOOST_SPEED": ENCODED, "BOOST_ACC": ENCODED,
    "BOOST_EV": ENCODED, "VOL_STATUS": ENCODED, "STATUS": ENCODED, "CHANCE2": ENCODED,
    "VOL_STATUS2": ENCODED,
}

ITEM = {
    "ID": ENCODED, "WHEN": _ID_EMBED, "ITEM_TYPE": _ID_EMBED, "FLING_POWER": _ID_EMBED,
    "FLING_STATUS": _ID_EMBED, "FLING_VOLATILE": _ID_EMBED, "NATURAL_GIFT_POWER": _ID_EMBED,
    "NATURAL_GIFT_TYPE": _ID_EMBED, "ITEM_USER": _ID_EMBED,
    "HOLD_EFFECT": ignored("follows from the id; Embargo blanking it is the encoded EMBARGO bit"),
    "EFFECT_PARAM": _ID_EMBED, "EFFECT_TYPE": _ID_EMBED,
}

_SIDE = {
    "SIDE_COND": ENCODED, "REFLECT_TURNS": ENCODED, "LIGHT_SCREEN_TURNS": ENCODED,
    "MIST_TURNS": ENCODED, "SAFEGUARD_TURNS": ENCODED, "LUCKY_CHANT_TURNS": ENCODED,
    "TAILWIND_TURNS": ENCODED, "TOXIC_SPIKES": ENCODED, "SPIKES": ENCODED, "WISH_TURNS": ENCODED,
    "FUTURE_TURNS": ENCODED, "FUTURE_DAMAGE": ENCODED,
    "FUTURE_MOVE": ignored("its damage is fixed when used and encoded"),
}
FIELD = {
    "MY_POK": ENCODED, "OPP_POK": ENCODED,  # as the slot order
    "MY_ENTER_FIELD": ENCODED, "OPP_ENTER_FIELD": ENCODED, "TURN": ENCODED, "WEATHER": ENCODED,
    "WEATHER_DURATION": ENCODED, "TRICKROOM": ENCODED, "GRAVITY_TURNS": ENCODED,
    **{f"MY_{k}": v for k, v in _SIDE.items()},
    **{f"OPP_{k}": v for k, v in _SIDE.items()},
    "LAST_MOVE": ignored("only Copycat reads it"),
    "TERRAIN": ignored("fixed per trainer, only Nature Power and Camouflage read it"),
    "PHASE": ENCODED,
    "AI_ITEM1": ENCODED, "AI_ITEM2": ENCODED, "AI_ITEM3": ENCODED, "AI_ITEM4": ENCODED,
    "MY_LAST_MOVE": ENCODED, "AI_TOOK_DMG_LAST_TURN": ENCODED, "AI_KNOWS": ENCODED,
    "PENDING_OPP_MOVE": ENCODED,
    "OPP_MOVE_RAN": ignored("nothing in the battle reads it"),
    "EXP_MASK": _EXP,
}

# Bitmaps: the encoder writes every bit of these as its own feature, so all are ENCODED
VOL_STATUS = {n: ENCODED for n in (
    "FLINCH", "CONFUSION", "HEAL_BLOCK", "LEECH_SEED", "CURSE", "ATTRACT", "BIDE", "DEFENSE_CURL",
    "FOCUS_ENERGY", "PROTECT", "ENDURE", "FORESIGHT", "TAUNT", "ENCORE", "PARTIALLY_TRAPPED",
    "AQUA_RING", "INGRAIN", "YAWN", "DESTINY_BOND", "CHARGE", "NIGHTMARE", "MUD_SPORT",
    "WATER_SPORT", "RAGE", "UPROAR", "HELPING_HAND", "FOLLOW_ME", "SEMI_INVULNERABLE",
    "HURT_THIS_TURN", "DISABLE", "PERISH_SONG",
)}
VOL_STATUS2 = {n: ENCODED for n in (
    "MINIMIZE", "FLASH_FIRE", "CAN_UNBURDEN", "SUBSTITUTE", "MICLE", "EMBARGO", "DAMAGED_BY_MOVE",
    "POWER_TRICK", "ROOST", "MAGNET_RISE", "GRUDGE", "U_TURN", "TORMENT", "IMPRISON", "MEAN_LOOK",
    "LOCK_ON", "MIRACLE_EYE", "MAGIC_COAT", "SNATCH", "GASTRO_ACID", "CAMOUFLAGE", "TRANSFORM",
    "ME_FIRST", "IMPRISONED", "POWER_TRICK_UNDONE",
)}
SIDE_CONDITION = {n: ENCODED for n in (
    "STEALTH_ROCK", "SPIKES", "TOXIC_SPIKES", "STICKY_WEBS", "REFLECT", "LIGHT_SCREEN",
    "AURORA_VEIL", "MIST", "SAFEGUARD", "LUCKY_CHANT", "TAILWIND", "WISH", "FUTURE_SIGHT",
    "HEALING_WISH",
)}

TABLES = {"Pok": POK, "Move": MOVE, "Flags": FLAGS, "Sec": SEC, "Item": ITEM, "Field": FIELD}
BIT_TABLES = {"VolStatus": VOL_STATUS, "VolStatus2": VOL_STATUS2, "SideCondition": SIDE_CONDITION}
