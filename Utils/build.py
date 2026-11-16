"""Battle arrays from plain team dicts, for the backend's /start, benchmarks/fights.py and the NN scenarios.

Not in Utils/helper.py: the Engine imports that module, and building needs the Engine and Models.
A Pokemon dict has PokemonConfig's keys (backend/main.py): name, gender, level, ability, nature, moves,
ivs, item, friendship, exp, worth. Missing keys take PokemonConfig's defaults.
"""
import numpy as np
from Engine.engine_helper import start_of_battle
from Models.constants import (
    _FIELD_TURN, _FIELD_AI_ITEM1, _FIELD_AI_ITEM2, _FIELD_AI_ITEM3, _FIELD_AI_ITEM4, _FIELD_TERRAIN,
)
from Models.helper import Terrain
from Models.idx_const import Pok, POK_LEN
from Models.pokemon import Pokemon
from Utils.helper import to_battle_array
from DataBase.loader import pkDB
from DataBase.support import TRAINER_ITEMS

# My Pokemon's friendship when the box doesn't say, the most Return gets
MY_FRIENDSHIP = 255

TRAINER_ITEM_FIELDS = (
    _FIELD_AI_ITEM1, _FIELD_AI_ITEM2, _FIELD_AI_ITEM3, _FIELD_AI_ITEM4,
)


def giratina_form(name: str, item: str | None, ability: str) -> tuple[str, str]:
    """Giratina's form follows its held item ([pp] BoxPokemon_SetGiratinaForm): Origin with a
    Griseous Orb, Altered without, with that form's ability when the form changes"""
    if name not in ("Giratina", "Giratina_origin"):
        return name, ability
    form = "Giratina_origin" if item == "Griseous Orb" else "Giratina"
    if form != name:
        ability = pkDB[form]["abilities"][0]
    return form, ability


def make_pokemon(p: dict, friendship: int | None = None) -> Pokemon:
    """A Pokemon from a team dict. friendship is the fallback when the dict has none"""
    moves = [m for m in p["moves"] if m]
    item = p.get("item") or None
    name, ability = giratina_form(p["name"], item, p["ability"])
    # A box saved before PkDB knew it can still say Male
    gender = None if pkDB[name].get("genderless") else p.get("gender", "Male")
    own = p.get("friendship")
    return Pokemon(
        name, gender, p.get("level", 5), ability, p.get("nature", "Hardy"), moves,
        ivs=p.get("ivs"),
        item=item,
        friendship=own if own is not None else friendship,
        exp=p.get("exp"),
    )


def build_battle(my_team: list[dict], opp_team: list[dict], trainer_items=(), terrain: str = "plain") -> np.ndarray:
    """Battle array for both parties: start of battle, the trainer's bag items, terrain"""
    my_party  = [make_pokemon(p, MY_FRIENDSHIP) for p in my_team]
    opp_party = [make_pokemon(p) for p in opp_team]
    battle    = to_battle_array(my_party, opp_party)
    # My worths (WORTH_PLAN.md): None keeps to_battle_array's default, a trainer's stay 0
    for i, p in enumerate(my_team[:6]):
        if p.get("worth") is not None:
            battle[i * POK_LEN + Pok.WORTH] = p["worth"]

    if battle[_FIELD_TURN] == 0:
        start_of_battle(battle)

    for i, item_name in enumerate(list(trainer_items)[:4]):
        val = TRAINER_ITEMS.get(item_name, 0)
        if val:
            battle[TRAINER_ITEM_FIELDS[i]] = val
    battle[_FIELD_TERRAIN] = getattr(Terrain, terrain.upper())
    return battle
