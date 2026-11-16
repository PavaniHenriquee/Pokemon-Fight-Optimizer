"""Pokemon class, so i can check each pokemon and its conditions and stats"""
import math
import numpy as np
from Utils.loader import natures
from Utils.exp_tables import EXP_TABLE, MAX_LEVEL
from DataBase.loader import pkDB, abDB, itemDB, moveDB
from DataBase.PkDB import PokemonName
from DataBase.MoveDB import MoveName
from DataBase.AbilitiesDB import AbilityNames
from Models.idx_const import Move as MoveIdx, Pok, BASE_LEN
from Models.helper import type_to_number, Status, gender_to_number
from Models.move import Moves, friendship_power
from Models.ability import ability_to_np
from Models.item import item_to_np


class Pokemon:
    """Pokemon class, so i can follow everything related to each pokemon"""
    def __init__(
            self,
            name: str,
            gender: str,
            level: int,
            ability: str,
            nature: str,
            moves: list[str],
            ivs: dict=None,
            evs: dict=None,
            status: str=0,
            item: str=None,
            friendship: int=None,
            exp: int=None
    ):
        self.name = name
        self.base_data = pkDB[name]
        self.gender = gender  # Male, Female, None
        self.weight = int(round(self.base_data.get("weight") * 10))
        self.level = level
        self.ability = abDB[ability]
        self.item = itemDB[item] if item else None
        # A trainer's Pokemon has its species' base friendship ([pp] trainer_data.c), mine come from the box
        self.friendship = self.base_data["base friendship"] if friendship is None else friendship
        self.move1 = moveDB[moves[0]] if len(moves) > 0 else None
        self.move2 = moveDB[moves[1]] if len(moves) > 1 else None
        self.move3 = moveDB[moves[2]] if len(moves) > 2 else None
        self.move4 = moveDB[moves[3]] if len(moves) > 3 else None
        self.moves = [m for m in [self.move1, self.move2, self.move3, self.move4] if m]
        self.types = self.base_data.get("type", [])
        self.status = status  # burn, freeze, paralysis, sleep
        self.badly_poison = 0  # if badly_poison it's how many turns
        self.sleep_counter = 0
        self.vol_status = []
        self.confusion = False
        self.nature = natures[nature]
        self.stat_stages = {
            'Attack': 0,
            'Defense': 0,
            'Special Attack': 0,
            'Special Defense': 0,
            'Speed': 0,
            'Accuracy': 0,
            'Evasion': 0
        }
        self.ivs = ivs if ivs else {
            'HP': 31,
            'Attack': 31,
            'Defense': 31,
            'Special Attack': 31,
            'Special Defense': 31,
            'Speed': 31
        }
        self.evs = evs if evs else {
            'HP': 0,
            'Attack': 0,
            'Defense': 0,
            'Special Attack': 0,
            'Special Defense': 0,
            'Speed': 0
        }
        self.max_hp = self.calculate_hp()
        self.attack = self.calculate_stat('Attack')
        self.defense = self.calculate_stat('Defense')
        self.special_attack = self.calculate_stat('Special Attack')
        self.special_defense = self.calculate_stat('Special Defense')
        self.speed = self.calculate_stat('Speed')
        self.current_hp = self.max_hp  # I use this to alter hp
        self.growth = self.base_data["growth"]
        # Total exp, kept inside this level's range; None: unknown, it never levels in a battle
        self.exp = -1 if exp is None else self.clamp_exp(exp)
        self.turns = 0
        self.fainted = False

    def calculate_hp(self):
        """Calculate HP"""
        base = self.base_data['base stats']['HP']
        iv = self.ivs['HP']
        ev = self.evs['HP']
        lvl = self.level
        # pokeplatinum Pokemon_CalcStats: Shedinja always has 1
        if self.name == "Shedinja":
            return 1
        hp = ((2 * base + iv + (ev // 4)) * lvl) // 100 + lvl + 10
        return hp

    def calculate_stat(self, stat_name):
        """Calculate every stat that's not HP"""
        base = self.base_data['base stats'][stat_name]
        iv = self.ivs[stat_name]
        ev = self.evs[stat_name]
        nat = self.nature[stat_name] if stat_name in self.nature else 1.0
        lvl = self.level
        stat = math.floor(((((2 * base + iv + (ev // 4)) * lvl) // 100) + 5) * nat)
        return stat

    def hidden_power(self):
        """Gen IV Hidden Power type and power from the IVs (pokeplatinum CalcHiddenPowerParams)"""
        order = ('HP', 'Attack', 'Defense', 'Speed', 'Special Attack', 'Special Defense')
        type_bits = sum((self.ivs[s] & 1) << i for i, s in enumerate(order))
        power_bits = sum(((self.ivs[s] >> 1) & 1) << i for i, s in enumerate(order))
        return type_bits * 15 // 63 + 2, power_bits * 40 // 63 + 30

    def clamp_exp(self, exp):
        """Exp inside the level's range, so a hand-edited level can't level up at once"""
        start = int(EXP_TABLE[self.growth, self.level])
        if self.level >= MAX_LEVEL:
            return start
        return max(start, min(int(exp), int(EXP_TABLE[self.growth, self.level + 1]) - 1))

    def nature_plus(self):
        """The stat the nature raises, 1-5 like nature_minus, 0 for a neutral nature"""
        order = ('Attack', 'Defense', 'Special Attack', 'Special Defense', 'Speed')
        for i, stat in enumerate(order):
            if self.nature.get(stat, 1.0) > 1.0:
                return i + 1
        return 0

    def base_iv(self, stat_name):
        """2 * base stat + IV, what the level-up stats grow from (no EVs: RP gives none)"""
        return 2 * self.base_data['base stats'][stat_name] + self.ivs[stat_name]

    def nature_minus(self):
        """The stat the nature lowers, 1-5 in stat stage order (Attack, Defense, Sp. Atk, Sp. Def,
        Speed), 0 for a neutral nature. It dislikes that stat's flavor (pokeplatinum
        Pokemon_GetFlavorAffinityOf)"""
        order = ('Attack', 'Defense', 'Special Attack', 'Special Defense', 'Speed')
        for i, stat in enumerate(order):
            if self.nature.get(stat, 1.0) < 1.0:
                return i + 1
        return 0

    def to_np(self):
        """Transforming everything in np array"""
        status_val = getattr(Status, self, self.status.upper()) if self.status else 0

        gender = gender_to_number(self.gender)

        type1, type2 = type_to_number(self.types)

        pok_enum = self.name.upper().replace("-", "_").replace(" ", "_")
        stats = np.array([
            getattr(PokemonName, pok_enum),  # ID
            self.level,  #Level
            type1,       #Type1
            type2,       #Type2
            self.current_hp,  #Current_hp
            self.max_hp,      #Max_HP
            self.attack,      #Attack
            self.defense,     #Defense
            self.special_attack,   #Special_attack
            self.special_defense,  #Special_defense
            self.speed,  #Speed
            self.stat_stages['Attack'],
            self.stat_stages['Defense'],
            self.stat_stages['Special Attack'],
            self.stat_stages['Special Defense'],
            self.stat_stages['Speed'],
            self.stat_stages['Accuracy'],
            self.stat_stages['Evasion'],
            status_val,
            0,  # this is for vol_status, which can't start a battle with any
            self.sleep_counter,
            self.badly_poison,
            self.confusion,
            0,   # This is dmg taken
            0,   # This is Charge Recharge
            -1,  # This is for Locked move -1 because move idx is 0-3
            self.turns,
            0,   # This is for active turns
            gender,
            self.weight,
            0,   # Protect count
            0,   # Trap turns
            0,   # Taunt turns
            0,   # Encore turns
            0,   # Disable turns
            0,   # Yawn turns
            0,   # Perish turns
            0,   # Uproar turns
            0,   # Consecutive count (Rollout, Ice Ball, Fury Cutter)
            0,   # Last move id, 0 means none
            0,   # Consumed item, 0 means none
            0,   # Base ability while Worry Seed or Trace changed it, 0 means unchanged
            0,   # Item knocked off
            0,   # Ability known to the foe's AI (a message named it)
            0,   # Move called by Metronome, Mirror Move, Copycat or Nature Power, 0 means none
            0,   # Move Mirror Move would copy, 0 means none
            0,   # Semi-invulnerable move being charged (Bounce, Dig), 0 means none
            0,   # Metronome item: last selected move id * 16 + consecutive count
            0,   # vol_status2, same as vol_status
            *self.hidden_power(),  # Hidden Power type and power, for a called Hidden Power
            0,   # Substitute HP, 0 without one
            self.nature_minus(),  # The stat the nature lowers, for the confusion berries
            0,   # Choice-locked move slot + 1, 0 means none
            0,   # Embargo turns left
            0,   # Heal Block turns left
            0,   # Magnet Rise turns left
            0,   # Rampage (Thrash) turns left
            0,   # Last Resort: mask of the move slots used since switch-in
            self.friendship,  # Friendship, for a called Return or Frustration
            0,   # Stockpile: count + 4 * Defense stages it gave + 16 * Sp. Def stages it gave
            0,   # Lock-On / Mind Reader turns left
            type1,  # Its own types, switch-out restores them (Conversion, Camouflage, Color Change)
            type2,
            0,   # Ability Gastro Acid is suppressing, 0 means none
            0, 0, 0, 0,  # Moves Mimic or Transform replaced: id * 128 + PP, 0 means untouched
            0,   # While transformed, its own species
            0, 0, 0, 0, 0,  # its own Attack, Defense, Sp. Atk, Sp. Def and Speed
            0,   # its own weight
            0, 0,  # and its own Hidden Power type and power
            self.exp,  # Total exp, -1 untracked
            self.growth,  # Growth rate, a row of EXP_TABLE
            self.base_data["base exp"],  # Exp yield when it faints
            self.nature_plus(),
            *(self.base_iv(s) for s in (
                'HP', 'Attack', 'Defense', 'Special Attack', 'Special Defense', 'Speed'
            )),
            0,   # Worth, to_battle_array sets my side's
        ], dtype=np.int32)
        ability = ability_to_np(self.ability)

        move_helper = Moves(self.move1)
        move1 = move_helper.to_array()
        move_helper = Moves(self.move2)
        move2 = move_helper.to_array()
        move_helper = Moves(self.move3)
        move3 = move_helper.to_array()
        move_helper = Moves(self.move4)
        move4 = move_helper.to_array()
        for move in (move1, move2, move3, move4):
            if move[MoveIdx.ID] == MoveName.HIDDEN_POWER:
                move[MoveIdx.TYPE], move[MoveIdx.POWER] = self.hidden_power()
            elif move[MoveIdx.ID] in (MoveName.RETURN, MoveName.FRUSTRATION):
                move[MoveIdx.POWER] = friendship_power(move[MoveIdx.ID], self.friendship)

        item = item_to_np(self.item)
        if ability[Pok.AB_ID - BASE_LEN] == AbilityNames.KLUTZ:
            item[1:] = 0

        pok_array = np.concatenate([stats, ability, move1, move2, move3, move4, item], dtype=np.int32)

        return pok_array
