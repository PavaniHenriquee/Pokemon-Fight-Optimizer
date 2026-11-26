"""Pokemon worth (WORTH_PLAN.md): how much the rest of the run suffers without each party member.

Plain Python, outside the hot path. Step 3: the fight list and the party projection. Step 4: the estimator,
short searches of sampled sub-battles. A party is a list of Pokemon dicts with PokemonConfig's keys
(backend/main.py), as Utils/build.build_battle takes them.
"""
import hashlib
import json
import math
import os
import random
import numpy as np
from DataBase.loader import pkDB, moveDB, itemDB
from DataBase.MoveDB import MoveName
from Models.constants import (
    _MOVE_CATEGORY, _MOVE_TYPE, _MOVE_ACCURACY, _MOVE_CHARGE_RECHARGE, _FLAGS_CHARGE, _MOVECATEGORY_STATUS, _POK_MAX_HP,
)
from Models.idx_const import WORTH_CAP, POK_LEN
from Models.move import MOVE_TABLE
from Engine.engine_helper import SKETCH_FORBIDDEN
from Engine.speed import _speed
from SearchEngine.helper import _truncate_subtree
from SearchEngine.models import GameState, Node
from SearchEngine.my_mcts import mcts_loop
from Utils.build import build_battle
from Utils.exp_tables import EXP_TABLE, MAX_LEVEL
from NeuralNetwork.arena import seed_all
from NeuralNetwork.models import _estimate_move
from NeuralNetwork.scenarios import (
    TRAINERS, SPLITS, SPLIT_TOP, LEADER_WEIGHT, AVAILABILITY, GENDERS, TM_RANK, ITEM_RANK, UNLIMITED,
    HELD_ITEMS,
    _ENCOUNTERS, _LV, _USE,
    trainers_of, is_boss, top_level, fight_name, evolution_works, _rank,
)
from Utils.build import make_pokemon

REGULARS_PER_SPLIT = 3  # K in WORTH_PLAN.md decision 8


def _weight(fight):
    return LEADER_WEIGHT if fight.startswith(("Gym Leader", "Champion")) else 1


def _regulars(names, k):
    """The k regular trainers of a split with the highest top level, ties by team size, then TrainerDB order"""
    regular = [t for t in names if not is_boss(t)]
    ranked = sorted(regular, key=lambda t: (-top_level(t), -len(TRAINERS[t]["team"])))
    return set(ranked[:k])


def fight_list(trainer, starter, player, k=REGULARS_PER_SPLIT):
    """(trainer, weight) pairs for the rest of the run, from the trainer to the Champion, in split then
    TrainerDB order. The trainer itself, then its split's bosses and k strongest regular trainers that come
    after it, then every boss of the later splits. Rival variants for this starter and player only. A fight
    met in several variants (the Elite Four's and Cynthia's 1-1 to 1-4) shares its weight between them,
    except the trainer's own fight: the trainer is the variant met, so it keeps the whole weight. An
    unknown starter or player raises"""
    if starter not in _ENCOUNTERS["starters"] or player not in GENDERS:
        raise ValueError(f"Not a run's starter and player: {starter}, {player}")
    out = []
    order = list(TRAINERS)
    first = SPLITS.index(TRAINERS[trainer]["split"])
    for split in SPLITS[first:]:
        names = trainers_of(split, starter, player)
        if split == SPLITS[first]:
            # Fights already behind me are out. The trainer stays even as another run's rival variant
            names = [t for t in names
                     if order.index(t) > order.index(trainer) and fight_name(t) != fight_name(trainer)]
            regular = _regulars(names, k)
            names.insert(0, trainer)
            if not is_boss(trainer):
                regular.add(trainer)
        else:
            regular = set()
        variants = {}
        for t in names:
            if is_boss(t):
                variants.setdefault(fight_name(t), []).append(t)
        for t in names:
            if is_boss(t):
                group = variants[fight_name(t)]
                out.append((t, _weight(fight_name(t)) / len(group)))
            elif t in regular:
                out.append((t, 1))
    return out


# ─── party projection ───────────────────────────────────────────────────────────

def _gender_allows(how, gender):
    """Whether an evolution method can ever work for this gender"""
    m = _LV.match(how) or _USE.match(how)
    return m is None or m[1] is None or m[1] == gender


def _evolve_projected(species, level, gender, rank):
    """Every evolution that can have happened by this level and split, no RNG. A species whose data lists
    more than one evolution this gender could take (Eevee, a male Kirlia, Wurmple) stays as it is"""
    while True:
        evos = [e for e in _ENCOUNTERS["evolutions"].get(species, ()) if _gender_allows(e["how"], gender)]
        if len(evos) != 1 or not evolution_works(species, evos[0]["how"], level, gender, rank):
            return species
        species = evos[0]["name"]


def _projected_moves(moves, species, old_level, new_level):
    """The current moves, with each level-up move the species learns above old_level and up to new_level
    (in the order learned) pushing out the oldest one. What it knows without choosing: no foes to choose for"""
    out = [m for m in moves if m]
    for lv, move in pkDB[species]["learnset"]:
        if old_level < lv <= new_level and move not in out and move in moveDB:
            if len(out) >= 4:
                out.pop(0)
            out.append(move)
    return out


# (your call, 2026-11-16) RP's TMs and the Move Relearner have no limit. The Relearner is in Pastoria City,
# the move tutors open after Maylene: both from Wake's split
RELEARNER_SPLIT = AVAILABILITY["locations"]["Pastoria City"]
TUTOR_SPLIT = "Wake"
CHARGE_FACTOR = 0.5  # a two-turn or recharging move's damage counts half
RAMPAGE_FACTOR = 0.75  # Outrage and the like lock the user in and confuse it
RAMPAGE_MOVES = ("Outrage", "Thrash", "Petal Dance")
TIE_BREAK = 0.1  # a pick that adds no coverage still goes by its total damage, so 4 slots fill
SAME_TYPE_TIE = 0.5  # and a type already chosen counts half there, so backups spread over types
# Damage the score can't judge: they fail when hit, faint the user, need sleep or the other moves used first
UNSCORED_MOVES = ("Focus Punch", "Explosion", "Selfdestruct", "Self-Destruct", "Dream Eater", "Snore",
                  "Last Resort")
# (your call, 2026-11-16) Smeargle can Sketch any move for good, so its pool is every move but these
SKETCH = "Sketch"
SKETCH_FORBIDDEN_NAMES = tuple(m for m in moveDB
                               if getattr(MoveName, moveDB[m]["name"].upper()) in SKETCH_FORBIDDEN)


def move_pool(mon, species, old_level, level, split):
    """Every move the Pokemon can have by a split, all in MoveDB: its current moves, its level-up moves (all up
    to its level once the Move Relearner is reachable, before that only the new ones), the TMs picked up by
    then, and the tutors once they open. Smeargle: every move it can Sketch"""
    rank = _rank(split)
    pool = [m for m in mon["moves"] if m]
    if species == "Smeargle":
        return [m for m in dict.fromkeys(pool + list(moveDB)) if m in moveDB and m not in SKETCH_FORBIDDEN_NAMES]
    relearn = rank >= _rank(RELEARNER_SPLIT)
    pool += [m for lv, m in pkDB[species]["learnset"] if lv <= level and (relearn or lv > old_level)]
    pool += [m for m in pkDB[species]["tms"] if TM_RANK.get(m, len(SPLITS)) <= rank]
    if rank >= _rank(TUTOR_SPLIT):
        pool += list(pkDB[species]["tutor"])
    return [m for m in dict.fromkeys(pool) if m in moveDB]


def _move_row(name):
    return MOVE_TABLE[getattr(MoveName, moveDB[name]["name"].upper())]


def is_status(name):
    """A status move: it deals no damage"""
    return _move_row(name)[_MOVE_CATEGORY] == _MOVECATEGORY_STATUS


def _scores(mon, pool, foes):
    """{move: [share of each foe's HP it takes, at most 1]} for the damaging moves of the pool. Fixed roll, no
    crit, times accuracy; a two-turn or recharging move counts half"""
    att = make_pokemon(dict(mon, moves=[], item=mon.get("item"))).to_np()
    party = np.zeros(6 * POK_LEN, dtype=np.int32)
    party[:POK_LEN] = att
    defenders = [make_pokemon(f).to_np() for f in foes]
    out = {}
    for name in pool:
        row = _move_row(name)
        if row[_MOVE_CATEGORY] == _MOVECATEGORY_STATUS or name in UNSCORED_MOVES:
            continue
        acc = row[_MOVE_ACCURACY]
        factor = (acc / 100 if 0 < acc < 100 else 1.0)
        if row[_MOVE_CHARGE_RECHARGE] or row[_FLAGS_CHARGE]:
            factor *= CHARGE_FACTOR
        if name in RAMPAGE_MOVES:
            factor *= RAMPAGE_FACTOR
        shares = []
        for dfn in defenders:
            dmg = _estimate_move(att, dfn, row, 0, False, 0, 0, party)[3]
            shares.append(min(1.0, float(factor * dmg / max(1, dfn[_POK_MAX_HP]))))
        out[name] = shares
    return out


def _coverage(chosen, scores, n_foes):
    """Sum over foes of the best share any chosen move takes"""
    return sum(max((scores[m][f] for m in chosen), default=0.0) for f in range(n_foes))


def choose_moves(mon, pool, foes):
    """(moves, move worth): up to 4 moves from the pool against these foes. One slot keeps the first status
    move it knows (your call: one per Pokemon); the rest are damaging moves picked greedily, each adding the
    most to the coverage (the sum over foes of the best share of HP a chosen move takes), its own total share
    breaking ties so the slots fill. A move's worth is the share of that coverage lost without it; the status
    move's is None"""
    status = next((m for m in mon["moves"] if m and m in moveDB and m != SKETCH and is_status(m)), None)
    scores = _scores(mon, pool, foes)
    chosen = []
    while len(chosen) < 4 - (status is not None) and len(chosen) < len(scores):
        types = {_move_row(c)[_MOVE_TYPE] for c in chosen}

        def gain(m, types=types):
            tie = TIE_BREAK * (SAME_TYPE_TIE if _move_row(m)[_MOVE_TYPE] in types else 1.0)
            return _coverage(chosen + [m], scores, len(foes)) + tie * sum(scores[m])
        best = max((m for m in scores if m not in chosen), key=gain)
        chosen.append(best)
    total = _coverage(chosen, scores, len(foes)) or 1.0
    worth_of = {m: float((total - _coverage([c for c in chosen if c != m], scores, len(foes))) / total)
                for m in chosen}
    moves = chosen + ([status] if status else [])
    if not moves:
        moves = [m for m in mon["moves"] if m][:4]
    if status:
        worth_of[status] = None
    return moves, worth_of


def _projected_ability(ability, old_species, new_species):
    """The same ability slot on the new species"""
    old = pkDB[old_species]["abilities"]
    new = pkDB[new_species]["abilities"]
    slot = old.index(ability) if ability in old else 0
    return new[min(slot, len(new) - 1)]


def project_pokemon(mon, split, foes=None):
    """One Pokemon dict raised to a split: its level cap (never lowered), the evolutions that work by then, at
    full HP. Moves: with foes (Pokemon dicts), the best 4 of what it can have by then against them
    (choose_moves), and "move_worth" says what each one adds; without, the level-up moves learned on the way
    push out the oldest. Ability slot, item, IVs, nature and gender stay"""
    old_level = mon.get("level", 5)
    level = min(MAX_LEVEL, max(old_level, SPLIT_TOP[split]))
    gender = mon.get("gender")
    species = _evolve_projected(mon["name"], level, gender, _rank(split))
    if pkDB[species].get("genderless"):
        gender = None
    else:
        gender = AVAILABILITY["single_gender"].get(species, gender)
    out = dict(mon)
    out.update(
        name=species,
        gender=gender,
        level=level,
        ability=_projected_ability(mon["ability"], mon["name"], species),
        moves=_projected_moves(mon["moves"], species, old_level, level),
    )
    if level != old_level and mon.get("exp") is not None:
        out["exp"] = int(EXP_TABLE[pkDB[species]["growth"], level])  # the new level's start
    if foes:
        out["moves"], out["move_worth"] = choose_moves(
            out, move_pool(mon, species, old_level, level, split), foes)
    return out


# ─── held items by a later split ────────────────────────────────────────────────
# An item is scored by 1v1 duels against the split's boss Pokemon, holding it in the engine's damage estimate
# (type boosters, Choice Band and Specs, Life Orb, Expert Belt and resist berries are in there), the speed
# order (Choice Scarf) and Focus Sash's one survived hit. A duel won counts 1, a lost one LOSS_CREDIT times
# the share of the foe's HP taken before falling.
LOSS_CREDIT = 0.5
LEFTOVERS_VALUE = 0.05  # (your call, 2026-11-16) per foe: Leftovers' healing, which a duel doesn't see
CHOICE_LOCK_FACTOR = 0.75  # a Choice item's gain counts this much: it locks the user into one move
LIFE_ORB_RECOIL = 0.1  # of max HP, per attack
_HEAL_EFFECTS = ("hp_restore_gradual", "hp_restore_psn_type")  # Leftovers, Black Sludge (Poison types only)
_RESIST_EFFECTS = ("weaken_se", "weaken_normal")
_CHOICE_EFFECTS = ("choice_atk", "choice_spatk", "choice_speed")
_ONCE_TYPES = ("consumable", "berry")  # itemDB types used up in a battle


def _move_factor(name, row):
    """Accuracy, half for a charge or recharge move, RAMPAGE_FACTOR for Outrage and the like"""
    acc = row[_MOVE_ACCURACY]
    factor = acc / 100 if 0 < acc < 100 else 1.0
    if row[_MOVE_CHARGE_RECHARGE] or row[_FLAGS_CHARGE]:
        factor *= CHARGE_FACTOR
    if name in RAMPAGE_MOVES:
        factor *= RAMPAGE_FACTOR
    return factor


def _damaging(moves):
    return [(m, _move_row(m)) for m in moves
            if m and m in moveDB and not is_status(m) and m not in UNSCORED_MOVES]


def _best_hit(att, dfn, moves, party):
    """Best expected share of dfn's max HP one of these (move, row) pairs takes in a turn"""
    best = 0.0
    for name, row in moves:
        dmg = _estimate_move(att, dfn, row, 0, False, 0, 0, party)[3]
        best = max(best, _move_factor(name, row) * dmg / max(1, dfn[_POK_MAX_HP]))
    return best


def item_pool(party, split):
    """{item: copies} my side can hand out by a split: the party's held items (one copy each held) and every
    held item reachable by then (NeuralNetwork/scenarios.py ITEM_RANK), endless for UNLIMITED ones"""
    copies = {}
    for mon in party:
        if mon.get("item"):
            copies[mon["item"]] = copies.get(mon["item"], 0) + 1
    for item in HELD_ITEMS:
        if ITEM_RANK[item] <= _rank(split):
            copies[item] = len(party) if item in UNLIMITED else max(1, copies.get(item, 0))
    return {i: c for i, c in copies.items() if i in itemDB}


def _relevant(item, my_types, foe_types):
    """Whether an item can change a duel: a type booster needs a move of its type, a resist berry a foe's"""
    entry = itemDB[item]
    effect = entry["hold_effect"]
    if effect == "type_boost":
        return entry.get("effect_type") in my_types
    if effect == "weaken_se":
        return entry.get("effect_type") in foe_types
    if effect == "weaken_normal":
        return "Normal" in foe_types
    return True


def _duels(mon, item, foes, base):
    """mon's 1v1 duel score holding item against each of foes [(array, damaging moves)], plus Leftovers' fixed
    value. base: mon's array without an item and its damaging moves"""
    me = make_pokemon(dict(mon, item=item)).to_np()
    party = np.zeros(6 * POK_LEN, dtype=np.int32)
    party[:POK_LEN] = me
    plain = base[0]
    effect = itemDB[item]["hold_effect"] if item else "none"
    heal = effect == _HEAL_EFFECTS[0] or (effect == _HEAL_EFFECTS[1] and "Poison" in pkDB[mon["name"]]["type"])
    recoil = LIFE_ORB_RECOIL if effect == "hp_drain_on_atk" else 0.0
    foe_party = np.zeros(6 * POK_LEN, dtype=np.int32)
    scores = []
    for foe, foe_moves in foes:
        mine = _best_hit(me, foe, base[1], party)
        foe_party[:POK_LEN] = foe
        first = _best_hit(foe, me, foe_moves, foe_party) + recoil
        # A resist berry only halves the first hit
        rest = first if effect not in _RESIST_EFFECTS else _best_hit(foe, plain, foe_moves, foe_party) + recoil
        left = 1.0 - first
        if effect == "endure" and left <= 0:
            left = 1.0 / max(1, me[_POK_MAX_HP])  # Focus Sash: hangs on at 1 HP from full
        foe_turns = 1 if left <= 0 else (1 + math.ceil(left / rest) if rest > 0 else math.inf)
        my_turns = math.ceil(1.0 / mine) if mine > 0 else math.inf
        mine_speed, foe_speed = _speed(me, 0), _speed(foe, 0)
        win_first = 1.0 if my_turns <= foe_turns else LOSS_CREDIT * min(1.0, mine * foe_turns)
        win_second = 1.0 if my_turns < foe_turns else LOSS_CREDIT * min(1.0, mine * (foe_turns - 1))
        score = win_first if mine_speed > foe_speed else win_second if mine_speed < foe_speed else \
            (win_first + win_second) / 2
        scores.append(score + (LEFTOVERS_VALUE if heal else 0.0))
    return scores


def choose_items(party, pool, foes):
    """(item per member, item worth per member) for a projected party against foes (Pokemon dicts). Greedy:
    the member and item with the biggest duel gain over holding nothing go first, until no gain is left; an
    item runs out after its copies. A consumable (Focus Sash, a berry) works once a battle, so its gain is its
    best single duel's. A member with no gain keeps its current item if still free. Item worth: the share of
    its duel score lost without the item, None for no item"""
    foe_data = [(make_pokemon(f).to_np(), _damaging(f["moves"])) for f in foes]
    foe_types = {moveDB[m]["type"] for f in foes for m, _ in _damaging(f["moves"])}
    copies = dict(pool)
    bases, gains = [], {}
    for i, mon in enumerate(party):
        base = (make_pokemon(dict(mon, item=None)).to_np(), _damaging(mon["moves"]))
        plain = _duels(mon, None, foe_data, base)
        bases.append(sum(plain))
        my_types = {moveDB[m]["type"] for m, _ in base[1]}
        for item in copies:
            if _relevant(item, my_types, foe_types):
                held = _duels(mon, item, foe_data, base)
                if itemDB[item]["type"] in _ONCE_TYPES:
                    gain = max(0.0, max(h - p for h, p in zip(held, plain)))
                else:
                    gain = sum(held) - bases[i]
                locked = itemDB[item]["hold_effect"] in _CHOICE_EFFECTS
                gains[(i, item)] = gain * (CHOICE_LOCK_FACTOR if locked else 1)
    items, worth_of = [None] * len(party), [None] * len(party)
    for (i, item), gain in sorted(gains.items(), key=lambda kv: -kv[1]):
        if gain <= 0:
            break
        if items[i] is None and copies[item] > 0:
            items[i], copies[item] = item, copies[item] - 1
            worth_of[i] = float(gain / (bases[i] + gain))
    for i, mon in enumerate(party):
        current = mon.get("item")
        if items[i] is None and current and copies.get(current, 0) > 0:
            items[i], copies[current], worth_of[i] = current, copies[current] - 1, 0.0
    return items, worth_of


def project(party, split, foes=None):
    """The party as it would be by a later split (WORTH_PLAN.md decision 9). With foes, its moves are chosen
    against them, then its held items (choose_items, "item_worth" says what each adds). The caller keeps the
    current split's fights on the party as it is"""
    out = [project_pokemon(mon, split, foes) for mon in party]
    if foes:
        items, worth_of = choose_items(out, item_pool(party, split), foes)
        for mon, item, item_worth in zip(out, items, worth_of):
            mon["item"], mon["item_worth"] = item, item_worth
    return out


# ─── the estimator (Step 4) ─────────────────────────────────────────────────────

MINI_SIZE = 3      # a sub-battle is up to 3 of mine against up to 3 of the foe's: a mid-battle position
SAMPLES = 60       # sub-battles per fight
ITERATIONS = 3000  # search iterations per sub-battle (10,000 agreed within 0.06, at three times the cost)
CACHE_VERSION = 1  # bump when a sub-battle's value means something else (the engine or the search changed it)
CACHE_MAX = 200_000  # cached sub-battles kept, the oldest go first
# The effect that counts as an average Pokemon (worth 100). Gate W1 (2026-11-19) measured it on the bench
# set's cost-sample teams: the mean raw effect of 141 members (your call)
D_REF = 0.0290
# With the network (the app's way since 2026-11-25): a sub-battle is a NET_ITERATIONS search with it, and
# a later split's sets come straight from the table. Its effects have their own scale: D_REF_NET is the
# same mean raw effect on the same teams (benchmarks/worth_net.py, arm net50-table; docs/WORTH_LOG.md)
NET_ITERATIONS = 50
D_REF_NET = 0.0352
_KEYS = ("name", "gender", "level", "ability", "nature", "moves", "ivs", "item", "friendship", "exp")  # no move_worth


def net_tag(net):
    """What names a network in a sub-battle's cache key: its weights file, so another network starts afresh.
    None for rollouts, whose keys stay as they were"""
    return None if net is None else "net:" + os.path.basename(net.path or "")


def _mini_key(mine, foes, terrain, iterations, tag=None):
    """What decides a sub-battle's value, as a short hash: both sides in order, the terrain, the budget,
    and the network that searched it (tag, net_tag's)"""
    mine = [{k: m.get(k) for k in _KEYS} for m in mine]
    text = json.dumps([CACHE_VERSION, mine, foes, terrain, iterations] + ([tag] if tag else []),
                      sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _search_value(mine, foes, terrain, iterations, seed, net=None):
    """The value of the first move a short search picks (its most visited one) in mine against foes. No
    trainer items: a boss's four Full Restores on three Pokemon would decide the sub-battle. net: the leaves
    are the network's values (UCB, no policy), None: rollouts"""
    battle = build_battle([{k: m.get(k) for k in _KEYS} for m in mine], foes, (), terrain)
    seed_all(seed)
    state = GameState(battle)
    root = Node(state)
    mcts_loop(root, state, max_iterations=iterations, terminal_iterations=10**9, net=net)
    stats = root.stats
    if stats is None:
        value = root.total_value / max(1, root.visits)
    else:
        best = int(np.argmax(stats[:, 0]))
        value = stats[best, 1] / stats[best, 0]
    _truncate_subtree(root, 0)
    return float(value)


def _samples(n_mine, n_foes, trainer, samples):
    """(my slots in lead-first order, foe slots in team order) per sub-battle. They depend only on the team
    sizes and the trainer, so the same party gives the same sub-battles and a swapped member only changes
    the ones it is in. Each of mine sits out of some: MINI_SIZE of them, or all but one of a small party"""
    rng = random.Random(f"{trainer}|{n_mine}|{n_foes}")
    size = min(MINI_SIZE, max(1, n_mine - 1))
    foe_size = min(MINI_SIZE, n_foes)
    return [(rng.sample(range(n_mine), size), sorted(rng.sample(range(n_foes), foe_size)))
            for _ in range(samples)]


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _fight_effects(team, trainer, samples, iterations, cache, stop, tick, net=None):
    """(effects, pairs) in a fight. A member's effect: the mean value of the sampled sub-battles it is in, less
    the mean of those it sits out of (a party of one: less a loss). A pair's: what the two add together beyond
    what each adds alone, mean(both) - mean(only i) - mean(only j) + mean(neither), 0 when a group has no
    sub-battle. None when stop() said so"""
    entry = TRAINERS[trainer]
    terrain = entry.get("terrain", "plain")
    order = sorted(range(len(team)), key=lambda i: team[i]["name"])  # party order doesn't change the samples
    inside = [[] for _ in team]
    outside = [[] for _ in team]
    played = []  # (slots, value)
    for mine_idx, foe_idx in _samples(len(team), len(entry["team"]), trainer, samples):
        if stop is not None and stop():
            return None
        slots = [order[i] for i in mine_idx]
        mine = [team[i] for i in slots]
        foes = [entry["team"][i] for i in foe_idx]
        key = _mini_key(mine, foes, terrain, iterations, net_tag(net))
        value = cache.get(key)
        if value is None:
            value = cache[key] = _search_value(mine, foes, terrain, iterations, int(key[:7], 16), net)
        for i in range(len(team)):
            (inside[i] if i in slots else outside[i]).append(value)
        played.append((set(slots), value))
        tick()
    pairs = {}
    for i in range(len(team)):
        for j in range(i + 1, len(team)):
            groups = [[v for got, v in played if (i in got, j in got) == key]
                      for key in ((True, True), (True, False), (False, True), (False, False))]
            if all(groups):
                pairs[(i, j)] = _mean(groups[0]) - _mean(groups[1]) - _mean(groups[2]) + _mean(groups[3])
    return [_mean(inside[i]) - _mean(outside[i]) for i in range(len(team))], pairs


def worth(party, trainer, starter, player, samples=SAMPLES, iterations=ITERATIONS, k=REGULARS_PER_SPLIT,
          cache=None, progress=None, stop=None, fights=None, set_budget=None, set_rows=None, net=None):
    """(w, details) for a party of my Pokemon dicts, before a fight with trainer (WORTH_PLAN.md decision 7).
    Every fight left in the run is sampled as short searches of sub-battles (three of mine against three of
    the foe's), later splits with the party projected to them. w: one int per member, in party order, 0 to
    WORTH_CAP. details: per member, "now" and "later" (its worth from this split's fights and from later
    splits', on the same scale, so they add up to w before rounding and the cap), "drops" (its effect in
    each fight), "plans" (per later split: the species, level and moves it fights as, with each move's worth)
    and "pairs" ({other member's index: their weighted pair effect}, how much the two add together). cache is a dict of sub-battle values, read and filled, so a rerun only searches what
    changed. progress(done, total) is called after each sub-battle; stop() returning True ends early with
    None. fights replaces fight_list's (trainer, weight) pairs, for tests. A later split's sets come from
    SearchEngine/sets.py (Step 4b): set_budget is its Budget (None: sets.BUDGET), set_rows its table (None:
    DataBase/SetTable.json). net (a NeuralNetwork.inference.Net, the app's way, with iterations
    NET_ITERATIONS): every sub-battle is searched with the network at the leaves, each later split's set comes
    straight from the table (sets.table_set, no judge battles), and the scale is D_REF_NET. None: rollouts,
    judged sets, D_REF"""
    from SearchEngine.sets import project_sets, BUDGET, Stopped
    if fights is None:
        fights = fight_list(trainer, starter, player, k)
    if cache is None:
        cache = {}
    current = TRAINERS[trainer]["split"]
    total_weight = sum(wt for _, wt in fights)
    n = len(party)
    later_splits = {TRAINERS[t]["split"] for t, _ in fights} - {current}
    jobs, done = len(fights) * samples + n * len(later_splits), [0]  # a sub-battle, or a member's set

    def tick():
        done[0] += 1
        if progress is not None:
            progress(done[0], jobs)
    now, later = [0.0] * n, [0.0] * n
    drops = [[] for _ in range(n)]
    pairs = [{} for _ in range(n)]
    plans = [[] for _ in range(n)]
    projected = {}
    for foe, weight in fights:
        split = TRAINERS[foe]["split"]
        if split not in projected:
            if split == current:
                projected[split] = list(party)
            else:
                # Sets are chosen against the split's fights on the list (Step 4b)
                split_fights = [(t, wt) for t, wt in fights if TRAINERS[t]["split"] == split]
                try:
                    projected[split] = project_sets(party, split, split_fights, set_budget or BUDGET, cache, stop,
                                                    tick, set_rows, samples, iterations, net)
                except Stopped:
                    return None
                for i, mon in enumerate(projected[split]):
                    plans[i].append({"split": split, "name": mon["name"], "level": mon["level"],
                                     "moves": [[m, mon.get("move_worth", {}).get(m)] for m in mon["moves"]],
                                     "item": [mon.get("item"), mon.get("item_worth")],
                                     "source": mon.get("set_source")})
        out = _fight_effects(projected[split], foe, samples, iterations, cache, stop, tick, net)
        if out is None:
            return None
        effects, fight_pairs = out
        for (i, j), effect in fight_pairs.items():
            share = weight * effect / total_weight
            pairs[i][j] = pairs[i].get(j, 0.0) + share
            pairs[j][i] = pairs[j].get(i, 0.0) + share
        for i, effect in enumerate(effects):
            drops[i].append((foe, effect))
            share = weight * max(0.0, effect) / total_weight
            if split == current:
                now[i] += share
            else:
                later[i] += share
    while len(cache) > CACHE_MAX:
        del cache[next(iter(cache))]
    scale = 100 / (D_REF if net is None else D_REF_NET)
    w = [min(WORTH_CAP, round(scale * (now[i] + later[i]))) for i in range(n)]
    details = [{"now": scale * now[i], "later": scale * later[i], "drops": drops[i], "plans": plans[i],
                "pairs": pairs[i]} for i in range(n)]
    return w, details
