"""Pokemon worth (WORTH_PLAN.md): how much the rest of the run suffers without each party member.

Plain Python, outside the hot path. Step 3: the fight list and the party projection. Step 4: the estimator,
short searches of sampled sub-battles. A party is a list of Pokemon dicts with PokemonConfig's keys
(backend/main.py), as Utils/build.build_battle takes them.
"""
import hashlib
import json
import random
import numpy as np
from DataBase.loader import pkDB, moveDB
from Models.idx_const import WORTH_CAP
from SearchEngine.helper import _truncate_subtree
from SearchEngine.models import GameState, Node
from SearchEngine.my_mcts import mcts_loop
from Utils.build import build_battle
from Utils.exp_tables import EXP_TABLE, MAX_LEVEL
from NeuralNetwork.arena import seed_all
from NeuralNetwork.scenarios import (
    TRAINERS, SPLITS, SPLIT_TOP, LEADER_WEIGHT, AVAILABILITY, GENDERS, _ENCOUNTERS, _LV, _USE,
    trainers_of, is_boss, top_level, fight_name, evolution_works, _rank,
)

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
    met in several variants (the Elite Four's and Cynthia's 1-1 to 1-4) shares its weight between them. An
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
            names = [t for t in names if order.index(t) > order.index(trainer)]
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
    (in the order learned) pushing out the oldest one"""
    out = [m for m in moves if m]
    for lv, move in pkDB[species]["learnset"]:
        if old_level < lv <= new_level and move not in out and move in moveDB:
            if len(out) >= 4:
                out.pop(0)
            out.append(move)
    return out


def _projected_ability(ability, old_species, new_species):
    """The same ability slot on the new species"""
    old = pkDB[old_species]["abilities"]
    new = pkDB[new_species]["abilities"]
    slot = old.index(ability) if ability in old else 0
    return new[min(slot, len(new) - 1)]


def project_pokemon(mon, split):
    """One Pokemon dict raised to a split: its level cap (never lowered), the evolutions that work by then,
    the level-up moves learned on the way, at full HP. Ability slot, item, IVs, nature and gender stay"""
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
    return out


def project(party, split):
    """The party as it would be by a later split (WORTH_PLAN.md decision 9). The caller keeps the current
    split's fights on the party as it is"""
    return [project_pokemon(mon, split) for mon in party]


# ─── the estimator (Step 4) ─────────────────────────────────────────────────────

MINI_SIZE = 3      # a sub-battle is up to 3 of mine against up to 3 of the foe's: a mid-battle position
SAMPLES = 60       # sub-battles per fight
ITERATIONS = 3000  # search iterations per sub-battle (10,000 agreed within 0.06, at three times the cost)
CACHE_VERSION = 1  # bump when a sub-battle's value means something else (the engine or the search changed it)
CACHE_MAX = 200_000  # cached sub-battles kept, the oldest go first
# The effect that counts as an average Pokemon (worth 100). PLACEHOLDER until Step 5 measures it on the
# bench set's teams
D_REF = 0.05
_KEYS = ("name", "gender", "level", "ability", "nature", "moves", "ivs", "item", "friendship", "exp")


def _mini_key(mine, foes, terrain, iterations):
    """What decides a sub-battle's value, as a short hash: both sides in order, the terrain, the budget"""
    mine = [{k: m.get(k) for k in _KEYS} for m in mine]
    text = json.dumps([CACHE_VERSION, mine, foes, terrain, iterations], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _search_value(mine, foes, terrain, iterations, seed):
    """The value of the first move a short search picks (its most visited one) in mine against foes. No
    trainer items: a boss's four Full Restores on three Pokemon would decide the sub-battle"""
    battle = build_battle([{k: m.get(k) for k in _KEYS} for m in mine], foes, (), terrain)
    seed_all(seed)
    state = GameState(battle)
    root = Node(state)
    mcts_loop(root, state, max_iterations=iterations, terminal_iterations=10**9)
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


def _fight_effects(team, trainer, samples, iterations, cache, stop, tick):
    """Each member's effect in a fight: the mean value of the sampled sub-battles it is in, less the mean of
    those it sits out of (a party of one: less a loss). None when stop() said so"""
    entry = TRAINERS[trainer]
    terrain = entry.get("terrain", "plain")
    order = sorted(range(len(team)), key=lambda i: team[i]["name"])  # party order doesn't change the samples
    inside = [[] for _ in team]
    outside = [[] for _ in team]
    for mine_idx, foe_idx in _samples(len(team), len(entry["team"]), trainer, samples):
        if stop is not None and stop():
            return None
        slots = [order[i] for i in mine_idx]
        mine = [team[i] for i in slots]
        foes = [entry["team"][i] for i in foe_idx]
        key = _mini_key(mine, foes, terrain, iterations)
        value = cache.get(key)
        if value is None:
            value = cache[key] = _search_value(mine, foes, terrain, iterations, int(key[:7], 16))
        for i in range(len(team)):
            (inside[i] if i in slots else outside[i]).append(value)
        tick()
    return [_mean(inside[i]) - _mean(outside[i]) for i in range(len(team))]


def worth(party, trainer, starter, player, samples=SAMPLES, iterations=ITERATIONS, k=REGULARS_PER_SPLIT,
          cache=None, progress=None, stop=None, fights=None):
    """(w, details) for a party of my Pokemon dicts, before a fight with trainer (WORTH_PLAN.md decision 7).
    Every fight left in the run is sampled as short searches of sub-battles (three of mine against three of
    the foe's), later splits with the party projected to them. w: one int per member, in party order, 0 to
    WORTH_CAP. details: per member, "now" and "later" (its worth from this split's fights and from later
    splits', on the same scale, so they add up to w before rounding and the cap) and "drops" (its effect in
    each fight). cache is a dict of sub-battle values, read and filled, so a rerun only searches what
    changed. progress(done, total) is called after each sub-battle; stop() returning True ends early with
    None. fights replaces fight_list's (trainer, weight) pairs, for tests"""
    if fights is None:
        fights = fight_list(trainer, starter, player, k)
    if cache is None:
        cache = {}
    current = TRAINERS[trainer]["split"]
    total_weight = sum(wt for _, wt in fights)
    n = len(party)
    jobs, done = len(fights) * samples, [0]

    def tick():
        done[0] += 1
        if progress is not None:
            progress(done[0], jobs)
    now, later = [0.0] * n, [0.0] * n
    drops = [[] for _ in range(n)]
    projected = {}
    for foe, weight in fights:
        split = TRAINERS[foe]["split"]
        if split not in projected:
            projected[split] = list(party) if split == current else project(party, split)
        effects = _fight_effects(projected[split], foe, samples, iterations, cache, stop, tick)
        if effects is None:
            return None
        for i, effect in enumerate(effects):
            drops[i].append((foe, effect))
            share = weight * max(0.0, effect) / total_weight
            if split == current:
                now[i] += share
            else:
                later[i] += share
    while len(cache) > CACHE_MAX:
        del cache[next(iter(cache))]
    scale = 100 / D_REF
    w = [min(WORTH_CAP, round(scale * (now[i] + later[i]))) for i in range(n)]
    details = [{"now": scale * now[i], "later": scale * later[i], "drops": drops[i]} for i in range(n)]
    return w, details
