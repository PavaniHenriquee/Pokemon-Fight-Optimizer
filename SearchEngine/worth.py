"""Pokemon worth (WORTH_PLAN.md): how much the rest of the run suffers without each party member.

Plain Python, outside the hot path. Step 3: the fight list and the party projection. Step 4: the estimator. A party is a list of
Pokemon dicts with PokemonConfig's keys (backend/main.py), as Utils/build.build_battle takes them.
"""
from DataBase.loader import pkDB, moveDB
from Models.idx_const import WORTH_CAP
from SearchEngine.mcts_eval import rollout_arr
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
    """(trainer, weight) pairs for the rest of the run, from the trainer's split to the Champion, in split
    then TrainerDB order. Every boss and k regular trainers per split, rival variants for this starter and
    player only. A fight met in several variants (the Elite Four's and Cynthia's 1-1 to 1-4) shares its
    weight between them. An unknown starter or player raises"""
    if starter not in _ENCOUNTERS["starters"] or player not in GENDERS:
        raise ValueError(f"Not a run's starter and player: {starter}, {player}")
    out = []
    for split in SPLITS[SPLITS.index(TRAINERS[trainer]["split"]):]:
        names = trainers_of(split, starter, player)
        regular = _regulars(names, k)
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

ROLLOUTS = 1000  # R in WORTH_PLAN.md decision 10, per fight and variant
# The value drop that counts as an average Pokemon (worth 100). PLACEHOLDER until Step 5 measures it on the
# bench set's teams
D_REF = 0.05


def _fight_value(team, trainer, r, seed):
    """Mean evaluate_terminal value of r rollouts from the start of the fight, every worth at 100. An empty
    team loses. The same seed for a fight's variants, so their difference has less noise"""
    if not team:
        return 0.0
    entry = TRAINERS[trainer]
    battle = build_battle([{k: v for k, v in m.items() if k != "worth"} for m in team], entry["team"],
                          entry.get("trainer_items", []), entry.get("terrain", "plain"))
    seed_all(seed)
    total = 0.0
    for _ in range(r):
        total += rollout_arr(battle.copy())[0]
    return total / r


def worth(party, trainer, starter, player, seed=0, r=ROLLOUTS, k=REGULARS_PER_SPLIT, progress=None, stop=None,
          fights=None):
    """(w, details) for a party of my Pokemon dicts, before a fight with trainer (WORTH_PLAN.md decision 7).
    w: one int per member, in party order, 0 to WORTH_CAP. details: per member, "now" and "later" (its worth
    from this split's fights and from later splits' fights, on the same scale, so they add up to w before
    rounding and the cap) and "drops" (each fight's value drop without it). progress(done, total) is called
    after each battle estimate; stop() returning True ends early with None. fights replaces fight_list's
    (trainer, weight) pairs, for tests"""
    if fights is None:
        fights = fight_list(trainer, starter, player, k)
    current = TRAINERS[trainer]["split"]
    total_weight = sum(wt for _, wt in fights)
    n = len(party)
    jobs, done = len(fights) * (n + 1), 0
    now, later = [0.0] * n, [0.0] * n
    drops = [[] for _ in range(n)]
    projected = {}
    for f, (foe, weight) in enumerate(fights):
        split = TRAINERS[foe]["split"]
        if split not in projected:
            projected[split] = list(party) if split == current else project(party, split)
        team = projected[split]
        fight_seed = seed * 1_000_003 + f
        full = _fight_value(team, foe, r, fight_seed)
        done += 1
        for i in range(n):
            if stop is not None and stop():
                return None
            drop = full - _fight_value(team[:i] + team[i + 1:], foe, r, fight_seed)
            drops[i].append((foe, drop))
            share = weight * max(0.0, drop) / total_weight
            if split == current:
                now[i] += share
            else:
                later[i] += share
            done += 1
            if progress is not None:
                progress(done, jobs)
    scale = 100 / D_REF
    w = [min(WORTH_CAP, round(scale * (now[i] + later[i]))) for i in range(n)]
    details = [{"now": scale * now[i], "later": scale * later[i], "drops": drops[i]} for i in range(n)]
    return w, details
