"""Sets by split (WORTH_PLAN.md Step 4b): the moves and held item each member fights a later split with.

A set is up to four moves and a held item, chosen together. The search starts from Step 4's coverage set
(worth.choose_moves, and the member's own item) and tries swaps: one move, the item, or a package
(SearchEngine/packages.py). The best swap of a round stays when the judge scores it higher; the list only
says what to try.

The judge plays battles, my side by MCTS (`Budget.iterations` per decision), the foe by its trainer AI:
- Roark's, Gardenia's and Fantina's splits: gauntlets, the member alone against each boss's whole team in the
  AI's send order, with the boss's trainer items.
- From Maylene's split on: 1v1 duels against each boss Pokemon of the split from full HP, no trainer items.
A battle scores the share of each foe's HP taken (1 when it fainted), averaged over its foes, plus the share
of the member's HP left when it's still standing: 0 to 2, a win always above a loss. Each target is played
`repeats` times with seeds that depend only on the target and the repeat, so every set meets the same luck.
A round screens its candidates on the heaviest targets once, then judges the best few on all of them.

At party level, one-copy items go to the member that loses the most without them, and support sets
(packages.SUPPORT: screens, Baton Pass, hazards outside a gauntlet...) are judged in the split's main 3v3
sub-battles, after every member has its own set. The table (DataBase/SetTable.json, SearchEngine/set_table.py)
holds the best few sets per species, ability and split; choose_set judges that shortlist with the real member
and searches only when the table has no row for it. With the network (worth's `net`, the app since 2026-11-25)
table_set takes the row's best set as it is, with no judge battles.
"""
import hashlib
import json
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations
from DataBase.loader import moveDB, itemDB
from Models.idx_const import Pok, POK_LEN
from NeuralNetwork.arena import seed_all, only_action
from NeuralNetwork.scenarios import TRAINERS, is_boss, fight_name, _rank
from SearchEngine.helper import _truncate_subtree
from SearchEngine.models import GameState, Node
from SearchEngine.my_mcts import mcts_loop
from SearchEngine.packages import (
    Package, packages_for, single_moves, support_for, lucky, fill_moves, CHOICE, LUCK_ITEMS, HAND,
)
from SearchEngine.worth import (
    move_pool, item_pool, project_pokemon, _scores, _relevant, _move_row, _weight, _KEYS, _samples, _mini_key,
    _search_value, _mean, SAMPLES, ITERATIONS, RELEARNER_SPLIT, is_status, net_tag,
)
from Utils.build import build_battle
from Models.constants import _MOVE_TYPE

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_PATH = os.path.join(_ROOT, "DataBase", "SetTable.json")
GAUNTLET_SPLITS = ("Roark", "Gardenia", "Fantina")
JUDGE_VERSION = 2  # bump when a judged score means something else. 2: chains from Maylene's split on
CHAIN = 2  # from Maylene's split on, a target is this many of a boss's Pokemon in a row
MAX_DECISIONS = 100  # a judge battle that runs this long is scored where it stands


@dataclass(frozen=True)
class Budget:
    """What a set choice spends. Not measured yet as a tuning: the first values (WORTH_PLAN.md Step 4b)"""
    iterations: int = 500    # MCTS iterations per decision in a judge battle
    repeats: int = 3         # seeds per target in a full judgment
    screen: int = 6          # targets in a round's screen (the heaviest), played once
    keep: int = 6            # candidates per round that pass the screen to a full judgment
    rounds: int = 8          # rounds of swaps at most
    min_gain: float = 0.01   # a swap stays when it beats the set's score by this much (scores are 0 to 2)
    prescreen: int = 20      # > 0: candidates are first played once on the prescreen_targets heaviest targets,
    prescreen_targets: int = 2  # and only the best prescreen of them go on to the screen
    damaging: int = 12       # damaging moves tried one at a time: the estimate's best two of each type
    shortlist: int = 4       # sets kept per table row
    support_samples: int = 12  # 3v3 sub-battles with the member that judge a support set (0: no support step)
    support_gain: float = 0.02  # a support set stays when the sub-battles' mean value rises by this much
    item_gain: float = 0.02  # the team-level item check switches item when the sub-battles rise this much
    item_alts: int = 2       # other items whose best set a table row keeps, for the item check


BUDGET = Budget()


class Stopped(Exception):
    """stop() said so"""


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:20]


# ─── targets: what a split's sets are judged against ────────────────────────────

def split_fights(split):
    """(trainer, weight) for every boss of a split, every rival variant: what the table is judged against.
    A fight's variants share its weight, as in worth.fight_list"""
    names = [t for t, e in TRAINERS.items() if e["split"] == split and is_boss(t)]
    groups = {}
    for t in names:
        groups.setdefault(fight_name(t), []).append(t)
    return [(t, _weight(fight_name(t)) / len(groups[fight_name(t)])) for t in names]


def targets(fights, split):
    """[(weight, foe team, trainer items, terrain, key)], heaviest first, then highest level. A gauntlet split
    has one per boss (its whole team and items). From Maylene's split on, a chain: each boss's team in order,
    CHAIN Pokemon at a time (the last one alone when the team is odd), no trainer items, its fight's weight
    shared over the team by size. So a Choice lock, carried HP and boosts meet a second foe, the AI's
    replacement. The same target from two fights adds up"""
    gauntlet = split in GAUNTLET_SPLITS
    out = {}
    for trainer, weight in fights:
        entry = TRAINERS[trainer]
        terrain = entry.get("terrain", "plain")
        if gauntlet:
            groups = [(weight, entry["team"], list(entry.get("trainer_items", [])))]
        else:
            team = entry["team"]
            groups = [(weight * len(team[i:i + CHAIN]) / len(team), team[i:i + CHAIN], [])
                      for i in range(0, len(team), CHAIN)]
        for w, team, items in groups:
            key = _hash([team, items, terrain])
            if key in out:
                out[key] = (out[key][0] + w,) + out[key][1:]
            else:
                out[key] = (w, team, items, terrain, key)
    return sorted(out.values(), key=lambda t: (-t[0], -max(p["level"] for p in t[1]), t[4]))


# ─── the judge ──────────────────────────────────────────────────────────────────

def _clean(mon):
    return {k: mon.get(k) for k in _KEYS}


def _seed(key, repeat):
    return int(hashlib.sha256(f"{key}|{repeat}".encode()).hexdigest()[:7], 16)


def _battle(mon, target, iterations, seed):
    """One judge battle: mon alone against the target, my side played by MCTS. Its score, 0 to 2"""
    _, team, items, terrain, _ = target
    seed_all(seed)
    state = GameState(build_battle([_clean(mon)], team, items, terrain))
    for _ in range(MAX_DECISIONS):
        if state.is_terminal():
            break
        action = only_action(state)
        if action is None:
            root = Node(state)
            mcts_loop(root, state, max_iterations=iterations, terminal_iterations=10**9)
            action = max(root.children, key=lambda a: sum(n.visits for n in root.children[a]))
            _truncate_subtree(root, 0)
        state.step(action)
    arr = state.battle_array
    taken = 0.0
    for i in range(len(team)):
        base = (6 + i) * POK_LEN
        taken += 1.0 - max(0, int(arr[base + Pok.CURRENT_HP])) / max(1, int(arr[base + Pok.MAX_HP]))
    left = max(0, int(arr[Pok.CURRENT_HP])) / max(1, int(arr[Pok.MAX_HP]))
    return taken / len(team) + left


def judge_key(mon, tgts, budget, repeats):
    """A judgment's cache key: the Pokemon with its set, the targets, the budget that plays them"""
    return "set:" + _hash([JUDGE_VERSION, _clean(mon), [t[4] for t in tgts], budget.iterations, repeats])


def judge(mon, tgts, budget, cache, repeats=None, stop=None):
    """mon's weighted mean battle score over the targets, each played `repeats` times (Budget.repeats by
    default). Cached by content"""
    repeats = budget.repeats if repeats is None else repeats
    key = judge_key(mon, tgts, budget, repeats)
    if key in cache:
        return cache[key]
    total = weight = 0.0
    for target in tgts:
        for r in range(repeats):
            if stop is not None and stop():
                raise Stopped
            total += target[0] * _battle(mon, target, budget.iterations, _seed(target[4], r))
        weight += target[0] * repeats
    cache[key] = value = total / weight if weight else 0.0
    return value


# ─── sets and swaps ─────────────────────────────────────────────────────────────
# A set is (moves, item): the moves a sorted tuple of up to four names, the item a name or None

def as_set(moves, item):
    return tuple(sorted(dict.fromkeys(m for m in moves if m))), item or None


def _order(s):
    return s[0], s[1] or ""


def with_set(mon, s):
    return dict(mon, moves=list(s[0]), item=s[1])


def apply(s, package, ranks=None):
    """The sets a package makes from s: its moves in, the package's moves already there kept, and every way of
    dropping the others to make room (ranks: {move: keep priority}, then only the way that keeps the best
    ones). The package's item replaces s's. An `only` package is the whole move list"""
    moves, item = s
    new_item = package.item if package.item is not None else item
    if package.only:
        out = [(tuple(sorted(package.moves)), new_item)]
    else:
        add = tuple(m for m in package.moves if m not in moves)
        kept = tuple(m for m in moves if m in package.moves)
        others = [m for m in moves if m not in package.moves]
        room = 4 - len(kept) - len(add)
        if room < 0:
            return []
        if len(others) <= room:
            keeps = [tuple(others)]
        elif ranks is not None:
            keeps = [tuple(sorted(others, key=lambda m: (-ranks.get(m, 0.0), m))[:room])]
        else:
            keeps = list(combinations(others, room))
        out = [(tuple(sorted(kept + k + add)), new_item) for k in keeps]
    return [c for c in dict.fromkeys(out) if c != s and c[0]]


def _candidates(s, singles, packages, items, fill=()):
    """{set: swap} for every set one swap away: a single move in, another item (None: none), a package, and
    with a slot free any fill move in it. A swap says what made it, for the trial log: ("move", name),
    ("item", name), ("package", moves, item, abilities, only) or ("fill", name); the first swap that makes a
    set names it"""
    moves, item = s
    out = {}
    for m in singles:
        if m not in moves:
            for c in apply(s, Package((m,))):
                out.setdefault(c, ("move", m))
    for i in items:
        if i != item:
            out.setdefault((moves, i), ("item", i))
    for p in packages:
        for c in apply(s, p):
            out.setdefault(c, ("package", list(p.moves), p.item, list(p.abilities), p.only))
    if len(moves) < 4:
        for m in fill:
            if m not in moves:
                out.setdefault((tuple(sorted(moves + (m,))), item), ("fill", m))
    return {c: sw for c, sw in out.items() if _sensible(c)}


def _sensible(s):
    """A set the search may build: a Choice item locks its holder into one move, so a Choice set has no
    status move (Trick or a foe's Knock Off aren't worth losing the item for)"""
    return s[1] not in CHOICE or not any(is_status(m) for m in s[0])


# The move lists of the `only` packages (Fake Out + Last Resort): a set that is short on purpose
ONLY_SETS = tuple(tuple(sorted(p.moves)) for p in HAND if p.only)


def _full(s, size):
    """s has as many moves as a set can (size: min(4, the moves it can use)), or is an `only` package's. A
    Pokemon has no reason to fight with a free slot, and no moves at all is impossible"""
    return len(s[0]) >= size or s[0] in ONLY_SETS


def _no_luck(s):
    """s without the moves and item that leave a battle to luck (packages.lucky, LUCK_ITEMS)"""
    return as_set([m for m in s[0] if not lucky(m)], None if s[1] in LUCK_ITEMS else s[1])


def search(mon, start, singles, packages, items, tgts, budget, cache, stop=None, log=None, fill=()):
    """Swaps from start, round by round: every candidate (or the best Budget.prescreen of a cheaper first look,
    when set) is screened on the first Budget.screen targets once, the best Budget.keep are judged on all of
    them, and the best judged set stays when it beats the current one by Budget.min_gain. fill: the moves a
    free slot tries (packages.fill_moves, every move it can use), so a set has min(4, len(fill)) moves
    (`_full`): while the current one has a free slot, a round only tries sets with more moves and takes the
    best of them even with no gain, and only a full set becomes the best. Returns (best, full, screened):
    {set: score} of the full judgments and screens. log (a dict) gets "last": the last round's {candidate:
    swap}, "from": the set that round started from, "rounds": [(from, {candidate: swap})] of every round, and
    "quick": {set: score} of the prescreens"""
    size = min(4, len(fill))
    screen = tgts[:budget.screen]
    full = {start: judge(with_set(mon, start), tgts, budget, cache, stop=stop)}
    screened = {}
    best = start
    for _ in range(budget.rounds):
        grow = not _full(best, size)
        swaps = _candidates(best, singles, packages, items, fill)
        if grow:
            swaps = {c: sw for c, sw in swaps.items() if len(c[0]) > len(best[0])}
        if log is not None:
            log["last"], log["from"] = swaps, best
            log.setdefault("rounds", []).append((best, swaps))
        cands = [c for c in swaps if c not in full]
        if not cands and not grow:
            break
        if 0 < budget.prescreen < len(cands):
            first = tgts[:budget.prescreen_targets]
            quick = {c: judge(with_set(mon, c), first, budget, cache, repeats=1, stop=stop) for c in cands}
            cands = sorted(cands, key=lambda c: (-quick[c], _order(c)))[:budget.prescreen]
            if log is not None:
                log.setdefault("quick", {}).update(quick)
        for c in cands:
            if c not in screened:
                screened[c] = judge(with_set(mon, c), screen, budget, cache, repeats=1, stop=stop)
        for c in sorted(cands, key=lambda c: (-screened[c], _order(c)))[:budget.keep]:
            full[c] = judge(with_set(mon, c), tgts, budget, cache, stop=stop)
        if grow:
            grown = [c for c in swaps if c in full]
            if not grown:
                break
            best = max(grown, key=lambda c: (full[c], _order(c)))
            continue
        challenger = max((c for c in full if _full(c, size)), key=lambda c: (full[c], _order(c)))
        if full[challenger] <= full[best] + budget.min_gain:
            break
        best = challenger
    return best, full, screened


def part_worths(mon, best, full, screened, tgts, budget, cache, stop=None):
    """({move: worth}, item worth) of the best set: the share of its score lost when that move or item is
    swapped for its best replacement. The replacement is the best fully judged set that differs only there,
    else the best screened one (then judged), else the part left out. An item worth of None: no item"""
    base = full[best]
    moves, item = best
    seen = list(full) + [c for c in screened if c not in full]

    def lost(alts, fallback):
        judged = [c for c in alts if c in full]
        if judged:
            repl = max(judged, key=lambda c: (full[c], _order(c)))
        elif alts:
            repl = max(alts, key=lambda c: (screened[c], _order(c)))
        else:
            repl = fallback
        if not repl[0]:
            return 1.0
        if repl not in full:
            full[repl] = judge(with_set(mon, repl), tgts, budget, cache, stop=stop)
        return max(0.0, base - full[repl]) / base if base > 0 else 0.0
    move_worth = {}
    for m in moves:
        alts = [c for c in seen if c[1] == item and m not in c[0] and len(set(moves) - set(c[0])) == 1
                and len(c[0]) == len(moves)]
        move_worth[m] = lost(alts, (tuple(x for x in moves if x != m), item))
    item_worth = None
    if item is not None:
        item_worth = lost([c for c in seen if c[0] == moves and c[1] != item], (moves, None))
    return move_worth, item_worth


# ─── one member's set for a split ───────────────────────────────────────────────

def _damaging_shortlist(scores, n):
    """The estimate's best damaging moves: two of each type, best type first, n at most"""
    ranked = sorted(scores, key=lambda m: (-sum(scores[m]), m))
    per_type, out = {}, []
    for m in ranked:
        t = _move_row(m)[_MOVE_TYPE]
        if per_type.get(t, 0) < 2:
            per_type[t] = per_type.get(t, 0) + 1
            out.append(m)
    return out[:n]


# Held items that only work for some species ([pp] hold effects): not tried on the others
SPECIES_ITEMS = {
    "dialga_boost": ("Dialga",), "palkia_boost": ("Palkia",), "giratina_boost": ("Giratina", "Giratina_origin"),
    "pika_spatk_up": ("Pikachu",), "cubone_atk_up": ("Cubone", "Marowak"), "chansey_critrate_up": ("Chansey",),
    "farfetchd_critrate_up": ("Farfetchd",), "clamperl_spatk": ("Clamperl",), "clamperl_spdef": ("Clamperl",),
    "lati_special": ("Latias", "Latios"), "ditto_def_up": ("Ditto",), "ditto_speed_up": ("Ditto",),
}


def _for_species(item, species):
    return species in SPECIES_ITEMS.get(itemDB[item]["hold_effect"], (species,))


def candidate_parts(base, pool, items, foes, budget):
    """(singles, packages, item candidates) for a projected Pokemon: what its search tries"""
    scores = _scores(base, pool, foes)
    damaging = _damaging_shortlist(scores, budget.damaging)
    singles = single_moves(base["ability"], pool, damaging)
    packages = packages_for(base["ability"], pool, items)
    my_types = {moveDB[m]["type"] for m in damaging}
    foe_types = {moveDB[m]["type"] for f in foes for m in f["moves"] if m and m in moveDB}
    item_cands = [None] + sorted(i for i in items if _relevant(i, my_types, foe_types)
                                 and _for_species(i, base["name"]) and i not in LUCK_ITEMS)
    return singles, packages, item_cands


@lru_cache(maxsize=1)
def table():
    """DataBase/SetTable.json's rows, {} when it isn't built. Read once per process"""
    try:
        with open(TABLE_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("rows", {})
    except (OSError, ValueError):
        return {}


def row_key(species, ability, split):
    return f"{species}|{ability}|{split}"


def choose_set(mon, split, fights, items, budget=BUDGET, cache=None, stop=None, rows=None):
    """One party member's set for a later split, against these fights. Returns a dict: "mon" (projected,
    holding the set), "ranked" [(score, set)] best first, "move_worth", "item_worth", "pool" (its moves by
    then), "source" ("table" or "search"). rows: the table (default: DataBase/SetTable.json)"""
    cache = {} if cache is None else cache
    rows = table() if rows is None else rows
    foes = [p for t, _ in fights for p in TRAINERS[t]["team"]]
    base = project_pokemon(mon, split, foes)
    base.pop("move_worth", None)
    pool = move_pool(mon, base["name"], mon.get("level", 5), base["level"], split)
    usable = [m for m in pool if not lucky(m)]
    fill = fill_moves(usable)
    size = min(4, len(fill))
    tgts = targets(fights, split)
    start = _no_luck(as_set(base["moves"], mon.get("item") if mon.get("item") in items else None))
    row = rows.get(row_key(base["name"], base["ability"], split))
    pool_set = set(usable)
    shortlist = [as_set(e["moves"], e.get("item")) for e in row or ()
                 if all(m in pool_set for m in e["moves"]) and (not e.get("item") or e["item"] in items)]
    if shortlist:
        full = {c: judge(with_set(base, c), tgts, budget, cache, stop=stop)
                for c in dict.fromkeys(shortlist + [start])}
        screened = {}
        best = max([c for c in full if _full(c, size)] or full, key=lambda c: (full[c], _order(c)))
        if _rank(split) < _rank(RELEARNER_SPLIT):
            # Before the Move Relearner the table's pool has no current moves: try those in the best set
            table_pool = set(move_pool({"moves": []}, base["name"], 0, base["level"], split))
            extra = [m for m in mon["moves"] if m and m in pool_set and m not in table_pool]
            if extra:
                best, more, screened = search(base, best, extra, [], [], tgts, _one_round(budget), cache,
                                              stop, fill=fill)
                full.update(more)
        entry = next((e for e in row if as_set(e["moves"], e.get("item")) == best and "move_worth" in e), None)
        if entry:
            move_worth, item_worth = dict(entry["move_worth"]), entry.get("item_worth")
        else:
            # Not the row's best, so the row has no worths for it: judged with this member, as a search's
            move_worth, item_worth = part_worths(base, best, full, screened, tgts, budget, cache, stop)
        source = "table"
    else:
        singles, packages, item_cands = candidate_parts(base, usable, items, foes, budget)
        best, full, screened = search(base, start, singles, packages, item_cands, tgts, budget, cache, stop,
                                      fill=fill)
        move_worth, item_worth = part_worths(base, best, full, screened, tgts, budget, cache, stop)
        source = "search"
    whole = [c for c in full if _full(c, size)] or list(full)
    ranked = sorted(((full[c], c) for c in whole), key=lambda x: (-x[0], _order(x[1])))
    return {"mon": with_set(base, best), "ranked": ranked, "move_worth": move_worth, "item_worth": item_worth,
            "pool": pool, "source": source}


def table_set(mon, split, fights, items, _budget=None, _cache=None, _stop=None, rows=None):
    """choose_set without judge battles (worth with the network): the table row's best set by its score whose
    moves are all in the member's pool and whose item the run has, with the row's move worths. No row entry
    fits (an item the run lacks, a move it can't have yet): its projected moves, source "moves". Takes
    choose_set's arguments, so it can stand in for it"""
    rows = table() if rows is None else rows
    foes = [p for t, _ in fights for p in TRAINERS[t]["team"]]
    base = project_pokemon(mon, split, foes)
    base.pop("move_worth", None)
    pool = move_pool(mon, base["name"], mon.get("level", 5), base["level"], split)
    usable = {m for m in pool if not lucky(m)}
    row = rows.get(row_key(base["name"], base["ability"], split)) or ()
    fits = [e for e in row
            if all(m in usable for m in e["moves"]) and (not e.get("item") or e["item"] in items)]
    if fits:
        ranked = sorted(((e["score"], as_set(e["moves"], e.get("item"))) for e in fits),
                        key=lambda x: (-x[0], _order(x[1])))
        best = ranked[0][1]
        entry = next((e for e in fits if as_set(e["moves"], e.get("item")) == best and "move_worth" in e),
                     None)
        move_worth = dict(entry["move_worth"]) if entry else {m: None for m in best[0]}
        item_worth = entry.get("item_worth") if entry else None
        source = "table"
    else:
        best = _no_luck(as_set(base["moves"], mon.get("item") if mon.get("item") in items else None))
        ranked, move_worth, item_worth, source = [(0.0, best)], {m: None for m in best[0]}, None, "moves"
    return {"mon": with_set(base, best), "ranked": ranked, "move_worth": move_worth, "item_worth": item_worth,
            "pool": pool, "source": source}


def _one_round(budget):
    return replace(budget, rounds=1)


# ─── party level ────────────────────────────────────────────────────────────────

def share_items(chosen, copies):
    """Items with copies run out. Step by step, of the members still without a set, the one that would lose
    the most by not getting its best set still possible (against its best one with another item, or none)
    takes it. A member left with no judged set it can hold keeps its moves with no item. chosen: choose_set
    dicts, changed in place. Ties go by species name, so party order doesn't matter"""
    copies = dict(copies)
    left = set(range(len(chosen)))
    while left:
        claims = []
        for i in left:
            c = chosen[i]
            avail = [(sc, s) for sc, s in c["ranked"] if s[1] is None or copies.get(s[1], 0) > 0]
            if not avail:
                claims.append((float("inf"), c["mon"]["name"], i, None))
                continue
            score, s = avail[0]
            other = max((sc for sc, t in avail if t[1] != s[1]), default=0.0)
            claims.append((score - other, c["mon"]["name"], i, s))
        _, _, i, s = min(claims, key=lambda x: (-x[0], x[1], x[2]))
        if s is None:
            s = (as_set(chosen[i]["mon"]["moves"], None)[0], None)
        elif s[1] is not None:
            copies[s[1]] -= 1
        _take(chosen[i], s)
        left.remove(i)


def _take(c, s):
    current = as_set(c["mon"]["moves"], c["mon"].get("item"))
    if s == current:
        return
    if s[0] != current[0]:
        c["move_worth"] = {m: None for m in s[0]}
    if s[1] != current[1]:
        c["item_worth"] = None
    c["mon"] = with_set(c["mon"], s)


def main_fight(fights):
    """The split's heaviest fight (its variants' weights added), its first variant"""
    total = {}
    for t, w in fights:
        total[fight_name(t)] = total.get(fight_name(t), 0.0) + w
    name = max(total, key=lambda f: (total[f], f))
    return next(t for t, _ in fights if fight_name(t) == name)


class _SubBattles:
    """The main fight's sampled 3v3 sub-battles, the estimator's own (same samples, budget and cache), for the
    team-level checks: a set that stays costs nothing more when the estimator plays them"""

    def __init__(self, chosen, fights, cache, stop, samples, iterations, net=None):
        self.trainer = main_fight(fights)
        self.entry = TRAINERS[self.trainer]
        self.terrain = self.entry.get("terrain", "plain")
        self.cache, self.stop, self.iterations, self.net = cache, stop, iterations, net
        n = len(chosen)
        order = sorted(range(n), key=lambda i: chosen[i]["mon"]["name"])
        self.picks = [([order[i] for i in mine_idx], foe_idx)
                      for mine_idx, foe_idx in _samples(n, len(self.entry["team"]), self.trainer, samples)]

    def of(self, i, count):
        """The first count sub-battles member i is in"""
        return [(slots, f) for slots, f in self.picks if i in slots][:count]

    def mean(self, team, picks):
        """The mean value of these sub-battles played by team (party order)"""
        values = []
        for slots, foe_idx in picks:
            if self.stop is not None and self.stop():
                raise Stopped
            mine = [team[s] for s in slots]
            foes = [self.entry["team"][f] for f in foe_idx]
            key = _mini_key(mine, foes, self.terrain, self.iterations, net_tag(self.net))
            if key not in self.cache:
                self.cache[key] = _search_value(mine, foes, self.terrain, self.iterations, int(key[:7], 16),
                                                self.net)
            values.append(self.cache[key])
        return _mean(values)


def check_items(chosen, fights, copies, budget, cache, stop=None, samples=SAMPLES, iterations=ITERATIONS,
                net=None):
    """The team-level item check: a duel or a chain can't switch, so a Choice lock, a Focus Sash or Leftovers
    weigh differently in a real battle. For each member (by species name), its best judged set with another
    item that has a copy left replaces its set when the mean value of the main fight's sub-battles with it in
    them (Budget.support_samples of them) rises by Budget.item_gain. "item_check" records the comparison"""
    if budget.support_samples <= 0 or not chosen:
        return
    subs = _SubBattles(chosen, fights, cache, stop, samples, iterations, net)
    left = dict(copies)
    for c in chosen:
        if c["mon"].get("item"):
            left[c["mon"]["item"]] = left.get(c["mon"]["item"], 0) - 1
    for i in sorted(range(len(chosen)), key=lambda i: (chosen[i]["mon"]["name"], i)):
        c = chosen[i]
        current = as_set(c["mon"]["moves"], c["mon"].get("item"))
        alt = next((s for _, s in c["ranked"]
                    if s[1] != current[1] and (s[1] is None or left.get(s[1], 0) > 0)), None)
        if alt is None:
            continue
        picks = subs.of(i, budget.support_samples)
        team = [x["mon"] for x in chosen]
        base = subs.mean(team, picks)
        value = subs.mean(team[:i] + [with_set(c["mon"], alt)] + team[i + 1:], picks)
        c["item_check"] = {"from": current[1], "to": alt[1], "base": base, "alt": value}
        if value > base + budget.item_gain:
            if current[1]:
                left[current[1]] = left.get(current[1], 0) + 1
            if alt[1]:
                left[alt[1]] -= 1
            _take(c, alt)


def add_support(chosen, fights, items, budget, cache, stop=None, samples=SAMPLES, iterations=ITERATIONS,
                net=None):
    """Support sets, judged at team level: for each member (by species name), each support package it can run
    replaces its least worth moves, and the best one stays when the mean value of the main fight's sampled
    sub-battles with it in them rises by Budget.support_gain (_SubBattles)"""
    if budget.support_samples <= 0 or not chosen:
        return
    subs = _SubBattles(chosen, fights, cache, stop, samples, iterations, net)
    n = len(chosen)
    for i in sorted(range(n), key=lambda i: (chosen[i]["mon"]["name"], i)):
        c = chosen[i]
        current = as_set(c["mon"]["moves"], c["mon"].get("item"))
        ranks = {m: (w if w is not None else 0.0) for m, w in c["move_worth"].items()}
        cands = []
        for p in support_for(c["mon"]["ability"], c["pool"], items):
            cands += apply(current, p, ranks)
        cands = list(dict.fromkeys(cands))
        if not cands:
            continue
        mine_picks = subs.of(i, budget.support_samples)
        team = [x["mon"] for x in chosen]
        base = subs.mean(team, mine_picks)
        best, best_value = None, base + budget.support_gain
        for s in cands:
            value = subs.mean(team[:i] + [with_set(c["mon"], s)] + team[i + 1:], mine_picks)
            if value > best_value:
                best, best_value = s, value
        if best is not None:
            _take(c, best)
            c["support"] = [m for m in best[0] if m not in current[0]]


def project_sets(party, split, fights, budget=BUDGET, cache=None, stop=None, tick=None, rows=None,
                 samples=SAMPLES, iterations=ITERATIONS, net=None):
    """The party as it would be by a later split, each member with its set against the split's fights
    (worth.project's place, WORTH_PLAN.md Step 4b): "move_worth", "item_worth" and "set_source" say how it
    was chosen. tick() after each member. Raises Stopped when stop() says so. net (worth's): each set straight
    from the table (table_set), and the team checks' sub-battles searched with the network"""
    cache = {} if cache is None else cache
    items = item_pool(party, split)
    chosen = []
    for mon in party:
        if net is None:
            chosen.append(choose_set(mon, split, fights, items, budget, cache, stop, rows))
        else:
            chosen.append(table_set(mon, split, fights, items, rows=rows))
        if tick is not None:
            tick()
    share_items(chosen, items)
    check_items(chosen, fights, items, budget, cache, stop, samples, iterations, net)
    add_support(chosen, fights, items, budget, cache, stop, samples, iterations, net)
    out = []
    for c in chosen:
        mon = dict(c["mon"], move_worth=c["move_worth"], item_worth=c["item_worth"], set_source=c["source"])
        out.append(mon)
    return out
