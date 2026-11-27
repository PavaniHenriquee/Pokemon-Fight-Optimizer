"""Best party (docs/PARTY_PLAN.md Step 2): for the selected trainer, the six of the box to bring, who leads,
their held items, and their levels: the cap for the Gym Leader, the fewest for a clean win before it.

Plain Python plus the network, outside the hot path. Every estimate is the app's own: the network's read of
the battle's start, or a short search with its policy at the tree (as backend/main.py's _mcts_worker), on the
trainer's whole team with its items. In stages, each a cheaper estimate on a longer list (Steps 1 and 1b):
0. Prices: the box's worth, the whole box as the party (SearchEngine/worth.py), so a death costs what that
   member is worth to the rest of the run
1. Members: a box over KEEP keeps the KEEP with the most effect in this fight (worth's sub-battles)
2. Parties: every six of them at the level cap, each led by the one the read likes best, by the SHORT
   search; the best TOP again by the LONG search on SEEDS seeds, and the best GO_ON go on. Over WIDE_FROM
   members, a second list from the first WIDE_KEEP, the read's best READ_KEEP first
3. Leads: each of the six in front, by the SHORT search on SEEDS seeds, then the best party by the LONG one
4. Moves: the level-up moves offered on the way to the cap, the one that gains the most in place of one of
   the member's moves, one at a time while one gains MARGIN. The others are skipped, as the game allows
5. Items: from what the members hold, the change that gains the most, one at a time, from the bag and what
   the box holds (item_pool), one item per member and never more copies than there are
   A move or item change is kept only when the LONG search confirms the SHORT one's gain (_confirmed)
6. Levels: for the Gym Leader (and the last split, until it gets its own rules), everyone at the cap (your
   call, 2026-11-26). Before it, see below
7. Check: the pick and the current party by the LONG search on CHECK_SEEDS seeds. Then what the app asks
   about (_choices, Step 3d), each measured the same way: a move learned by choice that leaves the member
   needing more hits on one of the trainer's Pokemon, without it (_doubts), and each evolution, held off
   (_hold_off)
Each stage has its share of LIMIT (SHARES) and stops with the best it has when that runs out.

Before the split's Gym Leader (before_the_boss), a member that passes the cap can't fight the Gym Leader, so:
a member this fight's exp could take past the cap is kept back (safe_top), the parties are compared at their
own levels, a level-up never goes where the fight's exp could take it past the cap, and the levels are the
fewest that keep the wins and deaths within WIN_LINE and DEAD_LINE of the highest levels'. When that leaves
deaths or lost battles, a second pass brings the members kept back too, and its pick (with a warning) wins
only when it's that much better.

With logic (Step 3c, SearchEngine/matchups.py), duels guide the stages, and the searches still decide:
the member cut keeps each of the trainer's Pokemon's best answer, a party that leaves one unanswered is
dropped when TOP parties answer them all, COMBO_KEEP parties with a combo reach the LONG search, the lead
wins its duel with the trainer's first Pokemon when one can, and a move or item change can't lose a won duel.
The result says what each member beats, with or without logic.

A box member is a dict with backend/main.py's BoxEntry keys. A level-up evolves and fills an empty move slot
as the game does (leveled). The app asks before each evolution, with the held-off version beside it.
"""
import itertools
import json
import time
import numpy as np
from DataBase.loader import pkDB, moveDB, itemDB
from DataBase.support import team_lacks, trainer_lacks, NOT_IMPLEMENTED
from Models.idx_const import DEFAULT_WORTH
from NeuralNetwork.arena import seed_all
from NeuralNetwork.scenarios import TRAINERS, SPLITS, SPLIT_TOP, AVAILABILITY, _ENCOUNTERS, _LV
from SearchEngine.helper import prune_dominated, _truncate_subtree
from SearchEngine.matchups import Grid, Fighter, duel, foe_conditions, foes_of
from SearchEngine.models import GameState, Node, ACTION_ORDER, APP_PUCT_C, APP_PRIOR_EVEN
from SearchEngine.my_mcts import _select_expand, _select_expand_puct, _evaluate_leaf, _policy_leaf, _backprop
from SearchEngine.packages import LUCK_ITEMS, lucky
from SearchEngine.worth import worth, _fight_effects, _projected_ability, _KEYS, NET_ITERATIONS
from Utils.build import build_battle
from Utils.exp_tables import EXP_TABLE, MAX_LEVEL

LIMIT = 300.0  # seconds, the most the button ever takes (your call, 2026-11-25)
# Each stage's share of LIMIT. A stage gets its share of what's left, so time an early one saves goes on
SHARES = {"prices": 0.25, "members": 0.05, "parties": 0.25, "leads": 0.05, "moves": 0.1, "items": 0.1,
          "levels": 0.15, "check": 0.05}
KEEP = 12  # members kept for trying every party (Step 1b: as good as anything tried up to 30)
WIDE_KEEP = 18  # and for the second list, over WIDE_FROM members (Step 1b: +0.04 at 45)
WIDE_FROM = 30
READ_KEEP = 300  # parties the read hands on in the second list
TOP = 20  # parties of each list the SHORT search hands to the LONG one
GO_ON = 3  # parties that go on to the leads
SHORT = 200  # iterations
LONG = 1000
SEEDS = 4
ITEM_SEEDS = 2
MOVE_SEEDS = 2
CHECK_SEEDS = 8
SCREEN_PER_MEMBER = 30  # sub-battles per member in the member screen
MARGIN = 0.005  # a move or item change has to gain this much
CONFIRM = 3  # the best move or item changes by the SHORT search that the LONG one checks (Step 3: noise)
COMBO_KEEP = 5  # with the logic, parties with a combo that go to the LONG search however the SHORT one ranks
# Before the Gym Leader, the levels taken back keep the LONG search's wins within WIN_LINE and its deaths in a
# win within DEAD_LINE of the highest levels'. Relative, since the estimate expects more deaths than happen
# (Step 3 again: 0.05 to 0.6 in a win for picks whose battles were 97% clean wins)
WIN_LINE = 0.01
DEAD_LINE = 0.1
TRAINER_EXP = 150  # a trainer battle's exp, x150/100 (Engine/experience.py grant_exp)
PRUNE_EVERY = 500  # as mcts_loop, which Steps 1 and 1b measured the searches with
SEED = 7_600_000  # every estimate's seeds: SEED, SEED + 1, ..., the same for every party
_BATTLE_KEYS = _KEYS + ("worth",)


# ─── members ────────────────────────────────────────────────────────────────────

def _level_evolution(species, gender, level):
    """What a level-up at this level evolves the species into: its level evolution, when there's exactly one
    for this gender (Tyrogue's three, Nincada's two and a female Burmy's three wait). None: it doesn't"""
    names = []
    for evo in _ENCOUNTERS["evolutions"].get(species, ()):
        m = _LV.match(evo["how"])
        if m and m[1] in (None, gender) and int(m[2]) <= level:
            names.append(evo["name"])
    return names[0] if len(names) == 1 else None


def leveled(mon, level, hold=None, seen=None):
    """(mon leveled up one level at a time to level, the level-up moves offered on the way as (level, move)).
    Each level-up evolves it as the game does (_level_evolution) unless it holds an Everstone, with its
    ability's slot kept, and its exp starts the new level. An offered move fills an empty slot, as the game
    does; with four moves known it's only offered (_teach decides). hold: (species, level), that species's
    evolution is cancelled up to that level, as the player can. seen: a list the evolutions are added to, as
    (level, from, into)"""
    species, gender, ability = mon["name"], mon.get("gender"), mon["ability"]
    moves = [m for m in mon["moves"] if m]
    offers = []
    for lv in range(mon["level"] + 1, level + 1):
        evolved = None if mon.get("item") == "Everstone" else _level_evolution(species, gender, lv)
        if hold is not None and species == hold[0] and lv <= hold[1]:
            evolved = None
        if evolved:
            if seen is not None:
                seen.append((lv, species, evolved))
            ability = _projected_ability(ability, species, evolved)
            species = evolved
            if pkDB[species].get("genderless"):
                gender = None
            else:
                gender = AVAILABILITY["single_gender"].get(species, gender)
        for at, move in pkDB[species]["learnset"]:
            if at == lv and move in moveDB and move not in moves and all(move != m for _, m in offers):
                offers.append((lv, move))
                if len(moves) < 4:
                    moves.append(move)
    out = dict(mon, name=species, gender=gender, ability=ability, level=level, moves=moves)
    if level != mon["level"] and mon.get("exp") is not None:
        out["exp"] = int(EXP_TABLE[pkDB[species]["growth"], level])
    return out, offers


def evolutions(mon, level, hold=None):
    """[(level, from, into)]: the evolutions leveled makes on the way to level"""
    seen = []
    leveled(mon, level, hold, seen)
    return seen


def members_of(box, cap):
    """(members, left_out): the living members at or under the cap whose moves, ability and item the engine
    runs, and the others but the dead as {"id", "name", "why"}"""
    members, left_out = [], []
    for mon in box:
        if mon.get("dead"):
            continue
        lacks = team_lacks([mon])
        if mon["level"] > cap:
            left_out.append({"id": mon.get("id"), "name": mon["name"], "why": f"over the level cap ({cap})"})
        elif lacks:
            left_out.append({"id": mon.get("id"), "name": mon["name"],
                             "why": "not supported yet: " + ", ".join(lacks)})
        else:
            members.append(mon)
    return members, left_out


def teachable(move):
    """A level-up move the picker may teach: one the engine runs that doesn't leave the battle to luck
    (packages.lucky, as the sets)"""
    return move in moveDB and move not in NOT_IMPLEMENTED and not lucky(move)


def holdable(item):
    """An item the picker hands out: one the engine knows, that does something held, and that doesn't leave
    the battle to luck (packages.LUCK_ITEMS, as the sets)"""
    return item in itemDB and itemDB[item]["hold_effect"] != "none" and item not in LUCK_ITEMS


def item_pool(bag, box):
    """{item: copies}: the bag's holdable items, and at least as many as the box's Pokemon hold (the bag
    counts the held ones too, but may not be kept up to date)"""
    copies = {item: n for item, n in bag.items() if n > 0 and holdable(item)}
    for mon in box:
        item = mon.get("item")
        if item and holdable(item):
            copies[item] = max(copies.get(item, 0), sum(1 for m in box if m.get("item") == item))
    return copies


def before_the_boss(trainer):
    """A fight before its split's Gym Leader, who sets the level cap: a member that passes the cap there can't
    fight the Gym Leader. The last split (the Elite Four, the Champion) keeps the Gym Leader's rules until it
    gets its own (your call, 2026-11-26)"""
    return TRAINERS[trainer]["split"] != SPLITS[-1] and not trainer.startswith("Gym Leader")


def fight_exp(trainer):
    """The most exp one member can take in a fight with trainer: every foe beaten by it alone (Engine/
    experience.py grant_exp: base exp * level // 7, then the trainer battle's x150/100). A Lucky Egg isn't
    counted (your call, 2026-11-26)"""
    return sum(pkDB[f["name"]]["base exp"] * f["level"] // 7 * TRAINER_EXP // 100
               for f in TRAINERS[trainer]["team"])


def _most_exp(mon, level):
    """Its exp at level: its own at its own level when known, else the most it could be, one short of the
    next level (your call, 2026-11-26), also at a level it's raised to"""
    if level == mon["level"] and mon.get("exp") is not None:
        return mon["exp"]
    return int(EXP_TABLE[pkDB[mon["name"]]["growth"], min(MAX_LEVEL, level + 1)]) - 1


def safe_top(mon, cap, gain):
    """The highest level, from its own up to the cap, where gain more exp can't take it past the cap. None:
    even as it is, it could"""
    limit = int(EXP_TABLE[pkDB[mon["name"]]["growth"], min(MAX_LEVEL, cap + 1)])
    if _most_exp(mon, mon["level"]) + gain >= limit:
        return None
    level = mon["level"]
    while level < cap and _most_exp(mon, level + 1) + gain < limit:
        level += 1
    return level


def _near(out, ref):
    """(value, win, dead) out wins and loses members about as ref does: WIN_LINE, DEAD_LINE"""
    return out[1] >= ref[1] - WIN_LINE and out[2] <= ref[2] + DEAD_LINE


def _flawless(out):
    """(value, win, dead) leaves nothing to win back: every battle won, no death"""
    return _near(out, (1.0, 1.0, 0.0))


class _Builder:
    """Party dicts from member indices, {index: level}, {index: item} and the moves learned by choice
    ({index: {slot: (move, the level that teaches it)}}), with the prices"""

    def __init__(self, members, prices):
        self.members, self.prices = members, prices
        self._leveled = {}

    def leveled(self, i, level, hold=None):
        """leveled's (member i at level, the moves offered on the way), cached"""
        if (i, level, hold) not in self._leveled:
            self._leveled[(i, level, hold)] = leveled(self.members[i], level, hold)
        return self._leveled[(i, level, hold)]

    def party(self, order, levels, items, taught=None, holds=None):
        """The party in order, the first one leading. taught: _teach's, each move once its level is reached.
        holds: {index: leveled's hold}"""
        out = []
        for i in order:
            hold = (holds or {}).get(i)
            mon = dict(self.leveled(i, levels[i], hold)[0], item=items[i], worth=self.prices[i])
            if taught and i in taught:
                moves = list(mon["moves"])
                for k, (move, at) in taught[i].items():
                    if at <= levels[i] and k < len(moves):
                        moves[k] = move
                mon["moves"] = moves
            out.append(mon)
        return out


class _Logic:
    """The duels the stages use with logic on: a Grid of the members at the levels the parties are compared
    at, and the foes each Pokemon dict beats, for the guard"""

    def __init__(self, build, everyone, levels, items, trainer):
        self.trainer = trainer
        self.pos = {i: k for k, i in enumerate(everyone)}
        self.grid = Grid(build.party(everyone, levels, items), trainer)
        self.n_foes = len(self.grid.foes)
        self._won = {}

    def answered(self, comp):
        """How many of the trainer's Pokemon the members in comp beat, their combos included"""
        return self.grid.answered([self.pos[i] for i in comp])

    def has_combo(self, comp):
        """Whether one of comp's combos wins a duel its members lose without it"""
        return bool(self.grid.combo_help([self.pos[i] for i in comp]))

    def answers(self, order):
        """Each foe's best answer in order (the best duel against it) when it wins, once each"""
        out = []
        for j in range(self.n_foes):
            best = max(order, key=lambda i, j=j: self.grid.duels(self.pos[i])[j].score)
            if self.grid.duels(self.pos[best])[j].wins and best not in out:
                out.append(best)
        return out

    def wins_the_lead(self, i):
        """Whether member i wins its duel with the trainer's first Pokemon"""
        return self.grid.duels(self.pos[i])[0].wins

    def won(self, mon):
        """The foes a Pokemon dict beats in a plain duel, cached"""
        key = json.dumps([mon.get(k) for k in _BATTLE_KEYS])
        if key not in self._won:
            me = Fighter(mon)
            conds = foe_conditions(self.trainer)
            self._won[key] = frozenset(j for j, (foe, c) in enumerate(zip(self.grid.foes, conds))
                                       if duel(me, foe, c).wins)
        return self._won[key]

    def keeps(self, before, after):
        """Whether every member of the party after a change still beats what it beat before"""
        return all(self.won(a) >= self.won(b) for b, a in zip(before, after))


def explain(party, trainer):
    """For best_party's result: ([{"beats", "first"}] per member, [{"name", "by", "helps"}] the combos that
    win a duel). beats: the names of the trainer's Pokemon it wins its duel against (its party's combos
    included), first: the ones it moves first against. by and helps are indices into party"""
    grid = Grid(party, trainer)
    everyone = list(range(len(party)))
    names = [f.mon["name"] for f in grid.foes]
    beaten = grid.beaten(everyone)
    out = [{"beats": [names[j] for j, wins in beaten.items() if any(m == i for m, _ in wins)],
            "first": [names[j] for j, d in enumerate(grid.duels(i)) if d.first == 1.0]} for i in everyone]
    combos = [{"name": name, "by": [i for i in everyone if any(c == name for c, _ in grid.combos[i])],
               "helps": helped} for name, helped in grid.combo_help(everyone).items()]
    return out, combos


# ─── estimates ──────────────────────────────────────────────────────────────────

def _first_move(root):
    """(value, win, dead) of the root's most visited move. Win and dead are its battles' shares: dead in a
    win, as the app shows it"""
    stats = root.stats
    if stats is None:  # nothing to decide
        return (root.total_value / max(1, root.visits), root.wins / max(1, root.visits),
                root.dead / max(1, root.wins))
    best = int(np.argmax(stats[:, 0]))
    nodes = root.children.get(ACTION_ORDER[best], [])
    visits = sum(n.visits for n in nodes)
    wins = sum(n.wins for n in nodes)
    return (float(stats[best, 1] / stats[best, 0]), wins / max(1, visits),
            sum(n.dead for n in nodes) / max(1, wins))


def app_search(state, net, iterations, seed):
    """(value, win, dead) of the most visited first move after an iterations-long search as the app's
    (backend/main.py _mcts_worker: the policy at the tree when the network has one, its values at the
    leaves), pruned every PRUNE_EVERY as mcts_loop"""
    seed_all(seed)
    root = Node(state)
    policy = net.policy is not None
    for i in range(iterations):
        path_state = state.clone()
        if policy:
            path_state, path, actions = _select_expand_puct(path_state, root, APP_PUCT_C, APP_PRIOR_EVEN)
            value, win, dead = _policy_leaf(path_state, net, path[-1])
        else:
            path_state, path, actions = _select_expand(path_state, root)
            value, win, dead = _evaluate_leaf(path_state, net)
        _backprop(path, actions, value, win, dead)
        if i % PRUNE_EVERY == 0 and i > 0:
            prune_dominated(root)
    out = _first_move(root)
    _truncate_subtree(root, 0)
    return tuple(float(x) for x in out)


class Fight:
    """The app's estimates of a party (Pokemon dicts, the first one leading) against the trainer's whole team
    with its items and terrain, cached by party. A test hands best_party a stand-in with the same methods"""

    def __init__(self, trainer, net, seed=SEED):
        entry = TRAINERS[trainer]
        self.trainer, self.net, self.seed = trainer, net, seed
        self.foes, self.items = entry["team"], entry.get("trainer_items", [])
        self.terrain = entry.get("terrain", "plain")
        self.memo = {}

    def _state(self, party):
        return GameState(build_battle([{k: m.get(k) for k in _BATTLE_KEYS} for m in party], self.foes,
                                      self.items, self.terrain))

    @staticmethod
    def _key(party):
        return json.dumps([[m.get(k) for k in _BATTLE_KEYS] for m in party])

    def read(self, party):
        """The network's value of the battle's start"""
        key = (self._key(party), "read")
        if key not in self.memo:
            self.memo[key] = float(self.net.leaf_value(self._state(party).battle_array)[0])
        return self.memo[key]

    def outcome(self, party, iterations, seeds):
        """(value, win, dead): app_search's, the mean over the first seeds"""
        key = self._key(party)
        runs = []
        for s in range(seeds):
            if (key, iterations, s) not in self.memo:
                self.memo[(key, iterations, s)] = app_search(self._state(party), self.net, iterations,
                                                             self.seed + s)
            runs.append(self.memo[(key, iterations, s)])
        return tuple(float(np.mean(x)) for x in zip(*runs))

    def search(self, party, iterations, seeds):
        """outcome's value"""
        return self.outcome(party, iterations, seeds)[0]

    def effects(self, team, per_member, stop, cache, iterations=NET_ITERATIONS):
        """Each member's effect in this fight, as worth measures one fight (_fight_effects, its network
        search), None when stop() said so. cache: worth's sub-battle cache"""
        out = _fight_effects(team, self.trainer, per_member * len(team), iterations, cache, stop,
                             lambda: None, self.net)
        return None if out is None else out[0]


# ─── the stages ─────────────────────────────────────────────────────────────────

class _Stopped(Exception):
    """stop() said so"""


class _Clock:
    """The stages' time: each one gets its share (SHARES) of what's left of the limit"""

    def __init__(self, limit, stop, now, progress):
        self.now, self.stop, self.progress = now, stop, progress
        self.end = now() + limit
        self.name, self.t, self.stage_end = None, now(), self.end
        self.stopped, self.seconds = [], {}

    def start(self, name):
        """A stage begins"""
        t = self.now()
        if self.name is not None:  # a second pass adds to the first's
            self.seconds[self.name] = self.seconds.get(self.name, 0.0) + t - self.t
        names = list(SHARES)
        share = SHARES[name] / sum(SHARES[n] for n in names[names.index(name):])
        self.name, self.t, self.stage_end = name, t, t + share * max(0.0, self.end - t)
        self.tick(0, 0)

    def tick(self, done, total):
        """Progress within the stage"""
        if self.progress is not None:
            self.progress(self.name, done, total)

    def over(self):
        """Whether the stage's time ran out. stop() saying so raises _Stopped"""
        if self.stop is not None and self.stop():
            raise _Stopped
        if self.now() >= self.stage_end:
            if self.name not in self.stopped:
                self.stopped.append(self.name)
            return True
        return False

    def finish(self):
        """The last stage ends"""
        self.seconds[self.name] = self.seconds.get(self.name, 0.0) + self.now() - self.t


def _best(items, score, clock, keep):
    """The keep best (value, result) of score(item) over items, best first. Once the stage's time runs out
    the rest aren't scored (the first one always is)"""
    scored = []
    for item in items:
        if scored and clock.over():
            break
        scored.append(score(item))
    scored.sort(key=lambda t: -t[0])
    return scored[:keep]


def _leads(order):
    """order with each member in front, the others as they were, order itself first"""
    return [[order[k]] + [j for j in order if j != order[k]] for k in range(len(order))]


def _prices(members, trainer, starter, player, net, cache, clock):
    """(prices, how): the box's worth, or DEFAULT_WORTH for everyone when its time ran out"""
    out = worth(members, trainer, starter, player, cache=cache, progress=clock.tick, stop=clock.over, net=net,
                iterations=NET_ITERATIONS)
    if out is None:
        return [DEFAULT_WORTH] * len(members), "default"
    return list(out[0]), "box"


def _screen(fight, build, order, levels, items, cache, clock, logic=None):
    """order by effect in this fight, the most first (by level when the screen's time ran out). With logic,
    each foe's best answer goes in front, so the cut keeps it"""
    effects = fight.effects(build.party(order, levels, items), SCREEN_PER_MEMBER, clock.over, cache)
    if effects is None:
        ranked = sorted(order, key=lambda i: -build.members[i]["level"])
    else:
        ranked = [i for _, i in sorted(zip(effects, order), key=lambda t: -t[0])]
    if logic is not None:
        answers = logic.answers(ranked)
        if len(answers) <= KEEP:
            ranked = answers + [i for i in ranked if i not in answers]
    return ranked


def _complete(comps, logic):
    """comps that answer every foe (logic.answered), when at least TOP do; else comps as they are"""
    comps = list(comps)
    if logic is None:
        return comps
    every = [c for c in comps if logic.answered(c) == logic.n_foes]
    return every if len(every) >= TOP else comps


def _parties(fight, build, order, levels, items, clock, logic=None):
    """The best GO_ON parties of six (fewer when the box has fewer), as orders. With logic, the parties that
    leave a foe unanswered are dropped first (_complete), and the COMBO_KEEP that answer most with a combo
    reach the LONG search too"""
    size = min(6, len(order))

    def party(o):
        return build.party(o, levels, items)

    def led(comp):  # led by the one the read likes best
        return max(_leads(list(comp)), key=lambda o: fight.read(party(o)))

    def short(comp):
        o = led(comp)
        return fight.search(party(o), SHORT, 1), o

    first = _complete(itertools.combinations(order[:KEEP], size), logic)
    lists = [_best(first, short, clock, TOP)]
    if len(order) > WIDE_FROM:
        wide = _complete(itertools.combinations(order[:WIDE_KEEP], size), logic)
        comps = _best(wide, lambda c: (fight.read(party(c)), c), clock, READ_KEEP)
        lists.append(_best([c for _, c in comps], short, clock, TOP))
    shortlist = {}
    for _, o in itertools.chain(*lists):
        shortlist.setdefault(frozenset(o), o)
    if logic is not None:
        combos = sorted((c for c in first if logic.has_combo(c)), key=lambda c: -logic.answered(c))
        for comp in combos[:COMBO_KEEP]:
            shortlist.setdefault(frozenset(comp), led(comp))
    return [o for _, o in _best(list(shortlist.values()), lambda o: (fight.search(party(o), LONG, SEEDS), o),
                                clock, GO_ON)]


def _lead(fight, build, orders, levels, items, clock, logic=None):
    """The best of the parties, each with its best lead. With logic, the leads are the members that win their
    duel with the trainer's first Pokemon, when one does"""
    def party(o):
        return build.party(o, levels, items)

    def leads(o):
        out = _leads(o)
        if logic is not None:
            out = [r for r in out if logic.wins_the_lead(r[0])] or out
        return out

    led = [_best(leads(o), lambda r: (fight.search(party(r), SHORT, SEEDS), r), clock, 1)[0][1]
           for o in orders]
    return _best(led, lambda o: (fight.search(party(o), LONG, SEEDS), o), clock, 1)[0][1]


def _confirmed(tries, apply, now, short, long, clock, allowed=None):
    """The change (one of tries) to keep, or None: of the CONFIRM best by short(apply(change)) that gain
    MARGIN over short(now), the best by long that gains MARGIN over long(now) too. A short search's best of
    many can gain by noise alone. allowed(change): the logic's guard"""
    if allowed is not None:
        tries = [t for t in tries if allowed(t)]
    base = short(now)
    shortlist = [t for v, t in _best(tries, lambda t: (short(apply(t)), t), clock, CONFIRM)
                 if v >= base + MARGIN]
    if not shortlist:
        return None
    value, best = _best(shortlist, lambda t: (long(apply(t)), t), clock, 1)[0]
    return best if value >= long(now) + MARGIN else None


def _teach(fight, build, order, levels, items, clock, logic=None):
    """_Builder's taught ({index: {slot: (move, level)}}): at levels, the offered move (teachable) that gains
    the most in place of one of the member's moves, one at a time while one gains MARGIN. The others are
    skipped, as the game lets one decline"""
    taught = {}

    def value(t):
        return fight.search(build.party(order, levels, items, t), SHORT, MOVE_SEEDS)

    def teach(t, i, k, move, at):
        return {**t, i: {**t.get(i, {}), k: (move, at)}}

    def confirm(t):
        return fight.search(build.party(order, levels, items, t), LONG, SEEDS)

    for _ in range(4 * len(order)):
        known = {i: mon["moves"] for i, mon in zip(order, build.party(order, levels, items, taught))}
        tries = [(i, k, move, at) for i in order for at, move in build.leveled(i, levels[i])[1]
                 if move not in known[i] and teachable(move) for k in range(len(known[i]))]
        allowed = None
        if logic is not None:
            before = build.party(order, levels, items, taught)
            allowed = (lambda t, now=taught, before=before:
                       logic.keeps(before, build.party(order, levels, items, teach(now, *t))))
        best = _confirmed(tries, lambda t, now=taught: teach(now, *t), taught, value, confirm, clock, allowed)
        if best is None:
            break
        taught = teach(taught, *best)
        if clock.over():
            break
    return taught


def _hand_out(fight, build, order, levels, own, taught, pool, clock, logic=None):
    """{index: item} for the party: from what each holds, the change that gains the most, one at a time"""
    held = {i: own[i] for i in order}

    def value(h):
        return fight.search(build.party(order, levels, h, taught), SHORT, ITEM_SEEDS)

    def confirm(h):
        return fight.search(build.party(order, levels, h, taught), LONG, SEEDS)

    for _ in range(2 * len(order)):
        tries = [(i, item) for i in order for item, n in pool.items()
                 if item != held[i] and sum(1 for j in order if j != i and held[j] == item) < n]
        allowed = None
        if logic is not None:
            before = build.party(order, levels, held, taught)
            allowed = (lambda t, before=before:
                       logic.keeps(before, build.party(order, levels, {**held, t[0]: t[1]}, taught)))
        best = _confirmed(tries, lambda t: {**held, t[0]: t[1]}, held, value, confirm, clock, allowed)
        if best is None:
            break
        i, item = best
        held[i] = item
        if clock.over():
            break
    return held


def _take_back(fight, build, order, levels, items, taught, clock):
    """{index: level} before the Gym Leader: from levels (the safe tops), the level-up taken back that loses
    least, while the wins and deaths stay near the start's (_near), down to the member's own level, where a
    move learned by choice is skipped below its level. A member's step starts at all of its level-ups and
    halves each time no step passes"""
    levels = dict(levels)

    def outcome(lv):
        return fight.outcome(build.party(order, lv, items, taught), LONG, SEEDS)

    start = outcome(levels)
    floor = {i: build.members[i]["level"] for i in order}

    def score(t):
        out = outcome({**levels, t[0]: t[1]})
        ok = _near(out, start)
        return out[0] + (0.0 if ok else -2.0), (t, ok)

    steps = {i: levels[i] - floor[i] for i in order}
    while any(s > 0 for s in steps.values()):
        tries = [(i, levels[i] - s) for i, s in steps.items() if s > 0]
        (i, level), ok = _best(tries, score, clock, 1)[0][1]
        if ok:
            levels[i] = level
            steps[i] = min(steps[i], level - floor[i])
        else:
            steps = {i: s // 2 for i, s in steps.items()}
        if clock.over():
            break
    return levels


def _doubts(build, order, levels, items, taught, trainer):
    """{(index, slot): the trainer's Pokemon names}: the moves learned by choice that leave the member needing
    more hits to knock one of them out (the duels' my_turns) than with the move it replaces"""
    foes, conds = foes_of(trainer), foe_conditions(trainer)
    out = {}
    for i in order:
        for k, (_, at) in taught.get(i, {}).items():
            if at > levels[i]:
                continue
            without = {**taught, i: {s: t for s, t in taught[i].items() if s != k}}
            after = Fighter(build.party([i], levels, items, taught)[0])
            before = Fighter(build.party([i], levels, items, without)[0])
            names = []
            for foe, c in zip(foes, conds):
                worse = duel(after, foe, c).my_turns > duel(before, foe, c).my_turns
                if worse and foe.mon["name"] not in names:
                    names.append(foe.mon["name"])
            if names:
                out[(i, k)] = names
    return out


def _held(fight, build, order, levels, items, taught, i, hold, wait, clock):
    """(taught, outcome or None) with member i held off by hold (leveled's): its moves learned by choice where
    the held path offers them too, then the moves in wait it's offered, one at a time while one gains
    (_confirmed, for this member alone)"""
    holds = {i: hold}
    base, offers = build.leveled(i, levels[i], hold)
    where = {m: lv for lv, m in offers}
    now = {**taught, i: {k: (m, where[m]) for k, (m, _) in taught.get(i, {}).items()
                         if m in where and m not in base["moves"]}}

    def party(t):
        return build.party(order, levels, items, t, holds)

    def short(t):
        return fight.search(party(t), SHORT, MOVE_SEEDS)

    def long(t):
        return fight.search(party(t), LONG, SEEDS)

    def teach(t, change):
        return {**t, i: {**t[i], change[0]: (change[1], where[change[1]])}}

    for _ in range(4):
        known = party(now)[order.index(i)]["moves"]
        tries = [(k, m) for m in wait if m in where and m not in known for k in range(len(known))]
        if not tries or clock.over():
            break
        best = _confirmed(tries, lambda c, t=now: teach(t, c), now, short, long, clock)
        if best is None:
            break
        now = teach(now, best)
    return now, None if clock.over() else fight.outcome(party(now), LONG, CHECK_SEEDS)


def _hold_off(fight, build, order, levels, items, taught, i, evo, clock):
    """Member i's evolution evo ((level, from, into), evolutions') held off: {"hold" (leveled's), "for" (the
    moves it waits for and learns), "taught", "outcome"}. The unevolved form's teachable moves by its level
    that the evolved path doesn't offer are what it may wait for: each wait for one is tried (it evolves at
    the next level-up, still at or under its level), and so is not evolving at all. The best by the outcome"""
    at, species, _ = evo
    level = levels[i]
    evolved = {m for _, m in build.leveled(i, level)[1]}
    wait = {m: lv for lv, m in build.leveled(i, level, (species, level))[1]
            if lv >= at and m not in evolved and teachable(m)}
    best, top = None, float("-inf")
    for until in sorted({lv for lv in wait.values() if lv < level} | {level}):
        if best is not None and clock.over():
            break
        now, out = _held(fight, build, order, levels, items, taught, i, (species, until), list(wait), clock)
        moves = build.party([i], levels, items, now, {i: (species, until)})[0]["moves"]
        value = float("-inf") if out is None else out[0]
        if best is None or value > top:
            best = {"hold": (species, until), "for": [m for m in wait if m in moves], "taught": now,
                    "outcome": out}
            top = value
    return best


def _choices(fight, build, pick, trainer, clock):
    """(doubts, holds): what the app asks about, each measured alone with the rest of the pick as it is, until
    the time runs out. doubts: {(index, slot): (_doubts' names, the outcome without that move or None)}.
    holds: {(index, the level it evolves at): _hold_off's}"""
    order, levels, items, taught = pick["order"], pick["levels"], pick["items"], pick["taught"]
    doubts = {}
    for (i, k), names in _doubts(build, order, levels, items, taught, trainer).items():
        without = {**taught, i: {s: t for s, t in taught[i].items() if s != k}}
        out = None if clock.over() else fight.outcome(build.party(order, levels, items, without), LONG,
                                                      CHECK_SEEDS)
        doubts[(i, k)] = (names, out)
    holds = {(i, evo[0]): _hold_off(fight, build, order, levels, items, taught, i, evo, clock)
             for i in order for evo in evolutions(build.members[i], levels[i])}
    return doubts, holds


def _odds(out):
    """An outcome as {"value", "win", "dead"}, None for None"""
    return None if out is None else dict(zip(("value", "win", "dead"), out))


def _learns(old, mon, offers):
    """(learns, skips) for the result: the moves mon knows that old doesn't, each with the level that teaches
    it and the move it replaces (None: an empty slot), and the moves offered on the way it doesn't learn"""
    offered = {m: lv for lv, m in offers}
    learns = [{"move": m, "at": offered.get(m), "replaces": old[k] if k < len(old) else None, "doubt": [],
               "without": None} for k, m in enumerate(mon["moves"]) if m not in old]
    return learns, [m for m in offered if m not in mon["moves"]]


def _mark(learns, i, taught, doubts):
    """Sets "doubt" and "without" in member i's learns for each of _choices' doubts"""
    for (j, k), (names, without) in doubts.items():
        for x in learns:
            if j == i and x["move"] == taught[i][k][0]:
                x.update(doubt=names, without=_odds(without))


def _held_off(build, i, levels, items, old, held):
    """_hold_off's for the result, None for None"""
    if held is None:
        return None
    hold = held["hold"]
    mon = build.party([i], levels, items, held["taught"], {i: hold})[0]
    learns, skips = _learns(old, mon, build.leveled(i, levels[i], hold)[1])
    later = [at for at, species, _ in evolutions(build.members[i], levels[i], hold) if species == hold[0]]
    return {"until": hold[1], "evolves_at": later[0] if later else None, "for": held["for"],
            "name": mon["name"], "ability": mon["ability"], "gender": mon.get("gender"), "exp": mon.get("exp"),
            "moves": mon["moves"], "learns": learns, "skips": skips, "odds": _odds(held["outcome"])}


def _suggestion(build, order, levels, items, taught, trainer, choices=None):
    """(best_party's "party": each member as it would be, what changed and what it beats, its "combos").
    choices: _choices'"""
    doubts, holds = choices or ({}, {})
    out = []
    party = build.party(order, levels, items, taught)
    why, combos = explain(party, trainer)
    for i, mon, reason in zip(order, party, why):
        was = build.members[i]
        old = [m for m in was["moves"] if m]
        learns, skips = _learns(old, mon, build.leveled(i, levels[i])[1])
        _mark(learns, i, taught, doubts)
        evolves = [{"at": at, "from": a, "into": b,
                    "held_off": _held_off(build, i, levels, items, old, holds.get((i, at)))}
                   for at, a, b in evolutions(was, levels[i])]
        out.append({"id": was.get("id"), "name": mon["name"], "level": mon["level"], "item": mon["item"],
                    "ability": mon["ability"], "gender": mon.get("gender"), "exp": mon.get("exp"),
                    "moves": mon["moves"], "worth": mon["worth"], "learns": learns, "skips": skips,
                    "evolves": evolves,
                    "was": {"name": was["name"], "level": was["level"], "item": was.get("item"),
                            "moves": old}, **reason})
    ids = [build.members[i].get("id") for i in order]
    return out, [dict(c, by=[ids[k] for k in c["by"]], helps=[ids[k] for k in c["helps"]]) for c in combos]


def _current_party(current, members, prices):
    """The current party's dicts with the box's prices (by id), its own worth or DEFAULT_WORTH otherwise"""
    by_id = {m.get("id"): p for m, p in zip(members, prices) if m.get("id") is not None}
    out = []
    for mon in current:
        price = by_id.get(mon.get("id"))
        out.append(dict(mon, worth=price if price is not None else mon.get("worth") or DEFAULT_WORTH))
    return out


def best_party(box, trainer, starter, player, bag, net, current=None, cache=None, progress=None, stop=None,
               limit=LIMIT, fight=None, prices=None, now=time.perf_counter, logic=True):
    """The best party from box (a list of BoxEntry dicts) before a fight with trainer, for this run's starter
    (its base form) and player. bag: {item: copies}. net: the app's network (NeuralNetwork.inference.Net).
    current: the Setup party (Pokemon dicts), checked against the pick. cache: worth's sub-battle cache, read
    and filled. progress(stage, done, total) as it goes; stop() returning True ends it with None. limit:
    seconds. fight: what estimates (Fight(trainer, net) when None). prices: {id: worth} instead of the box's
    worth. logic: the duels guide the stages (Step 3c, on since its gate: +0.040 for the Gym Leaders). A
    trainer the engine can't run, or a box with nobody to bring, raises ValueError.

    Returns {"party": [{"id", "name", "level", "item", "ability", "gender", "exp" (the new level's start when
    known, else None), "moves", "worth", "learns" ([{"move", "at",
    "replaces", "doubt", "without"}], replaces None: an empty slot; doubt: the trainer's Pokemon it needs more
    hits on with this move, without: the odds without it, None when not doubted or out of time), "skips" (the
    moves offered on the way and declined), "evolves" ([{"at", "from", "into", "held_off"}], held_off:
    {"until" (the last level it stays), "evolves_at" (or None), "for" (the moves it waits for), "name",
    "ability", "gender", "exp", "moves", "learns", "skips", "odds"}), "was": {"name", "level", "item",
    "moves"}, "beats", "first"
    (explain's)}] lead first, "combos" (explain's, with
    box ids), "value", "win", "dead" (the check's), "current" (the same
    for the current party, or None), "keep_current" (the pick isn't ahead of it), "level_ups",
    "before_the_boss", "kept_back" (members left out because this fight could take them past the cap, as
    {"id", "name", "why"}), "warnings" (the same for the ones brought anyway), "prices"
    ("box", "given" or "default", when the box's worth ran out of time), "left_out" (members_of's), "stopped"
    (the stages whose time ran out), "seconds" (per stage)}"""
    entry = TRAINERS.get(trainer)
    if entry is None:
        raise ValueError(f"Unknown trainer {trainer}")
    lacks = trainer_lacks(entry["team"], entry.get("trainer_items", []))
    if lacks:
        raise ValueError("Not supported yet: " + ", ".join(lacks))
    if net is None and fight is None:
        raise ValueError("The best party needs the network")
    cap = SPLIT_TOP[entry["split"]]
    members, left_out = members_of(box, cap)
    if not members:
        raise ValueError(f"No living Pokemon at or under the level cap ({cap})")
    run = {"trainer": trainer, "starter": starter, "player": player, "net": net, "cap": cap,
           "cache": {} if cache is None else cache, "early": before_the_boss(trainer), "logic": logic}
    clock = _Clock(limit, stop, now, progress)
    try:
        out = _stages(members, box, bag, current, prices, fight or Fight(trainer, net), run, clock)
    except _Stopped:
        return None
    out.update(left_out=left_out, stopped=clock.stopped, seconds=clock.seconds)
    return out


def _pass(fight, build, everyone, compare, top, pool, run, clock, early):
    """The stages after the prices over the members in everyone: the parties compared at compare's levels,
    the moves, items and levels from top's. Not early (the Gym Leader, and the last split for now), the levels
    stay at top's, the cap (your call, 2026-11-26). {"order", "levels", "items", "taught", "value", "win",
    "dead"}"""
    own = {i: build.members[i].get("item") for i in everyone}
    clock.start("members")
    logic = _Logic(build, everyone, compare, own, run["trainer"]) if run["logic"] else None
    order = everyone
    if len(everyone) > KEEP:
        order = _screen(fight, build, everyone, compare, own, run["cache"], clock, logic)
    clock.start("parties")
    finalists = _parties(fight, build, order, compare, own, clock, logic)
    clock.start("leads")
    pick = _lead(fight, build, finalists, compare, own, clock, logic)
    clock.start("moves")
    taught = _teach(fight, build, pick, top, own, clock, logic)
    clock.start("items")
    items = _hand_out(fight, build, pick, top, own, taught, pool, clock, logic)
    clock.start("levels")
    levels = _take_back(fight, build, pick, top, items, taught, clock) if early else dict(top)
    clock.start("check")
    out = fight.outcome(build.party(pick, levels, items, taught), LONG, CHECK_SEEDS)
    return {"order": pick, "levels": levels, "items": items, "taught": taught, "value": out[0],
            "win": out[1], "dead": out[2]}


def _early(fight, build, pool, run, clock):
    """(the pass, the members kept back) before the Gym Leader: without the members this fight could take
    past the cap, and again with them when that pick leaves deaths or lost battles (_flawless). The second
    pick wins only when its wins or deaths are better by more than WIN_LINE or DEAD_LINE"""
    gain = fight_exp(run["trainer"])
    everyone = list(range(len(build.members)))
    safe = {i: safe_top(build.members[i], run["cap"], gain) for i in everyone}
    own = {i: build.members[i]["level"] for i in everyone}
    top = {i: own[i] if safe[i] is None else safe[i] for i in everyone}
    kept = [i for i in everyone if safe[i] is None]
    pick = None
    if len(kept) < len(everyone):
        pick = _pass(fight, build, [i for i in everyone if i not in kept], own, top, pool, run, clock, True)
    if kept and (pick is None or not _flawless((pick["value"], pick["win"], pick["dead"]))):
        again = _pass(fight, build, everyone, own, top, pool, run, clock, True)
        if pick is None or again["win"] > pick["win"] + WIN_LINE or again["dead"] < pick["dead"] - DEAD_LINE:
            pick = again
    return pick, kept


def _stages(members, box, bag, current, prices, fight, run, clock):
    """best_party's stages, its result without left_out, stopped and seconds"""
    clock.start("prices")
    if prices is None:
        price_list, how = _prices(members, run["trainer"], run["starter"], run["player"], run["net"],
                                  run["cache"], clock)
    else:
        price_list, how = [prices.get(m.get("id"), DEFAULT_WORTH) for m in members], "given"
    build = _Builder(members, price_list)
    pool = item_pool(bag, box)
    kept = []
    if run["early"]:
        pick, kept = _early(fight, build, pool, run, clock)
    else:
        everyone = list(range(len(members)))
        top = {i: run["cap"] for i in everyone}
        pick = _pass(fight, build, everyone, top, top, pool, run, clock, False)
    mine = None
    if current:
        mine = fight.outcome(_current_party(current, members, price_list), LONG, CHECK_SEEDS)
    choices = _choices(fight, build, pick, run["trainer"], clock)
    clock.finish()
    order, levels = pick["order"], pick["levels"]
    why = "this fight's exp could take it past the level cap before the Gym Leader"
    party, combos = _suggestion(build, order, levels, pick["items"], pick["taught"], run["trainer"], choices)
    return {"party": party, "combos": combos,
            "value": pick["value"], "win": pick["win"], "dead": pick["dead"],
            "current": None if mine is None else dict(zip(("value", "win", "dead"), mine)),
            "keep_current": mine is not None and pick["value"] <= mine[0],
            "level_ups": sum(levels[i] - members[i]["level"] for i in order),
            "before_the_boss": run["early"],
            "kept_back": [{"id": members[i].get("id"), "name": members[i]["name"], "why": why}
                          for i in kept if i not in order],
            "warnings": [{"id": members[i].get("id"), "name": members[i]["name"], "why": why}
                         for i in kept if i in order],
            "prices": how}
