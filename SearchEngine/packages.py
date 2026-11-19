"""Set packages (WORTH_PLAN.md Step 4b): moves, a held item and an ability that pay off together, so the set
search (SearchEngine/sets.py) tries them as one swap.

Two sources. Mining: the (move, move), (move, item) and (move, ability) pairs TrainerDB's Pokemon carry
together more often than chance (lift), the designer's curated Gen IV sets for this game. And a short hand
list of what mining misses. A package only says what to try: the search's judge decides whether it's good.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from DataBase.loader import moveDB, itemDB, abDB
from DataBase.support import NOT_IMPLEMENTED
from NeuralNetwork.scenarios import TRAINERS
from SearchEngine.worth import is_status


@dataclass(frozen=True)
class Package:
    """Moves and an optional item tried together. abilities: the package only makes sense with one of them
    (empty: any). only: the set is exactly these moves (Fake Out + Last Resort)"""
    moves: tuple = ()
    item: str | None = None
    abilities: tuple = ()
    only: bool = False


# ─── mining ─────────────────────────────────────────────────────────────────────
MIN_COUNT = 3       # a pair seen on at least this many distinct TrainerDB sets
MIN_LIFT = 3.0      # this many times more often than chance
MIN_SPECIES = 2     # on at least this many species, so one species' learnset isn't a package
STATUS_MIN_USES = 8  # a status move on this many distinct TrainerDB sets is tried as a single swap


def _trainer_sets():
    """TrainerDB's Pokemon, one per distinct (species, moves, item, ability): rival variants repeat a set"""
    seen = {}
    for entry in TRAINERS.values():
        for p in entry["team"]:
            moves = tuple(sorted({m for m in p["moves"] if m and m in moveDB}))
            seen[(p["name"], moves, p.get("item"), p.get("ability"))] = p
    return list(seen)


@lru_cache(maxsize=1)
def mined():
    """Packages from TrainerDB pairs with lift. A (move, move) pair needs a status move (two attacks together
    are coverage, which the start set already finds); a (move, ability) pair is that move tried for a
    Pokemon with that ability. Three moves or items whose three pairs all made it become one package"""
    sets = _trainer_sets()
    feats = []
    for name, moves, item, ability in sets:
        f = {("m", m) for m in moves}
        if item:
            f.add(("i", item))
        if ability:
            f.add(("a", ability))
        feats.append((name, f))
    one, two, species = {}, {}, {}
    for name, f in feats:
        for x in f:
            one[x] = one.get(x, 0) + 1
        for pair in combinations(sorted(f), 2):
            two[pair] = two.get(pair, 0) + 1
            species.setdefault(pair, set()).add(name)
    n = len(feats)
    kept = []
    for (a, b), count in sorted(two.items()):
        kinds = (a[0], b[0])
        if "m" not in kinds or count < MIN_COUNT or len(species[(a, b)]) < MIN_SPECIES:
            continue
        if kinds == ("m", "m") and not (is_status(a[1]) or is_status(b[1])):
            continue
        if count * n / (one[a] * one[b]) >= MIN_LIFT:
            kept.append((a, b))
    out = [_package(pair) for pair in kept]
    linked = set(kept)
    parts = sorted({x for pair in kept for x in pair if x[0] != "a"})
    for a, b, c in combinations(parts, 3):
        if {(a, b), (a, c), (b, c)} <= linked and [x[0] for x in (a, b, c)].count("i") <= 1:
            out.append(_package((a, b, c)))
    return tuple(dict.fromkeys(out))


def _package(parts):
    moves = tuple(sorted(x[1] for x in parts if x[0] == "m"))
    item = next((x[1] for x in parts if x[0] == "i"), None)
    abilities = tuple(x[1] for x in parts if x[0] == "a")
    return Package(moves, item, abilities)


@lru_cache(maxsize=1)
def frequent_status():
    """Status moves on at least STATUS_MIN_USES distinct TrainerDB sets"""
    uses = {}
    for _, moves, _, _ in _trainer_sets():
        for m in moves:
            if is_status(m):
                uses[m] = uses.get(m, 0) + 1
    return tuple(sorted(m for m, c in uses.items() if c >= STATUS_MIN_USES))


# ─── the hand list: what mining misses ──────────────────────────────────────────
SLEEP_CURE = ("Natural Cure", "Shed Skin", "Early Bird")
RECOVERY = ("Recover", "Roost", "Slack Off", "Soft-Boiled", "Milk Drink", "Moonlight", "Morning Sun",
            "Synthesis", "Heal Order")
BOOSTS = ("Swords Dance", "Dragon Dance", "Nasty Plot", "Calm Mind", "Bulk Up", "Agility", "Rock Polish",
          "Curse", "Belly Drum", "Tail Glow", "Growth", "Iron Defense", "Amnesia", "Howl", "Meditate",
          "Sharpen", "Acupressure", "Cosmic Power", "Defend Order")
HAZARDS = ("Stealth Rock", "Spikes", "Toxic Spikes")
CHOICE = ("Choice Band", "Choice Specs", "Choice Scarf")
ORB_ABILITIES = ("Guts", "Quick Feet")
TECHNICIAN_POWER = 60  # Technician boosts moves of this power or less
# Picks that leave a battle to luck, never proposed: evasion, the foe's accuracy, one-hit KOs (MoveDB's
# oh_ko), items that work by chance (Quick Claw, Focus Band). A run is one battle, not the average, so a set
# shouldn't need the foe to miss or its own item to trigger
LUCK_MOVES = ("Double Team", "Minimize", "Sand Attack", "Smokescreen", "Flash", "Kinesis")
LUCK_ITEMS = ("Bright Powder", "Lax Incense", "Quick Claw", "Focus Band")


def lucky(move):
    """A move the set search never proposes (LUCK_MOVES, one-hit KOs)"""
    return move in LUCK_MOVES or bool(moveDB[move].get("oh_ko"))


def unlucky(package):
    """No part of the package leaves the battle to luck"""
    return not any(lucky(m) for m in package.moves) and package.item not in LUCK_ITEMS

HAND = (
    # Sleep
    Package(("Rest", "Sleep Talk")),
    Package(("Rest",), "Chesto Berry"),
    Package(("Rest",), abilities=SLEEP_CURE),
    # Stall
    Package(("Wish", "Protect")),
    Package(("Protect", "Toxic")),
    Package(("Leech Seed", "Protect")),
    # Turn-locked
    Package(("Endure", "Flail"), "Salac Berry"),
    Package(("Endure", "Reversal"), "Salac Berry"),
    Package(("Focus Punch", "Substitute")),
    Package(("Fake Out", "Last Resort"), only=True),
    # Status orbs
    Package(("Facade",), "Toxic Orb", ORB_ABILITIES),
    Package(("Facade",), "Flame Orb", ORB_ABILITIES),
    Package((), "Toxic Orb", ("Poison Heal",)),
    # Weather for its own ability
    Package(("Rain Dance",), abilities=("Swift Swim",)),
    Package(("Sunny Day",), abilities=("Chlorophyll",)),
) + tuple(
    # Setup: a boost with Substitute or recovery
    Package(tuple(sorted((boost, other)))) for boost in BOOSTS for other in ("Substitute",) + RECOVERY
) + tuple(
    # Trick an Iron Ball onto the foe (a Choice set has no status move: sets._sensible)
    Package((trick,), "Iron Ball") for trick in ("Trick", "Switcheroo")
)

# Sets that only show at team level (WORTH_PLAN.md Step 4b), judged in the 3v3 sub-battles: screens, Baton
# Pass, Healing Wish, weather for a partner, Trick Room, hazards outside a gauntlet
SUPPORT = (
    Package(("Reflect",)), Package(("Light Screen",)), Package(("Light Screen", "Reflect")),
    Package(("Light Screen", "Reflect"), "Light Clay"),
    Package(("Healing Wish",)), Package(("Memento",)),
    Package(("Trick Room",)),
    Package(("Rain Dance",)), Package(("Sunny Day",)), Package(("Sandstorm",)), Package(("Hail",)),
) + tuple(Package((h,)) for h in HAZARDS) + tuple(
    Package(tuple(sorted(("Baton Pass", boost)))) for boost in BOOSTS + ("Substitute",)
)


def hand_names():
    """Every move, item and ability the hand lists name, to check them against the databases"""
    moves = set(RECOVERY + BOOSTS + HAZARDS + LUCK_MOVES)
    items = set(CHOICE + ("Iron Ball",) + LUCK_ITEMS)
    abilities = set(SLEEP_CURE + ORB_ABILITIES)
    for p in HAND + SUPPORT:
        moves |= set(p.moves)
        abilities |= set(p.abilities)
        if p.item:
            items.add(p.item)
    return moves, items, abilities


# ─── what applies to a Pokemon ──────────────────────────────────────────────────

def runs(package):
    """Every part is in the databases and the engine runs it (DataBase/support.py)"""
    return (all(m in moveDB and m not in NOT_IMPLEMENTED for m in package.moves)
            and (package.item is None or (package.item in itemDB and package.item not in NOT_IMPLEMENTED))
            and all(a in abDB for a in package.abilities))


def fits(package, ability, moves, items):
    """The package can be tried: its ability condition holds, every part is in the split's pools (moves,
    items: collections) and the engine runs it"""
    return ((not package.abilities or ability in package.abilities)
            and all(m in moves for m in package.moves)
            and (package.item is None or package.item in items)
            and runs(package))


def _ability_singles(ability, moves):
    """Moves an ability makes worth trying on their own: Technician's weak moves, Skill Link's multi-hit ones,
    Serene Grace's added effects, Simple's boosts, Guts' Facade"""
    out = []
    for m in moves:
        row = moveDB[m]
        damaging = row["category"] != "Status"
        power = row.get("power", 0)  # "weight" for Low Kick
        if ability == "Technician" and damaging and isinstance(power, int) and 0 < power <= TECHNICIAN_POWER:
            out.append(m)
        elif ability == "Skill Link" and row.get("multi_hit"):
            out.append(m)
        elif ability == "Serene Grace" and damaging and row.get("secondary"):
            out.append(m)
        elif ability == "Simple" and m in BOOSTS:
            out.append(m)
        elif ability == "Guts" and m == "Facade":
            out.append(m)
    return out


def _charge_moves(moves):
    """Two-turn moves Power Herb skips (not the recharging ones)"""
    return [m for m in moves if moveDB[m].get("charge") and not moveDB[m].get("recharge")]


def packages_for(ability, moves, items):
    """The packages to try for a Pokemon: the hand list, the mined pairs and the rules that follow its pool
    (Power Herb with each two-turn move), in a fixed order"""
    pool = set(moves)
    rules = [Package((m,), "Power Herb") for m in _charge_moves(moves)]
    out = [p for p in HAND + mined() + tuple(rules) if fits(p, ability, pool, items) and unlucky(p)]
    return list(dict.fromkeys(out))


def single_moves(ability, moves, damaging):
    """Moves tried one at a time: the damaging shortlist (best first, from the start set's estimate), the
    frequent status moves, the hand list's boosts, recovery and hazards, and the ability's own"""
    pool = set(moves)
    status = [m for m in moves
              if is_status(m) and (m in frequent_status() or m in BOOSTS or m in RECOVERY or m in HAZARDS)]
    extra = [m for m in _ability_singles(ability, moves) if m in pool]
    return [m for m in dict.fromkeys(list(damaging) + status + extra)
            if m in moveDB and m not in NOT_IMPLEMENTED and not lucky(m)]


def fill_moves(moves):
    """Every move of a pool the engine runs that leaves nothing to luck: what a set's free slot tries
    (sets._candidates), so a small pool's status moves the lists don't name (String Shot, Harden) get a
    turn"""
    return [m for m in dict.fromkeys(moves) if m in moveDB and m not in NOT_IMPLEMENTED and not lucky(m)]


def support_for(ability, moves, items):
    """The team-level packages a Pokemon can run"""
    pool = set(moves)
    return [p for p in SUPPORT if fits(p, ability, pool, items)]
