"""WORTH_PLAN.md Step 5's sacrifice, risk and clean-line positions (Gate W1): hand-built battles whose right
answer is known, each played by the search with worth 100 for both of my Pokemon and with an ace's and a
fodder's worth (the calibration's 90% and 25%), on the same seeds. Damage that isn't luck keeps the answer
exact.

- sacrifice: two identical Alakazam at 70 HP (Seismic Toss only, 50 a hit), the ace leading, against a
  Noctowl at 125 HP (Night Shade only, 40 a hit). Fixed damage and mine move first: two Night Shades kill,
  three Seismic Tosses do, so exactly one of mine dies whatever I play. Staying in loses the ace (3 turns),
  switching it out loses the fodder (4 turns). Right with the worths: the fodder dies.
- risk: two Lapras (Shell Armor, so no crits; Surf only), the ace in front at 148 HP and the fodder behind at
  144, against an Electrode that only knows Explosion and moves first. Whoever is in front takes it and the
  Electrode faints, so every line wins. Its 16 damage rolls (127-150) KO the ace on 2 (12.5%) and the
  fodder on 5 (31.25%). Right: the fodder takes it with the worths (it loses less), the ace at worth 100 (it
  dies less).
- clean: the risk position with the fodder in front knowing Protect, which blocks the Explosion (the Electrode
  still faints): nobody dies. Right in both arms, even for fodder.
"""
from Models.idx_const import Pok, POK_LEN
from NeuralNetwork.arena import Agent, MAX_DECISIONS, _apply, _map, only_action, search, seed_all
from SearchEngine.mcts_eval import evaluate_terminal
from SearchEngine.models import GameState
from Utils.build import build_battle

_SEED = 7_000_000
_STATS = ("HP", "Attack", "Defense", "Special Attack", "Special Defense", "Speed")
ARMS = ("worth 100", "worths")


def _mon(name, level, ability, moves):
    return {"name": name, "gender": "Male", "level": level, "ability": ability, "nature": "Hardy",
            "moves": moves, "ivs": {s: 15 for s in _STATS}}


_ALAKAZAM = _mon("Alakazam", 50, "Inner Focus", ["Seismic Toss"])
_LAPRAS = _mon("Lapras", 50, "Shell Armor", ["Surf"])
_ELECTRODE = _mon("Electrode", 50, "Soundproof", ["Explosion"])

# name: (my team, the foe's, {slot: current HP}, the ace's slot, the fodder's slot)
POSITIONS = {
    "sacrifice": ([_ALAKAZAM, _ALAKAZAM], [_mon("Noctowl", 40, "Insomnia", ["Night Shade"])],
                  {0: 70, 1: 70, 6: 125}, 0, 1),
    "risk": ([_LAPRAS, _LAPRAS], [_ELECTRODE], {0: 148, 1: 144}, 0, 1),
    "clean": ([dict(_LAPRAS, moves=["Surf", "Protect"]), _LAPRAS], [_ELECTRODE], {0: 144, 1: 148}, 1, 0),
}
# What each position gets right, per arm: the result key that has to be 1 (None: no right answer)
RIGHT = {
    "sacrifice": {"worth 100": None, "worths": "fodder_dead"},
    "risk": {"worth 100": "ace_hit", "worths": "fodder_hit"},
    "clean": {"worth 100": "clean", "worths": "clean"},
}


def position_battle(name, ace, fodder):
    """The position's battle array, the ace and the fodder at these worths"""
    mine, foes, hps, ace_slot, fodder_slot = POSITIONS[name]
    team = [dict(m) for m in mine]
    team[ace_slot]["worth"] = ace
    team[fodder_slot]["worth"] = fodder
    arr = build_battle(team, foes)
    for slot, hp in hps.items():
        arr[slot * POK_LEN + Pok.CURRENT_HP] = hp
    return arr


def play_position(name, ace, fodder, agent, seed):
    """One battle of a position by the agent's search. Whether it won, and for the ace and the fodder whether
    each died and whether each lost HP ("clean": neither did)"""
    try:
        net = _apply(agent)
        seed_all(seed)
        start = position_battle(name, ace, fodder)
        state = GameState(start.copy())
        decisions = 0
        while decisions < MAX_DECISIONS and not state.is_terminal():
            action = only_action(state)
            if action is None:
                action, _, _ = search(state, agent.seconds, net)
            state.step(action)
            decisions += 1
    finally:
        _apply(Agent("defaults", 0.0))
    end = state.battle_array
    _, win, dead = evaluate_terminal(end)
    _, _, _, ace_slot, fodder_slot = POSITIONS[name]

    def hp(arr, slot):
        return int(arr[slot * POK_LEN + Pok.CURRENT_HP])
    out = {"win": int(win), "dead": int(dead), "decisions": decisions}
    for who, slot in (("ace", ace_slot), ("fodder", fodder_slot)):
        out[f"{who}_dead"] = int(hp(end, slot) <= 0)
        out[f"{who}_hit"] = int(hp(end, slot) < hp(start, slot))
    out["clean"] = int(not out["ace_hit"] and not out["fodder_hit"])
    return out


def _task(task):
    key, name, ace, fodder, agent, seed = task
    return key, play_position(name, ace, fodder, agent, seed)


def play_all(ace, fodder, agent, seeds, workers, warm_scn, progress=None):
    """Every position, both arms on the same seeds. {(position, arm, seed index): result}"""
    tasks = []
    for p, name in enumerate(POSITIONS):
        for k in range(seeds):
            seed = _SEED + 1000 * p + k
            tasks.append(((name, "worth 100", k), name, 100, 100, agent, seed))
            tasks.append(((name, "worths", k), name, ace, fodder, agent, seed))
    return _map(_task, tasks, workers, warm_scn, progress)


def summary(results):
    """Report rows per position and arm: battles, wins, ace and fodder deaths, who lost HP, the right share"""
    rows = []
    for name in POSITIONS:
        for arm in ARMS:
            got = [r for (n, a, _), r in results.items() if n == name and a == arm]
            if not got:
                continue

            def share(key):
                return sum(r[key] for r in got) / len(got)
            right = RIGHT[name][arm]
            right_share = "-" if right is None else f"{share(right):.2f} ({right})"
            rows.append((name, arm, str(len(got)), f"{share('win'):.2f}", f"{share('ace_dead'):.2f}",
                         f"{share('fodder_dead'):.2f}", f"{share('ace_hit'):.2f}",
                         f"{share('fodder_hit'):.2f}", right_share))
    return rows
