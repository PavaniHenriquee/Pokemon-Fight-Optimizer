"""Full battles for search agents on stored scenarios (NN_PLAN Step 2), the yardstick for every later step.

An agent is a wall-clock budget per decision (or a fixed iteration count), a leaf evaluator and optional
c / ROOT_C. A decision runs the
backend's loop and stop rule (backend/main.py _mcts_worker) on a fresh tree from the real state until the
budget runs out, then plays the most visited root action. Single-action decisions skip the search.

Every agent plays the same scenarios with the same seed per scenario, so differences between agents are
paired. Workers are pinned, one per physical core, so budgets measured in wall clock stay comparable: run
nothing else heavy meanwhile. benchmarks/baseline.py runs it and writes the report.
"""
import math
import multiprocessing as mp
import random
import time
from dataclasses import dataclass
import numpy as np
import psutil
from SearchEngine import my_mcts
from SearchEngine.helper import find_best_terminal_node, prune_dominated
from SearchEngine.mcts_eval import dead_worth, evaluate_terminal, rollout_arr
from SearchEngine.models import ACTION_ORDER, N_SLOTS, GameState, Node, valid_action_mask
from SearchEngine.my_mcts import _backprop, _evaluate_leaf, _select_expand
from Models.constants import _POK_CURRENT_HP, _POK_ID
from Models.idx_const import POK_LEN
from NeuralNetwork.inference import Net
from NeuralNetwork.scenarios import scenario_battle
from Utils.jit import njit

pc = time.perf_counter
MAX_DECISIONS = 300
# backend/main.py's stop rule (not imported: importing backend turns on its own Numba cache)
CHECK_EVERY = 2500
CONVERGED_VISITS = 30_000
Z_95 = 1.96
ROLLOUT_ESTIMATE = 32  # rollouts behind a scenario's "nearly decided" estimate
# A scenario this many of the 32 rollouts win is dropped: search won all 93 of them in Step 2's check,
# so they teach nothing. A 0 isn't dropped, search still won 13-21% of those
DECIDED_SHARE = 0.9
# A stall: this many decisions in a row that leave the foe's party HP where it was. 11% of who_all's contested
# battles at 2,500 iterations, 3% of rollouts' (docs/NN_MEASUREMENTS.md, 2026-11-21)
QUIET_RUN = 10


@dataclass(frozen=True)
class Agent:
    """A search setting. c, root_c, puct and even None keep SearchEngine's values"""
    name: str
    seconds: float
    evaluator: str = "rollout"  # or "network", with weights
    c: float | None = None
    root_c: float | None = None
    weights: str | None = None  # a weights file, for the network
    # A fixed iteration count per decision instead of the clock (NN_PLAN Step 8): equal time between networks
    # of the same widths, and the same battles whatever the load
    iterations: int | None = None
    puct: float | None = None  # PUCT's c below the root, None and 0: UCB (NN_PLAN Step 10b)
    even: float | None = None  # the even share of PUCT's prior, under 1 a policy head's (NN_PLAN Step 10d)


@njit
def _seed_numba(seed):
    random.seed(seed)
    np.random.seed(seed)


def seed_all(seed):
    """Python's, NumPy's and Numba's RNGs"""
    random.seed(seed)
    np.random.seed(seed)
    _seed_numba(seed)


@njit
def dead_mask(battle_array):
    """Bit i set when my Pokemon i (battle_array's own order, which switching never changes) has fainted"""
    bits = 0
    for i in range(6):
        start = i * POK_LEN
        if battle_array[start + _POK_ID] != 0 and battle_array[start + _POK_CURRENT_HP] <= 0:
            bits |= 1 << i
    return bits


_DEFAULTS = (my_mcts.TREE_C, my_mcts.ROOT_C, my_mcts.PUCT_C, my_mcts.PRIOR_EVEN)


_NETS = {}  # weights path -> Net, loaded once per process


def _net(path):
    if path not in _NETS:
        _NETS[path] = Net.load(path)
    return _NETS[path]


def _apply(agent):
    """Selection reads my_mcts.TREE_C, ROOT_C, PUCT_C and PRIOR_EVEN on every step, so an agent sets them per
    battle. Returns the agent's Net, None for rollouts"""
    my_mcts.TREE_C = _DEFAULTS[0] if agent.c is None else agent.c
    my_mcts.ROOT_C = _DEFAULTS[1] if agent.root_c is None else agent.root_c
    my_mcts.PUCT_C = _DEFAULTS[2] if agent.puct is None else agent.puct
    my_mcts.PRIOR_EVEN = _DEFAULTS[3] if agent.even is None else agent.even
    if agent.evaluator == "rollout":
        return None
    if agent.evaluator == "network" and agent.weights:
        net = _net(agent.weights)
        if my_mcts.PRIOR_EVEN < 1.0 and net.policy is None:
            raise ValueError(f"{agent.weights} has no policy head, even needs one")
        return net
    raise ValueError(f"Unknown evaluator {agent.evaluator} (a network needs weights)")


def only_action(state):
    """The single valid action, or None when there's a real decision"""
    mask = valid_action_mask(state.battle_array)
    actions = [ACTION_ORDER[s] for s in range(N_SLOTS) if mask >> s & 1]
    return actions[0] if len(actions) == 1 else None


def search(state, seconds, net=None, iterations=None):
    """The backend's loop and stop rule for that long (or that many iterations), leaves by net (None:
    rollouts). Returns the most visited root action, the iterations run and whether the stop rule ended it"""
    root = Node(state)
    end = pc() + seconds
    i = 0
    stopped = False
    while iterations is None or i < iterations:
        path_state, path, actions = _select_expand(state.clone(), root)
        value, win, dead = _evaluate_leaf(path_state, net, path[-1])
        _backprop(path, actions, value, win, dead)
        i += 1
        if i % CHECK_EVERY == 0:
            node, _, _ = find_best_terminal_node(root)
            prune_dominated(root)
            if node.snapshot.terminal and node.visits >= CONVERGED_VISITS:
                stopped = True
                break
        if iterations is None and pc() >= end:
            break
    best = max(root.children, key=lambda a: sum(n.visits for n in root.children[a]))
    return best, i, stopped


def play_battle(scn, agent, seed):
    """One battle of a scenario. Returns its outcome and what the decisions cost. SearchEngine's c and
    ROOT_C are back to their defaults afterwards"""
    try:
        return _play(scn, agent, seed)
    finally:
        _apply(Agent("defaults", 0.0))


def _play(scn, agent, seed):
    net = _apply(agent)
    seed_all(seed)
    state = GameState(scenario_battle(scn))
    decisions = searched = iterations = stops = 0
    quiet = longest_quiet = 0
    search_s = 0.0
    start = pc()
    while decisions < MAX_DECISIONS and not state.is_terminal():
        action = only_action(state)
        if action is None:
            t0 = pc()
            action, ran, stopped = search(state, agent.seconds, net, agent.iterations)
            search_s += pc() - t0
            searched += 1
            iterations += ran
            stops += stopped
        foe_hp = _foe_hp(state.battle_array)
        state.step(action)
        decisions += 1
        quiet = quiet + 1 if _foe_hp(state.battle_array) >= foe_hp else 0
        longest_quiet = max(longest_quiet, quiet)
    value, win, dead = evaluate_terminal(state.battle_array)
    arr = state.battle_array
    return {
        "value": float(value), "win": int(win), "dead": int(dead), "dead_mask": int(dead_mask(arr)),
        "worth_lost": int(dead_worth(arr)), "decisions": decisions,
        "searched": searched, "iterations": iterations, "stops": stops, "search_s": search_s,
        "wall_s": pc() - start, "capped": int(decisions >= MAX_DECISIONS), "longest_quiet": longest_quiet,
    }


_FOE_HP_COLS = (6 + np.arange(6)) * POK_LEN + _POK_CURRENT_HP


def _foe_hp(battle_array):
    """The foe's party HP left. A decision that leaves it where it was is a quiet one: a stall when they
    come QUIET_RUN in a row (docs/NN_MEASUREMENTS.md, why network battles take more decisions)"""
    return int(np.maximum(battle_array[_FOE_HP_COLS], 0).sum())


def rollout_estimate(scn, seed, n=ROLLOUT_ESTIMATE):
    """Win share and mean value of n of today's rollouts from the start"""
    seed_all(seed)
    battle = scenario_battle(scn)
    wins = value = 0.0
    for _ in range(n):
        v, w, _ = rollout_arr(battle.copy())
        wins += w
        value += v
    return wins / n, value / n


def nearly_decided(scn, seed):
    """Whether 32 of today's rollouts from the start win DECIDED_SHARE of the time or more"""
    return rollout_estimate(scn, seed)[0] >= DECIDED_SHARE


# ─── workers ────────────────────────────────────────────────────────────────────

CONTESTED_MAX = 0.5  # (your call, 2026-11-16) contested: 32 rollouts win above 0 and at most half


def contested(share):
    """Whether a scenario with this rollout win share from the start is contested (Gate 2's set)"""
    return 0 < share <= CONTESTED_MAX


def core_cpus():
    """One logical CPU per physical core. Windows numbers hyper-threading siblings side by side"""
    logical = psutil.cpu_count()
    physical = psutil.cpu_count(logical=False) or logical
    return list(range(0, logical, logical // physical))


def warm(scn, weights=()):
    """Compiles or loads everything a battle runs, so no timed decision pays for it. weights: the
    networks' files, loaded here too"""
    play_battle(scn, Agent("warm", 0.01), 1)
    for path in weights:
        play_battle(scn, Agent("warm", 0.01, "network", weights=path), 1)
    rollout_estimate(scn, 1, 2)


def _init_worker(counter, warm_scn, weights=()):
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    proc = psutil.Process()
    proc.cpu_affinity([core_cpus()[index % len(core_cpus())]])
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    warm(warm_scn, weights)


def _battle_task(task):
    key, scn, agent, seed = task
    return key, play_battle(scn, agent, seed)


def _estimate_task(task):
    key, scn, seed = task
    return key, rollout_estimate(scn, seed)


def _map(fn, tasks, workers, warm_scn, progress, weights=()):
    """Runs tasks on pinned workers (in this process when workers is 0). Results by task key"""
    out = {}
    if workers == 0:
        for task in tasks:
            key, result = fn(task)
            out[key] = result
            if progress:
                progress(len(out), len(tasks))
        return out
    counter = mp.Value("i", 0)
    with mp.Pool(workers, initializer=_init_worker, initargs=(counter, warm_scn, weights)) as pool:
        for key, result in pool.imap_unordered(fn, tasks, chunksize=1):
            out[key] = result
            if progress:
                progress(len(out), len(tasks))
    return out


def play_all(scenarios, agents, workers=8, first_seed=0, progress=None, seeds=None):
    """Every agent on every scenario. scenarios: {id: scenario}. Returns {(id, agent name): battle}.
    A scenario's seed is the same for every agent: first_seed plus its place, or seeds[id] when given"""
    ids = list(scenarios)
    tasks = [
        ((sid, agent.name), scenarios[sid], agent, first_seed + i if seeds is None else seeds[sid])
        for agent in agents for i, sid in enumerate(ids)
    ]
    # Longest budgets first, so the pool doesn't end on one slow worker
    tasks.sort(key=lambda t: -t[2].seconds)
    weights = tuple(sorted({a.weights for a in agents if a.weights}))
    return _map(_battle_task, tasks, workers, scenarios[ids[0]], progress, weights)


def estimate_all(scenarios, workers=8, first_seed=0, progress=None):
    """{id: (rollout win share, mean value)} from the start of each scenario"""
    tasks = [(sid, scn, first_seed + i) for i, (sid, scn) in enumerate(scenarios.items())]
    return _map(_estimate_task, tasks, workers, next(iter(scenarios.values())), progress)


# ─── statistics ─────────────────────────────────────────────────────────────────

def wilson(wins, n, z=Z_95):
    """95% confidence interval of a win rate"""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denominator = 1 + z * z / n
    center = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (center - spread) / denominator), min(1.0, (center + spread) / denominator)


def mean_ci(xs, z=Z_95):
    """Mean and the half-width of its 95% confidence interval"""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mean = sum(xs) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    return mean, z * math.sqrt(var / n)


def summarize(battles):
    """The arena's numbers for a list of battle results"""
    n = len(battles)
    wins = sum(b["win"] for b in battles)
    values = [b["value"] for b in battles]
    mean, half = mean_ci(values)
    low, high = wilson(wins, n)
    searched = sum(b["searched"] for b in battles)
    search_s = sum(b["search_s"] for b in battles)
    iterations = sum(b["iterations"] for b in battles)
    return {
        "n": n, "win": wins / n if n else 0.0, "win_low": low, "win_high": high,
        "deaths_per_win": sum(b["dead"] for b in battles if b["win"]) / wins if wins else 0.0,
        # Pok.WORTH of my fainted Pokemon, as the battle had them
        "worth_lost_per_win": sum(b["worth_lost"] for b in battles if b["win"]) / wins if wins else 0.0,
        "value": mean, "value_ci": half,
        "decisions": sum(b["decisions"] for b in battles) / n if n else 0.0,
        "searched": searched / n if n else 0.0,
        "decisions_s": searched / search_s if search_s else 0.0,
        "it_per_decision": iterations / searched if searched else 0.0,
        "us_per_it": 1e6 * search_s / iterations if iterations else 0.0,
        "stop_share": sum(b["stops"] for b in battles) / searched if searched else 0.0,
        "battle_s": sum(b["wall_s"] for b in battles) / n if n else 0.0,
        "capped": sum(b["capped"] for b in battles),
        "stalled": sum(stalled(b) for b in battles) / n if n else 0.0,
    }


def stalled(battle):
    """Whether a battle had QUIET_RUN decisions in a row that didn't hurt the foe"""
    return battle.get("longest_quiet", 0) >= QUIET_RUN


def paired(results, ids, agent, reference):
    """Mean value difference agent - reference over the same scenarios, with its 95% CI half-width"""
    return mean_ci([results[(i, agent)]["value"] - results[(i, reference)]["value"] for i in ids])
