"""Training data for the value network (NN_PLAN Step 5): battles played and written raw. The command line
and the pinned workers are in NeuralNetwork/make_data.py.

Modes:
- search: my side plays the most visited root action of a fresh search per decision, at a fixed
  iteration count (not wall clock, so a busy PC doesn't change the data). Each searched decision keeps
  the outcome classes of the iterations that went through the chosen action, the root's visits per
  action slot and the valid-action mask. The battle's real outcome class is filled in at its end.
  Leaves are today's rollouts, or with weights a value network's (NN_PLAN Step 8). A network leaf has no
  outcome class or dead set, so those runs keep counts and dead_counts at 0. Every searched row also keeps
  q, per root action slot the mean backed-up value (0 where unvisited), for Step 10's policy target.
- bringup: my side plays today's rollout policy one step at a time. Each state with a choice is
  labelled by 16 rollouts from it. These labels only prove the pipeline works.
Decisions with a single valid action aren't kept in either mode: there's nothing to search. Each row also
keeps who died (WORTH_PLAN.md Step 6): dead_mask, my slots fainted at the battle's end (bit i is battle_array
Pokemon i), and dead_counts, per slot the iterations (bring-up: rollouts) counted in its outcome classes
that won with that slot fainted.

Scenarios: seeds from DATA_SEED up, one per battle. 40% are against a boss (the bench set's weighting),
the nearly decided ones are dropped (arena.nearly_decided) and so is any draw equal to a bench-set
scenario, so the gates stay held out. With --split all, seed s plays split SPLITS[s % 9].

Shards: .nn_data/<run>/<first seed>.npz, one per task of SEEDS_PER_SHARD seeds, written through a
temporary file so a killed run leaves no broken shard. A run resumes where it stopped: shards that
exist are skipped. read_shard refuses a shard of another battle layout and warns when the engine
changed since it was written.
"""
import hashlib
import json
import os
import random
import time
import warnings
import numpy as np
from Models.idx_const import FIELD_LEN, POK_LEN
from NeuralNetwork.arena import (
    CHECK_EVERY, CONVERGED_VISITS, MAX_DECISIONS, _net, dead_mask, nearly_decided, seed_all,
)
from NeuralNetwork.models import layout_hash
from NeuralNetwork.scenarios import (
    SPLITS, TRAINERS, _boss_fights, draw_scenario, is_boss, load_bench_set, scenario_battle,
)
from NeuralNetwork.weights import CLASS_NAMES, CLASSES, ENGINE_DIRS
from SearchEngine.helper import find_best_terminal_node, prune_dominated
from SearchEngine.mcts_eval import evaluate_terminal, rollout_arr
from SearchEngine.models import ACTION_SLOT, N_SLOTS, GameState, Node, is_terminal_arr, valid_action_mask
from SearchEngine.my_mcts import _backprop, _evaluate_leaf, _rollout, _select_expand
from Utils.jit_cache import source_hash

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_ROOT, ".nn_data")
DATA_SEED = 1_000_000_000  # far from the bench set's and the arena's seeds
SEEDS_PER_SHARD = 50
SEARCH_ITERATIONS = 1000   # your call, 2026-11-15
LABEL_ROLLOUTS = 16        # bring-up labels
BOSS_SHARE = 0.4           # the bench set's
SHARD_FORMAT = 3           # 2: dead_mask and dead_counts (WORTH_PLAN.md Step 6), 3: q (NN_PLAN Step 8)
READ_FORMATS = (2, 3)      # a format 2 shard has no q
MY_SLOTS = 6


class ShardMismatch(ValueError):
    """The shard was written for another battle_array layout"""


def outcome_class(win, dead):
    """Index into weights.CLASS_NAMES: 0 loss, 1 + d a win with d of mine dead"""
    return 1 + min(int(dead), 5) if win else 0


def weights_hash(path):
    """A weights file's contents, so a run records which network searched it"""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


# ─── scenarios ──────────────────────────────────────────────────────────────────

_BENCH_KEYS = None


def _bench_keys():
    global _BENCH_KEYS  # pylint: disable=global-statement
    if _BENCH_KEYS is None:
        bench = load_bench_set()
        _BENCH_KEYS = {_key(s) for part in ("roark", "cost_sample") for s in bench[part].values()}
    return _BENCH_KEYS


def _key(scn):
    """A scenario as text without my worths: the same team is the same scenario whatever its worths"""
    team = [{k: v for k, v in p.items() if k != "worth"} for p in scn["my_team"]]
    return json.dumps(dict(scn, my_team=team), sort_keys=True, ensure_ascii=False)


def data_scenario(seed, split):
    """The scenario of a seed. split "all" takes SPLITS[seed % 9]. A boss BOSS_SHARE of the time, drawn
    by fight like the bench set"""
    if split == "all":
        split = SPLITS[seed % len(SPLITS)]
    rng = random.Random(seed)
    names = [t for t, e in TRAINERS.items() if e["split"] == split]
    fights, weights = _boss_fights(names)
    others = [t for t in names if not is_boss(t)]
    if fights and (not others or rng.random() < BOSS_SHARE):
        trainer = rng.choice(rng.choices(fights, weights)[0])
    else:
        trainer = rng.choice(others)
    return draw_scenario(rng, trainer=trainer)


# ─── playing ────────────────────────────────────────────────────────────────────

_SLOT_BITS = np.arange(MY_SLOTS)


def _dead_counts(masks):
    """(6,): per slot of mine, how many of these dead masks have it"""
    if not masks:
        return np.zeros(MY_SLOTS, dtype=np.int32)
    return ((np.array(masks, dtype=np.int64)[:, None] >> _SLOT_BITS) & 1).sum(axis=0).astype(np.int32)


def search_counts(state, iterations, net=None):
    """arena.search at a fixed iteration count, leaves by net (None: rollouts). Returns the most visited
    root action, the outcome-class counts per root action slot (N_SLOTS, 7), the root's visits per slot,
    per root action slot the iterations that won with each of my slots fainted (N_SLOTS, 6), and per slot
    the mean backed-up value (N_SLOTS,). With net the counts and dead counts stay 0"""
    root = Node(state)
    counts = np.zeros((N_SLOTS, CLASSES), dtype=np.int32)
    died = [[] for _ in range(N_SLOTS)]  # dead masks of the won iterations with a death, by root action slot
    for i in range(1, iterations + 1):
        path_state, path, actions = _select_expand(state.clone(), root)
        if net is not None:
            _backprop(path, actions, *_evaluate_leaf(path_state, net))
        else:
            value, win, dead = _rollout(path_state)
            _backprop(path, actions, value, win, dead)
            counts[ACTION_SLOT[actions[0]], outcome_class(win, dead)] += 1
            if win and dead:
                # The rollout played on path_state, so it holds the end of the battle
                died[ACTION_SLOT[actions[0]]].append(dead_mask(path_state.battle_array))
        if i % CHECK_EVERY == 0:
            node, _, _ = find_best_terminal_node(root)
            prune_dominated(root)
            if node.snapshot.terminal and node.visits >= CONVERGED_VISITS:
                break
    visits = np.zeros(N_SLOTS, dtype=np.int32)
    for action, nodes in root.children.items():
        visits[ACTION_SLOT[action]] = sum(n.visits for n in nodes)
    best = max(root.children, key=lambda a: sum(n.visits for n in root.children[a]))
    # root.stats per slot: visits and the sum of backed-up values
    q = np.where(root.stats[:, 0] > 0, root.stats[:, 1] / np.maximum(root.stats[:, 0], 1), 0.0)
    return (best, counts, visits, np.array([_dead_counts(m) for m in died], dtype=np.int32),
            q.astype(np.float32))


def _new_rows():
    return {"states": [], "counts": [], "dead_counts": [], "visits": [], "q": [], "mask": [], "decision": []}


def play_search(scn, seed, iterations, net=None):
    """One battle played by search, leaves by net (None: rollouts). Returns its rows and its outcome (value,
    win, dead, dead mask, whether MAX_DECISIONS cut it off)"""
    seed_all(seed)
    state = GameState(scenario_battle(scn))
    rows = _new_rows()
    decisions = 0
    while decisions < MAX_DECISIONS and not state.is_terminal():
        mask = int(valid_action_mask(state.battle_array))
        if mask & (mask - 1):
            before = state.battle_array.copy()
            action, counts, visits, dead_counts, q = search_counts(state, iterations, net)
            rows["states"].append(before)
            rows["counts"].append(counts[ACTION_SLOT[action]])
            rows["dead_counts"].append(dead_counts[ACTION_SLOT[action]])
            rows["visits"].append(visits)
            rows["q"].append(q)
            rows["mask"].append(mask)
            rows["decision"].append(decisions)
        else:
            action = next(a for a, s in ACTION_SLOT.items() if mask >> s & 1)
        state.step(action)
        decisions += 1
    value, win, dead = evaluate_terminal(state.battle_array)
    return rows, (float(value), int(win), int(dead), int(dead_mask(state.battle_array)),
                  not state.is_terminal())


def play_bringup(scn, seed, rollouts=LABEL_ROLLOUTS):
    """One battle of today's rollout policy, a step at a time (rollout_arr with max_depth 1). Each state
    with a choice gets the outcome classes of `rollouts` rollouts from it. Returns its rows and its outcome
    like play_search"""
    seed_all(seed)
    battle = scenario_battle(scn)
    rows = _new_rows()
    decisions = 0
    while decisions < MAX_DECISIONS and not is_terminal_arr(battle):
        mask = int(valid_action_mask(battle))
        if mask & (mask - 1):
            counts = np.zeros(CLASSES, dtype=np.int32)
            died = []
            for _ in range(rollouts):
                end = battle.copy()
                _, win, dead = rollout_arr(end)
                counts[outcome_class(win, dead)] += 1
                if win and dead:
                    died.append(dead_mask(end))
            rows["states"].append(battle.copy())
            rows["counts"].append(counts)
            rows["dead_counts"].append(_dead_counts(died))
            rows["visits"].append(np.zeros(N_SLOTS, dtype=np.int32))
            rows["q"].append(np.zeros(N_SLOTS, dtype=np.float32))
            rows["mask"].append(mask)
            rows["decision"].append(decisions)
        rollout_arr(battle, 1)
        decisions += 1
    value, win, dead = evaluate_terminal(battle)
    return rows, (float(value), int(win), int(dead), int(dead_mask(battle)), not is_terminal_arr(battle))


# ─── shards ─────────────────────────────────────────────────────────────────────

def _meta(mode, split, iterations, extra=None):
    meta = {
        "format": SHARD_FORMAT, "layout_hash": layout_hash(), "engine_hash": source_hash(ENGINE_DIRS),
        "mode": mode, "split": split, "iterations": iterations if mode == "search" else 0,
        "label_rollouts": LABEL_ROLLOUTS if mode == "bringup" else 0, "classes": list(CLASS_NAMES),
    }
    meta.update(extra or {})
    return meta


def write_shard(path, data, meta):
    """data: the arrays read_shard returns. Written to a temporary file first, then renamed"""
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **data)
    os.replace(tmp, path)


def read_shard(path):
    """{name: array} plus "meta" (a dict). Raises ShardMismatch for another layout or format, warns
    when the engine changed since the shard was written"""
    with np.load(path, allow_pickle=False) as f:
        out = {k: f[k] for k in f.files}
    meta = json.loads(str(out["meta"]))
    if meta.get("format") not in READ_FORMATS:
        raise ShardMismatch(f"{path}: shard format {meta.get('format')}, this code reads {READ_FORMATS}")
    if meta.get("layout_hash") != layout_hash():
        raise ShardMismatch(f"{path}: written for battle layout {meta.get('layout_hash')}, "
                            f"this engine's is {layout_hash()}")
    if meta.get("engine_hash") != source_hash(ENGINE_DIRS):
        warnings.warn(f"{path}: the engine changed since this shard was written")
    out["meta"] = meta
    return out


def run_shard(run_dir, first_seed, count, mode, split, iterations, deadline=None, weights=None):
    """Plays seeds first_seed .. first_seed + count - 1 and writes their shard. Skips the task (returns
    None) when the shard exists or the deadline (time.time()) has passed. weights: a value network's file
    for the search's leaves (None: rollouts). Returns the shard's stats"""
    path = os.path.join(run_dir, f"{first_seed}.npz")
    if os.path.exists(path) or (deadline is not None and time.time() >= deadline):
        return None
    start = time.perf_counter()
    net = _net(weights) if weights else None
    stats = {"battles": 0, "wins": 0, "capped": 0, "dropped_decided": 0, "dropped_bench": 0}
    cols = {k: [] for k in ("states", "counts", "dead_counts", "visits", "q", "mask", "decision", "outcome",
                            "dead_mask", "seed", "split")}
    for seed in range(first_seed, first_seed + count):
        scn = data_scenario(seed, split)
        if _key(scn) in _bench_keys():
            stats["dropped_bench"] += 1
            continue
        if nearly_decided(scn, seed):
            stats["dropped_decided"] += 1
            continue
        if mode == "search":
            rows, (_, win, dead, died, capped) = play_search(scn, seed, iterations, net)
        else:
            rows, (_, win, dead, died, capped) = play_bringup(scn, seed)
        stats["battles"] += 1
        stats["wins"] += win
        stats["capped"] += int(capped)
        n = len(rows["states"])
        for k in ("states", "counts", "dead_counts", "visits", "q", "mask", "decision"):
            cols[k].extend(rows[k])
        cols["outcome"].extend([outcome_class(win, dead)] * n)
        cols["dead_mask"].extend([died] * n)
        cols["seed"].extend([seed] * n)
        cols["split"].extend([SPLITS.index(scn["split"])] * n)
    n = len(cols["states"])
    width = 12 * POK_LEN + FIELD_LEN
    data = {
        "states": np.array(cols["states"], dtype=np.int32).reshape(n, width),
        "counts": np.array(cols["counts"], dtype=np.int32).reshape(n, CLASSES),
        "dead_counts": np.array(cols["dead_counts"], dtype=np.int32).reshape(n, MY_SLOTS),
        "visits": np.array(cols["visits"], dtype=np.int32).reshape(n, N_SLOTS),
        "q": np.array(cols["q"], dtype=np.float32).reshape(n, N_SLOTS),
        "mask": np.array(cols["mask"], dtype=np.int32),
        "decision": np.array(cols["decision"], dtype=np.int16),
        "outcome": np.array(cols["outcome"], dtype=np.int8),
        "dead_mask": np.array(cols["dead_mask"], dtype=np.int8),
        "seed": np.array(cols["seed"], dtype=np.int64),
        "split": np.array(cols["split"], dtype=np.int8),
    }
    stats["states"] = n
    stats["seconds"] = time.perf_counter() - start
    meta = _meta(mode, split, iterations, {
        "first_seed": first_seed, "seeds": count, "weights_hash": weights_hash(weights) if weights else None,
        **stats})
    os.makedirs(run_dir, exist_ok=True)
    write_shard(path, data, meta)
    stats["bytes"] = os.path.getsize(path)
    return stats


def run_shard_task(task):
    """run_shard on a tuple, for a worker pool"""
    return run_shard(*task)
