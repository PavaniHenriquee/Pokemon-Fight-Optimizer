"""Gate 1 (NN_PLAN Step 6): the network against a 16-rollout estimate on held-out scenarios.

Both predict each held-out state's 7 outcome classes, and both are scored against the battle's real outcome:
- Brier on win: (P(win) - won)^2
- value error: (predicted value - real value)^2, values from trainset.CLASS_VALUES
- calibration: states in ten equal-count groups by predicted win %, mean prediction against the share won.
Differences are paired by state and their 95% CI is over battles (a battle's states are averaged first),
since states of one battle aren't independent.

The network is the shipped njit forward (inference.evaluate), not torch. The rollout estimate is today's
rollout_arr from a copy of the state, 16 times, seeded by the row, computed on pinned workers and cached per
shard under .nn_data/<run>/rollouts16/.
"""
import multiprocessing as mp
import os
import numpy as np
import psutil
from NeuralNetwork import arena
from NeuralNetwork.datagen import LABEL_ROLLOUTS, data_scenario, outcome_class
from NeuralNetwork.inference import evaluate, new_buffers
from NeuralNetwork.scenarios import SPLITS, scenario_battle
from NeuralNetwork.trainset import CLASS_VALUES, concat_rows, load_rows
from NeuralNetwork.weights import CLASSES
from SearchEngine.mcts_eval import rollout_arr

CACHE = "rollouts16"
DECILES = 10
CALIBRATION_POINTS = 5.0  # the gate: every decile within 5 points


def row_seed(seed, decision):
    """The RNG seed of a row's rollouts (fits Numba's 32-bit seed)"""
    return int((int(seed) * 1009 + int(decision)) % (2 ** 32))


def rollout_counts(state, seed, n=LABEL_ROLLOUTS):
    """Outcome classes of n of today's rollouts from a copy of state"""
    arena.seed_all(seed)
    counts = np.zeros(CLASSES, dtype=np.int32)
    for _ in range(n):
        _, win, dead = rollout_arr(state.copy())
        counts[outcome_class(win, dead)] += 1
    return counts


def _cache_path(shard):
    folder, name = os.path.split(shard)
    return os.path.join(folder, CACHE, name)


def _rollout_task(shard):
    path = _cache_path(shard)
    if not os.path.exists(path):
        rows = load_rows(shard, val=True)
        counts = np.array([rollout_counts(s, row_seed(seed, d))
                           for s, seed, d in zip(rows["states"], rows["seed"], rows["decision"])],
                          dtype=np.int32).reshape(-1, CLASSES)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path + ".tmp.npz", counts=counts)
        os.replace(path + ".tmp.npz", path)
    return shard


def _init_worker(counter):
    """Pins the worker to its own physical core like the arena's, and loads the rollout from the cache"""
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    cpus = arena.core_cpus()
    proc = psutil.Process()
    proc.cpu_affinity([cpus[index % len(cpus)]])
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    rollout_counts(scenario_battle(data_scenario(0, SPLITS[0])), 1, 1)


def rollout_baseline(shards, workers=8, progress=None):
    """Fills the per-shard cache of 16-rollout counts for every held-out row (in this process when
    workers is 0)"""
    todo = [s for s in shards if not os.path.exists(_cache_path(s))]
    if not todo:
        return
    if workers == 0:
        for i, shard in enumerate(todo):
            _rollout_task(shard)
            if progress:
                progress(i + 1, len(todo))
        return
    counter = mp.Value("i", 0)
    with mp.Pool(workers, initializer=_init_worker, initargs=(counter,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(_rollout_task, todo, chunksize=1)):
            if progress:
                progress(i + 1, len(todo))


def held_out(shards):
    """The held-out rows of the shards, with the cached rollout counts as "rollouts" """
    parts = []
    for shard in shards:
        rows = load_rows(shard, val=True)
        with np.load(_cache_path(shard)) as f:
            rows["rollouts"] = f["counts"]
        parts.append(rows)
    out = concat_rows(parts)
    out["rollouts"] = np.concatenate([p["rollouts"] for p in parts])
    return out


def network_probs(states, w, dims):
    """The njit network's masked class probabilities per state"""
    feats, ids, slot_map, scratch, probs = new_buffers(dims)
    out = np.zeros((states.shape[0], CLASSES))
    for i in range(states.shape[0]):
        evaluate(np.ascontiguousarray(states[i]), w, dims, feats, ids, slot_map, scratch, probs)
        out[i] = probs
    return out


# ─── scoring ────────────────────────────────────────────────────────────────────

def errors(probs, outcome):
    """Per-state squared errors: (brier on win, value error)"""
    won = (outcome > 0).astype(np.float64)
    p_win = 1.0 - probs[:, 0]
    return (p_win - won) ** 2, (probs @ CLASS_VALUES - CLASS_VALUES[outcome]) ** 2


def paired_ci(diff, seeds):
    """Mean of a per-state difference with a 95% CI over battles"""
    _, inverse = np.unique(seeds, return_inverse=True)
    per_battle = np.bincount(inverse, diff) / np.bincount(inverse)
    mean = per_battle.mean()
    half = arena.Z_95 * per_battle.std(ddof=1) / np.sqrt(len(per_battle)) if len(per_battle) > 1 else np.inf
    return float(mean), float(mean - half), float(mean + half)


def calibration(probs, outcome):
    """Rows of (mean predicted win %, won %, states) for ten equal-count groups by predicted win"""
    p_win = 1.0 - probs[:, 0]
    won = (outcome > 0).astype(np.float64)
    order = np.argsort(p_win, kind="stable")
    rows = []
    for group in np.array_split(order, DECILES):
        if len(group):
            rows.append((100 * p_win[group].mean(), 100 * won[group].mean(), len(group)))
    return rows


def score(net_probs, rows):
    """Gate 1's numbers for one set of rows"""
    roll = rows["rollouts"].astype(np.float64)
    roll_probs = roll / roll.sum(1, keepdims=True)
    outcome = rows["outcome"].astype(np.int64)
    net_b, net_v = errors(net_probs, outcome)
    roll_b, roll_v = errors(roll_probs, outcome)
    p = np.clip(net_probs[np.arange(len(outcome)), outcome], 1e-12, 1.0)
    net_cal = calibration(net_probs, outcome)
    return {
        "states": len(outcome), "battles": len(np.unique(rows["seed"])),
        "won": float((outcome > 0).mean()),
        "net_brier": float(net_b.mean()), "roll_brier": float(roll_b.mean()),
        "net_value": float(net_v.mean()), "roll_value": float(roll_v.mean()),
        "brier_diff": paired_ci(net_b - roll_b, rows["seed"]),
        "value_diff": paired_ci(net_v - roll_v, rows["seed"]),
        "net_ce": float(-np.log(p).mean()),
        "net_calibration": net_cal, "roll_calibration": calibration(roll_probs, outcome),
        "calibrated": all(abs(a - b) <= CALIBRATION_POINTS for a, b, _ in net_cal),
    }


def passes(s):
    """Gate 1: lower Brier and value error than rollouts (CI of the difference below 0), and calibrated"""
    return s["brier_diff"][2] < 0 and s["value_diff"][2] < 0 and s["calibrated"]


def report(scores, title):
    """Markdown: one row per split plus the calibration tables"""
    lines = [f"## {title}", "",
             "| Split | Battles | States | Won | Brier net | Brier 16 rollouts | Diff (95% CI) "
             "| Value err net | Value err rollouts | Diff (95% CI) | Calibrated | Gate 1 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, s in scores.items():
        b, v = s["brier_diff"], s["value_diff"]
        lines.append(
            f"| {name} | {s['battles']} | {s['states']:,} | {s['won']:.0%} | {s['net_brier']:.4f} "
            f"| {s['roll_brier']:.4f} | {b[0]:+.4f} ({b[1]:+.4f}, {b[2]:+.4f}) | {s['net_value']:.4f} "
            f"| {s['roll_value']:.4f} | {v[0]:+.4f} ({v[1]:+.4f}, {v[2]:+.4f}) "
            f"| {'yes' if s['calibrated'] else 'no'} | {'pass' if passes(s) else 'fail'} |")
    for name, s in scores.items():
        lines += ["", f"Calibration, {name} (predicted win % against won %, equal-count deciles):", "",
                  "| Decile | States | Net predicted | Won | Rollouts predicted | Won |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for i, (a, r) in enumerate(zip(s["net_calibration"], s["roll_calibration"])):
            lines.append(f"| {i + 1} | {a[2]:,} | {a[0]:.1f} | {a[1]:.1f} | {r[0]:.1f} | {r[1]:.1f} |")
    return "\n".join(lines) + "\n"


def score_by_split(net_probs, rows):
    """{"All": score, split name: score, ...}, splits only when there's more than one"""
    out = {"All": score(net_probs, rows)}
    present = np.unique(rows["split"])
    if len(present) > 1:
        for k in present:
            sel = rows["split"] == k
            out[SPLITS[k]] = score(net_probs[sel], {key: v[sel] for key, v in rows.items()})
    return out
