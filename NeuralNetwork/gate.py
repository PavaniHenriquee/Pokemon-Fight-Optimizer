"""Gate 1 (NN_PLAN Step 6): the network against a 16-rollout estimate on held-out scenarios.

Both predict each held-out state's outcome, and both are scored against the battle's real outcome:
- Brier on win: (P(win) - won)^2
- value error: (predicted value - real value)^2, the real one trainset.real_values (worths in, no turn
  penalty), the network's inference.outcome_value without the turn penalty, the rollouts' their mean real
  value
- calibration: states in ten equal-count groups by predicted win %, mean prediction against the share won.
- death Brier, reported but not part of the gate: over my Pokemon alive at the state, (P(win and it dies) -
  whether it did)^2
Differences are paired by state and their 95% CI is over battles (a battle's states are averaged first),
since states of one battle aren't independent.

The network is the shipped njit forward (inference.network_outputs), not torch. The rollout estimate is
today's rollout_arr from a copy of the state, 16 times, seeded by the row, computed on pinned workers and
cached per shard under .nn_data/<run>/rollouts16w/ (the classes, the mean real value and per Pokemon of mine
the share won with it dead).

onpolicy_calibration is Step 8's check on a loop generation's held-out rows: calibration only, no rollouts,
also by how many decisions in a row had left the foe's HP where it was (the stalls the network overrates).
"""
import multiprocessing as mp
import os
import numpy as np
import psutil
from Models.constants import _POK_CURRENT_HP, _POK_ID
from Models.idx_const import POK_LEN
from NeuralNetwork import arena
from NeuralNetwork.datagen import LABEL_ROLLOUTS, data_scenario, outcome_class
from NeuralNetwork.inference import HALF, network_outputs
from NeuralNetwork.scenarios import SPLITS, scenario_battle
from NeuralNetwork.trainset import concat_rows, load_rows, real_values
from NeuralNetwork.weights import CLASSES
from SearchEngine.mcts_eval import rollout_arr

CACHE = "rollouts16w"
CACHE_KEYS = {"counts": "rollouts", "values": "roll_value", "dead": "roll_dead"}  # in the file: in the rows
DECILES = 10
CALIBRATION_POINTS = 5.0  # the gate: every decile within 5 points
_BITS = np.arange(HALF)
_ID_COLS = _BITS * POK_LEN + _POK_ID
_HP_COLS = _BITS * POK_LEN + _POK_CURRENT_HP


def row_seed(seed, decision):
    """The RNG seed of a row's rollouts (fits Numba's 32-bit seed)"""
    return int((int(seed) * 1009 + int(decision)) % (2 ** 32))


def rollout_stats(state, seed, n=LABEL_ROLLOUTS):
    """n of today's rollouts from a copy of state: their outcome classes, their mean real value and per
    Pokemon of mine (battle_array index) the share that won with it dead"""
    arena.seed_all(seed)
    classes = np.zeros(n, dtype=np.int64)
    masks = np.zeros(n, dtype=np.int64)
    for r in range(n):
        end = state.copy()
        _, win, dead = rollout_arr(end)
        classes[r] = outcome_class(win, dead)
        masks[r] = arena.dead_mask(end) if win else 0
    counts = np.bincount(classes, minlength=CLASSES).astype(np.int32)
    value = real_values(np.repeat(state[None], n, 0), classes, masks).mean()
    return counts, value, ((masks[:, None] >> _BITS) & 1).mean(0)


def _cache_path(shard):
    folder, name = os.path.split(shard)
    return os.path.join(folder, CACHE, name)


def _rollout_task(shard):
    path = _cache_path(shard)
    if not os.path.exists(path):
        rows = load_rows(shard, val=True)
        stats = [rollout_stats(s, row_seed(seed, d))
                 for s, seed, d in zip(rows["states"], rows["seed"], rows["decision"])]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(path + ".tmp.npz",
                            counts=np.array([s[0] for s in stats], dtype=np.int32).reshape(-1, CLASSES),
                            values=np.array([s[1] for s in stats], dtype=np.float64),
                            dead=np.array([s[2] for s in stats], dtype=np.float64).reshape(-1, HALF))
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
    rollout_stats(scenario_battle(data_scenario(0, SPLITS[0])), 1, 1)


def rollout_baseline(shards, workers=8, progress=None):
    """Fills the per-shard cache of 16-rollout stats for every held-out row (in this process when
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


def _join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def held_out(shards):
    """The held-out rows of the shards, with the cached rollout stats (CACHE_KEYS' names)"""
    parts = []
    for shard in shards:
        rows = load_rows(shard, val=True)
        with np.load(_cache_path(shard)) as f:
            cached = {name: f[key] for key, name in CACHE_KEYS.items()}
        parts.append((rows, cached))
    out = concat_rows([p[0] for p in parts])
    return out | _join([p[1] for p in parts])


def held_out_scored(shards, w, dims):
    """(the network's outputs, held_out's rows without the states but with each row's real value, which of
    my Pokemon are alive and which of them ended dead in a win), one shard's states in memory at a time"""
    nets, parts = [], []
    for shard in shards:
        rows = held_out([shard])
        states = rows.pop("states")
        probs, value, dead = network_outputs(states, w, dims)
        nets.append({"probs": probs, "value": value, "dead": dead})
        won = rows["outcome"] > 0
        rows["real_value"] = real_values(states, rows["outcome"], rows["dead_mask"])
        rows["alive"] = (states[:, _ID_COLS] != 0) & (states[:, _HP_COLS] > 0)
        rows["died"] = won[:, None] & (((rows["dead_mask"].astype(np.int64)[:, None] >> _BITS) & 1) == 1)
        parts.append(rows)
    return _join(nets), _join(parts)


# ─── scoring ────────────────────────────────────────────────────────────────────

def errors(probs, value, dead, rows):
    """Per-state squared errors (Brier on win, value error), and the death Brier over the Pokemon of mine
    alive at the state, flattened"""
    won = (rows["outcome"] > 0).astype(np.float64)
    return ((1.0 - probs[:, 0] - won) ** 2, (value - rows["real_value"]) ** 2,
            ((dead - rows["died"]) ** 2)[rows["alive"]])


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


QUIET_GROUPS = ((0, 0), (1, 2), (3, 5), (6, 9), (10, None))  # decisions in a row that didn't hurt the foe
_FOE_HP_COLS = (HALF + _BITS) * POK_LEN + _POK_CURRENT_HP


def quiet_runs(states, seeds, decisions):
    """Per row, how many of its battle's stored decisions in a row before it left the foe's party HP where it
    was. Decisions with one valid action aren't stored, so one counts with the stored decision before it"""
    foe = np.maximum(states[:, _FOE_HP_COLS], 0).sum(1)
    out = np.zeros(len(seeds), dtype=np.int64)
    order = np.lexsort((decisions, seeds))
    for prev, cur in zip(order[:-1], order[1:]):
        if seeds[cur] == seeds[prev]:
            out[cur] = out[prev] + 1 if foe[cur] >= foe[prev] else 0
    return out


def onpolicy_calibration(shards, w, dims):
    """The network's win estimate against the real outcome on the shards' held-out rows, so on positions the
    run's search played (NN_PLAN Step 8): ten equal-count deciles, the QUIET_GROUPS, and the calibration
    error, the deciles' distance from the real share in points, weighted by states"""
    p_win, won, quiet, seeds = [], [], [], []
    for shard in shards:
        rows = load_rows(shard, val=True)
        if not len(rows["outcome"]):
            continue
        probs, _, _ = network_outputs(rows["states"], w, dims)
        p_win.append(1.0 - probs[:, 0])
        won.append((rows["outcome"] > 0).astype(np.float64))
        quiet.append(quiet_runs(rows["states"], rows["seed"], rows["decision"]))
        seeds.append(rows["seed"])
    p_win, won, quiet = np.concatenate(p_win), np.concatenate(won), np.concatenate(quiet)
    # Plain floats and ints, so the loop's state.json can hold them
    deciles = [(float(100 * p_win[g].mean()), float(100 * won[g].mean()), len(g))
               for g in np.array_split(np.argsort(p_win, kind="stable"), DECILES) if len(g)]
    groups = []
    for low, high in QUIET_GROUPS:
        sel = (quiet >= low) & (quiet <= (high if high is not None else quiet.max()))
        if sel.any():
            label = f"{low}+" if high is None else str(low) if low == high else f"{low}-{high}"
            groups.append((label, int(sel.sum()), float(100 * p_win[sel].mean()),
                           float(100 * won[sel].mean())))
    return {"states": len(won), "battles": len(np.unique(np.concatenate(seeds))), "deciles": deciles,
            "quiet": groups, "error": sum(n * abs(a - b) for a, b, n in deciles) / len(won)}


def score(net, rows):
    """Gate 1's numbers for one set of rows, net held_out_scored's network outputs"""
    roll = rows["rollouts"].astype(np.float64)
    roll_probs = roll / roll.sum(1, keepdims=True)
    outcome = rows["outcome"].astype(np.int64)
    net_probs = net["probs"]
    net_b, net_v, net_d = errors(net_probs, net["value"], net["dead"], rows)
    roll_b, roll_v, roll_d = errors(roll_probs, rows["roll_value"], rows["roll_dead"], rows)
    p = np.clip(net_probs[np.arange(len(outcome)), outcome], 1e-12, 1.0)
    net_cal = calibration(net_probs, outcome)
    return {
        "states": len(outcome), "battles": len(np.unique(rows["seed"])),
        "won": float((outcome > 0).mean()),
        "net_brier": float(net_b.mean()), "roll_brier": float(roll_b.mean()),
        "net_value": float(net_v.mean()), "roll_value": float(roll_v.mean()),
        "brier_diff": paired_ci(net_b - roll_b, rows["seed"]),
        "value_diff": paired_ci(net_v - roll_v, rows["seed"]),
        "net_death": float(net_d.mean()) if net_d.size else 0.0,
        "roll_death": float(roll_d.mean()) if roll_d.size else 0.0,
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
             "| Value err net | Value err rollouts | Diff (95% CI) | Death Brier net | Death Brier rollouts "
             "| Calibrated | Gate 1 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, s in scores.items():
        b, v = s["brier_diff"], s["value_diff"]
        lines.append(
            f"| {name} | {s['battles']} | {s['states']:,} | {s['won']:.0%} | {s['net_brier']:.4f} "
            f"| {s['roll_brier']:.4f} | {b[0]:+.4f} ({b[1]:+.4f}, {b[2]:+.4f}) | {s['net_value']:.4f} "
            f"| {s['roll_value']:.4f} | {v[0]:+.4f} ({v[1]:+.4f}, {v[2]:+.4f}) | {s['net_death']:.4f} "
            f"| {s['roll_death']:.4f} | {'yes' if s['calibrated'] else 'no'} "
            f"| {'pass' if passes(s) else 'fail'} |")
    for name, s in scores.items():
        lines += ["", f"Calibration, {name} (predicted win % against won %, equal-count deciles):", "",
                  "| Decile | States | Net predicted | Won | Rollouts predicted | Won |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for i, (a, r) in enumerate(zip(s["net_calibration"], s["roll_calibration"])):
            lines.append(f"| {i + 1} | {a[2]:,} | {a[0]:.1f} | {a[1]:.1f} | {r[0]:.1f} | {r[1]:.1f} |")
    return "\n".join(lines) + "\n"


def score_by_split(net, rows):
    """{"All": score, split name: score, ...}, splits only when there's more than one"""
    out = {"All": score(net, rows)}
    present = np.unique(rows["split"])
    if len(present) > 1:
        for k in present:
            sel = rows["split"] == k
            out[SPLITS[k]] = score({key: v[sel] for key, v in net.items()},
                                   {key: v[sel] for key, v in rows.items()})
    return out
