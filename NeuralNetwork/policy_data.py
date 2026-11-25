"""The policy head's data (NN_PLAN Step 10c): positions from the loop's training battles with each action's
value from a longer search. The command line is NeuralNetwork/make_policy.py.

A position is one qualifying decision per training battle: the stored q's best value in BEST_Q and its best
and worst actions at least GAP apart. The decision set's battles are left out. It's searched again for
ITERATIONS with the network and the search's own UCB, so the actions' q don't come from a policy. Rows of
held-out battles (trainset.is_val) are in the data, and training leaves them out.

The target is each action's value, so no battle is played on from a position. Parts of PART positions are
written to .nn_data/<name>/part_XXXXX.npz as they finish, in a drawn order that doesn't change (SEED), so a
run stopped part way resumes.
"""
import json
import multiprocessing as mp
import os
import random
import time
import numpy as np
from NeuralNetwork.arena import Agent, _apply, _init_worker, seed_all
from NeuralNetwork.datagen import DATA_DIR, read_shard, search_counts, weights_hash
from NeuralNetwork.models import layout_hash
from NeuralNetwork.trainset import shard_paths
from SearchEngine.models import N_SLOTS, GameState

ITERATIONS = 10_000
PART = 1000
BEST_Q, GAP = (0.05, 0.95), 0.05
SEED = 110_000_000
ORDER_SEED = 10
KEYS = ("states", "mask", "split", "seed", "q", "q1k", "visits")


class DataMismatch(ValueError):
    """A part was made for another battle_array layout"""


def data_dir(name):
    """.nn_data/<name>"""
    return os.path.join(DATA_DIR, name)


def qualifying(shard):
    """(n,) bool, the rows whose stored q says the action matters (see the module doc)"""
    q, mask = shard["q"], shard["mask"]
    if not len(mask):
        return np.zeros(0, dtype=bool)
    valid = ((mask[:, None] >> np.arange(q.shape[1])) & 1).astype(bool) & (shard["visits"] > 0)
    best = np.where(valid, q, -np.inf).max(1)
    worst = np.where(valid, q, np.inf).min(1)
    return (best > BEST_Q[0]) & (best < BEST_Q[1]) & (best - worst >= GAP)


def candidates(runs, skip_seeds):
    """Yields the positions as dicts, one per battle, in an order that depends on the runs alone"""
    rng = random.Random(ORDER_SEED)
    paths = [(run, p) for run in runs for p in shard_paths([run])]
    rng.shuffle(paths)
    i = 0
    for run, path in paths:
        shard = read_shard(path)
        ok = qualifying(shard)
        for battle in np.unique(shard["seed"][ok]):
            row = rng.choice(np.flatnonzero(ok & (shard["seed"] == battle)).tolist())
            if int(battle) in skip_seeds:
                continue
            yield {"i": i, "state": shard["states"][row].copy(), "mask": int(shard["mask"][row]),
                   "split": int(shard["split"][row]), "seed": int(battle), "run": run,
                   "decision": int(shard["decision"][row]), "q1k": shard["q"][row].copy()}
            i += 1


def search_row(task):
    """(index, state, weights, iterations) -> (index, visits, q) per action slot"""
    i, state, weights, iterations = task
    try:
        net = _apply(Agent("teacher", 0.0, "network", weights=weights))
        seed_all(SEED + i)
        _, _, visits, _, q = search_counts(GameState(state), iterations, net)
    finally:
        _apply(Agent("defaults", 0.0))
    return i, visits, q


def done_parts(folder):
    """How many parts a run has written"""
    return len([f for f in os.listdir(folder) if f.startswith("part_") and f.endswith(".npz")])


def save_part(folder, part, batch, found, meta):
    """Writes one part through a temporary file. found: {index: (visits, q)}"""
    path = os.path.join(folder, f"part_{part:05d}.npz")
    tmp = path + ".tmp.npz"
    np.savez_compressed(
        tmp, meta=np.array(json.dumps(meta)),
        states=np.array([c["state"] for c in batch], dtype=np.int32),
        mask=np.array([c["mask"] for c in batch], dtype=np.int32),
        split=np.array([c["split"] for c in batch], dtype=np.int8),
        seed=np.array([c["seed"] for c in batch], dtype=np.int64),
        decision=np.array([c["decision"] for c in batch], dtype=np.int16),
        q1k=np.array([c["q1k"] for c in batch], dtype=np.float32),
        q=np.array([found[c["i"]][1] for c in batch], dtype=np.float32),
        visits=np.array([found[c["i"]][0] for c in batch], dtype=np.int32))
    os.replace(tmp, path)


def make(name, runs, weights, skip_seeds, warm_scn, workers=8, until=None, iterations=ITERATIONS,
         part_size=PART, max_parts=None, progress=None):
    """Adds parts to .nn_data/<name> until the time (time.time()) or the candidates run out. Returns the
    positions made in this run"""
    folder = data_dir(name)
    os.makedirs(folder, exist_ok=True)
    done = done_parts(folder)
    meta = {"layout_hash": layout_hash(), "weights_hash": weights_hash(weights), "iterations": iterations,
            "search": "UCB, TREE_C 0.3, ROOT_C 1.2", "runs": list(runs), "best_q": BEST_Q, "gap": GAP}
    made = part = 0
    counter = mp.Value("i", 0)
    with mp.Pool(workers, initializer=_init_worker, initargs=(counter, warm_scn, (weights,))) as pool:
        gen = candidates(runs, skip_seeds)
        while until is None or time.time() < until:
            batch = []
            for c in gen:
                batch.append(c)
                if len(batch) == part_size:
                    break
            if not batch or (max_parts is not None and part >= max_parts):
                break
            part += 1
            if part <= done:
                continue  # made before a restart, the order is the same
            found = {i: (visits, q) for i, visits, q in pool.imap_unordered(
                search_row, [(c["i"], c["state"], weights, iterations) for c in batch], chunksize=1)}
            save_part(folder, part - 1, batch, found, meta)
            made += len(batch)
            if progress:
                progress(made)
    return made


def load_parts(name, limit=None):
    """The positions of .nn_data/<name>'s parts joined, {key: array} for KEYS. Raises DataMismatch for another
    battle layout"""
    folder = data_dir(name)
    out = {}
    for f in sorted(f for f in os.listdir(folder) if f.startswith("part_") and f.endswith(".npz"))[:limit]:
        with np.load(os.path.join(folder, f), allow_pickle=False) as part:
            made_for = json.loads(str(part["meta"]))["layout_hash"]
            if made_for != layout_hash():
                raise DataMismatch(f"{folder}: battle layout {made_for}, this code's is {layout_hash()}")
            for key in KEYS:
                out.setdefault(key, []).append(part[key])
    if not out:
        raise SystemExit(f"No parts in {folder}")
    return {k: np.concatenate(v) for k, v in out.items()}


def action_values(rows):
    """(n, N_SLOTS) the searched value of each valid, visited action, -inf elsewhere"""
    valid = ((rows["mask"][:, None] >> np.arange(N_SLOTS)) & 1).astype(bool) & (rows["visits"] > 0)
    return np.where(valid, rows["q"], -np.inf)
