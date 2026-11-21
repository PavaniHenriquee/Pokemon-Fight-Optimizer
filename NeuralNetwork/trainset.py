"""Training rows from datagen's shards (NN_PLAN Step 6): which rows are held out, and rows encoded for the
network. numpy and njit only, so Gate 1's rollout workers never import torch.

The split is by scenario: a row is validation when its seed hashes to VAL_SHARE's bucket, so every state of
a battle lands on the same side, in every run and every split.
"""
import os
import numpy as np
from Utils.jit import njit
from Models.constants import _POK_WORTH
from Models.idx_const import POK_LEN, DEFAULT_WORTH
from NeuralNetwork.datagen import DATA_DIR, read_shard
from NeuralNetwork.inference import ALIVE, HALF, mask_classes
from NeuralNetwork.models import FEATS_LEN, IDS_LEN, SLOTS, POK_LEN_NN, POKS_OFFSET, encode
from NeuralNetwork.weights import CLASSES
from SearchEngine.mcts_eval import DEATH_STEP, DEATH_COST, MIN_WIN_VALUE

VAL_SHARE = 10  # one scenario in ten is held out
_HASH = np.uint64(0x9E3779B97F4A7C15)
ROW_KEYS = ("states", "counts", "outcome", "seed", "decision", "split", "dead_mask")
_BITS = np.arange(HALF)
_WORTH_COLS = np.arange(HALF) * POK_LEN + _POK_WORTH
_ALIVE_COLS = POKS_OFFSET + np.arange(HALF) * POK_LEN_NN + ALIVE


def is_val(seeds):
    """Whether each seed's scenario is held out"""
    h = (np.asarray(seeds).astype(np.uint64) * _HASH) >> np.uint64(32)
    return h % np.uint64(VAL_SHARE) == 0


def shard_paths(runs):
    """Every finished shard of the runs (folder names under .nn_data/), in seed order"""
    paths = []
    for run in runs:
        folder = os.path.join(DATA_DIR, run)
        if not os.path.isdir(folder):
            raise SystemExit(f"No data run {folder}")
        names = [f for f in os.listdir(folder) if f.endswith(".npz") and f[:-4].isdigit()]
        paths += [os.path.join(folder, f) for f in sorted(names, key=lambda f: int(f[:-4]))]
    return paths


def train_share(paths, share):
    """The first share of the shards, for a learning curve: whole battles, and a smaller share is part of a
    larger one"""
    if not 0 < share <= 1:
        raise ValueError(f"share {share} is not in (0, 1]")
    return paths[:max(1, int(np.ceil(len(paths) * share)))]


def count_rows(paths):
    """(train rows, validation rows), reading only each shard's seeds"""
    train = val = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            v = int(is_val(f["seed"]).sum())
            val += v
            train += f["seed"].shape[0] - v
    return train, val


def load_rows(path, val):
    """One shard's training (val False) or validation (val True) rows, ROW_KEYS only"""
    data = read_shard(path)
    keep = is_val(data["seed"]) == val
    return {k: data[k][keep] for k in ROW_KEYS}


def concat_rows(parts):
    """ROW_KEYS arrays of several load_rows results joined"""
    return {k: np.concatenate([p[k] for p in parts]) for k in ROW_KEYS}


@njit
def encode_rows(states, feats, ids, slot_maps, allowed):
    """encode per row, plus the classes mask_classes allows for it"""
    probs = np.empty(CLASSES, dtype=np.float32)
    for i in range(states.shape[0]):
        encode(states[i], feats[i], ids[i], slot_maps[i])
        probs[:] = 1.0
        mask_classes(feats[i], slot_maps[i], probs)
        for c in range(CLASSES):
            allowed[i, c] = probs[c] > 0.0


def encode_all(states):
    """(feats, ids, slot_maps, allowed) for a block of battle_arrays"""
    n = states.shape[0]
    feats = np.zeros((n, FEATS_LEN), dtype=np.float32)
    ids = np.zeros((n, IDS_LEN), dtype=np.int32)
    slot_maps = np.zeros((n, SLOTS), dtype=np.int32)
    allowed = np.zeros((n, CLASSES), dtype=np.bool_)
    encode_rows(np.ascontiguousarray(states), feats, ids, slot_maps, allowed)
    return feats, ids, slot_maps, allowed


def real_values(states, outcome, dead_mask):
    """Each row's battle as evaluate_terminal scores it without the turn penalty: a loss 0, a clean win 1,
    else 1 less DEATH_STEP and DEATH_COST per DEFAULT_WORTH of the fainted ones' worth, floored"""
    died = (dead_mask.astype(np.int64)[:, None] >> _BITS) & 1
    cost = DEATH_COST * (states[:, _WORTH_COLS] * died).sum(1) / DEFAULT_WORTH
    dirty = np.maximum(MIN_WIN_VALUE, 1.0 - DEATH_STEP - cost)
    return np.where(outcome == 0, 0.0, np.where(outcome == 1, 1.0, dirty))


def my_slot_rows(states, feats, slot_maps, dead_mask):
    """Per row and slot of mine (the encoder's order): exists, alive, worth, and whether it ended dead"""
    index = slot_maps[:, :HALF]
    exists = index >= 0
    safe = np.where(exists, index, 0)
    worth = np.take_along_axis(states, safe * POK_LEN + _POK_WORTH, axis=1) * exists
    alive = feats[:, _ALIVE_COLS] > 0.5
    died = exists & (((dead_mask.astype(np.int64)[:, None] >> safe) & 1) == 1)
    return exists, alive, worth.astype(np.float32), died


def bits(mask):
    """(n, HALF) bools as one int bitmask per row"""
    return (mask.astype(np.int64) << _BITS).sum(1)


def soft_target(counts, outcome, allowed, lam):
    """lam of the battle's real class plus 1 - lam of the search's class shares for the chosen action,
    with classes that can't happen zeroed and the rest renormalized"""
    counts = counts.astype(np.float64)
    share = counts / np.maximum(counts.sum(1, keepdims=True), 1.0)
    onehot = np.zeros_like(share)
    onehot[np.arange(len(outcome)), outcome] = 1.0
    target = (lam * onehot + (1.0 - lam) * share) * allowed
    return (target / np.maximum(target.sum(1, keepdims=True), 1e-12)).astype(np.float32)
