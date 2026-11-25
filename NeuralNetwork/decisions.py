"""The decision set (NN_PLAN Step 10a): held-out positions where the action matters, with long searches as the
reference, and search settings scored on it. The command line is NeuralNetwork/make_decisions.py.

A position is a turn decision of a battle no network trained on (trainset.is_val), one per battle. The
reference is REF_RUNS searches of REF_ITERATIONS at each of REF_C, so it favours no single c: an action's
value is the mean of its q over them. Every action counts by its own value. Two attacks that get the same KO
have the same value, so picking between them costs nothing and no grouping of the attacks is needed.

Two tempting picks, neither of them a search: the one-move look (the network's value after the action, mean of
LOOK_SAMPLES) and the hardest-hitting attack. Labels (label_of):

  out      the best value isn't between IN_PLAY, the battle is about lost or won
  flat     no action is more than MATTERS below the best
  hard     a tempting pick loses MATTERS or more, by each c's searches on their own
  obvious  no tempting pick loses MATTERS, by each c's searches on their own
  unclear  the rest, the references disagree

The set keeps hard positions, HARD_PER_KIND for each kind of best action (attack, status move, switch), and
OBVIOUS obvious ones so a change that breaks the easy decisions shows. The counts of every label among the
candidates are kept too, for the natural mix.

A score is the value lost (the best action's value minus the picked one's) and the share of mistakes (picks
that lose MATTERS or more). The tempting picks are what hard was chosen by, so their own numbers on it look
worse than they are. Each c's reference leans towards its own c, so the hard positions are also scored against
each alone, with the big mistakes (picks that lose BIG or more) and how often an arm's searches pick the same.
"""
import json
import multiprocessing as mp
import os
import random
import numpy as np
from Models.constants import (
    _BATTLEPHASE_TURN_START, _FIELD_MY_POK, _FIELD_PHASE, _MOVE_CATEGORY, _MOVECATEGORY_STATUS,
)
from Models.helper import ActionType
from Models.idx_const import MOVE_STRIDE, POK_LEN, Pok
from NeuralNetwork.arena import Agent, _apply, _init_worker, _net, mean_ci, search, seed_all
from NeuralNetwork.datagen import read_shard, search_counts, weights_hash
from NeuralNetwork.models import MOVE_DYN_NAMES, MOVE_LEN, MOVE_STATIC_LEN, MOVES_OFFSET, N_MOVES, layout_hash
from NeuralNetwork.scenarios import SPLITS
from NeuralNetwork.trainset import encode_all, is_val, shard_paths
from SearchEngine.mcts_eval import evaluate_terminal
from SearchEngine.models import ACTION_ORDER, ACTION_SLOT, N_SLOTS, GameState

KINDS = ("attack", "status", "switch")
LABELS = ("out", "flat", "hard", "obvious", "unclear")
FORMAT = 1
IN_PLAY = (0.05, 0.95)
MATTERS = 0.02          # (your call, 2026-11-23) about 2 points of win chance
BIG = 0.10              # a big mistake: the search missed the strategy
REF_C = (0.3, 0.1)
REF_RUNS = 2            # searches per c
REF_ITERATIONS = 40_000
LOOK_SAMPLES = 8
HARD_PER_KIND = 350
OBVIOUS = 450
PREFILTER = (0.03, 0.97)  # stored q at 1,000 iterations: a candidate outside isn't worth a long search
REF_SEED = 60_000_000
SCORE_SEED = 70_000_000
_CATEGORY_COLS = tuple(Pok.MOVE1_ID + i * MOVE_STRIDE + _MOVE_CATEGORY for i in range(N_MOVES))
_DAMAGE_COLS = MOVES_OFFSET + np.arange(N_MOVES) * MOVE_LEN + MOVE_STATIC_LEN + MOVE_DYN_NAMES.index("damage")


class SetMismatch(ValueError):
    """The set was made for another battle_array layout or format"""


# ─── positions ──────────────────────────────────────────────────────────────────

def valid_slots(masks):
    """(n, N_SLOTS) bool from valid_action_mask bitmasks"""
    return ((np.asarray(masks)[:, None] >> np.arange(N_SLOTS)) & 1).astype(bool)


def action_kinds(states):
    """(n, N_SLOTS) indexes into KINDS: what each action is for my active Pokemon. Struggle is an attack"""
    rows = np.arange(states.shape[0])
    base = states[:, _FIELD_MY_POK] * POK_LEN
    kinds = np.full((states.shape[0], N_SLOTS), KINDS.index("switch"))
    for i in range(N_MOVES):
        status = states[rows, base + _CATEGORY_COLS[i]] == _MOVECATEGORY_STATUS
        kinds[:, i] = np.where(status, KINDS.index("status"), KINDS.index("attack"))
    kinds[:, ACTION_SLOT[(ActionType.MOVE, 10)]] = KINDS.index("attack")
    return kinds


def hardest_attacks(states, masks):
    """Per state the valid move slot with the most expected damage (the encoder's), -1 without one"""
    feats, _, _, _ = encode_all(states)
    damage = np.where(valid_slots(masks)[:, :N_MOVES], feats[:, _DAMAGE_COLS], 0.0)
    return np.where(damage.max(1) > 0, damage.argmax(1), -1)


def one_move_look(state, mask, net, samples=LOOK_SAMPLES):
    """(N_SLOTS,) the network's value after each valid action, the mean of that many tries, NaN elsewhere"""
    out = np.full(N_SLOTS, np.nan)
    for s in range(N_SLOTS):
        if mask >> s & 1:
            values = []
            for _ in range(samples):
                after = state.clone()
                after.step(ACTION_ORDER[s])
                over = after.is_terminal()
                values.append(evaluate_terminal(after.battle_array)[0] if over
                              else net.leaf_value(after.battle_array)[0])
            out[s] = np.mean(values)
    return out


def reference_values(refs):
    """(N_SLOTS,) the mean of (len(REF_C), REF_RUNS, N_SLOTS) reference values, -inf where never visited"""
    return np.where(np.isnan(refs).all((0, 1)), -np.inf, _mean(refs, (0, 1)))


def _mean(x, axis):
    """Mean over the visited (not NaN) entries, NaN without one"""
    n = (~np.isnan(x)).sum(axis)
    return np.where(n > 0, np.nansum(x, axis) / np.maximum(n, 1), np.nan)


def lost(values, pick):
    """What the pick loses against the best of these values, 0 for no pick (-1)"""
    return float(np.max(values) - values[pick]) if pick >= 0 else 0.0


def label_of(refs, picks):
    """A position's label (see the module doc) and its best slot, from its reference values and the tempting
    picks (-1 for none)"""
    values = reference_values(refs)
    best = int(values.argmax())
    seen = values[np.isfinite(values)]
    if not IN_PLAY[0] < values[best] < IN_PLAY[1]:
        return "out", best
    if seen.max() - seen.min() < MATTERS:
        return "flat", best
    by_c = [reference_values(refs[c:c + 1]) for c in range(refs.shape[0])]
    losses = [[lost(v, p) >= MATTERS for v in by_c] for p in picks]
    if any(all(row) for row in losses):
        return "hard", best
    return ("unclear" if any(any(row) for row in losses) else "obvious"), best


def candidates(runs, count, seed=0):
    """Up to count held-out turn decisions, one per battle, from the data runs' shards in a drawn order. The
    stored q has to be in PREFILTER. Returns dicts: id, state, mask, split, seed, run"""
    rng = random.Random(seed)
    paths = [(run, p) for run in runs for p in shard_paths([run])]
    rng.shuffle(paths)
    out = []
    for run, path in paths:
        shard = read_shard(path)
        best = shard["q"].max(1, initial=0.0) if shard["q"].shape[0] else np.zeros(0)
        ok = (is_val(shard["seed"]) & (shard["states"][:, _FIELD_PHASE] == _BATTLEPHASE_TURN_START)
              & (best > PREFILTER[0]) & (best < PREFILTER[1]))
        for battle in np.unique(shard["seed"][ok]):
            row = rng.choice(np.flatnonzero(ok & (shard["seed"] == battle)).tolist())
            out.append({"id": len(out), "state": shard["states"][row].copy(), "mask": int(shard["mask"][row]),
                        "split": int(shard["split"][row]), "seed": int(battle), "run": run})
            if len(out) == count:
                return out
    return out


# ─── making the set ─────────────────────────────────────────────────────────────

def examine(task):
    """(candidate, weights, iterations) -> the candidate with its label, and unless the first search already
    says out or flat, its reference values, kind and tempting picks"""
    cand, weights, iterations = task
    net = _net(weights)
    state = GameState(cand["state"])
    states = cand["state"][None]
    refs = np.full((len(REF_C), REF_RUNS, N_SLOTS), np.nan)
    try:
        for r in range(REF_RUNS):
            for c, tree_c in enumerate(REF_C):
                _apply(Agent("reference", 0.0, "network", c=tree_c, weights=weights))
                seed_all(REF_SEED + cand["id"] * 10 + r * len(REF_C) + c)
                _, _, visits, _, q = search_counts(state, iterations, net)
                refs[c, r] = np.where(visits > 0, q, np.nan)
                if r == 0 and c == 0:
                    label, _ = label_of(refs[:1, :1], ())
                    if label in ("out", "flat"):
                        return cand | {"label": label}
    finally:
        _apply(Agent("defaults", 0.0))
    seed_all(REF_SEED + cand["id"] * 10 + 9)
    look = one_move_look(state, cand["mask"], net)
    picks = (int(np.nanargmax(look)), int(hardest_attacks(states, [cand["mask"]])[0]))
    label, best = label_of(refs, picks)
    return cand | {"label": label, "kind": int(action_kinds(states)[0, best]), "refs": refs, "look": picks[0],
                   "hardest": picks[1]}


def _full(kept):
    hard = [sum(r["label"] == "hard" and r["kind"] == k for r in kept) for k in range(len(KINDS))]
    return min(hard) >= HARD_PER_KIND and sum(r["label"] == "obvious" for r in kept) >= OBVIOUS


def _wanted(kept, row):
    if row["label"] == "hard":
        same = sum(r["label"] == "hard" and r["kind"] == row["kind"] for r in kept)
        return same < HARD_PER_KIND
    return row["label"] == "obvious" and sum(r["label"] == "obvious" for r in kept) < OBVIOUS


def stratum(row):
    """Its name in the counts and the tables: hard by kind, or the label"""
    return f"hard {KINDS[row['kind']]}" if row["label"] == "hard" else row["label"]


def collect(cands, weights, workers, warm_scn, iterations=REF_ITERATIONS, progress=None):
    """Examines the candidates until the set is full. Returns (the rows kept, counts of every stratum among
    the candidates examined). workers 0: in this process"""
    tasks = [(c, weights, iterations) for c in cands]
    kept, counts = [], {}

    def take(results):
        for done, row in enumerate(results, 1):
            counts[stratum(row)] = counts.get(stratum(row), 0) + 1
            if _wanted(kept, row):
                kept.append(row)
            if progress:
                progress(done, len(tasks), counts, kept)
            if _full(kept):
                return

    if workers == 0:
        take(map(examine, tasks))
    else:
        counter = mp.Value("i", 0)
        with mp.Pool(workers, initializer=_init_worker, initargs=(counter, warm_scn, (weights,))) as pool:
            take(pool.imap_unordered(examine, tasks, chunksize=1))
    kept.sort(key=lambda r: r["id"])
    return kept, counts


def save_set(path, rows, counts, meta):
    """Writes the rows kept, through a temporary file"""
    data = {
        "states": np.array([r["state"] for r in rows], dtype=np.int32),
        "refs": np.array([r["refs"] for r in rows], dtype=np.float32),
        "run": np.array([r["run"] for r in rows]),
    }
    for key in ("id", "mask", "split", "kind", "look", "hardest"):
        data[key] = np.array([r[key] for r in rows], dtype=np.int32)
    data["seed"] = np.array([r["seed"] for r in rows], dtype=np.int64)
    data["hard"] = np.array([r["label"] == "hard" for r in rows])
    meta = {"format": FORMAT, "layout_hash": layout_hash(), "counts": counts, "kinds": KINDS} | meta
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **data)
    os.replace(tmp, path)


def load_set(path):
    """{name: array} plus "meta" (a dict). Raises SetMismatch for another layout or format"""
    with np.load(path, allow_pickle=False) as f:
        out = {k: f[k] for k in f.files}
    meta = json.loads(str(out["meta"]))
    if meta["format"] != FORMAT or meta["layout_hash"] != layout_hash():
        raise SetMismatch(f"{path}: format {meta['format']}, battle layout {meta['layout_hash']}. This "
                          f"code's are {FORMAT} and {layout_hash()}: make it again")
    out["meta"] = meta
    return out


def make_meta(runs, weights, iterations):
    """What the set was made from"""
    return {"runs": list(runs), "weights_hash": weights_hash(weights), "ref_c": REF_C, "ref_runs": REF_RUNS,
            "ref_iterations": iterations, "in_play": IN_PLAY, "matters": MATTERS}


# ─── scoring ────────────────────────────────────────────────────────────────────

def parse_arm(text, model_path, iterations):
    """An Agent from "today" or "c=0.1,root_c=0.5,puct=0.3,even=0.25,iterations=10000,model=who_all" (any of
    them). model_path gives a model name's weights file"""
    fields = {"iterations": iterations, "model": None}
    if text != "today":
        for part in text.split(","):
            key, _, value = part.partition("=")
            if key not in ("c", "root_c", "puct", "even", "iterations", "model") or not value:
                raise ValueError(f"arm {text!r}: {part!r} isn't c=, root_c=, puct=, even=, iterations= or "
                                 "model=")
            fields[key] = value if key == "model" else (int if key == "iterations" else float)(value)
    return Agent(text, 0.0, "network", c=fields.get("c"), root_c=fields.get("root_c"),
                 weights=model_path(fields["model"]), iterations=fields["iterations"],
                 puct=fields.get("puct"), even=fields.get("even"))


def score_task(task):
    """(key, state, agent, seed) -> (key, the slot the search plays)"""
    key, state, agent, seed = task
    try:
        net = _apply(agent)
        seed_all(seed)
        best, _, _ = search(GameState(state), 0.0, net, agent.iterations)
    finally:
        _apply(Agent("defaults", 0.0))
    return key, ACTION_SLOT[best]


def play_arms(data, agents, runs, workers, warm_scn, progress=None):
    """{agent name: (runs, n) slots played}, every arm with the same seeds. workers 0: in this process"""
    n = data["states"].shape[0]
    tasks = [((agent.name, run, i), data["states"][i], agent, SCORE_SEED + int(data["id"][i]) * 10 + run)
             for agent in agents for run in range(runs) for i in range(n)]
    picks = {agent.name: np.full((runs, n), -1) for agent in agents}

    def take(results):
        for done, ((name, run, i), slot) in enumerate(results, 1):
            picks[name][run, i] = slot
            if progress:
                progress(done, len(tasks))

    if workers == 0:
        take(map(score_task, tasks))
    else:
        counter = mp.Value("i", 0)
        weights = tuple(sorted({a.weights for a in agents}))
        with mp.Pool(workers, initializer=_init_worker, initargs=(counter, warm_scn, weights)) as pool:
            take(pool.imap_unordered(score_task, tasks, chunksize=4))
    return picks


def set_values(data):
    """(n, N_SLOTS) reference values, -inf where no search visited the action"""
    return np.array([reference_values(r) for r in data["refs"]])


def pick_losses(values, picks):
    """(runs, n) the value each pick loses"""
    best = values.max(1)
    return np.array([best - values[np.arange(len(best)), p] for p in picks])


def losses(values, picks):
    """Value lost per position, the mean over the runs of (runs, n) picks, and the share of them that are
    mistakes"""
    each = pick_losses(values, picks)
    return each.mean(0), (each >= MATTERS).mean(0)


def baselines(data, values):
    """{name: (value lost per position, mistakes per position)} of the picks that take no search"""
    out = {"one-move look": losses(values, data["look"][None])}
    hardest = data["hardest"]
    loss, mistake = losses(values, np.maximum(hardest, 0)[None])
    # Without an attack to pick, the score is the mean over the actions, like random's
    valid = np.isfinite(values)
    gaps = np.where(valid, values.max(1)[:, None] - np.where(valid, values, 0.0), 0.0)
    random_loss = gaps.sum(1) / valid.sum(1)
    random_mistake = ((gaps >= MATTERS) & valid).sum(1) / valid.sum(1)
    out["hardest attack"] = (np.where(hardest >= 0, loss, random_loss),
                             np.where(hardest >= 0, mistake, random_mistake))
    out["random"] = (random_loss, random_mistake)
    return out


def groups(data):
    """[(name, member positions)]: hard by kind, all hard, obvious"""
    out = [(f"hard {kind}", np.flatnonzero(data["hard"] & (data["kind"] == k)))
           for k, kind in enumerate(KINDS)]
    out.append(("hard", np.flatnonzero(data["hard"])))
    out.append(("obvious", np.flatnonzero(~data["hard"])))
    return out


def natural_weights(data):
    """Per position a weight that gives each stratum its share among the candidates with one of them"""
    counts = data["meta"]["counts"]
    weights = np.zeros(data["states"].shape[0])
    for name, members in groups(data):
        if name != "hard" and len(members):
            weights[members] = counts.get(name, 0) / len(members)
    return weights / max(weights.sum(), 1e-12)


def _cell(values):
    mean, half = mean_ci(list(values))
    return f"{mean:.4f} ± {half:.4f}"


def report(data, picks, title):
    """The score as markdown: value lost and mistakes by group, then each arm's saving against the first"""
    values = set_values(data)
    arms = {name: losses(values, p) for name, p in picks.items()}
    parts = [g for g in groups(data) if len(g[1])]
    head = "| Pick by | " + " | ".join(f"{name} ({len(m)})" for name, m in parts) + " | Natural mix |"
    rule = "| --- " * (len(parts) + 2) + "|"
    mix = natural_weights(data)
    lines = [f"## {title}", "", f"Value lost ± 95% CI, mistakes (picks that lose {MATTERS:g} or more). "
             "Natural mix: hard and obvious positions in the candidates' shares.", "", head, rule]
    for name, (loss, mistake) in (baselines(data, values) | arms).items():
        cells = [f"{_cell(loss[m])}, {100 * mistake[m].mean():.0f}%" for _, m in parts]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {(mix * loss).sum():.4f} |")
    names = list(arms)
    if len(names) > 1:
        first = arms[names[0]][0]
        lines += ["", f"Value saved against {names[0]}, paired.", "", head.replace("Pick by", "Arm"), rule]
        for name in names[1:]:
            saved = first - arms[name][0]
            cells = [_signed(saved[m]) for _, m in parts]
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {(mix * saved).sum():+.4f} |")
    if data["hard"].any():
        lines += ["", *_by_reference(data, picks)]
    return "\n".join(lines) + "\n"


def _by_reference(data, picks):
    """report's table of the hard positions scored against both references and each c's alone"""
    hard = np.flatnonzero(data["hard"])
    refs = {"both": data["refs"]} | {f"TREE_C {c:g}": data["refs"][:, k:k + 1] for k, c in enumerate(REF_C)}
    each = {}
    for ref, searches in refs.items():
        values = np.array([reference_values(r) for r in searches[hard]])
        each[ref] = {arm: pick_losses(values, p[:, hard]) for arm, p in picks.items()}
    first = next(iter(picks))
    lines = [f"Hard positions by reference: value saved against {first}, mistakes, big mistakes ({BIG:g} or "
             "more lost). Same pick: every search of a position picks the same action.", "",
             "| Arm | Same pick | " + " | ".join(refs) + " |", "| --- " * (len(refs) + 2) + "|"]
    for arm, p in picks.items():
        same = (p[:, hard] == p[0, hard]).all(0).mean()
        cells = [f"{_signed((e[first] - e[arm]).mean(0))}, {100 * (e[arm] >= MATTERS).mean():.1f}%, "
                 f"{100 * (e[arm] >= BIG).mean():.1f}%" for e in each.values()]
        lines.append(f"| {arm} | {100 * same:.0f}% | " + " | ".join(cells) + " |")
    return lines


def _signed(values):
    mean, half = mean_ci(list(values))
    return f"{mean:+.4f} ± {half:.4f}"


def summary(data):
    """The set in a few lines: its positions by group and split, and the candidates' labels"""
    counts = data["meta"]["counts"]
    total = max(sum(counts.values()), 1)
    by_split = ", ".join(f"{name} {int((data['split'] == k).sum())}" for k, name in enumerate(SPLITS))
    return "\n".join([
        ", ".join(f"{name} {len(m)}" for name, m in groups(data)),
        f"By split: {by_split}",
        f"{total} candidates examined: " + ", ".join(f"{k} {v} ({100 * v / total:.0f}%)"
                                                     for k, v in sorted(counts.items())),
    ])
