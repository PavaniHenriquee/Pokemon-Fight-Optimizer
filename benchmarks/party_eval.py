"""Best party, Step 1 (docs/PARTY_PLAN.md): how well cheap estimates rank whole parties against played
battles, and what they cost. Nothing in the app changes.

    python -m benchmarks.party_eval rank          one box per split (9), 8 played battles a candidate.
                                                  About 10 minutes on 8 workers
    python -m benchmarks.party_eval rank --long   three boxes per split (27), 32 battles each. About 30
                                                  minutes: run it when the PC can stay busy
    python -m benchmarks.party_eval rank --smoke  two boxes, tiny budgets, in this process: does it run
    python -m benchmarks.party_eval worth         the box's worth and the member screen, timed for boxes
                                                  of 10, 20 and 40 before Roark. About 10 minutes
    python -m benchmarks.party_eval worth --sizes 60   the same for other sizes
Step 1b (the same with --long or --smoke):
    python -m benchmarks.party_eval leads         c0's six leads on one box per split: a first pass of 8
                                                  battles each, 32 in all on the close boxes. About 10
                                                  minutes. --long: three boxes per split, 16 and 128
                                                  battles (about 35 minutes)
    python -m benchmarks.party_eval big           boxes of 20 and 30, one per split: each way's pick,
                                                  played 16 times. About 10 minutes. --long: 20, 30 and
                                                  45, played 64 times (about 25 minutes)

Step 3 (docs/PARTY_PLAN.md), the same with --long or --smoke:
    python -m benchmarks.party_eval gate          boxes of 20 for each split's Gym Leader and for a fight
                                                  before it: a sampler scenario's team and other sampler
                                                  Pokemon of the split. The box's worth, then the picker
                                                  (SearchEngine/party.py), then every arm played 16 times.
                                                  About 10 minutes. --long: the Gym Leaders' boxes of 20,
                                                  the earlier fights' of 8 and 20, and of 20 raised
                                                  near the cap, 64 times (about 35 minutes)
The gate's arms (GATE_ARMS): the pick; the same six at their top (the cap, or before the Gym Leader the
highest level the fight can't take past it) and at their own levels (what the level rule costs, what the
level-ups add); the scenario's team as drawn; two random parties of six. Every battle also counts the
members that end it over the cap.

Leads are scored by the read, the app's search averaged over 1 to 8 seeds (200 and 1,000 iterations) or 1
to 2 (5,000), and the mean of 1 to 8 played battles at 200 iterations a decision. A big box's ways, after
a screen of every member's effect in the fight (worth's sub-battles, SCREEN_PER_MEMBER per member):
- "top 6": the six with the most effect
- "every 12": every party of the screen's first 12, the 200-iteration search, its best TOP again by the
  1,000-iteration search on RECHECK_SEEDS seeds
- "read cut 18": the same from the first 18, the read's best READ_KEEP first
- "12 + swaps": from every 12's pick, the best one-member swap with the whole box while one gains MARGIN
- "random 0" to "random 2": random parties of six
Each pick leads with the member the 200-iteration search on RECHECK_SEEDS seeds likes best in front (top 6
and random: the read's). Levels and items stay as the sampler drew them.

A box is the living members a run could have before a boss: the sampler's teams for that trainer merged,
one per evolution line, up to BOX members, each with the worth the sampler drew. Its candidates:
- "c0" to "c8": random parties of six, the first one leading
- "c0 lead k": c0 with its k-th member leading instead
- "c0 +3": c0 with every member up to RAISE levels higher (never over the split's cap), species and moves kept
Each candidate is played out by the app's search at a fixed budget (the network with its policy,
PLAY_ITERATIONS per decision) on the same seeds, and scored by:
- read: the network's value of the battle's start
- net N: an N-iteration search with the network, UCB (worth's sub-battle search): its most visited first
  move's value
- app N: the same with the policy, as the app searches
Every search estimate runs on two seeds: the first scores, the gap between the two is its noise. Times are
medians, so a process's first search, which compiles, doesn't count.
Writes benchmarks/results/<date>_party_eval_<part>.md and .json
"""
import argparse
import datetime as dt
import itertools
import json
import os
import random
import sys
import time

import numpy as np

from Utils.jit_cache import use_cache
from Utils.keep_awake import keep_awake

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")
WEIGHTS = os.path.join(_ROOT, "NeuralNetwork", "data", "loop_gen3_policy.npz")  # backend APP_WEIGHTS
RESULTS = os.path.join(_ROOT, "benchmarks", "results")

BOX = 12
COMPOSITIONS = 9
RAISE = 3
SEARCHES = (("net", 50), ("net", 200), ("app", 200), ("app", 1000))
ESTIMATES = ("read",) + tuple(f"{kind} {n}" for kind, n in SEARCHES)
_SEED = 7_300_000
# (splits, boxes per split, played battles per candidate, iterations per decision of a played battle)
_PLANS = {"smoke": (2, 1, 2, 30), "default": (None, 1, 8, 1000), "long": (None, 3, 32, 1000)}
SPREAD = 0.1  # a box whose candidates' played values all lie closer than this (all win, or all lose) is out


# ─── boxes and candidates ───────────────────────────────────────────────────────

def bosses(split):
    """The split's bosses the engine can run"""
    from DataBase.support import trainer_lacks
    from NeuralNetwork.scenarios import TRAINERS, is_boss
    return sorted(t for t, e in TRAINERS.items() if e["split"] == split and is_boss(t)
                  and not trainer_lacks(e["team"], e.get("trainer_items", [])))


def make_box(split, index, size=BOX):
    """A box for one of the split's bosses: the sampler's teams for that trainer merged, one per evolution
    line. {"key", "trainer", "split", "starter", "player", "box"}"""
    from NeuralNetwork.scenarios import draw_scenario, line_of
    rng = random.Random(f"party|{split}|{index}|{size}")
    trainer = rng.choice(bosses(split))
    first, box, lines = None, [], set()
    for _ in range(4 * size):
        scn = draw_scenario(rng, trainer=trainer, size=6)
        first = first or scn
        for mon in scn["my_team"]:
            if line_of(mon["name"]) not in lines and len(box) < size:
                lines.add(line_of(mon["name"]))
                box.append(mon)
        if len(box) >= size:
            break
    return {"key": f"{split}-{index}", "trainer": trainer, "split": split, "starter": first["starter"],
            "player": first["player"], "box": box}


def _raised(mon, split):
    from DataBase.loader import pkDB
    from NeuralNetwork.scenarios import SPLIT_TOP
    from Utils.exp_tables import EXP_TABLE, MAX_LEVEL
    level = max(mon["level"], min(MAX_LEVEL, SPLIT_TOP[split], mon["level"] + RAISE))
    out = dict(mon, level=level)
    if level != mon["level"] and mon.get("exp") is not None:
        out["exp"] = int(EXP_TABLE[pkDB[mon["name"]]["growth"], level])  # the new level's start
    return out


def candidates(box):
    """{name: party in order}, see the module's docstring"""
    rng = random.Random(f"party|{box['key']}|candidates")
    members = box["box"]
    n = len(members)
    comps, seen = [], set()
    for _ in range(1000):
        if len(comps) >= COMPOSITIONS:
            break
        pick = rng.sample(range(n), min(6, n))
        if frozenset(pick) not in seen:
            seen.add(frozenset(pick))
            comps.append(pick)
    out = {f"c{i}": [members[j] for j in comp] for i, comp in enumerate(comps)}
    c0 = comps[0]
    for k in range(1, len(c0)):
        out[f"c0 lead {k}"] = [members[c0[k]]] + [members[j] for j in c0 if j != c0[k]]
    out["c0 +3"] = [_raised(members[j], box["split"]) for j in c0]
    return out


def _scenario(box, party):
    return {"trainer": box["trainer"], "split": box["split"], "starter": box["starter"],
            "player": box["player"], "sets": False, "my_team": party}


# ─── estimates and played battles ───────────────────────────────────────────────

def _agent(kind, iterations=None):
    from NeuralNetwork.arena import Agent
    from SearchEngine.models import APP_PUCT_C, APP_PRIOR_EVEN
    if kind == "app":
        return Agent(kind, 0.0, evaluator="network", weights=WEIGHTS, iterations=iterations, puct=APP_PUCT_C,
                     even=APP_PRIOR_EVEN)
    return Agent(kind, 0.0, evaluator="network", weights=WEIGHTS, iterations=iterations)


def search_value(state, net, iterations, seed):
    """The most visited first move's value after an iterations-long search with the globals as they are"""
    from NeuralNetwork.arena import seed_all
    from SearchEngine.helper import _truncate_subtree
    from SearchEngine.models import Node
    from SearchEngine.my_mcts import mcts_loop
    seed_all(seed)
    root = Node(state)
    mcts_loop(root, state, max_iterations=iterations, terminal_iterations=10**9, net=net)
    stats = root.stats
    if stats is None:
        value = root.total_value / max(1, root.visits)
    else:
        best = int(np.argmax(stats[:, 0]))
        value = stats[best, 1] / stats[best, 0]
    _truncate_subtree(root, 0)
    return float(value)


def estimates(scn, seed, searches=SEARCHES):
    """{estimate: value, estimate + " s": seconds, estimate + " b": the second seed's value}"""
    from NeuralNetwork.arena import Agent, _apply
    from NeuralNetwork.scenarios import scenario_battle
    from SearchEngine.models import GameState
    state = GameState(scenario_battle(scn))
    out = {}
    try:
        net = _apply(_agent("net"))
        t = time.perf_counter()
        out["read"] = float(net.leaf_value(state.battle_array)[0])
        out["read s"] = time.perf_counter() - t
        for kind, n in searches:
            net = _apply(_agent(kind))
            t = time.perf_counter()
            out[f"{kind} {n}"] = search_value(state, net, n, seed)
            out[f"{kind} {n} s"] = time.perf_counter() - t
            out[f"{kind} {n} b"] = search_value(state, net, n, seed + 1)
    finally:
        _apply(Agent("defaults", 0.0))
    return out


def _task(task):
    key, scn, seed, play_iterations = task
    if key[-1] == "estimates":
        return key, estimates(scn, seed)
    from NeuralNetwork.arena import play_battle
    return key, play_battle(scn, _agent("app", play_iterations), seed)


# ─── the report ─────────────────────────────────────────────────────────────────

def _ranks(x):
    x = np.asarray(x, dtype=float)
    r = np.empty(len(x))
    r[x.argsort(kind="stable")] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    """Spearman's rank correlation, 0 when either side is flat"""
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _group(names, kind):
    if kind == "parties":
        return [n for n in names if n[1:].isdigit()]
    if kind == "leads":
        return ["c0"] + [n for n in names if n.startswith("c0 lead")]
    return ["c0", "c0 +3"]


def rank_report(boxes, results, seeds):
    """Markdown lines: per estimate, how it ranks parties and leads within a box against played battles, and
    whether it sees the levels"""
    played, halves = {}, {}
    for box in boxes:
        for name in box["candidates"]:
            runs = [results[(box["key"], name, s)] for s in range(seeds)]
            played[(box["key"], name)] = float(np.mean([r["value"] for r in runs]))
            halves[(box["key"], name)] = (float(np.mean([r["value"] for r in runs[0::2]])),
                                         float(np.mean([r["value"] for r in runs[1::2]])))
    battle_s = np.mean([r["wall_s"] for k, r in results.items() if k[-1] != "estimates"])
    flat = [b for b in boxes if np.ptp([played[(b["key"], n)] for n in b["candidates"]]) < SPREAD]
    lines = [f"{len(boxes)} boxes ({', '.join(b['key'] + ' ' + b['trainer'] for b in boxes)}), "
             f"{seeds} played battles per candidate, {battle_s:.1f} s a battle. Left out, every candidate "
             f"within {SPREAD} of the others: {', '.join(b['key'] for b in flat) or 'none'}.", ""]
    boxes = [b for b in boxes if b not in flat]
    for kind in ("parties", "leads"):
        rows, ceiling, random_regret = [], [], []
        for box in boxes:
            names = _group(list(box["candidates"]), kind)
            truth = [played[(box["key"], n)] for n in names]
            ceiling.append(spearman([halves[(box["key"], n)][0] for n in names],
                                    [halves[(box["key"], n)][1] for n in names]))
            random_regret.append(max(truth) - float(np.mean(truth)))
        count = len(_group(list(boxes[0]["candidates"]), kind))
        lines += [f"**{kind.capitalize()}** ({count} per box). The two halves of the seeds rank them alike "
                  f"at {np.mean(ceiling):.2f} (Spearman, the most an estimate can show); a random pick loses "
                  f"{np.mean(random_regret):.3f} against the played best.", "",
                  "| Estimate | Spearman with played | loss of its pick against the played best "
                  "| its pick is the best | ms each | noise (two seeds) |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for est in ESTIMATES:
            sp, regret, best, ms, noise = [], [], 0, [], []
            for box in boxes:
                names = _group(list(box["candidates"]), kind)
                truth = [played[(box["key"], n)] for n in names]
                got = [results[(box["key"], n, "estimates")][est] for n in names]
                sp.append(spearman(got, truth))
                pick = int(np.argmax(got))
                regret.append(max(truth) - truth[pick])
                best += int(truth[pick] == max(truth))
                ms += [results[(box["key"], n, "estimates")][f"{est} s"] * 1000 for n in names]
                if est != "read":
                    noise += [abs(results[(box["key"], n, "estimates")][est]
                                  - results[(box["key"], n, "estimates")][f"{est} b"]) for n in names]
            noise_text = f"{np.mean(noise) / np.sqrt(2):.3f}" if noise else "none"
            rows.append(f"| {est} | {np.mean(sp):.2f} | {np.mean(regret):.3f} | {best} of {len(boxes)} | "
                        f"{np.median(ms):.2f} | {noise_text} |")
        lines += rows + [""]
    diffs = [played[(b["key"], "c0 +3")] - played[(b["key"], "c0")] for b in boxes]
    lines += [f"**Levels.** Every member of c0 up to {RAISE} levels (never over the cap): played value "
              f"{np.mean(diffs):+.3f} on average (from {min(diffs):+.3f} to {max(diffs):+.3f}).", "",
              "| Estimate | its change | same sign as played |", "| --- | --- | --- |"]
    for est in ESTIMATES:
        got = [results[(b["key"], "c0 +3", "estimates")][est] - results[(b["key"], "c0", "estimates")][est]
               for b in boxes]
        same = sum(np.sign(g) == np.sign(d) for g, d in zip(got, diffs))
        lines.append(f"| {est} | {np.mean(got):+.3f} | {same} of {len(boxes)} |")
    by_split = {}
    for b in boxes:
        by_split.setdefault(b["split"], []).append(np.mean([played[(b["key"], n)] for n in b["candidates"]]))
    lines += ["", "Played value by split: " + ", ".join(f"{s} {np.mean(v):.2f}" for s, v in by_split.items())]
    return lines


# ─── the box's worth, timed ─────────────────────────────────────────────────────

def worth_timing(split="Roark", sizes=(10, 20, 40)):
    """Markdown lines: worth with the box as the party and the member screen (one fight's sub-battles),
    timed"""
    from NeuralNetwork.arena import _net
    from SearchEngine.worth import worth, _fight_effects, NET_ITERATIONS, SAMPLES
    net = _net(WEIGHTS)
    lines = [f"Boxes for a boss of {split}'s split, the network's {NET_ITERATIONS}-iteration search, an "
             f"empty cache each time, one process.", "",
             "| Members | worth, 60 sub-battles a fight | worth, 10 per member a fight "
             "| member screen, 10 per member | member screen, 30 per member |",
             "| --- | --- | --- | --- | --- |"]
    for size in sizes:
        box = make_box(split, 0, size)
        team = box["box"]
        cells = []
        for samples in (SAMPLES, 10 * len(team)):
            t = time.perf_counter()
            worth(team, box["trainer"], box["starter"], box["player"], samples=samples, cache={}, net=net,
                  iterations=NET_ITERATIONS)
            cells.append(f"{time.perf_counter() - t:.1f} s")
        for per in (10, 30):
            t = time.perf_counter()
            _fight_effects(team, box["trainer"], per * len(team), NET_ITERATIONS, {}, None, lambda: None, net)
            cells.append(f"{time.perf_counter() - t:.1f} s")
        lines.append(f"| {len(team)} ({box['trainer']}) | " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)
    return lines


# ─── Step 1b: leads ─────────────────────────────────────────────────────────────

# (splits, boxes per split, first-pass battles, battles in all, iterations per decision of a played battle,
#  searches as (kind, iterations, seeds), played battles as an estimate as (iterations per decision, battles))
_LEAD_PLANS = {
    "smoke": (2, 1, 2, 3, 30, (("app", 200, 2), ("app", 1000, 1)), (30, 2)),
    "default": (None, 1, 8, 32, 1000, (("app", 200, 8), ("app", 1000, 8), ("app", 5000, 2)), (200, 8)),
    "long": (None, 3, 16, 128, 1000, (("app", 200, 8), ("app", 1000, 8), ("app", 5000, 2)), (200, 8)),
}
_LEAD_SEED = 7_400_000  # the estimates' seeds, apart from the played battles' so none replays one


def _firsts(n):
    """1, 2, 4, ... up to n: how many of the seeds an estimate averages"""
    return [k for k in (1, 2, 4, 8, 16) if k <= n]


def lead_estimates(scn, seed, searches, play):
    """{estimate: value, estimate + " s": seconds} for one lead: the network's read, the app's search
    averaged over the first k of its seeds, and the mean of k short played battles"""
    from NeuralNetwork.arena import Agent, _apply, play_battle
    from NeuralNetwork.scenarios import scenario_battle
    from SearchEngine.models import GameState
    state = GameState(scenario_battle(scn))
    out = {}
    try:
        net = _apply(_agent("app"))
        t = time.perf_counter()
        out["read"] = float(net.leaf_value(state.battle_array)[0])
        out["read s"] = time.perf_counter() - t
        for kind, n, seeds in searches:
            values, secs = [], []
            for s in range(seeds):
                t = time.perf_counter()
                values.append(search_value(state, net, n, seed + s))
                secs.append(time.perf_counter() - t)
            for k in _firsts(seeds):
                out[f"{kind} {n} x{k}"] = float(np.mean(values[:k]))
                out[f"{kind} {n} x{k} s"] = float(np.median(secs)) * k
    finally:
        _apply(Agent("defaults", 0.0))
    iterations, battles = play
    runs = [play_battle(scn, _agent("app", iterations), seed + 1000 + s) for s in range(battles)]
    for k in _firsts(battles):
        out[f"play {iterations} x{k}"] = float(np.mean([r["value"] for r in runs[:k]]))
        out[f"play {iterations} x{k} s"] = float(sum(r["wall_s"] for r in runs[:k]))
    return out


def _lead_task(task):
    key, scn, seed, play_iterations, searches, play = task
    if key[-1] == "estimates":
        return key, lead_estimates(scn, seed, searches, play)
    from NeuralNetwork.arena import play_battle
    return key, play_battle(scn, _agent("app", play_iterations), seed)


def _shuffled_loss(pool, groups, rng, rounds=2000):
    """A random pick's loss against the best if every lead were the same: the battles dealt out at random"""
    pool = np.asarray(pool)
    out = []
    for _ in range(rounds):
        means = rng.permutation(pool).reshape(groups, -1).mean(1)
        out.append(means.max() - means.mean())
    return float(np.mean(out))


def lead_report(boxes, close, results, battles, first_pass):
    """Markdown lines: how much the lead matters on the close boxes, and how well each estimate picks it"""
    rng = np.random.default_rng(0)
    runs = {(b["key"], n): [results[(b["key"], n, s)] for s in range(battles)]
            for b in close for n in b["leads"]}
    value = {k: float(np.mean([r["value"] for r in v])) for k, v in runs.items()}
    wins = {k: float(np.mean([r["win"] for r in v])) for k, v in runs.items()}
    dead = {k: float(np.mean([r["dead"] for r in v if r["win"]] or [0.0])) for k, v in runs.items()}
    battle_s = np.median([r["wall_s"] for v in runs.values() for r in v])
    out_keys = [b["key"] for b in boxes if b not in close]
    lines = [f"{len(boxes)} boxes, c0's six leads each. A first pass of {first_pass} battles per lead left "
             f"out the boxes whose leads all lie within {SPREAD} (all win cleanly, or all lose): "
             f"{', '.join(out_keys) or 'none'}. The other {len(close)} played {battles} battles per lead, "
             f"{battle_s:.1f} s a battle.", ""]
    ceiling, regret, shuffled, worst, spread_win = [], [], [], [], []
    table = ["| Box | best lead: value, wins, deaths in a win | worst lead | best - worst |",
             "| --- | --- | --- | --- |"]
    for b in close:
        names = list(b["leads"])
        truth = [value[(b["key"], n)] for n in names]
        halves = [[float(np.mean([r["value"] for r in runs[(b["key"], n)][h::2]])) for n in names]
                  for h in (0, 1)]
        ceiling.append(spearman(*halves))
        regret.append(max(truth) - float(np.mean(truth)))
        worst.append(max(truth) - min(truth))
        shuffled.append(_shuffled_loss([r["value"] for n in names for r in runs[(b["key"], n)]], len(names),
                                       rng))
        hi, lo = names[int(np.argmax(truth))], names[int(np.argmin(truth))]
        spread_win.append(wins[(b["key"], hi)] - wins[(b["key"], lo)])
        cells = [f"{b['leads'][n][0]['name']}: {value[(b['key'], n)]:.2f}, {100 * wins[(b['key'], n)]:.0f}%, "
                 f"{dead[(b['key'], n)]:.2f}" for n in (hi, lo)]
        table.append(f"| {b['key']} {b['trainer']} | {cells[0]} | {cells[1]} | "
                     f"{max(truth) - min(truth):.3f} |")
    lines += [f"**How much the lead matters.** A random lead loses {np.mean(regret):.3f} against the best "
              f"one (it would be {np.mean(shuffled):.3f} if every lead were the same, from the battles' "
              f"noise alone); the worst lead {np.mean(worst):.3f}, {100 * np.mean(spread_win):.0f} points "
              f"of wins on average. The two halves of the battles rank the leads alike at "
              f"{np.mean(ceiling):.2f} (Spearman).", ""]
    lines += table + [""]
    first = results[(close[0]["key"], "c0", "estimates")] if close else {}
    estimates_ = [k for k in first if not k.endswith(" s")]
    lines += ["**Estimates.** Each one picks the lead it scores highest. Loss: the played value of its pick "
              "against the played best; wins lost likewise.", "",
              "| Estimate | Spearman with played | loss | wins lost (points) | its pick is the best "
              "| ms each |",
              "| --- | --- | --- | --- | --- | --- |"]
    for est in estimates_:
        sp, loss, win_loss, best, ms = [], [], [], 0, []
        for b in close:
            names = list(b["leads"])
            truth = [value[(b["key"], n)] for n in names]
            got = [results[(b["key"], n, "estimates")][est] for n in names]
            pick = int(np.argmax(got))
            sp.append(spearman(got, truth))
            loss.append(max(truth) - truth[pick])
            win_loss.append(wins[(b["key"], names[int(np.argmax(truth))])] - wins[(b["key"], names[pick])])
            best += int(truth[pick] == max(truth))
            ms += [results[(b["key"], n, "estimates")][f"{est} s"] * 1000 for n in names]
        lines.append(f"| {est} | {np.mean(sp):.2f} | {np.mean(loss):.3f} | {100 * np.mean(win_loss):.1f} | "
                     f"{best} of {len(close)} | {np.median(ms):.1f} |")
    return lines


def run_leads(plan, workers):
    """Plays c0's leads on every box, then more battles on the close ones. (lines, raw)"""
    from NeuralNetwork.arena import _map
    from NeuralNetwork.scenarios import SPLITS
    from benchmarks.baseline import _progress
    n_splits, per_split, first_pass, battles, play_iterations, searches, play = _LEAD_PLANS[plan]
    splits = SPLITS[:n_splits] if n_splits else SPLITS
    boxes = [make_box(s, i) for s in splits for i in range(per_split)]
    for box in boxes:
        cands = candidates(box)
        box["leads"] = {n: cands[n] for n in _group(list(cands), "leads")}
    warm_scn = _scenario(boxes[0], boxes[0]["box"][:6])

    def battle_tasks(group, seeds):
        return [((b["key"], n, s), _scenario(b, party), _SEED + s, play_iterations, searches, play)
                for b in group for n, party in b["leads"].items() for s in seeds]
    tasks = [((b["key"], n, "estimates"), _scenario(b, party), _LEAD_SEED, play_iterations, searches, play)
             for b in boxes for n, party in b["leads"].items()]
    tasks = tasks + battle_tasks(boxes, range(first_pass))
    print(f"Leads, first pass: {len(boxes)} boxes, {len(tasks)} tasks", flush=True)
    results = _map(_lead_task, tasks, workers, warm_scn, _progress("leads, first pass"), (WEIGHTS,))
    close = [b for b in boxes
             if np.ptp([np.mean([results[(b["key"], n, s)]["value"] for s in range(first_pass)])
                        for n in b["leads"]]) >= SPREAD]
    tasks = battle_tasks(close, range(first_pass, battles))
    print(f"Leads, the {len(close)} close boxes: {len(tasks)} more battles", flush=True)
    results.update(_map(_lead_task, tasks, workers, warm_scn, _progress("leads, close boxes"), (WEIGHTS,)))
    lines = lead_report(boxes, close, results, battles, first_pass)
    raw = {"boxes": [{k: v for k, v in b.items() if k != "leads"} for b in boxes],
           "leads": {b["key"]: {n: [m["name"] for m in p] for n, p in b["leads"].items()} for b in boxes},
           "close": [b["key"] for b in close],
           "results": {"|".join(map(str, k)): v for k, v in results.items()}}
    return lines, raw


# ─── Step 1b: big boxes ─────────────────────────────────────────────────────────

# (splits, box sizes, played battles per pick, iterations per decision of a played battle, the screen's two
#  cuts: every party of the first, the read's cut of the second)
_BIG_PLANS = {"smoke": (1, (14,), 2, 30, (8, 10)), "default": (None, (20, 30), 16, 1000, (12, 18)),
              "long": (None, (20, 30, 45), 64, 1000, (12, 18))}
SCREEN_PER_MEMBER = 30  # sub-battles per member in the screen, as worth's search (50 iterations, no policy)
READ_KEEP = 300  # parties the read hands on in the second cut
TOP = 20  # parties the 200-iteration search hands to the 1,000-iteration one
RECHECK_SEEDS = 4
SWAP_ROUNDS = 4
SWAP_RECHECK = 5  # the best swaps by the 200-iteration search, checked again by the 1,000-iteration one
MARGIN = 0.005  # a swap has to gain this much
RANDOM_PARTIES = 3
_PICK_SEED = 7_500_000
WAYS = ("top 6", "every 12", "read cut 18", "12 + swaps")


class _Scores:
    """A box's estimates with a cache. An order is a list of box indices, the first one leading"""

    def __init__(self, box, net):
        self.box, self.net, self.memo = box, net, {}

    def state(self, order):
        """The battle's start for this order"""
        from NeuralNetwork.scenarios import scenario_battle
        from SearchEngine.models import GameState
        return GameState(scenario_battle(_scenario(self.box, [self.box["box"][i] for i in order])))

    def read(self, order):
        """The network's value of the battle's start"""
        key = (tuple(order), "read")
        if key not in self.memo:
            self.memo[key] = float(self.net.leaf_value(self.state(order).battle_array)[0])
        return self.memo[key]

    def search(self, order, iterations, seeds):
        """The app's search, the mean over its first seeds"""
        values = []
        for s in range(seeds):
            key = (tuple(order), iterations, s)
            if key not in self.memo:
                self.memo[key] = search_value(self.state(order), self.net, iterations, _PICK_SEED + s)
            values.append(self.memo[key])
        return float(np.mean(values))

    def read_lead(self, comp):
        """comp with the lead the read likes best in front"""
        orders = [[comp[k]] + [j for j in comp if j != comp[k]] for k in range(len(comp))]
        return max(orders, key=self.read)

    def search_lead(self, comp):
        """comp with the lead the 200-iteration search on RECHECK_SEEDS seeds likes best in front"""
        orders = [[comp[k]] + [j for j in comp if j != comp[k]] for k in range(len(comp))]
        return max(orders, key=lambda o: self.search(o, 200, RECHECK_SEEDS))

    def every_party(self, members, read_keep=None):
        """The best of every six of members: the read's cut to read_keep (the most effect leading) when
        given, each one's read lead by the 200-iteration search, the best TOP by the 1,000-iteration search"""
        comps = [list(c) for c in itertools.combinations(members, min(6, len(members)))]
        if read_keep and len(comps) > read_keep:
            comps = sorted(comps, key=lambda c: -self.read(c))[:read_keep]
        orders = sorted((self.read_lead(c) for c in comps), key=lambda o: -self.search(o, 200, 1))[:TOP]
        return max(orders, key=lambda o: self.search(o, 1000, RECHECK_SEEDS))

    def swaps(self, start, rounds=SWAP_ROUNDS):
        """From start, the best of every one-member swap with the box, as long as one gains MARGIN"""
        current = start
        for _ in range(rounds):
            tries = [self.read_lead([into if j == out else j for j in current])
                     for out in current for into in range(len(self.box["box"])) if into not in current]
            tries = sorted(tries, key=lambda o: -self.search(o, 200, 1))[:SWAP_RECHECK]
            best = max(tries, key=lambda o: self.search(o, 1000, RECHECK_SEEDS))
            if self.search(best, 1000, RECHECK_SEEDS) < self.search(current, 1000, RECHECK_SEEDS) + MARGIN:
                break
            current = best
        return current


def big_picks(box, cuts):
    """Each way's pick for a big box and its seconds: {"screen": member indices by effect, "screen s",
    "ways": {way: {"order", "s"}}}, see the docstring of the module"""
    from NeuralNetwork.arena import Agent, _apply
    from SearchEngine.worth import _fight_effects, NET_ITERATIONS
    team, n = box["box"], len(box["box"])
    try:
        net = _apply(_agent("net"))
        t = time.perf_counter()
        effects, _pairs = _fight_effects(team, box["trainer"], SCREEN_PER_MEMBER * n, NET_ITERATIONS, {},
                                         None, lambda: None, net)
        screen_s = time.perf_counter() - t
        screen = sorted(range(n), key=lambda i: -effects[i])
        net = _apply(_agent("app"))
        ways = {}
        t = time.perf_counter()
        ways["top 6"] = {"order": _Scores(box, net).read_lead(screen[:6]), "s": time.perf_counter() - t}
        t = time.perf_counter()
        scores = _Scores(box, net)
        first = scores.every_party(screen[:cuts[0]])
        ways["every 12"] = {"order": scores.search_lead(first), "s": time.perf_counter() - t}
        every_s = ways["every 12"]["s"]
        t = time.perf_counter()
        scores = _Scores(box, net)
        ways["read cut 18"] = {"order": scores.search_lead(scores.every_party(screen[:cuts[1]], READ_KEEP)),
                               "s": time.perf_counter() - t}
        t = time.perf_counter()
        scores = _Scores(box, net)
        ways["12 + swaps"] = {"order": scores.search_lead(scores.swaps(first)),
                              "s": every_s + time.perf_counter() - t}
        rng = random.Random(f"party|{box['key']}|random")
        scores = _Scores(box, net)
        for r in range(RANDOM_PARTIES):
            ways[f"random {r}"] = {"order": scores.read_lead(rng.sample(range(n), 6)), "s": 0.0}
    finally:
        _apply(Agent("defaults", 0.0))
    for way in ways.values():
        way["order"] = [int(i) for i in way["order"]]
    return {"screen": [int(i) for i in screen], "screen s": screen_s, "ways": ways}


def _big_task(task):
    key, payload, seed, play_iterations = task
    if key[-1] == "picks":
        return key, big_picks(*payload)
    from NeuralNetwork.arena import play_battle
    return key, play_battle(payload, _agent("app", play_iterations), seed)


def _played(results, key, order, battles):
    runs = [results[(key, order, s)] for s in range(battles)]
    return float(np.mean([r["value"] for r in runs])), float(np.mean([r["win"] for r in runs]))


def _big_row(box, pick, results, battles, cuts):
    """{way: {"value", "win", "loss", "best", "outside", "s"}} for one box, None when every pick plays
    alike"""
    ways = pick["ways"]
    played = {tuple(p["order"]): None for p in ways.values()}
    for order in played:
        played[order] = _played(results, box["key"], order, battles)
    values = [v for v, _ in played.values()]
    if np.ptp(values) < SPREAD:
        return None
    top, kept = max(values), set(pick["screen"][:cuts[0]])
    row = {"screen s": pick["screen s"]}
    for way in WAYS:
        order = tuple(ways[way]["order"])
        value, win = played[order]
        row[way] = {"value": value, "win": win, "loss": top - value, "best": value == top,
                    "outside": len(set(order) - kept), "s": ways[way]["s"]}
    rand = [played[tuple(ways[f"random {r}"]["order"])] for r in range(RANDOM_PARTIES)]
    value = float(np.mean([v for v, _ in rand]))
    row["random"] = {"value": value, "win": float(np.mean([w for _, w in rand])), "loss": top - value,
                     "best": False, "outside": None, "s": 0.0}
    return row


def _big_line(way, group):
    cells = [r[way] for r in group]
    diff = [r[way]["value"] - r["every 12"]["value"] for r in group]
    se = np.std(diff, ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
    outside = [c["outside"] for c in cells if c["outside"] is not None]
    outside_text = f"{sum(o > 0 for o in outside)} picks, {sum(outside)} members" if outside else "–"
    secs = [c["s"] for c in cells]
    value = np.mean([c["value"] for c in cells])
    win = 100 * np.mean([c["win"] for c in cells])
    loss = np.mean([c["loss"] for c in cells])
    best = sum(c["best"] for c in cells)
    return (f"| {way} | {value:.3f} | {win:.0f}% | {loss:.3f} | {best} of {len(group)} | {outside_text} | "
            f"{np.median(secs):.1f}, {max(secs):.1f} | {np.mean(diff):+.3f} ± {se:.3f} |")


def big_report(boxes, picks, results, battles, cuts):
    """Markdown lines: each way's pick played, by box size"""
    rows, flat = {}, []
    for b in boxes:
        row = _big_row(b, picks[(b["key"], "picks")], results, battles, cuts)
        if row is None:
            flat.append(b["key"])
        else:
            rows[b["key"]] = (b, row)
    lines = [f"{len(boxes)} boxes, each way's pick played {battles} times. The screen keeps {cuts[0]} "
             f"members for trying every party and {cuts[1]} for the read's cut. Left out, every pick within "
             f"{SPREAD}: {', '.join(flat) or 'none'}.", ""]
    sizes = sorted({len(b["box"]) for b, _ in rows.values()})
    for size in sizes + ["all"]:
        group = [r for b, r in rows.values() if size == "all" or len(b["box"]) == size]
        if not group:
            continue
        screen_s = [r["screen s"] for r in group]
        title = "All boxes" if size == "all" else f"{size} members"
        lines += [f"**{title}** ({len(group)} boxes; the screen {np.median(screen_s):.1f} s, at most "
                  f"{max(screen_s):.1f} s)", "",
                  "| Way | played value | wins | loss against the best pick | its pick is the best "
                  "| members from outside the screen's first cut | seconds (median, most) "
                  "| against every 12 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        lines += [_big_line(way, group) for way in WAYS + ("random",)] + [""]
    lines += ["**By box** (played value of each way's pick)", "",
              "| Box | " + " | ".join(WAYS) + " | random |", "| --- |" + " --- |" * (len(WAYS) + 1)]
    for key, (b, r) in rows.items():
        values = " | ".join(f"{r[w]['value']:.2f}" for w in WAYS + ("random",))
        lines.append(f"| {key} {b['trainer']} | {values} |")
    return lines


def run_big(plan, workers):
    """Each way's pick on boxes of 20 to 45, then the picks played. (lines, raw)"""
    from NeuralNetwork.arena import _map
    from NeuralNetwork.scenarios import SPLITS
    from benchmarks.baseline import _progress
    n_splits, sizes, battles, play_iterations, cuts = _BIG_PLANS[plan]
    splits = SPLITS[:n_splits] if n_splits else SPLITS
    boxes = []
    for size in sizes:
        for split in splits:
            box = make_box(split, 0, size)
            box["key"] = f"{split}-{size}"
            boxes.append(box)
    warm_scn = _scenario(boxes[0], boxes[0]["box"][:6])
    tasks = [((b["key"], "picks"), (b, cuts), 0, play_iterations)
             for b in sorted(boxes, key=lambda b: -len(b["box"]))]
    print(f"Big boxes: {len(boxes)} boxes, every way's pick", flush=True)
    picks = _map(_big_task, tasks, workers, warm_scn, _progress("big, picks"), (WEIGHTS,))
    tasks = []
    for b in boxes:
        orders = {tuple(p["order"]) for p in picks[(b["key"], "picks")]["ways"].values()}
        tasks += [((b["key"], order, s), _scenario(b, [b["box"][i] for i in order]), _SEED + s,
                   play_iterations) for order in sorted(orders) for s in range(battles)]
    print(f"Big boxes: {len(tasks)} battles", flush=True)
    results = _map(_big_task, tasks, workers, warm_scn, _progress("big, battles"), (WEIGHTS,))
    lines = big_report(boxes, picks, results, battles, cuts)
    raw = {"boxes": boxes, "picks": {k[0]: v for k, v in picks.items()},
           "results": {f"{k[0]}|{','.join(map(str, k[1]))}|{k[2]}": v for k, v in results.items()}}
    return lines, raw


# ─── Step 3: does the picker pick well ──────────────────────────────────────────

# (splits, (kind, box size) pairs, played battles per arm, iterations per decision of a played battle, the
#  picker's limit). A kind: "boss" (the Gym Leader's rules), "early" (a fight before the Gym Leader) or
#  "tight" (the same with the box raised to TIGHT levels under the cap, where the kept-back rule matters)
_GATE_PLANS = {"smoke": (1, (("early", 8), ("tight", 8)), 2, 30, 20.0),
               "default": (None, (("boss", 20), ("early", 20)), 16, 1000, 300.0),
               "long": (None, (("boss", 20), ("early", 8), ("early", 20), ("tight", 20)), 64, 1000, 300.0)}
GATE_ARMS = ("pick", "pick with logic", "pick at its top", "pick at its own levels", "team", "random 0",
             "random 1")
NEAR_CAP = 8  # an early box's trainer is within this many levels of the cap, where the cap matters
TIGHT = 2  # a tight box's members are raised to the cap less 0 to TIGHT levels, their exp anywhere in it


def gate_trainers(split, kind):
    """The split's trainers the engine runs for a kind of box: "boss", the bosses with the Gym Leader's
    rules (the Gym Leader, the last split's Elite Four and Champion); "early", the fights before the Gym
    Leader within NEAR_CAP levels of the cap (any of them when none is)"""
    from DataBase.support import trainer_lacks
    from NeuralNetwork.scenarios import TRAINERS, SPLIT_TOP, is_boss, top_level
    from SearchEngine.party import before_the_boss
    runs = sorted(t for t, e in TRAINERS.items()
                  if e["split"] == split and not trainer_lacks(e["team"], e.get("trainer_items", [])))
    if kind == "boss":
        return [t for t in runs if is_boss(t) and not before_the_boss(t)]
    early = [t for t in runs if before_the_boss(t)]
    return [t for t in early if top_level(t) >= SPLIT_TOP[split] - NEAR_CAP] or early


def gate_box(split, index, size, kind):
    """A box for one of the split's trainers of a kind (gate_trainers): a sampler scenario's team, then
    other sampler Pokemon of the split, one per evolution line, up to size. Each member gets an "id".
    {"key", "kind", "trainer", "split", "starter", "player", "box", "team": the team's ids in its order}"""
    from NeuralNetwork.scenarios import draw_scenario, line_of
    rng = random.Random(f"gate|{kind}|{split}|{index}|{size}")
    trainer = rng.choice(gate_trainers(split, "early" if kind == "tight" else kind))
    scn = draw_scenario(rng, trainer=trainer, size=6)
    box, lines = list(scn["my_team"]), {line_of(m["name"]) for m in scn["my_team"]}
    for _ in range(4 * size):
        if len(box) >= size:
            break
        for mon in draw_scenario(rng, trainer=trainer, size=6)["my_team"]:
            if line_of(mon["name"]) not in lines and len(box) < size:
                lines.add(line_of(mon["name"]))
                box.append(mon)
    if kind == "tight":
        box = [_tight(m, split, rng) for m in box]
    box = [dict(m, id=f"b{i}", dead=False) for i, m in enumerate(box)]
    return {"key": f"{kind}-{split}-{size}-{index}", "kind": kind, "trainer": trainer, "split": split,
            "starter": scn["starter"], "player": scn["player"], "box": box,
            "team": [m["id"] for m in box[:len(scn["my_team"])]]}


def _tight(mon, split, rng):
    """mon raised to the cap less 0 to TIGHT levels (never lowered), as a level-up would take it there, with
    its exp anywhere in that level"""
    from DataBase.loader import pkDB
    from NeuralNetwork.scenarios import SPLIT_TOP
    from SearchEngine.party import leveled
    from Utils.exp_tables import EXP_TABLE
    level = max(mon["level"], SPLIT_TOP[split] - rng.randint(0, TIGHT))
    out, _ = leveled(mon, level)
    growth = pkDB[out["name"]]["growth"]
    low, high = int(EXP_TABLE[growth, level]), int(EXP_TABLE[growth, level + 1])
    return dict(out, exp=rng.randrange(low, high))


def gate_pick(box, limit, old=None):
    """The box's worth, then the picker with those prices, without the logic and with it (Step 3c):
    {"prices": {id: worth}, "prices s", "pick", "s", "pick logic", "s logic"}. old: an earlier run's entry
    for the box, whose prices and pick are kept, so only the logic's pick runs"""
    from NeuralNetwork.arena import _net
    from SearchEngine.party import best_party
    from SearchEngine.worth import worth, NET_ITERATIONS
    net, cache = _net(WEIGHTS), {}
    by_id = {m["id"]: m for m in box["box"]}

    def pick(prices, logic):
        t = time.perf_counter()
        out = best_party(box["box"], box["trainer"], box["starter"], box["player"], {}, net,
                         current=[by_id[i] for i in box["team"]], cache=cache, prices=prices, limit=limit,
                         logic=logic)
        return out, time.perf_counter() - t
    if old is not None:
        out = dict(old)
    else:
        t = time.perf_counter()
        values, _ = worth(box["box"], box["trainer"], box["starter"], box["player"], cache=cache, net=net,
                          iterations=NET_ITERATIONS)
        out = {"prices": {m["id"]: int(w) for m, w in zip(box["box"], values)},
               "prices s": time.perf_counter() - t}
        out["pick"], out["s"] = pick(out["prices"], False)
    out["pick logic"], out["s logic"] = pick(out["prices"], True)
    return out


def gate_tops(box):
    """{id: the highest level the picker could raise it to}: the cap, or before the Gym Leader its safe top
    (its own level when the fight could already take it past the cap)"""
    from NeuralNetwork.scenarios import SPLIT_TOP
    from SearchEngine.party import before_the_boss, fight_exp, safe_top
    cap = SPLIT_TOP[box["split"]]
    if not before_the_boss(box["trainer"]):
        return {m["id"]: cap for m in box["box"]}
    gain = fight_exp(box["trainer"])
    tops = {m["id"]: safe_top(m, cap, gain) for m in box["box"]}
    return {m["id"]: m["level"] if tops[m["id"]] is None else tops[m["id"]] for m in box["box"]}


def gate_arms(box, picked):
    """{arm: party dicts in order} for GATE_ARMS, every member priced by the box's worth"""
    from SearchEngine.party import leveled
    by_id, prices, tops = {m["id"]: m for m in box["box"]}, picked["prices"], box["tops"]

    def at(entry, level):
        base = by_id[entry["id"]]
        mon, _ = leveled(base, level)
        taught = entry["moves"] != leveled(base, entry["level"])[0]["moves"]
        return dict(mon, item=entry["item"], moves=entry["moves"] if taught else mon["moves"],
                    worth=prices[entry["id"]])
    party = picked["pick"]["party"]
    rng = random.Random(f"gate|{box['key']}|random")
    out = {"pick": [at(e, e["level"]) for e in party],
           "pick with logic": [at(e, e["level"]) for e in picked["pick logic"]["party"]],
           "pick at its top": [at(e, tops[e["id"]]) for e in party],
           "pick at its own levels": [dict(by_id[e["id"]], item=e["item"], worth=prices[e["id"]])
                                      for e in party],
           "team": [dict(by_id[i], worth=prices[i]) for i in box["team"]]}
    for r in range(2):
        drawn = rng.sample(box["box"], min(6, len(box["box"])))
        out[f"random {r}"] = [dict(m, worth=prices[m["id"]]) for m in drawn]
    return out


def play_over(scn, agent, seed, cap):
    """A battle as play_battle plays it (NeuralNetwork/arena.py _play: the same seeds, the same battle), with
    "over": how many of mine end it above cap, carried there by the engine's exp"""
    from Models.constants import _POK_ID, _POK_LEVEL
    from Models.idx_const import POK_LEN
    from NeuralNetwork.arena import Agent, MAX_DECISIONS, _apply, only_action, search, seed_all
    from NeuralNetwork.scenarios import scenario_battle
    from SearchEngine.mcts_eval import dead_worth, evaluate_terminal
    from SearchEngine.models import GameState
    try:
        net = _apply(agent)
        seed_all(seed)
        t = time.perf_counter()
        state = GameState(scenario_battle(scn))
        decisions = 0
        while decisions < MAX_DECISIONS and not state.is_terminal():
            action = only_action(state)
            if action is None:
                action, _, _ = search(state, agent.seconds, net, agent.iterations)
            state.step(action)
            decisions += 1
        value, win, dead = evaluate_terminal(state.battle_array)
        arr = state.battle_array
        over = sum(1 for i in range(6)
                   if arr[i * POK_LEN + _POK_ID] != 0 and arr[i * POK_LEN + _POK_LEVEL] > cap)
        return {"value": float(value), "win": int(win), "dead": int(dead), "worth_lost": int(dead_worth(arr)),
                "over": over, "wall_s": time.perf_counter() - t}
    finally:
        _apply(Agent("defaults", 0.0))


def _gate_task(task):
    key, payload, seed, play_iterations = task
    if key[-1] == "pick":
        return key, gate_pick(*payload)
    scn, cap = payload
    return key, play_over(scn, _agent("app", play_iterations), seed, cap)


def _paired(diffs):
    se = np.std(diffs, ddof=1) / np.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    return (f"{np.mean(diffs):+.3f} ± {se:.3f} ({sum(d > 0.01 for d in diffs)} better, "
            f"{sum(d < -0.01 for d in diffs)} worse, of {len(diffs)})")


def _gate_rows(boxes, picks, results, battles):
    """{box key: {arm: {"value", "win", "clean", "dead", "lost", "over", "levels"}}}, plus "advice": the team
    when the picker said to keep it, else the pick"""
    rows = {}
    for b in boxes:
        pick = picks[(b["key"], "pick")]["pick"]
        own = {m["id"]: m["level"] for m in b["box"]}
        row = {}
        for arm in b["arms"]:
            runs = [results[(b["key"], arm, s)] for s in range(battles)]
            wins = [r for r in runs if r["win"]]
            levels = 0
            if arm == "pick":
                levels = pick["level_ups"]
            elif arm == "pick with logic":
                levels = picks[(b["key"], "pick")]["pick logic"]["level_ups"]
            elif arm == "pick at its top":
                levels = sum(b["tops"][e["id"]] - own[e["id"]] for e in pick["party"])
            row[arm] = {"value": float(np.mean([r["value"] for r in runs])), "win": len(wins) / len(runs),
                        "clean": sum(1 for r in wins if r["dead"] == 0) / len(runs),
                        "dead": float(np.mean([r["dead"] for r in wins])) if wins else 0.0,
                        "lost": float(np.mean([r["worth_lost"] for r in runs])),
                        "over": sum(1 for r in runs if r["over"]) / len(runs), "levels": levels}
        row["advice"] = row["team"] if pick["keep_current"] else row["pick"]
        rows[b["key"]] = row
    return rows


def _gate_table(title, group):
    lines = [f"**{title}** ({len(group)} boxes)", "",
             "| Arm | played value | wins | clean wins | deaths in a win | worth lost a battle "
             "| battles with one over the cap | level-ups |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm in GATE_ARMS + ("advice",):
        m = {k: np.mean([r[arm][k] for r in group])
             for k in ("value", "win", "clean", "dead", "lost", "over", "levels")}
        lines.append(f"| {arm} | {m['value']:.3f} | {100 * m['win']:.0f}% | {100 * m['clean']:.0f}% | "
                     f"{m['dead']:.2f} | {m['lost']:.0f} | {100 * m['over']:.0f}% | {m['levels']:.1f} |")
    return lines + [""]


def _gate_checks(title, group):
    def diff(a, b):
        return [r[a]["value"] - (np.mean([r["random 0"]["value"], r["random 1"]["value"]]) if b == "random"
                                 else r[b]["value"]) for r in group]
    team, rand = diff("pick", "team"), diff("pick", "random")
    return [f"**The gate, {title}**: not worse than the sampler's team on average, and at least +0.1 over "
            "random parties (the gate I proposed, 2026-11-26).", "",
            f"- pick - team: {_paired(team)}: {'PASS' if np.mean(team) >= 0 else 'FAIL'}",
            f"- pick - random parties: {_paired(rand)}: {'PASS' if np.mean(rand) >= 0.1 else 'FAIL'}",
            f"- advice - team: {_paired(diff('advice', 'team'))}",
            f"- pick with logic - pick (what the logic adds, Step 3c): "
            f"{_paired(diff('pick with logic', 'pick'))}",
            f"- pick with logic - team: {_paired(diff('pick with logic', 'team'))}",
            f"- pick - pick at its top (what the level rule costs): "
            f"{_paired(diff('pick', 'pick at its top'))}",
            f"- pick - pick at its own levels (what the level-ups add): "
            f"{_paired(diff('pick', 'pick at its own levels'))}", ""]


def gate_report(boxes, picks, results, battles):
    """Markdown lines: every arm played by kind and size, the gate per kind, the picker's own numbers"""
    rows = _gate_rows(boxes, picks, results, battles)
    out = list(picks.values())
    prices_s, pick_s = [p["prices s"] for p in out], [p["s"] for p in out]
    lines = [f"{len(boxes)} boxes, every arm played {battles} times by the app's search. The box's worth "
             f"{np.median(prices_s):.0f} s (at most {max(prices_s):.0f}), then the picker "
             f"{np.median(pick_s):.0f} s (at most {max(pick_s):.0f}), with logic "
             f"{np.median([p['s logic'] for p in out]):.0f} s "
             f"(at most {max(p['s logic'] for p in out):.0f}). "
             f"Stages out of time: "
             f"{sum(len(p['pick']['stopped']) for p in out)}. The picker said to keep the team in "
             f"{sum(p['pick']['keep_current'] for p in out)}.", ""]
    for kind, title in (("boss", "the Gym Leader's rules"), ("early", "before the Gym Leader"),
                        ("tight", "before the Gym Leader, the box near the cap")):
        kind_boxes = [b for b in boxes if b["kind"] == kind]
        if not kind_boxes:
            continue
        mine = [picks[(b["key"], "pick")]["pick"] for b in kind_boxes]
        lines += [f"## {title.capitalize()}", "",
                  f"The picker's own check expected {100 * np.mean([p['win'] for p in mine]):.0f}% wins and "
                  f"{np.mean([p['dead'] for p in mine]):.2f} deaths in a win. It kept back "
                  f"{sum(len(p['kept_back']) for p in mine)} members and brought "
                  f"{sum(len(p['warnings']) for p in mine)} with a warning.", ""]
        for size in sorted({len(b["box"]) for b in kind_boxes}):
            same = [rows[b["key"]] for b in kind_boxes if len(b["box"]) == size]
            lines += _gate_table(f"{size} members", same)
        group = [rows[b["key"]] for b in kind_boxes]
        lines += _gate_table("All of them", group) + _gate_checks(title, group)
    lines += ["**By box** (played value; the pick's clean wins and battles with one over the cap)", "",
              "| Box | pick | with logic | at its top | own levels | team | random | level-ups | clean "
              "| over | picker s |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for b in boxes:
        r, p = rows[b["key"]], picks[(b["key"], "pick")]
        rand_v = np.mean([r["random 0"]["value"], r["random 1"]["value"]])
        values = " | ".join(f"{r[arm]['value']:.2f}" for arm in GATE_ARMS[:5])
        lines.append(f"| {b['key']} {b['trainer']} | {values} | {rand_v:.2f} | {r['pick']['levels']} | "
                     f"{100 * r['pick']['clean']:.0f}% | {100 * r['pick']['over']:.0f}% | {p['s']:.0f} |")
    return lines


def run_gate(plan, workers, reuse=None):
    """The picker on boxes of each kind, then every arm played. (lines, raw). reuse: an earlier run's json
    for the same plan, whose prices, picks and battles are kept: only the logic's pick and its battles run"""
    from NeuralNetwork.arena import _map
    from NeuralNetwork.scenarios import SPLITS, SPLIT_TOP
    from benchmarks.baseline import _progress
    n_splits, kinds, battles, play_iterations, limit = _GATE_PLANS[plan]
    splits = SPLITS[:n_splits] if n_splits else SPLITS
    boxes = [gate_box(split, 0, size, kind) for kind, size in kinds for split in splits
             if gate_trainers(split, kind)]
    warm_scn = _scenario(boxes[0], boxes[0]["box"][:6])
    old = {"picks": {}, "results": {}}
    if reuse:
        with open(reuse, encoding="utf-8") as f:
            old = json.load(f)
    tasks = [((b["key"], "pick"), (b, limit, old["picks"].get(b["key"])), 0, play_iterations)
             for b in sorted(boxes, key=lambda b: -len(b["box"]))]
    print(f"Gate: {len(boxes)} boxes, the picker on each", flush=True)
    picks = _map(_gate_task, tasks, workers, warm_scn, _progress("gate, picks"), (WEIGHTS,))
    results = {}
    for k, v in old["results"].items():
        key, arm, s = k.split("|")
        results[(key, arm, int(s))] = v
    tasks = []
    for b in boxes:
        b["tops"] = gate_tops(b)
        b["arms"] = gate_arms(b, picks[(b["key"], "pick")])
        cap = SPLIT_TOP[b["split"]]
        tasks += [((b["key"], arm, s), (_scenario(b, party), cap), _SEED + s, play_iterations)
                  for arm, party in b["arms"].items() for s in range(battles)
                  if (b["key"], arm, s) not in results]
    print(f"Gate: {len(tasks)} battles", flush=True)
    results.update(_map(_gate_task, tasks, workers, warm_scn, _progress("gate, battles"), (WEIGHTS,)))
    lines = gate_report(boxes, picks, results, battles)
    raw = {"boxes": boxes, "picks": {k[0]: v for k, v in picks.items()},
           "results": {"|".join(map(str, k)): v for k, v in results.items()}}
    return lines, raw


# ─── main ───────────────────────────────────────────────────────────────────────

def _write(part, lines, raw):
    os.makedirs(RESULTS, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    path = os.path.join(RESULTS, f"{stamp}_party_eval_{part}")
    with open(path + ".md", "w", encoding="utf-8") as f:
        f.write(f"# Best party, Step 1: {part} ({stamp})\n\n`python -m benchmarks.party_eval {part}`\n\n")
        f.write("\n".join(lines) + "\n")
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(raw, f)
    return path + ".md"


def main():
    """Parses the command line and runs one part"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("part", choices=("rank", "worth", "leads", "big", "gate"))
    parser.add_argument("--long", action="store_true",
                        help="rank: 27 boxes, 32 battles each (about 30 min); leads and big: see above")
    parser.add_argument("--smoke", action="store_true", help="rank: two boxes, tiny budgets, in this process")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 40], help="worth: the box sizes")
    parser.add_argument("--reuse", help="gate: an earlier run's json, so only the logic's pick runs")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    use_cache("benchmarks", _CACHE_DIRS)
    keep_awake()
    from NeuralNetwork.arena import _map, core_cpus
    from NeuralNetwork.scenarios import SPLITS
    from benchmarks.baseline import _progress
    t0 = time.perf_counter()
    if args.part == "worth":
        lines = worth_timing(sizes=tuple(args.sizes))
        raw = {"lines": lines}
    elif args.part in ("leads", "big", "gate"):
        plan = "smoke" if args.smoke else "long" if args.long else "default"
        if args.long:
            print({"leads": "The long run plays about 15,000 battles: about 35 minutes on 8 workers.",
                   "big": "The long run picks for 27 boxes and plays about 9,000 battles: about 25 minutes "
                          "on 8 workers.",
                   "gate": "The long run picks for 33 boxes and plays about 13,000 battles: about 35 minutes "
                           "on 8 workers."}[args.part], flush=True)
        workers = 0 if args.smoke else min(args.workers, len(core_cpus()))
        if args.part == "gate":
            lines, raw = run_gate(plan, workers, args.reuse)
        else:
            lines, raw = {"leads": run_leads, "big": run_big}[args.part](plan, workers)
    else:
        plan = "smoke" if args.smoke else "long" if args.long else "default"
        n_splits, per_split, seeds, play_iterations = _PLANS[plan]
        if args.long:
            print("The long run plays about 13,000 battles: about 30 minutes on 8 workers.", flush=True)
        splits = SPLITS[:n_splits] if n_splits else SPLITS
        boxes = [make_box(s, i) for s in splits for i in range(per_split)]
        for box in boxes:
            box["candidates"] = candidates(box)
        tasks = []
        for box in boxes:
            for name, party in box["candidates"].items():
                scn = _scenario(box, party)
                tasks.append(((box["key"], name, "estimates"), scn, _SEED, play_iterations))
                tasks += [((box["key"], name, s), scn, _SEED + s, play_iterations) for s in range(seeds)]
        workers = 0 if args.smoke else min(args.workers, len(core_cpus()))
        print(f"{len(boxes)} boxes, {len(tasks)} tasks, {workers or 'no'} workers", flush=True)
        results = _map(_task, tasks, workers, _scenario(boxes[0], boxes[0]["box"][:6]), _progress("rank"),
                       (WEIGHTS,))
        lines = rank_report(boxes, results, seeds)
        raw = {"boxes": [{k: v for k, v in b.items() if k != "candidates"} for b in boxes],
               "candidates": {b["key"]: {n: [m["name"] for m in p] for n, p in b["candidates"].items()}
                              for b in boxes},
               "results": {"|".join(map(str, k)): v for k, v in results.items()}}
    print("\n".join(lines))
    path = _write(args.part, lines, raw)
    print(f"\nDone in {(time.perf_counter() - t0) / 60:.1f} minutes: {path}", flush=True)


if __name__ == "__main__":
    main()
