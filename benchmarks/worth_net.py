"""Worth with the value network (2026-11-25): measured against today's worth before anything in the app
changes. The network and the table-only sets go in by patching SearchEngine.worth and SearchEngine.sets inside
the worker processes, so nothing in SearchEngine/ changes.

    python -m benchmarks.worth_net agree     Gate W1's 36 calibration teams, every arm against today's worths
                                             (NeuralNetwork/data/worth_members.json). Minutes on 8 workers
    python -m benchmarks.worth_net referee   3 sub-battles per team (108): today's value and the network's
                                             against battles played out by a network search. About 2 minutes
    python -m benchmarks.worth_net effects   20 fights (one per team of three or more, its split drawn first),
                                             every one of a fight's 60 sub-battles played out 8 times: each
                                             member's effect from today's value and the network's against the
                                             played one. About 15 minutes

Arms of agree:
- net-old-sets: the network's value of each sub-battle's start, with the sets today's run chose (the members
  file's plans), so only the value changes
- net-table: the same value, each later split's set straight from DataBase/SetTable.json (sets.table_set, no
  judge battles), the item and support checks on the network
- net50-table, net200-table: net-table with a 50- or 200-iteration network search per sub-battle instead of
  its single value
- net-table-600: net-table with 600 sub-battles per fight instead of 60
Writes benchmarks/results/<date>_worth_net_<part>.md and .json
"""
import argparse
import datetime as dt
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
_WEIGHTS_ENV = "WORTH_NET_WEIGHTS"  # --weights, for the worker processes
MEMBERS_PATH = os.path.join(_ROOT, "NeuralNetwork", "data", "worth_members.json")
RESULTS = os.path.join(_ROOT, "benchmarks", "results")

ARMS = {  # name: (sub-battle value, later splits' sets, sub-battles per fight)
    "net-old-sets": ("net", "old", 60),
    "net-table": ("net", "table", 60),
    "net50-table": ("net50", "table", 60),
    "net200-table": ("net200", "table", 60),
    "net-table-600": ("net", "table", 600),
}
REFEREE_PER_TEAM = 3
REFEREE_SEEDS = 16
REFEREE_ITERATIONS = 1000  # per decision of a played sub-battle, network search
REFEREE_MAX_DECISIONS = 200
EFFECT_FIGHTS = 20
EFFECT_SEEDS = 8
ESTIMATES = ("rollout 3000", "net", "net 200", "net 1000")
_SEED = 7_100_000


# ─── values of a sub-battle ─────────────────────────────────────────────────────

def _state(mine, foes, terrain):
    from SearchEngine.models import GameState
    from SearchEngine.worth import _KEYS
    from Utils.build import build_battle
    return GameState(build_battle([{k: m.get(k) for k in _KEYS} for m in mine], foes, (), terrain))


def _net():
    from NeuralNetwork.arena import _net as load
    return load(os.environ.get(_WEIGHTS_ENV, WEIGHTS))


def net_value(mine, foes, terrain, _iterations=None, _seed=None, _given=None):
    """The network's value of the sub-battle's start (worth._search_value's signature)"""
    from SearchEngine.mcts_eval import evaluate_terminal
    state = _state(mine, foes, terrain)
    if state.is_terminal():
        return float(evaluate_terminal(state.battle_array)[0])
    return float(_net().leaf_value(state.battle_array)[0])


def net_search(n):
    """worth._search_value with an n-iteration network search"""
    def value(mine, foes, terrain, _iterations=None, seed=0, _given=None):
        from NeuralNetwork.arena import seed_all
        from SearchEngine.helper import _truncate_subtree
        from SearchEngine.models import Node
        from SearchEngine.my_mcts import mcts_loop
        seed_all(seed)
        state = _state(mine, foes, terrain)
        root = Node(state)
        mcts_loop(root, state, max_iterations=n, terminal_iterations=10**9, net=_net())
        stats = root.stats
        if stats is None:
            out = root.total_value / max(1, root.visits)
        else:
            best = int(np.argmax(stats[:, 0]))
            out = stats[best, 1] / stats[best, 0]
        _truncate_subtree(root, 0)
        return float(out)
    return value


# ─── sets ───────────────────────────────────────────────────────────────────────

def old_sets(details):
    """sets.project_sets that gives each member the set today's run chose (details: the members file's)"""
    def project_sets(party, split, fights, _budget=None, _cache=None, _stop=None, tick=None, _rows=None,
                     _samples=None, _iterations=None, _given=None):
        from SearchEngine.worth import project_pokemon, TRAINERS
        foes = [p for t, _ in fights for p in TRAINERS[t]["team"]]
        out = []
        for i, mon in enumerate(party):
            plan = next(p for p in details[i]["plans"] if p["split"] == split)
            base = project_pokemon(mon, split, foes)
            base.pop("move_worth", None)
            if base["name"] != plan["name"] or base["level"] != plan["level"]:
                raise ValueError(f"{mon['name']} at {split}: {base['name']} {base['level']} against {plan}")
            out.append(dict(base, moves=[m for m, _ in plan["moves"]], item=plan["item"][0],
                            move_worth=dict(plan["moves"]), item_worth=plan["item"][1],
                            set_source="old"))
            if tick is not None:
                tick()
        return out
    return project_sets


_ORIG = {}


def _set_arm(arm, details):
    """Patch worth and sets for an arm, in this process"""
    import SearchEngine.sets as S
    import SearchEngine.worth as W
    if not _ORIG:
        _ORIG.update(choose=S.choose_set, project=S.project_sets)
    value, sets, _ = ARMS[arm]
    W._search_value = S._search_value = net_value if value == "net" else net_search(int(value[3:]))
    S.choose_set = S.table_set if sets == "table" else _ORIG["choose"]
    S.project_sets = old_sets(details) if sets == "old" else _ORIG["project"]


# ─── agree ──────────────────────────────────────────────────────────────────────

def _agree_task(task):
    (arm, sid), scn, details = task
    import SearchEngine.worth as W
    _set_arm(arm, details)
    t0 = time.perf_counter()
    _, new = W.worth(scn["my_team"], scn["trainer"], scn["starter"], scn["player"], samples=ARMS[arm][2],
                     cache={})
    seconds = time.perf_counter() - t0
    raw = [(d["now"] + d["later"]) * W.D_REF / 100 for d in new]
    sets = [[[p["split"], p["name"], sorted(m for m, _ in p["moves"]), p["item"][0], p["source"]]
             for p in d["plans"]] for d in new]
    return (arm, sid), {"raw": raw, "seconds": seconds, "sets": sets}


def _ranks(x):
    """Ranks of x, ties sharing their mean rank"""
    x = np.asarray(x, dtype=float)
    r = np.empty(len(x))
    r[x.argsort(kind="stable")] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def spearman(a, b):
    """Spearman's rank correlation"""
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def _scale(raw, d_ref):
    """Raw effects on the worth scale at d_ref, capped like worth.py"""
    from Models.idx_const import WORTH_CAP
    return [min(WORTH_CAP, round(100 * r / d_ref)) for r in raw]


def _quantiles(values):
    """10/25/50/75/90% and the max"""
    v = sorted(values)
    return [v[min(len(v) - 1, int(q * len(v)))] for q in (0.1, 0.25, 0.5, 0.75, 0.9)] + [v[-1]]


def agree_report(members, results, arms):
    """Markdown lines: per arm, D_REF, agreement with today's worths, the spread, time; the biggest moves"""
    teams = members["teams"]
    old_d = members["d_ref"]
    sids = list(teams)
    old_w = [w for sid in sids for w in teams[sid]["worth"]]
    old_raw = [(d["now"] + d["later"]) * old_d / 100 for sid in sids for d in teams[sid]["details"]]
    champ = [teams[sid]["split"] == "Champion" for sid in sids for _ in teams[sid]["worth"]]
    lines = ["| Arm | D_REF | Spearman, all 141 | Spearman, no Champion | raw Pearson | same best member "
             "| median abs diff | within 50 | seconds per team (mean / max) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    spreads = [("today", _quantiles([w for w, c in zip(old_w, champ) if not c]))]
    out = {}
    for arm in arms:
        raw = [r for sid in sids for r in results[(arm, sid)]["raw"]]
        d_ref = sum(raw) / len(raw)
        new_w = _scale(raw, d_ref)
        out[arm] = new_w
        keep = [i for i, c in enumerate(champ) if not c]
        same = total = 0
        at = 0
        for sid in sids:
            n = len(teams[sid]["worth"])
            if n >= 2:
                total += 1
                same += int(np.argmax(old_w[at:at + n]) == np.argmax(new_w[at:at + n]))
            at += n
        diff = [abs(a - b) for a, b in zip(old_w, new_w)]
        secs = [results[(arm, sid)]["seconds"] for sid in sids]
        lines.append(f"| {arm} | {d_ref:.4f} | {spearman(old_w, new_w):.3f} | "
                     f"{spearman([old_w[i] for i in keep], [new_w[i] for i in keep]):.3f} | "
                     f"{float(np.corrcoef(old_raw, raw)[0, 1]):.3f} | {same} of {total} | "
                     f"{float(np.median(diff)):.0f} | {sum(d <= 50 for d in diff)} of {len(diff)} | "
                     f"{np.mean(secs):.1f} / {max(secs):.1f} |")
        spreads.append((arm, _quantiles([w for w, c in zip(new_w, champ) if not c])))
    lines += ["", "Spread outside the Champion split (125 members):", "",
              "| | 10% | 25% | 50% | 75% | 90% | max |", "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {name} | " + " | ".join(str(v) for v in q) + " |" for name, q in spreads]
    top = "net-table" if "net-table" in out else arms[0]
    names = [f"{m['name']} ({teams[sid]['split']}, {sid})" for sid in sids for m in teams[sid]["my_team"]]
    order = sorted(range(len(old_w)), key=lambda i: -abs(old_w[i] - out[top][i]))[:12]
    lines += ["", f"Biggest moves in {top}:", "", "| Member | today | " + top + " |", "| --- | --- | --- |"]
    lines += [f"| {names[i]} | {old_w[i]} | {out[top][i]} |" for i in order]
    if "net-table" in arms:
        same_moves = same_item = n = 0
        source = {}
        for sid in sids:
            for i, d in enumerate(teams[sid]["details"]):
                old = {p["split"]: (sorted(m for m, _ in p["moves"]), p["item"][0]) for p in d["plans"]}
                for split, _, moves, item, src in results[("net-table", sid)]["sets"][i]:
                    n += 1
                    same_moves += int(old[split][0] == moves)
                    same_item += int(old[split][1] == item)
                    source[src] = source.get(src, 0) + 1
        lines += ["", f"net-table's sets against today's: the same moves in {same_moves} of {n} "
                      f"(member, split), the same item in {same_item}. Where they came from: {source}."]
    return lines, out


# ─── referee ────────────────────────────────────────────────────────────────────

def referee_battles(members):
    """REFEREE_PER_TEAM sub-battles per calibration team, the party projected with today's sets:
    [(key, mine, foes, terrain, split)]"""
    import SearchEngine.worth as W
    from SearchEngine.worth import TRAINERS, fight_list
    out = []
    for sid, scn in members["teams"].items():
        rng = random.Random(f"referee|{sid}")
        fights = fight_list(scn["trainer"], scn["starter"], scn["player"])
        project = old_sets(scn["details"])
        for k in range(REFEREE_PER_TEAM):
            trainer, _ = rng.choice(fights)
            split = TRAINERS[trainer]["split"]
            team = scn["my_team"] if split == TRAINERS[scn["trainer"]]["split"] else \
                project(scn["my_team"], split, [(t, w) for t, w in fights if TRAINERS[t]["split"] == split])
            entry = TRAINERS[trainer]
            order = sorted(range(len(team)), key=lambda i, t=team: t[i]["name"])
            mine_idx, foe_idx = rng.choice(W._samples(len(team), len(entry["team"]), trainer, W.SAMPLES))
            mine = [team[order[i]] for i in mine_idx]
            foes = [entry["team"][i] for i in foe_idx]
            out.append((f"{sid}|{k}", mine, foes, entry.get("terrain", "plain"), split, trainer))
    return out


def _played(mine, foes, terrain, seed):
    """One sub-battle played to the end, my side by a network search: (value, win)"""
    from NeuralNetwork.arena import seed_all, only_action
    from SearchEngine.helper import _truncate_subtree
    from SearchEngine.mcts_eval import evaluate_terminal
    from SearchEngine.models import Node
    from SearchEngine.my_mcts import mcts_loop
    seed_all(seed)
    state = _state(mine, foes, terrain)
    net = _net()
    for _ in range(REFEREE_MAX_DECISIONS):
        if state.is_terminal():
            break
        action = only_action(state)
        if action is None:
            root = Node(state)
            mcts_loop(root, state, max_iterations=REFEREE_ITERATIONS, terminal_iterations=10**9, net=net)
            children = root.children
            action = max(children, key=lambda a, c=children: sum(n.visits for n in c[a]))
            _truncate_subtree(root, 0)
        state.step(action)
    if state.is_terminal():
        value, win, _ = evaluate_terminal(state.battle_array)
        return float(value), int(win)
    return float(net.leaf_value(state.battle_array)[0]), -1


def _referee_task(task):
    (key, kind), (mine, foes, terrain) = task
    import SearchEngine.worth as W
    if kind == "estimates":
        seed = int(W._mini_key(mine, foes, terrain, W.ITERATIONS)[:7], 16)
        out = {}
        t = time.perf_counter()
        out["rollout 3000"] = float(W._search_value(mine, foes, terrain, W.ITERATIONS, seed))
        out["rollout 3000 s"] = time.perf_counter() - t
        out["net"] = net_value(mine, foes, terrain)
        for n in (200, 1000):
            t = time.perf_counter()
            out[f"net {n}"] = net_search(n)(mine, foes, terrain, seed=seed)
            out[f"net {n} s"] = time.perf_counter() - t
        return (key, kind), out
    seed = _SEED + int(kind)
    return (key, kind), _played(mine, foes, terrain, seed)


def referee_report(battles, results):
    """Markdown lines: each estimate of a sub-battle's value against its played value"""
    keys = [b[0] for b in battles]
    played = {k: [results[(k, str(s))] for s in range(REFEREE_SEEDS)] for k in keys}
    truth = np.array([np.mean([v for v, _ in played[k]]) for k in keys])
    half_a = np.array([np.mean([v for v, _ in played[k][0::2]]) for k in keys])
    half_b = np.array([np.mean([v for v, _ in played[k][1::2]]) for k in keys])
    noise = float(np.mean([np.std([v for v, _ in played[k]], ddof=1) / np.sqrt(REFEREE_SEEDS) for k in keys]))
    cut = sum(w == -1 for k in keys for _, w in played[k])
    halves = float(np.corrcoef(half_a, half_b)[0, 1])
    lines = [f"{len(keys)} sub-battles, each played {REFEREE_SEEDS} times by a {REFEREE_ITERATIONS}-iteration"
             f" network search per decision. Played value: mean {truth.mean():.3f}, its standard error per "
             f"sub-battle {noise:.3f}; the two halves of the seeds correlate {halves:.3f}"
             f" (the most an estimate can reach is about this). {cut} battles cut off at "
             f"{REFEREE_MAX_DECISIONS} decisions.", "",
             "| Estimate | mean | Pearson with played | Spearman | mean abs error | ms each |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name in ("rollout 3000", "net", "net 200", "net 1000"):
        est = np.array([results[(k, "estimates")][name] for k in keys])
        ms = np.mean([results[(k, "estimates")].get(f"{name} s", 0.0) for k in keys]) * 1000
        ms_text = "under 1" if name == "net" else f"{ms:.0f}"
        lines.append(f"| {name} | {est.mean():.3f} | {np.corrcoef(est, truth)[0, 1]:.3f} | "
                     f"{spearman(est, truth):.3f} | {np.mean(np.abs(est - truth)):.3f} | {ms_text} |")
    by_split = {}
    for b, t in zip(battles, truth):
        by_split.setdefault(b[4], []).append(t)
    lines += ["", "Played value by split: " + ", ".join(f"{s} {np.mean(v):.2f} ({len(v)})"
                                                     for s, v in by_split.items())]
    return lines


# ─── effects ────────────────────────────────────────────────────────────────────

def effect_fights(members):
    """EFFECT_FIGHTS fights, one per team of three or more (teams in a random order), its split drawn before
    the fight so the Champion split's many fights don't crowd the others. Later splits use today's sets:
    [(sid, trainer, split, team, [(slots, mine, foes, terrain)])], the sub-battles worth plays"""
    import SearchEngine.worth as W
    from SearchEngine.worth import TRAINERS, fight_list
    rng = random.Random("effects")
    sids = sorted(sid for sid, scn in members["teams"].items() if len(scn["my_team"]) >= 3)
    rng.shuffle(sids)
    out = []
    for sid in sids[:EFFECT_FIGHTS]:
        scn = members["teams"][sid]
        fights = fight_list(scn["trainer"], scn["starter"], scn["player"])
        split = rng.choice(sorted({TRAINERS[t]["split"] for t, _ in fights}))
        trainer = rng.choice([t for t, _ in fights if TRAINERS[t]["split"] == split])
        team = scn["my_team"] if split == TRAINERS[scn["trainer"]]["split"] else \
            old_sets(scn["details"])(scn["my_team"], split, [(t, w) for t, w in fights
                                                             if TRAINERS[t]["split"] == split])
        entry = TRAINERS[trainer]
        terrain = entry.get("terrain", "plain")
        order = sorted(range(len(team)), key=lambda i, t=team: t[i]["name"])
        subs = []
        for mine_idx, foe_idx in W._samples(len(team), len(entry["team"]), trainer, W.SAMPLES):
            slots = [order[i] for i in mine_idx]
            subs.append((slots, [team[s] for s in slots], [entry["team"][f] for f in foe_idx], terrain))
        out.append((sid, trainer, split, team, subs))
    return out


def _effects(team, subs, values):
    out = []
    for i in range(len(team)):
        inside = [v for (slots, *_), v in zip(subs, values) if i in slots]
        outside = [v for (slots, *_), v in zip(subs, values) if i not in slots]
        out.append(float(np.mean(inside) - np.mean(outside)) if inside and outside else 0.0)
    return out


def effects_report(fights, results):
    """Markdown lines: each member's effect from each estimate against its played effect"""
    eff = {name: [] for name in ("played", "played even", "played odd") + ESTIMATES}
    best = {name: 0 for name in ESTIMATES}
    for sid, _, _, team, subs in fights:
        keys = [f"{sid}|{j}" for j in range(len(subs))]
        runs = [[results[(k, str(s))][0] for s in range(EFFECT_SEEDS)] for k in keys]
        values = {"played": [np.mean(r) for r in runs], "played even": [np.mean(r[0::2]) for r in runs],
                  "played odd": [np.mean(r[1::2]) for r in runs]}
        for name in ESTIMATES:
            values[name] = [results[(k, "estimates")][name] for k in keys]
        fight = {name: _effects(team, subs, v) for name, v in values.items()}
        for name, e in fight.items():
            eff[name].extend(e)
        for name in ESTIMATES:
            best[name] += int(np.argmax(fight[name]) == np.argmax(fight["played"]))
    truth = np.array(eff["played"])
    halves = float(np.corrcoef(eff["played even"], eff["played odd"])[0, 1])
    lines = [f"{len(fights)} fights, {len(truth)} members. Each member's effect in a fight: the mean value "
             f"of the sub-battles it's in less the mean of those it sits out (what worth sums). Played: "
             f"each of a fight's {len(fights[0][4])} sub-battles played {EFFECT_SEEDS} times by a "
             f"{REFEREE_ITERATIONS}-iteration network search per decision. Played effects: mean "
             f"{truth.mean():+.3f}, spread (sd) "
             f"{truth.std():.3f}; the two halves of the seeds correlate {halves:.3f}.", "",
             "Splits: " + ", ".join(f"{s} {sum(f[2] == s for f in fights)}" for s in
                                    dict.fromkeys(f[2] for f in fights)), "",
             "| Estimate | Pearson with played | Spearman | mean abs error | slope (played per unit) "
             "| same best member |", "| --- | --- | --- | --- | --- | --- |"]
    for name in ESTIMATES:
        est = np.array(eff[name])
        slope = float(np.polyfit(est, truth, 1)[0])
        lines.append(f"| {name} | {np.corrcoef(est, truth)[0, 1]:.3f} | {spearman(est, truth):.3f} | "
                     f"{np.mean(np.abs(est - truth)):.3f} | {slope:.2f} | {best[name]} of {len(fights)} |")
    return lines


# ─── main ───────────────────────────────────────────────────────────────────────

def _write(part, lines, raw):
    os.makedirs(RESULTS, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    path = os.path.join(RESULTS, f"{stamp}_worth_net_{part}")
    with open(path + ".md", "w", encoding="utf-8") as f:
        f.write(f"# Worth with the network: {part} ({stamp})\n\n`python -m benchmarks.worth_net {part}`\n\n")
        f.write("\n".join(lines) + "\n")
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(raw, f)
    return path + ".md"


def main():
    """Parses the command line and runs one part"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("part", choices=("agree", "referee", "effects"))
    parser.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--teams", type=int, default=0, help="only the first N teams (a check)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--weights", default=WEIGHTS, help="the network's weights file (default: the app's, "
                        "loop_gen3_policy). After a retrain, agree --arms net50-table gives D_REF_NET")
    args = parser.parse_args()
    os.environ[_WEIGHTS_ENV] = args.weights
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    use_cache("benchmarks", _CACHE_DIRS)
    keep_awake()
    from NeuralNetwork.arena import _map, core_cpus
    from benchmarks.baseline import _progress
    with open(MEMBERS_PATH, "r", encoding="utf-8") as f:
        members = json.load(f)
    if args.teams:
        members["teams"] = dict(list(members["teams"].items())[:args.teams])
    teams = members["teams"]
    workers = min(args.workers, len(core_cpus()))
    warm_scn = next(iter(teams.values()))
    t0 = time.perf_counter()
    if args.part == "agree":
        tasks = [((arm, sid), scn, scn["details"]) for arm in args.arms for sid, scn in teams.items()]
        tasks.sort(key=lambda t: t[0][0] not in ("net200-table", "net-table-600"))  # slow arms first
        results = _map(_agree_task, tasks, workers, warm_scn, _progress("agree"), (args.weights,))
        lines, _ = agree_report(members, results, args.arms)
        raw = {f"{a}|{s}": v for (a, s), v in results.items()}
    elif args.part == "effects":
        fights = effect_fights(members)
        tasks = []
        for sid, _, _, _, subs in fights:
            for j, (_, mine, foes, terrain) in enumerate(subs):
                tasks.append(((f"{sid}|{j}", "estimates"), (mine, foes, terrain)))
                tasks += [((f"{sid}|{j}", str(s)), (mine, foes, terrain)) for s in range(EFFECT_SEEDS)]
        results = _map(_referee_task, tasks, workers, warm_scn, _progress("effects"), (args.weights,))
        lines = effects_report(fights, results)
        raw = {"fights": [[sid, trainer, split, [m["name"] for m in team], [s[0] for s in subs]]
                          for sid, trainer, split, team, subs in fights],
               "results": {f"{k}|{kind}": v for (k, kind), v in results.items()}}
    else:
        battles = referee_battles(members)
        tasks = [((b[0], "estimates"), b[1:4]) for b in battles]
        tasks += [((b[0], str(s)), b[1:4]) for b in battles for s in range(REFEREE_SEEDS)]
        results = _map(_referee_task, tasks, workers, warm_scn, _progress("referee"), (args.weights,))
        lines = referee_report(battles, results)
        raw = {"battles": [[b[0], [m["name"] for m in b[1]], [m["name"] for m in b[2]], b[4], b[5]]
                           for b in battles],
               "results": {f"{k}|{kind}": v for (k, kind), v in results.items()}}
    print("\n".join(lines))
    path = _write(args.part, lines, raw)
    print(f"\nDone in {(time.perf_counter() - t0) / 60:.1f} minutes: {path}", flush=True)


if __name__ == "__main__":
    main()
