"""The worth table (WORTH_PLAN.md Step 5): Gate W1's calibration teams again, every member's computed
worth and what makes it, so the numbers behind NeuralNetwork/data/worth_spread.json can be checked by hand.

    python -m benchmarks.worth_table              about 1-1.5 hours on 8 pinned workers
    python -m benchmarks.worth_table --smoke DIR  two teams, short searches, in this process, to DIR

The teams are the bench set's cost-sample teams the 2026-11-19 calibration ran on: bench_set.json at
commit BENCH_COMMIT (sampler version 2, before Step 6 redrew it), four per split with two members or more,
141 members. Each goes through SearchEngine/worth.worth at its SAMPLES and ITERATIONS, one team per pinned
worker, with no cache, so nothing in UserData/ is read or written. Writes docs/WORTH_TABLE.md (per member:
worth, this split and later, the fights it matters most in, what it becomes, its best partner) and
NeuralNetwork/data/worth_members.json (the teams and worth's whole details). The table compares the
members outside the Champion split with worth_spread.json, which holds the calibration's 125 of them,
sorted, without names.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from Utils.jit_cache import use_cache
from Utils.keep_awake import keep_awake

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")
BENCH_COMMIT = "d86ad50"
TABLE_PATH = os.path.join(_ROOT, "docs", "WORTH_TABLE.md")
MEMBERS_PATH = os.path.join(_ROOT, "NeuralNetwork", "data", "worth_members.json")
SPREAD_PATH = os.path.join(_ROOT, "NeuralNetwork", "data", "worth_spread.json")
TOP_FIGHTS = 3
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

_INTRO = (
    "How to read it. Worth 100 is an average member, the cap is 400, and a death costs 0.10 + 0.33 · "
    "worth / 100 of a win. A worth is how much the rest of the run suffers without that member, relative "
    "to the party it's in: the fights are the trainer, its split's bosses and 3 strongest regulars, then "
    "every later split's bosses, each played as 3v3 sub-battles. \"This split\" and \"Later\" add up to "
    "the worth before rounding and the cap. Later splits use the party as it would be by then (the split's "
    "level cap, the evolutions it can have, its best set). \"Matters most in\": the fights where the "
    "sub-battles it's in beat the ones it sits out by the most, in value (1 is a clean win). \"Best "
    "partner\": the member it adds the most with, on the worth scale. The Champion split's teams read near "
    "0: those bench teams can't win there, so no member changes the result (`KNOWN_GAPS.md`), and the "
    "training spread leaves them out."
)
_HEADER = ("Pokemon", "Level", "Item", "Moves", "Worth", "This split", "Later", "Matters most in", "Becomes",
           "Best partner")


def calibration_teams():
    """Gate W1's teams: bench_set.json at BENCH_COMMIT, worth_gate's choice of them"""
    from benchmarks.worth_gate import _teams
    text = subprocess.run(["git", "show", f"{BENCH_COMMIT}:NeuralNetwork/data/bench_set.json"], cwd=_ROOT,
                          capture_output=True, check=True, encoding="utf-8").stdout
    return _teams(json.loads(text)["cost_sample"], 4, 2)


def _team_task(task):
    """worth for one team: (key, {"worth", "details", "seconds"})"""
    from SearchEngine.worth import worth
    key, scn, samples, iterations = task
    t0 = time.perf_counter()
    w, details = worth(scn["my_team"], scn["trainer"], scn["starter"], scn["player"], samples=samples,
                       iterations=iterations)
    return key, {"worth": w, "details": details, "seconds": time.perf_counter() - t0}


def _quantile(values, q):
    """worth_gate's quantile of a sorted list"""
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0


def _becomes(mon, plans):
    """The species it fights later splits as, each from the split it first shows, then the last level"""
    if not plans:
        return "-"
    out, last = [], mon["name"]
    for plan in plans:
        if plan["name"] != last:
            out.append(f"{plan['name']} ({plan['split']})")
            last = plan["name"]
    return ", ".join(out + [f"L{plans[-1]['level']} by {plans[-1]['split']}"])


def _partner(team, pairs, scale):
    """The member whose pair effect with this one is the biggest, on the worth scale"""
    if not pairs:
        return "-"
    j, effect = max(pairs.items(), key=lambda kv: kv[1])
    return f"{team[int(j)]['name']} {scale * effect:+.0f}" if effect > 0 else "-"


def _member_rows(scn, result, scale):
    rows = []
    for mon, w, d in zip(scn["my_team"], result["worth"], result["details"]):
        drops = sorted(d["drops"], key=lambda fe: -fe[1])[:TOP_FIGHTS]
        fights = ", ".join(f"{foe} {effect:+.2f}" for foe, effect in drops if effect > 0) or "-"
        rows.append([mon["name"], str(mon["level"]), mon.get("item") or "-", ", ".join(mon["moves"]),
                     str(w), f"{d['now']:.0f}", f"{d['later']:.0f}", fights, _becomes(mon, d["plans"]),
                     _partner(scn["my_team"], d["pairs"], scale)])
    return rows


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def _split_rows(teams, results, splits):
    rows = []
    for s in splits:
        sids = [sid for sid in results if teams[sid]["split"] == s]
        if not sids:
            continue
        ws = [w for sid in sids for w in results[sid]["worth"]]
        seconds = sum(results[sid]["seconds"] for sid in sids) / len(sids)
        rows.append([s, str(len(ws)), f"{sum(ws) / len(ws):.0f}", str(max(ws)), f"{seconds:.0f}"])
    return rows


def write_table(path, teams, results, d_ref, samples, iterations, stamp):
    """docs/WORTH_TABLE.md: the comparison with the training spread, by split, then every team"""
    from NeuralNetwork.scenarios import SPLITS
    with open(SPREAD_PATH, encoding="utf-8") as f:
        spread = sorted(json.load(f)["worths"])
    today = sorted(w for sid, r in results.items() if teams[sid]["split"] != "Champion" for w in r["worth"])
    n = min(len(spread), len(today))
    same = sum(a == b for a, b in zip(spread, today))
    diff = sum(abs(a - b) for a, b in zip(spread, today)) / max(1, n)
    lists = (("worth_spread.json (2026-11-19)", spread), (f"today ({stamp[:10]})", today))
    quantiles = [[name, str(len(v))] + [str(_quantile(v, q)) for q in QUANTILES] + [str(v[-1] if v else 0)]
                 for name, v in lists]
    parts = [
        "# Worth table",
        f"Made {stamp} by `python -m benchmarks.worth_table` (WORTH_PLAN.md Step 5): `SearchEngine/worth.py` "
        f"on Gate W1's {len(teams)} calibration teams (the bench set's cost-sample teams at commit "
        f"`{BENCH_COMMIT}`, four per split with two members or more), {samples} sub-battles per fight at "
        f"{iterations} iterations, D_REF {d_ref:.4f}. The raw details are in "
        "`NeuralNetwork/data/worth_members.json`.",
        _INTRO,
        "## Against the training spread",
        f"`NeuralNetwork/data/worth_spread.json` is the 2026-11-19 calibration's {len(spread)} members "
        f"outside the Champion split, sorted. Today's run of the same members, sorted the same way, has the "
        f"same value at {same} of {n} places, mean difference {diff:.1f}.",
        _table(("", "members", "10%", "25%", "50%", "75%", "90%", "max"), quantiles),
        "## By split",
        _table(("Split", "members", "mean worth", "max", "seconds per team"),
               _split_rows(teams, results, SPLITS)),
    ]
    scale = 100 / d_ref
    for split in SPLITS:
        sids = [sid for sid in teams if teams[sid]["split"] == split and sid in results]
        if not sids:
            continue
        parts.append(f"## {split}")
        for sid in sids:
            scn = teams[sid]
            parts.append(f"### {sid}: before {scn['trainer']} ({scn['starter']}, {scn['player']})")
            parts.append(_table(_HEADER, _member_rows(scn, results[sid], scale)))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(parts) + "\n")


def write_members(path, teams, results, d_ref, samples, iterations, stamp):
    """NeuralNetwork/data/worth_members.json: each team as it went in and worth's whole output"""
    from NeuralNetwork.scenarios import SPLITS
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_ROOT, capture_output=True,
                            encoding="utf-8", check=False).stdout.strip()
    order = sorted(results, key=lambda sid: (SPLITS.index(teams[sid]["split"]), sid))
    doc = {"_doc": "benchmarks/worth_table.py's run: Gate W1's calibration teams (bench_set.json at "
                   f"{BENCH_COMMIT}) through SearchEngine/worth.worth. Per team: the scenario, worth (one "
                   "per member, in party order) and details (per member: now and later on the worth scale, "
                   "drops [[fight, effect]], plans per later split, pairs {member index: pair effect, raw}), "
                   "seconds.",
           "made": stamp, "commit": commit, "d_ref": d_ref, "samples": samples, "iterations": iterations,
           "teams": {sid: {**teams[sid], **results[sid]} for sid in order}}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        f.write("\n")


def main():
    """Parses the command line, runs every team, writes the table and the members file"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--smoke", metavar="DIR", help="two teams, short searches, in this process, to DIR")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    use_cache("benchmarks", _CACHE_DIRS)
    keep_awake()
    from NeuralNetwork.arena import _map, core_cpus
    from NeuralNetwork.scenarios import SPLITS
    from SearchEngine.worth import D_REF, ITERATIONS, SAMPLES
    from benchmarks.baseline import _progress

    teams = calibration_teams()
    samples, iterations, workers = SAMPLES, ITERATIONS, min(args.workers, len(core_cpus()))
    table_path, members_path = TABLE_PATH, MEMBERS_PATH
    if args.smoke:
        firsts = [next(sid for sid in teams if teams[sid]["split"] == s) for s in SPLITS[-2:]]
        teams = {sid: teams[sid] for sid in firsts}
        samples, iterations, workers = 4, 50, 0
        os.makedirs(args.smoke, exist_ok=True)
        table_path = os.path.join(args.smoke, "WORTH_TABLE.md")
        members_path = os.path.join(args.smoke, "worth_members.json")
    print(f"{len(teams)} teams, {sum(len(s['my_team']) for s in teams.values())} members, {samples} "
          f"sub-battles per fight at {iterations} iterations, {workers or 'no'} workers", flush=True)
    t0 = time.perf_counter()
    tasks = [(sid, scn, samples, iterations) for sid, scn in teams.items()]
    results = _map(_team_task, tasks, workers, next(iter(teams.values())), _progress("worth"))
    stamp = dt.datetime.now().isoformat(timespec="minutes")
    write_members(members_path, teams, results, D_REF, samples, iterations, stamp)
    write_table(table_path, teams, results, D_REF, samples, iterations, stamp)
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} minutes: {table_path}, {members_path}", flush=True)


if __name__ == "__main__":
    main()
