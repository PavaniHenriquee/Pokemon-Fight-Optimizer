"""The set table (WORTH_PLAN.md Step 4b): for each species, ability and split, the best few sets, built once
on the home PC into DataBase/SetTable.json and read by SearchEngine/sets.py.

    python -m SearchEngine.set_table [--splits Roark,Volkner] [--species Garchomp,Luxray] [--workers 8]
                                     [--limit N] [--sample N] [--log PATH] [--redo]

Resumable: rows already in the file stay, so a stopped build picks up where it was. A row is judged against
every boss of the split, all rival variants (sets.split_fights), with a reference Pokemon: the split's level
cap, a neutral nature, middle IVs. Its pool is everything it can have by then: every level-up move up to the
cap, the split's TMs and tutors, every held item reachable. The table doesn't depend on a party; the app
checks a row's sets against the member's own pool and judges them with the member itself.

A row keeps the search's best set (with move and item worth), the best judged set for each of the
Budget.item_alts best other items (so the app's team-level item check has one to try), then the rest by
score. Each row also appends one line to the trial log (not shipped): for every round, the set it started
from (its prescreen, screen and full scores) and every swap it tried, with its prescreen, screen and full
scores when it had them; and every full judgment. It's the data for measuring what a package adds across
species (WORTH_PLAN.md Step 4b).

Rows are built most expensive first (_cost), so the last ones to finish are short and few workers sit idle.

--redo rebuilds rows already built, after a rule or budget change: each row's judge cache is filled from its
trial log line (_cache_from), so what the new rules play the same way costs no battle and only the new part is
played. The slowest rows go first; finished ones go to <log>.redo, so a stopped redo picks up where it was,
and the log takes their lines when every row is done. The line's judged sets are seeds (build_row): a rule
that sends the search another way can't leave a row below a set it already had, when the rules still allow it.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from DataBase.loader import pkDB
from NeuralNetwork.scenarios import TRAINERS, SPLITS, SPLIT_TOP, SPECIES_RANK, AVAILABILITY, _rank
from SearchEngine.sets import (
    BUDGET, TABLE_PATH, split_fights, targets, candidate_parts, search, part_worths, as_set, row_key, judge,
    judge_key, with_set, _order, _sensible, _full,
)
from SearchEngine.packages import lucky, fill_moves
from SearchEngine.worth import move_pool, item_pool, choose_moves, _evolve_projected
from Utils.exp_tables import MAX_LEVEL

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(_ROOT, "benchmarks", "results", "set_trials.jsonl")
REFERENCE_NATURE = "Hardy"  # neutral
REFERENCE_IV = 15  # the middle of a wild Pokemon's 0-31
_STATS = ("HP", "Attack", "Defense", "Special Attack", "Special Defense", "Speed")


def rows_of(split):
    """(species, ability) pairs a row is built for: every species reachable by the split as it would be at
    the split's cap (worth's projection, either gender), each of its abilities"""
    rank = _rank(split)
    level = min(MAX_LEVEL, SPLIT_TOP[split])
    out = set()
    for species, r in SPECIES_RANK.items():
        if r <= rank and species in pkDB:
            for gender in ("Male", "Female"):
                projected = _evolve_projected(species, level, gender, rank)
                out.update((projected, a) for a in pkDB[projected]["abilities"])
    return sorted(out)


def reference(species, ability, split):
    """The reference Pokemon of a row, with no moves"""
    if pkDB[species].get("genderless"):
        gender = None
    else:
        gender = AVAILABILITY["single_gender"].get(species, "Male")
    return {"name": species, "gender": gender, "level": min(MAX_LEVEL, SPLIT_TOP[split]), "ability": ability,
            "nature": REFERENCE_NATURE, "moves": [], "ivs": {s: REFERENCE_IV for s in _STATS}}


def _item_alternatives(base, best, full, screened, last, tgts, budget, cache):
    """Fully judges the last round's best item swaps (by screen score) for the Budget.item_alts best other
    items, so every row has a set with another item to offer the item check"""
    swaps = sorted((c for c, sw in last.items() if sw[0] == "item" and c[1] != best[1] and c in screened),
                   key=lambda c: (-screened[c], _order(c)))
    for c in swaps[:budget.item_alts]:
        if c not in full:
            full[c] = judge(with_set(base, c), tgts, budget, cache)


def build_row(species, ability, split, budget=BUDGET, cache=None, record=None, seeds=()):
    """A row's entries: the search's best set with its move and item worth (sets.part_worths), the best judged
    set of each of the Budget.item_alts best other items, then the other judged sets by score, up to
    Budget.shortlist. When a set judged after the search (a worth's replacement, an item alternative, a seed)
    beats the best by Budget.min_gain, the search goes on from it. seeds: sets judged after the search when
    the pool and item candidates still allow them (a redo's last build, so a rule change that sends the
    search another way doesn't lose a better set it had). Only sets with as many moves as the pool allows
    (sets._full) are the best, a seed or an entry. record (a dict) gets the trial log line"""
    cache = {} if cache is None else cache
    base = reference(species, ability, split)
    pool = [m for m in move_pool(base, species, 0, base["level"], split) if not lucky(m)]
    items = item_pool([], split)
    fights = split_fights(split)
    tgts = targets(fights, split)
    foes = [p for t, _ in fights for p in TRAINERS[t]["team"]]
    base["moves"] = choose_moves(base, pool, foes)[0]
    start = as_set(base["moves"], None)
    singles, packages, item_cands = candidate_parts(base, pool, items, foes, budget)
    fill = fill_moves(pool)
    size = min(4, len(fill))
    log = {}
    best, full, screened = search(base, start, singles, packages, item_cands, tgts, budget, cache, log=log,
                                  fill=fill)
    for s in seeds:
        if (s not in full and _full(s, size) and s[1] in item_cands and all(m in pool for m in s[0])
                and _sensible(s)):
            full[s] = judge(with_set(base, s), tgts, budget, cache)
    while True:
        move_worth, item_worth = part_worths(base, best, full, screened, tgts, budget, cache)
        _item_alternatives(base, best, full, screened, log.get("last", {}), tgts, budget, cache)
        top = max((c for c in full if _full(c, size)), key=lambda c: (full[c], _order(c)), default=best)
        if full[top] <= full[best] + budget.min_gain:
            break
        best, more, scr = search(base, top, singles, packages, item_cands, tgts, budget, cache, log=log,
                                 fill=fill)
        full.update(more)
        screened.update(scr)
    by_score = sorted((c for c in full if c != best and _full(c, size)), key=lambda c: (-full[c], _order(c)))
    per_item = {}
    for c in by_score:
        if c[1] != best[1]:
            per_item.setdefault(c[1], c)
    chosen = [best] + list(per_item.values())[:budget.item_alts]
    chosen += [c for c in by_score if c not in chosen]
    out = []
    for s in chosen[:max(budget.shortlist, 1 + budget.item_alts)]:
        entry = {"moves": list(s[0]), "item": s[1], "score": round(full[s], 4)}
        if s == best:
            entry["move_worth"] = {m: round(w, 4) for m, w in move_worth.items()}
            entry["item_worth"] = None if item_worth is None else round(item_worth, 4)
        out.append(entry)
    if record is not None:
        record.update({
            "row": row_key(species, ability, split), "species": species, "ability": ability, "split": split,
            "best": [list(best[0]), best[1]], "best_full": round(full[best], 4),
            "rounds": _rounds(base, log, full, screened, tgts, budget, cache),
            "judged": [[list(c[0]), c[1], round(v, 4)] for c, v in sorted(full.items(), key=lambda x: -x[1])],
        })
    return out


def _rounds(base, log, full, screened, tgts, budget, cache):
    """The trial log's rounds: {"from": [moves, item], "from_scores": [prescreen, screen, full], "trials":
    [[swap, moves, item, prescreen, screen, full]]}, a score None when that set didn't get it"""
    quick = log.get("quick", {})

    def r(d, c):
        return None if c not in d else round(d[c], 4)

    def once(s, n):
        return round(judge(with_set(base, s), tgts[:n], budget, cache, repeats=1), 4)
    out = []
    for origin, swaps in log.get("rounds", []):
        scores = [once(origin, budget.prescreen_targets) if budget.prescreen else None,
                  once(origin, budget.screen), r(full, origin)]
        out.append({"from": [list(origin[0]), origin[1]], "from_scores": scores,
                     "trials": [[list(sw), list(c[0]), c[1], r(quick, c), r(screened, c), r(full, c)]
                                for c, sw in swaps.items()]})
    return out


def _task(task):
    species, ability, split = task
    t0 = time.perf_counter()
    record = {}
    entries = build_row(species, ability, split, record=record)
    record["seconds"] = round(time.perf_counter() - t0, 1)
    return task, entries, record


def _cache_from(record, budget=BUDGET):
    """A row's judge cache rebuilt from its trial log line (sets.judge_key), every score the line has: a
    rebuild replays what was already played without a battle, since the judge is deterministic (the same set
    and seeds give the same score). The log has scores to 4 decimals, so a near tie can take another path"""
    split = record["split"]
    base = reference(record["species"], record["ability"], split)
    tgts = targets(split_fights(split), split)
    sizes = ((budget.prescreen_targets, 1), (budget.screen, 1), (len(tgts), budget.repeats))
    cache = {}

    def put(moves, item, scores):
        """scores: (prescreen, screen, full), None when the set didn't get one"""
        for (n, repeats), score in zip(sizes, scores):
            if score is not None:
                cache[judge_key(with_set(base, as_set(moves, item)), tgts[:n], budget, repeats)] = score
    for moves, item, score in record["judged"]:
        put(moves, item, (None, None, score))
    for rd in record["rounds"]:
        put(rd["from"][0], rd["from"][1], rd["from_scores"])
        for _, moves, item, *scores in rd["trials"]:
            put(moves, item, scores)
    return cache


def _redo(task):
    """A row rebuilt with its trial log line as the judge cache and the line's judged sets as seeds
    (build_row). Its record's seconds add up both builds"""
    species, ability, split, line = task
    old = json.loads(line)
    cache = _cache_from(old)
    known = len(cache)
    seeds = [as_set(moves, item) for moves, item, _ in old["judged"]]
    t0 = time.perf_counter()
    record = {}
    entries = build_row(species, ability, split, cache=cache, record=record, seeds=seeds)
    record["redo_seconds"] = round(time.perf_counter() - t0, 1)
    record["seconds"] = round(old.get("seconds", 0.0) + record["redo_seconds"], 1)
    record["new_judgments"] = len(cache) - known
    return (species, ability, split), entries, record, old["best_full"]


def _read_log(path):
    """{row: (line, seconds)} of a trial log, a row's last line winning; {} when there is none"""
    out = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    out[rec["row"]] = (line.rstrip("\n"), rec.get("seconds", 0.0))
    return out


def _merge_log(path, redone):
    """The trial log with each redone row's line ({row: line}) in place of its old one, one line per row"""
    old = _read_log(path)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for row, (line, _) in old.items():
            f.write(redone.get(row, line) + "\n")
        for row, line in redone.items():
            if row not in old:
                f.write(line + "\n")
    _replace(path + ".tmp", path)


def _redo_rows(args, tasks_of, data):
    """--redo: the rows in the trial log (and tasks_of), rebuilt from their lines (_redo), the slowest first"""
    old = _read_log(args.log)
    redo_path = args.log + ".redo"
    before = _read_log(redo_path)
    tasks = [(sp, ab, split, old[row_key(sp, ab, split)][0]) for sp, ab, split in tasks_of
             if row_key(sp, ab, split) in old and row_key(sp, ab, split) not in before]
    tasks.sort(key=lambda t: (-old[row_key(*t[:3])][1], t[:3]))
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"{len(tasks)} rows to redo, {len(before)} redone before, {args.workers} workers", flush=True)
    start = time.perf_counter()
    with mp.Pool(args.workers) as pool, open(redo_path, "a", encoding="utf-8") as log:
        for done, ((sp, ab, split), entries, record, was) in enumerate(pool.imap_unordered(_redo, tasks), 1):
            data["rows"][row_key(sp, ab, split)] = entries
            _save(data)
            log.write(json.dumps(record) + "\n")
            log.flush()
            best = entries[0]
            print(f"{done}/{len(tasks)} {split} {sp} ({ab}) {record['redo_seconds']:.0f}s, "
                  f"{record['new_judgments']} new: {', '.join(best['moves'])} @ {best['item']} "
                  f"{best['score']:.3f} (was {was:.3f})  [{(time.perf_counter() - start) / 3600:.1f} h]",
                  flush=True)
    _merge_log(args.log, {row: line for row, (line, _) in _read_log(redo_path).items()})
    os.remove(redo_path)
    print(f"redo done, trial log merged into {args.log}", flush=True)


def _load():
    try:
        with open(TABLE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _replace(src, dst):
    """os.replace, tried again for a few seconds: on Windows another process reading dst (git, an editor, a
    virus scan) makes it fail for a moment, and an hours-long build shouldn't stop for that"""
    for wait in (0.2, 0.5, 1.0, 2.0, 5.0):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(wait)
    os.replace(src, dst)


def _save(data):
    with open(TABLE_PATH + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=0, sort_keys=True)
    _replace(TABLE_PATH + ".tmp", TABLE_PATH)


def _cost(task):
    """A row's estimated build time, for the order: its move pool times the foe Pokemon of its targets times
    its bulk (HP x (Defense + Sp. Def)), log-correlated 0.67 with the 358-row sample's times. Bulky Pokemon
    with big pools play long battles against many candidates"""
    species, ability, split = task
    base = reference(species, ability, split)
    pool = move_pool(base, species, 0, base["level"], split)
    foes = sum(len(t[1]) for t in targets(split_fights(split), split))
    stats = pkDB[species]["base stats"]
    return len(pool) * foes * stats["HP"] * (stats["Defense"] + stats["Special Defense"])


def _sample(rows, n):
    """n rows spread evenly over a split's sorted rows"""
    if n <= 0 or n >= len(rows):
        return rows
    return [rows[i * len(rows) // n] for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--species", default="")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, default=0, help="stop after this many new rows (0: all)")
    ap.add_argument("--sample", type=int, default=0, help="this many rows per split, spread evenly (0: all)")
    ap.add_argument("--log", default=LOG_PATH, help="the trial log, one JSON line per row")
    ap.add_argument("--redo", action="store_true",
                    help="rebuild the rows already built, each replaying its trial log line (after a rule change)")
    args = ap.parse_args(argv)
    splits = [s for s in args.splits.split(",") if s]
    wanted = {s for s in args.species.split(",") if s}
    data = _load()
    data.setdefault("rows", {})
    data["budget"] = BUDGET.__dict__
    data["reference"] = {"nature": REFERENCE_NATURE, "iv": REFERENCE_IV}
    tasks = []
    for split in splits:
        rows = [(sp, ab) for sp, ab in rows_of(split) if not wanted or sp in wanted]
        tasks += [(sp, ab, split) for sp, ab in _sample(rows, args.sample)
                  if args.redo or row_key(sp, ab, split) not in data["rows"]]
    if args.redo:
        _redo_rows(args, tasks, data)
        return
    tasks.sort(key=lambda t: (-_cost(t), t))
    if args.limit:
        tasks = tasks[:args.limit]
    print(f"{len(tasks)} rows to build, {len(data['rows'])} already in {TABLE_PATH}, {args.workers} workers",
          flush=True)
    start = time.perf_counter()
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    with mp.Pool(args.workers) as pool, open(args.log, "a", encoding="utf-8") as log:
        for done, ((sp, ab, split), entries, record) in enumerate(pool.imap_unordered(_task, tasks), 1):
            data["rows"][row_key(sp, ab, split)] = entries
            _save(data)
            log.write(json.dumps(record) + "\n")
            log.flush()
            elapsed = time.perf_counter() - start
            eta = elapsed / done * (len(tasks) - done)
            best = entries[0]
            print(f"{done}/{len(tasks)} {split} {sp} ({ab}) {record['seconds']:.0f}s: {', '.join(best['moves'])}"
                  f" @ {best['item']} {best['score']:.3f}  [{elapsed / 3600:.1f} h, ETA {eta / 60:.0f} min]",
                  flush=True)


if __name__ == "__main__":
    main()
