"""Writes training data to .nn_data/ on pinned workers (NN_PLAN Step 5, NeuralNetwork/datagen.py says what).

    python -m NeuralNetwork.make_data search                  Roark split, 1000 iterations, 7 hours
    python -m NeuralNetwork.make_data bringup --minutes 10    rollout play, labelled by 16 rollouts
    python -m NeuralNetwork.make_data search --split all      every split, the same share of battles each
    python -m NeuralNetwork.make_data search --split all --model who_all --first-seed 1100000000
                                          leaves by .nn_data/models/who_all (NN_PLAN Step 8), on
                                          scenarios no earlier run played

The same settings resume the same run (.nn_data/<mode>_<split>[_<iterations>][_<model>]/), and a run searched
by a network records its weights' hash, so it can't resume with other weights. No shard starts after the time
limit, so a run ends up to one shard (about a minute) after it. It holds the PC
awake while it runs. Run nothing else heavy meanwhile only if you'll time things: the data doesn't depend
on load, since search runs a fixed iteration count.

The engine is compiled here first, into the benchmarks' Numba cache (the same name and folders as
benchmarks/run.py, so one compile serves both). That has to happen before the engine is imported, so the
imports below are inside main.
"""
import argparse
import itertools
import multiprocessing as mp
import os
import sys
import time
import warnings
from collections import deque
from Utils.jit_cache import use_cache
from Utils.keep_awake import keep_awake

_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")
DEFAULT_HOURS = 7.0  # your call, 2026-11-15: an hour short of a night
_TOTALS = ("battles", "wins", "capped", "states", "bytes", "dropped_decided", "dropped_bench")


def _check_run(run_dir, settings):
    """run.json holds a run's settings: resuming with others would mix two kinds of data in one folder"""
    import json
    path = os.path.join(run_dir, "run.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            stored = json.load(f)
        if stored != settings:
            raise SystemExit(f"{run_dir} holds a run with {stored}, not {settings}. Use another --name")
        return
    os.makedirs(run_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=1)


def run_name(mode, split, iterations, model=None):
    """The folder a run writes to: the same settings resume the same run"""
    return (f"{mode}_{split.lower()}" + (f"_{iterations}" if mode == "search" else "")
            + (f"_{model}" if model else ""))


def main():
    """Parses the command line, compiles, then plays shards on pinned workers until the time runs out"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("mode", choices=("search", "bringup"))
    parser.add_argument("--split", default="Roark", help="a split's name, or all")
    parser.add_argument("--iterations", type=int, help="search mode only, default 1000")
    time_limit = parser.add_mutually_exclusive_group()
    time_limit.add_argument("--hours", type=float, default=DEFAULT_HOURS)
    time_limit.add_argument("--minutes", type=float)
    parser.add_argument("--workers", type=int, default=8, help="8, or 7 with training on core 0")
    parser.add_argument("--name", help="the run's folder under .nn_data/ (default from the settings)")
    parser.add_argument("--model", help="search mode only: leaves by .nn_data/models/<model>/value.npz")
    parser.add_argument("--first-seed", type=int, help="the run's first scenario seed, default DATA_SEED")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"
    use_cache("benchmarks", _CACHE_DIRS)
    keep_awake()
    from NeuralNetwork import arena, datagen
    from NeuralNetwork.scenarios import SAMPLER_VERSION, SPLITS

    if args.split != "all" and args.split not in SPLITS:
        raise SystemExit(f"Unknown split {args.split}. Splits: {', '.join(SPLITS)}, or all")
    if args.mode == "search":
        iterations = datagen.SEARCH_ITERATIONS if args.iterations is None else args.iterations
    else:
        iterations = 0
    weights = None
    if args.model:
        if args.mode != "search":
            raise SystemExit("--model needs search mode")
        weights = os.path.join(datagen.DATA_DIR, "models", args.model, "value.npz")
        if not os.path.isfile(weights):
            raise SystemExit(f"No weights at {weights}")
    first_seed = datagen.DATA_SEED if args.first_seed is None else args.first_seed
    run_dir = os.path.join(datagen.DATA_DIR,
                           args.name or run_name(args.mode, args.split, iterations, args.model))
    settings = {"mode": args.mode, "split": args.split, "iterations": iterations,
                "seeds_per_shard": datagen.SEEDS_PER_SHARD, "first_seed": first_seed,
                "sampler_version": SAMPLER_VERSION}
    if weights:
        settings |= {"model": args.model, "weights_hash": datagen.weights_hash(weights)}
    _check_run(run_dir, settings)
    seconds = 60 * args.minutes if args.minutes is not None else 3600 * args.hours

    print("Compiling or loading the engine (about 3 minutes after a source change)", flush=True)
    t0 = time.perf_counter()
    warm_scn = datagen.data_scenario(datagen.DATA_SEED, args.split)
    arena.warm(warm_scn, (weights,) if weights else ())
    print(f"Engine ready in {time.perf_counter() - t0:.0f} s. Writing to {run_dir} "
          f"for {seconds / 3600:.2f} h", flush=True)

    deadline = time.time() + seconds
    total = dict.fromkeys(_TOTALS, 0)
    shards = 0
    start = time.perf_counter()
    counter = mp.Value("i", 0)
    pending = deque()
    seeds = (first_seed + i * datagen.SEEDS_PER_SHARD for i in itertools.count())
    with mp.Pool(args.workers, initializer=arena._init_worker,  # pylint: disable=protected-access
                 initargs=(counter, warm_scn, (weights,) if weights else ())) as pool:
        while True:
            # Two tasks per worker in flight, so none waits, and no new ones past the deadline
            while len(pending) < 2 * args.workers and time.time() < deadline:
                first = next(seeds)
                if not os.path.exists(os.path.join(run_dir, f"{first}.npz")):
                    task = (run_dir, first, datagen.SEEDS_PER_SHARD, args.mode, args.split, iterations,
                            deadline, weights)
                    pending.append(pool.apply_async(datagen.run_shard_task, (task,)))
            if not pending:
                break
            stats = pending.popleft().get()
            if stats is None:
                continue
            shards += 1
            for k in _TOTALS:
                total[k] += stats[k]
            hours = (time.perf_counter() - start) / 3600
            print(f"{shards} shards, {total['battles']} battles "
                  f"({total['wins'] / max(1, total['battles']):.0%} won, {total['capped']} cut off at "
                  f"{arena.MAX_DECISIONS} decisions), {total['states']:,} states, "
                  f"{total['states'] / hours:,.0f} states/h, "
                  f"{total['bytes'] / max(1, total['states']) / 1024:.2f} KB/state, dropped "
                  f"{total['dropped_decided']} nearly decided and {total['dropped_bench']} bench", flush=True)
    print(f"Done in {(time.perf_counter() - start) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
