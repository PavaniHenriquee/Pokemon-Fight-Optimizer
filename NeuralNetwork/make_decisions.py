"""Makes the decision set and scores search settings on it (NN_PLAN Step 10a, NeuralNetwork/decisions.py says
what they are).

    python -m NeuralNetwork.make_decisions make                  about 1,500 positions, an hour or two
    python -m NeuralNetwork.make_decisions make --smoke          a few short searches, only a check
    python -m NeuralNetwork.make_decisions score                 today's search, about a minute
    python -m NeuralNetwork.make_decisions score --arms today c=0.1 c=0.05,root_c=0.5
    python -m NeuralNetwork.make_decisions score --arms today puct=0.3 model=who_all iterations=10000

An arm is "today" or any of c=, root_c=, puct=, even=, iterations= and model= joined by commas. The first
arm is the one the others are compared with. The set is .nn_data/decisions/<name>.npz, and every score is added to
<name>_scores.md next to it. It holds the PC awake while it makes the set. Every search runs at a fixed
iteration count, so the PC can be in use meanwhile.

The engine is compiled into the benchmarks' Numba cache like make_data, so the imports are inside the
functions.
"""
import argparse
import datetime as dt
import os
import sys
import time
import warnings
from Utils.jit_cache import use_cache
from Utils.keep_awake import keep_awake

_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")
_SMOKE = {"candidates": 24, "iterations": 600}
_SAVE_EVERY = 400  # candidates examined between two writes of a set being made


def _model_path(name):
    from NeuralNetwork.datagen import DATA_DIR
    path = os.path.join(DATA_DIR, "models", name, "value.npz")
    if not os.path.isfile(path):
        raise SystemExit(f"No weights at {path}")
    return path


def _set_path(name):
    from NeuralNetwork.datagen import DATA_DIR
    return os.path.join(DATA_DIR, "decisions", f"{name}.npz")


def _warm(paths):
    """Compiles here first, so the workers load it from the cache. Returns the scenario they warm up with"""
    from NeuralNetwork import arena
    from NeuralNetwork.scenarios import load_bench_set
    print("Compiling or loading the engine (about 3 minutes after a source change)", flush=True)
    scn = next(iter(load_bench_set()["roark"].values()))
    arena.warm(scn, paths)
    return scn


def cmd_make(args):
    """Examines candidates until the set is full, writing it as it grows"""
    from NeuralNetwork import decisions

    name = "smoke" if args.smoke and args.name == "hard" else args.name
    count = _SMOKE["candidates"] if args.smoke else args.candidates
    iterations = _SMOKE["iterations"] if args.smoke else args.iterations
    path, weights = _set_path(name), _model_path(args.model)
    if os.path.exists(path) and not args.smoke:
        raise SystemExit(f"{path} exists. Delete it or use another --name")
    keep_awake()
    cands = decisions.candidates(args.data, count)
    print(f"{len(cands)} candidates", flush=True)
    warm_scn = _warm((weights,))
    meta = decisions.make_meta(args.data, weights, iterations)
    start = time.perf_counter()

    def progress(done, total, counts, kept):
        if done % 100 == 0 or done == total:
            hard = [sum(r["label"] == "hard" and r["kind"] == k for r in kept)
                    for k in range(len(decisions.KINDS))]
            print(f"{done}/{total} candidates, {time.perf_counter() - start:.0f} s: kept {len(kept)}, hard "
                  f"by kind {hard}, {counts}", flush=True)
        if done % _SAVE_EVERY == 0:
            decisions.save_set(path, kept, counts, meta)

    kept, counts = decisions.collect(cands, weights, args.workers, warm_scn, iterations, progress)
    decisions.save_set(path, kept, counts, meta)
    print(decisions.summary(decisions.load_set(path)), flush=True)
    print(f"Saved {path}", flush=True)


def cmd_score(args):
    """Plays every arm on the set, prints the tables and adds them to the set's scores"""
    from NeuralNetwork import decisions

    data = decisions.load_set(_set_path(args.name))
    agents = [decisions.parse_arm(a, lambda m: _model_path(m or args.model), args.iterations)
              for a in args.arms]
    warm_scn = _warm(tuple(sorted({a.weights for a in agents})))
    start = time.perf_counter()

    def progress(done, total):
        if done % 2000 == 0 or done == total:
            print(f"{done}/{total} searches, {time.perf_counter() - start:.0f} s", flush=True)

    picks = decisions.play_arms(data, agents, args.repeats, args.workers, warm_scn, progress)
    title = (f"{dt.datetime.now():%Y-%m-%d %H:%M}, {args.model}, {args.iterations:,} iterations, "
             f"{args.repeats} searches per position")
    text = decisions.report(data, picks, title)
    print(text, flush=True)
    path = os.path.join(os.path.dirname(_set_path(args.name)), f"{args.name}_scores.md")
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"Added to {path}", flush=True)


def main():
    """Parses the command line and runs make or score"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=("make", "score"))
    parser.add_argument("--name", default="hard", help="the set's name under .nn_data/decisions/")
    parser.add_argument("--model", default="loop_gen3", help="the network: make's reference, score's arms")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--data", nargs="+", default=["loop_gen1", "loop_gen2", "loop_gen3"],
                        help="make: the data runs the positions come from")
    parser.add_argument("--candidates", type=int, default=8000, help="make: at most this many")
    parser.add_argument("--iterations", type=int, help="per search, default 40,000 (make), 2,500 (score)")
    parser.add_argument("--smoke", action="store_true", help="make: only a check, set \"smoke\"")
    parser.add_argument("--arms", nargs="+", default=["today"], help="score: the settings to play")
    parser.add_argument("--repeats", type=int, default=2, help="score: searches per position and arm")
    args = parser.parse_args()
    if args.iterations is None:
        args.iterations = 40_000 if args.command == "make" else 2500

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"
    use_cache("benchmarks", _CACHE_DIRS)
    if args.command == "make":
        cmd_make(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
