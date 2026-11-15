"""Writes NeuralNetwork/data/bench_set.json: scenarios.make_bench_set without the nearly decided scenarios
(arena.nearly_decided, 32 rollouts). Run once: python -m NeuralNetwork.make_bench_set

The rollouts need the compiled engine, so this turns on the benchmarks' Numba cache first (the same name and
folders as benchmarks/run.py, so either one's compile serves the other).
"""
import os
import sys
from Utils.jit_cache import use_cache

_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")


def main():
    """Refuses to replace an existing set: it's the fixed one later steps compare on"""
    use_cache("benchmarks", _CACHE_DIRS)
    import json  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.arena import nearly_decided  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.scenarios import BENCH_PATH, make_bench_set  # pylint: disable=import-outside-toplevel

    if os.path.exists(BENCH_PATH):
        raise SystemExit(f"{BENCH_PATH} exists. It's the fixed set: delete it by hand to draw a new one")
    dropped = []

    def keep(scn, seed):
        if nearly_decided(scn, seed):
            dropped.append(scn["split"])
            return False
        return True

    print("Drawing (the first rollouts compile the engine, about 3 minutes after a source change)", flush=True)
    data = make_bench_set(keep)
    with open(BENCH_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"{len(data['roark'])} Roark scenarios, {len(data['cost_sample'])} in the cost sample, "
          f"{len(dropped)} nearly decided ones dropped ({dropped.count('Roark')} from the Roark split)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
