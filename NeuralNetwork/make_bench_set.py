"""Writes NeuralNetwork/data/bench_set.json: scenarios.make_bench_set without the nearly decided scenarios
(arena.nearly_decided, 32 rollouts). Run once: python -m NeuralNetwork.make_bench_set

--contested writes NeuralNetwork/data/contested_set.json instead, Gate 2's contested set (NN_PLAN Step 7): Roark
scenarios whose 32-rollout win share is above 0 and at most 0.5 (arena.contested), none of them in the bench set,
with their estimates.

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


def main_contested():
    """The contested set. Refuses to replace an existing one, like the bench set"""
    use_cache("benchmarks", _CACHE_DIRS)
    import json  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.arena import contested, rollout_estimate  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.scenarios import (  # pylint: disable=import-outside-toplevel
        CONTESTED_PATH, load_bench_set, make_contested_set,
    )

    if os.path.exists(CONTESTED_PATH):
        raise SystemExit(f"{CONTESTED_PATH} exists. It's a fixed set: delete it by hand to draw a new one")
    bench = load_bench_set()
    taken = {json.dumps(v, sort_keys=True) for part in ("roark", "cost_sample") for v in bench[part].values()}
    estimates = []
    tried = [0, 0]  # draws, of them in the bench set

    def keep(scn, seed):
        tried[0] += 1
        if json.dumps(scn, sort_keys=True) in taken:
            tried[1] += 1
            return False
        estimate = rollout_estimate(scn, seed)
        if contested(estimate[0]):
            estimates.append([float(x) for x in estimate])
            return True
        return False

    print("Drawing (the first rollouts compile the engine, about 3 minutes after a source change)", flush=True)
    data = make_contested_set(keep)
    data["estimates"] = dict(zip(data["roark"], estimates))
    with open(CONTESTED_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"{len(data['roark'])} contested scenarios from {tried[0]} draws ({tried[1]} already in the bench set)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--contested" in sys.argv[1:]:
        main_contested()
    else:
        main()
