"""Writes NeuralNetwork/data/bench_set.json: scenarios.make_bench_set without the nearly decided scenarios
(arena.nearly_decided, 32 rollouts). Run once: python -m NeuralNetwork.make_bench_set

--contested writes NeuralNetwork/data/contested_set.json instead, Gate 2's contested set (NN_PLAN Step 7): Roark
scenarios whose 32-rollout win share is above 0 and at most 0.5 (arena.contested), none of them in the bench set,
with their estimates. Then the same for every later split (Stage B). A file that exists only gets the splits
it doesn't have yet; the ones in it never change.

--contested-extra writes NeuralNetwork/data/contested_extra.json, the loop's extra arena scenarios (NN_PLAN
Step 8): 1,200 more per split with the same filter, none in the bench set or the contested set, split by split
like --contested.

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
    """The contested set, Roark's then each later split's. Never replaces a split already in the file, like
    the bench set, and saves after each split"""
    use_cache("benchmarks", _CACHE_DIRS)
    import json  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.arena import contested, rollout_estimate  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.scenarios import (  # pylint: disable=import-outside-toplevel
        CONTESTED_PATH, SPLITS, load_bench_set, load_contested_set, make_contested_set, make_contested_split,
    )

    existing = load_contested_set() if os.path.exists(CONTESTED_PATH) else None
    if existing is not None and all(split.lower() in existing for split in SPLITS):
        raise SystemExit(f"{CONTESTED_PATH} has every split. It's a fixed set: delete it by hand to draw a "
                         "new one")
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

    def save(data):
        with open(CONTESTED_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

    print("Drawing (the first rollouts compile the engine, about 3 minutes after a source change)", flush=True)
    if existing is None:
        data = make_contested_set(keep)
        data["estimates"] = dict(zip(data["roark"], estimates))
        save(data)
        print(f"{len(data['roark'])} contested scenarios from {tried[0]} draws ({tried[1]} already in the "
              "bench set)", flush=True)
    else:
        data = existing
    for split in SPLITS[1:]:
        if split.lower() in data:
            continue
        estimates.clear()
        tried[:] = [0, 0]
        data[split.lower()] = make_contested_split(keep, split)
        data["estimates"].update(zip(data[split.lower()], estimates))
        save(data)
        print(f"{split}: {len(data[split.lower()])} contested scenarios from {tried[0]} draws ({tried[1]} "
              "already in the bench set)", flush=True)


def main_contested_extra():
    """The loop's extra contested scenarios, split by split, none of them in the bench set or the contested
    set. Never replaces a split already in the file and saves after each split"""
    use_cache("benchmarks", _CACHE_DIRS)
    import json  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.arena import contested, rollout_estimate  # pylint: disable=import-outside-toplevel
    from NeuralNetwork.scenarios import (  # pylint: disable=import-outside-toplevel
        CONTESTED_EXTRA_PATH, SAMPLER_VERSION, SPLITS, load_bench_set, load_contested_extra,
        load_contested_set, make_contested_extra,
    )

    if os.path.exists(CONTESTED_EXTRA_PATH):
        data = load_contested_extra()
        if all(split.lower() in data for split in SPLITS):
            raise SystemExit(f"{CONTESTED_EXTRA_PATH} has every split. It's a fixed set: delete it by hand "
                             "to draw a new one")
    else:
        data = {"_doc": "NN_PLAN Step 8 extra contested scenarios for the loop's arena, written by python -m "
                        "NeuralNetwork.make_bench_set --contested-extra. 32-rollout win share from the start "
                        "above 0 and at most 0.5, none in the bench set or the contested set.",
                "sampler_version": SAMPLER_VERSION, "estimates": {}}
    bench, fixed = load_bench_set(), load_contested_set()
    taken = {json.dumps(v, sort_keys=True) for part in ("roark", "cost_sample") for v in bench[part].values()}
    taken |= {json.dumps(v, sort_keys=True) for split in SPLITS for v in fixed[split.lower()].values()}
    estimates = []
    tried = [0, 0]  # draws, of them in the bench set or the contested set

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

    print("Drawing (the first rollouts compile the engine, about 3 minutes after a source change)",
          flush=True)
    for split in SPLITS:
        if split.lower() in data:
            continue
        estimates.clear()
        tried[:] = [0, 0]
        start = time.perf_counter()
        data[split.lower()] = make_contested_extra(keep, split)
        data["estimates"].update(zip(data[split.lower()], estimates))
        with open(CONTESTED_EXTRA_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print(f"{split}: {len(data[split.lower()])} contested scenarios from {tried[0]} draws ({tried[1]} "
              f"already taken), {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--contested-extra" in sys.argv[1:]:
        main_contested_extra()
    elif "--contested" in sys.argv[1:]:
        main_contested()
    else:
        main()
