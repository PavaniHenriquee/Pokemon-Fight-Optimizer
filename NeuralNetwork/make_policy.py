"""Makes the policy head's data, trains it and checks it (NN_PLAN Step 10c, NeuralNetwork/policy_data.py and
train_policy.py say what).

    python -m NeuralNetwork.make_policy data --until 07:30                about 50,000 positions an hour
    python -m NeuralNetwork.make_policy data --smoke                      two tiny parts, only a check
    python -m NeuralNetwork.make_policy train --name loop_gen3_policy     a few minutes
    python -m NeuralNetwork.make_policy check --name loop_gen3_policy     about a minute

data resumes where it stopped, and it holds the PC awake. train writes .nn_data/models/<name>/value.npz:
--model's weights with the head added (its values don't change) and log.json. check scores the head's own
pick on the decision set (make_decisions) against the one-move look, and times a leaf with and without it.

data and check compile the engine into the benchmarks' Numba cache like make_decisions, train into "train"
like make_model, so the imports are inside the functions.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import warnings
from Utils.jit_cache import use_cache
from Utils.keep_awake import keep_awake

_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")
_SMOKE = {"iterations": 400, "part": 24, "parts": 2}


def _until(text):
    """time.time() of the next HH:MM, None for none"""
    if not text:
        return None
    hour, minute = map(int, text.split(":"))
    now = dt.datetime.now()
    end = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return (end if end > now else end + dt.timedelta(days=1)).timestamp()


def cmd_data(args):
    """Adds parts to the data until --until"""
    from NeuralNetwork import decisions, policy_data
    from NeuralNetwork.make_decisions import _model_path, _set_path, _warm

    keep_awake()
    weights = _model_path(args.model)
    skip = {int(s) for s in decisions.load_set(_set_path("hard"))["seed"]}
    warm_scn = _warm((weights,))
    start = time.perf_counter()
    made = [0]

    def progress(total):
        made[0] = total
        rate = total / (time.perf_counter() - start) * 3600
        print(f"{total:,} positions, {time.perf_counter() - start:.0f} s, {rate:,.0f} an hour", flush=True)

    name = args.name + "_smoke" if args.smoke else args.name
    kwargs = {"iterations": _SMOKE["iterations"], "part_size": _SMOKE["part"], "max_parts": _SMOKE["parts"]} \
        if args.smoke else {}
    total = policy_data.make(name, args.runs, weights, skip, warm_scn, args.workers, _until(args.until),
                             progress=progress, **kwargs)
    print(f"Made {total:,} positions in {policy_data.data_dir(name)}", flush=True)


def cmd_train(args):
    """Trains the head on --model's frozen body and writes the model with it"""
    from NeuralNetwork import policy_data, weights
    from NeuralNetwork.make_model import _model_dir
    from NeuralNetwork.train_policy import add_policy, train

    model = weights.load(os.path.join(_model_dir(args.model), "value.npz"))
    rows = policy_data.load_parts(args.data)
    print(f"{len(rows['seed']):,} positions of {args.data}", flush=True)
    t0 = time.perf_counter()
    head, history, base = train(model, rows, args.width, args.epochs, args.batch, args.lr, seed=args.seed,
                                log=lambda s: print(s, flush=True))
    for name, row in base.items():
        kinds = ", ".join(f"{k} {x:.4f}" for k, x in row["by_kind"].items())
        print(f"{name}: lost {row['lost']:.4f} ({kinds})", flush=True)
    settings = {"model": args.model, "data": args.data, "positions": len(rows["seed"]), "width": args.width,
                "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "seed": args.seed}
    out = _model_dir(args.name)
    os.makedirs(out, exist_ok=True)
    info = settings | {"held_out": history[-1]}
    weights.save(os.path.join(out, "value.npz"), add_policy(model, head, info))
    with open(os.path.join(out, "log.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": settings, "history": history, "baselines": base,
                   "minutes": (time.perf_counter() - t0) / 60}, f, indent=1)
    print(f"Saved {os.path.join(out, 'value.npz')}", flush=True)


def _leaf_seconds(call, states, masks, repeats=40):
    """Seconds per call, the best of several passes"""
    for s, m in zip(states, masks):
        call(s, m)
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(repeats):
            for s, m in zip(states, masks):
                call(s, m)
        best = min(best, (time.perf_counter() - t0) / (repeats * len(states)))
    return best


def cmd_check(args):
    """Scores the head's pick on the decision set against the one-move look, and times a leaf"""
    import numpy as np
    from NeuralNetwork import decisions
    from NeuralNetwork.inference import N_ACTIONS, Net
    from NeuralNetwork.make_decisions import _set_path
    from NeuralNetwork.make_model import _model_dir

    net = Net.load(os.path.join(_model_dir(args.name), "value.npz"))
    if net.policy is None:
        raise SystemExit(f"{args.name} has no policy head")
    data = decisions.load_set(_set_path("hard"))
    priors = np.zeros(N_ACTIONS)
    picks = []
    for state, mask in zip(data["states"], data["mask"]):
        net.leaf_policy(state, int(mask), priors)
        picks.append(int(priors.argmax()))
    print(decisions.report(data, {"policy": np.array(picks)[None]}, f"{args.name}, the policy's own pick"))
    states, masks = list(data["states"][::40]), [int(m) for m in data["mask"][::40]]
    value = _leaf_seconds(lambda s, m: net.leaf_value(s), states, masks)
    both = _leaf_seconds(lambda s, m: net.leaf_policy(s, m, priors), states, masks)
    print(f"A leaf: {value * 1e6:.1f} µs without the policy, {both * 1e6:.1f} µs with it "
          f"({100 * (both / value - 1):+.0f}%)", flush=True)


def main():
    """Parses the command line and runs data, train or check"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--name", default="policy_10k")
    d.add_argument("--model", default="loop_gen3", help="the network that searches")
    d.add_argument("--runs", nargs="+", default=["loop_gen1", "loop_gen2", "loop_gen3"])
    d.add_argument("--until", help="HH:MM to stop at, else until the battles run out")
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--smoke", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--data", default="policy_10k")
    t.add_argument("--name", required=True, help="the model written, under .nn_data/models/")
    t.add_argument("--model", default="loop_gen3", help="the value network the head goes on")
    t.add_argument("--width", type=int, default=32)
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("check")
    c.add_argument("--name", required=True)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"
    use_cache("train" if args.cmd == "train" else "benchmarks", _CACHE_DIRS)
    {"data": cmd_data, "train": cmd_train, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    main()
