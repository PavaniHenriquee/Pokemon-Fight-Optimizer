"""Trains the value network and runs Gate 1 (NN_PLAN Step 6, NeuralNetwork/train.py and gate.py say what).

    python -m NeuralNetwork.make_model train --data search_roark_1000 --name roark_v1
    python -m NeuralNetwork.make_model train --data search_roark_1000 --name w48 --widths 48,96,192
    python -m NeuralNetwork.make_model train --data search_roark_1000 --name share25 --share 0.25
    python -m NeuralNetwork.make_model train --data search_all_1000 loop_gen1 loop_gen2 --weights 0.25 0.5 1
                                             --name loop_gen2_recent
    python -m NeuralNetwork.make_model gate --name roark_v1 --data search_roark_1000

A model lives in .nn_data/models/<name>/: value.npz (the best epoch, through weights.save, rewritten
whenever it improves), log.json (settings and the history) and gate1_<data>.md.

Training uses the GPU and DataLoader workers that encode on the fly; data generation may run beside it
on 7 cores. The gate's first run plays 16 rollouts per held-out state on pinned workers (cached per shard),
so run nothing heavy meanwhile only if you care about its speed: the numbers don't depend on load.

The encoder is compiled first, into its own Numba cache ("train", so a source edit here doesn't delete the
cache a running make_data uses), and that has to happen before the engine is imported: the imports are
in main.
"""
import argparse
import json
import os
import sys
import time
import warnings
from Utils.jit_cache import use_cache

_CACHE_DIRS = ("DataBase", "Engine", "Models", "NeuralNetwork", "SearchEngine", "Utils")


def _model_dir(name):
    from NeuralNetwork.datagen import DATA_DIR
    return os.path.join(DATA_DIR, "models", name)


def _widths(text):
    from NeuralNetwork.weights import DEFAULT_WIDTHS
    widths = dict(DEFAULT_WIDTHS)
    if text:
        widths["move"], widths["pokemon"], widths["hidden"] = (int(x) for x in text.split(","))
    return widths


def check_lam(data, lam):
    """A run searched by a network (NN_PLAN Step 8) keeps no class shares, its counts are 0, so a target
    that mixes them in (lam below 1) can't use it"""
    from NeuralNetwork.datagen import DATA_DIR
    if lam >= 1:
        return
    for name in data:
        path = os.path.join(DATA_DIR, name, "run.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                if "model" in json.load(f):
                    raise SystemExit(f"{name} was searched by a network and has no class shares: use lam 1")


def folder_repeats(train_paths, data, weights):
    """Each training shard's expected passes per epoch with the data folders weighted (NN_PLAN Step 8): in
    proportion to its folder's weight, scaled so an epoch keeps the unweighted epoch's rows"""
    from NeuralNetwork import trainset
    if len(weights) != len(data) or len(set(data)) != len(data) or min(weights) <= 0:
        raise SystemExit(f"--weights needs one positive weight per --data folder ({len(data)} folders)")
    run = [os.path.basename(os.path.dirname(p)) for p in train_paths]
    rows = {name: trainset.count_rows([p for p, r in zip(train_paths, run) if r == name])[0] for name in data}
    w = dict(zip(data, weights))
    scale = sum(rows.values()) / sum(w[name] * rows[name] for name in data)
    return [w[r] * scale for r in run]


def cmd_train(args):
    """Trains, writing value.npz on each better epoch and log.json at the end"""
    from NeuralNetwork import trainset, weights
    from NeuralNetwork.train import export, train

    check_lam(args.data, args.lam)
    paths = trainset.shard_paths(args.data)
    train_paths = trainset.train_share(paths, args.share)
    n_train = trainset.count_rows(train_paths)[0]
    n_val = trainset.count_rows(paths)[1]
    print(f"{len(train_paths)} of {len(paths)} shards, {n_train:,} training rows, {n_val:,} validation rows",
          flush=True)
    repeats = folder_repeats(train_paths, args.data, args.weights) if args.weights else None
    if repeats is not None:
        passes = dict(zip((os.path.basename(os.path.dirname(p)) for p in train_paths), repeats))
        print("passes per epoch: " + ", ".join(f"{name} {passes[name]:.2f}" for name in args.data),
              flush=True)
    # Compiled once here, before the DataLoader workers load it from the cache
    trainset.encode_all(trainset.load_rows(paths[0], False)["states"][:1])
    out = _model_dir(args.name)
    os.makedirs(out, exist_ok=True)
    widths = _widths(args.widths)
    settings = {"data": args.data, "widths": widths, "epochs": args.epochs, "batch": args.batch,
                "lr": args.lr, "weight_decay": args.weight_decay, "lam": args.lam, "seed": args.seed,
                "share": args.share, "train_shards": len(train_paths), "train_rows": n_train, "val_rows": n_val,
                "weights": args.weights}

    def on_best(net, history):
        weights.save(os.path.join(out, "value.npz"), export(net, settings | {"epoch": history[-1]["epoch"],
                                                                              "val": history[-1]}))

    t0 = time.perf_counter()
    _, history = train(train_paths, paths, n_train, widths=widths, epochs=args.epochs, batch=args.batch,
                       lr=args.lr, weight_decay=args.weight_decay, lam=args.lam, workers=args.workers,
                       patience=args.patience, seed=args.seed, on_best=on_best,
                       log=lambda s: print(s, flush=True), repeats=repeats)
    with open(os.path.join(out, "log.json"), "w", encoding="utf-8") as f:
        json.dump({"settings": settings, "history": history, "minutes": (time.perf_counter() - t0) / 60}, f,
                  indent=1)
    print(f"Saved {os.path.join(out, 'value.npz')}", flush=True)


def cmd_gate(args):
    """Gate 1 on the held-out rows of the data runs"""
    from NeuralNetwork import gate, trainset
    from NeuralNetwork.inference import load_net

    paths = trainset.shard_paths(args.data)
    w, dims = load_net(os.path.join(_model_dir(args.name), "value.npz"))
    t0 = time.perf_counter()

    def progress(done, total):
        if done % 50 == 0 or done == total:
            print(f"rollouts: {done}/{total} shards ({time.perf_counter() - t0:.0f} s)", flush=True)

    gate.rollout_baseline(paths, args.workers, progress)
    net, rows = gate.held_out_scored(paths, w, dims)
    title = f"Gate 1: {args.name} on {', '.join(args.data)}"
    text = gate.report(gate.score_by_split(net, rows), title)
    path = os.path.join(_model_dir(args.name), f"gate1_{'_'.join(args.data)}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text, flush=True)
    print(f"Saved {path}", flush=True)


def main():
    """Parses the command line and runs train or gate"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True, help="run folders under .nn_data/")
    t.add_argument("--name", required=True)
    t.add_argument("--widths", help="move,pokemon,hidden, default 32,64,128")
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--lam", type=float, default=1.0, help="weight of the real outcome in the target")
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--workers", type=int, default=6, help="DataLoader workers")
    t.add_argument("--share", type=float, default=1.0,
                   help="train on the first share of the shards (validation always uses all of them)")
    t.add_argument("--weights", nargs="+", type=float,
                   help="one per --data folder: its rows' weight in each epoch (NN_PLAN Step 8)")
    g = sub.add_parser("gate")
    g.add_argument("--data", nargs="+", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    warnings.simplefilter("ignore")
    os.environ["PYTHONWARNINGS"] = "ignore"
    use_cache("train", _CACHE_DIRS)
    {"train": cmd_train, "gate": cmd_gate}[args.cmd](args)


if __name__ == "__main__":
    main()
