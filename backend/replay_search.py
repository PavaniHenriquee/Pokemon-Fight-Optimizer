"""
Replays a search the backend recorded (backend/main.py _record_search) from its start position with
its seed, so a search that hung in the app hangs the same way here.

    python -m backend.replay_search                      # logs/prev_search.npz (dev.bat)
    python -m backend.replay_search "%APPDATA%\\Nuzlocke Optimizer\\logs\\prev_search.npz"

After a hang, restart the backend first: the restart keeps the hung search's record as
prev_search.npz (last_search.npz is the newest search). Prints the iteration count and free memory
every few seconds, so a count that stops moving shows where it hangs. If the Python side stays stuck
it dumps every thread's stack. Set NUMBA_DISABLE_JIT=1 to step through it in a debugger.
"""
from __future__ import annotations
import argparse
import faulthandler
import os
import threading
import numpy as np
from SearchEngine.models import GameState, Node
from Utils.memory import physical_memory
from backend.main import Session, _mcts_worker, _search_net, _LOG_DIR, PREV_SEARCH, APP_MODEL

# Seconds between two progress lines
PRINT_EVERY = 5.0
# Seconds with no progress line before every thread's stack is dumped
STACK_DUMP_AFTER = 60


def load(path: str) -> tuple[np.ndarray, int, int | None]:
    """The recorded start position, seed and iteration cap (None: no cap)"""
    with np.load(path) as rec:
        iterations = int(rec["iterations"])
        return rec["battle"].copy(), int(rec["seed"]), None if iterations < 0 else iterations


def load_network(path: str) -> str:
    """The network the recorded search's leaves used, "" for rollouts (a record from before NN_PLAN Step 9
    has none: those searches used rollouts)"""
    with np.load(path) as rec:
        return str(rec["network"]) if "network" in rec.files else ""


def new_session(battle: np.ndarray, seed: int, iterations: int | None, net=None) -> tuple[Session, GameState]:
    """A session like the backend's _launch makes, with the recorded seed and network (None: rollouts)"""
    state = GameState(battle)
    session = Session(Node(state), battle.copy(), iterations)
    session.seed = seed
    session.net = net
    return session, state


def replay(battle: np.ndarray, seed: int, iterations: int | None, net=None) -> Session:
    """Runs the recorded search in this thread"""
    session, state = new_session(battle, seed, iterations, net)
    _mcts_worker(session, state)
    return session


def recorded_net(network: str):
    """The Net to replay a search recorded with network, None for rollouts. The app's model stands in for
    another one, with a note, since that's the only one it has"""
    if not network:
        return None
    if network != APP_MODEL:
        print(f"Recorded with the network {network}, replaying with {APP_MODEL}: it may not repeat")
    net = _search_net()
    if net is None:
        print(f"{APP_MODEL} didn't load, replaying with rollouts: it won't repeat")
    return net


def main() -> None:
    """Replay the file on the command line, printing progress"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", nargs="?", default=os.path.join(_LOG_DIR, PREV_SEARCH))
    parser.add_argument("--iterations", type=int, help="replace the recorded cap")
    args = parser.parse_args()

    battle, seed, iterations = load(args.path)
    if args.iterations is not None:
        iterations = args.iterations
    network = load_network(args.path)
    cap = "no cap" if iterations is None else f"{iterations:,} iterations"
    print(f"Replaying {args.path}: seed {seed}, {cap}, {network or 'rollouts'}")

    session, state = new_session(battle, seed, iterations, recorded_net(network))
    worker = threading.Thread(target=_mcts_worker, args=(session, state), daemon=True)
    worker.start()
    while worker.is_alive():
        faulthandler.dump_traceback_later(STACK_DUMP_AFTER, exit=False)
        worker.join(PRINT_EVERY)
        memory = physical_memory()
        free = "" if memory is None else f", {memory[0] / 2**30:.1f} GB free"
        print(f"  {session.iterations:,} iterations{free}", flush=True)
    faulthandler.cancel_dump_traceback_later()
    print(f"Done: {session.iterations:,} iterations, stopped by {session.stopped_by or 'the cap'}")


if __name__ == "__main__":
    main()
